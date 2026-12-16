//! Autonomous Oscillator Perturbation Projection Vector (PPV) Phase Noise
//! engine ($\mathcal{L}(\Delta f)$, $1/f^3$ corner, FoM) and exact $O(1)$ adjoint.
//!
//! Implements the exact Demir–Mehrotra–Roychowdhury PPV formulation on top of
//! [`AutonomousHbPlan`]:
//!
//! 1. **Zero extra LU factorizations**: reuses the converged diagonal phase-anchor
//!    bordered factorization $A = J_X + \beta\, e_{\text{ph}} e_{\text{ph}}^T$;
//! 2. **Left null-vector $z_2$**: 1 real transpose triangular solve $A^T z_2 = e_{\text{ph}}$
//!    followed by exact bi-orthogonal normalization $s_{\text{norm}} = \omega_0^* (z_2^T J_\omega)$
//!    and $v_1(t_m) = M (D^T z_2)_m / s_{\text{norm}}$;
//! 3. **White Lorentzian + modulated $1/f^{E_f}$ flicker**: $O(M \log M)$ Parseval
//!    integration over all noise sources along $X^*(t_m)$, sharing
//!    [`CyclostationaryNoiseModel`] (including EKV [`TemplatedNoiseValues`] /
//!    [`TemplatedNoisePartials`]);
//! 4. **Exact $O(1)$ phase-noise & FoM VJP**: 1 forward triangular solve
//!    $A w_2 = \bar{z}_2$, 1 evaluation of 2nd-order mixed + noise partials,
//!    reactive $\bar{J}_\omega^T \delta J_\omega$ contraction, and 1 autonomous
//!    bordered adjoint solve ($A^T z_1 = \bar{X}_{\text{tot}}$) reusing the SAME
//!    factored $A$ (**0 extra LU factorizations, 0 heap allocations after warm-up**).

use std::cell::RefCell;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::dc_ac_adjoint::{HessProgram, HessTarget};
use crate::dc_nonlinear::NonlinearNetlist;
use crate::dc_simd::RealKernel;
use crate::hb::{mutual_param_slots, param_deriv_factor, resolve_lin};
use crate::hb_auto::{
    AutoStartup, AutoWorker, AutonomousHbConfig, AutonomousHbPlan, AutonomousHbSummary,
};
use crate::hb_pac::ComplexFftPlan;
use crate::hb_pnoise::{
    synthesize_active_nodes_time, CycloNoiseScratch, CyclostationaryNoiseModel,
};
use crate::netlist::{Element, GND};
use crate::CircuitError;

static NEXT_AUTO_PNOISE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug)]
struct SupplyVsrc {
    p_unk: Option<u32>,
    n_unk: Option<u32>,
    branch_unk: u32,
}

/// Configuration for [`AutonomousPnoisePlan`].
#[derive(Clone, Debug)]
pub struct AutonomousPnoiseConfig {
    /// Underlying Autonomous Harmonic Balance configuration.
    pub auto: AutonomousHbConfig,
    /// Noise temperature in Kelvin (default `300.15 K`).
    pub temp_k: f64,
    /// Frequency floor clamping $|\Delta f + n f_0|$ for flicker noise (`1e-3 Hz`).
    pub f_floor: f64,
    /// Optional explicit DC supply `Vsrc` element indices for `P_DC` and `FoM`.
    /// When empty, sums DC power over all netlist `Vsrc` elements.
    pub supply_sources: Vec<usize>,
}

impl Default for AutonomousPnoiseConfig {
    fn default() -> Self {
        Self::new(1.0e9, 7)
    }
}

impl AutonomousPnoiseConfig {
    pub fn new(f0_hint_hz: f64, harmonics: usize) -> Self {
        Self {
            auto: AutonomousHbConfig::new(f0_hint_hz, harmonics),
            temp_k: crate::noise::DEFAULT_TEMP_K,
            f_floor: 1.0e-3,
            supply_sources: Vec::new(),
        }
    }

    pub fn from_auto_config(auto: AutonomousHbConfig) -> Self {
        Self {
            auto,
            temp_k: crate::noise::DEFAULT_TEMP_K,
            f_floor: 1.0e-3,
            supply_sources: Vec::new(),
        }
    }

    pub fn with_phase_unknown(mut self, unknown: u32) -> Self {
        self.auto = self.auto.with_phase_unknown(unknown);
        self
    }

    pub fn with_startup(mut self, startup: AutoStartup) -> Self {
        self.auto = self.auto.with_startup(startup);
        self
    }

    pub fn with_temp_k(mut self, temp_k: f64) -> Self {
        self.temp_k = temp_k;
        self
    }

    pub fn with_f_floor(mut self, f_floor: f64) -> Self {
        self.f_floor = f_floor;
        self
    }

    pub fn with_supply_sources(mut self, sources: Vec<usize>) -> Self {
        self.supply_sources = sources;
        self
    }
}

/// Scalar summary returned by zero-allocation autonomous PPV phase-noise solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutonomousPnoiseSummary {
    pub hb: AutonomousHbSummary,
    /// White Lorentzian phase-diffusion constant `c` (`s^2 / Hz` / `rad^2 * s`).
    pub ppv_norm_c: f64,
    /// $1/f^3$ corner frequency in Hz where flicker phase noise equals white phase noise.
    pub f_corner_1f3_hz: f64,
    /// DC power supplied by `supply_sources` in Watts.
    pub p_dc_w: f64,
    /// Left null-vector residual `||J_X^T z_2||_inf / ||z_2||_inf`.
    pub ppv_null_residual: f64,
    /// Bi-orthogonality error `| (1/M) sum v_1^T q_dot - 1 |`.
    pub biortho_error: f64,
}

/// Full result returned by [`AutonomousPnoisePlan::solve_single`].
#[derive(Clone, Debug)]
pub struct AutonomousPnoiseResult {
    pub summary: AutonomousPnoiseSummary,
    pub spectrum: Vec<f64>,
    pub offsets_hz: Vec<f64>,
    pub pn_linear: Vec<f64>,
    pub dbc_per_hz: Vec<f64>,
    pub white_dbc_per_hz: Vec<f64>,
    pub flicker_dbc_per_hz: Vec<f64>,
    pub fom_db: Vec<f64>,
    pub device_pn: Vec<f64>,
    pub device_names: Vec<String>,
}

/// Per-thread scratch for [`AutonomousPnoisePlan`].
struct AutoPnoiseWorker {
    auto_wk: AutoWorker,
    noise_scratch: CycloNoiseScratch,
    last_pn_plan_id: u64,
    last_pn_valid: bool,
    last_pn_params: Vec<f64>,
    last_pn_summary: Option<AutonomousPnoiseSummary>,
    last_s_norm: f64,
    last_z2_jw: f64,
    last_c_total: f64,
    all_nodes: Vec<u32>,
    v1_time: Vec<f64>,
    gamma: Vec<[f64; 2]>,
    c_dev: Vec<f64>,
    tmp_time: Vec<f64>,
    x_time_full: Vec<f64>,
    params_m: Vec<f64>,
    hess_out: Vec<f64>,
    v_bar_full: Vec<f64>,
    x_bar_tot: Vec<f64>,
    v1_bar_time: Vec<f64>,
    z2_bar: Vec<f64>,
    w2: Vec<f64>,
    jw_bar: Vec<f64>,
    neg_jw_bar: Vec<f64>,
    omega_unit: Vec<f64>,
    w_g: Vec<f64>,
    w_c: Vec<f64>,
    fft_buf: Vec<[f64; 2]>,
    spec_tmp: Vec<f64>,
    kappa: Vec<f64>,
    alpha_j: Vec<f64>,
    z2_spec_buf: Vec<f64>,
    z2_time_cur: Vec<f64>,
    z2_time_reac: Vec<f64>,
    jw_time_unit: Vec<f64>,
    w2_time: Vec<f64>,
    null_res_buf: Vec<f64>,
}

impl AutoPnoiseWorker {
    fn new() -> Self {
        Self {
            auto_wk: AutoWorker::new(),
            noise_scratch: CycloNoiseScratch::default(),
            last_pn_plan_id: 0,
            last_pn_valid: false,
            last_pn_params: Vec::new(),
            last_pn_summary: None,
            last_s_norm: 0.0,
            last_z2_jw: 0.0,
            last_c_total: 0.0,
            all_nodes: Vec::new(),
            v1_time: Vec::new(),
            gamma: Vec::new(),
            c_dev: Vec::new(),
            tmp_time: Vec::new(),
            x_time_full: Vec::new(),
            params_m: Vec::new(),
            hess_out: Vec::new(),
            v_bar_full: Vec::new(),
            x_bar_tot: Vec::new(),
            v1_bar_time: Vec::new(),
            z2_bar: Vec::new(),
            w2: Vec::new(),
            jw_bar: Vec::new(),
            neg_jw_bar: Vec::new(),
            omega_unit: Vec::new(),
            w_g: Vec::new(),
            w_c: Vec::new(),
            fft_buf: Vec::new(),
            spec_tmp: Vec::new(),
            kappa: Vec::new(),
            alpha_j: Vec::new(),
            z2_spec_buf: Vec::new(),
            z2_time_cur: Vec::new(),
            z2_time_reac: Vec::new(),
            jw_time_unit: Vec::new(),
            w2_time: Vec::new(),
            null_res_buf: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        model: &CyclostationaryNoiseModel,
        n: usize,
        k: usize,
        m: usize,
        h: usize,
        n_hb: usize,
        n_params: usize,
        n_nl_specs: usize,
        n_dev_ports: usize,
        n_chg_ports: usize,
        n_hess: usize,
        n_off: usize,
    ) {
        self.noise_scratch.ensure(model, m);
        let n_src = model.sources.len().max(1);
        if self.all_nodes.len() < n {
            self.all_nodes = (0..n as u32).collect();
        }
        let grow = |v: &mut Vec<f64>, len: usize| {
            if v.len() < len {
                v.resize(len, 0.0);
            }
        };
        let nm = n * m;
        grow(&mut self.v1_time, nm);
        if self.gamma.len() < n_src * k {
            self.gamma.resize(n_src * k, [0.0, 0.0]);
        }
        grow(&mut self.c_dev, n_src);
        grow(&mut self.tmp_time, m);
        grow(&mut self.x_time_full, m * n);
        grow(&mut self.params_m, m * n_params.max(1));
        grow(&mut self.hess_out, (m * n_hess).max(n_params).max(1));
        grow(&mut self.v_bar_full, nm);
        grow(&mut self.x_bar_tot, n_hb);
        grow(&mut self.v1_bar_time, nm);
        grow(&mut self.z2_bar, n_hb);
        grow(&mut self.w2, n_hb);
        grow(&mut self.jw_bar, n_hb);
        grow(&mut self.neg_jw_bar, n_hb);
        if self.omega_unit.len() < h + 1 {
            self.omega_unit.resize(h + 1, 0.0);
            for kk in 1..=h {
                self.omega_unit[kk] = kk as f64;
            }
        }
        grow(&mut self.w_g, n_dev_ports.max(1) * m);
        grow(&mut self.w_c, n_chg_ports.max(1) * m);
        if self.fft_buf.len() < m {
            self.fft_buf.resize(m, [0.0, 0.0]);
        }
        grow(&mut self.spec_tmp, k);
        grow(&mut self.kappa, n_src * k);
        grow(&mut self.alpha_j, n_off.max(1));
        grow(&mut self.z2_spec_buf, k);
        grow(&mut self.z2_time_cur, n_nl_specs.max(1) * m);
        grow(&mut self.z2_time_reac, n_nl_specs.max(1) * m);
        grow(&mut self.jw_time_unit, n_nl_specs.max(1) * m);
        grow(&mut self.w2_time, nm);
        grow(&mut self.null_res_buf, n_hb);
        grow(&mut self.last_pn_params, n_params.max(1));
    }
}

thread_local! {
    static AUTO_PNOISE_WORKER: RefCell<AutoPnoiseWorker> = RefCell::new(AutoPnoiseWorker::new());
}

fn with_worker<T>(f: impl FnOnce(&mut AutoPnoiseWorker) -> T) -> T {
    AUTO_PNOISE_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

/// Compiled Autonomous Oscillator PPV Phase-Noise engine with exact $O(1)$ VJP.
#[derive(Clone)]
pub struct AutonomousPnoisePlan {
    pn_id: u64,
    auto: AutonomousHbPlan,
    noise: CyclostationaryNoiseModel,
    hess: HessProgram,
    cfft: ComplexFftPlan,
    cfg: AutonomousPnoiseConfig,
    supplies: Vec<SupplyVsrc>,
    device_port_base: Vec<u32>,
    charge_port_base: Vec<u32>,
    dev_port_of_spec: Vec<Vec<u32>>,
    chg_port_of_spec: Vec<Vec<u32>>,
    n_dev_ports: usize,
    n_chg_ports: usize,
}

impl AutonomousPnoisePlan {
    /// Compiles an autonomous oscillator PPV phase-noise plan from `netlist` and `config`.
    pub fn compile(
        netlist: &NonlinearNetlist,
        config: &AutonomousPnoiseConfig,
    ) -> Result<Self, CircuitError> {
        let auto = AutonomousHbPlan::compile(netlist, &config.auto)?;
        let temp_k = if config.temp_k.is_finite() && config.temp_k > 0.0 {
            config.temp_k
        } else {
            crate::noise::DEFAULT_TEMP_K
        };
        let noise = CyclostationaryNoiseModel::compile(netlist, temp_k)?;
        let hess = HessProgram::compile_for_netlist(netlist)?;
        let m = auto.hb_plan().num_samples();
        let cfft = ComplexFftPlan::new(m);

        let mut supplies = Vec::new();
        let elements = netlist.net().elements();
        if config.supply_sources.is_empty() {
            for elem in elements {
                if let Element::Vsrc { p, n, branch, .. } = *elem {
                    supplies.push(SupplyVsrc {
                        p_unk: netlist.net().node_unknown(p).map(|u| u as u32),
                        n_unk: netlist.net().node_unknown(n).map(|u| u as u32),
                        branch_unk: netlist.net().branch_unknown(branch) as u32,
                    });
                }
            }
        } else {
            for &idx in &config.supply_sources {
                let Some(Element::Vsrc { p, n, branch, .. }) = elements.get(idx) else {
                    return Err(CircuitError::Shape(format!(
                        "supply_sources element {idx} is not a Vsrc"
                    )));
                };
                supplies.push(SupplyVsrc {
                    p_unk: netlist.net().node_unknown(*p).map(|u| u as u32),
                    n_unk: netlist.net().node_unknown(*n).map(|u| u as u32),
                    branch_unk: netlist.net().branch_unknown(*branch) as u32,
                });
            }
        }

        let mut device_port_base = Vec::with_capacity(netlist.devices().len() + 1);
        let mut dev_idx = 0u32;
        for dev in netlist.devices() {
            device_port_base.push(dev_idx);
            dev_idx += dev.ports.len() as u32;
        }
        device_port_base.push(dev_idx);

        let mut charge_port_base = Vec::with_capacity(netlist.charges().len() + 1);
        let mut chg_idx = 0u32;
        for chg in netlist.charges() {
            charge_port_base.push(chg_idx);
            chg_idx += chg.ports.len() as u32;
        }
        charge_port_base.push(chg_idx);

        let n_devs = netlist.devices().len();
        let hb = auto.hb_plan();
        let mut dev_port_of_spec = Vec::with_capacity(n_devs);
        let mut chg_port_of_spec = Vec::with_capacity(netlist.charges().len());
        for (si, spec) in hb.nl_specs().iter().enumerate() {
            if !spec.reactive {
                let base = device_port_base[si];
                dev_port_of_spec.push((0..spec.ports.len() as u32).map(|j| base + j).collect());
            } else {
                let qi = si - n_devs;
                let base = charge_port_base[qi];
                chg_port_of_spec.push((0..spec.ports.len() as u32).map(|j| base + j).collect());
            }
        }

        Ok(Self {
            pn_id: NEXT_AUTO_PNOISE_ID.fetch_add(1, Ordering::Relaxed),
            auto,
            noise,
            hess,
            cfft,
            cfg: config.clone(),
            supplies,
            device_port_base,
            charge_port_base,
            dev_port_of_spec,
            chg_port_of_spec,
            n_dev_ports: dev_idx as usize,
            n_chg_ports: chg_idx as usize,
        })
    }

    #[inline]
    pub fn unknowns(&self) -> usize {
        self.auto.unknowns()
    }

    #[inline]
    pub fn harmonics(&self) -> usize {
        self.auto.harmonics()
    }

    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.auto.spectrum_len()
    }

    #[inline]
    pub fn total_unknowns(&self) -> usize {
        self.auto.total_unknowns()
    }

    #[inline]
    pub fn n_params(&self) -> usize {
        self.auto.n_params()
    }

    pub fn param_names(&self) -> &[String] {
        self.auto.param_names()
    }

    #[inline]
    pub fn num_noise_sources(&self) -> usize {
        self.noise.num_sources()
    }

    pub fn device_names(&self) -> Vec<&str> {
        self.noise.source_names()
    }

    pub fn auto_hb_plan(&self) -> &AutonomousHbPlan {
        &self.auto
    }

    pub(crate) fn noise_model(&self) -> &CyclostationaryNoiseModel {
        &self.noise
    }

    pub(crate) fn config(&self) -> &AutonomousPnoiseConfig {
        &self.cfg
    }

    fn check_forward_buffers(
        &self,
        params: &[f64],
        offsets_hz: &[f64],
        out_spectrum: &[f64],
        out_pn_linear: &[f64],
        out_dbc: &[f64],
        out_white_dbc: &[f64],
        out_flicker_dbc: &[f64],
        out_fom_db: &[f64],
        out_device_pn: Option<&[f64]>,
    ) -> Result<(), CircuitError> {
        let n_params = self.n_params();
        if params.len() != n_params {
            return Err(CircuitError::Shape(format!(
                "expected {n_params} params, got {}",
                params.len()
            )));
        }
        let n_hb = self.total_unknowns();
        if !out_spectrum.is_empty() && out_spectrum.len() < n_hb {
            return Err(CircuitError::Shape("out_spectrum too short".into()));
        }
        let noff = offsets_hz.len();
        for (idx, &f) in offsets_hz.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "offset frequency {idx} ({f}) must be finite and positive"
                )));
            }
        }
        if out_pn_linear.len() < noff {
            return Err(CircuitError::Shape("out_pn_linear too short".into()));
        }
        if !out_dbc.is_empty() && out_dbc.len() < noff {
            return Err(CircuitError::Shape("out_dbc too short".into()));
        }
        if !out_white_dbc.is_empty() && out_white_dbc.len() < noff {
            return Err(CircuitError::Shape("out_white_dbc too short".into()));
        }
        if !out_flicker_dbc.is_empty() && out_flicker_dbc.len() < noff {
            return Err(CircuitError::Shape("out_flicker_dbc too short".into()));
        }
        if !out_fom_db.is_empty() && out_fom_db.len() < noff {
            return Err(CircuitError::Shape("out_fom_db too short".into()));
        }
        if let Some(dp) = out_device_pn {
            if dp.len() < noff * self.noise.sources.len() {
                return Err(CircuitError::Shape("out_device_pn too short".into()));
            }
        }
        Ok(())
    }

    /// Computes PPV, noise trajectories, `c_dev`, `gamma`, and `AutonomousPnoiseSummary`
    /// inside `wk` from the converged `wk.auto_wk` state (0 extra LU factorizations).
    fn compute_ppv_and_noise_from_converged(
        &self,
        params: &[f64],
        hb_sum: AutonomousHbSummary,
        wk: &mut AutoPnoiseWorker,
    ) -> Result<AutonomousPnoiseSummary, CircuitError> {
        let hb = self.auto.hb_plan();
        let (n, k, m, h) = (
            self.unknowns(),
            self.spectrum_len(),
            hb.num_samples(),
            self.harmonics(),
        );
        let n_hb = self.total_unknowns();
        let lu = self.auto.auto_lu();
        let n_slots = lu.plan.n_slots;
        let omega0 = hb_sum.omega0;
        let ph_s1 = hb_sum.phase_unknown as usize * k + 2;
        let beta = wk.auto_wk.cached_beta;

        // 1. One real transpose solve: A^T z_2 = e_ph (reusing converged factored A!).
        wk.x_bar_tot[..n_hb].fill(0.0);
        wk.x_bar_tot[ph_s1] = 1.0;
        lu.plan.solve_transpose_into(
            &wk.auto_wk.vals[..n_slots],
            &wk.auto_wk.inv[..n_hb],
            &lu.l_off,
            &lu.l_op,
            &wk.x_bar_tot[..n_hb],
            &mut wk.auto_wk.z2[..n_hb],
            &mut wk.auto_wk.tmp[..n_hb],
        );

        // Dimensionless null-vector residual ||J_X^T z_2||_inf / (||J_X||_max * ||z_2||_inf).
        wk.null_res_buf[..n_hb].fill(0.0);
        let mut j_max = 0.0f64;
        for &(r, c, slot) in &lu.plan.input_map {
            let mut val = wk.auto_wk.vals_orig[slot];
            if r == ph_s1 && c == ph_s1 {
                val -= beta;
            }
            j_max = j_max.max(val.abs());
            wk.null_res_buf[c] += val * wk.auto_wk.z2[r];
        }
        let z2_inf = wk.auto_wk.z2[..n_hb]
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()))
            .max(1e-300);
        let null_res = wk.null_res_buf[..n_hb]
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()))
            / (j_max.max(1e-300) * z2_inf);

        let z2_jw = dot(&wk.auto_wk.z2[..n_hb], &wk.auto_wk.j_omega[..n_hb]);
        let s_norm = omega0 * z2_jw;
        if !s_norm.is_finite() || s_norm.abs() < 1e-300 {
            return Err(CircuitError::Singular);
        }
        let scale_v1 = m as f64 / s_norm;
        let fft = hb.fft_scalar();
        for u in 0..n {
            let dst = &mut wk.v1_time[u * m..(u + 1) * m];
            fft.dft_transpose_to_time(&wk.auto_wk.z2[u * k..(u + 1) * k], dst);
            for v in dst.iter_mut() {
                *v *= scale_v1;
            }
        }

        // Exact Demir bi-orthogonality error: | (1/M) sum_u,m v1(t_m) q_dot(t_m) - 1 |.
        let mut biortho_acc = 0.0f64;
        for u in 0..n {
            fft.idft_to_time(
                &wk.auto_wk.j_omega[u * k..(u + 1) * k],
                &mut wk.tmp_time[..m],
            );
            let v1u = &wk.v1_time[u * m..(u + 1) * m];
            for q in 0..m {
                biortho_acc += v1u[q] * (omega0 * wk.tmp_time[q]);
            }
        }
        let biortho_error = (biortho_acc / m as f64 - 1.0).abs();

        // Evaluate cyclostationary noise sources on active nodes.
        synthesize_active_nodes_time(
            fft,
            &wk.auto_wk.x[..n_hb],
            &self.noise.active_nodes,
            n,
            k,
            m,
            &mut wk.x_time_full,
        );
        self.noise
            .eval_time_values_into(params, &wk.x_time_full, n, m, &mut wk.noise_scratch)?;

        let inv_m = 1.0 / m as f64;
        let mut c_total = 0.0f64;
        for (e, src) in self.noise.sources.iter().enumerate() {
            let sbase = e * m;
            let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
            let mut ce = 0.0f64;
            match (src.p_unk, src.n_unk) {
                (Some(pu), Some(nu)) => {
                    let vp = &wk.v1_time[pu as usize * m..][..m];
                    let vn = &wk.v1_time[nu as usize * m..][..m];
                    for q in 0..m {
                        let dv = vp[q] - vn[q];
                        ce += dv * dv * sw[q];
                    }
                }
                (Some(pu), None) => {
                    let vp = &wk.v1_time[pu as usize * m..][..m];
                    for q in 0..m {
                        let dv = vp[q];
                        ce += dv * dv * sw[q];
                    }
                }
                (None, Some(nu)) => {
                    let vn = &wk.v1_time[nu as usize * m..][..m];
                    for q in 0..m {
                        let dv = -vn[q];
                        ce += dv * dv * sw[q];
                    }
                }
                (None, None) => {}
            }
            ce *= 0.5 * inv_m;
            wk.c_dev[e] = ce;
            c_total += ce;

            let gbase = e * k;
            if src.flicker_zero {
                wk.gamma[gbase..gbase + k].fill([0.0, 0.0]);
            } else {
                let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                let buf = &mut wk.fft_buf[..m];
                match (src.p_unk, src.n_unk) {
                    (Some(pu), Some(nu)) => {
                        let vp = &wk.v1_time[pu as usize * m..][..m];
                        let vn = &wk.v1_time[nu as usize * m..][..m];
                        for q in 0..m {
                            buf[q] = [(vp[q] - vn[q]) * mfl[q], 0.0];
                        }
                    }
                    (Some(pu), None) => {
                        let vp = &wk.v1_time[pu as usize * m..][..m];
                        for q in 0..m {
                            buf[q] = [vp[q] * mfl[q], 0.0];
                        }
                    }
                    (None, Some(nu)) => {
                        let vn = &wk.v1_time[nu as usize * m..][..m];
                        for q in 0..m {
                            buf[q] = [-vn[q] * mfl[q], 0.0];
                        }
                    }
                    (None, None) => buf.fill([0.0, 0.0]),
                }
                self.cfft.transform_unscaled(buf, false);
                for s in 0..k {
                    let ns = s as isize - h as isize;
                    let bin = if ns >= 0 {
                        ns as usize
                    } else {
                        m - (-ns) as usize
                    };
                    wk.gamma[gbase + s] = [buf[bin][0] * inv_m, buf[bin][1] * inv_m];
                }
            }
        }

        let p_dc_w = self.eval_dc_power(&wk.auto_wk.x[..n_hb], k);
        let f_corner = self.solve_1f3_corner(omega0, c_total, wk);

        let summary = AutonomousPnoiseSummary {
            hb: hb_sum,
            ppv_norm_c: c_total,
            f_corner_1f3_hz: f_corner,
            p_dc_w,
            ppv_null_residual: null_res,
            biortho_error,
        };
        wk.last_pn_plan_id = self.pn_id;
        wk.last_pn_valid = true;
        if params.len() > 0 {
            wk.last_pn_params[..params.len()].copy_from_slice(params);
        }
        wk.last_pn_summary = Some(summary);
        wk.last_s_norm = s_norm;
        wk.last_z2_jw = z2_jw;
        wk.last_c_total = c_total;
        Ok(summary)
    }

    fn eval_dc_power(&self, x: &[f64], k: usize) -> f64 {
        let mut p_dc = 0.0f64;
        for sup in &self.supplies {
            let vp = sup.p_unk.map_or(0.0, |u| x[u as usize * k]);
            let vn = sup.n_unk.map_or(0.0, |u| x[u as usize * k]);
            let ib = x[sup.branch_unk as usize * k];
            p_dc += -(vp - vn) * ib;
        }
        p_dc
    }

    fn eval_phase_noise_at_offset(
        &self,
        df: f64,
        omega0: f64,
        c_total: f64,
        wk: &AutoPnoiseWorker,
    ) -> (f64, f64, f64) {
        let h = self.harmonics();
        let k = self.spectrum_len();
        let dw = TAU * df;
        let dw2 = dw * dw;
        let w02 = omega0 * omega0;
        let f0 = omega0 / TAU;
        let f_floor = self.cfg.f_floor.max(1e-12);
        let lor_base = 0.5 * w02 * c_total;
        let lw = (w02 * c_total) / (lor_base * lor_base + dw2);

        let mut lfl = 0.0f64;
        let pre_fl = 0.5 * w02 / dw2;
        for (e, src) in self.noise.sources.iter().enumerate() {
            if src.flicker_zero {
                continue;
            }
            let gbase = e * k;
            let mut sum_e = 0.0f64;
            for s in 0..k {
                let ns = s as isize - h as isize;
                let gm = wk.gamma[gbase + s];
                let gm2 = gm[0] * gm[0] + gm[1] * gm[1];
                if gm2 == 0.0 {
                    continue;
                }
                let f_eff = (df + ns as f64 * f0).abs().max(f_floor);
                sum_e += gm2 / f_eff.powf(src.ef);
            }
            lfl += pre_fl * sum_e;
        }
        (lw + lfl, lw, lfl)
    }

    fn solve_1f3_corner(&self, omega0: f64, c_total: f64, wk: &AutoPnoiseWorker) -> f64 {
        if !(c_total > 0.0) || self.noise.sources.iter().all(|s| s.flicker_zero) {
            return 0.0;
        }
        let has_nonzero_gamma = self.noise.sources.iter().enumerate().any(|(e, src)| {
            !src.flicker_zero
                && wk.gamma[e * self.spectrum_len()..(e + 1) * self.spectrum_len()]
                    .iter()
                    .any(|g| g[0] != 0.0 || g[1] != 0.0)
        });
        if !has_nonzero_gamma {
            return 0.0;
        }

        let eval_diff = |df: f64| -> f64 {
            let (_, lw, lfl) = self.eval_phase_noise_at_offset(df, omega0, c_total, wk);
            lfl - lw
        };
        let lo = self.cfg.f_floor.max(1e-3);
        let hi_max = (omega0 / TAU) * 0.49;
        if lo >= hi_max {
            return 0.0;
        }
        let mut hi = lo;
        if eval_diff(lo) <= 0.0 {
            return 0.0;
        }
        for _ in 0..80 {
            hi = (hi * 2.0).min(hi_max);
            if eval_diff(hi) <= 0.0 {
                break;
            }
            if hi >= hi_max {
                return hi_max;
            }
        }
        let mut llo = lo.ln();
        let mut lhi = hi.ln();
        for _ in 0..56 {
            let mid = 0.5 * (llo + lhi);
            if eval_diff(mid.exp()) > 0.0 {
                llo = mid;
            } else {
                lhi = mid;
            }
        }
        (0.5 * (llo + lhi)).exp()
    }

    #[allow(clippy::too_many_arguments)]
    fn write_forward_outputs(
        &self,
        summary: AutonomousPnoiseSummary,
        offsets_hz: &[f64],
        wk: &AutoPnoiseWorker,
        out_spectrum: &mut [f64],
        out_pn_linear: &mut [f64],
        out_dbc: &mut [f64],
        out_white_dbc: &mut [f64],
        out_flicker_dbc: &mut [f64],
        out_fom_db: &mut [f64],
        mut out_device_pn: Option<&mut [f64]>,
    ) {
        let n_hb = self.total_unknowns();
        if !out_spectrum.is_empty() {
            out_spectrum[..n_hb].copy_from_slice(&wk.auto_wk.x[..n_hb]);
        }
        let omega0 = summary.hb.omega0;
        let f0 = summary.hb.f_osc_hz;
        let h = self.harmonics();
        let k = self.spectrum_len();
        let n_src = self.noise.sources.len();
        let c_total = summary.ppv_norm_c;
        let lor_base = 0.5 * omega0 * omega0 * c_total;
        let w02 = omega0 * omega0;
        let f_floor = self.cfg.f_floor.max(1e-12);
        let p_dc_mw = summary.p_dc_w / 1.0e-3;
        let p_term = if p_dc_mw > 0.0 {
            10.0 * p_dc_mw.log10()
        } else {
            0.0
        };

        for (ji, &df) in offsets_hz.iter().enumerate() {
            let (ltot, lw, lfl) = self.eval_phase_noise_at_offset(df, omega0, c_total, wk);
            let l_dbc = 10.0 * ltot.max(1e-300).log10();
            out_pn_linear[ji] = ltot;
            if !out_dbc.is_empty() {
                out_dbc[ji] = l_dbc;
            }
            if !out_white_dbc.is_empty() {
                out_white_dbc[ji] = 10.0 * lw.max(1e-300).log10();
            }
            if !out_flicker_dbc.is_empty() {
                out_flicker_dbc[ji] = 10.0 * lfl.max(1e-300).log10();
            }
            if !out_fom_db.is_empty() {
                out_fom_db[ji] = -l_dbc + 20.0 * (f0 / df).log10() - p_term;
            }
            if let Some(ref mut dp) = out_device_pn {
                let dw = TAU * df;
                let dw2 = dw * dw;
                let w_denom = lor_base * lor_base + dw2;
                let pre_fl = 0.5 * w02 / dw2;
                for (e, src) in self.noise.sources.iter().enumerate() {
                    let lw_e = (w02 * wk.c_dev[e]) / w_denom;
                    let mut lfl_e = 0.0f64;
                    if !src.flicker_zero {
                        let gbase = e * k;
                        for s in 0..k {
                            let ns = s as isize - h as isize;
                            let gm = wk.gamma[gbase + s];
                            let gm2 = gm[0] * gm[0] + gm[1] * gm[1];
                            if gm2 != 0.0 {
                                let f_eff = (df + ns as f64 * f0).abs().max(f_floor);
                                lfl_e += pre_fl * gm2 / f_eff.powf(src.ef);
                            }
                        }
                    }
                    dp[ji * n_src + e] = lw_e + lfl_e;
                }
            }
        }
    }

    fn ensure_solved_and_ppv_into_worker(
        &self,
        params: &[f64],
        warm_from_cache: bool,
        wk: &mut AutoPnoiseWorker,
    ) -> Result<AutonomousPnoiseSummary, CircuitError> {
        let hb = self.auto.hb_plan();
        let (n, k, m, h) = (
            self.unknowns(),
            self.spectrum_len(),
            hb.num_samples(),
            self.harmonics(),
        );
        let n_hb = self.total_unknowns();
        self.auto.ensure_worker_buffers(&mut wk.auto_wk);
        wk.ensure(
            &self.noise,
            n,
            k,
            m,
            h,
            n_hb,
            self.n_params(),
            hb.nl_specs().len(),
            self.n_dev_ports,
            self.n_chg_ports,
            self.hess.len(),
            1,
        );

        let same_pn = wk.last_pn_valid
            && wk.last_pn_plan_id == self.pn_id
            && wk.auto_wk.matches_cache(self.auto.plan_id(), params)
            && wk.last_pn_params[..params.len()] == *params;
        if same_pn {
            if let Some(summary) = wk.last_pn_summary {
                return Ok(summary);
            }
        }

        let hb_sum = self
            .auto
            .solve_into_worker(params, warm_from_cache, &mut wk.auto_wk)?;
        if !hb_sum.converged {
            return Err(CircuitError::Singular);
        }
        self.compute_ppv_and_noise_from_converged(params, hb_sum, wk)
    }

    /// Zero-allocation forward PPV phase-noise solve at `params` and `offsets_hz`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_into(
        &self,
        params: &[f64],
        offsets_hz: &[f64],
        out_spectrum: &mut [f64],
        out_pn_linear: &mut [f64],
        out_dbc: &mut [f64],
        out_white_dbc: &mut [f64],
        out_flicker_dbc: &mut [f64],
        out_fom_db: &mut [f64],
        out_device_pn: Option<&mut [f64]>,
    ) -> Result<AutonomousPnoiseSummary, CircuitError> {
        self.check_forward_buffers(
            params,
            offsets_hz,
            out_spectrum,
            out_pn_linear,
            out_dbc,
            out_white_dbc,
            out_flicker_dbc,
            out_fom_db,
            out_device_pn.as_deref(),
        )?;
        with_worker(|wk| {
            let summary = self.ensure_solved_and_ppv_into_worker(params, false, wk)?;
            self.write_forward_outputs(
                summary,
                offsets_hz,
                wk,
                out_spectrum,
                out_pn_linear,
                out_dbc,
                out_white_dbc,
                out_flicker_dbc,
                out_fom_db,
                out_device_pn,
            );
            Ok(summary)
        })
    }

    /// Warm-started forward PPV solve starting from `(f0_guess_hz, x_init)` with 0 allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_guess_into(
        &self,
        params: &[f64],
        f0_guess_hz: f64,
        x_init: &[f64],
        phase_unknown: Option<u32>,
        offsets_hz: &[f64],
        out_spectrum: &mut [f64],
        out_pn_linear: &mut [f64],
        out_dbc: &mut [f64],
        out_white_dbc: &mut [f64],
        out_flicker_dbc: &mut [f64],
        out_fom_db: &mut [f64],
        out_device_pn: Option<&mut [f64]>,
    ) -> Result<AutonomousPnoiseSummary, CircuitError> {
        if x_init.len() != self.total_unknowns() || !(f0_guess_hz.is_finite() && f0_guess_hz > 0.0)
        {
            return Err(CircuitError::Shape("invalid PSS initial guess".into()));
        }
        self.check_forward_buffers(
            params,
            offsets_hz,
            out_spectrum,
            out_pn_linear,
            out_dbc,
            out_white_dbc,
            out_flicker_dbc,
            out_fom_db,
            out_device_pn.as_deref(),
        )?;
        with_worker(|wk| {
            let hb = self.auto.hb_plan();
            wk.ensure(
                &self.noise,
                self.unknowns(),
                self.spectrum_len(),
                hb.num_samples(),
                self.harmonics(),
                self.total_unknowns(),
                self.n_params(),
                hb.nl_specs().len(),
                self.n_dev_ports,
                self.n_chg_ports,
                self.hess.len(),
                offsets_hz.len(),
            );
            let hb_sum = self.auto.solve_with_guess_into_worker(
                params,
                f0_guess_hz,
                x_init,
                phase_unknown,
                &mut wk.auto_wk,
            )?;
            if !hb_sum.converged {
                return Err(CircuitError::Singular);
            }
            let summary = self.compute_ppv_and_noise_from_converged(params, hb_sum, wk)?;
            self.write_forward_outputs(
                summary,
                offsets_hz,
                wk,
                out_spectrum,
                out_pn_linear,
                out_dbc,
                out_white_dbc,
                out_flicker_dbc,
                out_fom_db,
                out_device_pn,
            );
            Ok(summary)
        })
    }

    /// Allocating convenience wrapper returning [`AutonomousPnoiseResult`].
    pub fn solve_single(
        &self,
        params: &[f64],
        offsets_hz: &[f64],
    ) -> Result<AutonomousPnoiseResult, CircuitError> {
        let noff = offsets_hz.len();
        let n_src = self.noise.sources.len();
        let mut spectrum = vec![0.0; self.total_unknowns()];
        let mut pn_linear = vec![0.0; noff];
        let mut dbc_per_hz = vec![0.0; noff];
        let mut white_dbc_per_hz = vec![0.0; noff];
        let mut flicker_dbc_per_hz = vec![0.0; noff];
        let mut fom_db = vec![0.0; noff];
        let mut device_pn = vec![0.0; noff * n_src];
        let summary = self.solve_into(
            params,
            offsets_hz,
            &mut spectrum,
            &mut pn_linear,
            &mut dbc_per_hz,
            &mut white_dbc_per_hz,
            &mut flicker_dbc_per_hz,
            &mut fom_db,
            Some(&mut device_pn),
        )?;
        Ok(AutonomousPnoiseResult {
            summary,
            spectrum,
            offsets_hz: offsets_hz.to_vec(),
            pn_linear,
            dbc_per_hz,
            white_dbc_per_hz,
            flicker_dbc_per_hz,
            fom_db,
            device_pn,
            device_names: self
                .device_names()
                .into_iter()
                .map(str::to_string)
                .collect(),
        })
    }

    /// Sequential warm-started tuning sweep returning `f_osc` and `dbc_per_hz[ci * n_off ..]`
    /// (and optional `fom_db`) across `n_corners`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_sweep_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        offsets_hz: &[f64],
        out_f_osc_hz: &mut [f64],
        out_dbc: &mut [f64],
        mut out_fom_db: Option<&mut [f64]>,
    ) -> Result<usize, CircuitError> {
        let n_params = self.n_params();
        let noff = offsets_hz.len();
        if corners.len() < n_corners * n_params
            || out_f_osc_hz.len() < n_corners
            || out_dbc.len() < n_corners * noff
        {
            return Err(CircuitError::Shape("pnoise sweep buffer too short".into()));
        }
        if let Some(ref fm) = out_fom_db {
            if fm.len() < n_corners * noff {
                return Err(CircuitError::Shape("out_fom_db too short".into()));
            }
        }
        let mut converged_count = 0usize;
        with_worker(|wk| -> Result<(), CircuitError> {
            let hb = self.auto.hb_plan();
            wk.ensure(
                &self.noise,
                self.unknowns(),
                self.spectrum_len(),
                hb.num_samples(),
                self.harmonics(),
                self.total_unknowns(),
                n_params,
                hb.nl_specs().len(),
                self.n_dev_ports,
                self.n_chg_ports,
                self.hess.len(),
                noff,
            );
            for ci in 0..n_corners {
                let row = &corners[ci * n_params..(ci + 1) * n_params];
                let summary = self.ensure_solved_and_ppv_into_worker(row, ci > 0, wk)?;
                if summary.hb.converged {
                    converged_count += 1;
                }
                out_f_osc_hz[ci] = summary.hb.f_osc_hz;
                let omega0 = summary.hb.omega0;
                let f0 = summary.hb.f_osc_hz;
                let c_total = summary.ppv_norm_c;
                let p_dc_mw = summary.p_dc_w / 1.0e-3;
                let p_term = if p_dc_mw > 0.0 {
                    10.0 * p_dc_mw.log10()
                } else {
                    0.0
                };
                let dst_dbc = &mut out_dbc[ci * noff..(ci + 1) * noff];
                for (ji, &df) in offsets_hz.iter().enumerate() {
                    let (ltot, _, _) = self.eval_phase_noise_at_offset(df, omega0, c_total, wk);
                    let l_dbc = 10.0 * ltot.max(1e-300).log10();
                    dst_dbc[ji] = l_dbc;
                    if let Some(ref mut fm) = out_fom_db {
                        fm[ci * noff + ji] = -l_dbc + 20.0 * (f0 / df).log10() - p_term;
                    }
                }
            }
            Ok(())
        })?;
        Ok(converged_count)
    }

    /// Exact $O(1)$ total-derivative VJP for arbitrary scalar loss
    /// $L\big(\mathcal{L}(\Delta f_j),\, \mathcal{L}_{\text{dBc/Hz}}(\Delta f_j),\, \text{FoM}(\Delta f_j),\, f_{\text{osc}},\, X^*\big)$
    /// with **zero extra LU factorizations** (reuses converged $A$) and **zero heap
    /// allocations** once warm.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pnoise_vjp_into(
        &self,
        params: &[f64],
        offsets_hz: &[f64],
        pn_linear_cot: &[f64],
        dbc_cot: Option<&[f64]>,
        fom_cot: Option<&[f64]>,
        f_osc_cot: f64,
        x_bar: Option<&[f64]>,
        out_spectrum: &mut [f64],
        out_pn_linear: &mut [f64],
        out_dbc: &mut [f64],
        out_fom_db: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<AutonomousPnoiseSummary, CircuitError> {
        let n_params = self.n_params();
        let noff = offsets_hz.len();
        let n_hb = self.total_unknowns();
        if params.len() != n_params {
            return Err(CircuitError::Shape("params length mismatch".into()));
        }
        if pn_linear_cot.len() < noff || out_pn_linear.len() < noff {
            return Err(CircuitError::Shape("pn_linear buffers too short".into()));
        }
        if let Some(c) = dbc_cot {
            if c.len() < noff {
                return Err(CircuitError::Shape("dbc_cot too short".into()));
            }
        }
        if let Some(c) = fom_cot {
            if c.len() < noff {
                return Err(CircuitError::Shape("fom_cot too short".into()));
            }
        }
        if let Some(xb) = x_bar {
            if xb.len() != n_hb {
                return Err(CircuitError::Shape("x_bar length mismatch".into()));
            }
        }
        if !out_dbc.is_empty() && out_dbc.len() < noff {
            return Err(CircuitError::Shape("out_dbc too short".into()));
        }
        if !out_fom_db.is_empty() && out_fom_db.len() < noff {
            return Err(CircuitError::Shape("out_fom_db too short".into()));
        }
        if out_grads.len() < n_params {
            return Err(CircuitError::Shape("out_grads too short".into()));
        }

        for (idx, &f) in offsets_hz.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "offset frequency {idx} must be finite and positive"
                )));
            }
        }

        out_grads[..n_params].fill(0.0);
        let hb = self.auto.hb_plan();
        let (n, k, m, h) = (
            self.unknowns(),
            self.spectrum_len(),
            hb.num_samples(),
            self.harmonics(),
        );
        let inv_m = 1.0 / m as f64;
        let inv_ln10 = 1.0 / std::f64::consts::LN_10;
        let inv_ln10_10 = 10.0 * inv_ln10;
        let f_floor = self.cfg.f_floor.max(1e-12);

        with_worker(|wk| {
            wk.ensure(
                &self.noise,
                n,
                k,
                m,
                h,
                n_hb,
                n_params,
                hb.nl_specs().len(),
                self.n_dev_ports,
                self.n_chg_ports,
                self.hess.len(),
                noff,
            );
            // Warm from last solve if params changed slightly (or reuse exact cache).
            let summary = self.ensure_solved_and_ppv_into_worker(params, true, wk)?;
            self.write_forward_outputs(
                summary,
                offsets_hz,
                wk,
                out_spectrum,
                out_pn_linear,
                out_dbc,
                &mut [],
                &mut [],
                out_fom_db,
                None,
            );

            if n_params == 0 {
                return Ok(summary);
            }

            let omega0 = summary.hb.omega0;
            let f0 = summary.hb.f_osc_hz;
            let w02 = omega0 * omega0;
            let c_total = summary.ppv_norm_c;
            let n_src = self.noise.sources.len();

            // Accumulate offset cotangents -> `(alpha_j, omega_bar_tot, p_dc_bar)`.
            let mut omega_bar_tot = f_osc_cot / TAU;
            let mut p_dc_bar = 0.0f64;
            for ji in 0..noff {
                let ltot = out_pn_linear[ji];
                let mut alpha = pn_linear_cot[ji];
                if let Some(dc) = dbc_cot {
                    if dc[ji] != 0.0 && ltot > 0.0 {
                        alpha += dc[ji] * inv_ln10_10 / ltot;
                    }
                }
                if let Some(fc) = fom_cot {
                    let g = fc[ji];
                    if g != 0.0 {
                        if ltot > 0.0 {
                            alpha -= g * inv_ln10_10 / ltot;
                        }
                        omega_bar_tot += g * 20.0 * inv_ln10 / omega0;
                        if summary.p_dc_w > 0.0 {
                            p_dc_bar -= g * 10.0 * inv_ln10 / summary.p_dc_w;
                        }
                    }
                }
                wk.alpha_j[ji] = alpha;
            }

            // Initialize total HB state cotangent `x_bar_tot` with user `x_bar` and `P_DC` terms.
            wk.x_bar_tot[..n_hb].fill(0.0);
            if let Some(xb) = x_bar {
                wk.x_bar_tot[..n_hb].copy_from_slice(xb);
            }
            if p_dc_bar != 0.0 {
                for sup in &self.supplies {
                    let vp = sup.p_unk.map_or(0.0, |u| wk.auto_wk.x[u as usize * k]);
                    let vn = sup.n_unk.map_or(0.0, |u| wk.auto_wk.x[u as usize * k]);
                    let ib = wk.auto_wk.x[sup.branch_unk as usize * k];
                    wk.x_bar_tot[sup.branch_unk as usize * k] -= p_dc_bar * (vp - vn);
                    if let Some(pu) = sup.p_unk {
                        wk.x_bar_tot[pu as usize * k] -= p_dc_bar * ib;
                    }
                    if let Some(nu) = sup.n_unk {
                        wk.x_bar_tot[nu as usize * k] += p_dc_bar * ib;
                    }
                }
            }

            let any_pn_cot = wk.alpha_j[..noff].iter().any(|&a| a != 0.0);
            if !any_pn_cot {
                wk.auto_wk.x_bar_local[..n_hb].copy_from_slice(&wk.x_bar_tot[..n_hb]);
                let x_nonzero = wk.auto_wk.x_bar_local[..n_hb].iter().any(|&v| v != 0.0);
                self.auto.compute_vjp_from_cached(
                    params,
                    Some(x_nonzero),
                    omega_bar_tot * TAU,
                    out_grads,
                    &mut wk.auto_wk,
                )?;
                return Ok(summary);
            }

            // Step 1: Backprop `alpha_j` -> `(c_bar, kappa_{e,n}, omega0_dir)`.
            let mut c_bar = 0.0f64;
            wk.kappa[..n_src * k].fill(0.0);
            let lor_base = 0.5 * w02 * c_total;
            for (ji, &df) in offsets_hz.iter().enumerate() {
                let alpha = wk.alpha_j[ji];
                if alpha == 0.0 {
                    continue;
                }
                let dw = TAU * df;
                let dw2 = dw * dw;
                let u_lor = lor_base * lor_base + dw2;
                let u2 = u_lor * u_lor;
                let num_cw = dw2 - lor_base * lor_base;
                c_bar += alpha * w02 * num_cw / u2;
                omega_bar_tot += alpha * 2.0 * omega0 * c_total * num_cw / u2;

                let pre_fl = 0.5 * w02 / dw2;
                for (e, src) in self.noise.sources.iter().enumerate() {
                    if src.flicker_zero {
                        continue;
                    }
                    let gbase = e * k;
                    for s in 0..k {
                        let ns = s as isize - h as isize;
                        let f_raw = df + ns as f64 * f0;
                        let f_abs = f_raw.abs();
                        let f_eff = f_abs.max(f_floor);
                        let inv_fp = f_eff.powf(-src.ef);
                        let gm = wk.gamma[gbase + s];
                        let gm2 = gm[0] * gm[0] + gm[1] * gm[1];
                        wk.kappa[gbase + s] += alpha * pre_fl * inv_fp;
                        if gm2 > 0.0 {
                            let term = alpha * pre_fl * inv_fp * gm2;
                            omega_bar_tot += 2.0 * term / omega0;
                            if ns != 0 && f_abs > f_floor {
                                omega_bar_tot += -src.ef * term * (ns as f64) / (TAU * f_raw);
                            }
                        }
                    }
                }
            }

            // Step 2: Backprop `(c_bar, kappa_{e,n})` -> `(v1_bar, w_white, w_m_fl)`.
            wk.v1_bar_time[..n * m].fill(0.0);
            wk.noise_scratch.w_white[..n_src.max(1) * m].fill(0.0);
            wk.noise_scratch.w_m_fl[..n_src.max(1) * m].fill(0.0);
            let two_inv_m = 2.0 * inv_m;
            for (e, src) in self.noise.sources.iter().enumerate() {
                let sbase = e * m;
                let gbase = e * k;
                let has_fl =
                    !src.flicker_zero && wk.kappa[gbase..gbase + k].iter().any(|&v| v != 0.0);
                if has_fl {
                    let fbuf = &mut wk.fft_buf[..m];
                    fbuf.fill([0.0, 0.0]);
                    for s in 0..k {
                        let kap = wk.kappa[gbase + s];
                        if kap == 0.0 {
                            continue;
                        }
                        let ns = s as isize - h as isize;
                        let bin = if ns >= 0 {
                            ns as usize
                        } else {
                            m - (-ns) as usize
                        };
                        let gm = wk.gamma[gbase + s];
                        fbuf[bin] = [kap * gm[0], -kap * gm[1]];
                    }
                    self.cfft.transform_unscaled(fbuf, false);
                }

                let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
                let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                for q in 0..m {
                    let dv = match (src.p_unk, src.n_unk) {
                        (Some(pu), Some(nu)) => {
                            wk.v1_time[pu as usize * m + q] - wk.v1_time[nu as usize * m + q]
                        }
                        (Some(pu), None) => wk.v1_time[pu as usize * m + q],
                        (None, Some(nu)) => -wk.v1_time[nu as usize * m + q],
                        (None, None) => 0.0,
                    };
                    wk.noise_scratch.w_white[sbase + q] += 0.5 * c_bar * inv_m * dv * dv;
                    let mut d_dv = c_bar * inv_m * dv * sw[q];
                    if has_fl {
                        let eta_q = two_inv_m * wk.fft_buf[q][0];
                        wk.noise_scratch.w_m_fl[sbase + q] += eta_q * dv;
                        d_dv += eta_q * mfl[q];
                    }
                    if let Some(pu) = src.p_unk {
                        wk.v1_bar_time[pu as usize * m + q] += d_dv;
                    }
                    if let Some(nu) = src.n_unk {
                        wk.v1_bar_time[nu as usize * m + q] -= d_dv;
                    }
                }
            }

            // Step 3: Backprop `v1 = (M / s_norm) D^T z2` -> `(z2_bar, jw_bar, omega_bar)`.
            let s_norm = wk.last_s_norm;
            let z2_jw = wk.last_z2_jw;
            let v1_dot = dot(&wk.v1_bar_time[..n * m], &wk.v1_time[..n * m]);
            omega_bar_tot -= v1_dot / omega0;
            let scale_jw = v1_dot / z2_jw;
            let scale_d = m as f64 / s_norm;
            let fft = hb.fft_scalar();
            for u in 0..n {
                fft.dft_from_time(&wk.v1_bar_time[u * m..(u + 1) * m], &mut wk.spec_tmp[..k]);
                let base = u * k;
                for s in 0..k {
                    wk.z2_bar[base + s] =
                        scale_d * wk.spec_tmp[s] - scale_jw * wk.auto_wk.j_omega[base + s];
                    wk.jw_bar[base + s] = -scale_jw * wk.auto_wk.z2[base + s];
                    wk.neg_jw_bar[base + s] = -wk.jw_bar[base + s];
                }
            }

            // Step 4: One forward triangular solve `A w2 = z2_bar` reusing converged factored `A`.
            let lu = self.auto.auto_lu();
            lu.plan.solve_factored_f64_into(
                &wk.auto_wk.vals[..lu.plan.n_slots],
                &wk.auto_wk.inv[..n_hb],
                &wk.z2_bar[..n_hb],
                &mut wk.w2[..n_hb],
                &mut wk.auto_wk.tmp[..n_hb],
            );

            // Step 5: Contract `-z2^T (dJ_X) w2 + jw_bar^T (dJ_omega)`!
            let z2 = &wk.auto_wk.z2[..n_hb];
            let w2 = &wk.w2[..n_hb];
            for pl in hb.param_lin() {
                let rb = pl.row as usize * k;
                let cb = pl.col as usize * k;
                let mut acc = 0.0f64;
                if !pl.reactive {
                    for s in 0..k {
                        acc += z2[rb + s] * w2[cb + s];
                    }
                } else {
                    for kk in 1..=h {
                        let wk_ = kk as f64 * omega0;
                        acc += wk_
                            * (z2[rb + 2 * kk - 1] * w2[cb + 2 * kk]
                                - z2[rb + 2 * kk] * w2[cb + 2 * kk - 1]);
                    }
                }
                for deriv in &pl.derivs {
                    let dval = param_deriv_factor(deriv, params);
                    out_grads[deriv.param as usize] -= pl.sign * acc * dval;
                }
            }
            for mutual in hb.mutual_lin() {
                let mut slots = [(0u32, 0u8); 6];
                let n_slots = mutual_param_slots(mutual, &mut slots);
                if n_slots == 0 {
                    continue;
                }
                let kk_v = resolve_lin(mutual.k, params);
                let la = resolve_lin(mutual.la, params);
                let lb = resolve_lin(mutual.lb, params);
                let lin_stamps = hb.lin_stamps();
                for &coeff_idx in &[mutual.coeff_ab, mutual.coeff_ba] {
                    let stamp = &lin_stamps[coeff_idx as usize];
                    let rb = stamp.row as usize * k;
                    let cb = stamp.col as usize * k;
                    let mut acc = 0.0f64;
                    for kk in 1..=h {
                        let wk_ = kk as f64 * omega0;
                        acc += wk_
                            * (z2[rb + 2 * kk - 1] * w2[cb + 2 * kk]
                                - z2[rb + 2 * kk] * w2[cb + 2 * kk - 1]);
                    }
                    for &(param, kind) in &slots[..n_slots] {
                        let factor = match kind {
                            0 => (la * lb).max(0.0).sqrt(),
                            1 => 0.5 * kk_v * (lb / la).max(0.0).sqrt(),
                            _ => 0.5 * kk_v * (la / lb).max(0.0).sqrt(),
                        };
                        out_grads[param as usize] += acc * factor;
                    }
                }
            }
            // Frequency derivative `-z2^T (dJ_X^reac / domega0) w2` AND linear `jw_bar^T dJ_omega/dX`.
            for stamp in hb.lin_stamps() {
                if !stamp.reactive {
                    continue;
                }
                let rb = stamp.row as usize * k;
                let cb = stamp.col as usize * k;
                let c = wk.auto_wk.lin_coeff[stamp.coeff_idx as usize];
                let mut acc_w = 0.0f64;
                for kk in 1..=h {
                    let kf = kk as f64;
                    acc_w += kf
                        * (z2[rb + 2 * kk - 1] * w2[cb + 2 * kk]
                            - z2[rb + 2 * kk] * w2[cb + 2 * kk - 1]);
                    wk.x_bar_tot[cb + 2 * kk] += kf * c * wk.jw_bar[rb + 2 * kk - 1];
                    wk.x_bar_tot[cb + 2 * kk - 1] -= kf * c * wk.jw_bar[rb + 2 * kk];
                }
                omega_bar_tot -= c * acc_w;
            }
            // Reactive parameter sensitivity `jw_bar^T (dJ_omega / dp)` across linear/mutual/charge.
            hb.eval_reactive_param_grad_from_lambda_into(
                params,
                &wk.omega_unit[..=h],
                &wk.auto_wk.x[..n_hb],
                &wk.auto_wk.vt,
                &wk.jw_bar[..n_hb],
                out_grads,
            )?;

            // Nonlinear time-domain `w_g`, `w_c`, and `jw_bar^T dJ_omega^nl / dX`.
            wk.v_bar_full[..n * m].fill(0.0);
            if !hb.nl_specs().is_empty() {
                for u in 0..n {
                    fft.idft_to_time(&w2[u * k..(u + 1) * k], &mut wk.w2_time[u * m..(u + 1) * m]);
                }
                wk.w_g[..self.n_dev_ports * m].fill(0.0);
                wk.w_c[..self.n_chg_ports * m].fill(0.0);
                let inv_omega0 = 1.0 / omega0;
                let derivs = hb.derivs();
                let n_devs = self.dev_port_of_spec.len();

                for (si, spec) in hb.nl_specs().iter().enumerate() {
                    if !spec.reactive {
                        wk.z2_spec_buf[..k].fill(0.0);
                        for &(row, sgn) in &spec.rows {
                            let rbase = row as usize * k;
                            for s in 0..k {
                                wk.z2_spec_buf[s] += sgn * z2[rbase + s];
                            }
                        }
                        let zt = &mut wk.z2_time_cur[si * m..(si + 1) * m];
                        fft.dft_transpose_to_time(&wk.z2_spec_buf[..k], zt);

                        for (ji, port) in spec.ports.iter().enumerate() {
                            let slot = self.dev_port_of_spec[si][ji] as usize;
                            let dst = &mut wk.w_g[slot * m..(slot + 1) * m];
                            match (port.cp_unk, port.cn_unk) {
                                (Some(cp), Some(cn)) => {
                                    let wp = &wk.w2_time[cp as usize * m..][..m];
                                    let wn = &wk.w2_time[cn as usize * m..][..m];
                                    for q in 0..m {
                                        dst[q] -= zt[q] * (wp[q] - wn[q]);
                                    }
                                }
                                (Some(cp), None) => {
                                    let wp = &wk.w2_time[cp as usize * m..][..m];
                                    for q in 0..m {
                                        dst[q] -= zt[q] * wp[q];
                                    }
                                }
                                (None, Some(cn)) => {
                                    let wn = &wk.w2_time[cn as usize * m..][..m];
                                    for q in 0..m {
                                        dst[q] += zt[q] * wn[q];
                                    }
                                }
                                (None, None) => {}
                            }
                        }
                    } else {
                        // `Omega(omega0)^T`: `(Omega^T z)_{c_k} = -wk z_{s_k}`, `(Omega^T z)_{s_k} = +wk z_{c_k}`.
                        wk.z2_spec_buf[..k].fill(0.0);
                        for &(row, sgn) in &spec.rows {
                            let rbase = row as usize * k;
                            for kk in 1..=h {
                                let wk_ = kk as f64 * omega0 * sgn;
                                wk.z2_spec_buf[2 * kk - 1] -= wk_ * z2[rbase + 2 * kk];
                                wk.z2_spec_buf[2 * kk] += wk_ * z2[rbase + 2 * kk - 1];
                            }
                        }
                        let zt = &mut wk.z2_time_reac[si * m..(si + 1) * m];
                        fft.dft_transpose_to_time(&wk.z2_spec_buf[..k], zt);

                        // Also transform `Omega_1^T jw_bar` for `jw_bar^T (dJ_omega^nl / dX)`.
                        wk.z2_spec_buf[..k].fill(0.0);
                        for &(row, sgn) in &spec.rows {
                            let rbase = row as usize * k;
                            for kk in 1..=h {
                                let kf = kk as f64 * sgn;
                                wk.z2_spec_buf[2 * kk - 1] -= kf * wk.jw_bar[rbase + 2 * kk];
                                wk.z2_spec_buf[2 * kk] += kf * wk.jw_bar[rbase + 2 * kk - 1];
                            }
                        }
                        let jwt = &mut wk.jw_time_unit[si * m..(si + 1) * m];
                        fft.dft_transpose_to_time(&wk.z2_spec_buf[..k], jwt);

                        for (ji, port) in spec.ports.iter().enumerate() {
                            let slot = self.chg_port_of_spec[si - n_devs][ji] as usize;
                            let dst = &mut wk.w_c[slot * m..(slot + 1) * m];
                            let c_arr = &wk.auto_wk.tout
                                [derivs[port.deriv as usize].out_idx as usize * m..][..m];
                            let mut acc_w = 0.0f64;
                            match (port.cp_unk, port.cn_unk) {
                                (Some(cp), Some(cn)) => {
                                    let cp = cp as usize;
                                    let cn = cn as usize;
                                    for q in 0..m {
                                        let dw_q = wk.w2_time[cp * m + q] - wk.w2_time[cn * m + q];
                                        dst[q] -= zt[q] * dw_q;
                                        acc_w += (zt[q] * inv_omega0) * c_arr[q] * dw_q;
                                        let jvc = jwt[q] * c_arr[q];
                                        wk.v_bar_full[cp * m + q] += jvc;
                                        wk.v_bar_full[cn * m + q] -= jvc;
                                    }
                                }
                                (Some(cp), None) => {
                                    let cp = cp as usize;
                                    for q in 0..m {
                                        let dw_q = wk.w2_time[cp * m + q];
                                        dst[q] -= zt[q] * dw_q;
                                        acc_w += (zt[q] * inv_omega0) * c_arr[q] * dw_q;
                                        wk.v_bar_full[cp * m + q] += jwt[q] * c_arr[q];
                                    }
                                }
                                (None, Some(cn)) => {
                                    let cn = cn as usize;
                                    for q in 0..m {
                                        let dw_q = -wk.w2_time[cn * m + q];
                                        dst[q] -= zt[q] * dw_q;
                                        acc_w += (zt[q] * inv_omega0) * c_arr[q] * dw_q;
                                        wk.v_bar_full[cn * m + q] -= jwt[q] * c_arr[q];
                                    }
                                }
                                (None, None) => {}
                            }
                            omega_bar_tot -= acc_w;
                        }
                    }
                }

                // 1 evaluation of 2nd-order mixed partials across `M` samples of `X*(t_m)`.
                let n_hess = self.hess.len();
                if n_hess > 0 {
                    synthesize_active_nodes_time(
                        fft,
                        &wk.auto_wk.x[..n_hb],
                        hb.nl_nodes(),
                        n,
                        k,
                        m,
                        &mut wk.x_time_full,
                    );
                    for q in 0..m {
                        wk.params_m[q * n_params..(q + 1) * n_params].copy_from_slice(params);
                    }
                    self.hess.eval_block(
                        &wk.x_time_full[..m * n],
                        &wk.params_m[..m * n_params],
                        m,
                        n_params,
                        RealKernel::Scalar,
                        &mut wk.hess_out[..m * n_hess],
                    )?;
                    let unk = &self.noise.node_to_unk;
                    for q in 0..m {
                        let h_row = &wk.hess_out[q * n_hess..(q + 1) * n_hess];
                        for (e, entry) in self.hess.entries.iter().enumerate() {
                            let val = h_row[e];
                            if val == 0.0 {
                                continue;
                            }
                            match entry.target {
                                HessTarget::StateCurrent { device, j, l } => {
                                    let base = self.device_port_base[device as usize] as usize;
                                    let wj = wk.w_g[(base + j as usize) * m + q];
                                    let wl = wk.w_g[(base + l as usize) * m + q];
                                    if wj != 0.0 {
                                        let (cp, cn) =
                                            self.hess.device_ports[device as usize][l as usize];
                                        add_full_node_wt(
                                            unk,
                                            &mut wk.v_bar_full,
                                            m,
                                            q,
                                            cp,
                                            cn,
                                            wj * val,
                                        );
                                    }
                                    if l > j && wl != 0.0 {
                                        let (cp, cn) =
                                            self.hess.device_ports[device as usize][j as usize];
                                        add_full_node_wt(
                                            unk,
                                            &mut wk.v_bar_full,
                                            m,
                                            q,
                                            cp,
                                            cn,
                                            wl * val,
                                        );
                                    }
                                }
                                HessTarget::StateCharge { charge, j, l } => {
                                    let base = self.charge_port_base[charge as usize] as usize;
                                    let wj = wk.w_c[(base + j as usize) * m + q];
                                    let wl = wk.w_c[(base + l as usize) * m + q];
                                    if wj != 0.0 {
                                        let (cp, cn) =
                                            self.hess.charge_ports[charge as usize][l as usize];
                                        add_full_node_wt(
                                            unk,
                                            &mut wk.v_bar_full,
                                            m,
                                            q,
                                            cp,
                                            cn,
                                            wj * val,
                                        );
                                    }
                                    if l > j && wl != 0.0 {
                                        let (cp, cn) =
                                            self.hess.charge_ports[charge as usize][j as usize];
                                        add_full_node_wt(
                                            unk,
                                            &mut wk.v_bar_full,
                                            m,
                                            q,
                                            cp,
                                            cn,
                                            wl * val,
                                        );
                                    }
                                }
                                HessTarget::MixedCurrent { device, j, param } => {
                                    let base = self.device_port_base[device as usize] as usize;
                                    let wj = wk.w_g[(base + j as usize) * m + q];
                                    out_grads[param as usize] += wj * val * entry.scale;
                                }
                                HessTarget::MixedCharge { charge, j, param } => {
                                    let base = self.charge_port_base[charge as usize] as usize;
                                    let wj = wk.w_c[(base + j as usize) * m + q];
                                    out_grads[param as usize] += wj * val * entry.scale;
                                }
                            }
                        }
                    }
                }
            }

            // 1 evaluation of noise-source partials across `M` samples.
            synthesize_active_nodes_time(
                fft,
                &wk.auto_wk.x[..n_hb],
                &self.noise.active_nodes,
                n,
                k,
                m,
                &mut wk.x_time_full,
            );
            self.noise.eval_time_partials_pullback_into(
                params,
                &wk.x_time_full,
                n,
                m,
                &mut wk.noise_scratch,
                &mut wk.v_bar_full[..n * m],
                out_grads,
            )?;

            // Map `v_bar_full` via `E^T` into `x_bar_tot`.
            let mf = m as f64;
            let half_m = 0.5 * mf;
            for u in 0..n {
                let src = &wk.v_bar_full[u * m..(u + 1) * m];
                if !src.iter().any(|&v| v != 0.0) {
                    continue;
                }
                fft.dft_from_time(src, &mut wk.spec_tmp[..k]);
                let dst = u * k;
                wk.x_bar_tot[dst] += mf * wk.spec_tmp[0];
                for kk in 1..=h {
                    wk.x_bar_tot[dst + 2 * kk - 1] += half_m * wk.spec_tmp[2 * kk - 1];
                    wk.x_bar_tot[dst + 2 * kk] += half_m * wk.spec_tmp[2 * kk];
                }
            }

            // Step 6: One autonomous bordered adjoint solve (reusing converged factored `A`!).
            wk.auto_wk.x_bar_local[..n_hb].copy_from_slice(&wk.x_bar_tot[..n_hb]);
            let x_nonzero = wk.auto_wk.x_bar_local[..n_hb].iter().any(|&v| v != 0.0);
            // Reuse `wk.kappa`? No, borrow `wk.hess_out[..n_params]` cleanly to accumulate HB shift grad!
            self.auto.compute_vjp_from_cached(
                params,
                Some(x_nonzero),
                omega_bar_tot * TAU,
                &mut wk.hess_out[..n_params],
                &mut wk.auto_wk,
            )?;
            for p in 0..n_params {
                out_grads[p] += wk.hess_out[p];
            }
            Ok(summary)
        })
    }
}

#[inline]
fn add_full_node_wt(
    node_to_unk: &[Option<u32>],
    v_bar: &mut [f64],
    m: usize,
    q: usize,
    cp: crate::NodeId,
    cn: crate::NodeId,
    val: f64,
) {
    if cp != GND {
        if let Some(Some(u)) = node_to_unk.get(cp.0 as usize) {
            v_bar[*u as usize * m + q] += val;
        }
    }
    if cn != GND {
        if let Some(Some(u)) = node_to_unk.get(cn.0 as usize) {
            v_bar[*u as usize * m + q] -= val;
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}
