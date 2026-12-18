//! Compiled Harmonic Balance Periodic AC (HB-PAC) frequency-conversion engine
//! and $O(1)$ coupled HB $\rightarrow$ HB-PAC total-derivative adjoint.
//!
//! Linearizes around a converged driven periodic steady state $X^*(t; \mathbf{p})$
//! (computed once by [`HarmonicBalancePlan`]) in the complex Floquet sideband basis
//! $\delta x(t) = \Re\{\sum_{k=-H}^{H} \tilde{X}_k e^{j(\omega_{\text{in}} + k\omega_0)t}\}$:
//!
//! * Reuses the converged time-domain derivatives $g_d(t_m)$ and $c_q(t_m)$ via
//!   `RealFftPlan::dft_for_conversion` (**zero extra device evaluations**);
//! * Stamps the exact $N K \times N K$ complex conversion matrix $J_{\text{PAC}}(\omega_{\text{in}})$
//!   with block-diagonal linear/reactive terms $Y_{\text{lin}} + j(\omega_{\text{in}} + k\omega_0) M$,
//!   pure complex Toeplitz conductance blocks $(T_G)_{k,l} = G_{k-l}$, and frequency-scaled
//!   complex Toeplitz capacitance blocks $(T_Q)_{k,l} = j(\omega_{\text{in}} + k\omega_0) C_{k-l}$;
//! * Factors and solves using `zym-linalg`'s zero-allocation complex sparse LU
//!   (`SparseLuPlan::factor_complex_into`, `solve_factored_complex_perm_csr_into`,
//!   `solve_transpose_complex_perm_csr_into`), with optional complex GMRES fallback;
//! * Computes exact $O(1)$ coupled HB $\rightarrow$ HB-PAC total derivatives (including
//!   LO operating-point shift!) via 1 complex transpose solve per modulation frequency,
//!   $O(M \log M)$ time-domain sideband contraction, 1 evaluation of 2nd-order mixed partials,
//!   and 1 HB transpose solve.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PAC_PLAN_ID: AtomicU64 = AtomicU64::new(1);

use zym_core::SimdMode;

use crate::dc_ac_adjoint::{HessProgram, HessTarget};
use crate::dc_nonlinear::NonlinearNetlist;
use crate::dc_simd::RealKernel;
use crate::hb::{
    mutual_param_slots, param_deriv_factor, resolve_lin, HarmonicBalancePlan, HbConfig,
    HbLinearSolver, LuTables,
};
use crate::netlist::{Element, GND};
use crate::CircuitError;

const GMRES_RESTART: usize = 30;

// ----------------------------------------------------------------------
// Public configuration & helper API
// ----------------------------------------------------------------------

/// Configuration for [`HbPacPlan`].
#[derive(Clone, Debug)]
pub struct HbPacConfig {
    /// Underlying driven Harmonic Balance configuration.
    pub hb: HbConfig,
    /// Element index of the small-signal AC excitation (`Vsrc` or `Isrc`).
    /// `None` selects the first `Vsrc`/`Isrc` without an HB waveform (or the
    /// first `Vsrc`/`Isrc` if all carry waveforms).
    pub input_source: Option<usize>,
    /// Input modulation sideband `l_in in [-H, H]` (default `0`, i.e., `f_in`).
    pub input_sideband: isize,
    /// MNA unknown indices to record in output buffers.
    pub probes: Vec<usize>,
}

impl HbPacConfig {
    /// Creates an HB-PAC configuration at fundamental `f0` Hz with `harmonics`
    /// harmonics and `probes` unknown indices.
    pub fn new(f0: f64, harmonics: usize, probes: Vec<usize>) -> Self {
        Self {
            hb: HbConfig::new(f0, harmonics),
            input_source: None,
            input_sideband: 0,
            probes,
        }
    }

    /// Overrides the small-signal excitation element index (`Vsrc` or `Isrc`).
    pub fn with_input_source(mut self, element_index: usize) -> Self {
        self.input_source = Some(element_index);
        self
    }

    /// Overrides the input modulation sideband `l_in in [-H, H]`.
    pub fn with_input_sideband(mut self, sideband: isize) -> Self {
        self.input_sideband = sideband;
        self
    }

    /// Overrides the underlying [`HbConfig`].
    pub fn with_hb_config(mut self, hb: HbConfig) -> Self {
        self.hb = hb;
        self
    }

    /// Overrides the linear solver (`Auto` / `DirectSparse` / `Gmres`).
    pub fn with_linear_solver(mut self, solver: HbLinearSolver) -> Self {
        self.hb.linear_solver = solver;
        self
    }

    /// Overrides the SIMD backend used by the underlying HB solve.
    pub fn with_simd(mut self, simd: SimdMode) -> Self {
        self.hb.simd = simd;
        self
    }
}

/// Extracts `[re, im]` of output sideband `out_sideband in [-H, H]` for
/// `(freq_idx, probe_idx)` from dense HB-PAC output buffers (`[freq][probe][K]`).
#[inline]
pub fn conversion_gain(
    out_re: &[f64],
    out_im: &[f64],
    n_probes: usize,
    harmonics: usize,
    freq_idx: usize,
    probe_idx: usize,
    out_sideband: isize,
) -> [f64; 2] {
    assert!(
        out_sideband >= -(harmonics as isize) && out_sideband <= harmonics as isize,
        "output sideband {out_sideband} outside [-{harmonics}, +{harmonics}]"
    );
    assert!(probe_idx < n_probes, "probe_idx {probe_idx} >= {n_probes}");
    let k = 2 * harmonics + 1;
    let sb = (out_sideband + harmonics as isize) as usize;
    let idx = (freq_idx * n_probes + probe_idx) * k + sb;
    [out_re[idx], out_im[idx]]
}

// ----------------------------------------------------------------------
// Radix-2 complex FFT for O(M log M) adjoint contraction and GMRES matvec
// ----------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct ComplexFftPlan {
    m: usize,
    bitrev: Vec<u32>,
    tw_cos: Vec<f64>,
    tw_sin: Vec<f64>,
}

impl ComplexFftPlan {
    pub(crate) fn new(m: usize) -> Self {
        debug_assert!(m.is_power_of_two() && m >= 2);
        let bits = m.trailing_zeros();
        let mut bitrev = vec![0u32; m];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = (i as u32).reverse_bits() >> (u32::BITS - bits);
        }
        let mut tw_cos = vec![0.0; m / 2];
        let mut tw_sin = vec![0.0; m / 2];
        for t in 0..m / 2 {
            let angle = std::f64::consts::TAU * t as f64 / m as f64;
            let (s, c) = angle.sin_cos();
            tw_cos[t] = c;
            tw_sin[t] = s;
        }
        Self {
            m,
            bitrev,
            tw_cos,
            tw_sin,
        }
    }

    /// In-place unscaled complex Cooley-Tukey FFT:
    /// * `inverse == false`: `X[q] = sum_n x[n] exp(-j 2 pi n q / M)`
    /// * `inverse == true`:  `X[q] = sum_n x[n] exp(+j 2 pi n q / M)`
    #[inline]
    pub(crate) fn transform_unscaled(&self, buf: &mut [[f64; 2]], inverse: bool) {
        let m = self.m;
        debug_assert!(buf.len() >= m);
        for (i, &r) in self.bitrev.iter().enumerate() {
            let r = r as usize;
            if i < r {
                buf.swap(i, r);
            }
        }
        let mut len = 2usize;
        while len <= m {
            let half = len / 2;
            let step = m / len;
            for start in (0..m).step_by(len) {
                for k in 0..half {
                    let tw = k * step;
                    let c = self.tw_cos[tw];
                    let s = if inverse {
                        self.tw_sin[tw]
                    } else {
                        -self.tw_sin[tw]
                    };
                    let u = buf[start + k];
                    let v = buf[start + k + half];
                    let tr = v[0] * c - v[1] * s;
                    let ti = v[0] * s + v[1] * c;
                    buf[start + k] = [u[0] + tr, u[1] + ti];
                    buf[start + k + half] = [u[0] - tr, u[1] - ti];
                }
            }
            len <<= 1;
        }
    }
}

// ----------------------------------------------------------------------
// Compiled HB-PAC plan & internal descriptors
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct PacLinReSlot {
    coeff_idx: u32,
    slot: u32,
}

#[derive(Clone, Copy, Debug)]
struct PacLinImSlot {
    coeff_idx: u32,
    sideband_k: i32,
    slot: u32,
}

#[derive(Clone)]
struct PacPreconditioner {
    tables: LuTables,
    /// `(coeff_idx, slot)` for resistive diagonal-sideband stamps.
    re_slots: Vec<PacLinReSlot>,
    /// `(coeff_idx, sideband_k, slot)` for reactive diagonal-sideband stamps.
    im_slots: Vec<PacLinImSlot>,
    /// `(block_idx, sideband_s, slot)` for DC-average nonlinear block stamps.
    nl_slots: Vec<(u32, u16, u32)>,
}

/// Compiled Periodic Small-Signal (HB-PAC) frequency-conversion plan.
#[derive(Clone)]
pub struct HbPacPlan {
    plan_id: u64,
    hb: HarmonicBalancePlan,
    cfg: HbPacConfig,
    solver: HbLinearSolver,
    n: usize,
    h: usize,
    k: usize,
    m: usize,
    n_pac: usize,
    f0: f64,
    omega0: f64,
    /// Small-signal excitation RHS entries `(unknown_idx, sign)` stamped at the
    /// chosen input sideband.
    b_in: Vec<(u32, f64)>,
    // -- DirectSparse complex LU --
    pac_lu: Option<LuTables>,
    lin_re_slots: Vec<PacLinReSlot>,
    lin_im_slots: Vec<PacLinImSlot>,
    /// `nl_block_slots[block][s1 * k + s2]` -> LU slot in `pac_lu`.
    nl_block_slots: Vec<Vec<u32>>,
    // -- GMRES fallback --
    pac_pre: Option<PacPreconditioner>,
    // -- Complex FFT & Adjoint contraction --
    cfft: ComplexFftPlan,
    /// Union of MNA unknowns appearing as nonlinear control nodes or output rows.
    active_nl_unknowns: Vec<u32>,
    /// `[unknown] -> index in active_nl_unknowns`, or `u32::MAX`.
    active_nl_pos: Vec<u32>,
    /// Whether `active_nl_unknowns[pos]` is a charge output row.
    active_is_charge_row: Vec<bool>,
    /// Second-order partials (`d²I/dv²`, `d²I/dvdp`, `d²Q/dv²`, `d²Q/dvdp`)
    /// evaluated once at the `M` HB samples for coupled HB→PAC adjoints.
    hess: HessProgram,
    device_port_base: Vec<u32>,
    charge_port_base: Vec<u32>,
    n_dev_ports: usize,
    n_chg_ports: usize,
    /// Nonlinear derivative -> `(device_or_charge_port_slot, reactive, sign)` or
    /// `(nl_spec_idx, port_idx)` mapping in `nl_specs` order.
    dev_port_of_spec: Vec<Vec<u32>>,
    chg_port_of_spec: Vec<Vec<u32>>,
}

/// Per-thread scratch for [`HbPacPlan`]. Grown once per shape, reused forever.
#[derive(Default)]
pub(crate) struct PacWorker {
    // Captured converged HB state
    pub(crate) x_star: Vec<f64>,
    pub(crate) vt: Vec<f64>,
    pub(crate) tout: Vec<f64>,
    pub(crate) lin_coeff: Vec<f64>,
    // Fourier conversion coefficients `G_r / C_r` for `r in -2H..=2H`
    g0: Vec<f64>,
    gc: Vec<f64>,
    gs: Vec<f64>,
    deriv_fft: Vec<[f64; 2]>,
    // Complex LU storage
    vals_static: Vec<[f64; 2]>,
    vals: Vec<[f64; 2]>,
    inv_pivots: Vec<[f64; 2]>,
    rhs_perm: Vec<[f64; 2]>,
    x_perm: Vec<[f64; 2]>,
    pub(crate) x_sol: Vec<[f64; 2]>,
    adj_perm: Vec<[f64; 2]>,
    pub(crate) adj_sol: Vec<[f64; 2]>,
    // GMRES complex scratch
    pre_vals: Vec<[f64; 2]>,
    pre_inv: Vec<[f64; 2]>,
    pre_rhs: Vec<[f64; 2]>,
    pre_xperm: Vec<[f64; 2]>,
    gm_v: Vec<[f64; 2]>,
    gm_h: Vec<[f64; 2]>,
    gm_cs: Vec<[f64; 2]>,
    gm_sn: Vec<[f64; 2]>,
    gm_g: Vec<[f64; 2]>,
    gm_y: Vec<[f64; 2]>,
    gm_z: Vec<[f64; 2]>,
    gm_w: Vec<[f64; 2]>,
    gm_r: Vec<[f64; 2]>,
    gm_u: Vec<[f64; 2]>,
    gm_time_in: Vec<[f64; 2]>,
    gm_time_acc: Vec<[f64; 2]>,
    // Adjoint time-domain contraction & Hessian scratch
    fft_buf: Vec<[f64; 2]>,
    x_hat: Vec<[f64; 2]>,
    mu_hat: Vec<[f64; 2]>,
    mu_reac_hat: Vec<[f64; 2]>,
    pub(crate) w_g: Vec<f64>,
    pub(crate) w_c: Vec<f64>,
    pub(crate) x_time_full: Vec<f64>,
    params_m: Vec<f64>,
    hess_out: Vec<f64>,
    pub(crate) v_bar_time: Vec<f64>,
    x_bar: Vec<f64>,
    spec_tmp: Vec<f64>,
    cached_plan_id: u64,
    cached_params: Vec<f64>,
}

thread_local! {
    static PAC_WORKER: RefCell<PacWorker> = RefCell::new(PacWorker::default());
}

impl PacWorker {
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        n: usize,
        k: usize,
        m: usize,
        h: usize,
        n_hb: usize,
        n_nl_nodes: usize,
        n_nl_outs: usize,
        n_lin: usize,
        n_derivs: usize,
        n_slots: usize,
        pre_slots: usize,
        n_active_nl: usize,
        n_dev_ports: usize,
        n_chg_ports: usize,
        n_params: usize,
        n_hess_outs: usize,
        use_gmres: bool,
    ) {
        let n_pac = n * k;
        let vt_len = n_nl_nodes.max(1) * m;
        let tout_len = n_nl_outs.max(1) * m;
        let lin_len = 2 * n_lin.max(1);
        let dfft_len = n_derivs.max(1) * (4 * h + 1);
        if self.x_star.len() < n_hb {
            self.x_star.resize(n_hb, 0.0);
            self.cached_plan_id = 0;
        }
        if self.cached_params.capacity() < n_params {
            self.cached_params
                .reserve(n_params - self.cached_params.capacity());
        }
        if self.vt.len() < vt_len {
            self.vt.resize(vt_len, 0.0);
        }
        if self.tout.len() < tout_len {
            self.tout.resize(tout_len, 0.0);
        }
        if self.lin_coeff.len() < lin_len {
            self.lin_coeff.resize(lin_len, 0.0);
        }
        if self.g0.len() < 1 {
            self.g0.resize(1, 0.0);
        }
        if self.gc.len() < 2 * h + 1 {
            self.gc.resize(2 * h + 1, 0.0);
            self.gs.resize(2 * h + 1, 0.0);
        }
        if self.deriv_fft.len() < dfft_len {
            self.deriv_fft.resize(dfft_len, [0.0, 0.0]);
        }
        if self.vals_static.len() < n_slots.max(1) {
            self.vals_static.resize(n_slots.max(1), [0.0, 0.0]);
            self.vals.resize(n_slots.max(1), [0.0, 0.0]);
        }
        if self.inv_pivots.len() < n_pac {
            self.inv_pivots.resize(n_pac, [0.0, 0.0]);
            self.rhs_perm.resize(n_pac, [0.0, 0.0]);
            self.x_perm.resize(n_pac, [0.0, 0.0]);
            self.x_sol.resize(n_pac, [0.0, 0.0]);
            self.adj_perm.resize(n_pac, [0.0, 0.0]);
            self.adj_sol.resize(n_pac, [0.0, 0.0]);
        }
        if use_gmres {
            let restart = GMRES_RESTART;
            if self.pre_vals.len() < pre_slots.max(1) {
                self.pre_vals.resize(pre_slots.max(1), [0.0, 0.0]);
            }
            if self.pre_inv.len() < n_pac {
                self.pre_inv.resize(n_pac, [0.0, 0.0]);
                self.pre_rhs.resize(n_pac, [0.0, 0.0]);
                self.pre_xperm.resize(n_pac, [0.0, 0.0]);
                self.gm_z.resize(n_pac, [0.0, 0.0]);
                self.gm_w.resize(n_pac, [0.0, 0.0]);
                self.gm_r.resize(n_pac, [0.0, 0.0]);
                self.gm_u.resize(n_pac, [0.0, 0.0]);
            }
            if self.gm_v.len() < (restart + 1) * n_pac {
                self.gm_v.resize((restart + 1) * n_pac, [0.0, 0.0]);
            }
            if self.gm_h.len() < (restart + 1) * restart {
                self.gm_h.resize((restart + 1) * restart, [0.0, 0.0]);
            }
            if self.gm_cs.len() < restart {
                self.gm_cs.resize(restart, [0.0, 0.0]);
                self.gm_sn.resize(restart, [0.0, 0.0]);
                self.gm_y.resize(restart, [0.0, 0.0]);
            }
            if self.gm_g.len() < restart + 1 {
                self.gm_g.resize(restart + 1, [0.0, 0.0]);
            }
            if self.gm_time_in.len() < n_active_nl.max(1) * m {
                self.gm_time_in.resize(n_active_nl.max(1) * m, [0.0, 0.0]);
                self.gm_time_acc.resize(n_active_nl.max(1) * m, [0.0, 0.0]);
            }
        }
        if self.fft_buf.len() < m {
            self.fft_buf.resize(m, [0.0, 0.0]);
        }
        let act_m = n_active_nl.max(1) * m;
        if self.x_hat.len() < act_m {
            self.x_hat.resize(act_m, [0.0, 0.0]);
            self.mu_hat.resize(act_m, [0.0, 0.0]);
            self.mu_reac_hat.resize(act_m, [0.0, 0.0]);
        }
        if self.w_g.len() < n_dev_ports.max(1) * m {
            self.w_g.resize(n_dev_ports.max(1) * m, 0.0);
        }
        if self.w_c.len() < n_chg_ports.max(1) * m {
            self.w_c.resize(n_chg_ports.max(1) * m, 0.0);
        }
        if self.x_time_full.len() < m * n {
            self.x_time_full.resize(m * n, 0.0);
        }
        if self.params_m.len() < m * n_params.max(1) {
            self.params_m.resize(m * n_params.max(1), 0.0);
        }
        if self.hess_out.len() < m * n_hess_outs.max(1) {
            self.hess_out.resize(m * n_hess_outs.max(1), 0.0);
        }
        if self.v_bar_time.len() < vt_len {
            self.v_bar_time.resize(vt_len, 0.0);
        }
        if self.x_bar.len() < n_hb {
            self.x_bar.resize(n_hb, 0.0);
        }
        if self.spec_tmp.len() < k {
            self.spec_tmp.resize(k, 0.0);
        }
    }
}

#[inline(always)]
pub(crate) fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline(always)]
pub(crate) fn cmul_conj(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    // conj(a) * b
    [a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
pub(crate) fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let den = b[0] * b[0] + b[1] * b[1];
    if den == 0.0 {
        return [0.0, 0.0];
    }
    let inv = 1.0 / den;
    [
        (a[0] * b[0] + a[1] * b[1]) * inv,
        (a[1] * b[0] - a[0] * b[1]) * inv,
    ]
}

pub(crate) fn resolve_input_source(
    netlist: &NonlinearNetlist,
    explicit: Option<usize>,
) -> Result<Vec<(u32, f64)>, CircuitError> {
    let elements = netlist.net().elements();
    let wave_elems: HashSet<usize> = netlist.waveforms().iter().map(|&(idx, _)| idx).collect();

    let elem_idx = match explicit {
        Some(idx) => {
            if idx >= elements.len() {
                return Err(CircuitError::Shape(format!(
                    "HB-PAC input source index {idx} out of range ({} elements)",
                    elements.len()
                )));
            }
            match elements[idx] {
                Element::Vsrc { .. } | Element::Isrc { .. } => idx,
                _ => {
                    return Err(CircuitError::Shape(format!(
                        "HB-PAC input source element {idx} is not a Vsrc or Isrc"
                    )));
                }
            }
        }
        None => {
            // Prefer a source without an HB large-signal waveform, else first source.
            let non_wave = elements.iter().enumerate().find_map(|(i, e)| {
                (!wave_elems.contains(&i)
                    && matches!(e, Element::Vsrc { .. } | Element::Isrc { .. }))
                .then_some(i)
            });
            let any_src = non_wave.or_else(|| {
                elements.iter().enumerate().find_map(|(i, e)| {
                    matches!(e, Element::Vsrc { .. } | Element::Isrc { .. }).then_some(i)
                })
            });
            any_src.ok_or(CircuitError::Empty)?
        }
    };

    let mut rhs = Vec::new();
    match &elements[elem_idx] {
        Element::Vsrc { branch, .. } => {
            rhs.push((netlist.net().branch_unknown(*branch) as u32, 1.0));
        }
        Element::Isrc { p, n, .. } => {
            if let Some(u) = netlist.net().node_unknown(*p) {
                rhs.push((u as u32, -1.0));
            }
            if let Some(u) = netlist.net().node_unknown(*n) {
                rhs.push((u as u32, 1.0));
            }
        }
        _ => unreachable!(),
    }
    if rhs.is_empty() {
        return Err(CircuitError::Empty);
    }
    Ok(rhs)
}

impl HbPacPlan {
    /// Compiles an HB-PAC plan for `netlist` and [`HbPacConfig`].
    pub fn compile(netlist: &NonlinearNetlist, config: &HbPacConfig) -> Result<Self, CircuitError> {
        let h = config.hb.harmonics;
        if h == 0 {
            return Err(CircuitError::Shape(
                "HB-PAC needs at least one harmonic".into(),
            ));
        }
        if config.input_sideband < -(h as isize) || config.input_sideband > h as isize {
            return Err(CircuitError::Shape(format!(
                "HB-PAC input sideband {} is outside [-{h}, +{h}]",
                config.input_sideband
            )));
        }
        let n = netlist.unknowns();
        for &probe in &config.probes {
            if probe >= n {
                return Err(CircuitError::Shape(format!(
                    "HB-PAC probe {probe} is outside the {n} MNA unknowns"
                )));
            }
        }
        let b_in = resolve_input_source(netlist, config.input_source)?;
        let hb = HarmonicBalancePlan::compile(netlist, &config.hb)?;
        let k = hb.spectrum_len();
        let m = hb.num_samples();
        let n_pac = n * k;
        let f0 = hb.fundamental();
        let omega0 = std::f64::consts::TAU * f0;
        let solver = hb.linear_solver();

        // Build complex conversion matrix sparsity pattern & slot tables.
        let mut pac_lu = None;
        let mut lin_re_slots = Vec::new();
        let mut lin_im_slots = Vec::new();
        let mut nl_block_slots = Vec::new();
        let mut pac_pre = None;

        match solver {
            HbLinearSolver::DirectSparse => {
                let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_pac];
                for stamp in hb.lin_stamps() {
                    let (r, c) = (stamp.row as usize, stamp.col as usize);
                    for s in 0..k {
                        pattern[r * k + s].insert(c * k + s);
                    }
                }
                for block in hb.blocks() {
                    let (r, c) = (block.row as usize * k, block.col as usize * k);
                    for s1 in 0..k {
                        for s2 in 0..k {
                            pattern[r + s1].insert(c + s2);
                        }
                    }
                }
                let tables = LuTables::compile(&pattern)?;
                let slot_of = tables.slot_of();
                for stamp in hb.lin_stamps() {
                    let (r, c) = (stamp.row as usize, stamp.col as usize);
                    for s in 0..k {
                        let slot =
                            slot_of
                                .get(&(r * k + s, c * k + s))
                                .copied()
                                .ok_or_else(|| {
                                    CircuitError::Shape(
                                        "HB-PAC linear stamp outside LU pattern".into(),
                                    )
                                })? as u32;
                        if !stamp.reactive {
                            lin_re_slots.push(PacLinReSlot {
                                coeff_idx: stamp.coeff_idx,
                                slot,
                            });
                        } else {
                            lin_im_slots.push(PacLinImSlot {
                                coeff_idx: stamp.coeff_idx,
                                sideband_k: s as i32 - h as i32,
                                slot,
                            });
                        }
                    }
                }
                for block in hb.blocks() {
                    let (r, c) = (block.row as usize * k, block.col as usize * k);
                    let mut slots = Vec::with_capacity(k * k);
                    for s1 in 0..k {
                        for s2 in 0..k {
                            let slot = slot_of.get(&(r + s1, c + s2)).copied().ok_or_else(|| {
                                CircuitError::Shape(
                                    "HB-PAC nonlinear block outside LU pattern".into(),
                                )
                            })? as u32;
                            slots.push(slot);
                        }
                    }
                    nl_block_slots.push(slots);
                }
                pac_lu = Some(tables);
            }
            HbLinearSolver::Gmres => {
                let mut pre_pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_pac];
                for stamp in hb.lin_stamps() {
                    let (r, c) = (stamp.row as usize, stamp.col as usize);
                    for s in 0..k {
                        pre_pattern[r * k + s].insert(c * k + s);
                    }
                }
                for block in hb.blocks() {
                    let (r, c) = (block.row as usize * k, block.col as usize * k);
                    for s in 0..k {
                        pre_pattern[r + s].insert(c + s);
                    }
                }
                let tables = LuTables::compile(&pre_pattern)?;
                let slot_of = tables.slot_of();
                let mut re_slots = Vec::new();
                let mut im_slots = Vec::new();
                for stamp in hb.lin_stamps() {
                    let (r, c) = (stamp.row as usize, stamp.col as usize);
                    for s in 0..k {
                        let slot = slot_of[&(r * k + s, c * k + s)] as u32;
                        if !stamp.reactive {
                            re_slots.push(PacLinReSlot {
                                coeff_idx: stamp.coeff_idx,
                                slot,
                            });
                        } else {
                            im_slots.push(PacLinImSlot {
                                coeff_idx: stamp.coeff_idx,
                                sideband_k: s as i32 - h as i32,
                                slot,
                            });
                        }
                    }
                }
                let mut nl_slots = Vec::new();
                for (bi, block) in hb.blocks().iter().enumerate() {
                    let (r, c) = (block.row as usize * k, block.col as usize * k);
                    for s in 0..k {
                        let slot = slot_of[&(r + s, c + s)] as u32;
                        nl_slots.push((bi as u32, s as u16, slot));
                    }
                }
                pac_pre = Some(PacPreconditioner {
                    tables,
                    re_slots,
                    im_slots,
                    nl_slots,
                });
            }
            HbLinearSolver::Auto => unreachable!("resolved by HarmonicBalancePlan"),
        }

        // Active nonlinear unknowns for O(M log M) time-domain contraction & GMRES matvec.
        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        for &u in hb.nl_nodes() {
            active_set.insert(u);
        }
        let mut charge_row_set: BTreeSet<u32> = BTreeSet::new();
        for spec in hb.nl_specs() {
            for &(row, _) in &spec.rows {
                active_set.insert(row);
                if spec.reactive {
                    charge_row_set.insert(row);
                }
            }
        }
        let active_nl_unknowns: Vec<u32> = active_set.into_iter().collect();
        let mut active_nl_pos = vec![u32::MAX; n];
        let mut active_is_charge_row = Vec::with_capacity(active_nl_unknowns.len());
        for (pos, &u) in active_nl_unknowns.iter().enumerate() {
            active_nl_pos[u as usize] = pos as u32;
            active_is_charge_row.push(charge_row_set.contains(&u));
        }

        // Map `(device, port)` and `(charge, port)` dense indices for Hessian contraction.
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

        let hess = HessProgram::compile_for_netlist(netlist)?;

        Ok(Self {
            plan_id: NEXT_PAC_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            hb,
            cfg: config.clone(),
            solver,
            n,
            h,
            k,
            m,
            n_pac,
            f0,
            omega0,
            b_in,
            pac_lu,
            lin_re_slots,
            lin_im_slots,
            nl_block_slots,
            pac_pre,
            cfft: ComplexFftPlan::new(m),
            active_nl_unknowns,
            active_nl_pos,
            active_is_charge_row,
            hess,
            device_port_base,
            charge_port_base,
            n_dev_ports: dev_idx as usize,
            n_chg_ports: chg_idx as usize,
            dev_port_of_spec,
            chg_port_of_spec,
        })
    }

    pub fn unknowns(&self) -> usize {
        self.n
    }

    pub fn num_harmonics(&self) -> usize {
        self.h
    }

    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    pub fn num_samples(&self) -> usize {
        self.m
    }

    pub fn fundamental(&self) -> f64 {
        self.f0
    }

    pub fn input_sideband(&self) -> isize {
        self.cfg.input_sideband
    }

    pub fn input_source(&self) -> Option<usize> {
        self.cfg.input_source
    }

    pub fn probe_count(&self) -> usize {
        self.cfg.probes.len()
    }

    pub fn probes(&self) -> &[usize] {
        &self.cfg.probes
    }

    pub fn param_count(&self) -> usize {
        self.hb.param_count()
    }

    pub fn param_names(&self) -> &[String] {
        self.hb.param_names()
    }

    pub fn linear_solver(&self) -> HbLinearSolver {
        self.solver
    }

    pub fn hb_plan(&self) -> &HarmonicBalancePlan {
        &self.hb
    }

    #[inline]
    pub(crate) fn cfft(&self) -> &ComplexFftPlan {
        &self.cfft
    }

    #[inline]
    pub(crate) fn b_in(&self) -> &[(u32, f64)] {
        &self.b_in
    }

    #[inline]
    pub(crate) fn n_dev_ports(&self) -> usize {
        self.n_dev_ports
    }

    #[inline]
    pub(crate) fn n_chg_ports(&self) -> usize {
        self.n_chg_ports
    }

    fn check_args(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        out_re: &[f64],
        out_im: &[f64],
        out_unit: usize,
    ) -> Result<(), CircuitError> {
        if params.len() != self.hb.param_count() {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.hb.param_count(),
                params.len()
            )));
        }
        let need = freqs_hz.len() * out_unit;
        if out_re.len() < need || out_im.len() < need {
            return Err(CircuitError::Shape(format!(
                "HB-PAC output buffers need {need} elements, got ({}, {})",
                out_re.len(),
                out_im.len()
            )));
        }
        Ok(())
    }

    pub(crate) fn compute_deriv_ffts(&self, wk: &mut PacWorker) {
        let fft = self.hb.fft_scalar();
        let m = self.m;
        let h = self.h;
        let stride = 4 * h + 1;
        let two_h = 2 * h;
        let tout = &wk.tout;
        let g0 = &mut wk.g0[..1];
        let gc = &mut wk.gc[..two_h + 1];
        let gs = &mut wk.gs[..two_h + 1];

        for (di, deriv) in self.hb.derivs().iter().enumerate() {
            let src = &tout[deriv.out_idx as usize * m..][..m];
            fft.dft_for_conversion(src, g0, gc, gs);
            let dst = &mut wk.deriv_fft[di * stride..][..stride];
            dst[two_h] = [g0[0], 0.0];
            for r in 1..=two_h {
                dst[two_h + r] = [0.5 * gc[r], -0.5 * gs[r]];
                dst[two_h - r] = [0.5 * gc[r], 0.5 * gs[r]];
            }
        }
    }

    pub(crate) fn build_static_matrix(&self, wk: &mut PacWorker) {
        let Some(lu) = &self.pac_lu else {
            return;
        };
        let n_slots = lu.plan.n_slots;
        wk.vals_static[..n_slots].fill([0.0, 0.0]);
        for s in &self.lin_re_slots {
            wk.vals_static[s.slot as usize][0] += wk.lin_coeff[s.coeff_idx as usize];
        }
        let k = self.k;
        let two_h = 2 * self.h;
        let stride = 4 * self.h + 1;
        let derivs = self.hb.derivs();
        for (bi, block) in self.hb.blocks().iter().enumerate() {
            let slots = &self.nl_block_slots[bi];
            for &(di, sign) in &block.cur_targets {
                let d_base = di as usize * stride;
                let _ = derivs[di as usize];
                for s1 in 0..k {
                    for s2 in 0..k {
                        let r = (s1 as isize - s2 as isize + two_h as isize) as usize;
                        let g = wk.deriv_fft[d_base + r];
                        let slot = slots[s1 * k + s2] as usize;
                        wk.vals_static[slot][0] += sign * g[0];
                        wk.vals_static[slot][1] += sign * g[1];
                    }
                }
            }
        }
    }

    pub(crate) fn stamp_and_factor_at_omega(
        &self,
        omega_in: f64,
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        if let Some(lu) = &self.pac_lu {
            let n_slots = lu.plan.n_slots;
            wk.vals[..n_slots].copy_from_slice(&wk.vals_static[..n_slots]);
            for s in &self.lin_im_slots {
                let w_s = omega_in + s.sideband_k as f64 * self.omega0;
                wk.vals[s.slot as usize][1] += w_s * wk.lin_coeff[s.coeff_idx as usize];
            }
            let k = self.k;
            let h = self.h as isize;
            let two_h = 2 * self.h;
            let stride = 4 * self.h + 1;
            for (bi, block) in self.hb.blocks().iter().enumerate() {
                if block.q_targets.is_empty() {
                    continue;
                }
                let slots = &self.nl_block_slots[bi];
                for &(di, sign) in &block.q_targets {
                    let d_base = di as usize * stride;
                    for s1 in 0..k {
                        let w_s = omega_in + (s1 as isize - h) as f64 * self.omega0;
                        let factor = sign * w_s;
                        for s2 in 0..k {
                            let r = (s1 as isize - s2 as isize + two_h as isize) as usize;
                            let c = wk.deriv_fft[d_base + r];
                            let slot = slots[s1 * k + s2] as usize;
                            // j * factor * (cr + j ci) = [-factor * ci, +factor * cr]
                            wk.vals[slot][0] -= factor * c[1];
                            wk.vals[slot][1] += factor * c[0];
                        }
                    }
                }
            }
            if !lu
                .plan
                .factor_complex_into(&mut wk.vals[..n_slots], &mut wk.inv_pivots[..self.n_pac])
            {
                return Err(CircuitError::Singular);
            }
            return Ok(());
        }

        // GMRES harmonic-block-diagonal preconditioner.
        let pre = self
            .pac_pre
            .as_ref()
            .expect("either direct LU or GMRES preconditioner exists");
        let n_slots = pre.tables.plan.n_slots;
        wk.pre_vals[..n_slots].fill([0.0, 0.0]);
        for s in &pre.re_slots {
            wk.pre_vals[s.slot as usize][0] += wk.lin_coeff[s.coeff_idx as usize];
        }
        for s in &pre.im_slots {
            let w_s = omega_in + s.sideband_k as f64 * self.omega0;
            wk.pre_vals[s.slot as usize][1] += w_s * wk.lin_coeff[s.coeff_idx as usize];
        }
        let h = self.h as isize;
        let two_h = 2 * self.h;
        let stride = 4 * self.h + 1;
        let blocks = self.hb.blocks();
        for &(bi, s, slot) in &pre.nl_slots {
            let block = &blocks[bi as usize];
            let mut g0 = 0.0;
            for &(di, sign) in &block.cur_targets {
                g0 += sign * wk.deriv_fft[di as usize * stride + two_h][0];
            }
            let mut c0 = 0.0;
            for &(di, sign) in &block.q_targets {
                c0 += sign * wk.deriv_fft[di as usize * stride + two_h][0];
            }
            let w_s = omega_in + (s as isize - h) as f64 * self.omega0;
            wk.pre_vals[slot as usize][0] += g0;
            wk.pre_vals[slot as usize][1] += w_s * c0;
        }
        if !pre
            .tables
            .plan
            .factor_complex_into(&mut wk.pre_vals[..n_slots], &mut wk.pre_inv[..self.n_pac])
        {
            return Err(CircuitError::Singular);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn jvp_complex_bufs(
        &self,
        omega_in: f64,
        transpose: bool,
        x: &[[f64; 2]],
        y: &mut [[f64; 2]],
        lin_coeff: &[f64],
        tout: &[f64],
        fft_buf: &mut [[f64; 2]],
        gm_time_in: &mut [[f64; 2]],
        gm_time_acc: &mut [[f64; 2]],
        mu_reac_hat: &mut [[f64; 2]],
    ) {
        let (k, m, h) = (self.k, self.m, self.h);
        let n_pac = self.n_pac;
        y[..n_pac].fill([0.0, 0.0]);
        for stamp in self.hb.lin_stamps() {
            let (r, c) = if transpose {
                (stamp.col as usize, stamp.row as usize)
            } else {
                (stamp.row as usize, stamp.col as usize)
            };
            let coeff = lin_coeff[stamp.coeff_idx as usize];
            if !stamp.reactive {
                for s in 0..k {
                    let xr = x[c * k + s];
                    y[r * k + s][0] += coeff * xr[0];
                    y[r * k + s][1] += coeff * xr[1];
                }
            } else {
                for s in 0..k {
                    let w_s = omega_in + (s as isize - h as isize) as f64 * self.omega0;
                    let xr = x[c * k + s];
                    let wc = w_s * coeff;
                    y[r * k + s][0] -= wc * xr[1];
                    y[r * k + s][1] += wc * xr[0];
                }
            }
        }
        let specs = self.hb.nl_specs();
        if specs.is_empty() {
            return;
        }
        let n_act = self.active_nl_unknowns.len();
        let inv_m = 1.0 / m as f64;
        if !transpose {
            for (pos, &u) in self.active_nl_unknowns.iter().enumerate() {
                let buf = &mut fft_buf[..m];
                buf.fill([0.0, 0.0]);
                for s in 0..k {
                    let ks = s as isize - h as isize;
                    let bin = if ks >= 0 {
                        ks as usize
                    } else {
                        m - (-ks) as usize
                    };
                    buf[bin] = x[u as usize * k + s];
                }
                self.cfft.transform_unscaled(buf, true);
                gm_time_in[pos * m..(pos + 1) * m].copy_from_slice(buf);
            }
            let derivs = self.hb.derivs();
            for spec in specs {
                let buf = &mut fft_buf[..m];
                buf.fill([0.0, 0.0]);
                for port in &spec.ports {
                    let g = &tout[derivs[port.deriv as usize].out_idx as usize * m..][..m];
                    match (port.cp_unk, port.cn_unk) {
                        (Some(cp), Some(cn)) => {
                            let pa = self.active_nl_pos[cp as usize] as usize * m;
                            let pb = self.active_nl_pos[cn as usize] as usize * m;
                            for q in 0..m {
                                let dv0 = gm_time_in[pa + q][0] - gm_time_in[pb + q][0];
                                let dv1 = gm_time_in[pa + q][1] - gm_time_in[pb + q][1];
                                buf[q][0] += g[q] * dv0;
                                buf[q][1] += g[q] * dv1;
                            }
                        }
                        (Some(cp), None) => {
                            let pa = self.active_nl_pos[cp as usize] as usize * m;
                            for q in 0..m {
                                buf[q][0] += g[q] * gm_time_in[pa + q][0];
                                buf[q][1] += g[q] * gm_time_in[pa + q][1];
                            }
                        }
                        (None, Some(cn)) => {
                            let pb = self.active_nl_pos[cn as usize] as usize * m;
                            for q in 0..m {
                                buf[q][0] -= g[q] * gm_time_in[pb + q][0];
                                buf[q][1] -= g[q] * gm_time_in[pb + q][1];
                            }
                        }
                        (None, None) => {}
                    }
                }
                self.cfft.transform_unscaled(buf, false);
                for &(row, sign) in &spec.rows {
                    let base = row as usize * k;
                    for s in 0..k {
                        let ks = s as isize - h as isize;
                        let bin = if ks >= 0 {
                            ks as usize
                        } else {
                            m - (-ks) as usize
                        };
                        let val = [buf[bin][0] * inv_m * sign, buf[bin][1] * inv_m * sign];
                        if spec.reactive {
                            let w_s = omega_in + ks as f64 * self.omega0;
                            y[base + s][0] -= w_s * val[1];
                            y[base + s][1] += w_s * val[0];
                        } else {
                            y[base + s][0] += val[0];
                            y[base + s][1] += val[1];
                        }
                    }
                }
            }
        } else {
            gm_time_acc[..n_act * m].fill([0.0, 0.0]);
            for (pos, &u) in self.active_nl_unknowns.iter().enumerate() {
                let buf = &mut fft_buf[..m];
                buf.fill([0.0, 0.0]);
                for s in 0..k {
                    let ks = s as isize - h as isize;
                    let bin = if ks >= 0 {
                        ks as usize
                    } else {
                        m - (-ks) as usize
                    };
                    buf[bin] = x[u as usize * k + s];
                }
                self.cfft.transform_unscaled(buf, false);
                gm_time_in[pos * m..(pos + 1) * m].copy_from_slice(buf);

                if self.active_is_charge_row[pos] {
                    buf.fill([0.0, 0.0]);
                    for s in 0..k {
                        let ks = s as isize - h as isize;
                        let w_s = omega_in + ks as f64 * self.omega0;
                        let bin = if ks >= 0 {
                            ks as usize
                        } else {
                            m - (-ks) as usize
                        };
                        let v = x[u as usize * k + s];
                        buf[bin] = [-w_s * v[1], w_s * v[0]];
                    }
                    self.cfft.transform_unscaled(buf, false);
                    mu_reac_hat[pos * m..(pos + 1) * m].copy_from_slice(buf);
                }
            }
            let derivs = self.hb.derivs();
            for spec in specs {
                let src_arr = if spec.reactive {
                    &mu_reac_hat[..]
                } else {
                    &gm_time_in[..]
                };
                for port in &spec.ports {
                    let g = &tout[derivs[port.deriv as usize].out_idx as usize * m..][..m];
                    for &(row, sign) in &spec.rows {
                        let rpos = self.active_nl_pos[row as usize] as usize * m;
                        if let Some(cp) = port.cp_unk {
                            let cpos = self.active_nl_pos[cp as usize] as usize * m;
                            for q in 0..m {
                                let wgt = sign * g[q];
                                gm_time_acc[cpos + q][0] += wgt * src_arr[rpos + q][0];
                                gm_time_acc[cpos + q][1] += wgt * src_arr[rpos + q][1];
                            }
                        }
                        if let Some(cn) = port.cn_unk {
                            let cpos = self.active_nl_pos[cn as usize] as usize * m;
                            for q in 0..m {
                                let wgt = -sign * g[q];
                                gm_time_acc[cpos + q][0] += wgt * src_arr[rpos + q][0];
                                gm_time_acc[cpos + q][1] += wgt * src_arr[rpos + q][1];
                            }
                        }
                    }
                }
            }
            for (pos, &u) in self.active_nl_unknowns.iter().enumerate() {
                let buf = &mut fft_buf[..m];
                buf.copy_from_slice(&gm_time_acc[pos * m..(pos + 1) * m]);
                self.cfft.transform_unscaled(buf, true);
                let base = u as usize * k;
                for s in 0..k {
                    let ks = s as isize - h as isize;
                    let bin = if ks >= 0 {
                        ks as usize
                    } else {
                        m - (-ks) as usize
                    };
                    y[base + s][0] += buf[bin][0] * inv_m;
                    y[base + s][1] += buf[bin][1] * inv_m;
                }
            }
        }
    }

    fn solve_forward_at(
        &self,
        omega_in: f64,
        sb_in: usize,
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        let n_pac = self.n_pac;
        let k = self.k;
        if let Some(lu) = &self.pac_lu {
            wk.adj_sol[..n_pac].fill([0.0, 0.0]);
            for &(u, val) in &self.b_in {
                wk.adj_sol[u as usize * k + sb_in][0] += val;
            }
            for (i, &r) in lu.plan.row_perm.iter().enumerate() {
                wk.rhs_perm[i] = wk.adj_sol[r];
            }
            lu.plan.solve_factored_complex_perm_csr_into(
                &wk.vals[..lu.plan.n_slots],
                &wk.inv_pivots[..n_pac],
                &lu.u_off,
                &lu.u_col,
                &lu.u_slot,
                &mut wk.rhs_perm[..n_pac],
                &mut wk.x_perm[..n_pac],
            );
            for (i, &c) in lu.plan.col_perm.iter().enumerate() {
                wk.x_sol[c] = wk.x_perm[i];
            }
            return Ok(());
        }
        wk.adj_perm[..n_pac].fill([0.0, 0.0]);
        for &(u, val) in &self.b_in {
            wk.adj_perm[u as usize * k + sb_in][0] += val;
        }
        self.run_gmres_complex(omega_in, false, wk)
    }

    /// Right-preconditioned restarted complex GMRES(30).
    /// Reads initial RHS from `wk.adj_perm[..n_pac]` and writes the solution
    /// into `wk.x_sol` (`!transpose`) or `wk.adj_sol` (`transpose`), preserving
    /// `wk.x_sol` during transpose solves. Zero heap allocations.
    fn run_gmres_complex(
        &self,
        omega_in: f64,
        transpose: bool,
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        let n = self.n_pac;
        wk.gm_r[..n].copy_from_slice(&wk.adj_perm[..n]);
        if transpose {
            wk.adj_sol[..n].fill([0.0, 0.0]);
        } else {
            wk.x_sol[..n].fill([0.0, 0.0]);
        }
        let restart = GMRES_RESTART;
        let max_iters = self.hb.config().gmres_max_iters;
        let tol = self.hb.config().gmres_tol;
        let norm2 = |v: &[[f64; 2]]| -> f64 {
            v.iter()
                .map(|z| z[0] * z[0] + z[1] * z[1])
                .sum::<f64>()
                .sqrt()
        };
        let bnorm = norm2(&wk.gm_r[..n]);
        if bnorm == 0.0 {
            return Ok(());
        }
        let target = tol * bnorm;
        let mut total_iters = 0usize;
        while total_iters < max_iters {
            let beta = norm2(&wk.gm_r[..n]);
            if !beta.is_finite() {
                return Err(CircuitError::Singular);
            }
            if beta <= target {
                return Ok(());
            }
            let inv_b = 1.0 / beta;
            for i in 0..n {
                wk.gm_v[i] = [wk.gm_r[i][0] * inv_b, wk.gm_r[i][1] * inv_b];
            }
            wk.gm_g.fill([0.0, 0.0]);
            wk.gm_g[0] = [beta, 0.0];
            let mut steps = 0usize;
            for j in 0..restart {
                if total_iters >= max_iters {
                    break;
                }
                wk.rhs_perm[..n].copy_from_slice(&wk.gm_v[j * n..(j + 1) * n]);
                {
                    let pre = self.pac_pre.as_ref().expect("GMRES preconditioner");
                    let plan = &pre.tables.plan;
                    let n_slots = plan.n_slots;
                    if transpose {
                        for (i, &col) in plan.col_perm.iter().enumerate() {
                            wk.pre_rhs[i] = wk.rhs_perm[col];
                        }
                        plan.solve_transpose_complex_perm_csr_into(
                            &wk.pre_vals[..n_slots],
                            &wk.pre_inv[..n],
                            &pre.tables.u_off,
                            &pre.tables.u_col,
                            &pre.tables.u_slot,
                            &pre.tables.l_off,
                            &pre.tables.l_op,
                            &mut wk.pre_rhs[..n],
                        );
                        for (i, &row) in plan.row_perm.iter().enumerate() {
                            wk.gm_z[row] = wk.pre_rhs[i];
                        }
                    } else {
                        for (i, &row) in plan.row_perm.iter().enumerate() {
                            wk.pre_rhs[i] = wk.rhs_perm[row];
                        }
                        plan.solve_factored_complex_perm_csr_into(
                            &wk.pre_vals[..n_slots],
                            &wk.pre_inv[..n],
                            &pre.tables.u_off,
                            &pre.tables.u_col,
                            &pre.tables.u_slot,
                            &mut wk.pre_rhs[..n],
                            &mut wk.pre_xperm[..n],
                        );
                        for (i, &col) in plan.col_perm.iter().enumerate() {
                            wk.gm_z[col] = wk.pre_xperm[i];
                        }
                    }
                }
                self.jvp_complex_bufs(
                    omega_in,
                    transpose,
                    &wk.gm_z[..n],
                    &mut wk.gm_w[..n],
                    &wk.lin_coeff,
                    &wk.tout,
                    &mut wk.fft_buf,
                    &mut wk.gm_time_in,
                    &mut wk.gm_time_acc,
                    &mut wk.mu_reac_hat,
                );
                for i in 0..=j {
                    let mut hij = [0.0, 0.0];
                    for p in 0..n {
                        let prod = cmul_conj(wk.gm_v[i * n + p], wk.gm_w[p]);
                        hij[0] += prod[0];
                        hij[1] += prod[1];
                    }
                    wk.gm_h[i * restart + j] = hij;
                    for p in 0..n {
                        let prod = cmul(hij, wk.gm_v[i * n + p]);
                        wk.gm_w[p][0] -= prod[0];
                        wk.gm_w[p][1] -= prod[1];
                    }
                }
                let h_next = norm2(&wk.gm_w[..n]);
                wk.gm_h[(j + 1) * restart + j] = [h_next, 0.0];
                if h_next > 0.0 {
                    let inv = 1.0 / h_next;
                    for p in 0..n {
                        wk.gm_v[(j + 1) * n + p] = [wk.gm_w[p][0] * inv, wk.gm_w[p][1] * inv];
                    }
                }
                for i in 0..j {
                    let a = wk.gm_h[i * restart + j];
                    let b = wk.gm_h[(i + 1) * restart + j];
                    let cs = wk.gm_cs[i];
                    let sn = wk.gm_sn[i];
                    wk.gm_h[i * restart + j] = [
                        cs[0] * a[0] + cs[1] * a[1] + sn[0] * b[0] + sn[1] * b[1],
                        cs[0] * a[1] - cs[1] * a[0] + sn[0] * b[1] - sn[1] * b[0],
                    ];
                    wk.gm_h[(i + 1) * restart + j] = [
                        -sn[0] * a[0] + sn[1] * a[1] + cs[0] * b[0] - cs[1] * b[1],
                        -sn[0] * a[1] - sn[1] * a[0] + cs[0] * b[1] + cs[1] * b[0],
                    ];
                }
                let a = wk.gm_h[j * restart + j];
                let b = wk.gm_h[(j + 1) * restart + j];
                let r = (a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1]).sqrt();
                let (cs, sn) = if r == 0.0 {
                    ([1.0, 0.0], [0.0, 0.0])
                } else {
                    let inv_r = 1.0 / r;
                    ([a[0] * inv_r, a[1] * inv_r], [b[0] * inv_r, b[1] * inv_r])
                };
                wk.gm_cs[j] = cs;
                wk.gm_sn[j] = sn;
                let ga = wk.gm_g[j];
                wk.gm_g[j] = [cs[0] * ga[0] + cs[1] * ga[1], cs[0] * ga[1] - cs[1] * ga[0]];
                wk.gm_g[j + 1] = [
                    -sn[0] * ga[0] + sn[1] * ga[1],
                    -sn[0] * ga[1] - sn[1] * ga[0],
                ];
                wk.gm_h[j * restart + j] = [r, 0.0];
                wk.gm_h[(j + 1) * restart + j] = [0.0, 0.0];
                steps = j + 1;
                total_iters += 1;
                if (wk.gm_g[j + 1][0].powi(2) + wk.gm_g[j + 1][1].powi(2)).sqrt() <= target {
                    break;
                }
            }
            for i in (0..steps).rev() {
                let mut acc = wk.gm_g[i];
                for c in (i + 1)..steps {
                    let p = cmul(wk.gm_h[i * restart + c], wk.gm_y[c]);
                    acc[0] -= p[0];
                    acc[1] -= p[1];
                }
                wk.gm_y[i] = cdiv(acc, wk.gm_h[i * restart + i]);
            }
            wk.gm_u[..n].fill([0.0, 0.0]);
            for j in 0..steps {
                let yj = wk.gm_y[j];
                for i in 0..n {
                    let p = cmul(yj, wk.gm_v[j * n + i]);
                    wk.gm_u[i][0] += p[0];
                    wk.gm_u[i][1] += p[1];
                }
            }
            wk.rhs_perm[..n].copy_from_slice(&wk.gm_u[..n]);
            {
                let pre = self.pac_pre.as_ref().expect("GMRES preconditioner");
                let plan = &pre.tables.plan;
                let n_slots = plan.n_slots;
                if transpose {
                    for (i, &col) in plan.col_perm.iter().enumerate() {
                        wk.pre_rhs[i] = wk.rhs_perm[col];
                    }
                    plan.solve_transpose_complex_perm_csr_into(
                        &wk.pre_vals[..n_slots],
                        &wk.pre_inv[..n],
                        &pre.tables.u_off,
                        &pre.tables.u_col,
                        &pre.tables.u_slot,
                        &pre.tables.l_off,
                        &pre.tables.l_op,
                        &mut wk.pre_rhs[..n],
                    );
                    for (i, &row) in plan.row_perm.iter().enumerate() {
                        wk.gm_z[row] = wk.pre_rhs[i];
                    }
                } else {
                    for (i, &row) in plan.row_perm.iter().enumerate() {
                        wk.pre_rhs[i] = wk.rhs_perm[row];
                    }
                    plan.solve_factored_complex_perm_csr_into(
                        &wk.pre_vals[..n_slots],
                        &wk.pre_inv[..n],
                        &pre.tables.u_off,
                        &pre.tables.u_col,
                        &pre.tables.u_slot,
                        &mut wk.pre_rhs[..n],
                        &mut wk.pre_xperm[..n],
                    );
                    for (i, &col) in plan.col_perm.iter().enumerate() {
                        wk.gm_z[col] = wk.pre_xperm[i];
                    }
                }
            }
            if transpose {
                for i in 0..n {
                    wk.adj_sol[i][0] += wk.gm_z[i][0];
                    wk.adj_sol[i][1] += wk.gm_z[i][1];
                }
                self.jvp_complex_bufs(
                    omega_in,
                    true,
                    &wk.adj_sol[..n],
                    &mut wk.gm_w[..n],
                    &wk.lin_coeff,
                    &wk.tout,
                    &mut wk.fft_buf,
                    &mut wk.gm_time_in,
                    &mut wk.gm_time_acc,
                    &mut wk.mu_reac_hat,
                );
            } else {
                for i in 0..n {
                    wk.x_sol[i][0] += wk.gm_z[i][0];
                    wk.x_sol[i][1] += wk.gm_z[i][1];
                }
                self.jvp_complex_bufs(
                    omega_in,
                    false,
                    &wk.x_sol[..n],
                    &mut wk.gm_w[..n],
                    &wk.lin_coeff,
                    &wk.tout,
                    &mut wk.fft_buf,
                    &mut wk.gm_time_in,
                    &mut wk.gm_time_acc,
                    &mut wk.mu_reac_hat,
                );
            }
            for i in 0..n {
                wk.gm_r[i] = [
                    wk.adj_perm[i][0] - wk.gm_w[i][0],
                    wk.adj_perm[i][1] - wk.gm_w[i][1],
                ];
            }
            if norm2(&wk.gm_r[..n]) <= target {
                return Ok(());
            }
        }
        Ok(())
    }

    fn solve_transpose_direct(&self, wk: &mut PacWorker) {
        let lu = self.pac_lu.as_ref().expect("direct LU");
        let n_pac = self.n_pac;
        lu.plan.solve_transpose_complex_perm_csr_into(
            &wk.vals[..lu.plan.n_slots],
            &wk.inv_pivots[..n_pac],
            &lu.u_off,
            &lu.u_col,
            &lu.u_slot,
            &lu.l_off,
            &lu.l_op,
            &mut wk.adj_perm[..n_pac],
        );
        for (i, &r) in lu.plan.row_perm.iter().enumerate() {
            wk.adj_sol[r] = wk.adj_perm[i];
        }
    }

    pub(crate) fn solve_forward_rhs_into(
        &self,
        omega_in: f64,
        rhs_orig: &[[f64; 2]],
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        let n_pac = self.n_pac;
        if let Some(lu) = &self.pac_lu {
            for (i, &r) in lu.plan.row_perm.iter().enumerate() {
                wk.rhs_perm[i] = rhs_orig[r];
            }
            lu.plan.solve_factored_complex_perm_csr_into(
                &wk.vals[..lu.plan.n_slots],
                &wk.inv_pivots[..n_pac],
                &lu.u_off,
                &lu.u_col,
                &lu.u_slot,
                &mut wk.rhs_perm[..n_pac],
                &mut wk.x_perm[..n_pac],
            );
            for (i, &c) in lu.plan.col_perm.iter().enumerate() {
                wk.x_sol[c] = wk.x_perm[i];
            }
            return Ok(());
        }
        wk.adj_perm[..n_pac].copy_from_slice(&rhs_orig[..n_pac]);
        self.run_gmres_complex(omega_in, false, wk)
    }

    pub(crate) fn solve_transpose_rhs_into(
        &self,
        omega_in: f64,
        rhs_orig: &[[f64; 2]],
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        let n_pac = self.n_pac;
        if let Some(lu) = &self.pac_lu {
            for (i, &c) in lu.plan.col_perm.iter().enumerate() {
                wk.adj_perm[i] = rhs_orig[c];
            }
            self.solve_transpose_direct(wk);
            return Ok(());
        }
        wk.adj_perm[..n_pac].copy_from_slice(&rhs_orig[..n_pac]);
        self.run_gmres_complex(omega_in, true, wk)
    }

    pub(crate) fn solve_hb_and_prepare(
        &self,
        params: &[f64],
        wk: &mut PacWorker,
    ) -> Result<(), CircuitError> {
        if wk.cached_plan_id == self.plan_id && wk.cached_params.as_slice() == params {
            return Ok(());
        }
        wk.cached_plan_id = 0;
        let converged = self.hb.solve_single_and_capture_state(
            params,
            &mut wk.x_star[..self.n_pac],
            &mut wk.vt,
            &mut wk.tout,
            &mut wk.lin_coeff,
        )?;
        if !converged {
            return Err(CircuitError::Singular);
        }
        self.compute_deriv_ffts(wk);
        self.build_static_matrix(wk);
        wk.cached_params.clear();
        wk.cached_params.extend_from_slice(params);
        wk.cached_plan_id = self.plan_id;
        Ok(())
    }

    pub(crate) fn ensure_worker_for_self(&self, wk: &mut PacWorker) {
        let n_slots = self.pac_lu.as_ref().map_or(0, |t| t.plan.n_slots);
        let pre_slots = self.pac_pre.as_ref().map_or(0, |p| p.tables.plan.n_slots);
        wk.ensure(
            self.n,
            self.k,
            self.m,
            self.h,
            self.n * self.k,
            self.hb.nl_nodes().len(),
            self.hb.nl_n_outs(),
            self.hb.n_lin(),
            self.hb.derivs().len(),
            n_slots,
            pre_slots,
            self.active_nl_unknowns.len(),
            self.n_dev_ports,
            self.n_chg_ports,
            self.hb.param_count(),
            self.hess.len(),
            self.pac_pre.is_some(),
        );
    }

    /// Zero-allocation HB-PAC sweep at the configured `input_sideband`.
    ///
    /// `out_re` and `out_im` receive `[freq_idx][probe_idx][K]` where sideband
    /// index `0..K` corresponds to `-H..=+H`.
    pub fn solve_pac_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.solve_pac_with_sideband_into(params, freqs_hz, self.cfg.input_sideband, out_re, out_im)
    }

    /// Zero-allocation HB-PAC sweep with an explicit `input_sideband in [-H, H]`.
    pub fn solve_pac_with_sideband_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        input_sideband: isize,
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), CircuitError> {
        if input_sideband < -(self.h as isize) || input_sideband > self.h as isize {
            return Err(CircuitError::Shape(format!(
                "HB-PAC input sideband {input_sideband} is outside [-{}, +{}]",
                self.h, self.h
            )));
        }
        let n_probes = self.cfg.probes.len();
        self.check_args(params, freqs_hz, out_re, out_im, n_probes * self.k)?;
        if freqs_hz.is_empty() {
            return Ok(());
        }
        let sb_in = (input_sideband + self.h as isize) as usize;

        PAC_WORKER.with(|cell| -> Result<(), CircuitError> {
            let mut wk_guard = cell.borrow_mut();
            let wk = &mut *wk_guard;
            self.ensure_worker_for_self(wk);
            let converged = self.hb.solve_single_and_capture_state(
                params,
                &mut wk.x_star[..self.n_pac],
                &mut wk.vt,
                &mut wk.tout,
                &mut wk.lin_coeff,
            )?;
            if !converged {
                return Err(CircuitError::Singular);
            }
            self.compute_deriv_ffts(wk);
            self.build_static_matrix(wk);

            for (fi, &f_in) in freqs_hz.iter().enumerate() {
                let omega_in = std::f64::consts::TAU * f_in;
                self.stamp_and_factor_at_omega(omega_in, wk)?;
                self.solve_forward_at(omega_in, sb_in, wk)?;
                let base = fi * n_probes * self.k;
                for (pi, &probe) in self.cfg.probes.iter().enumerate() {
                    let src = probe * self.k;
                    let dst = base + pi * self.k;
                    for s in 0..self.k {
                        out_re[dst + s] = wk.x_sol[src + s][0];
                        out_im[dst + s] = wk.x_sol[src + s][1];
                    }
                }
            }
            Ok(())
        })
    }

    /// Reciprocal Periodic Transfer Function (PXF) via 1 complex transpose solve
    /// per frequency: `J_PAC(omega_in)^T mu = e_{output_unknown, output_sideband}`.
    ///
    /// `out_re` / `out_im` receive `[freq_idx][unknown][K]` (all input sources
    /// and sidebands simultaneously). Zero heap allocations once warm.
    pub fn solve_pac_pxf_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        output_unknown: usize,
        output_sideband: isize,
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), CircuitError> {
        if output_unknown >= self.n {
            return Err(CircuitError::Shape(format!(
                "PXF output unknown {output_unknown} >= {}",
                self.n
            )));
        }
        if output_sideband < -(self.h as isize) || output_sideband > self.h as isize {
            return Err(CircuitError::Shape(format!(
                "PXF output sideband {output_sideband} outside [-{}, +{}]",
                self.h, self.h
            )));
        }
        self.check_args(params, freqs_hz, out_re, out_im, self.n_pac)?;
        if freqs_hz.is_empty() {
            return Ok(());
        }
        let sb_out = (output_sideband + self.h as isize) as usize;
        let target_idx = output_unknown * self.k + sb_out;

        PAC_WORKER.with(|cell| -> Result<(), CircuitError> {
            let mut wk_guard = cell.borrow_mut();
            let wk = &mut *wk_guard;
            self.ensure_worker_for_self(wk);
            let converged = self.hb.solve_single_and_capture_state(
                params,
                &mut wk.x_star[..self.n_pac],
                &mut wk.vt,
                &mut wk.tout,
                &mut wk.lin_coeff,
            )?;
            if !converged {
                return Err(CircuitError::Singular);
            }
            self.compute_deriv_ffts(wk);
            self.build_static_matrix(wk);

            for (fi, &f_in) in freqs_hz.iter().enumerate() {
                let omega_in = std::f64::consts::TAU * f_in;
                self.stamp_and_factor_at_omega(omega_in, wk)?;
                if let Some(lu) = &self.pac_lu {
                    wk.adj_perm[..self.n_pac].fill([0.0, 0.0]);
                    for (i, &c) in lu.plan.col_perm.iter().enumerate() {
                        if c == target_idx {
                            wk.adj_perm[i] = [1.0, 0.0];
                            break;
                        }
                    }
                    self.solve_transpose_direct(wk);
                } else {
                    wk.adj_perm[..self.n_pac].fill([0.0, 0.0]);
                    wk.adj_perm[target_idx] = [1.0, 0.0];
                    self.run_gmres_complex(omega_in, true, wk)?;
                }
                let dst = fi * self.n_pac;
                for i in 0..self.n_pac {
                    out_re[dst + i] = wk.adj_sol[i][0];
                    out_im[dst + i] = wk.adj_sol[i][1];
                }
            }
            Ok(())
        })
    }

    /// Coupled HB $\rightarrow$ HB-PAC total-derivative VJP (exact $O(1)$
    /// sensitivity including LO operating-point shift).
    ///
    /// Given upstream complex cotangent `cot_re, cot_im` over `[freq][probe][K]`
    /// (for scalar loss $L$, $\text{Re}(\sum (\bar{u} - j\bar{v}) H)$):
    /// * Writes forward responses into `out_re`, `out_im`;
    /// * Writes total parameter gradients $\mathrm{d}L/\mathrm{d}\mathbf{p}$ into `out_grads`.
    ///
    /// Zero heap allocations after warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pac_vjp_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        cot_re: &[f64],
        cot_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.solve_pac_vjp_with_sideband_into(
            params,
            freqs_hz,
            self.cfg.input_sideband,
            cot_re,
            cot_im,
            out_re,
            out_im,
            out_grads,
        )
    }

    /// Contracts `-Re(mu^T dJ_PAC/dp w)` at `omega_in`: accumulates direct linear/reactive/mutual
    /// parameter sensitivities into `out_grads`, and nonlinear time-domain weights into `wk.w_g`/`wk.w_c`.
    /// Reads `mu` from `wk.adj_sol` and `w` from `wk.x_sol`.
    pub(crate) fn contract_mu_w_at_omega(
        &self,
        params: &[f64],
        omega_in: f64,
        wk: &mut PacWorker,
        out_grads: &mut [f64],
    ) {
        let (k, m, h) = (self.k, self.m, self.h);
        let inv_m = 1.0 / m as f64;
        let n_devs = self.dev_port_of_spec.len();
        let n_params = self.hb.param_count();

        if n_params > 0 {
            for pl in self.hb.param_lin() {
                let rb = pl.row as usize * k;
                let cb = pl.col as usize * k;
                let mut acc = 0.0f64;
                if !pl.reactive {
                    for s in 0..k {
                        let mu = wk.adj_sol[rb + s];
                        let x = wk.x_sol[cb + s];
                        acc += mu[0] * x[0] - mu[1] * x[1];
                    }
                    for deriv in &pl.derivs {
                        let dval = param_deriv_factor(deriv, params);
                        out_grads[deriv.param as usize] -= pl.sign * acc * dval;
                    }
                } else {
                    for s in 0..k {
                        let w_s = omega_in + (s as isize - h as isize) as f64 * self.omega0;
                        let mu = wk.adj_sol[rb + s];
                        let x = wk.x_sol[cb + s];
                        acc += w_s * (mu[0] * x[1] + mu[1] * x[0]);
                    }
                    for deriv in &pl.derivs {
                        let dval = param_deriv_factor(deriv, params);
                        out_grads[deriv.param as usize] += pl.sign * acc * dval;
                    }
                }
            }
            for mutual in self.hb.mutual_lin() {
                let mut slots = [(0u32, 0u8); 6];
                let n_slots = mutual_param_slots(mutual, &mut slots);
                if n_slots == 0 {
                    continue;
                }
                let kk = resolve_lin(mutual.k, params);
                let la = resolve_lin(mutual.la, params);
                let lb = resolve_lin(mutual.lb, params);
                let lin_stamps = self.hb.lin_stamps();
                for &coeff_idx in &[mutual.coeff_ab, mutual.coeff_ba] {
                    let stamp = &lin_stamps[coeff_idx as usize];
                    let rb = stamp.row as usize * k;
                    let cb = stamp.col as usize * k;
                    let mut acc = 0.0f64;
                    for s in 0..k {
                        let w_s = omega_in + (s as isize - h as isize) as f64 * self.omega0;
                        let mu = wk.adj_sol[rb + s];
                        let x = wk.x_sol[cb + s];
                        acc += w_s * (mu[0] * x[1] + mu[1] * x[0]);
                    }
                    for &(param, kind) in &slots[..n_slots] {
                        let factor = match kind {
                            0 => (la * lb).max(0.0).sqrt(),
                            1 => 0.5 * kk * (lb / la).max(0.0).sqrt(),
                            _ => 0.5 * kk * (la / lb).max(0.0).sqrt(),
                        };
                        // Stamp sign is -1 (`-j omega M`), so `-Re(mu * (-j omega dM) * X) = -acc * dM/dp`
                        out_grads[param as usize] -= acc * factor;
                    }
                }
            }
        }

        if !self.hb.nl_specs().is_empty() {
            for (pos, &u) in self.active_nl_unknowns.iter().enumerate() {
                let buf = &mut wk.fft_buf[..m];
                buf.fill([0.0, 0.0]);
                for s in 0..k {
                    let ks = s as isize - h as isize;
                    let bin = if ks >= 0 {
                        ks as usize
                    } else {
                        m - (-ks) as usize
                    };
                    buf[bin] = wk.x_sol[u as usize * k + s];
                }
                self.cfft.transform_unscaled(buf, true);
                wk.x_hat[pos * m..(pos + 1) * m].copy_from_slice(buf);

                buf.fill([0.0, 0.0]);
                for s in 0..k {
                    let ks = s as isize - h as isize;
                    let bin = if ks >= 0 {
                        ks as usize
                    } else {
                        m - (-ks) as usize
                    };
                    buf[bin] = wk.adj_sol[u as usize * k + s];
                }
                self.cfft.transform_unscaled(buf, false);
                wk.mu_hat[pos * m..(pos + 1) * m].copy_from_slice(buf);

                if self.active_is_charge_row[pos] {
                    buf.fill([0.0, 0.0]);
                    for s in 0..k {
                        let ks = s as isize - h as isize;
                        let w_s = omega_in + ks as f64 * self.omega0;
                        let bin = if ks >= 0 {
                            ks as usize
                        } else {
                            m - (-ks) as usize
                        };
                        let mu = wk.adj_sol[u as usize * k + s];
                        buf[bin] = [-w_s * mu[1], w_s * mu[0]];
                    }
                    self.cfft.transform_unscaled(buf, false);
                    wk.mu_reac_hat[pos * m..(pos + 1) * m].copy_from_slice(buf);
                }
            }

            for (si, spec) in self.hb.nl_specs().iter().enumerate() {
                let mu_arr = if spec.reactive {
                    &wk.mu_reac_hat
                } else {
                    &wk.mu_hat
                };
                for (ji, port) in spec.ports.iter().enumerate() {
                    let w_dst = if !spec.reactive {
                        let slot = self.dev_port_of_spec[si][ji] as usize;
                        &mut wk.w_g[slot * m..(slot + 1) * m]
                    } else {
                        let slot = self.chg_port_of_spec[si - n_devs][ji] as usize;
                        &mut wk.w_c[slot * m..(slot + 1) * m]
                    };
                    for &(row, sign) in &spec.rows {
                        let rpos = self.active_nl_pos[row as usize] as usize * m;
                        let s_inv_m = sign * inv_m;
                        match (port.cp_unk, port.cn_unk) {
                            (Some(cp), Some(cn)) => {
                                let pa = self.active_nl_pos[cp as usize] as usize * m;
                                let pb = self.active_nl_pos[cn as usize] as usize * m;
                                for q in 0..m {
                                    let mr = mu_arr[rpos + q][0];
                                    let mi = mu_arr[rpos + q][1];
                                    let xr = wk.x_hat[pa + q][0] - wk.x_hat[pb + q][0];
                                    let xi = wk.x_hat[pa + q][1] - wk.x_hat[pb + q][1];
                                    w_dst[q] -= s_inv_m * (mr * xr - mi * xi);
                                }
                            }
                            (Some(cp), None) => {
                                let pa = self.active_nl_pos[cp as usize] as usize * m;
                                for q in 0..m {
                                    let mr = mu_arr[rpos + q][0];
                                    let mi = mu_arr[rpos + q][1];
                                    let xr = wk.x_hat[pa + q][0];
                                    let xi = wk.x_hat[pa + q][1];
                                    w_dst[q] -= s_inv_m * (mr * xr - mi * xi);
                                }
                            }
                            (None, Some(cn)) => {
                                let pb = self.active_nl_pos[cn as usize] as usize * m;
                                for q in 0..m {
                                    let mr = mu_arr[rpos + q][0];
                                    let mi = mu_arr[rpos + q][1];
                                    let xr = -wk.x_hat[pb + q][0];
                                    let xi = -wk.x_hat[pb + q][1];
                                    w_dst[q] -= s_inv_m * (mr * xr - mi * xi);
                                }
                            }
                            (None, None) => {}
                        }
                    }
                }
            }
        }
    }

    /// Evaluates compiled 2nd-order mixed partials across all `M` samples of `wk.vt`
    /// and pulls `(wk.w_g, wk.w_c)` into `wk.v_bar_time` (accumulating via `+=`)
    /// and `out_grads`.
    pub(crate) fn eval_hess_accumulate_into(
        &self,
        params: &[f64],
        wk: &mut PacWorker,
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        let m = self.m;
        let n_params = self.hb.param_count();
        if n_params == 0 || self.hb.nl_specs().is_empty() {
            return Ok(());
        }
        wk.x_time_full[..m * self.n].fill(0.0);
        for (row, &u) in self.hb.nl_nodes().iter().enumerate() {
            let src_base = row * m;
            let u = u as usize;
            for q in 0..m {
                wk.x_time_full[q * self.n + u] = wk.vt[src_base + q];
            }
        }
        for q in 0..m {
            wk.params_m[q * n_params..(q + 1) * n_params].copy_from_slice(params);
        }
        let n_hess = self.hess.len();
        if n_hess > 0 {
            self.hess.eval_block(
                &wk.x_time_full[..m * self.n],
                &wk.params_m[..m * n_params],
                m,
                n_params,
                RealKernel::Scalar,
                &mut wk.hess_out[..m * n_hess],
            )?;
        }

        let node_row = self.hb.node_row();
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
                            let (cp, cn) = self.hess.device_ports[device as usize][l as usize];
                            add_nl_node_wt(node_row, &mut wk.v_bar_time, m, q, cp, cn, wj * val);
                        }
                        if l > j && wl != 0.0 {
                            let (cp, cn) = self.hess.device_ports[device as usize][j as usize];
                            add_nl_node_wt(node_row, &mut wk.v_bar_time, m, q, cp, cn, wl * val);
                        }
                    }
                    HessTarget::StateCharge { charge, j, l } => {
                        let base = self.charge_port_base[charge as usize] as usize;
                        let wj = wk.w_c[(base + j as usize) * m + q];
                        let wl = wk.w_c[(base + l as usize) * m + q];
                        if wj != 0.0 {
                            let (cp, cn) = self.hess.charge_ports[charge as usize][l as usize];
                            add_nl_node_wt(node_row, &mut wk.v_bar_time, m, q, cp, cn, wj * val);
                        }
                        if l > j && wl != 0.0 {
                            let (cp, cn) = self.hess.charge_ports[charge as usize][j as usize];
                            add_nl_node_wt(node_row, &mut wk.v_bar_time, m, q, cp, cn, wl * val);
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
        Ok(())
    }

    /// Maps `wk.v_bar_time` (on `nl_nodes`) plus optional `v_bar_extra[u * m + q]`
    /// (for `u in extra_nodes`) to `wk.x_bar[..n_pac]` via `E^T` and runs 1 HB transpose solve.
    pub(crate) fn pullback_vbar_with_extra_to_hb_into(
        &self,
        params: &[f64],
        wk: &mut PacWorker,
        extra_nodes: &[u32],
        v_bar_extra: &[f64],
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        let (k, m, h) = (self.k, self.m, self.h);
        let n_params = self.hb.param_count();
        if n_params == 0 {
            return Ok(());
        }
        wk.x_bar[..self.n_pac].fill(0.0);
        let fft = self.hb.fft_scalar();
        let mf = m as f64;
        let half_m = 0.5 * mf;
        for (row, &u) in self.hb.nl_nodes().iter().enumerate() {
            fft.dft_from_time(
                &wk.v_bar_time[row * m..(row + 1) * m],
                &mut wk.spec_tmp[..k],
            );
            let dst = u as usize * k;
            wk.x_bar[dst] += mf * wk.spec_tmp[0];
            for kk in 1..=h {
                wk.x_bar[dst + 2 * kk - 1] += half_m * wk.spec_tmp[2 * kk - 1];
                wk.x_bar[dst + 2 * kk] += half_m * wk.spec_tmp[2 * kk];
            }
        }
        for &u in extra_nodes {
            let u_idx = u as usize;
            let src = &v_bar_extra[u_idx * m..(u_idx + 1) * m];
            if !src.iter().any(|&v| v != 0.0) {
                continue;
            }
            fft.dft_from_time(src, &mut wk.spec_tmp[..k]);
            let dst = u_idx * k;
            wk.x_bar[dst] += mf * wk.spec_tmp[0];
            for kk in 1..=h {
                wk.x_bar[dst + 2 * kk - 1] += half_m * wk.spec_tmp[2 * kk - 1];
                wk.x_bar[dst + 2 * kk] += half_m * wk.spec_tmp[2 * kk];
            }
        }
        self.hb.hb_transpose_pullback_into(
            params,
            &wk.x_star[..self.n_pac],
            &wk.vt,
            &wk.tout,
            &wk.lin_coeff,
            &wk.x_bar[..self.n_pac],
            out_grads,
        )
    }

    pub(crate) fn pullback_vbar_to_hb_into(
        &self,
        params: &[f64],
        wk: &mut PacWorker,
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.pullback_vbar_with_extra_to_hb_into(params, wk, &[], &[], out_grads)
    }

    /// Coupled HB $\rightarrow$ HB-PAC VJP with an explicit `input_sideband in [-H, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pac_vjp_with_sideband_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        input_sideband: isize,
        cot_re: &[f64],
        cot_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        if input_sideband < -(self.h as isize) || input_sideband > self.h as isize {
            return Err(CircuitError::Shape(format!(
                "HB-PAC input sideband {input_sideband} is outside [-{}, +{}]",
                self.h, self.h
            )));
        }
        let n_probes = self.cfg.probes.len();
        let unit = n_probes * self.k;
        self.check_args(params, freqs_hz, out_re, out_im, unit)?;
        let need_cot = freqs_hz.len() * unit;
        if cot_re.len() < need_cot || cot_im.len() < need_cot {
            return Err(CircuitError::Shape(format!(
                "HB-PAC cotangent buffers need {need_cot} elements"
            )));
        }
        let n_params = self.hb.param_count();
        if out_grads.len() < n_params {
            return Err(CircuitError::Shape(format!(
                "HB-PAC gradient buffer needs {n_params} elements, got {}",
                out_grads.len()
            )));
        }
        out_grads[..n_params].fill(0.0);
        if freqs_hz.is_empty() {
            return Ok(());
        }
        let sb_in = (input_sideband + self.h as isize) as usize;
        let (k, m) = (self.k, self.m);

        PAC_WORKER.with(|cell| -> Result<(), CircuitError> {
            let mut wk_guard = cell.borrow_mut();
            let wk = &mut *wk_guard;
            self.ensure_worker_for_self(wk);
            self.solve_hb_and_prepare(params, wk)?;

            wk.w_g[..self.n_dev_ports * m].fill(0.0);
            wk.w_c[..self.n_chg_ports * m].fill(0.0);

            for (fi, &f_in) in freqs_hz.iter().enumerate() {
                let omega_in = std::f64::consts::TAU * f_in;
                self.stamp_and_factor_at_omega(omega_in, wk)?;
                self.solve_forward_at(omega_in, sb_in, wk)?;

                let base = fi * unit;
                for (pi, &probe) in self.cfg.probes.iter().enumerate() {
                    let src = probe * k;
                    let dst = base + pi * k;
                    for s in 0..k {
                        out_re[dst + s] = wk.x_sol[src + s][0];
                        out_im[dst + s] = wk.x_sol[src + s][1];
                    }
                }

                // Build unconjugated transpose RHS: bar_u - j bar_v
                if let Some(lu) = &self.pac_lu {
                    wk.adj_sol[..self.n_pac].fill([0.0, 0.0]);
                    for (pi, &probe) in self.cfg.probes.iter().enumerate() {
                        let dst = probe * k;
                        let src = base + pi * k;
                        for s in 0..k {
                            wk.adj_sol[dst + s][0] += cot_re[src + s];
                            wk.adj_sol[dst + s][1] -= cot_im[src + s];
                        }
                    }
                    for (i, &c) in lu.plan.col_perm.iter().enumerate() {
                        wk.adj_perm[i] = wk.adj_sol[c];
                    }
                    self.solve_transpose_direct(wk);
                } else {
                    wk.adj_perm[..self.n_pac].fill([0.0, 0.0]);
                    for (pi, &probe) in self.cfg.probes.iter().enumerate() {
                        let dst = probe * k;
                        let src = base + pi * k;
                        for s in 0..k {
                            wk.adj_perm[dst + s][0] += cot_re[src + s];
                            wk.adj_perm[dst + s][1] -= cot_im[src + s];
                        }
                    }
                    self.run_gmres_complex(omega_in, true, wk)?;
                }

                self.contract_mu_w_at_omega(params, omega_in, wk, out_grads);
            }

            // Operating-point shift pullback: 1 eval of 2nd-order partials + 1 HB transpose solve.
            if n_params > 0 && !self.hb.nl_specs().is_empty() {
                let n_nl_nodes = self.hb.nl_nodes().len();
                wk.v_bar_time[..n_nl_nodes * m].fill(0.0);
                self.eval_hess_accumulate_into(params, wk, out_grads)?;
                self.pullback_vbar_to_hb_into(params, wk, out_grads)?;
            }

            Ok(())
        })
    }
}

#[inline]
fn add_nl_node_wt(
    node_row: &[u32],
    v_bar: &mut [f64],
    m: usize,
    q: usize,
    cp: crate::NodeId,
    cn: crate::NodeId,
    val: f64,
) {
    if cp != GND {
        if let Some(&row) = node_row.get(cp.0 as usize) {
            if row != u32::MAX {
                v_bar[row as usize * m + q] += val;
            }
        }
    }
    if cn != GND {
        if let Some(&row) = node_row.get(cn.0 as usize) {
            if row != u32::MAX {
                v_bar[row as usize * m + q] -= val;
            }
        }
    }
}
