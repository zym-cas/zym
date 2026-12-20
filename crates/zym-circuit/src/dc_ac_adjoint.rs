//! Compiled $O(1)$ coupled DC→AC total-derivative adjoint.
//!
//! The AC small-signal matrix at a solved operating point is
//! `A_k = Y_lin(p) + G_nl(x*,p) + j omega_k (M(p) + C_nl(x*,p))`.
//! Differentiating a complex output functional through both the AC solve and
//! the DC operating point gives
//!
//! ```text
//! dL/dp = direct AC + (dL/dx*)^T dx*/dp,
//! J_dc(x*)^T lambda = dL/dx*.
//! ```
//!
//! The AC part is obtained with **one** complex LU factorization per
//! frequency (shared by the primal and the transpose solve), the frequency
//! contraction is `O(K)` per stamp, and the bias-shift part needs **one** real
//! DC transpose solve per corner. The second derivatives are compiled once at
//! plan-build time into a single multi-output fused programme.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use zym_core::{ExprId, SimdMode, SymbolId};
use zym_rules::{diff, simplify_fast, subs};

use crate::ac_plan::{AcPlanConfig, ElemDerivStamp, SparseAcPlan};
use crate::ac_simd::AlignedBuf;
use crate::adjoint::AdjointProgram;
use crate::dc_nonlinear::{
    block_kernel, dc_adaptive_kernel, dc_kernel, AcBaseValue, DcBatchResult, DcSolveConfig,
    NonlinearAcTemplate, NonlinearDcPlan, NonlinearNetlist,
};
use crate::dc_simd::RealKernel;
use crate::freq_contract::contract_stamps_strided;
use crate::netlist::{NodeId, GND};
use crate::CircuitError;

/// Bode loss used by [`CoupledDcAcAdjointPlan::solve_dc_ac_bode_mse_vjp_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodeLossKind {
    /// `sum_k w_k |H_k - T_k|^2` on the complex response.
    ComplexMse,
    /// `sum_k w_k (20 log10 |H_k| - T_k)^2` with a real `T_k` in dB.
    MagDbMse,
    /// `sum_k w_k (|H_k| - T_k)^2` with a real `T_k`.
    MagLinearMse,
}

/// One general symbolic element value `{a*b + c}`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ValueDeriv {
    Static,
    Param(u32),
    Pair { a: u32, b: u32, inverse: bool },
    Expr(u32),
}

/// How the unit matrix stamp is chained to the physical element value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Chain {
    /// The stamp coefficient is the element value itself (`C`, `L`, `gm`, ...).
    Value,
    /// The stamp coefficient is the conductance `1/R` of a resistor value.
    Conductance,
    /// No parameter dependence (fixed source / ideal element).
    None,
}

/// What a frequency-contraction stamp differentiates.
#[derive(Clone, Copy, Debug)]
enum ContractTarget {
    /// Original netlist element value (resistance, capacitance, source value).
    Element(u32),
    /// One nonlinear conductance port `dI_d/dv_j`.
    DevicePort { device: u32, port: u32 },
    /// One charge transcapacitance slot `sign * dQ_q/dv_j`.
    ChargeSlot { charge: u32, port: u32, sign: f64 },
    /// One mutual-inductance chain-rule entry.
    Mutual(usize),
}

/// One mutual-inductance chain-rule contraction (`dM/dk`, `dM/dL_a`,
/// `dM/dL_b`).
#[derive(Clone, Copy, Debug)]
struct MutualTarget {
    record: u32,
    which: u8,
    deriv: ValueDeriv,
}

#[derive(Clone, Copy, Debug)]
enum HessInput {
    Node(u32),
    Param(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum HessTarget {
    StateCurrent { device: u32, j: u32, l: u32 },
    StateCharge { charge: u32, j: u32, l: u32 },
    MixedCurrent { device: u32, j: u32, param: u32 },
    MixedCharge { charge: u32, j: u32, param: u32 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HessEntry {
    pub(crate) target: HessTarget,
    /// `dslot/dparam` for templated mixed rows; `1` on the inline path.
    pub(crate) scale: f64,
}

/// One fused programme containing every unique second derivative at the
/// operating point.
#[derive(Clone)]
pub(crate) struct HessProgram {
    program: AdjointProgram,
    inputs: Vec<HessInput>,
    pub(crate) entries: Vec<HessEntry>,
    n_outs: usize,
    n_inputs: usize,
    pub(crate) device_ports: Vec<Vec<(NodeId, NodeId)>>,
    pub(crate) charge_ports: Vec<Vec<(NodeId, NodeId)>>,
    /// When present, the second derivatives are served by equation-signature
    /// templates (Batch C12h) instead of one inlined tree per device.
    ///
    /// `programs[k]` evaluates shape `k`'s second derivatives with inputs
    /// `(3 ports, all local slots)`; `plan.outputs` maps each programme output
    /// back to `(instance, j, l/slot)`. This is what makes the compiled size
    /// depend on the number of *shapes* rather than the number of devices.
    pub(crate) templated: Option<TemplatedHess>,
}

/// Per-shape programmes plus the output map, used when templating is active.
#[derive(Clone)]
pub(crate) struct TemplatedHess {
    /// One programme per distinct equation shape.
    pub programs: Vec<AdjointProgram>,
    /// Every output, tagged with the shape and instance that produced it.
    pub outputs: Vec<TemplatedOutput>,
    /// `[instance]` port node pairs `[(g,b),(s,b),(d,b)]`.
    pub ports: Vec<[[NodeId; 2]; 4]>,
    /// `[shape]` instance indices, ascending and deduplicated.
    ///
    /// Precomputed at compile time so the hot loop performs no allocation.
    pub shape_instances: Vec<Vec<u32>>,
    /// `[instance]` resolved slot bindings, in `ekv_slot` order.
    ///
    /// This is the data the programme needs *per lane*: every instance of a
    /// shape supplies its own card values (`VTO`, `W`, `DVT`, …) even though it
    /// shares the compiled equation body. Resolving them here — rather than
    /// from a constant table — is what makes the templated evaluation exact.
    pub slots: Vec<Vec<crate::device_template::ParamBinding>>,
}

/// One templated output entry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TemplatedOutput {
    /// Shape index.
    pub shape: u32,
    /// Output index inside that shape's programme.
    pub local: u32,
    /// Instance index.
    pub inst: u32,
    /// What this output is.
    pub target: HessTarget,
    /// `d(slot)/d(param)` for a mixed output: 1 for `Global`, `scale` for
    /// `Affine`, and the row is dropped for `Const`. Applies the chain rule the
    /// templating architecture requires.
    pub scale: f64,
}

impl std::fmt::Debug for HessProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HessProgram")
            .field("entries", &self.entries.len())
            .field("inputs", &self.n_inputs)
            .finish()
    }
}

#[derive(Default)]
struct HessScratch {
    vars: Vec<f64>,
    outs: Vec<f64>,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

/// Scratch for the templated second-derivative programmes.
#[derive(Default)]
struct TplScratch {
    vars: Vec<f64>,
    outs: Vec<f64>,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

thread_local! {
    static TPL_SCRATCH: RefCell<TplScratch> = const { RefCell::new(TplScratch {
        vars: Vec::new(),
        outs: Vec::new(),
        var_ptrs: Vec::new(),
        out_ptrs: Vec::new(),
    }) };
}

#[derive(Default)]
struct BodeScratch {
    re: Vec<f64>,
    im: Vec<f64>,
    zero: Vec<f64>,
}

thread_local! {
    static BODE_SCRATCH: RefCell<BodeScratch> = RefCell::new(BodeScratch::default());
}

struct ExprScratch {
    vars: Vec<f64>,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

thread_local! {
    static EXPR_SCRATCH: RefCell<ExprScratch> = const { RefCell::new(ExprScratch {
        vars: Vec::new(),
        var_ptrs: Vec::new(),
        out_ptrs: Vec::new(),
    }) };
    static HESS_SCRATCH: RefCell<HessScratch> = const { RefCell::new(HessScratch {
        vars: Vec::new(),
        outs: Vec::new(),
        var_ptrs: Vec::new(),
        out_ptrs: Vec::new(),
    }) };
    /// Per-corner AC element values and the frequency-contraction arrays.
    static COUPLED_SCRATCH: RefCell<CoupledScratch> = RefCell::new(CoupledScratch::new());
}

struct CoupledScratch {
    values: Vec<f64>,
    ac_outs: Vec<f64>,
    ac_exprs: Vec<f64>,
    h_re: Vec<f64>,
    h_im: Vec<f64>,
    stamp_re: Vec<f64>,
    stamp_im: Vec<f64>,
    w_lin: Vec<f64>,
    w_g: Vec<f64>,
    w_c: Vec<f64>,
    w_lin_im: Vec<f64>,
    w_g_im: Vec<f64>,
    w_c_im: Vec<f64>,
    x_bar: Vec<f64>,
    g_direct: Vec<f64>,
    x_bar_im: Vec<f64>,
    g_direct_im: Vec<f64>,
    g_bias: Vec<f64>,
    g_bias_im: Vec<f64>,
    expr_out: Vec<f64>,
    x_star: Vec<f64>,
    hess: Vec<f64>,
    values_all: Vec<f64>,
    expr_all: Vec<f64>,
    stamp_block_re: Vec<f64>,
    stamp_block_im: Vec<f64>,
    lu: AlignedBuf,
    inv: AlignedBuf,
    x_stride: Vec<f64>,
    adj_stride: Vec<f64>,
    contract_re: Vec<f64>,
    contract_im: Vec<f64>,
    stamp_w: Vec<f64>,
    w_mutual: Vec<f64>,
    dc_iters: Vec<usize>,
    dc_res: Vec<f64>,
    dc_conv: Vec<bool>,
}

impl CoupledScratch {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            ac_outs: Vec::new(),
            ac_exprs: Vec::new(),
            h_re: Vec::new(),
            h_im: Vec::new(),
            stamp_re: Vec::new(),
            stamp_im: Vec::new(),
            w_lin: Vec::new(),
            w_g: Vec::new(),
            w_c: Vec::new(),
            w_lin_im: Vec::new(),
            w_g_im: Vec::new(),
            w_c_im: Vec::new(),
            x_bar: Vec::new(),
            g_direct: Vec::new(),
            x_bar_im: Vec::new(),
            g_direct_im: Vec::new(),
            g_bias: Vec::new(),
            g_bias_im: Vec::new(),
            expr_out: Vec::new(),
            x_star: Vec::new(),
            hess: Vec::new(),
            values_all: Vec::new(),
            expr_all: Vec::new(),
            stamp_block_re: Vec::new(),
            stamp_block_im: Vec::new(),
            lu: AlignedBuf::default(),
            inv: AlignedBuf::default(),
            x_stride: Vec::new(),
            adj_stride: Vec::new(),
            contract_re: Vec::new(),
            contract_im: Vec::new(),
            stamp_w: Vec::new(),
            w_mutual: Vec::new(),
            dc_iters: Vec::new(),
            dc_res: Vec::new(),
            dc_conv: Vec::new(),
        }
    }
}

/// Per-thread scratch for one frequency-range task in the single-corner path.
#[derive(Default)]
struct FreqScratch {
    h_re: Vec<f64>,
    h_im: Vec<f64>,
    stamp_re: Vec<f64>,
    stamp_im: Vec<f64>,
    contract_re: Vec<f64>,
    contract_im: Vec<f64>,
    stamp_w: Vec<f64>,
    partial: Vec<f64>,
}

impl FreqScratch {
    fn ensure(&mut self, n_freq: usize, n_stamps: usize, n_targets: usize) {
        if self.h_re.len() < n_freq {
            self.h_re.resize(n_freq, 0.0);
            self.h_im.resize(n_freq, 0.0);
        }
        if self.stamp_re.len() < n_stamps * n_freq {
            self.stamp_re.resize(n_stamps * n_freq, 0.0);
            self.stamp_im.resize(n_stamps * n_freq, 0.0);
        }
        if self.contract_re.len() < n_freq {
            self.contract_re.resize(n_freq, 0.0);
            self.contract_im.resize(n_freq, 0.0);
        }
        if self.stamp_w.len() < n_stamps {
            self.stamp_w.resize(n_stamps, 0.0);
        }
        if self.partial.len() < n_targets {
            self.partial.resize(n_targets, 0.0);
        }
    }
}

thread_local! {
    static FREQ_SCRATCH: RefCell<FreqScratch> = RefCell::new(FreqScratch::default());
    /// Dispatcher-owned partial contraction buffer handed to frequency tasks.
    static PART_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// A raw pointer whose pointees are partitioned across pool tasks.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

// SAFETY: callers only hand out disjoint ranges of the pointee.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// # Safety
    /// `offset` must stay inside the original allocation.
    unsafe fn offset(self, offset: usize) -> *mut T {
        self.0.add(offset)
    }

    fn as_ptr(self) -> *mut T {
        self.0
    }
}

/// A compiled coupled DC→AC adjoint plan.
///
/// Build it with [`NonlinearDcPlan::compile_dc_ac_adjoint_plan`] (or the
/// `compile_dc_ac_adjoint_plan` facade on `NonlinearNetlist` / `SpiceCircuit`).
#[derive(Clone)]
pub struct CoupledDcAcAdjointPlan {
    dc: NonlinearDcPlan,
    template: NonlinearAcTemplate,
    probes: Vec<NodeId>,
    probe_unknowns: Vec<usize>,
    probe_plans: Vec<SparseAcPlan>,
    stamps: Vec<ElemDerivStamp>,
    targets: Vec<ContractTarget>,
    mutual_targets: Vec<MutualTarget>,
    chains: Vec<Chain>,
    hess: HessProgram,
    value_derivs: Vec<ValueDeriv>,
    expr_partial_program: Option<AdjointProgram>,
    expr_partial_map: Vec<(u32, u32)>,
    device_port_base: Vec<u32>,
    charge_port_base: Vec<u32>,
    n_params: usize,
}

impl std::fmt::Debug for CoupledDcAcAdjointPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoupledDcAcAdjointPlan")
            .field("unknowns", &self.dc.unknowns())
            .field("params", &self.n_params)
            .field("probes", &self.probes.len())
            .field("stamps", &self.stamps.len())
            .field("hess_entries", &self.hess.entries.len())
            .finish()
    }
}

impl CoupledDcAcAdjointPlan {
    /// Compiles the coupled plan for `probes` using an explicit excitation source index.
    pub fn compile_with_excitation(
        dc: &NonlinearDcPlan,
        netlist: &NonlinearNetlist,
        probes: &[NodeId],
        excitation: Option<usize>,
    ) -> Result<Self, CircuitError> {
        if probes.is_empty() {
            return Err(CircuitError::Shape(
                "coupled DC→AC adjoint needs at least one probe".into(),
            ));
        }
        let probe_unknowns: Vec<usize> = probes
            .iter()
            .map(|&probe| {
                dc.net()
                    .node_unknown(probe)
                    .ok_or_else(|| CircuitError::Shape("probe is not a circuit node".into()))
            })
            .collect::<Result<_, _>>()?;
        let mut ac_cfg = AcPlanConfig::new(probes[0], GND);
        ac_cfg.excitation = excitation;
        let template = dc.compile_ac_template(ac_cfg)?;
        let probe_plans: Vec<SparseAcPlan> = probes
            .iter()
            .map(|&probe| template.ac_plan().with_output(probe, GND))
            .collect();

        // ---- contraction stamps -----------------------------------------
        let n_original = dc.net().elements().len();
        let mut stamps = Vec::new();
        let mut targets = Vec::new();
        let mut chains = vec![Chain::None; n_original];
        for (index, element) in dc.net().elements().iter().enumerate() {
            if let Some((stamp, chain)) = unit_stamp(&probe_plans[0], dc.net(), element) {
                stamps.push(stamp);
                targets.push(ContractTarget::Element(index as u32));
                chains[index] = chain;
            }
        }
        let mut device_port_base = Vec::with_capacity(netlist.devices().len() + 1);
        let mut port_index = 0u32;
        for (d, device) in netlist.devices().iter().enumerate() {
            device_port_base.push(port_index);
            for (j, _) in device.ports.iter().enumerate() {
                let element = template
                    .deriv_elements()
                    .get(port_index as usize)
                    .copied()
                    .ok_or(CircuitError::Shape(
                        "AC derivative element table is shorter than ports".into(),
                    ))?;
                stamps.push(probe_plans[0].element_stamp(element));
                targets.push(ContractTarget::DevicePort {
                    device: d as u32,
                    port: j as u32,
                });
                port_index += 1;
            }
        }
        device_port_base.push(port_index);

        let mut charge_port_base = Vec::with_capacity(netlist.charges().len() + 1);
        let mut charge_index = 0u32;
        let extra: Vec<(usize, usize, usize)> = probe_plans[0].extra_reactive_entries().collect();
        let mut extra_cursor = 0usize;
        for (q, charge) in netlist.charges().iter().enumerate() {
            charge_port_base.push(charge_index);
            for (j, &(cp, cn)) in charge.ports.iter().enumerate() {
                for &(row_node, row_flip) in &[(charge.out_p, false), (charge.out_n, true)] {
                    let Some(_row) = dc.net().node_unknown(row_node) else {
                        continue;
                    };
                    for &(col_node, col_sign) in &[(cp, 1.0f64), (cn, -1.0f64)] {
                        let Some(_col) = dc.net().node_unknown(col_node) else {
                            continue;
                        };
                        let (row, col, _) = *extra.get(extra_cursor).ok_or_else(|| {
                            CircuitError::Shape("AC extra reactive table is short".into())
                        })?;
                        let sign = if row_flip { -col_sign } else { col_sign };
                        stamps.push(probe_plans[0].map_stamp(row, col, 0.0, 1.0));
                        targets.push(ContractTarget::ChargeSlot {
                            charge: q as u32,
                            port: j as u32,
                            sign,
                        });
                        extra_cursor += 1;
                    }
                }
            }
            // One dense slot per `(charge, port)` pair: terminal charges whose
            // reference node is GND contribute no stamp but still need a slot,
            // so the reverse pass can index `base + port` for every pair.
            charge_index += charge.ports.len() as u32;
        }
        charge_port_base.push(charge_index);

        // Mutual-inductance chain-rule entries. `dM/dk = sqrt(La Lb)`,
        // `dM/dLa = M/(2 La)` and `dM/dLb = M/(2 Lb)` are evaluated per corner
        // from the AC value table; `deriv` maps each value to parameters.
        let mut mutual_targets: Vec<MutualTarget> = Vec::new();
        for (m, record) in netlist.net().mutual_inductances().iter().enumerate() {
            let branch_a = netlist.net().inductor_branch(record.ind_a).ok_or_else(|| {
                CircuitError::Shape("mutual inductance references a non-inductor".into())
            })?;
            let branch_b = netlist.net().inductor_branch(record.ind_b).ok_or_else(|| {
                CircuitError::Shape("mutual inductance references a non-inductor".into())
            })?;
            let ba = netlist.net().branch_unknown(branch_a);
            let bb = netlist.net().branch_unknown(branch_b);
            let coupling = mutual_deriv(netlist, record.coupling)?;
            let la = mutual_deriv(netlist, netlist.net().elements()[record.ind_a].value())?;
            let lb = mutual_deriv(netlist, netlist.net().elements()[record.ind_b].value())?;
            for (which, deriv) in [(0u8, coupling), (1u8, la), (2u8, lb)] {
                stamps.push(probe_plans[0].map_stamp(ba, bb, 0.0, 1.0));
                targets.push(ContractTarget::Mutual(mutual_targets.len()));
                mutual_targets.push(MutualTarget {
                    record: m as u32,
                    which,
                    deriv,
                });
                stamps.push(probe_plans[0].map_stamp(bb, ba, 0.0, 1.0));
                targets.push(ContractTarget::Mutual(mutual_targets.len()));
                mutual_targets.push(MutualTarget {
                    record: m as u32,
                    which,
                    deriv,
                });
            }
        }

        // Equation-signature templating (Batch C12h). The inline Hessian grows
        // one second-derivative tree per device and overflows `zym_jit`'s 16-bit
        // SSA space from ~12 devices; the templated path carries one tree per
        // distinct equation *shape*, so the compiled size stops depending on
        // transistor count.
        // Templating is engaged only where the inline path provably cannot
        // work: from ~12 devices the fused second-derivative programme exceeds
        // `zym_jit`'s 16-bit SSA space. Below that the inline path is kept
        // verbatim, so every existing small-circuit result stays bit-identical.
        // Prefer the inline Hessian programme whenever it fits in `zym_jit`'s
        // SSA space: it is the verified route for the coupled/noise parameter
        // gradient (`accumulate_hess` contracts it against the AC weights).
        //
        // `TemplatedHess` is only engaged when the inline programme would
        // overflow, and it is used *in place of* the inline one rather than
        // merged with it: mixing the two entry lists would leave
        // `accumulate_hess` reading columns the templated scatter never fills.
        // The inline second-derivative programme is quadratic in the parameter
        // count, so it only has a chance of fitting the 16-bit SSA space on
        // small circuits. Above `INLINE_HESS_MAX_DEVICES` the templated
        // programme is used directly, which also avoids paying for a doomed
        // compile before falling back.
        const INLINE_HESS_MAX_DEVICES: usize = 24;
        let hess = if template_instancing_enabled()
            && netlist.devices().len() >= TEMPLATE_MIN_DEVICES
            && netlist.devices().len() <= INLINE_HESS_MAX_DEVICES
        {
            match HessProgram::compile(netlist, dc) {
                Ok(inline) => inline,
                Err(_) => {
                    let tpl = TemplatedHess::compile(netlist, dc)?;
                    HessProgram::compile_with_templated(netlist, dc, tpl)?
                }
            }
        } else if template_instancing_enabled() && netlist.devices().len() > INLINE_HESS_MAX_DEVICES
        {
            let tpl = TemplatedHess::compile(netlist, dc)?;
            HessProgram::compile_with_templated(netlist, dc, tpl)?
        } else {
            HessProgram::compile(netlist, dc)?
        };
        let (value_derivs, expr_partial_program, expr_partial_map) =
            compile_value_derivs(dc, &template, netlist)?;

        Ok(Self {
            dc: dc.clone(),
            template,
            probes: probes.to_vec(),
            probe_unknowns,
            probe_plans,
            stamps,
            targets,
            mutual_targets,
            chains,
            hess,
            value_derivs,
            expr_partial_program,
            expr_partial_map,
            device_port_base,
            charge_port_base,
            n_params: dc.param_names().len(),
        })
    }

    pub fn unknowns(&self) -> usize {
        self.dc.unknowns()
    }
    pub fn num_params(&self) -> usize {
        self.n_params
    }
    pub fn num_probes(&self) -> usize {
        self.probes.len()
    }
    pub fn probes(&self) -> &[NodeId] {
        &self.probes
    }
    pub fn param_names(&self) -> &[String] {
        self.dc.param_names()
    }
    /// Number of compiled contraction stamps (linear elements + nonlinear
    /// conductance ports + charge transcapacitance slots).
    pub fn num_stamps(&self) -> usize {
        self.stamps.len()
    }

    /// One `W`-wide VJP block: kept-factor DC solve, compiled Hessian,
    /// per-corner AC sweep/contraction, and one DC bias-shift transpose solve.
    #[allow(clippy::too_many_arguments)]
    fn process_vjp_block(
        &self,
        params: &[f64],
        real: usize,
        w: usize,
        omegas: &[f64],
        cot_re: &[f64],
        cot_im: &[f64],
        dc_cot: Option<&[f64]>,
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<(usize, usize, f64), CircuitError> {
        let n = self.dc.unknowns();
        let n_params = self.n_params;
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        let n_dev = self.device_port_base.last().copied().unwrap_or(0) as usize;
        let n_chg = self.charge_port_base.last().copied().unwrap_or(0) as usize;
        let n_lin = self.value_derivs.len();
        let hess_len = self.hess.len().max(1) * w;
        let (lu_len, inv_len, x_len, adj_len) = self.dc.captured_block_lens(w);
        let kernel = block_kernel(w)?;
        let contract_kernel = dc_kernel(simd);
        COUPLED_SCRATCH.with(|cell| -> Result<(usize, usize, f64), CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            scratch.ensure_factor(lu_len, inv_len, x_len, adj_len);
            scratch.ensure(
                self.template.value_count(),
                self.template.dc_output_count(),
                n_params,
                n_freq,
                n,
                real,
                n_lin,
                self.stamps.len(),
                n_dev,
                n_chg,
                self.expr_partial_map.len(),
                self.template.ac_expr_count(),
                hess_len,
                w,
            );
            let CoupledScratch {
                x_star,
                hess,
                x_bar,
                g_direct,
                g_bias,
                values,
                ac_outs,
                ac_exprs,
                h_re,
                h_im,
                stamp_re,
                stamp_im,
                w_lin,
                w_g,
                w_c,
                expr_out,
                lu,
                inv,
                x_stride,
                adj_stride,
                contract_re,
                contract_im,
                stamp_w,
                w_mutual,
                dc_iters,
                dc_res,
                dc_conv,
                ..
            } = scratch;
            let x_star = &mut x_star[..real * n];
            let hess = &mut hess[..hess_len];
            let fallbacks = self.dc.solve_block_capture_factor(
                params,
                real,
                w,
                x_star,
                dc_iters,
                dc_res,
                dc_conv,
                lu.as_mut_slice(),
                inv.as_mut_slice(),
                cfg,
            )?;
            let converged = dc_conv[..real].iter().filter(|&&ok| ok).count();
            let max_res =
                dc_res[..real].iter().fold(
                    0.0f64,
                    |m, &r| {
                        if r.is_finite() {
                            m.max(r.abs())
                        } else {
                            m
                        }
                    },
                );
            self.hess
                .eval_block(x_star, params, real, n_params, kernel, hess)?;
            for lane in 0..real {
                let params_lane = &params[lane * n_params..(lane + 1) * n_params];
                let x = &x_star[lane * n..(lane + 1) * n];
                self.template.linearize_values_into_with(
                    x,
                    params_lane,
                    simd,
                    values,
                    ac_outs,
                    ac_exprs,
                )?;
                w_lin[..n_lin].fill(0.0);
                w_g[..n_dev].fill(0.0);
                w_c[..n_chg].fill(0.0);
                w_mutual[..self.stamps.len()].fill(0.0);
                for (p, probe_plan) in self.probe_plans.iter().enumerate() {
                    probe_plan
                        .coupled_sweep_into(
                            values,
                            omegas,
                            &self.stamps,
                            h_re,
                            h_im,
                            stamp_re,
                            stamp_im,
                            simd,
                        )
                        .map_err(|e| CircuitError::Shape(e.to_string()))?;
                    for k in 0..n_freq {
                        let idx = (lane * n_freq + k) * n_probes + p;
                        out_ac_re[idx] = h_re[k];
                        out_ac_im[idx] = h_im[k];
                    }
                    let cot_base = lane * n_freq * n_probes;
                    contract_stamps_strided(
                        n_freq,
                        self.stamps.len(),
                        &cot_re[cot_base..],
                        &cot_im[cot_base..],
                        n_probes,
                        p,
                        stamp_re,
                        stamp_im,
                        contract_kernel,
                        contract_re,
                        contract_im,
                        stamp_w,
                    );
                    for (e, target) in self.targets.iter().enumerate() {
                        let acc = stamp_w[e];
                        match *target {
                            ContractTarget::Element(index) => w_lin[index as usize] += acc,
                            ContractTarget::DevicePort { device, port } => {
                                let slot =
                                    self.device_port_base[device as usize] as usize + port as usize;
                                w_g[slot] += acc;
                            }
                            ContractTarget::ChargeSlot { charge, port, sign } => {
                                let slot =
                                    self.charge_port_base[charge as usize] as usize + port as usize;
                                w_c[slot] += acc * sign;
                            }
                            ContractTarget::Mutual(entry) => w_mutual[entry] += acc,
                        }
                    }
                }
                let xb = &mut x_bar[lane * n..(lane + 1) * n];
                xb.fill(0.0);
                let gd = &mut g_direct[lane * n_params..(lane + 1) * n_params];
                gd.fill(0.0);
                if !self.mutual_targets.is_empty() {
                    let n_elem = self.template.ac_netlist().elements().len();
                    for (entry, target) in self.mutual_targets.iter().enumerate() {
                        let weight = w_mutual[entry];
                        if weight == 0.0 {
                            continue;
                        }
                        let record = &self.template.ac_netlist().mutual_inductances()
                            [target.record as usize];
                        let la = values[record.ind_a];
                        let lb = values[record.ind_b];
                        let k = values[n_elem + target.record as usize];
                        let factor = match target.which {
                            0 => (la * lb).max(0.0).sqrt(),
                            1 => 0.5 * k * (lb / la).max(0.0).sqrt(),
                            _ => 0.5 * k * (la / lb).max(0.0).sqrt(),
                        };
                        add_value_deriv(target.deriv, weight * factor, params_lane, gd);
                    }
                }
                self.accumulate_hess(lane, hess, w, w_g, w_c, xb, gd);
                let n_expr = self.eval_expr_partials(params_lane, expr_out)?;
                self.accumulate_linear(w_lin, params_lane, values, gd, &expr_out[..n_expr]);
                if let Some(dc) = dc_cot {
                    for p in 0..n_probes {
                        xb[self.probe_unknowns[p]] += dc[lane * n_probes + p];
                    }
                }
                for p in 0..n_probes {
                    out_dc[lane * n_probes + p] = x[self.probe_unknowns[p]];
                }
            }
            let x_stride = &mut x_stride[..x_len];
            let adj_stride = &mut adj_stride[..adj_len];
            self.dc
                .begin_bias_shift_into(params, real, w, x_star, x_stride, adj_stride)?;
            let g_bias = &mut g_bias[..real * n_params];
            self.dc.apply_bias_shift_factored(
                params,
                real,
                w,
                lu.as_slice(),
                inv.as_slice(),
                x_stride,
                adj_stride,
                &x_bar[..real * n],
                g_bias,
            )?;
            for i in 0..real * n_params {
                grads[i] = g_direct[i] + g_bias[i];
            }
            Ok((fallbacks, converged, max_res))
        })
    }

    /// Single-corner VJP with the AC frequency sweep parallelised across the
    /// pool. The DC solve, Hessian and bias shift stay on the calling thread,
    /// so the kept DC factorization is reused by one transpose solve.
    #[allow(clippy::too_many_arguments)]
    fn process_vjp_single_parallel(
        &self,
        params: &[f64],
        omegas: &[f64],
        cot_re: &[f64],
        cot_im: &[f64],
        dc_cot: Option<&[f64]>,
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<(usize, usize, f64, usize), CircuitError> {
        let n = self.dc.unknowns();
        let n_params = self.n_params;
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        let n_dev = self.device_port_base.last().copied().unwrap_or(0) as usize;
        let n_chg = self.charge_port_base.last().copied().unwrap_or(0) as usize;
        let n_lin = self.value_derivs.len();
        let n_targets = self.targets.len();
        let n_values = self.template.value_count();
        let n_stamps = self.stamps.len();
        let kernel = dc_adaptive_kernel(simd, 1);
        let w = kernel.width().max(1);
        let hess_len = self.hess.len().max(1) * w;
        let (lu_len, inv_len, x_len, adj_len) = self.dc.captured_block_lens(w);
        let block_k = block_kernel(w)?;

        // Phase 1: DC solve (captured factor), Hessian, AC element values.
        let (fallbacks, max_res) =
            COUPLED_SCRATCH.with(|cell| -> Result<(usize, f64), CircuitError> {
                let scratch = &mut *cell.borrow_mut();
                scratch.ensure_factor(lu_len, inv_len, x_len, adj_len);
                scratch.ensure(
                    n_values,
                    self.template.dc_output_count(),
                    n_params,
                    n_freq,
                    n,
                    1,
                    n_lin,
                    n_stamps,
                    n_dev,
                    n_chg,
                    self.expr_partial_map.len(),
                    self.template.ac_expr_count(),
                    hess_len,
                    w,
                );
                let CoupledScratch {
                    x_star,
                    hess,
                    values,
                    ac_outs,
                    ac_exprs,
                    lu,
                    inv,
                    dc_iters,
                    dc_res,
                    dc_conv,
                    ..
                } = scratch;
                let x_star = &mut x_star[..n];
                let hess = &mut hess[..hess_len];
                let fallbacks = self.dc.solve_block_capture_factor(
                    params,
                    1,
                    w,
                    x_star,
                    dc_iters,
                    dc_res,
                    dc_conv,
                    lu.as_mut_slice(),
                    inv.as_mut_slice(),
                    cfg,
                )?;
                let max_res = if dc_res[0].is_finite() {
                    dc_res[0].abs()
                } else {
                    0.0
                };
                self.hess
                    .eval_block(x_star, params, 1, n_params, block_k, hess)?;
                self.template
                    .linearize_values_into_with(x_star, params, simd, values, ac_outs, ac_exprs)?;
                Ok((fallbacks, max_res))
            })?;

        // Phase 2: frequency-parallel forward + unit-adjoint sweeps.
        //
        // Waking the pool costs tens of microseconds, so tiny sweeps stay on
        // the calling thread. The threshold is in "frequency x state/work"
        // units: 256 frequencies on a 6-unknown test circuit is ~6k and loses
        // to the wake-up latency, while a production 1k-frequency sweep on a
        // 100-unknown circuit (~1e5+) wins.
        let work = n_freq.saturating_mul(n.max(1) + self.stamps.len());
        let n_threads = if work >= 100_000 {
            zym_core::configured_num_threads().min(n_freq).max(1)
        } else {
            1
        };
        let per = n_freq.div_ceil(n_threads);
        let n_tasks = n_freq.div_ceil(per);
        PART_SCRATCH.with(|cell| {
            let mut partial = cell.borrow_mut();
            if partial.len() < n_tasks * n_targets {
                partial.resize(n_tasks * n_targets, 0.0);
            }
            partial[..n_tasks * n_targets].fill(0.0);
        });
        let values_ptr =
            SendPtr(COUPLED_SCRATCH.with(|cell| cell.borrow().values.as_ptr() as *mut f64));
        let partial_ptr = SendPtr(PART_SCRATCH.with(|cell| cell.borrow_mut().as_mut_ptr()));
        let out_re_ptr = SendPtr(out_ac_re.as_mut_ptr());
        let out_im_ptr = SendPtr(out_ac_im.as_mut_ptr());
        let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
        {
            let this = self;
            zym_core::for_each(n_tasks, |task| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let start = task * per;
                let len = per.min(n_freq - start);
                let local = FREQ_SCRATCH.with(|cell| -> Result<(), CircuitError> {
                    let fs = &mut *cell.borrow_mut();
                    fs.ensure(len, n_stamps, n_targets);
                    fs.partial[..n_targets].fill(0.0);
                    // SAFETY: the values buffer lives in the dispatcher's
                    // thread-local scratch and is immutable for this phase.
                    let values =
                        unsafe { std::slice::from_raw_parts(values_ptr.as_ptr(), n_values) };
                    for (p, probe_plan) in this.probe_plans.iter().enumerate() {
                        let h_re = &mut fs.h_re[..len];
                        let h_im = &mut fs.h_im[..len];
                        probe_plan
                            .coupled_local_sweep_into(
                                values,
                                &omegas[start..start + len],
                                &this.stamps,
                                h_re,
                                h_im,
                                &mut fs.stamp_re[..],
                                &mut fs.stamp_im[..],
                                len,
                                simd,
                            )
                            .map_err(|e| CircuitError::Shape(e.to_string()))?;
                        for k in 0..len {
                            let idx = (start + k) * n_probes + p;
                            // SAFETY: each task owns this disjoint frequency
                            // range of the output buffers.
                            unsafe {
                                *out_re_ptr.offset(idx) = h_re[k];
                                *out_im_ptr.offset(idx) = h_im[k];
                            }
                        }
                        let cot_base = start * n_probes;
                        contract_stamps_strided(
                            len,
                            this.stamps.len(),
                            &cot_re[cot_base..],
                            &cot_im[cot_base..],
                            n_probes,
                            p,
                            &fs.stamp_re[..],
                            &fs.stamp_im[..],
                            dc_kernel(simd),
                            &mut fs.contract_re[..],
                            &mut fs.contract_im[..],
                            &mut fs.stamp_w[..],
                        );
                        for (e, _) in this.targets.iter().enumerate() {
                            fs.partial[e] += fs.stamp_w[e];
                        }
                    }
                    for (e, _) in this.targets.iter().enumerate() {
                        // SAFETY: `task` indexes a disjoint partial slot.
                        unsafe {
                            *partial_ptr.offset(task * n_targets + e) = fs.partial[e];
                        }
                    }
                    Ok(())
                });
                if let Err(error) = local {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            });
        }
        if let Some(error) = failure.into_inner().unwrap_or(None) {
            return Err(error);
        }

        // Phase 3: reduce the partial contractions, build the bias cotangent,
        // and run one transpose solve against the kept DC factorization.
        COUPLED_SCRATCH.with(|cell| -> Result<(usize, usize, f64, usize), CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            let CoupledScratch {
                x_star,
                hess,
                x_bar,
                g_direct,
                g_bias,
                values,
                w_lin,
                w_g,
                w_c,
                expr_out,
                lu,
                inv,
                x_stride,
                adj_stride,
                ..
            } = scratch;
            let x_star = &x_star[..n];
            let hess = &hess[..hess_len];
            let target_total = n_tasks * n_targets;
            let _ = target_total;
            w_lin[..n_lin].fill(0.0);
            w_g[..n_dev].fill(0.0);
            w_c[..n_chg].fill(0.0);
            PART_SCRATCH.with(|cell| {
                let buf = cell.borrow();
                for (e, target) in self.targets.iter().enumerate() {
                    let mut acc = 0.0;
                    for t in 0..n_tasks {
                        acc += buf[t * n_targets + e];
                    }
                    match *target {
                        ContractTarget::Element(index) => w_lin[index as usize] += acc,
                        ContractTarget::DevicePort { device, port } => {
                            let slot =
                                self.device_port_base[device as usize] as usize + port as usize;
                            w_g[slot] += acc;
                        }
                        ContractTarget::ChargeSlot { charge, port, sign } => {
                            let slot =
                                self.charge_port_base[charge as usize] as usize + port as usize;
                            w_c[slot] += acc * sign;
                        }
                        ContractTarget::Mutual(_) => {}
                    }
                }
            });
            let xb = &mut x_bar[..n];
            xb.fill(0.0);
            let gd = &mut g_direct[..n_params];
            gd.fill(0.0);
            self.accumulate_hess(0, hess, w, w_g, w_c, xb, gd);
            let n_expr = self.eval_expr_partials(params, expr_out)?;
            self.accumulate_linear(w_lin, params, values, gd, &expr_out[..n_expr]);
            if let Some(dc) = dc_cot {
                for p in 0..n_probes {
                    xb[self.probe_unknowns[p]] += dc[p];
                }
            }
            for p in 0..n_probes {
                out_dc[p] = x_star[self.probe_unknowns[p]];
            }
            let x_stride = &mut x_stride[..x_len];
            let adj_stride = &mut adj_stride[..adj_len];
            self.dc
                .begin_bias_shift_into(params, 1, w, x_star, x_stride, adj_stride)?;
            let g_bias = &mut g_bias[..n_params];
            self.dc.apply_bias_shift_factored(
                params,
                1,
                w,
                lu.as_slice(),
                inv.as_slice(),
                x_stride,
                adj_stride,
                xb,
                g_bias,
            )?;
            for i in 0..n_params {
                grads[i] = g_direct[i] + g_bias[i];
            }
            Ok((fallbacks, 1usize, max_res, n_tasks))
        })
    }

    /// Exact coupled VJP for an arbitrary real loss with complex AC
    /// cotangents and an optional DC cotangent.
    ///
    /// * `corners`: `[n_corners * n_params]`
    /// * `omegas`: `[n_freqs]`
    /// * `ac_cotangents_re/im`: `[n_corners * n_freqs * n_probes]`
    /// * `dc_cotangents`: optional `[n_corners * n_probes]` (cotangent of the
    ///   loss with respect to each probe's **DC** voltage)
    /// * `out_dc`: `[n_corners * n_probes]`
    /// * `out_ac_re/im`: `[n_corners * n_freqs * n_probes]`
    /// * `out_param_grads`: `[n_corners * n_params]`
    ///
    /// Zero heap allocation after the thread-local scratch is warm.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_dc_ac_vjp_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        ac_cotangents_re: &[f64],
        ac_cotangents_im: &[f64],
        dc_cotangents: Option<&[f64]>,
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        out_param_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_params = self.n_params;
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "coupled adjoint corner buffer is too short".into(),
            ));
        }
        let ac_len = n_corners * n_freq * n_probes;
        if ac_cotangents_re.len() < ac_len || ac_cotangents_im.len() < ac_len {
            return Err(CircuitError::Shape(
                "coupled adjoint AC cotangent buffer is too short".into(),
            ));
        }
        if out_ac_re.len() < ac_len || out_ac_im.len() < ac_len {
            return Err(CircuitError::Shape(
                "coupled adjoint AC output buffer is too short".into(),
            ));
        }
        if out_dc.len() < n_corners * n_probes {
            return Err(CircuitError::Shape(
                "coupled adjoint DC output buffer is too short".into(),
            ));
        }
        if out_param_grads.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "coupled adjoint gradient buffer is too short".into(),
            ));
        }
        if let Some(dc) = dc_cotangents {
            if dc.len() < n_corners * n_probes {
                return Err(CircuitError::Shape(
                    "coupled adjoint DC cotangent buffer is too short".into(),
                ));
            }
        }
        let mut tight_cfg = cfg.clone();
        tight_cfg.rel_tol_v = tight_cfg.rel_tol_v.min(1e-10);
        tight_cfg.abs_tol_v = tight_cfg.abs_tol_v.min(1e-13);
        tight_cfg.abs_tol_i = tight_cfg.abs_tol_i.min(1e-15);
        let cfg = &tight_cfg;
        let kernel = dc_adaptive_kernel(simd, n_corners);
        let w = kernel.width().max(1);
        let n_blocks = n_corners.div_ceil(w);
        let fallback_total: usize;
        let converged_total: usize;
        let max_res: f64;
        if n_corners == 1 && n_freq >= 8 && self.mutual_targets.is_empty() {
            let (fb, cv, res, _) = self.process_vjp_single_parallel(
                corners,
                omegas,
                &ac_cotangents_re[..n_freq],
                &ac_cotangents_im[..n_freq],
                dc_cotangents,
                out_dc,
                out_ac_re,
                out_ac_im,
                out_param_grads,
                cfg,
                simd,
            )?;
            fallback_total = fb;
            converged_total = cv;
            max_res = res;
        } else if n_blocks == 1 {
            let (fb, cv, res) = self.process_vjp_block(
                corners,
                n_corners,
                w,
                omegas,
                ac_cotangents_re,
                ac_cotangents_im,
                dc_cotangents,
                out_dc,
                out_ac_re,
                out_ac_im,
                out_param_grads,
                cfg,
                simd,
            )?;
            fallback_total = fb;
            converged_total = cv;
            max_res = res;
        } else {
            let fallbacks = AtomicUsize::new(0);
            let converged = AtomicUsize::new(0);
            let max_res_bits = AtomicU64::new(0);
            let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
            let dc_ptr = SendPtr(out_dc.as_mut_ptr());
            let re_ptr = SendPtr(out_ac_re.as_mut_ptr());
            let im_ptr = SendPtr(out_ac_im.as_mut_ptr());
            let grad_ptr = SendPtr(out_param_grads.as_mut_ptr());
            let this = self;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let params = &corners[case0 * n_params..(case0 + real) * n_params];
                let cot_off = case0 * n_freq * n_probes;
                let ac_off = cot_off;
                let ac_len = real * n_freq * n_probes;
                // SAFETY: every block owns a disjoint case range of each
                // output buffer.
                let dc_slice = unsafe {
                    std::slice::from_raw_parts_mut(dc_ptr.offset(case0 * n_probes), real * n_probes)
                };
                let re_slice =
                    unsafe { std::slice::from_raw_parts_mut(re_ptr.offset(ac_off), ac_len) };
                let im_slice =
                    unsafe { std::slice::from_raw_parts_mut(im_ptr.offset(ac_off), ac_len) };
                let grad_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        grad_ptr.offset(case0 * n_params),
                        real * n_params,
                    )
                };
                match this.process_vjp_block(
                    params,
                    real,
                    w,
                    omegas,
                    &ac_cotangents_re[cot_off..cot_off + ac_len],
                    &ac_cotangents_im[cot_off..cot_off + ac_len],
                    dc_cotangents
                        .map(|dc| &dc[case0 * n_probes..case0 * n_probes + real * n_probes]),
                    dc_slice,
                    re_slice,
                    im_slice,
                    grad_slice,
                    cfg,
                    simd,
                ) {
                    Ok((fb, cv, res)) => {
                        fallbacks.fetch_add(fb, Ordering::Relaxed);
                        converged.fetch_add(cv, Ordering::Relaxed);
                        max_res_bits.fetch_max(res.to_bits(), Ordering::Relaxed);
                    }
                    Err(error) => {
                        if let Ok(mut slot) = failure.lock() {
                            slot.get_or_insert(error);
                        }
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
            fallback_total = fallbacks.load(Ordering::Relaxed);
            converged_total = converged.load(Ordering::Relaxed);
            max_res = f64::from_bits(max_res_bits.load(Ordering::Relaxed));
        }
        let dc_failed = n_corners - converged_total;
        Ok(DcBatchResult {
            cases: n_corners,
            converged: converged_total,
            failed: dc_failed,
            fallback_cases: fallback_total,
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: max_res,
            avg_iterations: 0.0,
        })
    }

    /// Fused differentiable Bode-sizing helper: computes the loss and its
    /// exact analytical cotangents, then runs the coupled VJP in one call.
    ///
    /// `targets_re` (and `targets_im` for [`BodeLossKind::ComplexMse`]) are
    /// `[corner][freq][probe]`; `weights` is the same shape. `out_losses` is
    /// `[corner]` (the weighted sum over frequencies and probes).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_dc_ac_bode_mse_vjp_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        kind: BodeLossKind,
        targets_re: &[f64],
        targets_im: Option<&[f64]>,
        weights: Option<&[f64]>,
        out_losses: &mut [f64],
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        out_param_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        let ac_len = n_corners * n_freq * n_probes;
        if targets_re.len() < ac_len {
            return Err(CircuitError::Shape(
                "Bode target buffer is too short".into(),
            ));
        }
        if output_len(out_ac_re) < ac_len
            || output_len(out_ac_im) < ac_len
            || out_losses.len() < n_corners
        {
            return Err(CircuitError::Shape(
                "Bode output buffer is too short".into(),
            ));
        }
        if kind == BodeLossKind::ComplexMse {
            match targets_im {
                Some(t) if t.len() >= ac_len => {}
                _ => {
                    return Err(CircuitError::Shape(
                        "ComplexMse needs an imaginary target buffer".into(),
                    ))
                }
            }
        }
        if let Some(w) = weights {
            if w.len() < ac_len {
                return Err(CircuitError::Shape(
                    "Bode weight buffer is too short".into(),
                ));
            }
        }
        BODE_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let mut scratch = cell.borrow_mut();
            if scratch.re.len() < ac_len {
                scratch.re.resize(ac_len, 0.0);
                scratch.im.resize(ac_len, 0.0);
                scratch.zero.resize(ac_len, 0.0);
            }
            scratch.zero[..ac_len].fill(0.0);
            let _ = self.solve_dc_ac_vjp_into(
                corners,
                n_corners,
                omegas,
                &scratch.zero[..ac_len],
                &scratch.zero[..ac_len],
                None,
                out_dc,
                out_ac_re,
                out_ac_im,
                out_param_grads,
                cfg,
                simd,
            )?;
            out_losses[..n_corners].fill(0.0);
            for case in 0..n_corners {
                for k in 0..n_freq {
                    for p in 0..n_probes {
                        let idx = (case * n_freq + k) * n_probes + p;
                        let w = weights.map(|w| w[idx]).unwrap_or(1.0);
                        let hre = out_ac_re[idx];
                        let him = out_ac_im[idx];
                        let mag = (hre * hre + him * him).sqrt().max(1e-300);
                        let (u, v, loss) = match kind {
                            BodeLossKind::ComplexMse => {
                                let tre = targets_re[idx];
                                let tim = targets_im.map(|t| t[idx]).unwrap_or(0.0);
                                (
                                    w * 2.0 * (hre - tre),
                                    w * 2.0 * (him - tim),
                                    w * ((hre - tre) * (hre - tre) + (him - tim) * (him - tim)),
                                )
                            }
                            BodeLossKind::MagDbMse => {
                                let db = 20.0 * mag.log10();
                                let err = db - targets_re[idx];
                                let d_mag = w * 2.0 * err * 20.0 / std::f64::consts::LN_10 / mag;
                                (d_mag * hre / mag, d_mag * him / mag, w * err * err)
                            }
                            BodeLossKind::MagLinearMse => {
                                let err = mag - targets_re[idx];
                                let d_mag = w * 2.0 * err;
                                (d_mag * hre / mag, d_mag * him / mag, w * err * err)
                            }
                        };
                        scratch.re[idx] = u;
                        scratch.im[idx] = v;
                        out_losses[case] += loss;
                    }
                }
            }
            self.solve_dc_ac_vjp_into(
                corners,
                n_corners,
                omegas,
                &scratch.re[..ac_len],
                &scratch.im[..ac_len],
                None,
                out_dc,
                out_ac_re,
                out_ac_im,
                out_param_grads,
                cfg,
                simd,
            )
        })
    }

    /// Full exact total Jacobian `dH_p(omega_k)/dp_m` plus the optional
    /// magnitude sensitivity `d|H_p|/dp_m`.
    ///
    /// One `W`-wide sensitivities block: one kept DC factorization plus two
    /// real DC transpose solves per `(frequency, probe)`.
    #[allow(clippy::too_many_arguments)]
    fn process_sens_block(
        &self,
        params: &[f64],
        real: usize,
        w: usize,
        omegas: &[f64],
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        out_sens_re: &mut [f64],
        out_sens_im: &mut [f64],
        mut out_mag_sens: Option<&mut [f64]>,
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<(usize, usize, f64), CircuitError> {
        let n = self.dc.unknowns();
        let n_params = self.n_params;
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        let n_dev = self.device_port_base.last().copied().unwrap_or(0) as usize;
        let n_chg = self.charge_port_base.last().copied().unwrap_or(0) as usize;
        let n_lin = self.value_derivs.len();
        let n_values = self.template.value_count();
        let n_stamps = self.stamps.len();
        let n_expr = self.expr_partial_map.len();
        let hess_len = self.hess.len().max(1) * w;
        let (lu_len, inv_len, x_len, adj_len) = self.dc.captured_block_lens(w);
        let kernel = block_kernel(w)?;
        COUPLED_SCRATCH.with(|cell| -> Result<(usize, usize, f64), CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            scratch.ensure_factor(lu_len, inv_len, x_len, adj_len);
            scratch.ensure(
                n_values,
                self.template.dc_output_count(),
                n_params,
                n_freq,
                n,
                real,
                n_lin,
                n_stamps,
                n_dev,
                n_chg,
                n_expr,
                self.template.ac_expr_count(),
                hess_len,
                w,
            );
            let CoupledScratch {
                x_star,
                hess,
                x_bar,
                x_bar_im,
                g_direct,
                g_direct_im,
                g_bias,
                g_bias_im,
                values,
                ac_outs,
                ac_exprs,
                h_re,
                h_im,
                values_all,
                expr_all,
                stamp_block_re,
                stamp_block_im,
                w_lin,
                w_g,
                w_c,
                w_lin_im,
                w_g_im,
                w_c_im,
                expr_out,
                lu,
                inv,
                x_stride,
                adj_stride,
                dc_iters,
                dc_res,
                dc_conv,
                ..
            } = scratch;
            let x_star = &mut x_star[..real * n];
            let hess = &mut hess[..hess_len];
            let fallbacks = self.dc.solve_block_capture_factor(
                params,
                real,
                w,
                x_star,
                dc_iters,
                dc_res,
                dc_conv,
                lu.as_mut_slice(),
                inv.as_mut_slice(),
                cfg,
            )?;
            let converged = dc_conv[..real].iter().filter(|&&ok| ok).count();
            let max_res =
                dc_res[..real].iter().fold(
                    0.0f64,
                    |m, &r| {
                        if r.is_finite() {
                            m.max(r.abs())
                        } else {
                            m
                        }
                    },
                );
            self.hess
                .eval_block(x_star, params, real, n_params, kernel, hess)?;

            // Forward AC responses and the unit-adjoint stamp values, kept
            // per lane so the bias-shift loop can revisit every frequency.
            for lane in 0..real {
                let params_lane = &params[lane * n_params..(lane + 1) * n_params];
                let x = &x_star[lane * n..(lane + 1) * n];
                self.template.linearize_values_into_with(
                    x,
                    params_lane,
                    simd,
                    values,
                    ac_outs,
                    ac_exprs,
                )?;
                values_all[lane * n_values..(lane + 1) * n_values]
                    .copy_from_slice(&values[..n_values]);
                let n_expr_lane = self.eval_expr_partials(params_lane, expr_out)?;
                expr_all[lane * n_expr..lane * n_expr + n_expr_lane]
                    .copy_from_slice(&expr_out[..n_expr_lane]);
                for (p, probe_plan) in self.probe_plans.iter().enumerate() {
                    let base = lane * n_stamps * n_freq;
                    let sens_re = &mut stamp_block_re[base..base + n_stamps * n_freq];
                    let sens_im = &mut stamp_block_im[base..base + n_stamps * n_freq];
                    probe_plan
                        .coupled_local_sweep_into(
                            values,
                            omegas,
                            &self.stamps,
                            h_re,
                            h_im,
                            sens_re,
                            sens_im,
                            n_freq,
                            simd,
                        )
                        .map_err(|e| CircuitError::Shape(e.to_string()))?;
                    for k in 0..n_freq {
                        let idx = (lane * n_freq + k) * n_probes + p;
                        out_ac_re[idx] = h_re[k];
                        out_ac_im[idx] = h_im[k];
                    }
                }
                for p in 0..n_probes {
                    out_dc[lane * n_probes + p] = x[self.probe_unknowns[p]];
                }
            }

            let x_stride = &mut x_stride[..x_len];
            let adj_stride = &mut adj_stride[..adj_len];
            self.dc
                .begin_bias_shift_into(params, real, w, x_star, x_stride, adj_stride)?;
            for p in 0..n_probes {
                for k in 0..n_freq {
                    for lane in 0..real {
                        w_lin[..n_lin].fill(0.0);
                        w_lin_im[..n_lin].fill(0.0);
                        w_g[..n_dev].fill(0.0);
                        w_g_im[..n_dev].fill(0.0);
                        w_c[..n_chg].fill(0.0);
                        w_c_im[..n_chg].fill(0.0);
                        let base = lane * n_stamps * n_freq;
                        for (e, target) in self.targets.iter().enumerate() {
                            let sr = stamp_block_re[base + e * n_freq + k];
                            let si = stamp_block_im[base + e * n_freq + k];
                            match *target {
                                ContractTarget::Element(index) => {
                                    w_lin[index as usize] += sr;
                                    w_lin_im[index as usize] += si;
                                }
                                ContractTarget::DevicePort { device, port } => {
                                    let slot = self.device_port_base[device as usize] as usize
                                        + port as usize;
                                    w_g[slot] += sr;
                                    w_g_im[slot] += si;
                                }
                                ContractTarget::ChargeSlot { charge, port, sign } => {
                                    let slot = self.charge_port_base[charge as usize] as usize
                                        + port as usize;
                                    w_c[slot] += sr * sign;
                                    w_c_im[slot] += si * sign;
                                }
                                ContractTarget::Mutual(_) => {}
                            }
                        }
                        let xb = &mut x_bar[lane * n..(lane + 1) * n];
                        xb.fill(0.0);
                        let xb_im = &mut x_bar_im[lane * n..(lane + 1) * n];
                        xb_im.fill(0.0);
                        let gd = &mut g_direct[lane * n_params..(lane + 1) * n_params];
                        gd.fill(0.0);
                        let gd_im = &mut g_direct_im[lane * n_params..(lane + 1) * n_params];
                        gd_im.fill(0.0);
                        self.accumulate_hess(lane, hess, w, w_g, w_c, xb, gd);
                        self.accumulate_hess(lane, hess, w, w_g_im, w_c_im, xb_im, gd_im);
                        let values_lane = &values_all[lane * n_values..(lane + 1) * n_values];
                        let expr_lane = &expr_all[lane * n_expr..(lane + 1) * n_expr];
                        let params_lane = &params[lane * n_params..(lane + 1) * n_params];
                        self.accumulate_linear(w_lin, params_lane, values_lane, gd, expr_lane);
                        self.accumulate_linear(
                            w_lin_im,
                            params_lane,
                            values_lane,
                            gd_im,
                            expr_lane,
                        );
                    }
                    let gb = &mut g_bias[..real * n_params];
                    let gb_im = &mut g_bias_im[..real * n_params];
                    self.dc.apply_bias_shift_factored(
                        params,
                        real,
                        w,
                        lu.as_slice(),
                        inv.as_slice(),
                        x_stride,
                        adj_stride,
                        &x_bar[..real * n],
                        gb,
                    )?;
                    self.dc.apply_bias_shift_factored(
                        params,
                        real,
                        w,
                        lu.as_slice(),
                        inv.as_slice(),
                        x_stride,
                        adj_stride,
                        &x_bar_im[..real * n],
                        gb_im,
                    )?;
                    if let Some(mag_sens) = out_mag_sens.as_deref_mut() {
                        for lane in 0..real {
                            let idx = (lane * n_freq + k) * n_probes + p;
                            let hre = out_ac_re[idx];
                            let him = out_ac_im[idx];
                            let mag = (hre * hre + him * him).sqrt();
                            for m in 0..n_params {
                                let gd = g_direct[lane * n_params + m];
                                let gdi = g_direct_im[lane * n_params + m];
                                let re = gd + gb[lane * n_params + m];
                                let im = gdi + gb_im[lane * n_params + m];
                                let slot = idx * n_params + m;
                                out_sens_re[slot] = re;
                                out_sens_im[slot] = im;
                                mag_sens[slot] = if mag > 0.0 {
                                    (hre * re + him * im) / mag
                                } else {
                                    0.0
                                };
                            }
                        }
                    } else {
                        for lane in 0..real {
                            let idx = (lane * n_freq + k) * n_probes + p;
                            for m in 0..n_params {
                                let slot = idx * n_params + m;
                                out_sens_re[slot] =
                                    g_direct[lane * n_params + m] + gb[lane * n_params + m];
                                out_sens_im[slot] =
                                    g_direct_im[lane * n_params + m] + gb_im[lane * n_params + m];
                            }
                        }
                    }
                }
            }
            Ok((fallbacks, converged, max_res))
        })
    }

    /// Layouts: `out_ac_re/im`, `out_sens_re/im` and `out_mag_sens` are
    /// `[corner][freq][probe][param]` (the AC forward buffers are
    /// `[corner][freq][probe]`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_dc_ac_sensitivities_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        out_dc: &mut [f64],
        out_ac_re: &mut [f64],
        out_ac_im: &mut [f64],
        out_sens_re: &mut [f64],
        out_sens_im: &mut [f64],
        out_mag_sens: Option<&mut [f64]>,
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_params = self.n_params;
        let n_probes = self.probes.len();
        let n_freq = omegas.len();
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "coupled sensitivity corner buffer is too short".into(),
            ));
        }
        let ac_len = n_corners * n_freq * n_probes;
        if out_ac_re.len() < ac_len || out_ac_im.len() < ac_len {
            return Err(CircuitError::Shape(
                "coupled sensitivity AC buffer is too short".into(),
            ));
        }
        let sens_len = ac_len * n_params;
        if out_sens_re.len() < sens_len || out_sens_im.len() < sens_len {
            return Err(CircuitError::Shape(
                "coupled sensitivity output buffer is too short".into(),
            ));
        }
        if out_dc.len() < n_corners * n_probes {
            return Err(CircuitError::Shape(
                "coupled sensitivity DC buffer is too short".into(),
            ));
        }
        if let Some(m) = out_mag_sens.as_ref() {
            if m.len() < sens_len {
                return Err(CircuitError::Shape(
                    "coupled magnitude sensitivity buffer is too short".into(),
                ));
            }
        }
        let mut tight_cfg = cfg.clone();
        tight_cfg.rel_tol_v = tight_cfg.rel_tol_v.min(1e-10);
        tight_cfg.abs_tol_v = tight_cfg.abs_tol_v.min(1e-13);
        tight_cfg.abs_tol_i = tight_cfg.abs_tol_i.min(1e-15);
        let cfg = &tight_cfg;
        let kernel = dc_adaptive_kernel(simd, n_corners);
        let w = kernel.width().max(1);
        let n_blocks = n_corners.div_ceil(w);
        let fallback_total: usize;
        let converged_total: usize;
        let max_res: f64;
        if n_blocks == 1 {
            let mut mag = out_mag_sens;
            let (fb, cv, res) = self.process_sens_block(
                corners,
                n_corners,
                w,
                omegas,
                out_dc,
                out_ac_re,
                out_ac_im,
                out_sens_re,
                out_sens_im,
                mag.as_deref_mut(),
                cfg,
                simd,
            )?;
            fallback_total = fb;
            converged_total = cv;
            max_res = res;
        } else {
            let mut mag = out_mag_sens;
            let fallbacks = AtomicUsize::new(0);
            let converged = AtomicUsize::new(0);
            let max_res_bits = AtomicU64::new(0);
            let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
            let dc_ptr = SendPtr(out_dc.as_mut_ptr());
            let re_ptr = SendPtr(out_ac_re.as_mut_ptr());
            let im_ptr = SendPtr(out_ac_im.as_mut_ptr());
            let sre_ptr = SendPtr(out_sens_re.as_mut_ptr());
            let sim_ptr = SendPtr(out_sens_im.as_mut_ptr());
            let mag_ptr = mag.as_deref_mut().map(|m| SendPtr(m.as_mut_ptr()));
            let this = self;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let params = &corners[case0 * n_params..(case0 + real) * n_params];
                let ac_off = case0 * n_freq * n_probes;
                let ac_len = real * n_freq * n_probes;
                let sens_off = ac_off * n_params;
                let sens_len = ac_len * n_params;
                // SAFETY: every block owns a disjoint case range.
                let dc_slice = unsafe {
                    std::slice::from_raw_parts_mut(dc_ptr.offset(case0 * n_probes), real * n_probes)
                };
                let re_slice =
                    unsafe { std::slice::from_raw_parts_mut(re_ptr.offset(ac_off), ac_len) };
                let im_slice =
                    unsafe { std::slice::from_raw_parts_mut(im_ptr.offset(ac_off), ac_len) };
                let sre_slice =
                    unsafe { std::slice::from_raw_parts_mut(sre_ptr.offset(sens_off), sens_len) };
                let sim_slice =
                    unsafe { std::slice::from_raw_parts_mut(sim_ptr.offset(sens_off), sens_len) };
                let mag_slice = mag_ptr.map(|p| unsafe {
                    std::slice::from_raw_parts_mut(p.offset(sens_off), sens_len)
                });
                match this.process_sens_block(
                    params, real, w, omegas, dc_slice, re_slice, im_slice, sre_slice, sim_slice,
                    mag_slice, cfg, simd,
                ) {
                    Ok((fb, cv, res)) => {
                        fallbacks.fetch_add(fb, Ordering::Relaxed);
                        converged.fetch_add(cv, Ordering::Relaxed);
                        max_res_bits.fetch_max(res.to_bits(), Ordering::Relaxed);
                    }
                    Err(error) => {
                        if let Ok(mut slot) = failure.lock() {
                            slot.get_or_insert(error);
                        }
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
            fallback_total = fallbacks.load(Ordering::Relaxed);
            converged_total = converged.load(Ordering::Relaxed);
            max_res = f64::from_bits(max_res_bits.load(Ordering::Relaxed));
        }
        Ok(DcBatchResult {
            cases: n_corners,
            converged: converged_total,
            failed: n_corners - converged_total,
            fallback_cases: fallback_total,
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: max_res,
            avg_iterations: 0.0,
        })
    }

    fn accumulate_hess(
        &self,
        lane: usize,
        hess: &[f64],
        w: usize,
        w_g: &[f64],
        w_c: &[f64],
        x_bar: &mut [f64],
        g_direct: &mut [f64],
    ) {
        let n = self.dc.unknowns();
        if std::env::var("ZYM_HC").is_ok() {
            eprintln!(
                "[HC0] targets={} stamps={} w_g_nz={}/{} w_c_nz={}/{} entries={}",
                self.targets.len(),
                self.stamps.len(),
                w_g.iter().filter(|v| v.abs() > 1e-30).count(),
                w_g.len(),
                w_c.iter().filter(|v| v.abs() > 1e-30).count(),
                w_c.len(),
                self.hess.entries.len()
            );
        }
        let out = |k: usize| hess[k * w + lane];
        for (e, entry) in self.hess.entries.iter().enumerate() {
            let value = out(e);
            if value == 0.0 {
                continue;
            }
            match entry.target {
                HessTarget::StateCurrent { device, j, l } => {
                    let base = self.device_port_base[device as usize] as usize;
                    let wj = w_g[base + j as usize];
                    let wl = w_g[base + l as usize];
                    if wj != 0.0 {
                        let (cp, cn) = self.hess.device_ports[device as usize][l as usize];
                        add_control_net(&self.dc, x_bar, n, cp, cn, wj * value);
                    }
                    if l > j && wl != 0.0 {
                        let (cp, cn) = self.hess.device_ports[device as usize][j as usize];
                        add_control_net(&self.dc, x_bar, n, cp, cn, wl * value);
                    }
                }
                HessTarget::StateCharge { charge, j, l } => {
                    let base = self.charge_port_base[charge as usize] as usize;
                    let wj = w_c[base + j as usize];
                    let wl = w_c[base + l as usize];
                    if wj != 0.0 {
                        let (cp, cn) = self.hess.charge_ports[charge as usize][l as usize];
                        add_control_net(&self.dc, x_bar, n, cp, cn, wj * value);
                    }
                    if l > j && wl != 0.0 {
                        let (cp, cn) = self.hess.charge_ports[charge as usize][j as usize];
                        add_control_net(&self.dc, x_bar, n, cp, cn, wl * value);
                    }
                }
                HessTarget::MixedCurrent { device, j, param } => {
                    let base = self.device_port_base[device as usize] as usize;
                    let wj = w_g[base + j as usize];
                    // `value` is `d²I/(dv_j dslot)`; the entry's `scale` is
                    // `dslot/dparam`, so the chain rule gives the parameter
                    // derivative. On the inline path `scale` is 1 because the
                    // partial was already taken wrt the parameter itself.
                    g_direct[param as usize] += wj * value * self.hess.entries[e].scale;
                }
                HessTarget::MixedCharge { charge, j, param } => {
                    let base = self.charge_port_base[charge as usize] as usize;
                    let wj = w_c[base + j as usize];
                    // `value` is `d²Q/(dv_j dslot)`; the entry's `scale` carries
                    // `dslot/dparam`, exactly as for `MixedCurrent`. Dropping it
                    // made every affine-bound charge sensitivity wrong by the
                    // slot's scale factor.
                    g_direct[param as usize] += wj * value * self.hess.entries[e].scale;
                }
            }
        }
    }

    fn accumulate_linear(
        &self,
        w_lin: &[f64],
        params: &[f64],
        values: &[f64],
        g_direct: &mut [f64],
        expr_vals: &[f64],
    ) {
        for (index, deriv) in self.value_derivs.iter().enumerate() {
            let weight = w_lin[index];
            if weight == 0.0 {
                continue;
            }
            let chain = self.chains[index];
            if chain == Chain::None {
                continue;
            }
            let weight = if chain == Chain::Conductance {
                let r = values[index];
                if r == 0.0 {
                    continue;
                }
                -weight / (r * r)
            } else {
                weight
            };
            match *deriv {
                ValueDeriv::Static => {}
                ValueDeriv::Param(p) => g_direct[p as usize] += weight,
                ValueDeriv::Pair { a, b, inverse } => {
                    let pa = params[a as usize];
                    let pb = params[b as usize];
                    if inverse {
                        let inv2 = 1.0 / (pa * pa * pb);
                        g_direct[a as usize] -= weight * inv2;
                        let inv2b = 1.0 / (pb * pb * pa);
                        g_direct[b as usize] -= weight * inv2b;
                    } else {
                        g_direct[a as usize] += weight * pb;
                        g_direct[b as usize] += weight * pa;
                    }
                }
                ValueDeriv::Expr(index) => {
                    for (slot, &(expr, param)) in self.expr_partial_map.iter().enumerate() {
                        if expr == index {
                            g_direct[param as usize] += weight * expr_vals[slot];
                        }
                    }
                }
            }
        }
    }

    fn eval_expr_partials(&self, params: &[f64], out: &mut [f64]) -> Result<usize, CircuitError> {
        let Some(program) = self.expr_partial_program.as_ref() else {
            return Ok(0);
        };
        let n = self.expr_partial_map.len();
        if out.len() < n {
            return Err(CircuitError::Shape(
                "expression partial buffer too short".into(),
            ));
        }
        let n_in = self.dc.param_symbols().len();
        EXPR_SCRATCH.with(|cell| -> Result<(), CircuitError> {
            let mut scratch = cell.borrow_mut();
            if scratch.vars.len() < n_in {
                scratch.vars.resize(n_in, 0.0);
            }
            scratch.vars[..n_in].copy_from_slice(&params[..n_in]);
            let vars_ptr = scratch.vars.as_ptr();
            scratch.var_ptrs.clear();
            for i in 0..n_in {
                scratch.var_ptrs.push(unsafe { vars_ptr.add(i) });
            }
            let out_ptr = out.as_mut_ptr();
            scratch.out_ptrs.clear();
            for i in 0..n {
                scratch.out_ptrs.push(unsafe { out_ptr.add(i) });
            }
            program.run_real(RealKernel::Scalar, &scratch.var_ptrs, &scratch.out_ptrs, 1)
        })?;
        Ok(n)
    }
}

fn output_len(slice: &mut [f64]) -> usize {
    slice.len()
}

fn add_control_net(
    dc: &NonlinearDcPlan,
    x_bar: &mut [f64],
    n: usize,
    cp: NodeId,
    cn: NodeId,
    value: f64,
) {
    let _ = n;
    if let Some(u) = dc.net().node_unknown(cp) {
        x_bar[u] += value;
    }
    if let Some(u) = dc.net().node_unknown(cn) {
        x_bar[u] -= value;
    }
}

impl CoupledScratch {
    fn ensure_factor(&mut self, lu: usize, inv: usize, x: usize, adj: usize) {
        self.lu.ensure(lu);
        self.inv.ensure(inv);
        if self.x_stride.len() < x {
            self.x_stride.resize(x, 0.0);
        }
        if self.adj_stride.len() < adj {
            self.adj_stride.resize(adj, 0.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        n_values: usize,
        n_dc_outs: usize,
        n_params: usize,
        n_freq: usize,
        n: usize,
        n_corners: usize,
        n_linear: usize,
        n_stamps: usize,
        n_device_ports: usize,
        n_charge_ports: usize,
        n_expr: usize,
        n_ac_exprs: usize,
        n_hess_values: usize,
        _w: usize,
    ) {
        if self.values.len() < n_values {
            self.values.resize(n_values, 0.0);
        }
        if self.ac_outs.len() < n_dc_outs {
            self.ac_outs.resize(n_dc_outs, 0.0);
        }
        if self.ac_exprs.len() < n_ac_exprs {
            self.ac_exprs.resize(n_ac_exprs, 0.0);
        }
        if self.h_re.len() < n_freq {
            self.h_re.resize(n_freq, 0.0);
            self.h_im.resize(n_freq, 0.0);
        }
        if self.stamp_re.len() < n_stamps * n_freq {
            self.stamp_re.resize(n_stamps * n_freq, 0.0);
            self.stamp_im.resize(n_stamps * n_freq, 0.0);
        }
        if self.w_lin.len() < n_linear {
            self.w_lin.resize(n_linear, 0.0);
            self.w_lin_im.resize(n_linear, 0.0);
        }
        if self.w_g.len() < n_device_ports {
            self.w_g.resize(n_device_ports, 0.0);
            self.w_g_im.resize(n_device_ports, 0.0);
        }
        if self.w_c.len() < n_charge_ports {
            self.w_c.resize(n_charge_ports, 0.0);
            self.w_c_im.resize(n_charge_ports, 0.0);
        }
        if self.x_bar.len() < n_corners * n {
            self.x_bar.resize(n_corners * n, 0.0);
            self.x_bar_im.resize(n_corners * n, 0.0);
        }
        if self.g_direct.len() < n_corners * n_params {
            self.g_direct.resize(n_corners * n_params, 0.0);
            self.g_direct_im.resize(n_corners * n_params, 0.0);
        }
        if self.g_bias.len() < n_corners * n_params {
            self.g_bias.resize(n_corners * n_params, 0.0);
            self.g_bias_im.resize(n_corners * n_params, 0.0);
        }
        if self.expr_out.len() < n_expr {
            self.expr_out.resize(n_expr, 0.0);
        }
        if self.x_star.len() < n_corners * n {
            self.x_star.resize(n_corners * n, 0.0);
        }
        if self.hess.len() < n_hess_values {
            self.hess.resize(n_hess_values, 0.0);
        }
        if self.dc_iters.len() < n_corners {
            self.dc_iters.resize(n_corners, 0);
            self.dc_res.resize(n_corners, 0.0);
            self.dc_conv.resize(n_corners, false);
        }
        if self.values_all.len() < n_corners * n_values {
            self.values_all.resize(n_corners * n_values, 0.0);
        }
        if self.expr_all.len() < n_corners * n_expr {
            self.expr_all.resize(n_corners * n_expr, 0.0);
        }
        if self.stamp_block_re.len() < n_corners * n_stamps * n_freq {
            self.stamp_block_re
                .resize(n_corners * n_stamps * n_freq, 0.0);
            self.stamp_block_im
                .resize(n_corners * n_stamps * n_freq, 0.0);
        }
        if self.contract_re.len() < n_freq {
            self.contract_re.resize(n_freq, 0.0);
            self.contract_im.resize(n_freq, 0.0);
        }
        if self.stamp_w.len() < n_stamps {
            self.stamp_w.resize(n_stamps, 0.0);
        }
        if self.w_mutual.len() < n_stamps {
            self.w_mutual.resize(n_stamps, 0.0);
        }
    }
}

impl HessProgram {
    pub(crate) fn compile(
        netlist: &NonlinearNetlist,
        _dc: &NonlinearDcPlan,
    ) -> Result<Self, CircuitError> {
        let empty = HashSet::new();
        Self::compile_filtered(netlist, &empty, &empty)
    }

    /// Compiles the second-derivative Hessian programme directly for `netlist`,
    /// engaging [`TemplatedHess`] above `INLINE_HESS_MAX_DEVICES` or on SSA overflow.
    pub(crate) fn compile_for_netlist(netlist: &NonlinearNetlist) -> Result<Self, CircuitError> {
        const INLINE_HESS_MAX_DEVICES: usize = 24;
        let empty = HashSet::new();
        if template_instancing_enabled()
            && netlist.devices().len() >= TEMPLATE_MIN_DEVICES
            && netlist.devices().len() <= INLINE_HESS_MAX_DEVICES
        {
            match Self::compile_filtered(netlist, &empty, &empty) {
                Ok(inline) => Ok(inline),
                Err(_) => {
                    let tpl = TemplatedHess::compile_for_netlist(netlist)?;
                    Self::compile_with_templated_netlist(netlist, tpl)
                }
            }
        } else if template_instancing_enabled() && netlist.devices().len() > INLINE_HESS_MAX_DEVICES
        {
            let tpl = TemplatedHess::compile_for_netlist(netlist)?;
            Self::compile_with_templated_netlist(netlist, tpl)
        } else {
            Self::compile_filtered(netlist, &empty, &empty)
        }
    }

    fn compile_filtered(
        netlist: &NonlinearNetlist,
        skip_devices: &HashSet<usize>,
        skip_charges: &HashSet<usize>,
    ) -> Result<Self, CircuitError> {
        let arena = netlist.arena();
        let params = netlist.param_symbols();
        let mut outputs: Vec<ExprId> = Vec::new();
        let mut entries: Vec<HessEntry> = Vec::new();
        let mut device_ports: Vec<Vec<(NodeId, NodeId)>> =
            Vec::with_capacity(netlist.devices().len());
        let mut charge_ports: Vec<Vec<(NodeId, NodeId)>> =
            Vec::with_capacity(netlist.charges().len());

        // ---- nonlinear currents -----------------------------------------
        for (d, device) in netlist.devices().iter().enumerate() {
            device_ports.push(device.ports.clone());
            if skip_devices.contains(&d) {
                continue;
            }
            let pairs: Vec<(SymbolId, ExprId)> = device
                .ports
                .iter()
                .enumerate()
                .map(|(j, &(cp, cn))| {
                    let vp = netlist.node_expr(cp);
                    let vn = netlist.node_expr(cn);
                    (netlist.port_symbol(j), netlist.sub(vp, vn))
                })
                .collect();
            for j in 0..device.ports.len() {
                let g = simplify_fast(arena, diff(arena, device.current, netlist.port_symbol(j)));
                if g == ExprId::ZERO {
                    continue;
                }
                for l in j..device.ports.len() {
                    let h = simplify_fast(arena, diff(arena, g, netlist.port_symbol(l)));
                    if h == ExprId::ZERO {
                        continue;
                    }
                    let h = simplify_fast(arena, subs(arena, h, &pairs));
                    if h == ExprId::ZERO {
                        continue;
                    }
                    outputs.push(h);
                    entries.push(HessEntry {
                        target: HessTarget::StateCurrent {
                            device: d as u32,
                            j: j as u32,
                            l: l as u32,
                        },
                        scale: 1.0,
                    });
                }
                for &param in params {
                    let m = simplify_fast(arena, diff(arena, g, param));
                    if m == ExprId::ZERO {
                        continue;
                    }
                    let m = simplify_fast(arena, subs(arena, m, &pairs));
                    if m == ExprId::ZERO {
                        continue;
                    }
                    outputs.push(m);
                    entries.push(HessEntry {
                        target: HessTarget::MixedCurrent {
                            device: d as u32,
                            j: j as u32,
                            param: param_index(netlist, param)?,
                        },
                        scale: 1.0,
                    });
                }
            }
        }

        // ---- nonlinear charges ------------------------------------------
        for (q, charge) in netlist.charges().iter().enumerate() {
            charge_ports.push(charge.ports.clone());
            if skip_charges.contains(&q) {
                continue;
            }
            let pairs: Vec<(SymbolId, ExprId)> = charge
                .ports
                .iter()
                .enumerate()
                .map(|(j, &(cp, cn))| {
                    let vp = netlist.node_expr(cp);
                    let vn = netlist.node_expr(cn);
                    (netlist.port_symbol(j), netlist.sub(vp, vn))
                })
                .collect();
            for j in 0..charge.ports.len() {
                let g = simplify_fast(arena, diff(arena, charge.charge, netlist.port_symbol(j)));
                if g == ExprId::ZERO {
                    continue;
                }
                for l in j..charge.ports.len() {
                    let h = simplify_fast(arena, diff(arena, g, netlist.port_symbol(l)));
                    if h == ExprId::ZERO {
                        continue;
                    }
                    let h = simplify_fast(arena, subs(arena, h, &pairs));
                    if h == ExprId::ZERO {
                        continue;
                    }
                    outputs.push(h);
                    entries.push(HessEntry {
                        target: HessTarget::StateCharge {
                            charge: q as u32,
                            j: j as u32,
                            l: l as u32,
                        },
                        scale: 1.0,
                    });
                }
                for &param in params {
                    let m = simplify_fast(arena, diff(arena, g, param));
                    if m == ExprId::ZERO {
                        continue;
                    }
                    let m = simplify_fast(arena, subs(arena, m, &pairs));
                    if m == ExprId::ZERO {
                        continue;
                    }
                    outputs.push(m);
                    entries.push(HessEntry {
                        target: HessTarget::MixedCharge {
                            charge: q as u32,
                            j: j as u32,
                            param: param_index(netlist, param)?,
                        },
                        scale: 1.0,
                    });
                }
            }
        }

        if outputs.is_empty() {
            return Ok(Self {
                program: AdjointProgram::empty(),
                n_outs: 0,
                n_inputs: 0,
                inputs: Vec::new(),
                entries,
                device_ports,
                charge_ports,
                templated: None,
            });
        }
        // ---- input layout (node unknowns ascending, then parameters) ----
        let mut node_symbols: HashMap<u32, u32> = HashMap::new();
        for node in 0..netlist.net().nodes() {
            let id = NodeId(node);
            if let Some(unknown) = netlist.net().node_unknown(id) {
                node_symbols.insert(netlist.node_symbol(id).0, unknown as u32);
            }
        }
        let mut params_by_symbol: HashMap<u32, u32> = HashMap::new();
        for (_, &sym) in params.iter().enumerate() {
            params_by_symbol.insert(sym.0, param_index(netlist, sym)?);
        }
        let mut seen = std::collections::HashSet::new();
        let mut inputs: Vec<HessInput> = Vec::new();
        let mut input_symbols: Vec<SymbolId> = Vec::new();
        // One shared node traversal over every partial, not one `free_symbols`
        // walk per partial: the partials share almost all of their subgraphs,
        // and O(n^2) full walks dominated the compile (Batch C12f-fix).
        let mut visited: std::collections::HashSet<ExprId> =
            std::collections::HashSet::with_capacity(outputs.len() * 64);
        let mut stack: Vec<ExprId> = outputs.clone();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let node = arena.node(id);
            if node.op() == zym_core::Op::Sym && seen.insert(node.payload) {
                let sym = SymbolId(node.payload);
                if let Some(&unknown) = node_symbols.get(&sym.0) {
                    inputs.push(HessInput::Node(unknown));
                    input_symbols.push(sym);
                } else if let Some(&param) = params_by_symbol.get(&sym.0) {
                    inputs.push(HessInput::Param(param));
                    input_symbols.push(sym);
                } else {
                    return Err(CircuitError::Shape(format!(
                        "second-derivative programme references unknown symbol '{}'",
                        arena.symbols.name(sym)
                    )));
                }
            }
            if !node.is_leaf() {
                stack.extend_from_slice(arena.children_of(id));
            }
        }
        let program = AdjointProgram::compile(arena, &[], &outputs, &input_symbols, false)?;
        Ok(Self {
            n_outs: outputs.len(),
            n_inputs: input_symbols.len(),
            program,
            inputs,
            entries,
            device_ports,
            charge_ports,
            templated: None,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.n_outs
    }

    /// Compiles templated second derivatives alongside any uncovered residual
    /// nonlinear currents and charges (such as extrinsic junction capacitances
    /// `cbd`/`cbs` not emitted by per-shape templates).
    pub(crate) fn compile_with_templated(
        netlist: &NonlinearNetlist,
        _dc: &NonlinearDcPlan,
        tpl: Option<TemplatedHess>,
    ) -> Result<Self, CircuitError> {
        Self::compile_with_templated_netlist(netlist, tpl)
    }

    pub(crate) fn compile_with_templated_netlist(
        netlist: &NonlinearNetlist,
        tpl: Option<TemplatedHess>,
    ) -> Result<Self, CircuitError> {
        let Some(t) = tpl else {
            let empty = HashSet::new();
            return Self::compile_filtered(netlist, &empty, &empty);
        };
        let covered_devices: HashSet<usize> = t
            .shape_instances
            .iter()
            .flatten()
            .map(|&d| d as usize)
            .collect();
        let covered_charges: HashSet<usize> = netlist
            .mos_devices()
            .iter()
            .filter(|r| covered_devices.contains(&r.device))
            .flat_map(|r| {
                [r.gate_charge, r.drain_charge, r.source_charge]
                    .into_iter()
                    .flatten()
            })
            .collect();
        let mut res = Self::compile_filtered(netlist, &covered_devices, &covered_charges)?;
        let n_tpl = t.outputs.len();
        let n_res = res.n_outs;
        let mut combined_entries = Vec::with_capacity(n_tpl + n_res);
        combined_entries.extend(t.outputs.iter().map(|o| HessEntry {
            target: o.target,
            scale: o.scale,
        }));
        combined_entries.extend(res.entries.drain(..));
        res.entries = combined_entries;
        res.n_outs = n_tpl + n_res;
        res.templated = Some(t);
        Ok(res)
    }

    /// Evaluates the second-derivative programme for `n_corners` corners,
    /// `W`-wide in the corner direction. Output layout: `[entry][lane]`
    /// with `lane = corner % W` within each block; the returned buffer is
    /// corner-blocked (`block * n_outs * W + entry * W + lane`).
    pub(crate) fn eval_block(
        &self,
        x_star: &[f64],
        params: &[f64],
        n_corners: usize,
        n_params: usize,
        kernel: RealKernel,
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        let w = kernel.width().max(1);
        let n_blocks = n_corners.div_ceil(w);
        if self.n_outs == 0 || n_blocks == 0 {
            return Ok(());
        }
        let n = if n_corners == 0 {
            0
        } else {
            x_star.len() / n_corners
        };
        let (tpl_outs, res_outs) = match &self.templated {
            Some(tpl) => (tpl.outputs.len(), self.n_outs - tpl.outputs.len()),
            None => (0, self.n_outs),
        };
        if let Some(tpl) = &self.templated {
            tpl.eval_block(
                x_star,
                params,
                n_corners,
                n_params,
                kernel,
                out,
                self.n_outs,
            )?;
            if res_outs == 0 {
                return Ok(());
            }
        }
        HESS_SCRATCH.with(|cell| -> Result<(), CircuitError> {
            let mut scratch = cell.borrow_mut();
            if scratch.vars.len() < self.n_inputs * w {
                scratch.vars.resize(self.n_inputs * w, 0.0);
            }
            if scratch.outs.len() < res_outs * w {
                scratch.outs.resize(res_outs * w, 0.0);
            }
            let vars_ptr = scratch.vars.as_ptr();
            let outs_ptr = scratch.outs.as_mut_ptr();
            scratch.var_ptrs.clear();
            for i in 0..self.n_inputs {
                scratch.var_ptrs.push(unsafe { vars_ptr.add(i * w) });
            }
            scratch.out_ptrs.clear();
            for i in 0..res_outs {
                scratch.out_ptrs.push(unsafe { outs_ptr.add(i * w) });
            }
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                for lane in 0..w {
                    let case = case0 + lane.min(real - 1);
                    for (i, input) in self.inputs.iter().enumerate() {
                        scratch.vars[i * w + lane] = match *input {
                            HessInput::Node(u) => x_star[case * n + u as usize],
                            HessInput::Param(p) => params[case * n_params + p as usize],
                        };
                    }
                }
                self.program
                    .run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, w)?;
                let dst = (block * self.n_outs + tpl_outs) * w;
                out[dst..dst + res_outs * w].copy_from_slice(&scratch.outs[..res_outs * w]);
            }
            Ok(())
        })?;
        Ok(())
    }
}

pub(crate) fn unit_stamp(
    plan: &SparseAcPlan,
    net: &crate::netlist::Netlist,
    element: &crate::netlist::Element,
) -> Option<(ElemDerivStamp, Chain)> {
    use crate::netlist::Element;
    let unk = |node: NodeId| net.node_unknown(node);
    // A ground first terminal is the padding row/column, not "unsupported".
    let idx = |node: NodeId| unk(node).unwrap_or(plan.unknowns());
    Some(match element {
        Element::Resistor { p, n, .. } => (
            plan.map_rank_one(idx(*p), unk(*n), idx(*p), unk(*n), 1.0, 0.0),
            Chain::Conductance,
        ),
        Element::Conductance { p, n, .. } => (
            plan.map_rank_one(idx(*p), unk(*n), idx(*p), unk(*n), 1.0, 0.0),
            Chain::Value,
        ),
        Element::Capacitor { p, n, .. } => (
            plan.map_rank_one(idx(*p), unk(*n), idx(*p), unk(*n), 0.0, 1.0),
            Chain::Value,
        ),
        Element::Inductor { branch, .. } => {
            let b = net.branch_unknown(*branch);
            (plan.map_rank_one(b, None, b, None, 0.0, -1.0), Chain::Value)
        }
        Element::Vccs {
            out_p,
            out_n,
            ctrl_p,
            ctrl_n,
            ..
        } => (
            plan.map_rank_one(
                idx(*out_p),
                unk(*out_n),
                idx(*ctrl_p),
                unk(*ctrl_n),
                1.0,
                0.0,
            ),
            Chain::Value,
        ),
        Element::Vcvs {
            ctrl_p,
            ctrl_n,
            branch,
            ..
        } => {
            let b = net.branch_unknown(*branch);
            (
                plan.map_rank_one(b, None, idx(*ctrl_n), unk(*ctrl_p), 1.0, 0.0),
                Chain::Value,
            )
        }
        Element::Cccs {
            out_p,
            out_n,
            sense,
            ..
        } => {
            let b = net.branch_unknown(*sense);
            (
                plan.map_rank_one(idx(*out_p), unk(*out_n), b, None, 1.0, 0.0),
                Chain::Value,
            )
        }
        Element::Ccvs { sense, branch, .. } => {
            let b = net.branch_unknown(*branch);
            let s = net.branch_unknown(*sense);
            (plan.map_rank_one(b, None, s, None, -1.0, 0.0), Chain::Value)
        }
        Element::Vsrc { .. } | Element::Isrc { .. } => return None,
        Element::IdealOpAmp { .. } => return None,
    })
}

fn mutual_deriv(
    netlist: &NonlinearNetlist,
    value: crate::netlist::ElemValue,
) -> Result<ValueDeriv, CircuitError> {
    Ok(match value {
        crate::netlist::ElemValue::Numeric(_) | crate::netlist::ElemValue::Rational(_, _) => {
            ValueDeriv::Static
        }
        crate::netlist::ElemValue::Sym(sym) => {
            let index = netlist
                .param_symbols()
                .iter()
                .position(|s| s.0 == sym.0)
                .ok_or(CircuitError::NonNumericValue)?;
            ValueDeriv::Param(index as u32)
        }
        crate::netlist::ElemValue::Expr(_) => {
            return Err(CircuitError::Unsupported(
                "expression-valued mutual inductance gradients".into(),
            ))
        }
    })
}

fn add_value_deriv(deriv: ValueDeriv, weight: f64, params: &[f64], grads: &mut [f64]) {
    match deriv {
        ValueDeriv::Static => {}
        ValueDeriv::Param(p) => grads[p as usize] += weight,
        ValueDeriv::Pair { a, b, inverse } => {
            let pa = params[a as usize];
            let pb = params[b as usize];
            if inverse {
                grads[a as usize] -= weight / (pa * pa * pb);
                grads[b as usize] -= weight / (pb * pb * pa);
            } else {
                grads[a as usize] += weight * pb;
                grads[b as usize] += weight * pa;
            }
        }
        ValueDeriv::Expr(_) => {}
    }
}

fn param_index(netlist: &NonlinearNetlist, sym: SymbolId) -> Result<u32, CircuitError> {
    netlist
        .param_lookup(sym)
        .map(|i| i as u32)
        .ok_or_else(|| CircuitError::Shape("unregistered parameter symbol".into()))
}

pub(crate) fn compile_value_derivs(
    _dc: &NonlinearDcPlan,
    template: &NonlinearAcTemplate,
    netlist: &NonlinearNetlist,
) -> Result<(Vec<ValueDeriv>, Option<AdjointProgram>, Vec<(u32, u32)>), CircuitError> {
    let mut out = Vec::with_capacity(template.base_values().len());
    for value in template.base_values() {
        out.push(match *value {
            AcBaseValue::Static(_) => ValueDeriv::Static,
            AcBaseValue::Param(p) => ValueDeriv::Param(p),
            AcBaseValue::Pair { a, b, inverse } => ValueDeriv::Pair { a, b, inverse },
            AcBaseValue::Expr(index) => ValueDeriv::Expr(index),
        });
    }
    let exprs = template.ac_expr_exprs();
    if exprs.is_empty() {
        return Ok((out, None, Vec::new()));
    }
    let arena = netlist.arena();
    let params = netlist.param_symbols();
    let mut partials = Vec::new();
    let mut map = Vec::new();
    for (index, &expr) in exprs.iter().enumerate() {
        for (p, &sym) in params.iter().enumerate() {
            let d = simplify_fast(arena, diff(arena, expr, sym));
            if d == ExprId::ZERO {
                continue;
            }
            partials.push(d);
            map.push((index as u32, p as u32));
        }
    }
    // The partial list is `#ac_exprs x #params`, which overflows the 16-bit SSA
    // space on large circuits. When equation-signature templating is available
    // the *distinct* AC value expressions collapse onto one body per shape, so
    // the differentiated set stays O(#shapes x #active_slots).
    let program = match AdjointProgram::compile(arena, &[], &partials, params, false) {
        Ok(p) => p,
        Err(CircuitError::Jit(zym_jit::JitError::TooLarge { .. })) => {
            let reduced = reduce_partials_by_shape(netlist, &partials, &mut map);
            match reduced {
                Some(ids) => AdjointProgram::compile(arena, &[], &ids, params, false)?,
                None => {
                    return Err(CircuitError::Jit(zym_jit::JitError::TooLarge {
                        what: "ac value partials",
                        count: partials.len(),
                    }))
                }
            }
        }
        Err(e) => return Err(e),
    };
    Ok((out, Some(program), map))
}

/// Collapses duplicate `d(value)/dp` rows onto their first occurrence.
///
/// Identical AC element values appear once per instance of an equation shape,
/// and their parameter partials are then *structurally identical*, so the arena
/// interns them to the same `ExprId`. Keeping one row per distinct `ExprId` and
/// remapping `map` in place is lossless: `map[row] = (ac_expr, param)` is what
/// the contraction step reads, and duplicate rows carry duplicate information.
///
/// Returns the deduplicated expression list, or `None` when nothing collapsed
/// (in which case the caller reports the original overflow).
fn reduce_partials_by_shape(
    netlist: &NonlinearNetlist,
    partials: &[ExprId],
    map: &mut Vec<(u32, u32)>,
) -> Option<Vec<ExprId>> {
    let arena = netlist.arena();
    let mut first: std::collections::HashMap<ExprId, u32> = std::collections::HashMap::new();
    let mut keep: Vec<ExprId> = Vec::new();
    let mut remap: Vec<(u32, u32)> = Vec::with_capacity(map.len());
    for (row, &expr) in partials.iter().enumerate() {
        if first.contains_key(&expr) {
            continue;
        }
        let new_index = keep.len() as u32;
        first.insert(expr, new_index);
        keep.push(expr);
        remap.push(map[row]);
    }
    if keep.len() == partials.len() {
        return None;
    }
    *map = remap;
    let _ = arena;
    Some(keep)
}

/// Device count at which the templated second-derivative path takes over.
///
/// The inline fused programme overflows at 12 devices (measured: 12 -> 65,536
/// SSA ops, 8 -> OK), so the switch sits just below that. Small circuits keep
/// the exact inline path and their proven numerics.
pub(crate) const TEMPLATE_MIN_DEVICES: usize = 4;

/// Whether equation-signature device templating is enabled.
///
/// **On by default.** The templated second-derivative programme is O(1) in
/// transistor count (measured flat at ~3.4k SSA ops from 4 to 200 devices) and
/// its VJP reproduces the inline gradient and matches central finite
/// differences (`tests/device_template.rs::templated_vjp_matches_finite_differences`,
/// rel < 1e-6).
///
/// `ZYM_DEVICE_TEMPLATES=0|off|false` forces the inline path back on, which is
/// useful for A/B parity checks.
pub(crate) fn template_instancing_enabled() -> bool {
    !matches!(
        std::env::var("ZYM_DEVICE_TEMPLATES").as_deref(),
        Ok("0") | Ok("off") | Ok("false")
    )
}

/// `V(node)` of corner `case` in the corner-major DC solution.
#[inline]
fn v_at(x_star: &[f64], n: usize, case: usize, node: NodeId) -> f64 {
    match node {
        GND => 0.0,
        _ => x_star[case * n + (node.0 as usize - 1)],
    }
}

impl TemplatedHess {
    /// Evaluates every shape programme for `n_corners` corners and scatters the
    /// results into the plan's `[entry][lane]` output layout.
    ///
    /// The first `n_ports * n_slots` programme inputs are the shape's port
    /// voltages and local slots; both are gathered per instance from the DC
    /// solution and the corner parameter vector. Nothing is allocated here.
    pub(crate) fn eval_block(
        &self,
        x_star: &[f64],
        params: &[f64],
        n_corners: usize,
        n_params: usize,
        kernel: RealKernel,
        out: &mut [f64],
        row_stride: usize,
    ) -> Result<(), CircuitError> {
        let w = kernel.width().max(1);
        let n_blocks = n_corners.div_ceil(w);
        if self.outputs.is_empty() || n_blocks == 0 {
            return Ok(());
        }
        let n = if n_corners == 0 {
            0
        } else {
            x_star.len() / n_corners
        };
        let n_slots = crate::device_template::ekv_slot::COUNT;
        TPL_SCRATCH.with(|cell| -> Result<(), CircuitError> {
            let mut scratch = cell.borrow_mut();
            for shape in 0..self.programs.len() {
                let program = &self.programs[shape];
                let n_in = 3 + n_slots;
                let n_out = program.output_count();
                if n_out == 0 {
                    continue;
                }
                if scratch.vars.len() < n_in * w {
                    scratch.vars.resize(n_in * w, 0.0);
                }
                if scratch.outs.len() < n_out * w {
                    scratch.outs.resize(n_out * w, 0.0);
                }
                // Instances of this shape, in ascending order so the lane layout
                // is deterministic.
                let insts = &self.shape_instances[shape];
                if insts.is_empty() {
                    continue;
                }
                let vars_ptr = scratch.vars.as_ptr();
                let outs_ptr = scratch.outs.as_mut_ptr();
                scratch.var_ptrs.clear();
                for i in 0..n_in {
                    scratch.var_ptrs.push(unsafe { vars_ptr.add(i * w) });
                }
                scratch.out_ptrs.clear();
                for i in 0..n_out {
                    scratch.out_ptrs.push(unsafe { outs_ptr.add(i * w) });
                }
                for block in 0..n_blocks {
                    let case0 = block * w;
                    // The output layout is `[block][entry][corner-lane]`, so the
                    // `w` SIMD lanes carry **corners of one instance**, not
                    // instances. Evaluating instance-by-instance is what makes
                    // every entry land in its own column; packing instances into
                    // the lanes would collapse all but lane 0 once there are
                    // more instances than corners (which is the single-corner
                    // case, and exactly the bug this replaces).
                    for &inst in insts {
                        for lane in 0..w {
                            let case = case0 + lane.min((n_corners - case0).saturating_sub(1));
                            let ports = self.ports[inst as usize];
                            let v = |pair: [NodeId; 2]| -> f64 {
                                v_at(x_star, n, case, pair[0]) - v_at(x_star, n, case, pair[1])
                            };
                            scratch.vars[lane] = v(ports[0]);
                            scratch.vars[w + lane] = v(ports[1]);
                            scratch.vars[2 * w + lane] = v(ports[2]);
                            let bindings = &self.slots[inst as usize];
                            let params_lane = &params[case * n_params..(case + 1) * n_params];
                            for k in 0..n_slots {
                                let value = match bindings.get(k) {
                                    Some(b) => b.resolve(params_lane),
                                    None => 0.0,
                                };
                                scratch.vars[(3 + k) * w + lane] = value;
                            }
                        }
                        program.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, w)?;
                        let dst_base = block * row_stride * w;
                        for (e, o) in self.outputs.iter().enumerate() {
                            if o.shape != shape as u32 || o.inst != inst {
                                continue;
                            }
                            let src = o.local as usize * w;
                            let dst = dst_base + e * w;
                            if src + w <= scratch.outs.len() && dst + w <= out.len() {
                                out[dst..dst + w].copy_from_slice(&scratch.outs[src..src + w]);
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Compiles the per-shape programmes for `netlist`.
    ///
    /// Returns `None` when there is nothing templatable, in which case the
    /// plan keeps the inline path untouched.
    pub(crate) fn compile(
        netlist: &NonlinearNetlist,
        _dc: &NonlinearDcPlan,
    ) -> Result<Option<Self>, CircuitError> {
        Self::compile_for_netlist(netlist)
    }

    pub(crate) fn compile_for_netlist(
        netlist: &NonlinearNetlist,
    ) -> Result<Option<Self>, CircuitError> {
        let set = crate::device_template::collect_ekv_templates(netlist);
        if !set.active {
            return Ok(None);
        }
        let arena = netlist.arena();
        let mut programs: Vec<AdjointProgram> = Vec::with_capacity(set.templates.len());
        let mut outputs: Vec<TemplatedOutput> = Vec::new();
        let mut ports: Vec<[[NodeId; 2]; 4]> = vec![[[GND; 2]; 4]; netlist.devices().len()];
        // Per-instance card bindings: every slot of every device, so each lane
        // can resolve its own flavor/geometry/mismatch instead of inheriting a
        // constant table.
        let mut slots: Vec<Vec<crate::device_template::ParamBinding>> =
            vec![Vec::new(); netlist.devices().len()];

        // Port and slot symbols are the programme's inputs.
        let mut input_symbols: Vec<SymbolId> = Vec::new();
        for j in 0..3 {
            input_symbols.push(arena.symbol(&NonlinearNetlist::port_symbol_name(j)));
        }
        for k in 0..crate::device_template::ekv_slot::COUNT {
            input_symbols.push(arena.symbol(&crate::device_template::slot_symbol_name(k)));
        }

        for (shape, t) in set.templates.iter().enumerate() {
            let Some(inst) = set.instances.iter().find(|i| i.template as usize == shape) else {
                return Err(CircuitError::Shape(
                    "template has no instance to derive its body from".into(),
                ));
            };
            let values = netlist.ekv_values_of(inst.device).ok_or_else(|| {
                CircuitError::Shape("templated device is missing its EKV card".into())
            })?;
            let body = crate::device_template::build_template_body(
                netlist,
                &values,
                t.key.feature_mask,
                &t.active_slots,
            )?;
            // Everything below must use the body's OWN arena: the expressions
            // were interned there, and `SymbolId`s are arena-local.
            let body_arena = body.owner.arena();
            let body_inputs: Vec<SymbolId> = {
                let mut v: Vec<SymbolId> = (0..3)
                    .map(|j| body_arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
                    .collect();
                for k in 0..crate::device_template::ekv_slot::COUNT {
                    v.push(body_arena.symbol(&crate::device_template::slot_symbol_name(k)));
                }
                v
            };
            // The programme's output order must match the `local` counter used
            // below: state-current rows first, then mixed rows.
            // The programme must carry EVERY row the `outputs` map will
            // reference, in the same order: state-current, mixed-current,
            // state-charge, mixed-charge. Emitting only the first two left the
            // charge rows reading past the end of the evaluation buffer, which
            // is why the coupled/noise gradients came back ~0 once the charge
            // block existed.
            let mut exprs: Vec<ExprId> = Vec::with_capacity(
                body.state_current.len()
                    + body.mixed_current.len()
                    + body.state_charge.len()
                    + body.mixed_charge.len(),
            );
            for (_, _, e) in &body.state_current {
                exprs.push(*e);
            }
            for (_, _, e) in &body.mixed_current {
                exprs.push(*e);
            }
            for (_, _, e) in &body.state_charge {
                exprs.push(*e);
            }
            for (_, _, e) in &body.mixed_charge {
                exprs.push(*e);
            }
            let program = AdjointProgram::compile(body_arena, &[], &exprs, &body_inputs, false)?;
            let _ = (&input_symbols, arena);
            // Map shape-local outputs onto every instance of this shape, and
            // build the matching `entries` list in the SAME order so the
            // existing scatter (`accumulate_hess`) works unchanged.
            for i in set
                .instances
                .iter()
                .filter(|i| i.template as usize == shape)
            {
                let dev = i.device;
                let [d, g, s, b] = i.nodes;
                ports[dev] = [[g, b], [s, b], [d, b], [d, s]];
                slots[dev] = i.slots.clone();
                let mut local = 0u32;
                for (j, l, _) in &body.state_current {
                    outputs.push(TemplatedOutput {
                        shape: shape as u32,
                        local,
                        inst: dev as u32,
                        target: HessTarget::StateCurrent {
                            device: dev as u32,
                            j: *j,
                            l: *l,
                        },
                        scale: 1.0,
                    });
                    local += 1;
                }
                // Mixed `d²I/(dv dslot)` rows contribute to the *parameter*
                // gradient through the instance's binding: `Global(p)` maps
                // `dslot/dp = 1`, `Affine { scale, .. }` maps `scale`, and a
                // `Const` slot contributes nothing. This is the chain rule that
                // replaces the per-device `d²I/(dv dp)` trees.
                for (j, slot, _) in &body.mixed_current {
                    // `local` indexes the shape programme's output list, which
                    // contains a row for EVERY mixed entry, whether or not this
                    // particular instance's binding is parametric. Advancing it
                    // before the `continue` keeps the mapping aligned; skipping
                    // the increment shifts every later row.
                    let local_here = local;
                    local += 1;
                    let binding = i
                        .slots
                        .get(*slot as usize)
                        .copied()
                        .unwrap_or(crate::device_template::ParamBinding::Const(0.0));
                    let Some((param, scale)) = binding.param_derivative() else {
                        continue;
                    };
                    outputs.push(TemplatedOutput {
                        shape: shape as u32,
                        local: local_here,
                        inst: dev as u32,
                        target: HessTarget::MixedCurrent {
                            device: dev as u32,
                            j: *j,
                            param,
                        },
                        scale,
                    });
                }
                // Charge-Hessian rows for this instance, appended after its
                // current rows so `local` keeps matching the programme order.
                // The body's charge indices belong to its own scratch netlist.
                // The real netlist's indices come from the device's MOS record,
                // in the same (gate, drain, source) order.
                let real_charges: Vec<usize> = netlist
                    .mos_devices()
                    .iter()
                    .find(|r| r.device == dev)
                    .map(|r| {
                        [r.gate_charge, r.drain_charge, r.source_charge]
                            .into_iter()
                            .flatten()
                            .collect()
                    })
                    .unwrap_or_default();
                let rows_per_charge = body.state_charge.len() / real_charges.len().max(1);
                for (ri, (j, l, _)) in body.state_charge.iter().enumerate() {
                    let local_here = local;
                    local += 1;
                    let Some(&charge_index) = real_charges.get(ri / rows_per_charge.max(1)) else {
                        continue;
                    };
                    outputs.push(TemplatedOutput {
                        shape: shape as u32,
                        local: local_here,
                        inst: dev as u32,
                        target: HessTarget::StateCharge {
                            charge: charge_index as u32,
                            j: *j,
                            l: *l,
                        },
                        scale: 1.0,
                    });
                }
                let rows_per_mixed = body.mixed_charge.len() / real_charges.len().max(1);
                for (ri, (j, slot, _)) in body.mixed_charge.iter().enumerate() {
                    let local_here = local;
                    local += 1;
                    let binding = i
                        .slots
                        .get(*slot as usize)
                        .copied()
                        .unwrap_or(crate::device_template::ParamBinding::Const(0.0));
                    let Some((param, scale)) = binding.param_derivative() else {
                        continue;
                    };
                    let Some(&charge_index) = real_charges.get(ri / rows_per_mixed.max(1)) else {
                        continue;
                    };
                    outputs.push(TemplatedOutput {
                        shape: shape as u32,
                        local: local_here,
                        inst: dev as u32,
                        target: HessTarget::MixedCharge {
                            charge: charge_index as u32,
                            j: *j,
                            param,
                        },
                        scale,
                    });
                }
            }
            programs.push(program);
        }
        // Precompute the per-shape instance lists (ascending, deduplicated) so
        // `eval_block` never allocates.
        let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); programs.len()];
        for inst in &set.instances {
            shape_instances[inst.template as usize].push(inst.device as u32);
        }
        for v in shape_instances.iter_mut() {
            v.sort_unstable();
            v.dedup();
        }
        Ok(Some(Self {
            programs,
            outputs,
            ports,
            shape_instances,
            slots,
        }))
    }
}
