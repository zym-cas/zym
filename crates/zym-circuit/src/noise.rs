//! Compiled `.noise` analysis and the coupled DC→noise total-derivative
//! adjoint.
//!
//! The forward engine evaluates every device noise PSD once per corner at the
//! converged DC operating point, then performs **one complex transpose solve
//! per frequency** against the already-factored small-signal matrix. The same
//! adjoint vector yields the output noise PSD, the input-referred PSD (via the
//! reciprocity identity `H = z^T b_ac`) and the per-device contributor
//! breakdown.
//!
//! The adjoint reuses the C11 complex LU, the `freq_contract` SIMD kernels and
//! the captured DC factorization, so a joint gain/bandwidth/noise gradient
//! costs one extra forward complex solve per frequency plus one real DC
//! transpose solve per corner — independent of the parameter count.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use zym_core::{ExprId, SimdMode, SymbolId};
use zym_jit::interp::Complex64;
use zym_rules::{free_symbols, simplify_fast, subs};

use crate::ac_plan::{AcPlanConfig, AcScratch, SparseAcPlan};
use crate::dc_ac_adjoint::{compile_value_derivs, unit_stamp, Chain, HessProgram, ValueDeriv};
use crate::dc_nonlinear::{
    DcBatchResult, DcSolveConfig, NonlinearAcTemplate, NonlinearDcPlan, NonlinearNetlist,
};
use crate::netlist::{ElemValue, Element, NodeId, GND};
use crate::CircuitError;

/// Opt-in phase telemetry (`ZYM_NOISE_TRACE=1`).
///
/// The counters are only touched when tracing is enabled; the hot paths pay
/// one relaxed atomic load per phase plus an `Instant::now()` pair. Timing is
/// accumulated across worker threads so pooled corner sweeps report one row.
#[allow(dead_code)] // opt-in telemetry; the report is only wired up in profiling runs
pub(crate) mod trace {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub(crate) static DC: AtomicU64 = AtomicU64::new(0);
    pub(crate) static PREP: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FACTOR: AtomicU64 = AtomicU64::new(0);
    pub(crate) static TRANSPOSE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FORWARD: AtomicU64 = AtomicU64::new(0);
    pub(crate) static PSD: AtomicU64 = AtomicU64::new(0);
    pub(crate) static CONTRACT: AtomicU64 = AtomicU64::new(0);
    pub(crate) static BIAS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static POOL: AtomicU64 = AtomicU64::new(0);
    pub(crate) static CORNERS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FREQS: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("ZYM_NOISE_TRACE").is_some())
    }

    pub(crate) fn start(on: bool) -> Option<Instant> {
        if on {
            Some(Instant::now())
        } else {
            None
        }
    }

    pub(crate) fn add(slot: &AtomicU64, start: Option<Instant>) {
        if let Some(start) = start {
            slot.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub(crate) fn reset() {
        for slot in [
            &DC, &PREP, &FACTOR, &TRANSPOSE, &FORWARD, &PSD, &CONTRACT, &BIAS, &POOL, &CORNERS,
            &FREQS,
        ] {
            slot.store(0, Ordering::Relaxed);
        }
    }

    pub(crate) fn report(kind: &str) {
        let ms = |slot: &AtomicU64| slot.load(Ordering::Relaxed) as f64 / 1.0e6;
        eprintln!(
            "[noise-trace] {kind} corners={} freqs={} dc={:.3}ms prep={:.3}ms factor={:.3}ms \
             transpose={:.3}ms forward={:.3}ms psd={:.3}ms contract={:.3}ms bias={:.3}ms \
             pool={:.3}ms",
            CORNERS.load(Ordering::Relaxed),
            FREQS.load(Ordering::Relaxed),
            ms(&DC),
            ms(&PREP),
            ms(&FACTOR),
            ms(&TRANSPOSE),
            ms(&FORWARD),
            ms(&PSD),
            ms(&CONTRACT),
            ms(&BIAS),
            ms(&POOL),
        );
    }
}

/// ngspice-47 / 2014 CODATA Boltzmann constant (`src/include/ngspice/const.h`).
pub const BOLTZMANN: f64 = 1.380_648_52e-23;

/// ngspice-47 elementary charge.
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_620_8e-19;

/// Default analysis temperature in Kelvin (27 °C), matching ngspice and the
/// SPICE frontend.
pub const DEFAULT_TEMP_K: f64 = 300.15;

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
}

/// The default temperature used by device noise models.
#[inline]
pub fn default_temp_k() -> f64 {
    DEFAULT_TEMP_K
}

/// One frequency sample of a noise sweep.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoisePoint {
    /// Output noise PSD in `V^2/Hz`.
    pub onoise_psd: f64,
    /// Input-referred noise PSD in `V^2/Hz` (`onoise / |H|^2`).
    pub inoise_psd: f64,
    /// Transfer magnitude `|H(f)|`.
    pub gain: f64,
}

/// Configuration for [`NoisePlan`].
#[derive(Clone, Copy, Debug)]
pub struct NoiseConfig {
    /// Positive output probe node.
    pub out_p: NodeId,
    /// Negative output probe node (usually GND).
    pub out_n: NodeId,
    /// Input source element index used for `inoise`; `None` selects the first
    /// independent source (the same rule as the AC plan).
    pub input_source: Option<usize>,
    /// Analysis temperature in Kelvin.
    pub temp_k: f64,
}

impl NoiseConfig {
    pub fn new(out_p: NodeId, out_n: NodeId) -> Self {
        Self {
            out_p,
            out_n,
            input_source: None,
            temp_k: DEFAULT_TEMP_K,
        }
    }
}

/// Errors produced by the noise engine.
#[derive(Clone, Debug, PartialEq)]
pub enum NoiseError {
    Circuit(CircuitError),
    /// The input source needed for `inoise` is missing.
    MissingInputSource,
    /// A frequency grid entry is not finite and positive.
    BadFrequency(usize),
}

impl std::fmt::Display for NoiseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Circuit(e) => write!(f, "{e}"),
            Self::MissingInputSource => write!(f, "noise analysis has no input source"),
            Self::BadFrequency(i) => write!(f, "noise frequency {i} is not finite and positive"),
        }
    }
}

impl std::error::Error for NoiseError {}

impl From<CircuitError> for NoiseError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

// ----------------------------------------------------------------------
// Compiled source table
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum NoiseInput {
    Node(u32),
    Param(u32),
}

#[derive(Clone, Debug)]
struct CompiledSource {
    p_unk: Option<u32>,
    n_unk: Option<u32>,
    /// Nonlinear device this source mirrors, when it belongs to one.
    device: Option<usize>,
    ef: f64,
    /// The flicker expression simplified to literal zero (no `1/f` term).
    flicker_zero: bool,
    name: String,
}

#[derive(Clone, Copy, Debug)]
enum NoiseTarget {
    Element(u32),
    DevicePort { device: u32, port: u32 },
    ChargeSlot { charge: u32, port: u32, sign: f64 },
}

#[derive(Clone, Copy, Debug)]
struct MutualEntry {
    record: u32,
    which: u8,
    row: u32,
    col: u32,
    deriv: ValueDeriv,
}

/// Where a templated noise-PSD partial lands.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NoisePartialTarget {
    /// `dPSD/dv_j`: the body is written in port voltages, so a port row feeds
    /// both nodes of the instance's control pair.
    Port { j: u8 },
    /// `dPSD/dslot * dslot/dparam`: the chain rule through the instance's
    /// [`crate::device_template::ParamBinding`].
    Param { param: u32, scale: f64 },
}

/// One templated noise-PSD partial output.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TemplatedNoiseRow {
    /// Shape index.
    pub shape: u32,
    /// Output index inside that shape's programme.
    pub local: u32,
    /// Index into the plan's flat partial buffer.
    pub out: u32,
    /// Instance (device index).
    pub inst: u32,
    /// Index into [`NoisePlan::sources`].
    pub source: u32,
    /// 0 = white, 1 = flicker.
    pub kind: u8,
    /// Where the value goes.
    pub target: NoisePartialTarget,
}

/// Per-shape noise-PSD partial programmes (Batch C12h).
///
/// `NoisePlan` differentiates every source PSD wrt every free input, which is
/// `O(#devices * #params)` expressions and overflows `zym_jit`'s 16-bit SSA
/// space past ~150 devices. With one slot-symbolic body per *equation shape*
/// the differentiated tree appears once per shape, so the programme stays flat
/// in transistor count while each lane still carries its own card values.
#[derive(Clone)]
pub(crate) struct TemplatedNoisePartials {
    /// One programme per shape, in `(source, kind, port/slot)` row order.
    pub programs: Vec<crate::adjoint::AdjointProgram>,
    /// `[shape]` instance (device) indices, ascending.
    pub shape_instances: Vec<Vec<u32>>,
    /// `[device]` port node pairs `[(g,b),(s,b),(d,b)]`.
    pub ports: Vec<[[NodeId; 2]; 3]>,
    /// `[device]` card bindings in `ekv_slot` order.
    pub slots: Vec<Vec<crate::device_template::ParamBinding>>,
    /// Every output produced.
    pub rows: Vec<TemplatedNoiseRow>,
    /// Total outputs across all shapes.
    pub n_outs: usize,
}

#[derive(Clone, Copy, Debug)]
struct SourcePartial {
    source: u32,
    /// 0 = white, 1 = flicker.
    kind: u8,
    /// Index into the noise plan's input layout.
    input: u32,
    out: u32,
}

/// Scratch for [`NoisePlan::eval_templated_noise_into`].
#[derive(Default)]
struct TplNoiseScratch {
    vars: Vec<f64>,
    outs: Vec<f64>,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

struct NoiseScratch {
    x: Vec<f64>,
    values: Vec<f64>,
    ac_outs: Vec<f64>,
    ac_exprs: Vec<f64>,
    src_vars: Vec<f64>,
    src_out: Vec<f64>,
    src_scratch: Vec<f64>,
    psd: Vec<f64>,
    ac: AcScratch,
    z: Vec<Complex64>,
    zr: Vec<f64>,
    zi: Vec<f64>,
    dc_iters: Vec<usize>,
    dc_res: Vec<f64>,
    dc_conv: Vec<bool>,
    hess: Vec<f64>,
    w_lin: Vec<f64>,
    w_g: Vec<f64>,
    w_c: Vec<f64>,
    w_white: Vec<f64>,
    w_flicker: Vec<f64>,
    x_bar: Vec<f64>,
    g_direct: Vec<f64>,
    g_bias: Vec<f64>,
    lu: crate::ac_simd::AlignedBuf,
    inv: crate::ac_simd::AlignedBuf,
    x_stride: Vec<f64>,
    adj_stride: Vec<f64>,
    z_perm: Vec<Complex64>,
    v_perm: Vec<Complex64>,
    q: Vec<Complex64>,
    v: Vec<Complex64>,
    tile_z_re: Vec<f64>,
    tile_z_im: Vec<f64>,
    tile_q_re: Vec<f64>,
    tile_q_im: Vec<f64>,
    tile_w_re: Vec<f64>,
    tile_w_im: Vec<f64>,
    src_d2: Vec<f64>,
    src_inv_fpow: Vec<f64>,
    zp_re: Vec<f64>,
    zp_im: Vec<f64>,
    vp_re: Vec<f64>,
    vp_im: Vec<f64>,
    w_stamp: Vec<f64>,
    sd2_lane: Vec<f64>,
    sinvf_lane: Vec<f64>,
    psd_src: Vec<crate::ac_simd::NoisePsdSource>,
    psd_gen_invf: Vec<f64>,
    save_z: Vec<Complex64>,
    save_on: Vec<f64>,
    src_vars_block: Vec<f64>,
    src_out_block: Vec<f64>,
    src_var_ptrs: Vec<*const f64>,
    src_out_ptrs: Vec<*mut f64>,
    src_part_block: Vec<f64>,
    src_part_ptrs: Vec<*mut f64>,
    /// Flat `[real * tpl.n_outs]` buffer of templated PSD partials.
    tpl_part_block: Vec<f64>,
    /// Scratch for the templated programmes; kept here so the hot loop never
    /// allocates.
    tpl_noise_scratch: TplNoiseScratch,
    values_block: Vec<f64>,
    ac_outs_block: Vec<f64>,
    ac_exprs_block: Vec<f64>,
    charge_block: Vec<f64>,
    cache_z: Vec<Complex64>,
    cache_on: Vec<f64>,
    save_f_vals_re: Vec<f64>,
    save_f_vals_im: Vec<f64>,
    save_f_inv_re: Vec<f64>,
    save_f_inv_im: Vec<f64>,
    cache_f_vals_re: Vec<f64>,
    cache_f_vals_im: Vec<f64>,
    cache_f_inv_re: Vec<f64>,
    cache_f_inv_im: Vec<f64>,
    src_part_scratch: Vec<f64>,
    expr_out: Vec<f64>,
}

impl Default for NoiseScratch {
    fn default() -> Self {
        Self {
            x: Vec::new(),
            values: Vec::new(),
            ac_outs: Vec::new(),
            ac_exprs: Vec::new(),
            src_vars: Vec::new(),
            src_out: Vec::new(),
            src_scratch: Vec::new(),
            psd: Vec::new(),
            ac: AcScratch::default(),
            z: Vec::new(),
            zr: Vec::new(),
            zi: Vec::new(),
            dc_iters: Vec::new(),
            dc_res: Vec::new(),
            dc_conv: Vec::new(),
            hess: Vec::new(),
            w_lin: Vec::new(),
            w_g: Vec::new(),
            w_c: Vec::new(),
            w_white: Vec::new(),
            w_flicker: Vec::new(),
            x_bar: Vec::new(),
            g_direct: Vec::new(),
            g_bias: Vec::new(),
            lu: crate::ac_simd::AlignedBuf::default(),
            inv: crate::ac_simd::AlignedBuf::default(),
            x_stride: Vec::new(),
            adj_stride: Vec::new(),
            z_perm: Vec::new(),
            v_perm: Vec::new(),
            q: Vec::new(),
            v: Vec::new(),
            tile_z_re: Vec::new(),
            tile_z_im: Vec::new(),
            tile_q_re: Vec::new(),
            tile_q_im: Vec::new(),
            tile_w_re: Vec::new(),
            tile_w_im: Vec::new(),
            src_d2: Vec::new(),
            src_inv_fpow: Vec::new(),
            zp_re: Vec::new(),
            zp_im: Vec::new(),
            vp_re: Vec::new(),
            vp_im: Vec::new(),
            w_stamp: Vec::new(),
            sd2_lane: Vec::new(),
            sinvf_lane: Vec::new(),
            psd_src: Vec::new(),
            psd_gen_invf: Vec::new(),
            save_z: Vec::new(),
            save_on: Vec::new(),
            src_vars_block: Vec::new(),
            src_out_block: Vec::new(),
            src_var_ptrs: Vec::new(),
            src_out_ptrs: Vec::new(),
            src_part_block: Vec::new(),
            src_part_ptrs: Vec::new(),
            tpl_part_block: Vec::new(),
            tpl_noise_scratch: TplNoiseScratch::default(),
            values_block: Vec::new(),
            ac_outs_block: Vec::new(),
            ac_exprs_block: Vec::new(),
            charge_block: Vec::new(),
            cache_z: Vec::new(),
            cache_on: Vec::new(),
            save_f_vals_re: Vec::new(),
            save_f_vals_im: Vec::new(),
            save_f_inv_re: Vec::new(),
            save_f_inv_im: Vec::new(),
            cache_f_vals_re: Vec::new(),
            cache_f_vals_im: Vec::new(),
            cache_f_inv_re: Vec::new(),
            cache_f_inv_im: Vec::new(),
            src_part_scratch: Vec::new(),
            expr_out: Vec::new(),
        }
    }
}

thread_local! {
    static NOISE_SCRATCH: RefCell<NoiseScratch> = RefCell::new(NoiseScratch::default());
}

/// Probe solutions cached from the immediately preceding forward sweep, so a
/// paired VJP can reuse the transpose solves instead of repeating them.
#[derive(Default)]
struct NoiseCache {
    valid: bool,
    params: Vec<f64>,
    freqs: Vec<f64>,
    simd: Option<SimdMode>,
    n_corners: usize,
    entries: Vec<NoiseCacheEntry>,
}

#[derive(Default)]
struct NoiseCacheEntry {
    z: Vec<Complex64>,
    onoise: Vec<f64>,
    f_vals_re: Vec<f64>,
    f_vals_im: Vec<f64>,
    f_inv_re: Vec<f64>,
    f_inv_im: Vec<f64>,
}

/// A compiled `.noise` analysis.
pub struct NoisePlan {
    dc: NonlinearDcPlan,
    template: NonlinearAcTemplate,
    plan: SparseAcPlan,
    out_p: NodeId,
    out_n: NodeId,
    input_source: usize,
    /// Unit-excitation RHS in original MNA order.
    b_ac: Vec<Complex64>,
    sources: Vec<CompiledSource>,
    /// Source indices ordered white-only, `1/f`, then general `1/f^Ef`.
    psd_order: Vec<u32>,
    psd_white_len: usize,
    psd_invf_len: usize,
    program: zym_jit::FlatProgram,
    inputs: Vec<NoiseInput>,
    // -- adjoint tables --------------------------------------------------
    stamps: Vec<crate::ac_plan::ElemDerivStamp>,
    targets: Vec<NoiseTarget>,
    chains: Vec<Chain>,
    value_derivs: Vec<ValueDeriv>,
    expr_partial_program: Option<crate::adjoint::AdjointProgram>,
    expr_partial_map: Vec<(u32, u32)>,
    hess: HessProgram,
    device_port_base: Vec<u32>,
    charge_port_base: Vec<u32>,
    mutual_entries: Vec<MutualEntry>,
    source_partial_program: Option<zym_jit::FlatProgram>,
    source_partials: Vec<SourcePartial>,
    /// Slot-symbolic PSD partials, one programme per equation shape.
    templated_noise: Option<TemplatedNoisePartials>,
    n_params: usize,
    param_names: Vec<String>,
    cache: Mutex<NoiseCache>,
}

impl std::fmt::Debug for NoisePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NoisePlan")
            .field("unknowns", &self.dc.unknowns())
            .field("params", &self.n_params)
            .field("sources", &self.sources.len())
            .finish()
    }
}

fn value_expr(arena: &zym_core::Arena, value: ElemValue) -> ExprId {
    use zym_core::RegionKind;
    match value {
        ElemValue::Expr(e) => e,
        ElemValue::Sym(s) => arena.intern_sym(RegionKind::Base, s),
        ElemValue::Rational(n, d) => arena.rat(RegionKind::Base, n, d),
        ElemValue::Numeric(v) => {
            if let Some((n, d)) = crate::netlist::rationalize_f64(v) {
                let approx = n as f64 / d as f64;
                if n.abs() <= i64::MAX as i128
                    && d <= i64::MAX as i128
                    && (approx - v).abs() <= v.abs().max(1e-300) * 1e-15
                {
                    return arena.rat(RegionKind::Base, n as i64, d as i64);
                }
            }
            arena.intern_ext(
                RegionKind::Base,
                zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, v.to_bits()),
                &[],
            )
        }
    }
}

impl NoisePlan {
    /// Compiles the DC plan, the AC template and the fused per-device noise
    /// source programme.
    pub fn compile(netlist: &NonlinearNetlist, config: NoiseConfig) -> Result<Self, CircuitError> {
        let dc = NonlinearDcPlan::compile(netlist)?;
        let input_source = config
            .input_source
            .or_else(|| {
                netlist
                    .net()
                    .elements()
                    .iter()
                    .position(Element::is_excitation)
            })
            .ok_or_else(|| CircuitError::Shape("noise analysis has no input source".into()))?;
        let mut ac_cfg = AcPlanConfig::new(config.out_p, config.out_n);
        ac_cfg.excitation = Some(input_source);
        let template = dc.compile_ac_template(ac_cfg)?;
        let plan = template.ac_plan().with_output(config.out_p, config.out_n);
        let mut b_ac = vec![[0.0, 0.0]; dc.unknowns()];
        match netlist.net().element(input_source) {
            Some(Element::Vsrc { branch, .. }) => {
                b_ac[netlist.net().branch_unknown(*branch)] = [1.0, 0.0];
            }
            Some(Element::Isrc { p, n, .. }) => {
                if let Some(u) = netlist.net().node_unknown(*p) {
                    b_ac[u][0] -= 1.0;
                }
                if let Some(u) = netlist.net().node_unknown(*n) {
                    b_ac[u][0] += 1.0;
                }
            }
            _ => {
                return Err(CircuitError::Shape(
                    "noise input is not an independent source".into(),
                ))
            }
        }
        let temp = if config.temp_k.is_finite() && config.temp_k > 0.0 {
            config.temp_k
        } else {
            DEFAULT_TEMP_K
        };
        let (sources, program, inputs, source_partial_program, source_partials, templated_partials) =
            compile_sources(netlist, temp)?;

        // PSD buckets: white-only, standard 1/f, general 1/f^Ef. The order is
        // fixed so the tile kernel has three branch-free source ranges.
        let mut psd_order = Vec::with_capacity(sources.len());
        let mut psd_white_len = 0usize;
        for (i, src) in sources.iter().enumerate() {
            if src.flicker_zero {
                psd_order.push(i as u32);
                psd_white_len += 1;
            }
        }
        let mut psd_invf_len = 0usize;
        for (i, src) in sources.iter().enumerate() {
            if !src.flicker_zero && src.ef == 1.0 {
                psd_order.push(i as u32);
                psd_invf_len += 1;
            }
        }
        for (i, src) in sources.iter().enumerate() {
            if !src.flicker_zero && src.ef != 1.0 {
                psd_order.push(i as u32);
            }
        }
        let param_names = dc.param_names().to_vec();
        let (value_derivs, expr_partial_program, expr_partial_map) =
            compile_value_derivs(&dc, &template, netlist)?;
        // Equation-signature templating, exactly as the coupled DC→AC plan does
        // it: the inline Hessian carries one second-derivative tree per device
        // and overflows `zym_jit`'s 16-bit SSA space from ~16 devices, while the
        // templated path carries one tree per equation *shape*.
        // Same policy as the coupled DC→AC plan: keep the inline second-order
        // programme while it fits the 16-bit SSA space, because that is the
        // verified route for the parameter gradient, and fall back to the
        // templated one only above the device count where it cannot fit.
        const INLINE_HESS_MAX_DEVICES: usize = 24;
        let n_dev = netlist.devices().len();
        let hess = if crate::dc_ac_adjoint::template_instancing_enabled()
            && n_dev >= crate::dc_ac_adjoint::TEMPLATE_MIN_DEVICES
            && n_dev <= INLINE_HESS_MAX_DEVICES
        {
            match HessProgram::compile(netlist, &dc) {
                Ok(inline) => inline,
                Err(_) => {
                    let tpl = crate::dc_ac_adjoint::TemplatedHess::compile(netlist, &dc)?;
                    crate::dc_ac_adjoint::HessProgram::compile_with_templated(netlist, &dc, tpl)?
                }
            }
        } else if crate::dc_ac_adjoint::template_instancing_enabled()
            && n_dev > INLINE_HESS_MAX_DEVICES
        {
            let tpl = crate::dc_ac_adjoint::TemplatedHess::compile(netlist, &dc)?;
            crate::dc_ac_adjoint::HessProgram::compile_with_templated(netlist, &dc, tpl)?
        } else {
            HessProgram::compile(netlist, &dc)?
        };
        let mut stamps = Vec::new();
        let mut targets = Vec::new();
        let mut chains = vec![Chain::None; netlist.net().elements().len()];
        for (index, element) in netlist.net().elements().iter().enumerate() {
            if let Some((stamp, chain)) = unit_stamp(&plan, netlist.net(), element) {
                stamps.push(stamp);
                targets.push(NoiseTarget::Element(index as u32));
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
                    .ok_or_else(|| {
                        CircuitError::Shape("AC derivative element table is short".into())
                    })?;
                stamps.push(plan.element_stamp(element));
                targets.push(NoiseTarget::DevicePort {
                    device: d as u32,
                    port: j as u32,
                });
                port_index += 1;
            }
        }
        device_port_base.push(port_index);
        let mut charge_port_base = Vec::with_capacity(netlist.charges().len() + 1);
        let mut charge_index = 0u32;
        let extra: Vec<(usize, usize, usize)> = plan.extra_reactive_entries().collect();
        let mut extra_cursor = 0usize;
        for (q, charge) in netlist.charges().iter().enumerate() {
            charge_port_base.push(charge_index);
            for (j, &(cp, cn)) in charge.ports.iter().enumerate() {
                for &(row_node, row_flip) in &[(charge.out_p, false), (charge.out_n, true)] {
                    if netlist.net().node_unknown(row_node).is_none() {
                        continue;
                    }
                    for &(col_node, col_sign) in &[(cp, 1.0f64), (cn, -1.0f64)] {
                        if netlist.net().node_unknown(col_node).is_none() {
                            continue;
                        }
                        let (row, col, _) = *extra.get(extra_cursor).ok_or_else(|| {
                            CircuitError::Shape("AC extra reactive table is short".into())
                        })?;
                        let sign = if row_flip { -col_sign } else { col_sign };
                        stamps.push(plan.map_stamp(row, col, 0.0, 1.0));
                        targets.push(NoiseTarget::ChargeSlot {
                            charge: q as u32,
                            port: j as u32,
                            sign,
                        });
                        extra_cursor += 1;
                    }
                }
            }
            // One dense slot per `(charge, port)` pair: a terminal charge whose
            // reference node is GND contributes no stamp but still needs a
            // slot so the reverse pass can index `base + port` for every pair.
            charge_index += charge.ports.len() as u32;
        }
        charge_port_base.push(charge_index);

        // Mutual-inductance chain-rule entries (`dM/dk`, `dM/dL_a`, `dM/dL_b`).
        let mut mutual_entries = Vec::new();
        for (m, record) in netlist.net().mutual_inductances().iter().enumerate() {
            let branch_a = netlist
                .net()
                .inductor_branch(record.ind_a)
                .ok_or_else(|| CircuitError::Shape("mutual references a non-inductor".into()))?;
            let branch_b = netlist
                .net()
                .inductor_branch(record.ind_b)
                .ok_or_else(|| CircuitError::Shape("mutual references a non-inductor".into()))?;
            let ba = netlist.net().branch_unknown(branch_a);
            let bb = netlist.net().branch_unknown(branch_b);
            let coupling_deriv = elem_deriv(netlist, record.coupling)?;
            let la_deriv = elem_deriv(netlist, netlist.net().elements()[record.ind_a].value())?;
            let lb_deriv = elem_deriv(netlist, netlist.net().elements()[record.ind_b].value())?;
            for (which, deriv) in [(0u8, coupling_deriv), (1u8, la_deriv), (2u8, lb_deriv)] {
                let stamp = plan.map_stamp(ba, bb, 0.0, 1.0);
                mutual_entries.push(MutualEntry {
                    record: m as u32,
                    which,
                    row: stamp.row_a,
                    col: stamp.col_a,
                    deriv,
                });
                let stamp = plan.map_stamp(bb, ba, 0.0, 1.0);
                mutual_entries.push(MutualEntry {
                    record: m as u32,
                    which,
                    row: stamp.row_a,
                    col: stamp.col_a,
                    deriv,
                });
            }
        }
        Ok(Self {
            dc,
            template,
            plan,
            out_p: config.out_p,
            out_n: config.out_n,
            input_source,
            b_ac,
            sources,
            psd_order,
            psd_white_len,
            psd_invf_len,
            program,
            inputs,
            stamps,
            targets,
            chains,
            value_derivs,
            expr_partial_program,
            expr_partial_map,
            hess,
            device_port_base,
            charge_port_base,
            mutual_entries,
            source_partial_program,
            source_partials,
            templated_noise: templated_partials,
            n_params: param_names.len(),
            param_names,
            cache: Mutex::new(NoiseCache::default()),
        })
    }

    pub fn unknowns(&self) -> usize {
        self.dc.unknowns()
    }

    pub fn num_params(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn num_noise_sources(&self) -> usize {
        self.sources.len()
    }

    pub fn noise_source_names(&self) -> Vec<&str> {
        self.sources.iter().map(|s| s.name.as_str()).collect()
    }

    /// Index of the input source used for `inoise`.
    pub fn input_source(&self) -> usize {
        self.input_source
    }

    pub fn out_p(&self) -> NodeId {
        self.out_p
    }

    pub fn out_n(&self) -> NodeId {
        self.out_n
    }

    /// The compiled DC plan (for reuse by callers).
    pub fn dc_plan(&self) -> &NonlinearDcPlan {
        &self.dc
    }

    pub(crate) fn ac_template(&self) -> &NonlinearAcTemplate {
        &self.template
    }

    pub(crate) fn ac_plan(&self) -> &SparseAcPlan {
        &self.plan
    }

    /// Large single-corner sweeps: split the frequency range across the
    /// persistent pool, one contiguous chunk per task.
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_freq_split_into(
        &self,
        corners: &[f64],
        freqs: &[f64],
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_freq = freqs.len();
        let w = crate::ac_plan::noise_width(simd);
        let threads = zym_core::configured_num_threads().max(1);
        let target = n_freq.div_ceil(threads).max(w);
        let chunk = target.div_ceil(w) * w;
        let n_chunks = n_freq.div_ceil(chunk);
        // A split sweep writes each chunk's frequencies at local indices; the
        // paired-VJP cache cannot be filled from those partial sweeps.
        if let Ok(mut cache) = self.cache.lock() {
            cache.valid = false;
        }
        let on_ptr = SendPtr(out_onoise.as_mut_ptr());
        let in_ptr = SendPtr(out_inoise.as_mut_ptr());
        let gain_ptr = SendPtr(out_gain.as_mut_ptr());
        let fallbacks = AtomicUsize::new(0);
        let converged = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
        let this = self;
        zym_core::for_each(n_chunks, |chunk_index| {
            if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                return;
            }
            let start = chunk_index * chunk;
            let len = (n_freq - start).min(chunk);
            // SAFETY: every chunk owns a disjoint frequency range.
            let onoise = unsafe { std::slice::from_raw_parts_mut(on_ptr.offset(start), len) };
            let inoise = unsafe { std::slice::from_raw_parts_mut(in_ptr.offset(start), len) };
            let gain = unsafe { std::slice::from_raw_parts_mut(gain_ptr.offset(start), len) };
            match this.solve_noise_block_into(
                corners,
                0,
                1,
                &freqs[start..start + len],
                onoise,
                inoise,
                gain,
                &mut [],
                None,
                cfg,
                simd,
            ) {
                Ok(result) => {
                    fallbacks.fetch_add(result.fallback_cases, Ordering::Relaxed);
                    converged.fetch_add(result.converged, Ordering::Relaxed);
                    max_res_bits.fetch_max(result.max_residual.to_bits(), Ordering::Relaxed);
                }
                Err(error) => {
                    if let Ok(mut slot) = failure.lock() {
                        if slot.is_none() {
                            *slot = Some(error);
                        }
                    }
                }
            }
        });
        let failure = failure.into_inner().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = failure {
            return Err(error);
        }
        let converged = converged.load(Ordering::Relaxed).min(1);
        Ok(DcBatchResult {
            cases: 1,
            converged,
            failed: 1 - converged,
            fallback_cases: fallbacks.load(Ordering::Relaxed),
            blocks: n_chunks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: f64::from_bits(max_res_bits.load(Ordering::Relaxed)),
            avg_iterations: 0.0,
        })
    }

    /// One real DC bias-shift transpose solve from an already-aggregated
    /// `x_bar` (used by the large-sweep VJP frequency split).
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_bias_into(
        &self,
        params: &[f64],
        xbar: &[f64],
        out: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n = self.dc.unknowns();
        let n_params = self.n_params;
        let width = crate::dc_nonlinear::dc_adaptive_kernel(simd, 1)
            .width()
            .min(1);
        let (lu_len, inv_len, x_len, adj_len) = self.dc.captured_block_lens(width);
        NOISE_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            let need = |v: &mut Vec<f64>, n: usize| {
                if v.len() < n {
                    v.resize(n, 0.0);
                }
            };
            need(&mut scratch.x, n);
            need(&mut scratch.g_bias, n_params);
            need(&mut scratch.x_stride, x_len);
            need(&mut scratch.adj_stride, adj_len);
            scratch.lu.ensure(lu_len);
            scratch.inv.ensure(inv_len);
            if scratch.dc_iters.len() < 1 {
                scratch.dc_iters.resize(1, 0);
                scratch.dc_res.resize(1, 0.0);
                scratch.dc_conv.resize(1, false);
            }
            let fallbacks = self.dc.solve_block_capture_factor(
                params,
                1,
                1,
                &mut scratch.x[..n],
                &mut scratch.dc_iters[..1],
                &mut scratch.dc_res[..1],
                &mut scratch.dc_conv[..1],
                scratch.lu.as_mut_slice(),
                scratch.inv.as_mut_slice(),
                cfg,
            )?;
            self.dc.begin_bias_shift_into(
                params,
                1,
                1,
                &scratch.x[..n],
                &mut scratch.x_stride[..x_len],
                &mut scratch.adj_stride[..adj_len],
            )?;
            self.dc.apply_bias_shift_factored(
                params,
                1,
                1,
                scratch.lu.as_slice(),
                scratch.inv.as_slice(),
                &scratch.x_stride[..x_len],
                &scratch.adj_stride[..adj_len],
                &xbar[..n],
                &mut scratch.g_bias[..n_params],
            )?;
            out[..n_params].copy_from_slice(&scratch.g_bias[..n_params]);
            Ok(DcBatchResult {
                cases: 1,
                converged: usize::from(scratch.dc_conv[0]),
                failed: usize::from(!scratch.dc_conv[0]),
                fallback_cases: fallbacks,
                blocks: 1,
                iterations: Vec::new(),
                residuals: Vec::new(),
                converged_mask: Vec::new(),
                max_residual: if scratch.dc_res[0].is_finite() {
                    scratch.dc_res[0].abs()
                } else {
                    0.0
                },
                avg_iterations: 0.0,
            })
        })
    }

    /// Very large single-corner VJP sweeps: split frequencies across the pool,
    /// accumulate `x_bar` and direct gradients, then run one DC bias shift.
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_vjp_freq_split_into(
        &self,
        corners: &[f64],
        freqs: &[f64],
        onoise_cot: &[f64],
        inoise_cot: &[f64],
        gain_cot: Option<&[f64]>,
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_freq = freqs.len();
        let n = self.dc.unknowns();
        let n_params = self.n_params;
        let w = crate::ac_plan::noise_width(simd);
        let threads = zym_core::configured_num_threads().max(1);
        let target = n_freq.div_ceil(threads).max(w);
        let chunk = target.div_ceil(w) * w;
        let n_chunks = n_freq.div_ceil(chunk);
        let on_ptr = SendPtr(out_onoise.as_mut_ptr());
        let in_ptr = SendPtr(out_inoise.as_mut_ptr());
        let gain_ptr = SendPtr(out_gain.as_mut_ptr());
        let this = self;
        let parts: Vec<(Vec<f64>, Vec<f64>, DcBatchResult)> = zym_core::map(n_chunks, |ci| {
            let start = ci * chunk;
            let len = (n_freq - start).min(chunk);
            // SAFETY: every chunk owns a disjoint frequency range.
            let onoise = unsafe { std::slice::from_raw_parts_mut(on_ptr.offset(start), len) };
            let inoise = unsafe { std::slice::from_raw_parts_mut(in_ptr.offset(start), len) };
            let gain = unsafe { std::slice::from_raw_parts_mut(gain_ptr.offset(start), len) };
            let mut grads = vec![0.0; n_params];
            let mut xbar = vec![0.0; n];
            let result = this
                .solve_noise_vjp_block_into(
                    corners,
                    0,
                    false,
                    true,
                    Some(&mut xbar),
                    1,
                    &freqs[start..start + len],
                    &onoise_cot[start..start + len],
                    &inoise_cot[start..start + len],
                    gain_cot.map(|cot| &cot[start..start + len]),
                    onoise,
                    inoise,
                    gain,
                    &mut grads,
                    cfg,
                    simd,
                )
                .unwrap_or_else(|_| DcBatchResult::default());
            (grads, xbar, result)
        });
        let mut xbar = vec![0.0; n];
        out_grads[..n_params].fill(0.0);
        let mut converged = 0usize;
        let mut fallbacks = 0usize;
        let mut max_res = 0.0f64;
        for (grads, xb, result) in &parts {
            for p in 0..n_params {
                out_grads[p] += grads[p];
            }
            for i in 0..n {
                xbar[i] += xb[i];
            }
            converged = converged.max(result.converged);
            fallbacks += result.fallback_cases;
            max_res = max_res.max(result.max_residual);
        }
        let mut bias = vec![0.0; n_params];
        let bias_result = self.solve_noise_bias_into(corners, &xbar, &mut bias, cfg, simd)?;
        for p in 0..n_params {
            out_grads[p] += bias[p];
        }
        Ok(DcBatchResult {
            cases: 1,
            converged: converged.min(1),
            failed: 1 - converged.min(1),
            fallback_cases: fallbacks + bias_result.fallback_cases,
            blocks: n_chunks + 1,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: max_res.max(bias_result.max_residual),
            avg_iterations: 0.0,
        })
    }

    fn prepare_noise_cache(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        simd: SimdMode,
        n: usize,
    ) {
        let Ok(mut cache) = self.cache.lock() else {
            return;
        };
        let n_params = self.n_params;
        let same = cache.valid
            && cache.n_corners == n_corners
            && cache.simd == Some(simd)
            && cache.params.as_slice() == &corners[..n_corners * n_params]
            && cache.freqs.as_slice() == freqs;
        if !same {
            cache.params.clear();
            cache
                .params
                .extend_from_slice(&corners[..n_corners * n_params]);
            cache.freqs.clear();
            cache.freqs.extend_from_slice(freqs);
            cache.simd = Some(simd);
            cache.n_corners = n_corners;
            cache.entries.clear();
            cache
                .entries
                .resize_with(n_corners, NoiseCacheEntry::default);
            cache.valid = true;
        }
        let width = crate::ac_plan::noise_width(simd);
        let slots = self.plan.slot_count();
        let tiles = if width > 1 { freqs.len() / width } else { 0 };
        for entry in &mut cache.entries[..n_corners] {
            if entry.z.len() < n * freqs.len() {
                entry.z.resize(n * freqs.len(), [0.0, 0.0]);
            }
            if entry.onoise.len() < freqs.len() {
                entry.onoise.resize(freqs.len(), 0.0);
            }
            if width > 1 && n_corners == 1 {
                let flen = tiles * slots * width;
                let ilen = tiles * n * width;
                if entry.f_vals_re.len() < flen {
                    entry.f_vals_re.resize(flen, 0.0);
                    entry.f_vals_im.resize(flen, 0.0);
                    entry.f_inv_re.resize(ilen, 0.0);
                    entry.f_inv_im.resize(ilen, 0.0);
                }
            }
        }
    }

    /// `W_dc`-wide source-program evaluation: one SIMD batch for the block.
    fn fill_sources_block(
        &self,
        scratch: &mut NoiseScratch,
        params: &[f64],
        n: usize,
        real: usize,
        width: usize,
        simd: zym_core::SimdMode,
    ) -> Result<(), CircuitError> {
        let n_in = self.inputs.len();
        let n_out = self.sources.len() * 2;
        let mut vars = std::mem::take(&mut scratch.src_vars_block);
        let mut outs = std::mem::take(&mut scratch.src_out_block);
        let mut var_ptrs = std::mem::take(&mut scratch.src_var_ptrs);
        let mut out_ptrs = std::mem::take(&mut scratch.src_out_ptrs);
        let mut part_out = std::mem::take(&mut scratch.src_part_block);
        let mut part_ptrs = std::mem::take(&mut scratch.src_part_ptrs);
        if vars.len() < n_in * width {
            vars.resize(n_in * width, 0.0);
        }
        if outs.len() < n_out * width {
            outs.resize(n_out * width, 0.0);
        }
        for lane in 0..real {
            for (i, input) in self.inputs.iter().enumerate() {
                vars[i * width + lane] = match *input {
                    NoiseInput::Node(u) => scratch.x[lane * n + u as usize],
                    NoiseInput::Param(p) => params[lane * self.n_params + p as usize],
                };
            }
        }
        var_ptrs.clear();
        for i in 0..n_in {
            var_ptrs.push(unsafe { vars.as_ptr().add(i * width) });
        }
        out_ptrs.clear();
        for k in 0..n_out {
            out_ptrs.push(unsafe { outs.as_mut_ptr().add(k * width) });
        }
        zym_jit::eval_multi_real_ptrs_into(&self.program, &var_ptrs, &[], &out_ptrs, real)
            .map_err(CircuitError::Jit)?;
        for corner in 0..real {
            for k in 0..n_out {
                scratch.psd[corner * n_out + k] = outs[k * width + corner];
            }
        }
        if let Some(program) = &self.source_partial_program {
            let n_part = program.n_outputs();
            if part_out.len() < n_part * width {
                part_out.resize(n_part * width, 0.0);
            }
            part_ptrs.clear();
            for k in 0..n_part {
                part_ptrs.push(unsafe { part_out.as_mut_ptr().add(k * width) });
            }
            zym_jit::eval_multi_real_ptrs_into(program, &var_ptrs, &[], &part_ptrs, real)
                .map_err(CircuitError::Jit)?;
        }
        scratch.src_vars_block = vars;
        scratch.src_out_block = outs;
        scratch.src_var_ptrs = var_ptrs;
        scratch.src_out_ptrs = out_ptrs;
        scratch.src_part_block = part_out;
        scratch.src_part_ptrs = part_ptrs;

        // Templated PSD partials run per shape and write into their own flat
        // buffer, so the two paths never fight over output indices.
        if let Some(tpl) = &self.templated_noise {
            let mut tpl_out = std::mem::take(&mut scratch.tpl_part_block);
            let mut tpl_scratch = std::mem::take(&mut scratch.tpl_noise_scratch);
            let res = Self::eval_templated_noise_into(
                tpl,
                &self.dc.net(),
                params,
                self.n_params,
                n,
                real,
                width,
                simd,
                &scratch.x[..n * real],
                &mut tpl_scratch,
                &mut tpl_out,
            );
            scratch.tpl_noise_scratch = tpl_scratch;
            debug_assert!(tpl_out.len() >= width * tpl.n_outs);
            res?;
            scratch.tpl_part_block = tpl_out;
        }
        Ok(())
    }

    /// Evaluates every templated PSD partial and writes them case-major into
    /// `out` (`real * tpl.n_outs`).
    ///
    /// Two nested packings:
    /// * **outer** — corners, because a corner changes the DC bias and the card
    ///   values together;
    /// * **inner** — instances of one equation shape, so a single SIMD pass
    ///   serves `w` *flavor-diverse* transistors (different `VTO`, `W`, `DVT`,
    ///   mismatch) of the same signature. That is the single-corner instance
    ///   packing of §1.4: with one corner the lanes still carry eight different
    ///   devices, and the `n % W` remainder replays the last instance so no lane
    ///   reads uninitialised memory.
    #[allow(clippy::too_many_arguments)]
    fn eval_templated_noise_into(
        tpl: &TemplatedNoisePartials,
        unknowns: &crate::netlist::Netlist,
        params: &[f64],
        n_params: usize,
        n: usize,
        real: usize,
        stride: usize,
        simd: zym_core::SimdMode,
        dc: &[f64],
        scratch: &mut TplNoiseScratch,
        out: &mut Vec<f64>,
    ) -> Result<(), CircuitError> {
        use crate::device_template::ekv_slot;
        let n_in = 3 + ekv_slot::COUNT;
        // `stride` is the caller's block width, which can exceed `real` in the
        // tail block. Writing with `real` would leave the tail rows at the
        // wrong offsets and silently drop the last corners.
        if out.len() < stride * tpl.n_outs {
            out.resize(stride * tpl.n_outs, 0.0);
        }
        let kernel = crate::dc_nonlinear::dc_kernel(simd);
        let w = kernel.width().max(1);
        if scratch.vars.len() < n_in * w {
            scratch.vars.resize(n_in * w, 0.0);
        }
        scratch.var_ptrs.clear();
        for i in 0..n_in {
            scratch
                .var_ptrs
                .push(unsafe { scratch.vars.as_ptr().add(i * w) });
        }
        let mut result = Ok(());
        'corner: for corner in 0..real {
            let case = &dc[corner * n..(corner + 1) * n];
            let params_case = &params[corner * n_params..(corner + 1) * n_params];
            for (shape, program) in tpl.programs.iter().enumerate() {
                let n_out = program.output_count();
                if n_out == 0 {
                    continue;
                }
                let insts = &tpl.shape_instances[shape];
                if insts.is_empty() {
                    continue;
                }
                if scratch.outs.len() < n_out * w {
                    scratch.outs.resize(n_out * w, 0.0);
                }
                scratch.out_ptrs.clear();
                for k in 0..n_out {
                    scratch
                        .out_ptrs
                        .push(unsafe { scratch.outs.as_mut_ptr().add(k * w) });
                }
                for lane0 in (0..insts.len()).step_by(w) {
                    for lane in 0..w {
                        // Scalar tail: replay the last instance; its results are
                        // computed but never scattered.
                        let inst = *insts
                            .get(lane0 + lane)
                            .unwrap_or_else(|| insts.last().unwrap());
                        let ports = tpl.ports[inst as usize];
                        let v = |pair: [NodeId; 2]| -> f64 {
                            let at = |node: NodeId| match unknowns.node_unknown(node) {
                                Some(u) => case[u],
                                None => 0.0,
                            };
                            at(pair[0]) - at(pair[1])
                        };
                        scratch.vars[lane] = v(ports[0]);
                        scratch.vars[w + lane] = v(ports[1]);
                        scratch.vars[2 * w + lane] = v(ports[2]);
                        // Per-lane card values: every instance of the shape
                        // resolves its own bindings, which is what makes one
                        // compiled body serve the whole flavor set exactly.
                        let bindings = &tpl.slots[inst as usize];
                        for k in 0..ekv_slot::COUNT {
                            scratch.vars[(3 + k) * w + lane] = match bindings.get(k) {
                                Some(b) => b.resolve(params_case),
                                None => 0.0,
                            };
                        }
                    }
                    if let Err(e) =
                        program.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, w)
                    {
                        result = Err(e);
                        break 'corner;
                    }
                    for lane in 0..w {
                        let Some(&inst) = insts.get(lane0 + lane) else {
                            continue;
                        };
                        for row in &tpl.rows {
                            if row.shape != shape as u32 || row.inst != inst {
                                continue;
                            }
                            let src = row.local as usize * w + lane;
                            if src < scratch.outs.len() {
                                out[corner + row.out as usize * stride] = scratch.outs[src];
                            }
                        }
                    }
                }
            }
        }
        result
    }

    /// Lockstep forward `.noise` sweep.
    ///
    /// * `corners`: `[n_corners * n_params]`
    /// * `freqs`: `[n_freq]` in Hz
    /// * `out_onoise` / `out_inoise`: `[n_corners * n_freq]` PSD in `V^2/Hz`
    /// * `out_gain`: `[n_corners * n_freq]` `|H(f)|`
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_core_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_device_var: &mut [f64],
        weights: Option<&[f64]>,
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        let n_params = self.n_params;
        let n_freq = freqs.len();
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise corner buffer is too short".into(),
            ));
        }
        for (k, &f) in freqs.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "noise frequency {k} is not finite and positive"
                )));
            }
        }
        let len = n_corners * n_freq;
        if out_onoise.len() < len || out_inoise.len() < len || out_gain.len() < len {
            return Err(CircuitError::Shape(
                "noise output buffer is too short".into(),
            ));
        }
        let n_src = self.sources.len();
        if !out_device_var.is_empty() && out_device_var.len() < n_corners * n_src {
            return Err(CircuitError::Shape(
                "noise device variance buffer is too short".into(),
            ));
        }
        trace::CORNERS.fetch_add(n_corners as u64, Ordering::Relaxed);
        trace::FREQS.fetch_add(n_freq as u64, Ordering::Relaxed);
        self.prepare_noise_cache(corners, n_corners, freqs, simd, self.dc.unknowns());
        let w = crate::ac_plan::noise_width(simd);
        let w_dc = crate::dc_nonlinear::dc_adaptive_kernel(simd, n_corners).width();
        if n_corners == 1
            && out_device_var.is_empty()
            && weights.is_none()
            && n_freq.saturating_mul(self.dc.unknowns()) >= 100_000
            && n_freq > w
        {
            return self.solve_noise_freq_split_into(
                corners, freqs, out_onoise, out_inoise, out_gain, cfg, simd,
            );
        }
        let n_blocks = n_corners.div_ceil(w_dc);
        if n_blocks <= 1 {
            return self.solve_noise_block_into(
                corners,
                0,
                n_corners,
                freqs,
                out_onoise,
                out_inoise,
                out_gain,
                out_device_var,
                weights,
                cfg,
                simd,
            );
        }
        let on_ptr = SendPtr(out_onoise.as_mut_ptr());
        let in_ptr = SendPtr(out_inoise.as_mut_ptr());
        let gain_ptr = SendPtr(out_gain.as_mut_ptr());
        let dev_ptr = if out_device_var.is_empty() {
            None
        } else {
            Some(SendPtr(out_device_var.as_mut_ptr()))
        };
        let fallbacks = AtomicUsize::new(0);
        let converged = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
        let this = self;
        let trace = trace::enabled();
        let t_pool = trace::start(trace);
        zym_core::for_each(n_blocks, |block| {
            if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                return;
            }
            let corner0 = block * w_dc;
            let real = (n_corners - corner0).min(w_dc);
            let params = &corners[corner0 * n_params..(corner0 + real) * n_params];
            // SAFETY: every block owns a disjoint corner range of each output.
            let onoise = unsafe {
                std::slice::from_raw_parts_mut(on_ptr.offset(corner0 * n_freq), real * n_freq)
            };
            let inoise = unsafe {
                std::slice::from_raw_parts_mut(in_ptr.offset(corner0 * n_freq), real * n_freq)
            };
            let gain = unsafe {
                std::slice::from_raw_parts_mut(gain_ptr.offset(corner0 * n_freq), real * n_freq)
            };
            let device = match dev_ptr {
                Some(ptr) => unsafe {
                    std::slice::from_raw_parts_mut(ptr.offset(corner0 * n_src), real * n_src)
                },
                None => &mut [],
            };
            match this.solve_noise_block_into(
                params, corner0, real, freqs, onoise, inoise, gain, device, weights, cfg, simd,
            ) {
                Ok(result) => {
                    fallbacks.fetch_add(result.fallback_cases, Ordering::Relaxed);
                    converged.fetch_add(result.converged, Ordering::Relaxed);
                    max_res_bits.fetch_max(result.max_residual.to_bits(), Ordering::Relaxed);
                }
                Err(error) => {
                    if let Ok(mut slot) = failure.lock() {
                        if slot.is_none() {
                            *slot = Some(error);
                        }
                    }
                }
            }
        });
        trace::add(&trace::POOL, t_pool);
        let failure = failure.into_inner().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = failure {
            return Err(error);
        }
        let converged = converged.load(Ordering::Relaxed);
        if converged < n_corners {
            if let Ok(mut cache) = self.cache.lock() {
                cache.valid = false;
            }
        }
        Ok(DcBatchResult {
            cases: n_corners,
            converged,
            failed: n_corners - converged,
            fallback_cases: fallbacks.load(Ordering::Relaxed),
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: f64::from_bits(max_res_bits.load(Ordering::Relaxed)),
            avg_iterations: 0.0,
        })
    }

    /// One `W`-corner block of [`Self::solve_noise_core_into`].
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_block_into(
        &self,
        corners: &[f64],
        corner0: usize,
        n_corners: usize,
        freqs: &[f64],
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_device_var: &mut [f64],
        weights: Option<&[f64]>,
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        let n_params = self.n_params;
        let n_freq = freqs.len();
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise corner buffer is too short".into(),
            ));
        }
        for (k, &f) in freqs.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "noise frequency {k} is not finite and positive"
                )));
            }
        }
        let len = n_corners * n_freq;
        if out_onoise.len() < len || out_inoise.len() < len || out_gain.len() < len {
            return Err(CircuitError::Shape(
                "noise output buffer is too short".into(),
            ));
        }
        let n = self.dc.unknowns();
        let n_values = self.template.value_count();
        let n_src = self.sources.len();
        if !out_device_var.is_empty() {
            let need = n_corners * n_src;
            if out_device_var.len() < need {
                return Err(CircuitError::Shape(
                    "noise device variance buffer is too short".into(),
                ));
            }
            out_device_var[..need].fill(0.0);
        }
        let mut cfg = cfg.clone();
        cfg.rel_tol_v = cfg.rel_tol_v.min(1e-10);
        cfg.abs_tol_v = cfg.abs_tol_v.min(1e-13);
        cfg.abs_tol_i = cfg.abs_tol_i.min(1e-15);
        let cfg = &cfg;
        let trace = trace::enabled();
        NOISE_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            if scratch.x.len() < n_corners * n {
                scratch.x.resize(n_corners * n, 0.0);
            }
            if scratch.values.len() < n_values {
                scratch.values.resize(n_values, 0.0);
            }
            let n_dc_out = self.template.dc_output_count();
            if scratch.ac_outs.len() < n_dc_out {
                scratch.ac_outs.resize(n_dc_out, 0.0);
            }
            let n_expr = self.template.ac_expr_count();
            if scratch.ac_exprs.len() < n_expr {
                scratch.ac_exprs.resize(n_expr, 0.0);
            }
            let n_charge = self.template.charge_output_count();
            // Each block is sized independently: the thread-local scratch is
            // shared across plans, so a previous plan with a larger element
            // value count must not leave the charge / expression blocks short.
            if scratch.values_block.len() < n_values * n_corners {
                scratch.values_block.resize(n_values * n_corners, 0.0);
            }
            if scratch.ac_outs_block.len() < n_dc_out * n_corners {
                scratch.ac_outs_block.resize(n_dc_out * n_corners, 0.0);
            }
            if scratch.ac_exprs_block.len() < n_expr * n_corners {
                scratch.ac_exprs_block.resize(n_expr * n_corners, 0.0);
            }
            if scratch.charge_block.len() < n_charge * n_corners {
                scratch.charge_block.resize(n_charge * n_corners, 0.0);
            }
            let n_src_out = n_src * 2;
            if scratch.src_out.len() < n_src_out {
                scratch.src_out.resize(n_src_out, 0.0);
            }
            if scratch.psd.len() < n_corners * n_src_out {
                scratch.psd.resize(n_corners * n_src_out, 0.0);
            }
            if scratch.src_scratch.len() < self.program.scratch_len() {
                scratch.src_scratch.resize(self.program.scratch_len(), 0.0);
            }
            if scratch.dc_iters.len() < n_corners {
                scratch.dc_iters.resize(n_corners, 0);
                scratch.dc_res.resize(n_corners, 0.0);
                scratch.dc_conv.resize(n_corners, false);
            }
            if scratch.z.len() < n {
                scratch.z.resize(n, [0.0, 0.0]);
            }
            if scratch.save_z.len() < n_freq * n {
                scratch.save_z.resize(n_freq * n, [0.0, 0.0]);
                scratch.save_on.resize(n_freq, 0.0);
            }
            let width = crate::ac_plan::noise_width(simd);
            let dc_w = crate::dc_nonlinear::dc_adaptive_kernel(simd, n_corners).width();
            let slots = self.plan.slot_count();
            let tiles = if width > 1 { n_freq / width } else { 0 };
            if width > 1 && n_corners == 1 {
                let flen = tiles * slots * width;
                let ilen = tiles * n * width;
                if scratch.save_f_vals_re.len() < flen {
                    scratch.save_f_vals_re.resize(flen, 0.0);
                    scratch.save_f_vals_im.resize(flen, 0.0);
                    scratch.save_f_inv_re.resize(ilen, 0.0);
                    scratch.save_f_inv_im.resize(ilen, 0.0);
                }
            }
            if width > 1 {
                if scratch.tile_z_re.len() < width * n {
                    scratch.tile_z_re.resize(width * n, 0.0);
                    scratch.tile_z_im.resize(width * n, 0.0);
                }
                if scratch.tile_q_re.len() < width * (n + 1) {
                    scratch.tile_q_re.resize(width * (n + 1), 0.0);
                    scratch.tile_q_im.resize(width * (n + 1), 0.0);
                    scratch.zp_re.resize(width * (n + 1), 0.0);
                    scratch.zp_im.resize(width * (n + 1), 0.0);
                }
                if scratch.sd2_lane.len() < width * n_src {
                    scratch.sd2_lane.resize(width * n_src, 0.0);
                    scratch.sinvf_lane.resize(width * n_src, 0.0);
                }
                if scratch.psd_src.len() < n_src {
                    scratch.psd_src.resize(
                        n_src,
                        crate::ac_simd::NoisePsdSource {
                            index: 0,
                            pos: 0,
                            neg: 0,
                            white: 0.0,
                            flicker: 0.0,
                        },
                    );
                }
                let n_general = n_src - self.psd_white_len - self.psd_invf_len;
                if scratch.psd_gen_invf.len() < width * n_general {
                    scratch.psd_gen_invf.resize(width * n_general, 0.0);
                }
            }
            if scratch.zr.len() < n * 8 {
                scratch.zr.resize(n * 8, 0.0);
                scratch.zi.resize(n * 8, 0.0);
            }
            let t = trace::start(trace);
            let result = self.dc.solve_batch_into_with_status(
                corners,
                n_corners,
                None,
                &mut scratch.x[..n_corners * n],
                &mut scratch.dc_iters[..n_corners],
                &mut scratch.dc_res[..n_corners],
                &mut scratch.dc_conv[..n_corners],
                cfg,
                simd,
            )?;
            trace::add(&trace::DC, t);
            self.fill_sources_block(scratch, corners, n, n_corners, dc_w, simd)?;
            self.template.linearize_values_block_into(
                &scratch.x[..n_corners * n],
                corners,
                n_corners,
                simd,
                &mut scratch.values_block,
                &mut scratch.ac_outs_block,
                &mut scratch.ac_exprs_block,
                &mut scratch.charge_block,
            )?;
            for corner in 0..n_corners {
                let values = &mut scratch.values_block[corner * n_values..(corner + 1) * n_values];
                if width > 1 {
                    let psd_base = corner * n_src * 2;
                    for (dst, &si) in self.psd_order.iter().enumerate() {
                        let src = &self.sources[si as usize];
                        scratch.psd_src[dst] = crate::ac_simd::NoisePsdSource {
                            index: si,
                            pos: src.p_unk.map_or(n as u32, |u| u),
                            neg: src.n_unk.map_or(n as u32, |u| u),
                            white: scratch.psd[psd_base + si as usize * 2],
                            flicker: scratch.psd[psd_base + si as usize * 2 + 1],
                        };
                    }
                }
                self.plan
                    .stamp_into(Some(values), None, &mut scratch.ac)
                    .map_err(|e| CircuitError::Shape(e.to_string()))?;
                let w = width;
                let mut freq_start = 0usize;
                while freq_start < n_freq {
                    let cols = (n_freq - freq_start).min(w);
                    let mut tile_omega = [0.0f64; 8];
                    for lane in 0..cols {
                        tile_omega[lane] = std::f64::consts::TAU * freqs[freq_start + lane];
                    }
                    self.plan
                        .noise_tile_from_stamps(
                            &tile_omega[..cols],
                            &mut scratch.zr,
                            &mut scratch.zi,
                            n,
                            &mut scratch.ac,
                            simd,
                        )
                        .map_err(|e| CircuitError::Shape(e.to_string()))?;
                    if width > 1 && n_corners == 1 && cols == width {
                        let flen = slots * width;
                        let ilen = n * width;
                        let foff = (freq_start / width) * flen;
                        let ioff = (freq_start / width) * ilen;
                        let (vr, vi, ir, ii) = scratch.ac.simd_factor_slices();
                        scratch.save_f_vals_re[foff..foff + flen].copy_from_slice(&vr[..flen]);
                        scratch.save_f_vals_im[foff..foff + flen].copy_from_slice(&vi[..flen]);
                        scratch.save_f_inv_re[ioff..ioff + ilen].copy_from_slice(&ir[..ilen]);
                        scratch.save_f_inv_im[ioff..ioff + ilen].copy_from_slice(&ii[..ilen]);
                    }
                    if width > 1 && cols == width {
                        let t = trace::start(trace);
                        let k0 = freq_start;
                        let idx = corner * n_freq + k0;
                        let pad = n * cols;
                        scratch.zp_re[pad..pad + cols].fill(0.0);
                        scratch.zp_im[pad..pad + cols].fill(0.0);
                        for p in 0..n {
                            let dst = p * cols;
                            for lane in 0..cols {
                                let src = lane * n + p;
                                scratch.zp_re[dst + lane] = scratch.zr[src];
                                scratch.zp_im[dst + lane] = scratch.zi[src];
                            }
                        }
                        let mut inv_f_lane = [0.0f64; 8];
                        for lane in 0..cols {
                            inv_f_lane[lane] = 1.0 / freqs[k0 + lane];
                        }
                        let gen_start = self.psd_white_len + self.psd_invf_len;
                        for (g, &si) in self.psd_order[gen_start..].iter().enumerate() {
                            let ef = self.sources[si as usize].ef;
                            for lane in 0..cols {
                                scratch.psd_gen_invf[g * cols + lane] = freqs[k0 + lane].powf(-ef);
                            }
                        }
                        let mut h_re = [0.0f64; 8];
                        let mut h_im = [0.0f64; 8];
                        let mut onoise = [0.0f64; 8];
                        let mut dev_w = [0.0f64; 8];
                        let device = !out_device_var.is_empty();
                        if device {
                            for lane in 0..cols {
                                dev_w[lane] = weights.map_or(1.0, |w| w[k0 + lane]);
                            }
                        }
                        crate::ac_simd::noise_psd_block(
                            crate::ac_plan::resolve_mode(simd),
                            &scratch.psd_src[..n_src],
                            self.psd_white_len,
                            self.psd_invf_len,
                            &scratch.zp_re,
                            &scratch.zp_im,
                            &self.b_ac,
                            &inv_f_lane[..cols],
                            &scratch.psd_gen_invf,
                            &mut scratch.tile_q_re,
                            &mut scratch.tile_q_im,
                            &mut h_re,
                            &mut h_im,
                            &mut onoise,
                            &mut scratch.sd2_lane,
                            &mut scratch.sinvf_lane,
                            if device { &dev_w[..cols] } else { &[] },
                            if device {
                                &mut out_device_var[corner * n_src..(corner + 1) * n_src]
                            } else {
                                &mut []
                            },
                            &[],
                            &[],
                            &[],
                            &mut [],
                            &mut [],
                            &mut [],
                            &mut [],
                        );
                        crate::ac_simd::noise_output_block(
                            crate::ac_plan::resolve_mode(simd),
                            &onoise,
                            &h_re,
                            &h_im,
                            &mut out_onoise[idx..idx + cols],
                            &mut out_inoise[idx..idx + cols],
                            &mut out_gain[idx..idx + cols],
                        );
                        for lane in 0..cols {
                            let k = k0 + lane;
                            let off = lane * n;
                            for i in 0..n {
                                scratch.save_z[k * n + i] =
                                    [scratch.zr[off + i], scratch.zi[off + i]];
                            }
                            scratch.save_on[k] = onoise[lane];
                        }
                        trace::add(&trace::PSD, t);
                    } else {
                        for lane in 0..cols {
                            let k = freq_start + lane;
                            let f = freqs[k];
                            let zoff = lane * n;
                            let t = trace::start(trace);
                            for i in 0..n {
                                scratch.z[i] = [scratch.zr[zoff + i], scratch.zi[zoff + i]];
                            }
                            let mut h = [0.0, 0.0];
                            for i in 0..n {
                                let z = scratch.z[i];
                                let b = self.b_ac[i];
                                h[0] += z[0] * b[0] - z[1] * b[1];
                                h[1] += z[0] * b[1] + z[1] * b[0];
                            }
                            let mut onoise = 0.0;
                            let base = corner * n_src * 2;
                            let inv_f = 1.0 / f;
                            for (s, src) in self.sources.iter().enumerate() {
                                let zp = src.p_unk.map_or([0.0, 0.0], |u| scratch.z[u as usize]);
                                let zn = src.n_unk.map_or([0.0, 0.0], |u| scratch.z[u as usize]);
                                let dr = zp[0] - zn[0];
                                let di = zp[1] - zn[1];
                                let weight = dr * dr + di * di;
                                let white = scratch.psd[base + s * 2];
                                let flicker = scratch.psd[base + s * 2 + 1];
                                let fterm = if flicker == 0.0 {
                                    0.0
                                } else if src.ef == 1.0 {
                                    flicker * inv_f
                                } else {
                                    flicker * f.powf(-src.ef)
                                };
                                let psd = white + fterm;
                                onoise += weight * psd;
                                if !out_device_var.is_empty() {
                                    let wgt = weights.map_or(1.0, |w| w[k]);
                                    out_device_var[corner * n_src + s] += wgt * weight * psd;
                                }
                            }
                            let h2 = h[0] * h[0] + h[1] * h[1];
                            let idx = corner * n_freq + k;
                            out_onoise[idx] = onoise;
                            out_inoise[idx] = if h2 > 0.0 { onoise / h2 } else { 0.0 };
                            out_gain[idx] = h2.sqrt();
                            for i in 0..n {
                                scratch.save_z[k * n + i] = scratch.z[i];
                            }
                            scratch.save_on[k] = onoise;
                            trace::add(&trace::PSD, t);
                        }
                    }
                    freq_start += cols;
                }
                if let Ok(mut cache) = self.cache.lock() {
                    let slot = corner0 + corner;
                    if cache.valid && scratch.dc_conv[corner] && slot < cache.entries.len() {
                        let entry = &mut cache.entries[slot];
                        if entry.z.len() >= n * n_freq {
                            entry.z[..n * n_freq].copy_from_slice(&scratch.save_z[..n * n_freq]);
                            entry.onoise[..n_freq].copy_from_slice(&scratch.save_on[..n_freq]);
                        }
                        if width > 1 && n_corners == 1 {
                            let flen = tiles * slots * width;
                            let ilen = tiles * n * width;
                            if entry.f_vals_re.len() >= flen {
                                entry.f_vals_re[..flen]
                                    .copy_from_slice(&scratch.save_f_vals_re[..flen]);
                                entry.f_vals_im[..flen]
                                    .copy_from_slice(&scratch.save_f_vals_im[..flen]);
                                entry.f_inv_re[..ilen]
                                    .copy_from_slice(&scratch.save_f_inv_re[..ilen]);
                                entry.f_inv_im[..ilen]
                                    .copy_from_slice(&scratch.save_f_inv_im[..ilen]);
                            }
                        }
                    }
                }
            }
            let converged = scratch.dc_conv[..n_corners]
                .iter()
                .filter(|&&ok| ok)
                .count();
            let max_res = scratch.dc_res[..n_corners].iter().fold(0.0f64, |m, &r| {
                if r.is_finite() {
                    m.max(r.abs())
                } else {
                    m
                }
            });
            Ok(DcBatchResult {
                cases: n_corners,
                converged,
                failed: n_corners - converged,
                fallback_cases: result,
                blocks: 1,
                iterations: Vec::new(),
                residuals: Vec::new(),
                converged_mask: Vec::new(),
                max_residual: max_res,
                avg_iterations: 0.0,
            })
        })
    }

    /// Lockstep forward `.noise` sweep.
    ///
    /// * `corners`: `[n_corners * n_params]`
    /// * `freqs`: `[n_freq]` in Hz
    /// * `out_onoise` / `out_inoise`: `[n_corners * n_freq]` PSD in `V^2/Hz`
    /// * `out_gain`: `[n_corners * n_freq]` `|H(f)|`
    #[allow(clippy::too_many_arguments)]
    pub fn solve_noise_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        trace::reset();
        let result = self.solve_noise_core_into(
            corners,
            n_corners,
            freqs,
            out_onoise,
            out_inoise,
            out_gain,
            &mut [],
            None,
            cfg,
            simd,
        );
        if trace::enabled() {
            trace::report("forward");
        }
        result
    }

    /// Allocating [`Self::solve_noise_into`] wrapper returning
    /// `(onoise, inoise, gain)` in `[corner * n_freq + k]` order.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_noise(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, DcBatchResult), CircuitError> {
        let len = n_corners * freqs.len();
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut gain = vec![0.0; len];
        let result = self.solve_noise_into(
            corners,
            n_corners,
            freqs,
            &mut onoise,
            &mut inoise,
            &mut gain,
            cfg,
            simd,
        )?;
        Ok((onoise, inoise, gain, result))
    }

    /// Evaluates spot noise at `spot_freq_hz` plus per-source output-referred PSD shares
    /// reusing [`Self::solve_noise_core_into`] with zero extra LU factorizations.
    pub(crate) fn solve_spot_noise_shares(
        &self,
        params: &[f64],
        spot_freq_hz: f64,
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<SpotNoiseSnapshot, CircuitError> {
        let mut onoise = [0.0f64; 1];
        let mut inoise = [0.0f64; 1];
        let mut gain = [0.0f64; 1];
        let n_src = self.sources.len();
        let mut device_psd = vec![0.0f64; n_src];
        let freqs = [spot_freq_hz];
        let weights = [1.0f64];
        self.solve_noise_core_into(
            params,
            1,
            &freqs,
            &mut onoise,
            &mut inoise,
            &mut gain,
            &mut device_psd,
            Some(&weights),
            cfg,
            simd,
        )?;
        Ok(SpotNoiseSnapshot {
            onoise_psd: onoise[0],
            inoise_psd: inoise[0],
            device_psd,
            sources: self
                .sources
                .iter()
                .map(|s| SourceMeta {
                    p_unk: s.p_unk,
                    n_unk: s.n_unk,
                })
                .collect(),
        })
    }

    /// Zero-re-solve spot noise + source PSD snapshot starting from an already-solved
    /// DC vector `dc_x` and already-linearized AC element values `lin_values`.
    pub(crate) fn solve_spot_noise_shares_at(
        &self,
        dc_x: &[f64],
        lin_values: &[f64],
        params: &[f64],
        spot_freq_hz: f64,
    ) -> Result<(SpotNoiseSnapshot, Vec<SourcePsdInfo>), CircuitError> {
        let n = self.dc.unknowns();
        if dc_x.len() != n {
            return Err(CircuitError::Shape(
                "spot noise dc_x length mismatch".into(),
            ));
        }
        if lin_values.len() < self.template.value_count() {
            return Err(CircuitError::Shape(
                "spot noise lin_values length mismatch".into(),
            ));
        }
        if params.len() < self.n_params {
            return Err(CircuitError::Shape(
                "spot noise params length mismatch".into(),
            ));
        }
        if !spot_freq_hz.is_finite() || spot_freq_hz <= 0.0 {
            return Err(CircuitError::Shape("spot frequency must be > 0 Hz".into()));
        }
        let n_in = self.inputs.len();
        let n_src = self.sources.len();
        let n_out = n_src * 2;
        NOISE_SCRATCH.with(
            |cell| -> Result<(SpotNoiseSnapshot, Vec<SourcePsdInfo>), CircuitError> {
                let scratch = &mut *cell.borrow_mut();
                if scratch.src_vars.len() < n_in {
                    scratch.src_vars.resize(n_in, 0.0);
                }
                if scratch.src_out.len() < n_out {
                    scratch.src_out.resize(n_out, 0.0);
                }
                if scratch.src_scratch.len() < self.program.scratch_len() {
                    scratch.src_scratch.resize(self.program.scratch_len(), 0.0);
                }
                if scratch.zr.len() < n {
                    scratch.zr.resize(n, 0.0);
                }
                if scratch.zi.len() < n {
                    scratch.zi.resize(n, 0.0);
                }
                for (i, input) in self.inputs.iter().enumerate() {
                    scratch.src_vars[i] = match *input {
                        NoiseInput::Node(u) => dc_x[u as usize],
                        NoiseInput::Param(p) => params[p as usize],
                    };
                }
                self.program
                    .eval_scalar(
                        &scratch.src_vars[..n_in],
                        &mut scratch.src_out[..n_out],
                        &mut scratch.src_scratch,
                    )
                    .map_err(CircuitError::Jit)?;

                let n_vals = self.template.value_count();
                self.plan
                    .stamp_into(Some(&lin_values[..n_vals]), None, &mut scratch.ac)
                    .map_err(|e| CircuitError::Shape(e.to_string()))?;
                let omega = [std::f64::consts::TAU * spot_freq_hz];
                self.plan
                    .noise_tile_from_stamps(
                        &omega,
                        &mut scratch.zr,
                        &mut scratch.zi,
                        n,
                        &mut scratch.ac,
                        SimdMode::Off,
                    )
                    .map_err(|e| CircuitError::Shape(e.to_string()))?;

                let mut h = [0.0f64, 0.0f64];
                for i in 0..n {
                    let zr = scratch.zr[i];
                    let zi = scratch.zi[i];
                    let b = self.b_ac[i];
                    h[0] += zr * b[0] - zi * b[1];
                    h[1] += zr * b[1] + zi * b[0];
                }
                let gain2 = h[0] * h[0] + h[1] * h[1];
                let inv_f = 1.0 / spot_freq_hz;
                let mut onoise_psd = 0.0f64;
                let mut device_psd = Vec::with_capacity(n_src);
                let mut psd_infos = Vec::with_capacity(n_src);
                let mut metas = Vec::with_capacity(n_src);
                for (s, src) in self.sources.iter().enumerate() {
                    let zr_p = src.p_unk.map_or(0.0, |u| scratch.zr[u as usize]);
                    let zi_p = src.p_unk.map_or(0.0, |u| scratch.zi[u as usize]);
                    let zr_n = src.n_unk.map_or(0.0, |u| scratch.zr[u as usize]);
                    let zi_n = src.n_unk.map_or(0.0, |u| scratch.zi[u as usize]);
                    let dr = zr_p - zr_n;
                    let di = zi_p - zi_n;
                    let weight = dr * dr + di * di;
                    let white = scratch.src_out[s * 2];
                    let flicker = scratch.src_out[s * 2 + 1];
                    let fterm = if flicker == 0.0 {
                        0.0
                    } else if src.ef == 1.0 {
                        flicker * inv_f
                    } else {
                        flicker * spot_freq_hz.powf(-src.ef)
                    };
                    let dev_on = weight * (white + fterm);
                    onoise_psd += dev_on;
                    device_psd.push(dev_on);
                    metas.push(SourceMeta {
                        p_unk: src.p_unk,
                        n_unk: src.n_unk,
                    });
                    psd_infos.push(SourcePsdInfo {
                        name: src.name.clone(),
                        p_unk: src.p_unk,
                        n_unk: src.n_unk,
                        device: src.device,
                        white_psd: white,
                        flicker_coeff: flicker,
                        ef: src.ef,
                        flicker_zero: src.flicker_zero,
                    });
                }
                let inoise_psd = if gain2 > 0.0 { onoise_psd / gain2 } else { 0.0 };
                Ok((
                    SpotNoiseSnapshot {
                        onoise_psd,
                        inoise_psd,
                        device_psd,
                        sources: metas,
                    },
                    psd_infos,
                ))
            },
        )
    }

    /// Evaluates every noise source's `(white_psd, flicker_coeff)` at a known DC
    /// operating point `dc_x` and `params` without re-solving DC.
    pub(crate) fn eval_source_psds_at(
        &self,
        dc_x: &[f64],
        params: &[f64],
    ) -> Result<Vec<SourcePsdInfo>, CircuitError> {
        let n = self.dc.unknowns();
        if dc_x.len() != n {
            return Err(CircuitError::Shape(
                "noise source PSD dc_x length mismatch".into(),
            ));
        }
        if params.len() < self.n_params {
            return Err(CircuitError::Shape(
                "noise source PSD params length mismatch".into(),
            ));
        }
        let n_in = self.inputs.len();
        let n_src = self.sources.len();
        let n_out = n_src * 2;
        NOISE_SCRATCH.with(|cell| -> Result<Vec<SourcePsdInfo>, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            if scratch.src_vars.len() < n_in {
                scratch.src_vars.resize(n_in, 0.0);
            }
            if scratch.src_out.len() < n_out {
                scratch.src_out.resize(n_out, 0.0);
            }
            if scratch.src_scratch.len() < self.program.scratch_len() {
                scratch.src_scratch.resize(self.program.scratch_len(), 0.0);
            }
            for (i, input) in self.inputs.iter().enumerate() {
                scratch.src_vars[i] = match *input {
                    NoiseInput::Node(u) => dc_x[u as usize],
                    NoiseInput::Param(p) => params[p as usize],
                };
            }
            self.program
                .eval_scalar(
                    &scratch.src_vars[..n_in],
                    &mut scratch.src_out[..n_out],
                    &mut scratch.src_scratch,
                )
                .map_err(CircuitError::Jit)?;
            let mut out = Vec::with_capacity(n_src);
            for (s, src) in self.sources.iter().enumerate() {
                out.push(SourcePsdInfo {
                    name: src.name.clone(),
                    p_unk: src.p_unk,
                    n_unk: src.n_unk,
                    device: src.device,
                    white_psd: scratch.src_out[s * 2],
                    flicker_coeff: scratch.src_out[s * 2 + 1],
                    ef: src.ef,
                    flicker_zero: src.flicker_zero,
                });
            }
            Ok(out)
        })
    }
}

/// Lightweight per-source metadata exported for symbolic approximation screening.
#[derive(Clone, Debug)]
pub(crate) struct SourceMeta {
    pub p_unk: Option<u32>,
    pub n_unk: Option<u32>,
}

/// Spot-frequency noise snapshot with per-source output PSD contributions.
#[derive(Clone, Debug)]
pub(crate) struct SpotNoiseSnapshot {
    pub onoise_psd: f64,
    pub inoise_psd: f64,
    pub device_psd: Vec<f64>,
    pub sources: Vec<SourceMeta>,
}

/// Evaluated per-source white and flicker PSD coefficients at `(dc_x, params)`.
#[derive(Clone, Debug)]
pub(crate) struct SourcePsdInfo {
    pub name: String,
    pub p_unk: Option<u32>,
    pub n_unk: Option<u32>,
    pub device: Option<usize>,
    pub white_psd: f64,
    pub flicker_coeff: f64,
    pub ef: f64,
    pub flicker_zero: bool,
}

fn compile_sources(
    netlist: &NonlinearNetlist,
    temp_k: f64,
) -> Result<
    (
        Vec<CompiledSource>,
        zym_jit::FlatProgram,
        Vec<NoiseInput>,
        Option<zym_jit::FlatProgram>,
        Vec<SourcePartial>,
        Option<TemplatedNoisePartials>,
    ),
    CircuitError,
> {
    let arena = netlist.arena();
    let kt = BOLTZMANN * temp_k;
    let mut outputs: Vec<ExprId> = Vec::new();
    let mut sources: Vec<CompiledSource> = Vec::new();
    let noiseless: HashSet<usize> = netlist.noiseless_elements().iter().copied().collect();

    // Resistor thermal noise `4kT/R` at (p, n).
    for (index, element) in netlist.net().elements().iter().enumerate() {
        let Element::Resistor { val, .. } = element else {
            continue;
        };
        if noiseless.contains(&index) {
            continue;
        }
        let white = match *val {
            ElemValue::Numeric(r) if r.is_finite() && r > 0.0 => constant(arena, 4.0 * kt / r),
            ElemValue::Rational(n, d) if n > 0 && d > 0 => {
                constant(arena, 4.0 * kt * d as f64 / n as f64)
            }
            _ => {
                let r = value_expr(arena, *val);
                let inv = arena.pow(
                    zym_core::RegionKind::Base,
                    r,
                    arena.int(zym_core::RegionKind::Base, -1),
                );
                arena.mul(
                    zym_core::RegionKind::Base,
                    &[constant(arena, 4.0 * kt), inv],
                )
            }
        };
        let out_p = netlist
            .net()
            .node_unknown(element_nodes(element).0)
            .map(|u| u as u32);
        let out_n = netlist
            .net()
            .node_unknown(element_nodes(element).1)
            .map(|u| u as u32);
        outputs.push(white);
        outputs.push(ExprId::ZERO);
        sources.push(CompiledSource {
            p_unk: out_p,
            n_unk: out_n,
            device: None,
            ef: 1.0,
            flicker_zero: true,
            name: format!("r{index}"),
        });
    }

    // Explicit device / user sources.
    for spec in netlist.noise_sources() {
        let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(spec.ports.len());
        for (j, &(cp, cn)) in spec.ports.iter().enumerate() {
            let expr = if cp == cn {
                ExprId::ZERO
            } else {
                netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
            };
            pairs.push((netlist.port_symbol(j), expr));
        }
        let white = simplify_fast(arena, subs(arena, spec.white, &pairs));
        let flicker = simplify_fast(arena, subs(arena, spec.flicker, &pairs));
        outputs.push(white);
        outputs.push(flicker);
        sources.push(CompiledSource {
            p_unk: netlist.net().node_unknown(spec.out_p).map(|u| u as u32),
            n_unk: netlist.net().node_unknown(spec.out_n).map(|u| u as u32),
            device: spec.device,
            ef: spec.ef,
            flicker_zero: flicker == ExprId::ZERO,
            name: spec.name.clone(),
        });
    }

    // Input layout: every free symbol, nodes first in first-use order.
    let mut input_symbols: Vec<SymbolId> = Vec::new();
    let mut inputs: Vec<NoiseInput> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    let param_index: HashMap<u32, u32> = netlist
        .param_symbols()
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0, i as u32))
        .collect();
    for out in &outputs {
        for sym in free_symbols(arena, *out) {
            if !seen.insert(sym.0) {
                continue;
            }
            let name = arena.symbols.name(sym);
            if let Some(node) = name
                .strip_prefix("__zym_dc_v")
                .and_then(|s| s.parse::<u32>().ok())
            {
                if let Some(u) = netlist.net().node_unknown(NodeId(node)) {
                    input_symbols.push(sym);
                    inputs.push(NoiseInput::Node(u as u32));
                }
                continue;
            }
            let index = param_index.get(&sym.0).copied().ok_or_else(|| {
                CircuitError::Shape(format!(
                    "noise source references unregistered parameter '{name}'"
                ))
            })?;
            input_symbols.push(sym);
            inputs.push(NoiseInput::Param(index));
        }
    }
    let program =
        zym_jit::compile_multi(arena, &outputs, &input_symbols, &[]).map_err(CircuitError::Jit)?;
    if program.n_inputs != inputs.len() || program.n_outputs() != outputs.len() {
        return Err(CircuitError::Shape(
            "noise source programme input/output mismatch".into(),
        ));
    }
    // Parameter/state partials of every white/flicker expression, fused into
    // one programme over the same input layout.
    let mut partial_outputs: Vec<ExprId> = Vec::new();
    let mut source_partials: Vec<SourcePartial> = Vec::new();
    let mut sym_input: HashMap<u32, u32> = HashMap::new();
    for (i, sym) in input_symbols.iter().enumerate() {
        sym_input.insert(sym.0, i as u32);
    }
    // Templated PSD partials: one slot-symbolic body per equation shape, so the
    // differentiated tree appears O(#shapes) times instead of
    // O(#devices * #params). Devices it covers are skipped below.
    // `sources` is not `netlist.noise_sources()`: every thermal resistor is
    // pushed first, so a spec index is offset by the resistor count. Build the
    // device -> plan-source map from the pushed vector itself.
    let mut source_of_device: Vec<Option<u32>> = vec![None; netlist.devices().len()];
    for (index, source) in sources.iter().enumerate() {
        if let Some(dev) = source.device {
            if let Some(slot) = source_of_device.get_mut(dev) {
                *slot = Some(index as u32);
            }
        }
    }
    let templated_partials =
        if crate::dc_ac_adjoint::template_instancing_enabled() && !source_of_device.is_empty() {
            crate::device_template::build_templated_noise_partials(netlist, &source_of_device)
        } else {
            None
        };
    let mut templated_devices: Vec<bool> = vec![false; netlist.devices().len()];
    if let Some(t) = &templated_partials {
        for row in &t.rows {
            if let Some(slot) = templated_devices.get_mut(row.inst as usize) {
                *slot = true;
            }
        }
    }
    if std::env::var("ZYM_NZT").is_ok() {
        eprintln!(
            "[nzt] templated={:?} rows={:?}",
            templated_devices,
            templated_partials.as_ref().map(|t| t.rows.len())
        );
    }

    for (s, source) in sources.iter().enumerate() {
        // Skip EKV channel sources: the templated programme owns them.
        if templated_partials.is_some() && source.device.map(|d| templated_devices[d]) == Some(true)
        {
            continue;
        }
        for (kind, expr) in [(0u8, outputs[s * 2]), (1u8, outputs[s * 2 + 1])] {
            if expr == ExprId::ZERO {
                continue;
            }
            for sym in free_symbols(arena, expr) {
                let raw = zym_rules::diff(arena, expr, sym);
                if raw == ExprId::ZERO {
                    continue;
                }
                let deriv = simplify_fast(arena, raw);
                if deriv == ExprId::ZERO {
                    continue;
                }
                let Some(&input) = sym_input.get(&sym.0) else {
                    continue;
                };
                source_partials.push(SourcePartial {
                    source: s as u32,
                    kind,
                    input,
                    out: partial_outputs.len() as u32,
                });
                partial_outputs.push(deriv);
            }
        }
    }
    let source_partial_program = if partial_outputs.is_empty() {
        None
    } else {
        let program = zym_jit::compile_multi(arena, &partial_outputs, &input_symbols, &[])
            .map_err(CircuitError::Jit)?;
        if program.n_inputs != inputs.len() || program.n_outputs() != partial_outputs.len() {
            return Err(CircuitError::Shape(
                "noise source partial programme input/output mismatch".into(),
            ));
        }
        Some(program)
    };
    Ok((
        sources,
        program,
        inputs,
        source_partial_program,
        source_partials,
        templated_partials,
    ))
}

#[inline]
fn csub(a: Complex64, b: Complex64) -> Complex64 {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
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

fn add_control(dc: &NonlinearDcPlan, x_bar: &mut [f64], cp: NodeId, cn: NodeId, value: f64) {
    if let Some(u) = dc.net().node_unknown(cp) {
        x_bar[u] += value;
    }
    if let Some(u) = dc.net().node_unknown(cn) {
        x_bar[u] -= value;
    }
}

fn elem_deriv(netlist: &NonlinearNetlist, value: ElemValue) -> Result<ValueDeriv, CircuitError> {
    Ok(match value {
        ElemValue::Numeric(_) | ElemValue::Rational(_, _) => ValueDeriv::Static,
        ElemValue::Sym(sym) => {
            let index = netlist
                .param_symbols()
                .iter()
                .position(|s| s.0 == sym.0)
                .ok_or_else(|| CircuitError::NonNumericValue)?;
            ValueDeriv::Param(index as u32)
        }
        ElemValue::Expr(_) => {
            return Err(CircuitError::Unsupported(
                "expression-valued mutual inductance gradients".into(),
            ))
        }
    })
}

fn constant(arena: &zym_core::Arena, value: f64) -> ExprId {
    use zym_core::RegionKind;
    if let Some((n, d)) = crate::netlist::rationalize_f64(value) {
        let approx = n as f64 / d as f64;
        if n.abs() <= i64::MAX as i128
            && d <= i64::MAX as i128
            && (approx - value).abs() <= value.abs().max(1e-300) * 1e-15
        {
            return arena.rat(RegionKind::Base, n as i64, d as i64);
        }
    }
    arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, value.to_bits()),
        &[],
    )
}

fn element_nodes(element: &Element) -> (NodeId, NodeId) {
    match element {
        Element::Resistor { p, n, .. }
        | Element::Conductance { p, n, .. }
        | Element::Capacitor { p, n, .. }
        | Element::Inductor { p, n, .. }
        | Element::Vsrc { p, n, .. }
        | Element::Isrc { p, n, .. } => (*p, *n),
        _ => (GND, GND),
    }
}

impl NoisePlan {
    /// Exact total-derivative VJP of a real loss over the `.noise` outputs.
    ///
    /// * `onoise_cot` / `inoise_cot`: `[n_corners * n_freq]` `dL/dS_out` and
    ///   `dL/dS_in` (`V^-2 Hz^-1`).
    /// * `gain_cot`: optional `[n_corners * n_freq]` `dL/d|H|`.
    /// * `out_grads`: `[n_corners * n_params]`.
    ///
    /// The per-frequency cost is one transpose solve plus one forward solve
    /// against the already-factored complex matrix; the bias shift is one real
    /// DC transpose solve per corner. Zero heap allocation after warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_noise_vjp_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        onoise_cot: &[f64],
        inoise_cot: &[f64],
        gain_cot: Option<&[f64]>,
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        trace::reset();
        let result = self.solve_noise_vjp_core_into(
            corners, n_corners, freqs, onoise_cot, inoise_cot, gain_cot, out_onoise, out_inoise,
            out_gain, out_grads, cfg, simd,
        );
        if trace::enabled() {
            trace::report("vjp");
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_noise_vjp_core_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        onoise_cot: &[f64],
        inoise_cot: &[f64],
        gain_cot: Option<&[f64]>,
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        let n_params = self.n_params;
        let n_freq = freqs.len();
        let len = n_corners * n_freq;
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise corner buffer is too short".into(),
            ));
        }
        if onoise_cot.len() < len || inoise_cot.len() < len {
            return Err(CircuitError::Shape(
                "noise cotangent buffer is too short".into(),
            ));
        }
        if let Some(cot) = gain_cot {
            if cot.len() < len {
                return Err(CircuitError::Shape(
                    "noise gain cotangent buffer is too short".into(),
                ));
            }
        }
        if out_onoise.len() < len || out_inoise.len() < len || out_gain.len() < len {
            return Err(CircuitError::Shape(
                "noise output buffer is too short".into(),
            ));
        }
        if out_grads.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise gradient buffer is too short".into(),
            ));
        }
        for (k, &f) in freqs.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "noise frequency {k} is not finite and positive"
                )));
            }
        }
        trace::CORNERS.fetch_add(n_corners as u64, Ordering::Relaxed);
        trace::FREQS.fetch_add(n_freq as u64, Ordering::Relaxed);
        let cache_hit = self
            .cache
            .lock()
            .map(|cache| {
                cache.valid
                    && cache.n_corners == n_corners
                    && cache.simd == Some(simd)
                    && cache.params.as_slice() == &corners[..n_corners * n_params]
                    && cache.freqs.as_slice() == freqs
                    && cache.entries.len() >= n_corners
                    && cache.entries[..n_corners]
                        .iter()
                        .all(|entry| entry.z.len() >= n_freq * self.dc.unknowns())
            })
            .unwrap_or(false);
        let w = crate::ac_plan::noise_width(simd);
        if n_corners == 1 && n_freq.saturating_mul(self.dc.unknowns()) >= 100_000 && n_freq > w {
            return self.solve_noise_vjp_freq_split_into(
                corners, freqs, onoise_cot, inoise_cot, gain_cot, out_onoise, out_inoise, out_gain,
                out_grads, cfg, simd,
            );
        }
        let w_dc = crate::dc_nonlinear::dc_adaptive_kernel(simd, n_corners).width();
        let n_blocks = n_corners.div_ceil(w_dc);
        if n_blocks <= 1 {
            return self.solve_noise_vjp_block_into(
                corners, 0, cache_hit, false, None, n_corners, freqs, onoise_cot, inoise_cot,
                gain_cot, out_onoise, out_inoise, out_gain, out_grads, cfg, simd,
            );
        }
        let on_ptr = SendPtr(out_onoise.as_mut_ptr());
        let in_ptr = SendPtr(out_inoise.as_mut_ptr());
        let gain_ptr = SendPtr(out_gain.as_mut_ptr());
        let grad_ptr = SendPtr(out_grads.as_mut_ptr());
        let fallbacks = AtomicUsize::new(0);
        let converged = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let failure: Mutex<Option<CircuitError>> = Mutex::new(None);
        let this = self;
        let trace = trace::enabled();
        let t_pool = trace::start(trace);
        zym_core::for_each(n_blocks, |block| {
            if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                return;
            }
            let corner0 = block * w_dc;
            let real = (n_corners - corner0).min(w_dc);
            let params = &corners[corner0 * n_params..(corner0 + real) * n_params];
            let cot_off = corner0 * n_freq;
            let cot_len = real * n_freq;
            // SAFETY: every block owns a disjoint corner range of each output.
            let onoise = unsafe { std::slice::from_raw_parts_mut(on_ptr.offset(cot_off), cot_len) };
            let inoise = unsafe { std::slice::from_raw_parts_mut(in_ptr.offset(cot_off), cot_len) };
            let gain = unsafe { std::slice::from_raw_parts_mut(gain_ptr.offset(cot_off), cot_len) };
            let grads = unsafe {
                std::slice::from_raw_parts_mut(grad_ptr.offset(corner0 * n_params), real * n_params)
            };
            match this.solve_noise_vjp_block_into(
                params,
                corner0,
                cache_hit,
                false,
                None,
                real,
                freqs,
                &onoise_cot[cot_off..cot_off + cot_len],
                &inoise_cot[cot_off..cot_off + cot_len],
                gain_cot.map(|cot| &cot[cot_off..cot_off + cot_len]),
                onoise,
                inoise,
                gain,
                grads,
                cfg,
                simd,
            ) {
                Ok(result) => {
                    fallbacks.fetch_add(result.fallback_cases, Ordering::Relaxed);
                    converged.fetch_add(result.converged, Ordering::Relaxed);
                    max_res_bits.fetch_max(result.max_residual.to_bits(), Ordering::Relaxed);
                }
                Err(error) => {
                    if let Ok(mut slot) = failure.lock() {
                        if slot.is_none() {
                            *slot = Some(error);
                        }
                    }
                }
            }
        });
        trace::add(&trace::POOL, t_pool);
        let failure = failure.into_inner().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = failure {
            return Err(error);
        }
        let converged = converged.load(Ordering::Relaxed);
        Ok(DcBatchResult {
            cases: n_corners,
            converged,
            failed: n_corners - converged,
            fallback_cases: fallbacks.load(Ordering::Relaxed),
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: f64::from_bits(max_res_bits.load(Ordering::Relaxed)),
            avg_iterations: 0.0,
        })
    }

    /// One `W`-corner block of [`Self::solve_noise_vjp_core_into`].
    #[allow(clippy::too_many_arguments)]
    fn solve_noise_vjp_block_into(
        &self,
        corners: &[f64],
        corner0: usize,
        cache_hit: bool,
        direct_only: bool,
        mut out_xbar: Option<&mut [f64]>,
        n_corners: usize,
        freqs: &[f64],
        onoise_cot: &[f64],
        inoise_cot: &[f64],
        gain_cot: Option<&[f64]>,
        out_onoise: &mut [f64],
        out_inoise: &mut [f64],
        out_gain: &mut [f64],
        out_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        if n_corners == 0 {
            return Ok(DcBatchResult::default());
        }
        let n_params = self.n_params;
        let n_freq = freqs.len();
        let len = n_corners * n_freq;
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise corner buffer is too short".into(),
            ));
        }
        if onoise_cot.len() < len || inoise_cot.len() < len {
            return Err(CircuitError::Shape(
                "noise cotangent buffer is too short".into(),
            ));
        }
        if let Some(cot) = gain_cot {
            if cot.len() < len {
                return Err(CircuitError::Shape(
                    "noise gain cotangent buffer is too short".into(),
                ));
            }
        }
        if out_onoise.len() < len || out_inoise.len() < len || out_gain.len() < len {
            return Err(CircuitError::Shape(
                "noise output buffer is too short".into(),
            ));
        }
        if out_grads.len() < n_corners * n_params {
            return Err(CircuitError::Shape(
                "noise gradient buffer is too short".into(),
            ));
        }
        for (k, &f) in freqs.iter().enumerate() {
            if !(f.is_finite() && f > 0.0) {
                return Err(CircuitError::Shape(format!(
                    "noise frequency {k} is not finite and positive"
                )));
            }
        }
        let n = self.dc.unknowns();
        let n_values = self.template.value_count();
        let n_src = self.sources.len();
        let mut cfg = cfg.clone();
        cfg.rel_tol_v = cfg.rel_tol_v.min(1e-10);
        cfg.abs_tol_v = cfg.abs_tol_v.min(1e-13);
        cfg.abs_tol_i = cfg.abs_tol_i.min(1e-15);
        let cfg = &cfg;
        let trace = trace::enabled();
        let n_lin = self.value_derivs.len();
        let n_dev = self.device_port_base.last().copied().unwrap_or(0) as usize;
        let n_chg = self.charge_port_base.last().copied().unwrap_or(0) as usize;
        let hess_kernel = crate::dc_nonlinear::dc_adaptive_kernel(simd, n_corners);
        let hess_w = hess_kernel.width();
        let hess_len = self.hess.len() * hess_w;
        let width = crate::ac_plan::noise_width(simd);
        let width_dc = crate::dc_nonlinear::dc_adaptive_kernel(simd, n_corners).width();
        let (lu_len, inv_len, x_len, adj_len) = self.dc.captured_block_lens(width_dc);
        NOISE_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            let need = |v: &mut Vec<f64>, n: usize| {
                if v.len() < n {
                    v.resize(n, 0.0);
                }
            };
            need(&mut scratch.x, width * n);
            need(&mut scratch.ac_outs, self.template.dc_output_count());
            need(&mut scratch.ac_exprs, self.template.ac_expr_count());
            need(&mut scratch.src_out, n_src * 2);
            need(&mut scratch.psd, width * n_src * 2);
            need(&mut scratch.src_scratch, self.program.scratch_len());
            need(&mut scratch.src_vars, self.inputs.len());
            need(&mut scratch.hess, hess_len);
            let n_dc_out = self.template.dc_output_count();
            let n_expr = self.template.ac_expr_count();
            let n_charge = self.template.charge_output_count();
            // Each block is sized independently: the thread-local scratch is
            // shared across plans, so a previous plan with a larger element
            // value count must not leave the charge / expression blocks short.
            if scratch.values_block.len() < n_values * n_corners {
                scratch.values_block.resize(n_values * n_corners, 0.0);
            }
            if scratch.ac_outs_block.len() < n_dc_out * n_corners {
                scratch.ac_outs_block.resize(n_dc_out * n_corners, 0.0);
            }
            if scratch.ac_exprs_block.len() < n_expr * n_corners {
                scratch.ac_exprs_block.resize(n_expr * n_corners, 0.0);
            }
            if scratch.charge_block.len() < n_charge * n_corners {
                scratch.charge_block.resize(n_charge * n_corners, 0.0);
            }
            need(&mut scratch.w_lin, n_lin);
            need(&mut scratch.w_g, n_dev);
            need(&mut scratch.w_c, n_chg);
            need(&mut scratch.w_white, n_src);
            need(&mut scratch.w_flicker, n_src);
            need(&mut scratch.src_d2, n_src);
            need(&mut scratch.src_inv_fpow, n_src);
            // The AC tile width and the DC block width can differ (an explicit
            // `Avx512` request keeps 8 DC lanes even for one corner, while the
            // AC tile may be cut short), so size the shared buffers for the
            // larger of the two.
            let lane_w = width.max(width_dc);
            need(&mut scratch.x_bar, lane_w * n);
            need(&mut scratch.g_direct, n_params);
            need(&mut scratch.g_bias, lane_w * n_params);
            scratch.lu.ensure(lu_len);
            scratch.inv.ensure(inv_len);
            need(&mut scratch.x_stride, x_len);
            need(&mut scratch.adj_stride, adj_len);
            if scratch.z.len() < n {
                scratch.z.resize(n, [0.0, 0.0]);
            }
            if scratch.q.len() < n {
                scratch.q.resize(n, [0.0, 0.0]);
                scratch.v.resize(n, [0.0, 0.0]);
            }
            if scratch.z_perm.len() < n + 1 {
                scratch.z_perm.resize(n + 1, [0.0, 0.0]);
                scratch.v_perm.resize(n + 1, [0.0, 0.0]);
            }
            scratch.z_perm[n] = [0.0, 0.0];
            scratch.v_perm[n] = [0.0, 0.0];
            if width > 1 {
                need(&mut scratch.tile_z_re, width * n);
                need(&mut scratch.tile_z_im, width * n);
                need(&mut scratch.tile_q_re, width * (n + 1));
                need(&mut scratch.tile_q_im, width * (n + 1));
                need(&mut scratch.tile_w_re, width * n);
                need(&mut scratch.tile_w_im, width * n);
                need(&mut scratch.zp_re, width * (n + 1));
                need(&mut scratch.zp_im, width * (n + 1));
                need(&mut scratch.vp_re, width * (n + 1));
                need(&mut scratch.vp_im, width * (n + 1));
                need(&mut scratch.w_stamp, self.stamps.len());
                need(&mut scratch.sd2_lane, width * n_src);
                need(&mut scratch.sinvf_lane, width * n_src);
            }
            if scratch.psd_src.len() < n_src {
                scratch.psd_src.resize(
                    n_src,
                    crate::ac_simd::NoisePsdSource {
                        index: 0,
                        pos: 0,
                        neg: 0,
                        white: 0.0,
                        flicker: 0.0,
                    },
                );
            }
            let n_general = n_src - self.psd_white_len - self.psd_invf_len;
            need(&mut scratch.psd_gen_invf, width * n_general);
            if scratch.cache_z.len() < n_freq * n {
                scratch.cache_z.resize(n_freq * n, [0.0, 0.0]);
                scratch.cache_on.resize(n_freq, 0.0);
            }
            let slots = self.plan.slot_count();
            let tiles = if width > 1 { n_freq / width } else { 0 };
            if width > 1 && n_corners == 1 {
                let flen = tiles * slots * width;
                let ilen = tiles * n * width;
                if scratch.cache_f_vals_re.len() < flen {
                    scratch.cache_f_vals_re.resize(flen, 0.0);
                    scratch.cache_f_vals_im.resize(flen, 0.0);
                    scratch.cache_f_inv_re.resize(ilen, 0.0);
                    scratch.cache_f_inv_im.resize(ilen, 0.0);
                }
            }
            // `src_part_scratch` is shared by the noise-source and
            // element-expression partial programmes. Either may be absent (all
            // EKV sources templated, or no symbolic element values), so size it
            // from the largest present one.
            let src_part_scratch_len = self
                .source_partial_program
                .as_ref()
                .map(|p| p.scratch_len())
                .unwrap_or(0)
                .max(
                    self.expr_partial_program
                        .as_ref()
                        .map(|p| p.program().scratch_len())
                        .unwrap_or(0),
                );
            if src_part_scratch_len > 0 {
                need(&mut scratch.src_part_scratch, src_part_scratch_len);
            }
            let n_expr_partials = self.expr_partial_map.len();
            need(&mut scratch.expr_out, n_expr_partials);
            if scratch.dc_iters.len() < width_dc {
                scratch.dc_iters.resize(width_dc, 0);
                scratch.dc_res.resize(width_dc, 0.0);
                scratch.dc_conv.resize(width_dc, false);
            }
            let mut fallback_total = 0usize;
            let mut converged_total = 0usize;
            let mut max_res = 0.0f64;
            let block_params = &corners[..n_corners * n_params];
            let t = trace::start(trace);
            fallback_total += self.dc.solve_block_capture_factor(
                block_params,
                n_corners,
                width_dc,
                &mut scratch.x[..n_corners * n],
                &mut scratch.dc_iters[..n_corners],
                &mut scratch.dc_res[..n_corners],
                &mut scratch.dc_conv[..n_corners],
                scratch.lu.as_mut_slice(),
                scratch.inv.as_mut_slice(),
                cfg,
            )?;
            trace::add(&trace::DC, t);
            for lane in 0..n_corners {
                if scratch.dc_conv[lane] {
                    converged_total += 1;
                }
                if scratch.dc_res[lane].is_finite() {
                    max_res = max_res.max(scratch.dc_res[lane].abs());
                }
            }
            self.hess.eval_block(
                &scratch.x[..n_corners * n],
                block_params,
                n_corners,
                n_params,
                hess_kernel,
                &mut scratch.hess[..hess_len],
            )?;
            self.fill_sources_block(scratch, block_params, n, n_corners, width_dc, simd)?;
            self.template.linearize_values_block_into(
                &scratch.x[..n_corners * n],
                block_params,
                n_corners,
                simd,
                &mut scratch.values_block,
                &mut scratch.ac_outs_block,
                &mut scratch.ac_exprs_block,
                &mut scratch.charge_block,
            )?;
            for corner in 0..n_corners {
                let params = &corners[corner * n_params..(corner + 1) * n_params];
                if cache_hit {
                    if let Ok(cache) = self.cache.lock() {
                        if let Some(entry) = cache.entries.get(corner0 + corner) {
                            if entry.z.len() >= n * n_freq {
                                scratch.cache_z[..n * n_freq]
                                    .copy_from_slice(&entry.z[..n * n_freq]);
                                scratch.cache_on[..n_freq].copy_from_slice(&entry.onoise[..n_freq]);
                            }
                            if width > 1 && n_corners == 1 {
                                let flen = tiles * slots * width;
                                let ilen = tiles * n * width;
                                if entry.f_vals_re.len() >= flen {
                                    scratch.cache_f_vals_re[..flen]
                                        .copy_from_slice(&entry.f_vals_re[..flen]);
                                    scratch.cache_f_vals_im[..flen]
                                        .copy_from_slice(&entry.f_vals_im[..flen]);
                                    scratch.cache_f_inv_re[..ilen]
                                        .copy_from_slice(&entry.f_inv_re[..ilen]);
                                    scratch.cache_f_inv_im[..ilen]
                                        .copy_from_slice(&entry.f_inv_im[..ilen]);
                                }
                            }
                        }
                    }
                }
                let values = &scratch.values_block[corner * n_values..(corner + 1) * n_values];
                let partials = &scratch.src_part_block;
                let psd_base = corner * n_src * 2;
                for (dst, &si) in self.psd_order.iter().enumerate() {
                    let src = &self.sources[si as usize];
                    scratch.psd_src[dst] = crate::ac_simd::NoisePsdSource {
                        index: si,
                        pos: src.p_unk.map_or(n as u32, |u| u),
                        neg: src.n_unk.map_or(n as u32, |u| u),
                        white: scratch.psd[psd_base + si as usize * 2],
                        flicker: scratch.psd[psd_base + si as usize * 2 + 1],
                    };
                }
                scratch.w_lin[..n_lin].fill(0.0);
                scratch.w_g[..n_dev].fill(0.0);
                scratch.w_c[..n_chg].fill(0.0);
                scratch.w_white[..n_src].fill(0.0);
                scratch.w_flicker[..n_src].fill(0.0);
                scratch.x_bar[corner * n..(corner + 1) * n].fill(0.0);
                scratch.g_direct[..n_params].fill(0.0);
                self.plan
                    .stamp_into(Some(values), None, &mut scratch.ac)
                    .map_err(|e| CircuitError::Shape(e.to_string()))?;
                let n_elem = self.template.ac_netlist().elements().len();
                let mut start = 0usize;
                while start < n_freq {
                    let cols = (n_freq - start).min(width);
                    let full = width > 1 && cols == width;
                    let mut tile_omega = [0.0f64; 8];
                    for lane in 0..cols {
                        tile_omega[lane] = std::f64::consts::TAU * freqs[start + lane];
                    }
                    if full {
                        if cache_hit {
                            if n_corners == 1 {
                                let flen = slots * width;
                                let ilen = n * width;
                                let foff = (start / width) * flen;
                                let ioff = (start / width) * ilen;
                                scratch.ac.set_simd_factors(
                                    &scratch.cache_f_vals_re[foff..foff + flen],
                                    &scratch.cache_f_vals_im[foff..foff + flen],
                                    &scratch.cache_f_inv_re[ioff..ioff + ilen],
                                    &scratch.cache_f_inv_im[ioff..ioff + ilen],
                                );
                            } else {
                                self.plan
                                    .noise_factor_tile_from_stamps(
                                        &tile_omega[..cols],
                                        &mut scratch.ac,
                                        simd,
                                    )
                                    .map_err(|e| CircuitError::Shape(e.to_string()))?;
                            }
                            for lane in 0..cols {
                                let k = start + lane;
                                for i in 0..n {
                                    let z = scratch.cache_z[k * n + i];
                                    scratch.tile_z_re[lane * n + i] = z[0];
                                    scratch.tile_z_im[lane * n + i] = z[1];
                                }
                            }
                        } else {
                            self.plan
                                .noise_vjp_tile_from_stamps(
                                    &tile_omega[..cols],
                                    None,
                                    &mut scratch.tile_z_re,
                                    &mut scratch.tile_z_im,
                                    None,
                                    None,
                                    n,
                                    &mut scratch.ac,
                                    simd,
                                )
                                .map_err(|e| CircuitError::Shape(e.to_string()))?;
                        }
                    }
                    // Pass 1: probe responses, output PSDs and the forward
                    // right-hand sides.
                    if full {
                        let t_psd = trace::start(trace);
                        let pad = n * cols;
                        scratch.zp_re[pad..pad + cols].fill(0.0);
                        scratch.zp_im[pad..pad + cols].fill(0.0);
                        for p in 0..n {
                            let dst = p * cols;
                            for lane in 0..cols {
                                let src = lane * n + p;
                                scratch.zp_re[dst + lane] = scratch.tile_z_re[src];
                                scratch.zp_im[dst + lane] = scratch.tile_z_im[src];
                            }
                        }
                        let mut h_re = [0.0f64; 8];
                        let mut h_im = [0.0f64; 8];
                        let mut onoise = [0.0f64; 8];
                        scratch.tile_q_re[..(n + 1) * cols].fill(0.0);
                        scratch.tile_q_im[..(n + 1) * cols].fill(0.0);
                        let mut inv_f_lane = [0.0f64; 8];
                        for lane in 0..cols {
                            inv_f_lane[lane] = 1.0 / freqs[start + lane];
                        }
                        let gen_start = self.psd_white_len + self.psd_invf_len;
                        for (g, &si) in self.psd_order[gen_start..].iter().enumerate() {
                            let ef = self.sources[si as usize].ef;
                            for lane in 0..cols {
                                scratch.psd_gen_invf[g * cols + lane] =
                                    freqs[start + lane].powf(-ef);
                            }
                        }
                        let mut stilde = [0.0f64; 8];
                        let mut cc = [0.0f64; 8];
                        let mut gain_lane = [0.0f64; 8];
                        // Cotangents are corner-major (`[corner * n_freq + k]`);
                        // this block received a slice starting at its first
                        // corner, so the corner offset is still required. Read
                        // without it, every corner consumed corner 0's
                        // cotangents -- invisible with a uniform cotangent,
                        // wrong for any per-corner weighting.
                        let cot_base = corner * n_freq + start;
                        if let Some(cot) = gain_cot {
                            for lane in 0..cols {
                                gain_lane[lane] = cot[cot_base + lane];
                            }
                        }
                        crate::ac_simd::noise_psd_block(
                            crate::ac_plan::resolve_mode(simd),
                            &scratch.psd_src[..n_src],
                            self.psd_white_len,
                            self.psd_invf_len,
                            &scratch.zp_re,
                            &scratch.zp_im,
                            &self.b_ac,
                            &inv_f_lane[..cols],
                            &scratch.psd_gen_invf,
                            &mut scratch.tile_q_re,
                            &mut scratch.tile_q_im,
                            &mut h_re,
                            &mut h_im,
                            &mut onoise,
                            &mut scratch.sd2_lane,
                            &mut scratch.sinvf_lane,
                            &[],
                            &mut [],
                            &onoise_cot[cot_base..cot_base + cols],
                            &inoise_cot[cot_base..cot_base + cols],
                            &gain_lane[..cols],
                            &mut stilde,
                            &mut cc,
                            &mut scratch.w_white[..n_src],
                            &mut scratch.w_flicker[..n_src],
                        );
                        let idx0 = corner * n_freq + start;
                        crate::ac_simd::noise_output_block(
                            crate::ac_plan::resolve_mode(simd),
                            &onoise,
                            &h_re,
                            &h_im,
                            &mut out_onoise[idx0..idx0 + cols],
                            &mut out_inoise[idx0..idx0 + cols],
                            &mut out_gain[idx0..idx0 + cols],
                        );
                        let mut hr = [0.0f64; 8];
                        let mut hi = [0.0f64; 8];
                        for lane in 0..cols {
                            hr[lane] = h_re[lane];
                            hi[lane] = -h_im[lane];
                        }
                        for i in 0..n {
                            let b = self.b_ac[i];
                            let row = i * cols;
                            for lane in 0..cols {
                                let qr = scratch.tile_q_re[row + lane] * stilde[lane];
                                let qi = scratch.tile_q_im[row + lane] * stilde[lane];
                                let scale = cc[lane];
                                scratch.tile_q_re[row + lane] =
                                    qr - scale * (hr[lane] * b[0] - hi[lane] * b[1]);
                                scratch.tile_q_im[row + lane] =
                                    qi - scale * (hr[lane] * b[1] + hi[lane] * b[0]);
                            }
                        }
                        trace::add(&trace::PSD, t_psd);
                    } else {
                        for lane in 0..cols {
                            let k = start + lane;
                            let f = freqs[k];
                            let omega = std::f64::consts::TAU * f;
                            self.plan
                                .factor_values_at(Some(values), [0.0, omega], &mut scratch.ac, k)
                                .map_err(|e| CircuitError::Shape(e.to_string()))?;
                            self.plan
                                .transpose_output_at(&mut scratch.ac, &mut scratch.z[..n]);
                            let t_psd = trace::start(trace);
                            let mut h = [0.0, 0.0];
                            for i in 0..n {
                                let z = scratch.z[i];
                                let b = self.b_ac[i];
                                h[0] += z[0] * b[0] - z[1] * b[1];
                                h[1] += z[0] * b[1] + z[1] * b[0];
                            }
                            let h2 = h[0] * h[0] + h[1] * h[1];
                            let mut onoise = 0.0;
                            let base = corner * n_src * 2;
                            let inv_f = 1.0 / f;
                            scratch.q[..n].fill([0.0, 0.0]);
                            for (s, src) in self.sources.iter().enumerate() {
                                let zp = src.p_unk.map_or([0.0, 0.0], |u| scratch.z[u as usize]);
                                let zn = src.n_unk.map_or([0.0, 0.0], |u| scratch.z[u as usize]);
                                let dr = zp[0] - zn[0];
                                let di = zp[1] - zn[1];
                                let d2 = dr * dr + di * di;
                                let white = scratch.psd[base + s * 2];
                                let flicker = scratch.psd[base + s * 2 + 1];
                                let (psd, inv_fpow) = if src.ef == 1.0 {
                                    (white + flicker * inv_f, inv_f)
                                } else {
                                    let fpow = f.powf(src.ef);
                                    (white + flicker / fpow, 1.0 / fpow)
                                };
                                onoise += d2 * psd;
                                scratch.src_d2[s] = d2;
                                scratch.src_inv_fpow[s] = inv_fpow;
                                let qv = [psd * dr, -psd * di];
                                if let Some(u) = src.p_unk {
                                    scratch.q[u as usize][0] += qv[0];
                                    scratch.q[u as usize][1] += qv[1];
                                }
                                if let Some(u) = src.n_unk {
                                    scratch.q[u as usize][0] -= qv[0];
                                    scratch.q[u as usize][1] -= qv[1];
                                }
                            }
                            let idx = corner * n_freq + k;
                            out_onoise[idx] = onoise;
                            out_inoise[idx] = if h2 > 0.0 { onoise / h2 } else { 0.0 };
                            let h_abs = h2.sqrt();
                            out_gain[idx] = h_abs;
                            let bar_on = onoise_cot[idx];
                            let bar_in = inoise_cot[idx];
                            let bar_gain = gain_cot.map_or(0.0, |c| c[idx]);
                            let inv_h2 = if h2 > 1e-280 { 1.0 / h2 } else { 0.0 };
                            let inv_h = if h2 > 1e-280 { h_abs.recip() } else { 0.0 };
                            let s_tilde = bar_on + bar_in * inv_h2;
                            let c = bar_in * onoise * inv_h2 * inv_h2 - 0.5 * bar_gain * inv_h;
                            for q in scratch.q[..n].iter_mut() {
                                q[0] *= s_tilde;
                                q[1] *= s_tilde;
                            }
                            for (s, _) in self.sources.iter().enumerate() {
                                let d_on = scratch.src_d2[s];
                                scratch.w_white[s] += s_tilde * d_on;
                                scratch.w_flicker[s] += s_tilde * d_on * scratch.src_inv_fpow[s];
                            }
                            let scale = c;
                            let hr = h[0];
                            let hi = -h[1];
                            for i in 0..n {
                                let b = self.b_ac[i];
                                scratch.q[i] = [
                                    scratch.q[i][0] - scale * (hr * b[0] - hi * b[1]),
                                    scratch.q[i][1] - scale * (hr * b[1] + hi * b[0]),
                                ];
                            }
                            trace::add(&trace::PSD, t_psd);
                            let t = trace::start(trace);
                            self.plan.solve_rhs_full_at(
                                &mut scratch.ac,
                                &scratch.q[..n],
                                &mut scratch.v[..n],
                            );
                            trace::add(&trace::FORWARD, t);
                            // Keep this lane's probe and forward response: the
                            // shared `scratch.z`/`scratch.v` are overwritten by
                            // the next lane, and Pass 2 needs them per lane.
                            // Reusing the survivors silently paired every lane
                            // with the *last* lane's (z, v). A single-lane tile
                            // needs no staging (`width == 1` keeps one lane).
                            if width > 1 {
                                for j in 0..n {
                                    scratch.tile_z_re[lane * n + j] = scratch.z[j][0];
                                    scratch.tile_z_im[lane * n + j] = scratch.z[j][1];
                                    scratch.tile_w_re[lane * n + j] = scratch.v[j][0];
                                    scratch.tile_w_im[lane * n + j] = scratch.v[j][1];
                                }
                            }
                        }
                    }
                    if full {
                        let t = trace::start(trace);
                        self.plan.noise_forward_tile_from_factors(
                            &scratch.tile_q_re[..cols * n],
                            &scratch.tile_q_im[..cols * n],
                            &mut scratch.tile_w_re,
                            &mut scratch.tile_w_im,
                            cols,
                            &mut scratch.ac,
                            simd,
                        );
                        trace::add(&trace::FORWARD, t);
                    }
                    if full {
                        let t = trace::start(trace);
                        // Planar, factor-order `z` (already scaled by two to
                        // absorb `2 Re(...)`) and `v`, then one lane-parallel
                        // contraction per stamp.
                        let row_perm = self.plan.row_perm();
                        let col_perm = self.plan.col_perm();
                        let pad = n * cols;
                        scratch.zp_re[pad..pad + cols].fill(0.0);
                        scratch.zp_im[pad..pad + cols].fill(0.0);
                        scratch.vp_re[pad..pad + cols].fill(0.0);
                        scratch.vp_im[pad..pad + cols].fill(0.0);
                        for p in 0..n {
                            let r = row_perm[p];
                            for lane in 0..cols {
                                let off = lane * n + r;
                                scratch.zp_re[p * cols + lane] = 2.0 * scratch.tile_z_re[off];
                                scratch.zp_im[p * cols + lane] = 2.0 * scratch.tile_z_im[off];
                            }
                            let c = col_perm[p];
                            scratch.vp_re[p * cols..p * cols + cols]
                                .copy_from_slice(&scratch.tile_w_re[c * cols..c * cols + cols]);
                            scratch.vp_im[p * cols..p * cols + cols]
                                .copy_from_slice(&scratch.tile_w_im[c * cols..c * cols + cols]);
                        }
                        let n_st = self.stamps.len();
                        let contract_kernel = crate::ac_plan::resolve_mode(simd);
                        crate::ac_simd::noise_contract_block(
                            contract_kernel,
                            &self.stamps,
                            &scratch.zp_re,
                            &scratch.zp_im,
                            &scratch.vp_re,
                            &scratch.vp_im,
                            &tile_omega[..cols],
                            &mut scratch.w_stamp[..n_st],
                        );
                        for (e, stamp) in self.stamps.iter().enumerate() {
                            let _ = stamp;
                            let weight = scratch.w_stamp[e];
                            match self.targets[e] {
                                NoiseTarget::Element(index) => {
                                    scratch.w_lin[index as usize] += weight
                                }
                                NoiseTarget::DevicePort { device, port } => {
                                    let slot = self.device_port_base[device as usize] as usize
                                        + port as usize;
                                    scratch.w_g[slot] += weight;
                                }
                                NoiseTarget::ChargeSlot { charge, port, sign } => {
                                    let slot = self.charge_port_base[charge as usize] as usize
                                        + port as usize;
                                    scratch.w_c[slot] += weight * sign;
                                }
                            }
                        }
                        for entry in &self.mutual_entries {
                            let record = &self.template.ac_netlist().mutual_inductances()
                                [entry.record as usize];
                            let la = values[record.ind_a];
                            let lb = values[record.ind_b];
                            let k_coupling = values[n_elem + entry.record as usize];
                            let factor = match entry.which {
                                0 => (la * lb).max(0.0).sqrt(),
                                1 => 0.5 * k_coupling * (lb / la).max(0.0).sqrt(),
                                _ => 0.5 * k_coupling * (la / lb).max(0.0).sqrt(),
                            };
                            let stamp = crate::ac_simd::ElemDerivStamp {
                                row_a: entry.row,
                                row_b: n as u32,
                                col_a: entry.col,
                                col_b: n as u32,
                                a0: 0.0,
                                a1: -factor,
                                rhs_a: 0,
                                rhs_b: 0,
                                rhs: 0.0,
                            };
                            let mut w = [0.0f64];
                            crate::ac_simd::noise_contract_block(
                                contract_kernel,
                                std::slice::from_ref(&stamp),
                                &scratch.zp_re,
                                &scratch.zp_im,
                                &scratch.vp_re,
                                &scratch.vp_im,
                                &tile_omega[..cols],
                                &mut w,
                            );
                            let weight = w[0];
                            add_value_deriv(
                                entry.deriv,
                                weight,
                                params,
                                &mut scratch.g_direct[..n_params],
                            );
                        }
                        trace::add(&trace::CONTRACT, t);
                    } else {
                        // Pass 2: contract `-Re(z^T dA v)` per lane.
                        for lane in 0..cols {
                            let omega = tile_omega[lane];
                            let t = trace::start(trace);
                            if width > 1 {
                                for j in 0..n {
                                    scratch.z[j] = [
                                        scratch.tile_z_re[lane * n + j],
                                        scratch.tile_z_im[lane * n + j],
                                    ];
                                    scratch.v[j] = [
                                        scratch.tile_w_re[lane * n + j],
                                        scratch.tile_w_im[lane * n + j],
                                    ];
                                }
                            }
                            for z in scratch.z[..n].iter_mut() {
                                z[0] *= 2.0;
                                z[1] *= 2.0;
                            }
                            self.plan
                                .permute_rows_into(&scratch.z[..n], &mut scratch.z_perm[..n]);
                            self.plan
                                .permute_cols_into(&scratch.v[..n], &mut scratch.v_perm[..n]);
                            // Per-target contractions (z already carries the
                            // factor two).
                            for (e, stamp) in self.stamps.iter().enumerate() {
                                let dv = [stamp.a0, stamp.a1 * omega];
                                let lr = csub(
                                    scratch.z_perm[stamp.row_a as usize],
                                    scratch.z_perm[stamp.row_b as usize],
                                );
                                let vr = csub(
                                    scratch.v_perm[stamp.col_a as usize],
                                    scratch.v_perm[stamp.col_b as usize],
                                );
                                let term = cmul(dv, cmul(lr, vr));
                                let weight = -term[0];
                                match self.targets[e] {
                                    NoiseTarget::Element(index) => {
                                        scratch.w_lin[index as usize] += weight
                                    }
                                    NoiseTarget::DevicePort { device, port } => {
                                        let slot = self.device_port_base[device as usize] as usize
                                            + port as usize;
                                        scratch.w_g[slot] += weight;
                                    }
                                    NoiseTarget::ChargeSlot { charge, port, sign } => {
                                        let slot = self.charge_port_base[charge as usize] as usize
                                            + port as usize;
                                        scratch.w_c[slot] += weight * sign;
                                    }
                                }
                            }
                            // Mutual chain-rule entries.
                            for entry in &self.mutual_entries {
                                let record = &self.template.ac_netlist().mutual_inductances()
                                    [entry.record as usize];
                                let la = values[record.ind_a];
                                let lb = values[record.ind_b];
                                let k_coupling = values[n_elem + entry.record as usize];
                                let factor = match entry.which {
                                    0 => (la * lb).max(0.0).sqrt(),
                                    1 => 0.5 * k_coupling * (lb / la).max(0.0).sqrt(),
                                    _ => 0.5 * k_coupling * (la / lb).max(0.0).sqrt(),
                                };
                                let dv = [0.0, -factor * omega];
                                let term = cmul(
                                    dv,
                                    cmul(
                                        scratch.z_perm[entry.row as usize],
                                        scratch.v_perm[entry.col as usize],
                                    ),
                                );
                                let weight = -term[0];
                                add_value_deriv(
                                    entry.deriv,
                                    weight,
                                    params,
                                    &mut scratch.g_direct[..n_params],
                                );
                            }
                            trace::add(&trace::CONTRACT, t);
                        }
                    }
                    start += cols;
                }
                // ---- once-per-corner contraction -------------------------
                // Linear/reactive element parameters.
                if self.expr_partial_program.is_some() && n_expr_partials > 0 {
                    let program = self.expr_partial_program.as_ref().unwrap();
                    let n_in = self.dc.param_symbols().len();
                    let mut vars = Vec::new();
                    vars.extend_from_slice(&params[..n_in]);
                    zym_jit::interp::eval_scalar(
                        program.program(),
                        &vars,
                        &mut scratch.expr_out[..n_expr_partials],
                        &mut scratch.src_part_scratch,
                    )
                    .map_err(CircuitError::Jit)?;
                }
                for (index, deriv) in self.value_derivs.iter().enumerate() {
                    let mut weight = scratch.w_lin[index];
                    if weight == 0.0 {
                        continue;
                    }
                    if self.chains[index] == Chain::None {
                        continue;
                    }
                    if self.chains[index] == Chain::Conductance {
                        let r = values[index];
                        if r == 0.0 {
                            continue;
                        }
                        weight = -weight / (r * r);
                    }
                    match *deriv {
                        ValueDeriv::Static => {}
                        ValueDeriv::Param(p) => scratch.g_direct[p as usize] += weight,
                        ValueDeriv::Pair { a, b, inverse } => {
                            let pa = params[a as usize];
                            let pb = params[b as usize];
                            if inverse {
                                scratch.g_direct[a as usize] -= weight / (pa * pa * pb);
                                scratch.g_direct[b as usize] -= weight / (pb * pb * pa);
                            } else {
                                scratch.g_direct[a as usize] += weight * pb;
                                scratch.g_direct[b as usize] += weight * pa;
                            }
                        }
                        ValueDeriv::Expr(index) => {
                            for (slot, &(expr, param)) in self.expr_partial_map.iter().enumerate() {
                                if expr == index {
                                    scratch.g_direct[param as usize] +=
                                        weight * scratch.expr_out[slot];
                                }
                            }
                        }
                    }
                }
                // Hessian / charge transcapacitance contraction.
                for (e, entry) in self.hess.entries.iter().enumerate() {
                    let value = scratch.hess[e * hess_w + corner];
                    if value == 0.0 {
                        continue;
                    }
                    match entry.target {
                        crate::dc_ac_adjoint::HessTarget::StateCurrent { device, j, l } => {
                            let base = self.device_port_base[device as usize] as usize;
                            let wj = scratch.w_g[base + j as usize];
                            let wl = scratch.w_g[base + l as usize];
                            if wj != 0.0 {
                                let (cp, cn) = self.hess.device_ports[device as usize][l as usize];
                                add_control(
                                    &self.dc,
                                    &mut scratch.x_bar[corner * n..(corner + 1) * n],
                                    cp,
                                    cn,
                                    wj * value,
                                );
                            }
                            if l > j && wl != 0.0 {
                                let (cp, cn) = self.hess.device_ports[device as usize][j as usize];
                                add_control(
                                    &self.dc,
                                    &mut scratch.x_bar[corner * n..(corner + 1) * n],
                                    cp,
                                    cn,
                                    wl * value,
                                );
                            }
                        }
                        crate::dc_ac_adjoint::HessTarget::StateCharge { charge, j, l } => {
                            let base = self.charge_port_base[charge as usize] as usize;
                            let wj = scratch.w_c[base + j as usize];
                            let wl = scratch.w_c[base + l as usize];
                            if wj != 0.0 {
                                let (cp, cn) = self.hess.charge_ports[charge as usize][l as usize];
                                add_control(
                                    &self.dc,
                                    &mut scratch.x_bar[corner * n..(corner + 1) * n],
                                    cp,
                                    cn,
                                    wj * value,
                                );
                            }
                            if l > j && wl != 0.0 {
                                let (cp, cn) = self.hess.charge_ports[charge as usize][j as usize];
                                add_control(
                                    &self.dc,
                                    &mut scratch.x_bar[corner * n..(corner + 1) * n],
                                    cp,
                                    cn,
                                    wl * value,
                                );
                            }
                        }
                        crate::dc_ac_adjoint::HessTarget::MixedCurrent { device, j, param } => {
                            let base = self.device_port_base[device as usize] as usize;
                            // `value` is `d²I/(dv_j dslot)`; the entry's `scale`
                            // is `dslot/dparam` (1 for `Global`, `scale` for
                            // `Affine`, and the row is absent for `Const`).
                            scratch.g_direct[param as usize] +=
                                scratch.w_g[base + j as usize] * value * entry.scale;
                        }
                        crate::dc_ac_adjoint::HessTarget::MixedCharge { charge, j, param } => {
                            let base = self.charge_port_base[charge as usize] as usize;
                            scratch.g_direct[param as usize] +=
                                scratch.w_c[base + j as usize] * value * entry.scale;
                        }
                    }
                }
                // Noise-source PSD partials at the operating point.
                if self.source_partial_program.is_some() {
                    for partial in &self.source_partials {
                        let weight = if partial.kind == 0 {
                            scratch.w_white[partial.source as usize]
                        } else {
                            scratch.w_flicker[partial.source as usize]
                        };
                        if weight == 0.0 {
                            continue;
                        }
                        let value = partials[partial.out as usize * width_dc + corner] * weight;
                        match self.inputs[partial.input as usize] {
                            // Per-corner adjoint state: without the corner
                            // offset every corner's node partial accumulated
                            // onto corner 0's block, which left the multi-corner
                            // VJP wrong for every bias parameter while a
                            // single-corner sweep (the PDK harness) looked
                            // perfect.
                            NoiseInput::Node(u) => scratch.x_bar[corner * n + u as usize] += value,
                            NoiseInput::Param(p) => scratch.g_direct[p as usize] += value,
                        }
                    }
                }
                // Templated PSD partials: same contraction, but the rows come
                // from one shape body per equation signature. Placed here, after
                // the PSD weights are known.
                if let Some(tpl) = &self.templated_noise {
                    let tpl_parts = &scratch.tpl_part_block;
                    debug_assert_eq!(tpl_parts.len() % n_corners, 0, "tpl partial stride");
                    for row in &tpl.rows {
                        let weight = if row.kind == 0 {
                            scratch.w_white[row.source as usize]
                        } else {
                            scratch.w_flicker[row.source as usize]
                        };
                        if weight == 0.0 {
                            continue;
                        }
                        let idx = corner + row.out as usize * width_dc;
                        let Some(&raw) = tpl_parts.get(idx) else {
                            continue;
                        };
                        let value = raw * weight;
                        match row.target {
                            NoisePartialTarget::Port { j } => {
                                let [cp, cn] = tpl.ports[row.inst as usize][j as usize];
                                if let Some(u) = self.dc.net().node_unknown(cp) {
                                    scratch.x_bar[corner * n + u] += value;
                                }
                                if let Some(u) = self.dc.net().node_unknown(cn) {
                                    scratch.x_bar[corner * n + u] -= value;
                                }
                            }
                            NoisePartialTarget::Param { param, scale } => {
                                scratch.g_direct[param as usize] += value * scale;
                            }
                        }
                    }
                }
                let out = &mut out_grads[corner * n_params..(corner + 1) * n_params];
                out.copy_from_slice(&scratch.g_direct[..n_params]);
                if let Some(dst) = out_xbar.as_deref_mut() {
                    dst[corner * n..(corner + 1) * n]
                        .copy_from_slice(&scratch.x_bar[corner * n..(corner + 1) * n]);
                }
            }
            if direct_only {
                return Ok(DcBatchResult {
                    cases: n_corners,
                    converged: converged_total,
                    failed: n_corners - converged_total,
                    fallback_cases: fallback_total,
                    blocks: 1,
                    iterations: Vec::new(),
                    residuals: Vec::new(),
                    converged_mask: Vec::new(),
                    max_residual: max_res,
                    avg_iterations: 0.0,
                });
            }
            // One `W_dc`-wide real DC transpose solve for the whole block.
            let t = trace::start(trace);
            self.dc.begin_bias_shift_into(
                block_params,
                n_corners,
                width_dc,
                &scratch.x[..n_corners * n],
                &mut scratch.x_stride[..x_len],
                &mut scratch.adj_stride[..adj_len],
            )?;
            self.dc.apply_bias_shift_factored(
                block_params,
                n_corners,
                width_dc,
                scratch.lu.as_slice(),
                scratch.inv.as_slice(),
                &scratch.x_stride[..x_len],
                &scratch.adj_stride[..adj_len],
                &scratch.x_bar[..n_corners * n],
                &mut scratch.g_bias[..n_corners * n_params],
            )?;
            trace::add(&trace::BIAS, t);
            for corner in 0..n_corners {
                let out = &mut out_grads[corner * n_params..(corner + 1) * n_params];
                let bias = &scratch.g_bias[corner * n_params..(corner + 1) * n_params];
                for p in 0..n_params {
                    out[p] += bias[p];
                }
            }
            Ok(DcBatchResult {
                cases: n_corners,
                converged: converged_total,
                failed: n_corners - converged_total,
                fallback_cases: fallback_total,
                blocks: 1,
                iterations: Vec::new(),
                residuals: Vec::new(),
                converged_mask: Vec::new(),
                max_residual: max_res,
                avg_iterations: 0.0,
            })
        })
    }
}

#[derive(Default)]
struct IntegratedScratch {
    onoise: Vec<f64>,
    inoise: Vec<f64>,
    gain: Vec<f64>,
    cot_on: Vec<f64>,
    cot_in: Vec<f64>,
    weights: Vec<f64>,
}

thread_local! {
    static INTEGRATED_SCRATCH: RefCell<IntegratedScratch> =
        RefCell::new(IntegratedScratch::default());
}

impl NoisePlan {
    /// Band-integrated RMS noise and the per-frequency PSDs.
    ///
    /// `out_rms` is `[n_corners]` (`sqrt(sum_k w_k S_k)`), and the PSD outputs
    /// keep the `[n_corners * n_freq]` layout. `out_device_var` (when
    /// non-empty) is `[n_corners * n_sources]` and receives each source's
    /// exact integrated **output** variance contribution.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_integrated_noise_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        input_referred: bool,
        out_rms: &mut [f64],
        out_onoise_psd: &mut [f64],
        out_inoise_psd: &mut [f64],
        out_device_var: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        trace::reset();
        let n_freq = freqs.len();
        let len = n_corners * n_freq;
        if out_rms.len() < n_corners {
            return Err(CircuitError::Shape(
                "integrated noise output is too short".into(),
            ));
        }
        INTEGRATED_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            if scratch.gain.len() < len {
                scratch.gain.resize(len, 0.0);
            }
            if scratch.weights.len() < n_freq {
                scratch.weights.resize(n_freq, 0.0);
            }
            fill_weights(freqs, &mut scratch.weights[..n_freq]);
            let weights = &scratch.weights[..n_freq];
            let result = self.solve_noise_core_into(
                corners,
                n_corners,
                freqs,
                out_onoise_psd,
                out_inoise_psd,
                &mut scratch.gain[..len],
                out_device_var,
                Some(weights),
                cfg,
                simd,
            )?;
            for corner in 0..n_corners {
                let mut total = 0.0;
                for k in 0..n_freq {
                    let psd = if input_referred {
                        out_inoise_psd[corner * n_freq + k]
                    } else {
                        out_onoise_psd[corner * n_freq + k]
                    };
                    total += weights[k] * psd;
                }
                out_rms[corner] = total.max(0.0).sqrt();
            }
            if trace::enabled() {
                trace::report("integrated-forward");
            }
            Ok(result)
        })
    }

    /// Exact VJP of the band-integrated RMS output (or input-referred) noise.
    ///
    /// `out_rms` is `[n_corners]`; `out_onoise_psd` / `out_inoise_psd` are
    /// `[n_corners * n_freq]`; `out_device_var` is `[n_corners * n_sources]`
    /// and receives each source's integrated **output** variance contribution.
    /// Zero heap allocation after the thread-local scratch is warm.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_integrated_noise_vjp_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        freqs: &[f64],
        input_referred: bool,
        out_rms: &mut [f64],
        out_onoise_psd: &mut [f64],
        out_inoise_psd: &mut [f64],
        out_device_var: &mut [f64],
        out_grads: &mut [f64],
        cfg: &DcSolveConfig,
        simd: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        trace::reset();
        let n_freq = freqs.len();
        let len = n_corners * n_freq;
        if out_rms.len() < n_corners {
            return Err(CircuitError::Shape(
                "integrated noise output is too short".into(),
            ));
        }
        INTEGRATED_SCRATCH.with(|cell| -> Result<DcBatchResult, CircuitError> {
            let scratch = &mut *cell.borrow_mut();
            if scratch.onoise.len() < len {
                scratch.onoise.resize(len, 0.0);
                scratch.inoise.resize(len, 0.0);
                scratch.gain.resize(len, 0.0);
                scratch.cot_on.resize(len, 0.0);
                scratch.cot_in.resize(len, 0.0);
            }
            if scratch.weights.len() < n_freq {
                scratch.weights.resize(n_freq, 0.0);
            }
            fill_weights(freqs, &mut scratch.weights[..n_freq]);
            let weights = &scratch.weights[..n_freq];
            // Forward pass: PSDs, integrated RMS, and per-source variance.
            let result = self.solve_noise_core_into(
                corners,
                n_corners,
                freqs,
                &mut scratch.onoise[..len],
                &mut scratch.inoise[..len],
                &mut scratch.gain[..len],
                out_device_var,
                Some(weights),
                cfg,
                simd,
            )?;
            for corner in 0..n_corners {
                let base = corner * n_freq;
                let mut v_out = 0.0;
                let mut v_in = 0.0;
                for k in 0..n_freq {
                    v_out += weights[k] * scratch.onoise[base + k];
                    v_in += weights[k] * scratch.inoise[base + k];
                }
                let rms = if input_referred {
                    v_in.max(0.0).sqrt()
                } else {
                    v_out.max(0.0).sqrt()
                };
                out_rms[corner] = rms;
                let denom = 2.0 * rms;
                for k in 0..n_freq {
                    if input_referred {
                        scratch.cot_on[base + k] = 0.0;
                        scratch.cot_in[base + k] =
                            if denom > 0.0 { weights[k] / denom } else { 0.0 };
                    } else {
                        scratch.cot_on[base + k] =
                            if denom > 0.0 { weights[k] / denom } else { 0.0 };
                        scratch.cot_in[base + k] = 0.0;
                    }
                }
            }
            self.solve_noise_vjp_core_into(
                corners,
                n_corners,
                freqs,
                &scratch.cot_on[..len],
                &scratch.cot_in[..len],
                None,
                out_onoise_psd,
                out_inoise_psd,
                &mut scratch.gain[..len],
                out_grads,
                cfg,
                simd,
            )?;
            if trace::enabled() {
                trace::report("integrated-vjp");
            }
            Ok(result)
        })
    }
}

fn fill_weights(freqs: &[f64], weights: &mut [f64]) {
    let n = freqs.len().min(weights.len());
    if n == 0 {
        return;
    }
    weights[..n].fill(0.0);
    if n < 2 {
        return;
    }
    weights[0] = (freqs[1] - freqs[0]) / 2.0;
    weights[n - 1] = (freqs[n - 1] - freqs[n - 2]) / 2.0;
    for k in 1..n - 1 {
        weights[k] = (freqs[k + 1] - freqs[k - 1]) / 2.0;
    }
}
