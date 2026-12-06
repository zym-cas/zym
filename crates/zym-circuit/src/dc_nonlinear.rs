//! Compiled nonlinear DC operating-point / PVT engine.
//!
//! [`NonlinearNetlist`] adds arbitrary symbolic nonlinear current devices to
//! the linear [`Netlist`]. At [`NonlinearDcPlan::compile`] time every device
//! current is differentiated exactly with `zym-rules::diff`, simplified, and
//! fused with all other device currents and partial derivatives into **one**
//! multi-output `zym-jit` [`FlatProgram`]. Common subexpressions (notably
//! `exp(V/Vt)` shared by a diode current and its conductance) are therefore
//! evaluated once per device per Newton step.
//!
//! The MNA sparsity pattern merges the static linear DC matrix with every
//! structural Jacobian entry and is ordered/factored *once* by
//! [`SparseLuPlan`](zym_linalg::SparseLuPlan). Batch Newton then replays that
//! plan in lockstep over `W = 8` (AVX-512) or `W = 4` (AVX2) independent cases
//! with zero heap allocation inside the iteration loop. Stubborn corners fall
//! back to a cold scalar `gmin`/source-stepping continuation, so the fast
//! lockstep block never pays for robustness.
//!
//! [`NonlinearDcPlan::linearize_ac_plan`] evaluates the same fused Jacobian once
//! at the converged operating point and stamps the exact small-signal
//! conductances into a [`SparseAcPlan`]; [`NonlinearDcPlan::compile_ac_template`]
//! compiles the AC ordering once so thousands of PVT corners share it.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

use zym_core::{Arena, ExprId, FunKind, RegionKind, SimdMode, SymbolId};
use zym_jit::FlatProgram;
use zym_linalg::{compile_with_ordering, markowitz_order, SparseLuPlan};

use crate::ac_plan::{AcPlanConfig, SparseAcPlan};
use crate::dc_simd::{self, CurrentStamp, JacStamp, RealKernel, RealSched};
use crate::netlist::{ElemValue, Element, Netlist, NodeId, GND};
use crate::transient::Waveform;
use crate::CircuitError;

/// Name prefix of the interned symbol for node voltage `V(node)`.
const NODE_SYM_PREFIX: &str = "__zym_dc_v";
/// Name prefix of the interned symbol for device port `j`.
const PORT_SYM_PREFIX: &str = "__zym_dc_port_";

/// Cached `ZYM_DC_SIMD` override (read once per process).
fn dc_env_mode() -> SimdMode {
    static ENV: std::sync::OnceLock<SimdMode> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| SimdMode::from_env("ZYM_DC_SIMD"))
}

/// Applies the `ZYM_DC_SIMD` override to an automatic request.
pub(crate) fn dc_requested_mode(mode: SimdMode) -> SimdMode {
    if mode == SimdMode::Auto {
        dc_env_mode()
    } else {
        mode
    }
}

fn dc_kernel_for(requested: SimdMode) -> RealKernel {
    let kernel = match requested {
        SimdMode::Off => RealKernel::Scalar,
        SimdMode::Auto => dc_simd::auto_kernel(),
        SimdMode::Avx2 => RealKernel::Avx2,
        SimdMode::Avx512 => RealKernel::Avx512,
    };
    if dc_simd::available(kernel) {
        kernel
    } else {
        RealKernel::Scalar
    }
}

/// Resolves the concrete DC/transient lockstep kernel.
pub(crate) fn dc_kernel(mode: SimdMode) -> RealKernel {
    dc_kernel_for(dc_requested_mode(mode))
}

/// Resolves the kernel for one batch dispatch, narrowing `Auto` on AVX-512
/// when 8-lane blocks cannot fill the configured pool.
///
/// With 64 corners on a 16-thread host, `W = 8` produces only 8 blocks and
/// leaves half the workers idle; `W = 4` produces 16 blocks and saturates the
/// pool. The narrower width is only selected when it still yields at least one
/// block per worker (`n_cases / 4 >= threads`), so tiny batches keep the serial
/// 8-lane path instead of paying a pointless dispatch. Explicit
/// caller/environment modes are never narrowed.
pub(crate) fn dc_adaptive_kernel(mode: SimdMode, n_cases: usize) -> RealKernel {
    let requested = dc_requested_mode(mode);
    let kernel = dc_kernel_for(requested);
    if requested == SimdMode::Auto
        && kernel == RealKernel::Avx512
        && dc_simd::available(RealKernel::Avx2)
    {
        // A batch narrower than one AVX-512 block cannot fill the vector; the
        // 4-lane kernel is faster than paying AVX-512 downclock/width overhead
        // for a handful of live lanes (e.g. the one-corner Python sizing loop).
        if n_cases < 8 {
            return RealKernel::Avx2;
        }
        let threads = zym_core::configured_num_threads();
        if n_cases >= 8 && threads > 1 && n_cases / 8 < threads && n_cases / 4 >= threads {
            return RealKernel::Avx2;
        }
    }
    kernel
}

/// SPICE-grade batch Newton controls.
#[derive(Clone, Debug)]
pub struct DcSolveConfig {
    pub max_iters: usize,
    pub abs_tol_v: f64,
    pub rel_tol_v: f64,
    pub abs_tol_i: f64,
    pub max_step_v: f64,
    pub gmin: f64,
    pub enable_continuation: bool,
}

impl Default for DcSolveConfig {
    fn default() -> Self {
        Self {
            max_iters: 50,
            abs_tol_v: 1e-9,
            rel_tol_v: 1e-6,
            abs_tol_i: 1e-11,
            max_step_v: 2.0,
            gmin: 1e-12,
            enable_continuation: true,
        }
    }
}

/// Aggregate and per-case status of one batch solve.
#[derive(Clone, Debug, Default)]
pub struct DcBatchResult {
    pub cases: usize,
    pub converged: usize,
    pub failed: usize,
    pub fallback_cases: usize,
    pub blocks: usize,
    /// Newton iterations actually run per case (including fallback stages).
    pub iterations: Vec<usize>,
    /// Final `||F(x)||_inf` per case.
    pub residuals: Vec<f64>,
    /// Per-case convergence flags.
    pub converged_mask: Vec<bool>,
    pub max_residual: f64,
    pub avg_iterations: f64,
}

impl DcBatchResult {
    /// Whether every case converged.
    pub fn all_converged(&self) -> bool {
        self.failed == 0
    }

    fn finish(&mut self) {
        self.converged = self.converged_mask.iter().filter(|&&ok| ok).count();
        self.failed = self.cases.saturating_sub(self.converged);
        self.max_residual = self
            .residuals
            .iter()
            .fold(0.0f64, |acc, &r| acc.max(r.abs()));
        self.avg_iterations = if self.cases == 0 {
            0.0
        } else {
            self.iterations.iter().sum::<usize>() as f64 / self.cases as f64
        };
    }
}

// ----------------------------------------------------------------------
// Symbolic nonlinear devices
// ----------------------------------------------------------------------

/// One arbitrary symbolic nonlinear current.
///
/// The device pushes `I = current(v_0, ..., v_{m-1}; p)` from [`out_p`] to
/// [`out_n`] where `v_j = V(ports[j].0) - V(ports[j].1)`. The expression must
/// be interned in the owning [`NonlinearNetlist`]'s arena and may use the port
/// symbols [`NonlinearNetlist::port_symbol`] plus any parameter symbols
/// registered with [`NonlinearNetlist::param`].
#[derive(Clone, Debug)]
pub struct NonlinearCurrent {
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub ports: Vec<(NodeId, NodeId)>,
    pub current: ExprId,
}

/// A netlist that keeps the linear [`Netlist`] intact and adds symbolic
/// nonlinear current devices.
pub struct NonlinearNetlist {
    net: Netlist,
    devices: Vec<NonlinearCurrent>,
    arena: Arena,
    params: Vec<SymbolId>,
    param_index: HashMap<u32, usize>,
    param_names: Vec<String>,
    waveforms: Vec<(usize, Waveform)>,
}

impl Default for NonlinearNetlist {
    fn default() -> Self {
        Self::new()
    }
}

impl NonlinearNetlist {
    pub fn new() -> Self {
        Self {
            net: Netlist::new(),
            devices: Vec::new(),
            arena: Arena::new(4),
            params: Vec::new(),
            param_index: HashMap::new(),
            param_names: Vec::new(),
            waveforms: Vec::new(),
        }
    }

    pub fn net(&self) -> &Netlist {
        &self.net
    }

    pub fn net_mut(&mut self) -> &mut Netlist {
        &mut self.net
    }

    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    pub fn devices(&self) -> &[NonlinearCurrent] {
        &self.devices
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    pub fn param_symbol(&self, index: usize) -> Option<SymbolId> {
        self.params.get(index).copied()
    }

    pub fn param_name(&self, index: usize) -> Option<&str> {
        self.param_names.get(index).map(String::as_str)
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Symbolic parameter ids in registration order.
    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.params
    }

    /// Index of a registered parameter symbol.
    pub(crate) fn param_lookup(&self, sym: SymbolId) -> Option<usize> {
        self.param_index.get(&sym.0).copied()
    }

    /// Time-varying independent sources, as `(element index, waveform)`.
    pub fn waveforms(&self) -> &[(usize, Waveform)] {
        &self.waveforms
    }

    pub(crate) fn push_waveform(&mut self, element: usize, waveform: Waveform) {
        self.waveforms.push((element, waveform));
    }

    /// Interns and returns the canonical transient time symbol.
    pub fn time_symbol(&self) -> SymbolId {
        crate::transient::time_symbol(&self.arena)
    }

    /// The symbol a device expression must use for its `j`-th controlling
    /// port (`v_j = V(cp) - V(cn)`).
    pub fn port_symbol(&self, j: usize) -> SymbolId {
        self.arena.symbol(&format!("{PORT_SYM_PREFIX}{j}"))
    }

    /// Name of the interned port symbol (for foreign-arena expression
    /// builders such as the Python / Wasm bindings).
    pub fn port_symbol_name(j: usize) -> String {
        format!("{PORT_SYM_PREFIX}{j}")
    }

    /// The interned symbol representing `V(node)` (GND maps to zero).
    pub fn node_symbol(&self, node: NodeId) -> SymbolId {
        self.arena.symbol(&format!("{NODE_SYM_PREFIX}{}", node.0))
    }

    pub fn node(&mut self, name: &str) -> NodeId {
        self.net.node(name)
    }

    pub fn add_node(&mut self) -> NodeId {
        self.net.add_node()
    }

    pub fn nodes(&self) -> u32 {
        self.net.nodes()
    }

    pub fn branches(&self) -> u32 {
        self.net.branches()
    }

    pub fn unknowns(&self) -> usize {
        self.net.unknowns()
    }

    /// Registers (or looks up) a named parameter. Parameters are supplied
    /// per case in registration order.
    pub fn param(&mut self, name: &str) -> SymbolId {
        let sym = self.arena.symbol(name);
        self.register_param(sym);
        sym
    }

    fn register_param(&mut self, sym: SymbolId) {
        if self.param_index.contains_key(&sym.0) {
            return;
        }
        let index = self.params.len();
        self.params.push(sym);
        let name = self.arena.symbols.name(sym).to_string();
        self.param_names.push(name);
        self.param_index.insert(sym.0, index);
    }

    fn note_value(&mut self, value: ElemValue) {
        match value {
            ElemValue::Sym(sym) => self.register_param(sym),
            ElemValue::Expr(expr) => {
                // Register free symbols used by expression-valued elements so
                // a `p_a * p_b` R/C/L value is immediately corner-parametric.
                let symbols = zym_rules::free_symbols(&self.arena, expr);
                for sym in symbols {
                    self.register_param(sym);
                }
            }
            ElemValue::Numeric(_) | ElemValue::Rational(_, _) => {}
        }
    }

    fn value_expr(&mut self, value: impl Into<ElemValue>) -> Result<ExprId, CircuitError> {
        match value.into() {
            ElemValue::Numeric(v) => self.f64_expr(v),
            ElemValue::Rational(n, d) => Ok(self.arena.rat(RegionKind::Base, n, d)),
            ElemValue::Sym(s) => {
                self.register_param(s);
                Ok(self.arena.intern_sym(RegionKind::Base, s))
            }
            ElemValue::Expr(e) => Ok(e),
        }
    }

    fn f64_expr(&self, value: f64) -> Result<ExprId, CircuitError> {
        if !value.is_finite() {
            return Err(CircuitError::NonRationalValue);
        }
        if let Some((num, den)) = crate::netlist::rationalize_f64(value) {
            let approx = num as f64 / den as f64;
            let exact_enough = den != 0
                && num.abs() <= i64::MAX as i128
                && den <= i64::MAX as i128
                && (approx - value).abs() <= value.abs().max(1e-300) * 1e-15;
            if exact_enough {
                return Ok(self.arena.rat(RegionKind::Base, num as i64, den as i64));
            }
        }
        Ok(self.arena.intern_ext(
            RegionKind::Base,
            zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, value.to_bits()),
            &[],
        ))
    }

    fn port_expr(&self, j: usize) -> ExprId {
        self.arena.intern_sym(RegionKind::Base, self.port_symbol(j))
    }

    pub(crate) fn node_expr(&self, node: NodeId) -> ExprId {
        if node == GND {
            ExprId::ZERO
        } else {
            self.arena
                .intern_sym(RegionKind::Base, self.node_symbol(node))
        }
    }

    #[inline]
    fn add(&self, a: ExprId, b: ExprId) -> ExprId {
        self.arena.add(RegionKind::Base, &[a, b])
    }

    #[inline]
    pub(crate) fn sub(&self, a: ExprId, b: ExprId) -> ExprId {
        self.arena.sub(RegionKind::Base, a, b)
    }

    #[inline]
    fn mul(&self, a: ExprId, b: ExprId) -> ExprId {
        self.arena.mul(RegionKind::Base, &[a, b])
    }

    #[inline]
    fn div(&self, a: ExprId, b: ExprId) -> ExprId {
        let inv = self
            .arena
            .pow(RegionKind::Base, b, self.arena.int(RegionKind::Base, -1));
        self.mul(a, inv)
    }

    #[inline]
    fn fun(&self, kind: FunKind, a: ExprId) -> ExprId {
        self.arena.intern_fun(RegionKind::Base, kind, &[a])
    }

    #[inline]
    fn sqrt(&self, a: ExprId) -> ExprId {
        self.fun(FunKind::Sqrt, a)
    }

    /// Smooth `min(a, b)` with knee width `delta` (C-infinity, no `abs`).
    fn smooth_min(&self, a: ExprId, b: ExprId, delta: f64) -> ExprId {
        let d = self.f64_expr(delta).expect("finite knee width");
        let z = self.sub(a, b);
        let z2 = self.mul(z, z);
        let d2 = self.mul(d, d);
        let root = self.sqrt(self.add(z2, d2));
        let half = self.f64_expr(0.5).expect("finite literal");
        let sum = self.add(a, b);
        self.mul(half, self.sub(sum, root))
    }

    /// Overflow-safe exponential with an exact physical region and a linear
    /// continuation of the *current* above `x0 = 40`.
    ///
    /// `xc` is a smooth `min(x, 40)` and `pos = x - xc` is its smooth positive
    /// complement. Below the knee `pos` is below `1e-9`, so the value and the
    /// derivative are exact Shockley to well beyond `f64` precision; above it
    /// `exp(x0) * (1 + pos)` continues linearly in `x` and can never overflow.
    fn capped_exp(&self, x: ExprId) -> ExprId {
        let x0 = self.f64_expr(40.0).expect("finite literal");
        let xc = self.smooth_min(x, x0, 1e-4);
        let pos = self.sub(x, xc);
        let e = self.fun(FunKind::Exp, xc);
        let factor = self.add(ExprId::ONE, pos);
        self.mul(e, factor)
    }

    fn simplified(&self, expr: ExprId) -> ExprId {
        zym_rules::simplify_fast(&self.arena, expr)
    }

    // ------------------------------------------------------------------
    // Linear element builders
    // ------------------------------------------------------------------

    pub fn add_resistor(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_resistor(p, n, value)
    }

    pub fn add_conductance(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_conductance(p, n, value)
    }

    pub fn add_capacitor(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_capacitor(p, n, value)
    }

    pub fn add_inductor(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_inductor(p, n, value)
    }

    pub fn add_vsrc(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_vsrc(p, n, value)
    }

    pub fn add_isrc(&mut self, p: NodeId, n: NodeId, val: impl Into<ElemValue>) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_isrc(p, n, value)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_vccs(
        &mut self,
        out_p: NodeId,
        out_n: NodeId,
        ctrl_p: NodeId,
        ctrl_n: NodeId,
        val: impl Into<ElemValue>,
    ) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_vccs(out_p, out_n, ctrl_p, ctrl_n, value)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_vcvs(
        &mut self,
        out_p: NodeId,
        out_n: NodeId,
        ctrl_p: NodeId,
        ctrl_n: NodeId,
        val: impl Into<ElemValue>,
    ) -> usize {
        let value = val.into();
        self.note_value(value);
        self.net.add_vcvs(out_p, out_n, ctrl_p, ctrl_n, value)
    }

    pub fn add_opamp(&mut self, in_p: NodeId, in_n: NodeId, out: NodeId) -> usize {
        self.net.add_opamp(in_p, in_n, out)
    }

    // ------------------------------------------------------------------
    // Nonlinear device builders
    // ------------------------------------------------------------------

    /// Arbitrary user-defined nonlinear current `I = expr(port_0, ...)`
    /// pushed from `out_p` to `out_n`. `ctrl_ports[j]` defines
    /// `port_j = V(ctrl_ports[j].0) - V(ctrl_ports[j].1)`.
    pub fn add_nonlinear_current(
        &mut self,
        out_p: NodeId,
        out_n: NodeId,
        ctrl_ports: &[(NodeId, NodeId)],
        expr: ExprId,
    ) -> usize {
        let index = self.devices.len();
        self.devices.push(NonlinearCurrent {
            out_p,
            out_n,
            ports: ctrl_ports.to_vec(),
            current: expr,
        });
        index
    }

    /// Shockley diode `I = Is * (exp(Vd / (n Vt)) - 1)` with the smooth
    /// overflow-safe exponential knee described on [`Self::capped_exp`].
    pub fn add_diode(
        &mut self,
        p: NodeId,
        n: NodeId,
        is_expr: impl Into<ElemValue>,
        nvt_expr: impl Into<ElemValue>,
    ) -> Result<usize, CircuitError> {
        let is = self.value_expr(is_expr)?;
        let nvt = self.value_expr(nvt_expr)?;
        let vd = self.port_expr(0);
        let x = self.div(vd, nvt);
        let e = self.capped_exp(x);
        let cur = self.mul(is, self.sub(e, ExprId::ONE));
        let cur = self.simplified(cur);
        Ok(self.add_nonlinear_current(p, n, &[(p, n)], cur))
    }

    /// Smooth `C-infinity` level-1 NMOS.
    ///
    /// Uses the smooth positive overdrive
    /// `Vov = (Vgs - Vth + sqrt((Vgs - Vth)^2 + delta^2)) / 2` and a smooth
    /// triode-to-saturation clamp, multiplied by `(1 + lambda Vds)`. The
    /// channel current flows from `d` to `s`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mosfet_smooth(
        &mut self,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        beta_expr: impl Into<ElemValue>,
        vth_expr: impl Into<ElemValue>,
        lambda_expr: impl Into<ElemValue>,
        v_smooth: f64,
    ) -> Result<usize, CircuitError> {
        let beta = self.value_expr(beta_expr)?;
        let vth = self.value_expr(vth_expr)?;
        let lambda = self.value_expr(lambda_expr)?;
        let delta = if v_smooth.is_finite() && v_smooth > 0.0 {
            v_smooth
        } else {
            1e-3
        };
        let vgs = self.port_expr(0);
        let vds = self.port_expr(1);
        let arg = self.sub(vgs, vth);
        let arg2 = self.mul(arg, arg);
        let d2 = self.f64_expr(delta * delta)?;
        let root = self.sqrt(self.add(arg2, d2));
        let vov = self.mul(self.f64_expr(0.5)?, self.add(arg, root));
        let vdse = self.smooth_min(vds, vov, delta);
        let tri = self.mul(vov, vdse);
        let sq = self.mul(vdse, vdse);
        let body = self.sub(tri, self.mul(self.f64_expr(0.5)?, sq));
        let clm = self.add(ExprId::ONE, self.mul(lambda, vds));
        let cur = self.mul(self.mul(beta, body), clm);
        let cur = self.simplified(cur);
        Ok(self.add_nonlinear_current(d, s, &[(g, s), (d, s)], cur))
    }

    /// Smooth `C-infinity` PMOS companion. `d`/`g`/`s` are the physical
    /// terminals; the channel current flows from `s` to `d`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_pmos_smooth(
        &mut self,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        beta_expr: impl Into<ElemValue>,
        vth_expr: impl Into<ElemValue>,
        lambda_expr: impl Into<ElemValue>,
        v_smooth: f64,
    ) -> Result<usize, CircuitError> {
        let beta = self.value_expr(beta_expr)?;
        let vth = self.value_expr(vth_expr)?;
        let lambda = self.value_expr(lambda_expr)?;
        let delta = if v_smooth.is_finite() && v_smooth > 0.0 {
            v_smooth
        } else {
            1e-3
        };
        let vsg = self.port_expr(0);
        let vsd = self.port_expr(1);
        let arg = self.sub(vsg, vth);
        let arg2 = self.mul(arg, arg);
        let d2 = self.f64_expr(delta * delta)?;
        let root = self.sqrt(self.add(arg2, d2));
        let vov = self.mul(self.f64_expr(0.5)?, self.add(arg, root));
        let vsde = self.smooth_min(vsd, vov, delta);
        let tri = self.mul(vov, vsde);
        let sq = self.mul(vsde, vsde);
        let body = self.sub(tri, self.mul(self.f64_expr(0.5)?, sq));
        let clm = self.add(ExprId::ONE, self.mul(lambda, vsd));
        let cur = self.mul(self.mul(beta, body), clm);
        let cur = self.simplified(cur);
        Ok(self.add_nonlinear_current(s, d, &[(s, g), (s, d)], cur))
    }

    /// Standard Ebers-Moll BJT with overflow-safe junctions.
    #[allow(clippy::too_many_arguments)]
    pub fn add_bjt_ebers_moll(
        &mut self,
        c: NodeId,
        b: NodeId,
        e: NodeId,
        is_expr: impl Into<ElemValue>,
        bf_expr: impl Into<ElemValue>,
        br_expr: impl Into<ElemValue>,
        vt_expr: impl Into<ElemValue>,
    ) -> Result<usize, CircuitError> {
        let is = self.value_expr(is_expr)?;
        let bf = self.value_expr(bf_expr)?;
        let br = self.value_expr(br_expr)?;
        let vt = self.value_expr(vt_expr)?;
        let vbe = self.port_expr(0);
        let vbc = self.port_expr(1);
        let ef = self.capped_exp(self.div(vbe, vt));
        let er = self.capped_exp(self.div(vbc, vt));
        let ifwd = self.mul(is, self.sub(ef, ExprId::ONE));
        let irev = self.mul(is, self.sub(er, ExprId::ONE));
        // alpha_r = br / (br + 1)
        let inv_alpha_r = self.div(self.add(br, ExprId::ONE), br);
        let ic = self.sub(ifwd, self.mul(irev, inv_alpha_r));
        let ib = self.add(self.div(ifwd, bf), self.div(irev, br));
        let ic = self.simplified(ic);
        let ib = self.simplified(ib);
        let ports = [(b, e), (b, c)];
        let first = self.add_nonlinear_current(c, e, &ports, ic);
        self.add_nonlinear_current(b, e, &ports, ib);
        Ok(first)
    }
}

// ----------------------------------------------------------------------
// Plan internals
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) enum LinValue {
    Static(f64),
    Param {
        index: u32,
        inverse: bool,
    },
    /// A two-parameter monomial `p_a * p_b` (or its reciprocal).
    Pair {
        a: u32,
        b: u32,
        inverse: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RhsValue {
    Static(f64),
    Param(u32),
}

/// Which per-corner numeric scale applies to a static linear stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScaleKind {
    None,
    /// A resistor conductance `1/R`; scaled by `1/scale_r`.
    Resistor,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearStamp {
    pub row: u32,
    pub col: u32,
    pub slot: u32,
    pub value: LinValue,
    pub sign: f64,
    pub scale: ScaleKind,
    /// Parametric-element group id (`u32::MAX` for static incidence stamps).
    pub branch: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RhsStamp {
    pub row: u32,
    pub value: RhsValue,
    pub sign: f64,
}

/// One capacitor collected during transient compilation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CapacitorStamp {
    /// `(row, col, sign)` matrix entries of the `alpha_0 C` conductance stamp.
    pub terms: [(u32, u32, f64); 4],
    pub n_terms: u8,
    /// `(row, sign)` history-current injections into the RHS.
    pub history: [(u32, f64); 2],
    pub n_history: u8,
    pub value: LinValue,
    /// MNA unknowns of the two terminals (for `v_prev = V_p - V_n`).
    pub p_unk: Option<u32>,
    pub n_unk: Option<u32>,
}

/// One inductor collected during transient compilation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InductorStamp {
    pub value: LinValue,
    /// Branch-equation diagonal row receiving `-alpha_0 L`.
    pub diag_row: u32,
    /// Branch-equation row receiving the history voltage.
    pub history_row: u32,
}

/// Reactive elements collected while a transient plan's pattern is built.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReactiveStamps {
    pub caps: Vec<CapacitorStamp>,
    pub inductors: Vec<InductorStamp>,
}

#[derive(Clone, Copy, Debug)]
enum InputRef {
    Node(u32),
    Param(u32),
}

#[derive(Clone, Copy, Debug)]
enum AcBaseValue {
    Static(f64),
    Param(u32),
    Pair { a: u32, b: u32, inverse: bool },
}

use crate::ac_simd::AlignedBuf;

/// Per-worker zero-allocation scratch for the Newton/sweep hot loops.
#[derive(Default)]
struct DcWorker {
    vals: AlignedBuf,
    r: AlignedBuf,
    rhs: AlignedBuf,
    x_perm: AlignedBuf,
    inv: AlignedBuf,
    x: AlignedBuf,
    coeff: AlignedBuf,
    lin_base: AlignedBuf,
    src: AlignedBuf,
    vars: AlignedBuf,
    outs: AlignedBuf,
    adj_outs: AlignedBuf,
    params_pad: AlignedBuf,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
    adj_out_ptrs: Vec<*mut f64>,
}

impl DcWorker {
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        slots: usize,
        n: usize,
        n_linear: usize,
        n_inputs: usize,
        n_outs: usize,
        n_adj_outs: usize,
        n_params: usize,
        w: usize,
    ) {
        self.vals.ensure(slots * w);
        self.r.ensure(n * w);
        self.rhs.ensure(n * w);
        self.x_perm.ensure(n * w);
        self.inv.ensure(n * w);
        self.x.ensure(n * w);
        self.coeff.ensure(n_linear.max(1) * w);
        self.lin_base.ensure(slots * w);
        self.src.ensure(n * w);
        self.vars.ensure(n_inputs * w);
        self.outs.ensure(n_outs * w);
        self.adj_outs.ensure(n_adj_outs.max(1) * w);
        self.params_pad.ensure(n_params * w);
        let bits = self.vars.as_mut_slice().as_ptr();
        self.var_ptrs.clear();
        self.var_ptrs.reserve(n_inputs);
        for i in 0..n_inputs {
            // SAFETY: `i < n_inputs` and the buffer is `n_inputs * w` long.
            self.var_ptrs.push(unsafe { bits.add(i * w) });
        }
        let obits = self.outs.as_mut_slice().as_ptr();
        self.out_ptrs.clear();
        self.out_ptrs.reserve(n_outs);
        for i in 0..n_outs {
            // SAFETY: `i < n_outs` and the buffer is `n_outs * w` long.
            self.out_ptrs.push(unsafe { obits.add(i * w) as *mut f64 });
        }
        let abits = self.adj_outs.as_mut_slice().as_ptr();
        self.adj_out_ptrs.clear();
        self.adj_out_ptrs.reserve(n_adj_outs);
        for i in 0..n_adj_outs {
            // SAFETY: `i < n_adj_outs` and the buffer is `n_adj_outs * w` long.
            self.adj_out_ptrs
                .push(unsafe { abits.add(i * w) as *mut f64 });
        }
    }
    /// Sizes the fused reverse-program output buffer. Only the adjoint entry
    /// points call this, so a forward-only plan never allocates it.
    fn ensure_adjoint(&mut self, n_adj_outs: usize, w: usize) {
        self.adj_outs.ensure(n_adj_outs.max(1) * w);
        let bits = self.adj_outs.as_mut_slice().as_ptr();
        self.adj_out_ptrs.clear();
        self.adj_out_ptrs.reserve(n_adj_outs);
        for i in 0..n_adj_outs {
            // SAFETY: `i < n_adj_outs` and the buffer is `n_adj_outs * w` long.
            self.adj_out_ptrs
                .push(unsafe { bits.add(i * w) as *mut f64 });
        }
    }
}

thread_local! {
    static DC_WORKER: RefCell<DcWorker> = RefCell::new(DcWorker::default());
    static DC_ADJ_STATE: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::default());
}

fn with_worker<R>(f: impl FnOnce(&mut DcWorker) -> R) -> R {
    DC_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

struct NewtonOutcome {
    converged: u32,
    iters: [usize; 8],
    residuals: [f64; 8],
}

/// A compiled nonlinear DC plan.
#[derive(Clone)]
pub struct NonlinearDcPlan {
    n: usize,
    n_nodes: usize,
    slots: usize,
    fill: usize,
    plan: SparseLuPlan,
    u_off: Vec<u32>,
    u_col: Vec<u32>,
    u_slot: Vec<u32>,
    l_off: Vec<u32>,
    l_op: Vec<u32>,
    linear: Vec<LinearStamp>,
    linear_entries: Vec<(u32, u32, u32)>,
    rhs_stamps: Vec<RhsStamp>,
    diag_slots: Vec<usize>,
    program: FlatProgram,
    inputs: Vec<InputRef>,
    n_outs: usize,
    current_stamps: Vec<CurrentStamp>,
    jac_stamps: Vec<JacStamp>,
    reverse_jac_stamps: Vec<JacStamp>,
    ac_deriv_outs: Vec<u32>,
    ac_base_values: Vec<AcBaseValue>,
    n_params: usize,
    param_names: Vec<String>,
    param_symbols: Vec<SymbolId>,
    adjoint_linear: Vec<crate::adjoint::LinearParamDeriv>,
    adjoint_rhs: Vec<crate::adjoint::RhsParamDeriv>,
    adjoint_program: crate::adjoint::AdjointProgram,
    adjoint_stamps: Vec<crate::adjoint::PartialStamp>,
    net: Netlist,
    devices: Vec<NonlinearCurrent>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx2: Option<std::sync::Arc<zym_jit::NativeKernel>>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx512: Option<std::sync::Arc<zym_jit::NativeKernel>>,
}

impl std::fmt::Debug for NonlinearDcPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonlinearDcPlan")
            .field("unknowns", &self.n)
            .field("slots", &self.slots)
            .field("fill", &self.fill)
            .field("outputs", &self.n_outs)
            .field("params", &self.n_params)
            .finish()
    }
}

impl NonlinearDcPlan {
    /// Compiles the merged sparsity pattern, static ordering and fused
    /// symbolic Jacobian programme. This is the only place that runs symbolic
    /// differentiation, Markowitz ordering and JIT lowering.
    pub fn compile(netlist: &NonlinearNetlist) -> Result<Self, CircuitError> {
        let n = netlist.net.unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        let n_nodes = netlist.net.nodes() as usize - 1;
        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        // A tiny diagonal conductance is part of the compiled structure.
        for i in 0..n_nodes {
            pattern[i].insert(i);
        }

        let mut linear: Vec<LinearStamp> = Vec::new();
        let mut rhs_stamps: Vec<RhsStamp> = Vec::new();
        {
            let mut add_pattern = |row: usize, col: usize| {
                if row < n && col < n {
                    pattern[row].insert(col);
                }
            };
            compile_linear_stamps(
                netlist,
                &mut linear,
                &mut rhs_stamps,
                None,
                &[],
                &mut add_pattern,
            )?;
        }

        // ------------------------------------------------------------------
        // Symbolic Jacobian fusion
        // ------------------------------------------------------------------
        let arena = &netlist.arena;
        let mut outputs: Vec<ExprId> = Vec::new();
        let mut current_stamps: Vec<CurrentStamp> = Vec::new();
        let mut jac_positions: Vec<(u32, u32, u32, bool)> = Vec::new();
        let mut ac_deriv_outs: Vec<u32> = Vec::new();
        let mut used_nodes: BTreeSet<u32> = BTreeSet::new();
        for device in &netlist.devices {
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(device.ports.len());
            for &(cp, cn) in &device.ports {
                let expr = if cp == cn {
                    ExprId::ZERO
                } else {
                    let vp = netlist.node_expr(cp);
                    let vn = netlist.node_expr(cn);
                    netlist.sub(vp, vn)
                };
                if cp != GND {
                    used_nodes.insert(cp.0);
                }
                if cn != GND {
                    used_nodes.insert(cn.0);
                }
                pairs.push((netlist.port_symbol(pairs.len()), expr));
            }
            let current =
                zym_rules::simplify_fast(arena, zym_rules::subs(arena, device.current, &pairs));
            let current_idx = outputs.len() as u32;
            outputs.push(current);
            let out_p = netlist.net.node_unknown(device.out_p).map(|u| u as u32);
            let out_n = netlist.net.node_unknown(device.out_n).map(|u| u as u32);
            if let Some(row) = out_p {
                current_stamps.push(CurrentStamp {
                    row,
                    out_idx: current_idx,
                    negate: false,
                });
            }
            if let Some(row) = out_n {
                current_stamps.push(CurrentStamp {
                    row,
                    out_idx: current_idx,
                    negate: true,
                });
            }
            for (j, &(cp, cn)) in device.ports.iter().enumerate() {
                let raw = zym_rules::diff(arena, device.current, netlist.port_symbol(j));
                let raw = zym_rules::simplify_fast(arena, raw);
                let deriv = zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs));
                let out_idx = outputs.len() as u32;
                outputs.push(deriv);
                ac_deriv_outs.push(out_idx);
                let mut push = |node: Option<u32>, col: NodeId, negate: bool| {
                    if let (Some(row), Some(col_unk)) =
                        (node, netlist.net.node_unknown(col).map(|u| u as u32))
                    {
                        jac_positions.push((out_idx, row, col_unk, negate));
                    }
                };
                push(out_p, cp, false);
                push(out_p, cn, true);
                push(out_n, cp, true);
                push(out_n, cn, false);
            }
        }
        for &(_, row, col, _) in &jac_positions {
            pattern[row as usize].insert(col as usize);
        }
        // Only the port-derivative outputs are needed to rebuild the Jacobian
        // in the reverse pass; the current outputs are residual-only.
        let mut reverse_index: HashMap<u32, u32> = HashMap::new();
        let mut reverse_base: Vec<ExprId> = Vec::new();
        for &(out_idx, _, _, _) in &jac_positions {
            if !reverse_index.contains_key(&out_idx) {
                reverse_index.insert(out_idx, reverse_base.len() as u32);
                reverse_base.push(outputs[out_idx as usize]);
            }
        }

        // ------------------------------------------------------------------
        // Input layout: node voltages first (ascending), then parameters.
        // ------------------------------------------------------------------
        let mut input_symbols: Vec<SymbolId> = Vec::new();
        let mut inputs: Vec<InputRef> = Vec::new();
        let mut seen_syms: HashSet<u32> = HashSet::new();
        let mut param_lookup: HashMap<u32, u32> = netlist
            .param_index
            .iter()
            .map(|(&sym, &index)| (sym, index as u32))
            .collect();
        let mut param_names = netlist.param_names.clone();
        let mut param_symbols = netlist.params.clone();
        for &node in &used_nodes {
            let sym = netlist.node_symbol(NodeId(node));
            input_symbols.push(sym);
            seen_syms.insert(sym.0);
            if let Some(unknown) = netlist.net.node_unknown(NodeId(node)) {
                inputs.push(InputRef::Node(unknown as u32));
            }
        }
        for out in &outputs {
            for sym in zym_rules::free_symbols(arena, *out) {
                if seen_syms.contains(&sym.0) {
                    continue;
                }
                let name = arena.symbols.name(sym);
                if let Some(node) = name
                    .strip_prefix(NODE_SYM_PREFIX)
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    if let Some(unknown) = netlist.net.node_unknown(NodeId(node)) {
                        input_symbols.push(sym);
                        seen_syms.insert(sym.0);
                        inputs.push(InputRef::Node(unknown as u32));
                    }
                    continue;
                }
                let index = match param_lookup.get(&sym.0) {
                    Some(&index) => index,
                    None => {
                        let index = param_names.len() as u32;
                        let name = arena.symbols.name(sym).to_string();
                        param_names.push(name);
                        param_symbols.push(sym);
                        param_lookup.insert(sym.0, index);
                        index
                    }
                };
                input_symbols.push(sym);
                seen_syms.insert(sym.0);
                inputs.push(InputRef::Param(index));
            }
        }

        // A purely linear DC plan has no outputs to evaluate; the empty
        // programme keeps the solver path allocation-free and valid.
        let (adjoint_partial_outputs, mut adjoint_stamps) =
            crate::adjoint::device_partials(netlist, &param_symbols);
        let adjoint_base = reverse_base.len() as u32;
        for stamp in &mut adjoint_stamps {
            stamp.out_idx += adjoint_base;
        }
        let adjoint_program = crate::adjoint::AdjointProgram::compile(
            arena,
            &reverse_base,
            &crate::adjoint::untag(&adjoint_partial_outputs),
            &input_symbols,
        )?;
        let adjoint_linear = crate::adjoint::linear_param_derivs(&linear);
        let adjoint_rhs = crate::adjoint::rhs_param_derivs(&rhs_stamps);
        let program = if outputs.is_empty() {
            FlatProgram::default()
        } else {
            let compiler = zym_jit::Compiler::new(zym_jit::CompileConfig::default());
            let program = compiler
                .compile_multi(arena, &outputs, &input_symbols, &[])
                .map_err(CircuitError::Jit)?;
            if program.n_inputs != inputs.len() || program.n_outputs() != outputs.len() {
                return Err(CircuitError::Shape(
                    "fused nonlinear programme input/output mismatch".into(),
                ));
            }
            program
        };

        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        let (native_avx2, native_avx512) = if outputs.is_empty() {
            (None, None)
        } else {
            let avx2 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx2,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(std::sync::Arc::new);
            let avx512 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx512,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(std::sync::Arc::new);
            (avx2, avx512)
        };

        // ------------------------------------------------------------------
        // One ordering + one static factorization schedule for all corners.
        // ------------------------------------------------------------------
        if pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = markowitz_order(&pattern, n);
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let plan = compile_with_ordering(&pattern, &ordering).ok_or(CircuitError::Singular)?;
        let slot_of: HashMap<(usize, usize), usize> = plan
            .input_map
            .iter()
            .map(|&(r, c, slot)| ((r, c), slot))
            .collect();
        let slot = |r: u32, c: u32| -> Result<u32, CircuitError> {
            slot_of
                .get(&(r as usize, c as usize))
                .copied()
                .map(|s| s as u32)
                .ok_or_else(|| {
                    CircuitError::Shape(format!("DC stamp ({r}, {c}) outside compiled pattern"))
                })
        };
        for stamp in &mut linear {
            stamp.slot = slot(stamp.row, stamp.col)?;
        }
        let mut linear_entries = Vec::with_capacity(linear.len());
        for (index, stamp) in linear.iter().enumerate() {
            linear_entries.push((stamp.row, stamp.col, index as u32));
        }
        let jac_stamps: Vec<JacStamp> = jac_positions
            .iter()
            .map(|&(out_idx, row, col, negate)| {
                Ok(JacStamp {
                    out_idx,
                    slot: slot(row, col)?,
                    negate,
                })
            })
            .collect::<Result<_, CircuitError>>()?;
        let reverse_jac_stamps: Vec<JacStamp> = jac_positions
            .iter()
            .map(|&(out_idx, row, col, negate)| {
                Ok(JacStamp {
                    out_idx: reverse_index[&out_idx],
                    slot: slot(row, col)?,
                    negate,
                })
            })
            .collect::<Result<_, CircuitError>>()?;
        let diag_slots: Vec<usize> = (0..n_nodes)
            .filter_map(|i| slot_of.get(&(i, i)).copied())
            .collect();
        if diag_slots.len() != n_nodes {
            return Err(CircuitError::Singular);
        }

        let mut u_off = Vec::with_capacity(n + 1);
        let mut u_col = Vec::new();
        let mut u_slot = Vec::new();
        for row in &plan.u_rows {
            u_off.push(u_col.len() as u32);
            for &(c, slot) in row {
                u_col.push(c as u32);
                u_slot.push(slot as u32);
            }
        }
        u_off.push(u_col.len() as u32);
        let (l_off, l_op) = dc_simd::build_l_groups(&plan);
        let ac_base_values = netlist
            .net
            .elements()
            .iter()
            .map(|element| match element.value() {
                ElemValue::Numeric(v) => {
                    if v.is_finite() {
                        Ok(AcBaseValue::Static(v))
                    } else {
                        Err(CircuitError::NonRationalValue)
                    }
                }
                ElemValue::Rational(n, d) => Ok(AcBaseValue::Static(n as f64 / d as f64)),
                ElemValue::Sym(sym) => {
                    let index = *netlist
                        .param_index
                        .get(&sym.0)
                        .ok_or(CircuitError::NonNumericValue)?;
                    Ok(AcBaseValue::Param(index as u32))
                }
                ElemValue::Expr(expr) => match zym_jit::eval_f64(arena, expr) {
                    Ok(value) if value.is_finite() => Ok(AcBaseValue::Static(value)),
                    Ok(_) => Err(CircuitError::NonRationalValue),
                    Err(err) => match parse_param_pair(netlist, expr) {
                        Some((a, b)) => Ok(AcBaseValue::Pair {
                            a,
                            b,
                            inverse: false,
                        }),
                        None => Err(CircuitError::Jit(err)),
                    },
                },
            })
            .collect::<Result<Vec<_>, CircuitError>>()?;

        Ok(Self {
            n,
            n_nodes,
            slots: plan.n_slots,
            fill: plan.fill,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
            plan,
            linear,
            linear_entries,
            rhs_stamps,
            diag_slots,
            program,
            inputs,
            n_outs: outputs.len(),
            current_stamps,
            jac_stamps,
            reverse_jac_stamps,
            ac_deriv_outs,
            ac_base_values,
            n_params: param_names.len(),
            param_names,
            param_symbols,
            adjoint_linear,
            adjoint_rhs,
            adjoint_program,
            adjoint_stamps,
            net: netlist.net.clone(),
            devices: netlist.devices.clone(),
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx2,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx512,
        })
    }

    pub fn unknowns(&self) -> usize {
        self.n
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn fill(&self) -> usize {
        self.fill
    }

    pub fn param_count(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.param_symbols
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    pub fn output_count(&self) -> usize {
        self.n_outs
    }

    pub fn program(&self) -> &FlatProgram {
        &self.program
    }

    pub fn sparse_plan(&self) -> &SparseLuPlan {
        &self.plan
    }

    pub fn netlist(&self) -> &Netlist {
        &self.net
    }

    pub fn devices(&self) -> &[NonlinearCurrent] {
        &self.devices
    }

    fn sched(&self) -> RealSched<'_> {
        RealSched {
            n: self.n,
            pivot_slots: &self.plan.pivot_slots,
            pivot_ops: &self.plan.pivot_ops,
            ops: &self.plan.ops,
            src_slots: &self.plan.src_slots,
            dst_slots: &self.plan.dst_slots,
            u_off: &self.u_off,
            u_col: &self.u_col,
            u_slot: &self.u_slot,
            l_off: &self.l_off,
            l_op: &self.l_op,
            row_perm: &self.plan.row_perm,
            col_perm: &self.plan.col_perm,
        }
    }

    // ------------------------------------------------------------------
    // Evaluation
    // ------------------------------------------------------------------

    fn fill_program_vars(&self, w: usize, wk: &mut DcWorker) {
        let x = wk.x.as_mut_slice();
        let vars = wk.vars.as_mut_slice();
        for (index, input) in self.inputs.iter().enumerate() {
            match *input {
                InputRef::Node(u) => {
                    let src = &x[u as usize * w..u as usize * w + w];
                    vars[index * w..index * w + w].copy_from_slice(src);
                }
                InputRef::Param(p) => {
                    for lane in 0..w {
                        vars[index * w + lane] =
                            wk.params_pad.as_mut_slice()[lane * self.n_params + p as usize];
                    }
                }
            }
        }
    }

    fn eval_program_x(
        &self,
        kernel: RealKernel,
        w: usize,
        wk: &mut DcWorker,
    ) -> Result<(), CircuitError> {
        if self.n_outs == 0 {
            return Ok(());
        }
        self.fill_program_vars(w, wk);
        self.run_jit(kernel, w, wk)
    }

    fn eval_adjoint_x(
        &self,
        kernel: RealKernel,
        w: usize,
        wk: &mut DcWorker,
    ) -> Result<(), CircuitError> {
        if self.adjoint_program.output_count() == 0 {
            return Ok(());
        }
        self.fill_program_vars(w, wk);
        self.adjoint_program
            .run_real(kernel, &wk.var_ptrs, &wk.adj_out_ptrs, w)
    }

    fn run_jit(&self, kernel: RealKernel, w: usize, wk: &mut DcWorker) -> Result<(), CircuitError> {
        #[cfg(not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        )))]
        let _ = kernel;
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        {
            let native = match kernel {
                RealKernel::Avx2 => self.native_avx2.as_deref(),
                RealKernel::Avx512 => self.native_avx512.as_deref(),
                RealKernel::Scalar => None,
            };
            if let Some(native) = native {
                // SAFETY: the worker pointer tables point at `n_inputs` and
                // `n_outs` columns of exactly `w` f64s, and this call owns all
                // of them for the duration.
                unsafe {
                    native.run_real(&wk.var_ptrs, &wk.out_ptrs, std::ptr::null(), 1);
                }
                return Ok(());
            }
        }
        zym_jit::eval_multi_real_ptrs_into(&self.program, &wk.var_ptrs, &[], &wk.out_ptrs, w)
            .map_err(CircuitError::Jit)
    }

    /// Evaluates the fused programme at `n_cases` operating points.
    ///
    /// `dc` is case-major (`n_cases * unknowns`), `params` is case-major
    /// (`n_cases * param_count`) and `out` receives `n_cases * output_count`.
    pub fn eval_outputs_into(
        &self,
        dc: &[f64],
        params: &[f64],
        n_cases: usize,
        mode: SimdMode,
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        if dc.len() < n_cases * self.n
            || params.len() < n_cases * self.n_params
            || out.len() < n_cases * self.n_outs
        {
            return Err(CircuitError::Shape("DC evaluation buffer too short".into()));
        }
        if self.n_outs == 0 {
            return Ok(());
        }
        let kernel = dc_kernel(mode);
        let w = kernel.width();
        with_worker(|wk| {
            wk.ensure(
                self.slots,
                self.n,
                self.linear.len(),
                self.inputs.len(),
                self.n_outs,
                0,
                self.n_params,
                w,
            );
            let mut case = 0;
            while case < n_cases {
                let real = (n_cases - case).min(w);
                self.fill_vars_rows(dc, params, case, real, w, wk);
                self.run_jit(kernel, w, wk)?;
                let outs = wk.outs.as_mut_slice();
                for lane in 0..real {
                    let row = &outs[lane..];
                    let dst =
                        &mut out[(case + lane) * self.n_outs..(case + lane + 1) * self.n_outs];
                    for (o, value) in dst.iter_mut().enumerate() {
                        *value = row[o * w];
                    }
                }
                case += real;
            }
            Ok(())
        })
    }

    fn fill_vars_rows(
        &self,
        dc: &[f64],
        params: &[f64],
        case: usize,
        real: usize,
        w: usize,
        wk: &mut DcWorker,
    ) {
        let vars = wk.vars.as_mut_slice();
        for (index, input) in self.inputs.iter().enumerate() {
            for lane in 0..w {
                let source = case + lane.min(real.saturating_sub(1));
                vars[index * w + lane] = match *input {
                    InputRef::Node(u) => dc[source * self.n + u as usize],
                    InputRef::Param(p) => params[source * self.n_params + p as usize],
                };
            }
        }
    }

    // ------------------------------------------------------------------
    // Newton
    // ------------------------------------------------------------------

    /// Fills the per-lane parameter rows, static linear coefficients, source
    /// vector and Jacobian base for one block. Also (re)initialises `wk.x`.
    #[allow(clippy::too_many_arguments)]
    fn prepare_block(
        &self,
        params: &[f64],
        real_lanes: usize,
        w: usize,
        gmin: f64,
        source_scale: f64,
        initial: Option<&[f64]>,
        wk: &mut DcWorker,
    ) {
        wk.ensure(
            self.slots,
            self.n,
            self.linear.len(),
            self.inputs.len(),
            self.n_outs,
            self.adjoint_program.output_count(),
            self.n_params,
            w,
        );
        // Pad the per-case parameter rows to all `w` lanes.
        {
            let pad = wk.params_pad.as_mut_slice();
            for lane in 0..w {
                let source = lane.min(real_lanes.saturating_sub(1));
                for p in 0..self.n_params {
                    pad[lane * self.n_params + p] = params[source * self.n_params + p];
                }
            }
        }
        {
            let x = wk.x.as_mut_slice();
            match initial {
                Some(init) => x[..self.n * w].copy_from_slice(init),
                None => x[..self.n * w].fill(0.0),
            }
        }
        // Per-lane linear coefficients, static matrix values and sources.
        {
            let coeff = wk.coeff.as_mut_slice();
            for (index, stamp) in self.linear.iter().enumerate() {
                for lane in 0..w {
                    let value = match stamp.value {
                        LinValue::Static(v) => v,
                        LinValue::Param { index, inverse } => {
                            let p =
                                wk.params_pad.as_mut_slice()[lane * self.n_params + index as usize];
                            if inverse {
                                1.0 / p
                            } else {
                                p
                            }
                        }
                        LinValue::Pair { a, b, inverse } => {
                            let pa =
                                wk.params_pad.as_mut_slice()[lane * self.n_params + a as usize];
                            let pb =
                                wk.params_pad.as_mut_slice()[lane * self.n_params + b as usize];
                            let v = pa * pb;
                            if inverse {
                                1.0 / v
                            } else {
                                v
                            }
                        }
                    };
                    coeff[index * w + lane] = stamp.sign * value;
                }
            }
            let lin_base = wk.lin_base.as_mut_slice();
            lin_base[..self.slots * w].fill(0.0);
            for (index, stamp) in self.linear.iter().enumerate() {
                let slot = stamp.slot as usize * w;
                for lane in 0..w {
                    lin_base[slot + lane] += coeff[index * w + lane];
                }
            }
            for &slot in &self.diag_slots {
                let base = slot * w;
                for lane in 0..w {
                    lin_base[base + lane] += gmin;
                }
            }
            let src = wk.src.as_mut_slice();
            src[..self.n * w].fill(0.0);
            for stamp in &self.rhs_stamps {
                // Per-lane sources use the lane's own parameter row.
                for lane in 0..w {
                    let v = match stamp.value {
                        RhsValue::Static(v) => v,
                        RhsValue::Param(index) => {
                            wk.params_pad.as_mut_slice()[lane * self.n_params + index as usize]
                        }
                    };
                    let row = stamp.row as usize * w;
                    src[row + lane] += stamp.sign * v * source_scale;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn newton_block(
        &self,
        kernel: RealKernel,
        w: usize,
        params: &[f64],
        real_lanes: usize,
        initial: Option<&[f64]>,
        config: &DcSolveConfig,
        gmin: f64,
        source_scale: f64,
        max_iters: usize,
    ) -> Result<NewtonOutcome, CircuitError> {
        let mut outcome = NewtonOutcome {
            converged: 0,
            iters: [0; 8],
            residuals: [f64::INFINITY; 8],
        };
        if real_lanes == 0 {
            return Ok(outcome);
        }
        with_worker(|wk| {
            self.prepare_block(params, real_lanes, w, gmin, source_scale, initial, wk);

            let mut active: u32 = ((1u32 << real_lanes) - 1) & 0xFF;
            let mut iter = 0usize;
            let mut bad: u32 = 0;
            let tol_v = config.abs_tol_v;
            let rel_v = config.rel_tol_v;
            let tol_i = config.abs_tol_i;
            let step_cap = config.max_step_v;
            while iter < max_iters && active != 0 {
                iter += 1;
                self.eval_program_x(kernel, w, wk)?;
                {
                    let vals = wk.vals.as_mut_slice();
                    let lin_base = wk.lin_base.as_mut_slice();
                    vals[..self.slots * w].copy_from_slice(&lin_base[..self.slots * w]);
                }
                {
                    let outs = wk.outs.as_mut_slice();
                    let vals = wk.vals.as_mut_slice();
                    dc_simd::stamp_jacobian(kernel, &self.jac_stamps, outs, vals, w);
                }
                let mut lane_res = [0.0f64; 8];
                {
                    let r = wk.r.as_mut_slice();
                    r[..self.n * w].fill(0.0);
                    let x = wk.x.as_mut_slice();
                    let coeff = wk.coeff.as_mut_slice();
                    let outs = wk.outs.as_mut_slice();
                    dc_simd::residual(
                        kernel,
                        &self.linear_entries,
                        coeff,
                        x,
                        r,
                        &self.current_stamps,
                        outs,
                        gmin,
                        self.n_nodes,
                        w,
                    );
                    let src = wk.src.as_mut_slice();
                    for row in 0..self.n {
                        for lane in 0..w {
                            r[row * w + lane] -= src[row * w + lane];
                        }
                    }
                    for lane in 0..real_lanes {
                        let mut max = 0.0f64;
                        for row in 0..self.n {
                            max = max.max(r[row * w + lane].abs());
                        }
                        lane_res[lane] = max;
                    }
                }
                {
                    let r = wk.r.as_mut_slice();
                    let rhs = wk.rhs.as_mut_slice();
                    dc_simd::permute_rhs(kernel, &self.plan.row_perm, r, rhs, w);
                }
                {
                    let vals = wk.vals.as_mut_slice();
                    let rhs = wk.rhs.as_mut_slice();
                    let x_perm = wk.x_perm.as_mut_slice();
                    let inv = wk.inv.as_mut_slice();
                    let bad_mask =
                        dc_simd::solve_block(kernel, &self.sched(), vals, rhs, x_perm, inv);
                    if bad_mask != 0 {
                        // Only lanes that were still solving can become newly
                        // bad; a lane frozen by convergence must stay converged.
                        let newly_bad = bad_mask & active;
                        bad |= newly_bad;
                        active &= !newly_bad;
                    }
                }
                // Scatter the permuted solution into the residual buffer and
                // apply it to every still-active lane.
                {
                    let dx = wk.r.as_mut_slice();
                    let x_perm = wk.x_perm.as_mut_slice();
                    for (k, &col) in self.plan.col_perm.iter().enumerate() {
                        for lane in 0..w {
                            dx[col * w + lane] = x_perm[k * w + lane];
                        }
                    }
                    let x = wk.x.as_mut_slice();
                    for lane in 0..real_lanes {
                        let bit = 1u32 << lane;
                        if active & bit == 0 {
                            continue;
                        }
                        let mut xmax = 0.0f64;
                        let mut step = 0.0f64;
                        for node in 0..self.n_nodes {
                            xmax = xmax.max(x[node * w + lane].abs());
                            step = step.max(dx[node * w + lane].abs());
                        }
                        let converged = step <= tol_v + rel_v * xmax && lane_res[lane] <= tol_i;
                        if converged {
                            outcome.converged |= bit;
                            outcome.iters[lane] = iter;
                            outcome.residuals[lane] = lane_res[lane];
                            active &= !bit;
                        } else if !step.is_finite() {
                            active &= !bit;
                            outcome.iters[lane] = iter;
                            outcome.residuals[lane] = f64::INFINITY;
                            bad |= bit;
                        } else {
                            for node in 0..self.n_nodes {
                                let d = dx[node * w + lane].clamp(-step_cap, step_cap);
                                x[node * w + lane] += d;
                            }
                            for i in self.n_nodes..self.n {
                                x[i * w + lane] += dx[i * w + lane];
                            }
                        }
                    }
                }
            }
            for lane in 0..real_lanes {
                let bit = 1u32 << lane;
                if outcome.residuals[lane].is_infinite() {
                    outcome.residuals[lane] = f64::NAN;
                }
                if active & bit != 0 {
                    outcome.iters[lane] = iter.max(1);
                }
                if bad & bit != 0 {
                    outcome.converged &= !bit;
                }
            }
            Ok(outcome)
        })
    }

    #[cold]
    fn fallback_lane(
        &self,
        x: &mut [f64],
        params: &[f64],
        config: &DcSolveConfig,
    ) -> Result<(usize, f64, bool), CircuitError> {
        let mut total_iters = 0usize;
        let mut last_res = f64::INFINITY;
        let mut ok = false;
        if config.enable_continuation {
            for &g in &[1e-3, 1e-6, 1e-9, config.gmin] {
                let outcome = self.newton_block(
                    RealKernel::Scalar,
                    1,
                    params,
                    1,
                    Some(x),
                    config,
                    g,
                    1.0,
                    config.max_iters,
                )?;
                total_iters += outcome.iters[0];
                last_res = outcome.residuals[0];
                with_worker(|wk| x.copy_from_slice(&wk.x.as_mut_slice()[..self.n]));
                ok = outcome.converged & 1 != 0;
            }
            if !ok {
                for &alpha in &[0.1, 0.25, 0.5, 0.75, 1.0] {
                    let outcome = self.newton_block(
                        RealKernel::Scalar,
                        1,
                        params,
                        1,
                        Some(x),
                        config,
                        config.gmin,
                        alpha,
                        config.max_iters,
                    )?;
                    total_iters += outcome.iters[0];
                    last_res = outcome.residuals[0];
                    with_worker(|wk| x.copy_from_slice(&wk.x.as_mut_slice()[..self.n]));
                    ok = outcome.converged & 1 != 0;
                }
            }
        } else {
            let outcome = self.newton_block(
                RealKernel::Scalar,
                1,
                params,
                1,
                Some(x),
                config,
                config.gmin,
                1.0,
                config.max_iters,
            )?;
            total_iters += outcome.iters[0];
            last_res = outcome.residuals[0];
            with_worker(|wk| x.copy_from_slice(&wk.x.as_mut_slice()[..self.n]));
            ok = outcome.converged & 1 != 0;
        }
        Ok((total_iters, last_res, ok))
    }

    /// Solves one `w`-lane block writing slice-local, case-major results.
    ///
    /// `params` has `real * param_count` entries, `out` has `real * unknowns`
    /// entries, and the three status slices have `real` entries each.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        kernel: RealKernel,
        w: usize,
        params: &[f64],
        real: usize,
        initial: Option<&[f64]>,
        config: &DcSolveConfig,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        let outcome = self.newton_block(
            kernel,
            w,
            params,
            real,
            initial,
            config,
            config.gmin,
            1.0,
            config.max_iters,
        )?;
        // Publish the fast-path state for every lane first.
        with_worker(|wk| {
            let x = wk.x.as_mut_slice();
            for lane in 0..real {
                for i in 0..self.n {
                    out[lane * self.n + i] = x[i * w + lane];
                }
            }
        });
        let mut fallbacks = 0usize;
        for lane in 0..real {
            let bit = 1u32 << lane;
            if outcome.converged & bit != 0 {
                iterations[lane] = outcome.iters[lane];
                residuals[lane] = outcome.residuals[lane];
                converged[lane] = true;
                continue;
            }
            fallbacks += 1;
            // Cold path: gather this lane and retry scalar continuation.
            let mut x = vec![0.0f64; self.n];
            {
                let mut finite = true;
                for i in 0..self.n {
                    let value = out[lane * self.n + i];
                    x[i] = value;
                    finite &= value.is_finite();
                }
                if !finite {
                    x.fill(0.0);
                }
            }
            let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
            let (iters, res, ok) = self.fallback_lane(&mut x, row, config)?;
            for i in 0..self.n {
                out[lane * self.n + i] = x[i];
            }
            iterations[lane] = iters.max(1);
            residuals[lane] = res;
            converged[lane] = ok;
        }
        Ok(fallbacks)
    }

    // ------------------------------------------------------------------
    // Public solve entry points
    // ------------------------------------------------------------------

    /// Solves one operating point for one parameter vector.
    pub fn solve_single(
        &self,
        params: &[f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<Vec<f64>, CircuitError> {
        let mut out = vec![0.0; self.n];
        self.solve_single_into(params, &mut out, config, mode)?;
        Ok(out)
    }

    /// Solves one operating point into a caller buffer.
    pub fn solve_single_into(
        &self,
        params: &[f64],
        out: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        self.solve_batch_into(params, 1, out, config, mode)
    }

    /// Solves `n_cases` operating points. `corners` is row-major
    /// (`n_cases * param_count`) and `out` receives row-major solutions
    /// (`n_cases * unknowns`).
    pub fn solve_batch_into(
        &self,
        corners: &[f64],
        n_cases: usize,
        out: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        self.solve_batch_into_with_initial_impl(corners, n_cases, None, out, config, mode, true)
    }

    /// Batch solve with an optional common warm start (`unknowns` long).
    pub fn solve_batch_into_with_initial(
        &self,
        corners: &[f64],
        n_cases: usize,
        initial: Option<&[f64]>,
        out: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        self.solve_batch_into_with_initial_impl(corners, n_cases, initial, out, config, mode, true)
    }

    /// [`solve_batch_into_with_initial`] with an explicit parallel-dispatch
    /// switch (small PVT batches stay on the calling thread).
    #[allow(clippy::too_many_arguments)]
    fn solve_batch_into_with_initial_impl(
        &self,
        corners: &[f64],
        n_cases: usize,
        initial: Option<&[f64]>,
        out: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
        allow_parallel: bool,
    ) -> Result<DcBatchResult, CircuitError> {
        let mut iterations = vec![0usize; n_cases];
        let mut residuals = vec![f64::INFINITY; n_cases];
        let mut converged = vec![false; n_cases];
        let fallback_cases = self.solve_batch_into_with_status_impl(
            corners,
            n_cases,
            initial,
            out,
            &mut iterations,
            &mut residuals,
            &mut converged,
            config,
            mode,
            allow_parallel,
        )?;
        let mut result = DcBatchResult {
            cases: n_cases,
            converged: 0,
            failed: 0,
            fallback_cases,
            blocks: n_cases.div_ceil(dc_adaptive_kernel(mode, n_cases).width()),
            iterations,
            residuals,
            converged_mask: converged,
            max_residual: 0.0,
            avg_iterations: 0.0,
        };
        result.finish();
        Ok(result)
    }

    /// Zero-allocation batch solve into caller-owned status buffers.
    ///
    /// Returns the number of cases that needed the cold scalar continuation.
    /// This is the hot entry point used to prove that the Newton loop itself
    /// performs no heap allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_into_with_status(
        &self,
        corners: &[f64],
        n_cases: usize,
        initial: Option<&[f64]>,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<usize, CircuitError> {
        self.solve_batch_into_with_status_impl(
            corners, n_cases, initial, out, iterations, residuals, converged, config, mode, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_batch_into_with_status_impl(
        &self,
        corners: &[f64],
        n_cases: usize,
        initial: Option<&[f64]>,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
        config: &DcSolveConfig,
        mode: SimdMode,
        allow_parallel: bool,
    ) -> Result<usize, CircuitError> {
        if corners.len() != n_cases * self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                n_cases * self.n_params,
                corners.len()
            )));
        }
        if out.len() < n_cases * self.n {
            return Err(CircuitError::Shape("DC output buffer is too short".into()));
        }
        if iterations.len() < n_cases || residuals.len() < n_cases || converged.len() < n_cases {
            return Err(CircuitError::Shape("DC status buffer is too short".into()));
        }
        if let Some(init) = initial {
            if init.len() < self.n {
                return Err(CircuitError::Shape("DC initial guess is too short".into()));
            }
        }
        let kernel = dc_adaptive_kernel(mode, n_cases);
        let w = kernel.width();
        let n_blocks = n_cases.div_ceil(w);
        iterations[..n_cases].fill(0);
        residuals[..n_cases].fill(f64::INFINITY);
        converged[..n_cases].fill(false);
        let mut fallback_cases = 0usize;

        let initial_block = initial.map(|init| {
            let mut expanded = vec![0.0f64; self.n * w];
            for lane in 0..w {
                for i in 0..self.n {
                    expanded[i * w + lane] = init[i];
                }
            }
            expanded
        });

        if !allow_parallel || n_blocks == 1 || cfg!(target_arch = "wasm32") {
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_cases - case0).min(w);
                fallback_cases += self.run_block(
                    kernel,
                    w,
                    &corners[case0 * self.n_params..(case0 + real) * self.n_params],
                    real,
                    initial_block.as_deref(),
                    config,
                    &mut out[case0 * self.n..(case0 + real) * self.n],
                    &mut iterations[case0..case0 + real],
                    &mut residuals[case0..case0 + real],
                    &mut converged[case0..case0 + real],
                )?;
            }
        } else {
            let out_ptr = SendPtr(out.as_mut_ptr());
            let it_ptr = SendPtr(iterations.as_mut_ptr());
            let res_ptr = SendPtr(residuals.as_mut_ptr());
            let conv_ptr = SendPtr(converged.as_mut_ptr());
            let init_ref = initial_block.as_deref();
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let fallback_total = std::sync::atomic::AtomicUsize::new(0);
            let this = self;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_cases - case0).min(w);
                let params = &corners[case0 * this.n_params..(case0 + real) * this.n_params];
                // SAFETY: every block owns a disjoint case range of every
                // output array, and `w` is compile-time bounded by 8.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.offset(case0 * this.n), real * this.n)
                };
                let it_slice =
                    unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(case0), real) };
                let res_slice =
                    unsafe { std::slice::from_raw_parts_mut(res_ptr.offset(case0), real) };
                let conv_slice =
                    unsafe { std::slice::from_raw_parts_mut(conv_ptr.offset(case0), real) };
                match this.run_block(
                    kernel, w, params, real, init_ref, config, out_slice, it_slice, res_slice,
                    conv_slice,
                ) {
                    Ok(count) => {
                        fallback_total.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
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
            fallback_cases = fallback_total.load(std::sync::atomic::Ordering::Relaxed);
        }
        Ok(fallback_cases)
    }

    /// Allocating batch solve.
    pub fn solve_batch(
        &self,
        corners: &[f64],
        n_cases: usize,
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<(Vec<f64>, DcBatchResult), CircuitError> {
        let mut out = vec![0.0; n_cases * self.n];
        let result = self.solve_batch_into(corners, n_cases, &mut out, config, mode)?;
        Ok((out, result))
    }

    // ------------------------------------------------------------------
    // Exact adjoint / sensitivity engine
    // ------------------------------------------------------------------

    /// Accumulates `-lambda^T dF/dp` for one lane into `out_row`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_lane_grad(
        &self,
        w: usize,
        lane: usize,
        lambda: &[f64],
        x: &[f64],
        adj_outs: &[f64],
        params: &[f64],
        out_row: &mut [f64],
    ) {
        let prow = lane * self.n_params;
        for d in &self.adjoint_linear {
            let p = params[prow + d.param as usize];
            let v = if d.other == u32::MAX {
                if d.inverse {
                    1.0 / p
                } else {
                    p
                }
            } else {
                let q = params[prow + d.other as usize];
                let product = p * q;
                if d.inverse {
                    1.0 / product
                } else {
                    product
                }
            };
            let dval = d.sign * if d.inverse { -v / p } else { v / p };
            out_row[d.param as usize] -=
                lambda[d.row as usize * w + lane] * dval * x[d.col as usize * w + lane];
        }
        for d in &self.adjoint_rhs {
            // F contains `-source`, so dF/dp = -sign and the adjoint flips it.
            out_row[d.param as usize] += lambda[d.row as usize * w + lane] * d.sign;
        }
        for st in &self.adjoint_stamps {
            out_row[st.param as usize] -= lambda[st.row as usize * w + lane]
                * st.f_sign
                * adj_outs[st.out_idx as usize * w + lane];
        }
    }

    /// Forward solve + final-factorisation + one adjoint pass for a block.
    ///
    /// Returns `(fallback_cases, converged, max_residual, bad_lane_mask)`.
    #[allow(clippy::too_many_arguments)]
    fn run_adjoint_block(
        &self,
        kernel: RealKernel,
        w: usize,
        params: &[f64],
        real: usize,
        probes: &[usize],
        d_loss: Option<&[f64]>,
        grads: Option<&mut [f64]>,
        sens: Option<&mut [f64]>,
        out_probes: &mut [f64],
        config: &DcSolveConfig,
    ) -> Result<(usize, usize, f64, u32), CircuitError> {
        DC_ADJ_STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.ensure(real * self.n);
            let x_star = state.as_mut_slice();
            let mut iterations = [0usize; 8];
            let mut residuals = [f64::INFINITY; 8];
            let mut converged_lane = [false; 8];
            let fallbacks = self.run_block(
                kernel,
                w,
                params,
                real,
                None,
                config,
                x_star,
                &mut iterations,
                &mut residuals,
                &mut converged_lane,
            )?;

            let bad_real = with_worker(|wk| -> Result<u32, CircuitError> {
                self.prepare_block(params, real, w, config.gmin, 1.0, None, wk);
                wk.ensure_adjoint(self.adjoint_program.output_count(), w);
                {
                    let x = wk.x.as_mut_slice();
                    for lane in 0..real {
                        for i in 0..self.n {
                            x[i * w + lane] = x_star[lane * self.n + i];
                        }
                    }
                    if real > 0 {
                        for lane in real..w {
                            let source = lane.min(real - 1);
                            for i in 0..self.n {
                                x[i * w + lane] = x_star[source * self.n + i];
                            }
                        }
                    }
                }
                let combined = self.adjoint_program.output_count() > 0;
                if combined {
                    self.eval_adjoint_x(kernel, w, wk)?;
                } else {
                    self.eval_program_x(kernel, w, wk)?;
                }
                {
                    let vals = wk.vals.as_mut_slice();
                    let lin_base = wk.lin_base.as_mut_slice();
                    vals[..self.slots * w].copy_from_slice(&lin_base[..self.slots * w]);
                }
                {
                    let vals = wk.vals.as_mut_slice();
                    if combined {
                        let adj = wk.adj_outs.as_mut_slice();
                        dc_simd::stamp_jacobian(
                            kernel,
                            &self.reverse_jac_stamps,
                            &adj[..self.adjoint_program.base_output_count() * w],
                            vals,
                            w,
                        );
                    } else {
                        let outs = wk.outs.as_mut_slice();
                        dc_simd::stamp_jacobian(kernel, &self.jac_stamps, outs, vals, w);
                    }
                }
                let bad = dc_simd::factor_block(
                    kernel,
                    &self.sched(),
                    wk.vals.as_mut_slice(),
                    wk.inv.as_mut_slice(),
                );
                let real_mask = if real >= 32 {
                    u32::MAX
                } else {
                    (1u32 << real) - 1
                };
                let bad_real = bad & real_mask;
                {
                    let x = wk.x.as_mut_slice();
                    for lane in 0..real {
                        for (j, &probe) in probes.iter().enumerate() {
                            out_probes[lane * probes.len() + j] = x[probe * w + lane];
                        }
                    }
                }

                let sched = self.sched();
                let rhs = wk.r.as_mut_slice();
                let lambda = wk.x_perm.as_mut_slice();
                let tmp = wk.src.as_mut_slice();
                let x = wk.x.as_mut_slice();
                let adj_outs = wk.adj_outs.as_mut_slice();
                if let Some(sens) = sens {
                    for (j, &probe) in probes.iter().enumerate() {
                        rhs[..self.n * w].fill(0.0);
                        for lane in 0..w {
                            rhs[probe * w + lane] = 1.0;
                        }
                        dc_simd::lu_solve_transpose_block(
                            kernel,
                            &sched,
                            wk.vals.as_mut_slice(),
                            wk.inv.as_mut_slice(),
                            rhs,
                            lambda,
                            tmp,
                            w,
                        );
                        for lane in 0..real {
                            let start = (lane * probes.len() + j) * self.n_params;
                            sens[start..start + self.n_params].fill(0.0);
                            self.accumulate_lane_grad(
                                w,
                                lane,
                                lambda,
                                x,
                                adj_outs,
                                params,
                                &mut sens[start..start + self.n_params],
                            );
                        }
                    }
                    if bad_real != 0 {
                        let stride = probes.len() * self.n_params;
                        for lane in 0..real {
                            if bad_real & (1u32 << lane) != 0 {
                                let start = lane * stride;
                                sens[start..start + stride].fill(f64::NAN);
                            }
                        }
                    }
                } else if let Some(grads) = grads {
                    rhs[..self.n * w].fill(0.0);
                    if let Some(dl) = d_loss {
                        for lane in 0..real {
                            for (j, &probe) in probes.iter().enumerate() {
                                rhs[probe * w + lane] = dl[lane * probes.len() + j];
                            }
                        }
                    }
                    dc_simd::lu_solve_transpose_block(
                        kernel,
                        &sched,
                        wk.vals.as_mut_slice(),
                        wk.inv.as_mut_slice(),
                        rhs,
                        lambda,
                        tmp,
                        w,
                    );
                    for lane in 0..real {
                        let start = lane * self.n_params;
                        grads[start..start + self.n_params].fill(0.0);
                        self.accumulate_lane_grad(
                            w,
                            lane,
                            lambda,
                            x,
                            adj_outs,
                            params,
                            &mut grads[start..start + self.n_params],
                        );
                    }
                    if bad_real != 0 {
                        for lane in 0..real {
                            if bad_real & (1u32 << lane) != 0 {
                                let start = lane * self.n_params;
                                grads[start..start + self.n_params].fill(f64::NAN);
                            }
                        }
                    }
                }
                Ok(bad_real)
            })?;

            for lane in 0..real {
                if bad_real & (1u32 << lane) != 0 {
                    converged_lane[lane] = false;
                }
            }
            let converged = converged_lane[..real].iter().filter(|&&ok| ok).count();
            let max_res = residuals[..real].iter().fold(0.0f64, |acc, &r| {
                if r.is_finite() {
                    acc.max(r.abs())
                } else {
                    acc
                }
            });
            Ok((fallbacks, converged, max_res, bad_real))
        })
    }

    fn infer_adjoint_corners(
        &self,
        corners: &[f64],
        probes: usize,
        aux_len: usize,
    ) -> Result<usize, CircuitError> {
        if self.n_params > 0 {
            if corners.len() % self.n_params != 0 {
                return Err(CircuitError::Shape(format!(
                    "corner buffer length {} is not a multiple of {} parameters",
                    corners.len(),
                    self.n_params
                )));
            }
            Ok(corners.len() / self.n_params)
        } else if probes > 0 {
            if aux_len % probes != 0 {
                return Err(CircuitError::Shape(
                    "adjoint auxiliary buffer has a non-integral corner count".into(),
                ));
            }
            Ok(aux_len / probes)
        } else {
            Ok(0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_adjoint_batch(
        &self,
        corners: &[f64],
        n_corners: usize,
        probes: &[usize],
        d_loss: Option<&[f64]>,
        out_probes: &mut [f64],
        grads: Option<&mut [f64]>,
        sens: Option<&mut [f64]>,
        config: &DcSolveConfig,
        mode: SimdMode,
        allow_parallel: bool,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_params = self.n_params;
        let n_probes = probes.len();
        for &probe in probes {
            if probe >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe unknown {probe} out of range ({} unknowns)",
                    self.n
                )));
            }
        }
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                n_corners * n_params,
                corners.len()
            )));
        }
        if out_probes.len() < n_corners * n_probes {
            return Err(CircuitError::Shape(
                "adjoint probe output buffer is too short".into(),
            ));
        }
        if let Some(dl) = d_loss {
            if dl.len() < n_corners * n_probes {
                return Err(CircuitError::Shape(
                    "d_loss_d_probes buffer is too short".into(),
                ));
            }
        }
        if let Some(g) = grads.as_ref() {
            if g.len() < n_corners * n_params {
                return Err(CircuitError::Shape(
                    "adjoint parameter gradient buffer is too short".into(),
                ));
            }
        }
        if let Some(s) = sens.as_ref() {
            if s.len() < n_corners * n_probes * n_params {
                return Err(CircuitError::Shape(
                    "adjoint sensitivity output buffer is too short".into(),
                ));
            }
        }

        let kernel = dc_adaptive_kernel(mode, n_corners);
        let w = kernel.width();
        let n_blocks = n_corners.div_ceil(w);
        let grads_ptr = grads.as_ref().map(|g| SendPtr(g.as_ptr() as *mut f64));
        let sens_ptr = sens.as_ref().map(|s| SendPtr(s.as_ptr() as *mut f64));
        let fallback_total = std::sync::atomic::AtomicUsize::new(0);
        let converged_total = std::sync::atomic::AtomicUsize::new(0);
        let max_res_bits = std::sync::atomic::AtomicU64::new(0);

        if !allow_parallel || n_blocks <= 1 || cfg!(target_arch = "wasm32") {
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let params = &corners[case0 * n_params..(case0 + real) * n_params];
                let dl = d_loss.map(|dl| &dl[case0 * n_probes..(case0 + real) * n_probes]);
                let grads_slice = grads_ptr.as_ref().map(|ptr| unsafe {
                    std::slice::from_raw_parts_mut(ptr.offset(case0 * n_params), real * n_params)
                });
                let sens_slice = sens_ptr.as_ref().map(|ptr| unsafe {
                    std::slice::from_raw_parts_mut(
                        ptr.offset(case0 * n_probes * n_params),
                        real * n_probes * n_params,
                    )
                });
                let (fallbacks, converged, max_res, _) = self.run_adjoint_block(
                    kernel,
                    w,
                    params,
                    real,
                    probes,
                    dl,
                    grads_slice,
                    sens_slice,
                    &mut out_probes[case0 * n_probes..(case0 + real) * n_probes],
                    config,
                )?;
                fallback_total.fetch_add(fallbacks, std::sync::atomic::Ordering::Relaxed);
                converged_total.fetch_add(converged, std::sync::atomic::Ordering::Relaxed);
                max_res_bits.fetch_max(max_res.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            let out_ptr = SendPtr(out_probes.as_mut_ptr());
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let this = self;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let params = &corners[case0 * n_params..(case0 + real) * n_params];
                let dl = d_loss.map(|dl| &dl[case0 * n_probes..(case0 + real) * n_probes]);
                let grads_slice = grads_ptr.as_ref().map(|ptr| unsafe {
                    std::slice::from_raw_parts_mut(ptr.offset(case0 * n_params), real * n_params)
                });
                let sens_slice = sens_ptr.as_ref().map(|ptr| unsafe {
                    std::slice::from_raw_parts_mut(
                        ptr.offset(case0 * n_probes * n_params),
                        real * n_probes * n_params,
                    )
                });
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.offset(case0 * n_probes),
                        real * n_probes,
                    )
                };
                match this.run_adjoint_block(
                    kernel,
                    w,
                    params,
                    real,
                    probes,
                    dl,
                    grads_slice,
                    sens_slice,
                    out_slice,
                    config,
                ) {
                    Ok((fallbacks, converged, max_res, _)) => {
                        fallback_total.fetch_add(fallbacks, std::sync::atomic::Ordering::Relaxed);
                        converged_total.fetch_add(converged, std::sync::atomic::Ordering::Relaxed);
                        max_res_bits
                            .fetch_max(max_res.to_bits(), std::sync::atomic::Ordering::Relaxed);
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
        }

        let fallback_cases = fallback_total.load(std::sync::atomic::Ordering::Relaxed);
        let converged = converged_total.load(std::sync::atomic::Ordering::Relaxed);
        Ok(DcBatchResult {
            cases: n_corners,
            converged,
            failed: n_corners.saturating_sub(converged),
            fallback_cases,
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: f64::from_bits(max_res_bits.load(std::sync::atomic::Ordering::Relaxed)),
            avg_iterations: 0.0,
        })
    }

    /// Exact adjoint VJP of a converged DC operating point.
    ///
    /// `corners` is `n_corners * param_count`, `d_loss_d_probes` is
    /// `n_corners * n_probes` and the two output buffers are
    /// `n_corners * n_probes` / `n_corners * param_count`. The corner count is
    /// inferred from the buffer lengths. Performs no heap allocation after the
    /// thread-local scratch has been warmed up.
    pub fn solve_batch_vjp_into(
        &self,
        corners: &[f64],
        probe_unknowns: &[usize],
        d_loss_d_probes: &[f64],
        out_probes: &mut [f64],
        out_param_grads: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_corners =
            self.infer_adjoint_corners(corners, probe_unknowns.len(), d_loss_d_probes.len())?;
        self.solve_adjoint_batch(
            corners,
            n_corners,
            probe_unknowns,
            Some(d_loss_d_probes),
            out_probes,
            Some(out_param_grads),
            None,
            config,
            mode,
            true,
        )
    }

    /// Exact full probe Jacobian `d x_probe / d p`.
    ///
    /// The output layout is `[corner][probe][param]`. `J(x*)` is factored once
    /// per block and then reused by one transpose solve per probe, so the cost
    /// is `O(n_probes)` and completely independent of the parameter count.
    pub fn solve_batch_sensitivities_into(
        &self,
        corners: &[f64],
        probe_unknowns: &[usize],
        out_probes: &mut [f64],
        out_sensitivities: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        let n_corners =
            self.infer_adjoint_corners(corners, probe_unknowns.len(), out_probes.len())?;
        self.solve_adjoint_batch(
            corners,
            n_corners,
            probe_unknowns,
            None,
            out_probes,
            None,
            Some(out_sensitivities),
            config,
            mode,
            true,
        )
    }

    /// Allocating [`Self::solve_batch_vjp_into`] wrapper.
    pub fn solve_batch_vjp(
        &self,
        corners: &[f64],
        probe_unknowns: &[usize],
        d_loss_d_probes: &[f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<(Vec<f64>, Vec<f64>, DcBatchResult), CircuitError> {
        let n_corners =
            self.infer_adjoint_corners(corners, probe_unknowns.len(), d_loss_d_probes.len())?;
        let mut out_probes = vec![0.0; n_corners * probe_unknowns.len()];
        let mut grads = vec![0.0; n_corners * self.n_params];
        let result = self.solve_batch_vjp_into(
            corners,
            probe_unknowns,
            d_loss_d_probes,
            &mut out_probes,
            &mut grads,
            config,
            mode,
        )?;
        Ok((out_probes, grads, result))
    }

    /// Allocating [`Self::solve_batch_sensitivities_into`] wrapper.
    pub fn solve_batch_sensitivities(
        &self,
        corners: &[f64],
        probe_unknowns: &[usize],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<(Vec<f64>, Vec<f64>, DcBatchResult), CircuitError> {
        let n_corners = self.infer_adjoint_corners(corners, probe_unknowns.len(), 0)?;
        let n_probes = probe_unknowns.len();
        let mut out_probes = vec![0.0; n_corners * n_probes];
        let mut sens = vec![0.0; n_corners * n_probes * self.n_params];
        let result = self.solve_batch_sensitivities_into(
            corners,
            probe_unknowns,
            &mut out_probes,
            &mut sens,
            config,
            mode,
        )?;
        Ok((out_probes, sens, result))
    }

    /// Warm-started 1-D DC sweep: `sweep_values[i]` replaces parameter
    /// `param_index` while all other parameters stay at `base_params`.
    ///
    /// Consecutive points warm-start from the previous converged point in the
    /// same chunk (for `W > 1` the next block starts from the last lane of the
    /// previous block), cutting Newton iterations on smooth transfer curves.
    pub fn solve_dc_sweep_into(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcBatchResult, CircuitError> {
        if param_index >= self.n_params {
            return Err(CircuitError::Shape(format!(
                "sweep parameter {param_index} out of range ({} parameters)",
                self.n_params
            )));
        }
        if base_params.len() != self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} base parameters, got {}",
                self.n_params,
                base_params.len()
            )));
        }
        let n_cases = sweep_values.len();
        if out.len() < n_cases * self.n {
            return Err(CircuitError::Shape(
                "DC sweep output buffer is too short".into(),
            ));
        }
        let mut corners = vec![0.0f64; n_cases * self.n_params];
        for (case, &value) in sweep_values.iter().enumerate() {
            corners[case * self.n_params..(case + 1) * self.n_params].copy_from_slice(base_params);
            corners[case * self.n_params + param_index] = value;
        }
        let kernel = dc_kernel(mode);
        let w = kernel.width();
        let n_blocks = n_cases.div_ceil(w);
        let mut iterations = vec![0usize; n_cases];
        let mut residuals = vec![f64::INFINITY; n_cases];
        let mut converged = vec![false; n_cases];
        let fallback_cases: usize;

        let n_chunks = if n_blocks <= 1 {
            1
        } else {
            chunk_count(n_blocks)
        };
        let blocks_per_chunk = n_blocks.div_ceil(n_chunks);
        // Warm-started steps start much closer to the solution; a tighter
        // clamp prevents a steep transfer-curve segment from overshooting
        // into the opposite rail and oscillating.
        let mut warm_cfg = config.clone();
        if warm_cfg.max_step_v > 0.5 {
            warm_cfg.max_step_v = 0.5;
        }

        let run_chunk = |first: usize,
                         end: usize,
                         out: &mut [f64],
                         iterations: &mut [usize],
                         residuals: &mut [f64],
                         converged: &mut [bool]|
         -> Result<usize, CircuitError> {
            let case0 = first * w;
            let mut warm = vec![0.0f64; self.n * w];
            let mut fallbacks = 0usize;
            for block in first..end {
                let block_case0 = block * w;
                let real = (n_cases - block_case0).min(w);
                let initial = if block == first {
                    None
                } else {
                    Some(&warm[..self.n * w])
                };
                let stage_cfg = if block == first { config } else { &warm_cfg };
                let offset = (block_case0 - case0) * self.n;
                fallbacks += self.run_block(
                    kernel,
                    w,
                    &corners[block_case0 * self.n_params..(block_case0 + real) * self.n_params],
                    real,
                    initial,
                    stage_cfg,
                    &mut out[offset..offset + real * self.n],
                    &mut iterations[block_case0 - case0..block_case0 - case0 + real],
                    &mut residuals[block_case0 - case0..block_case0 - case0 + real],
                    &mut converged[block_case0 - case0..block_case0 - case0 + real],
                )?;
                // The next block starts from the last converged case of this
                // block, broadcast to every lane.
                let last_local = (block_case0 - case0) + real - 1;
                let last_row = &out[last_local * self.n..(last_local + 1) * self.n];
                for lane in 0..w {
                    for i in 0..self.n {
                        warm[i * w + lane] = last_row[i];
                    }
                }
            }
            Ok(fallbacks)
        };

        if n_chunks <= 1 || cfg!(target_arch = "wasm32") {
            fallback_cases = run_chunk(
                0,
                n_blocks,
                out,
                &mut iterations,
                &mut residuals,
                &mut converged,
            )?;
        } else {
            let out_ptr = SendPtr(out.as_mut_ptr());
            let it_ptr = SendPtr(iterations.as_mut_ptr());
            let res_ptr = SendPtr(residuals.as_mut_ptr());
            let conv_ptr = SendPtr(converged.as_mut_ptr());
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let fallback_total = std::sync::atomic::AtomicUsize::new(0);
            let this = self;
            zym_core::for_each(n_chunks, |chunk| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let first = chunk * blocks_per_chunk;
                let end = ((chunk + 1) * blocks_per_chunk).min(n_blocks);
                if first >= end {
                    return;
                }
                let case0 = first * w;
                let real_end = (end * w).min(n_cases);
                // SAFETY: every chunk owns a disjoint case range.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.offset(case0 * this.n),
                        (real_end - case0) * this.n,
                    )
                };
                let it_slice = unsafe {
                    std::slice::from_raw_parts_mut(it_ptr.offset(case0), real_end - case0)
                };
                let res_slice = unsafe {
                    std::slice::from_raw_parts_mut(res_ptr.offset(case0), real_end - case0)
                };
                let conv_slice = unsafe {
                    std::slice::from_raw_parts_mut(conv_ptr.offset(case0), real_end - case0)
                };
                let mut warm = vec![0.0f64; this.n * w];
                for block in first..end {
                    let block_case0 = block * w;
                    let real = (n_cases - block_case0).min(w);
                    let initial = if block == first {
                        None
                    } else {
                        Some(&warm[..this.n * w])
                    };
                    let stage_cfg = if block == first { config } else { &warm_cfg };
                    let offset = (block_case0 - case0) * this.n;
                    match this.run_block(
                        kernel,
                        w,
                        &corners[block_case0 * this.n_params..(block_case0 + real) * this.n_params],
                        real,
                        initial,
                        stage_cfg,
                        &mut out_slice[offset..offset + real * this.n],
                        &mut it_slice[block_case0 - case0..block_case0 - case0 + real],
                        &mut res_slice[block_case0 - case0..block_case0 - case0 + real],
                        &mut conv_slice[block_case0 - case0..block_case0 - case0 + real],
                    ) {
                        Ok(count) => {
                            fallback_total.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(error) => {
                            if let Ok(mut slot) = failure.lock() {
                                slot.get_or_insert(error);
                            }
                            return;
                        }
                    }
                    let last_local = (block_case0 - case0) + real - 1;
                    let last_row = &out_slice[last_local * this.n..(last_local + 1) * this.n];
                    for lane in 0..w {
                        for i in 0..this.n {
                            warm[i * w + lane] = last_row[i];
                        }
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
            fallback_cases = fallback_total.load(std::sync::atomic::Ordering::Relaxed);
        }

        let mut result = DcBatchResult {
            cases: n_cases,
            converged: 0,
            failed: 0,
            fallback_cases,
            blocks: n_blocks,
            iterations,
            residuals,
            converged_mask: converged,
            max_residual: 0.0,
            avg_iterations: 0.0,
        };
        result.finish();
        Ok(result)
    }

    // ------------------------------------------------------------------
    // DC -> AC linearization
    // ------------------------------------------------------------------

    /// Compiles the AC ordering once. The returned template shares one
    /// [`SparseAcPlan`] across any number of PVT corners (0 re-ordering).
    pub fn compile_ac_template(
        &self,
        options: AcPlanConfig,
    ) -> Result<NonlinearAcTemplate, CircuitError> {
        let mut ac_net = self.net.clone();
        let mut deriv_elems = Vec::with_capacity(self.ac_deriv_outs.len());
        for device in &self.devices {
            for &(cp, cn) in &device.ports {
                let index = ac_net.add_vccs(device.out_p, device.out_n, cp, cn, 0.0);
                deriv_elems.push(index);
            }
        }
        if deriv_elems.len() != self.ac_deriv_outs.len() {
            return Err(CircuitError::Shape(
                "AC derivative/port count mismatch".into(),
            ));
        }
        let plan = SparseAcPlan::compile(&ac_net, options)?;
        Ok(NonlinearAcTemplate {
            dc: self.clone(),
            plan,
            ac_net,
            base_values: self.ac_base_values.clone(),
            deriv_elems,
        })
    }

    /// Builds a fully linearized [`SparseAcPlan`] at one operating point.
    pub fn linearize_ac_plan(
        &self,
        dc_solution: &[f64],
        params: &[f64],
        options: AcPlanConfig,
    ) -> Result<SparseAcPlan, CircuitError> {
        let mut outs = vec![0.0f64; self.n_outs];
        self.eval_outputs_into(dc_solution, params, 1, SimdMode::Auto, &mut outs)?;
        let mut ac_net = self.net.clone();
        // Bake the numeric linear element values at this corner so the
        // returned plan is directly solvable with `solve_omega` (the template
        // path instead supplies per-corner values through the corner sweep).
        for (element, value) in ac_net
            .elements_mut()
            .iter_mut()
            .zip(self.ac_base_values.iter())
        {
            let resolved = match *value {
                AcBaseValue::Static(v) => v,
                AcBaseValue::Param(p) => params[p as usize],
                AcBaseValue::Pair { a, b, inverse } => {
                    let v = params[a as usize] * params[b as usize];
                    if inverse {
                        1.0 / v
                    } else {
                        v
                    }
                }
            };
            element.set_value(ElemValue::Numeric(resolved));
        }
        let mut k = 0usize;
        for device in &self.devices {
            for &(cp, cn) in &device.ports {
                let value = outs[self.ac_deriv_outs[k] as usize];
                ac_net.add_vccs(
                    device.out_p,
                    device.out_n,
                    cp,
                    cn,
                    if value.is_finite() { value } else { 0.0 },
                );
                k += 1;
            }
        }
        SparseAcPlan::compile(&ac_net, options).map_err(CircuitError::from)
    }

    /// End-to-end PVT pipeline: batch nonlinear DC solve, one exact
    /// linearization per corner into a shared [`SparseAcPlan`], then one
    /// lockstep AC corner sweep.
    #[allow(clippy::too_many_arguments)]
    pub fn dc_then_ac_corners(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        options: AcPlanConfig,
        config: &DcSolveConfig,
        mode: SimdMode,
    ) -> Result<DcAcCornersResult, CircuitError> {
        let n_freq = omegas.len();
        // Below 65,536 Bode points on a small circuit, the whole pipeline is
        // faster on one thread: waking workers costs more than the DC solve,
        // linearization and corner sweep combined.
        let small_batch = n_corners.saturating_mul(n_freq) <= 65_536 && self.n <= 64;
        let mut dc_solutions = vec![0.0f64; n_corners * self.n];
        let dc = self.solve_batch_into_with_initial_impl(
            corners,
            n_corners,
            None,
            &mut dc_solutions,
            config,
            mode,
            !small_batch,
        )?;
        let template = self.compile_ac_template(options)?;
        let mut values = vec![0.0f64; n_corners * template.value_count()];
        template.linearize_values_batch(&dc_solutions, corners, n_corners, mode, &mut values)?;
        let mut ac_re = vec![0.0f64; n_corners * n_freq];
        let mut ac_im = vec![0.0f64; n_corners * n_freq];
        template
            .plan
            .sweep_corners_into(&values, n_corners, omegas, &mut ac_re, &mut ac_im)
            .map_err(|e| CircuitError::Unsupported(e.to_string()))?;
        Ok(DcAcCornersResult {
            dc,
            dc_solutions,
            values,
            ac_re,
            ac_im,
        })
    }
}

fn chunk_count(n_blocks: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n_blocks;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let width = zym_core::configured_num_threads();
        // Warm starting only pays off with several blocks per chunk; keep at
        // least eight blocks of sequential march in every parallel chunk.
        let useful = (n_blocks / 8).max(1);
        width.min(n_blocks).min(useful).max(1)
    }
}

struct SendPtr<T>(*mut T);
// SAFETY: every task writes a disjoint case range.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Offsets the pointer without letting closure capture analysis see a bare
    /// raw pointer (which is neither `Send` nor `Sync`).
    ///
    /// # Safety
    /// `offset` must stay inside the allocation and the caller must ensure
    /// disjoint access across tasks.
    #[inline]
    unsafe fn offset(&self, offset: usize) -> *mut T {
        self.0.add(offset)
    }
}

// ----------------------------------------------------------------------
// AC template
// ----------------------------------------------------------------------

/// A pre-ordered AC plan plus the mapping from fused Jacobian outputs to the
/// placeholder small-signal VCCS elements.
pub struct NonlinearAcTemplate {
    dc: NonlinearDcPlan,
    plan: SparseAcPlan,
    ac_net: Netlist,
    base_values: Vec<AcBaseValue>,
    deriv_elems: Vec<usize>,
}

impl NonlinearAcTemplate {
    pub fn value_count(&self) -> usize {
        self.ac_net.elements().len()
    }

    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    pub fn slots(&self) -> usize {
        self.plan.slots()
    }

    pub fn fill(&self) -> usize {
        self.plan.fill()
    }

    pub fn ac_plan(&self) -> &SparseAcPlan {
        &self.plan
    }

    pub fn ac_netlist(&self) -> &Netlist {
        &self.ac_net
    }

    /// Fills one row of AC element values at the given operating point.
    pub fn linearize_values_into(
        &self,
        dc_solution: &[f64],
        params: &[f64],
        mode: SimdMode,
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        if out.len() < self.value_count() {
            return Err(CircuitError::Shape("AC value buffer too short".into()));
        }
        let mut outs = vec![0.0f64; self.dc.n_outs];
        self.dc
            .eval_outputs_into(dc_solution, params, 1, mode, &mut outs)?;
        for (index, value) in self.base_values.iter().enumerate() {
            out[index] = match *value {
                AcBaseValue::Static(v) => v,
                AcBaseValue::Param(p) => params[p as usize],
                AcBaseValue::Pair { a, b, inverse } => {
                    let v = params[a as usize] * params[b as usize];
                    if inverse {
                        1.0 / v
                    } else {
                        v
                    }
                }
            };
        }
        for (k, &element) in self.deriv_elems.iter().enumerate() {
            let value = outs[self.dc.ac_deriv_outs[k] as usize];
            out[element] = if value.is_finite() { value } else { 0.0 };
        }
        Ok(())
    }

    /// Fills `n_corners * value_count()` AC element values from solved DC
    /// operating points.
    pub fn linearize_values_batch(
        &self,
        dc_solutions: &[f64],
        corner_params: &[f64],
        n_corners: usize,
        mode: SimdMode,
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        let n_values = self.value_count();
        if out.len() < n_corners * n_values {
            return Err(CircuitError::Shape(
                "AC corner value buffer too short".into(),
            ));
        }
        let mut outs = vec![0.0f64; n_corners * self.dc.n_outs];
        self.dc
            .eval_outputs_into(dc_solutions, corner_params, n_corners, mode, &mut outs)?;
        for case in 0..n_corners {
            let row = &mut out[case * n_values..(case + 1) * n_values];
            let params = &corner_params[case * self.dc.n_params..(case + 1) * self.dc.n_params];
            for (index, value) in self.base_values.iter().enumerate() {
                row[index] = match *value {
                    AcBaseValue::Static(v) => v,
                    AcBaseValue::Param(p) => params[p as usize],
                    AcBaseValue::Pair { a, b, inverse } => {
                        let v = params[a as usize] * params[b as usize];
                        if inverse {
                            1.0 / v
                        } else {
                            v
                        }
                    }
                };
            }
            let outputs = &outs[case * self.dc.n_outs..(case + 1) * self.dc.n_outs];
            for (k, &element) in self.deriv_elems.iter().enumerate() {
                let value = outputs[self.dc.ac_deriv_outs[k] as usize];
                row[element] = if value.is_finite() { value } else { 0.0 };
            }
        }
        Ok(())
    }
}

/// Result of [`NonlinearDcPlan::dc_then_ac_corners`].
#[derive(Clone, Debug)]
pub struct DcAcCornersResult {
    pub dc: DcBatchResult,
    pub dc_solutions: Vec<f64>,
    pub values: Vec<f64>,
    /// Corner-major Bode sweep real parts (`n_corners * n_freq`).
    pub ac_re: Vec<f64>,
    /// Corner-major Bode sweep imaginary parts (`n_corners * n_freq`).
    pub ac_im: Vec<f64>,
}

// ----------------------------------------------------------------------
// Linear DC stamping
// ----------------------------------------------------------------------

/// Compiles every static linear MNA stamp and the static RHS sources.
///
/// `reactive` (used by the transient compiler) additionally collects the
/// capacitor / inductor companion-model hooks and the inductor branch
/// diagonal pattern entry. `skip_rhs[i]` suppresses the static source
/// contribution of element `i`: transient waveform sources are evaluated at
/// runtime instead, and their base value must not be added twice.
/// Recognizes an expression of the form `p_a * p_b` (two registered
/// parameters). This lets a single `R` / `C` / `L` element depend on two
/// symbolic parameters without requiring a general per-corner expression
/// evaluator in the linear stamp path.
fn parse_param_pair(netlist: &NonlinearNetlist, expr: ExprId) -> Option<(u32, u32)> {
    let arena = &netlist.arena;
    if arena.op(expr) != zym_core::Op::Mul {
        return None;
    }
    let children = arena.children(expr);
    if children.len() != 2 {
        return None;
    }
    let mut indices = [0u32; 2];
    for (i, &child) in children.iter().enumerate() {
        if arena.op(child) != zym_core::Op::Sym {
            return None;
        }
        let sym = SymbolId(arena.node(child).payload);
        indices[i] = *netlist.param_index.get(&sym.0)? as u32;
    }
    Some((indices[0], indices[1]))
}

pub(crate) fn compile_linear_stamps(
    netlist: &NonlinearNetlist,
    linear: &mut Vec<LinearStamp>,
    rhs: &mut Vec<RhsStamp>,
    mut reactive: Option<&mut ReactiveStamps>,
    skip_rhs: &[bool],
    add_pattern: &mut impl FnMut(usize, usize),
) -> Result<(), CircuitError> {
    let net = &netlist.net;
    let n = net.unknowns();
    let mut next_branch: u32 = 0;
    let mut push =
        |row: usize, col: usize, value: LinValue, sign: f64, scale: ScaleKind, branch: u32| {
            if row < n && col < n {
                add_pattern(row, col);
                linear.push(LinearStamp {
                    row: row as u32,
                    col: col as u32,
                    slot: 0,
                    value,
                    sign,
                    scale,
                    branch,
                });
            }
        };
    let node = |id: NodeId| net.node_unknown(id);
    let pair = |push: &mut dyn FnMut(usize, usize, LinValue, f64, ScaleKind, u32),
                p: NodeId,
                q: NodeId,
                value: LinValue,
                scale: ScaleKind,
                branch: u32| {
        if let Some(i) = node(p) {
            push(i, i, value, 1.0, scale, branch);
        }
        if let Some(j) = node(q) {
            push(j, j, value, 1.0, scale, branch);
        }
        if let (Some(i), Some(j)) = (node(p), node(q)) {
            push(i, j, value, -1.0, scale, branch);
            push(j, i, value, -1.0, scale, branch);
        }
    };
    fn next_param_branch(next: &mut u32, value: &LinValue) -> u32 {
        if matches!(value, LinValue::Param { .. } | LinValue::Pair { .. }) {
            let branch = *next;
            *next += 1;
            branch
        } else {
            u32::MAX
        }
    }
    fn lin_value(netlist: &NonlinearNetlist, value: ElemValue) -> Result<LinValue, CircuitError> {
        match value {
            ElemValue::Numeric(v) => {
                if v.is_finite() {
                    Ok(LinValue::Static(v))
                } else {
                    Err(CircuitError::NonRationalValue)
                }
            }
            ElemValue::Rational(n, d) => Ok(LinValue::Static(n as f64 / d as f64)),
            ElemValue::Sym(s) => {
                let index = *netlist
                    .param_index
                    .get(&s.0)
                    .ok_or(CircuitError::NonNumericValue)?;
                Ok(LinValue::Param {
                    index: index as u32,
                    inverse: false,
                })
            }
            ElemValue::Expr(e) => match zym_jit::eval_f64(&netlist.arena, e) {
                Ok(v) if v.is_finite() => Ok(LinValue::Static(v)),
                Ok(_) => Err(CircuitError::NonRationalValue),
                Err(err) => match parse_param_pair(netlist, e) {
                    Some((a, b)) => Ok(LinValue::Pair {
                        a,
                        b,
                        inverse: false,
                    }),
                    None => Err(CircuitError::Jit(err)),
                },
            },
        }
    }
    fn rhs_value(netlist: &NonlinearNetlist, value: ElemValue) -> Result<RhsValue, CircuitError> {
        match value {
            ElemValue::Numeric(v) => {
                if v.is_finite() {
                    Ok(RhsValue::Static(v))
                } else {
                    Err(CircuitError::NonRationalValue)
                }
            }
            ElemValue::Rational(n, d) => Ok(RhsValue::Static(n as f64 / d as f64)),
            ElemValue::Sym(s) => {
                let index = *netlist
                    .param_index
                    .get(&s.0)
                    .ok_or(CircuitError::NonNumericValue)?;
                Ok(RhsValue::Param(index as u32))
            }
            ElemValue::Expr(e) => {
                let v = zym_jit::eval_f64(&netlist.arena, e)?;
                if v.is_finite() {
                    Ok(RhsValue::Static(v))
                } else {
                    Err(CircuitError::NonRationalValue)
                }
            }
        }
    }
    let skip = |index: usize| skip_rhs.get(index).copied().unwrap_or(false);
    // Pattern entries that do not carry a static stamp (reactive diagonals).
    let mut extra_pattern: Vec<(usize, usize)> = Vec::new();

    for (index, element) in net.elements().iter().enumerate() {
        let value = element.value();
        match element {
            Element::Resistor { p, n: q, .. } => {
                let lv = lin_value(netlist, value)?;
                let branch = next_param_branch(&mut next_branch, &lv);
                let g = match lv {
                    LinValue::Static(r) => {
                        if r == 0.0 {
                            return Err(CircuitError::NonRationalValue);
                        }
                        LinValue::Static(1.0 / r)
                    }
                    LinValue::Param { index, .. } => LinValue::Param {
                        index,
                        inverse: true,
                    },
                    LinValue::Pair { a, b, .. } => LinValue::Pair {
                        a,
                        b,
                        inverse: true,
                    },
                };
                pair(&mut push, *p, *q, g, ScaleKind::Resistor, branch);
            }
            Element::Conductance { p, n: q, .. } => {
                let lv = lin_value(netlist, value)?;
                let branch = next_param_branch(&mut next_branch, &lv);
                pair(&mut push, *p, *q, lv, ScaleKind::None, branch);
            }
            Element::Capacitor { p, n: q, .. } => {
                if let Some(react) = reactive.as_deref_mut() {
                    let (op, on) = (node(*p), node(*q));
                    let mut terms = [(0u32, 0u32, 0.0f64); 4];
                    let mut n_terms = 0u8;
                    let mut history = [(0u32, 0.0f64); 2];
                    let mut n_history = 0u8;
                    // The closure only records; `add_pattern` is applied after
                    // the element loop to avoid a second mutable borrow.
                    let mut add_term = |row: usize, col: usize, sign: f64| {
                        extra_pattern.push((row, col));
                        terms[n_terms as usize] = (row as u32, col as u32, sign);
                        n_terms += 1;
                    };
                    if let Some(i) = op {
                        add_term(i, i, 1.0);
                        history[n_history as usize] = (i as u32, -1.0);
                        n_history += 1;
                    }
                    if let Some(j) = on {
                        add_term(j, j, 1.0);
                        history[n_history as usize] = (j as u32, 1.0);
                        n_history += 1;
                    }
                    if let (Some(i), Some(j)) = (op, on) {
                        add_term(i, j, -1.0);
                        add_term(j, i, -1.0);
                    }
                    if n_terms > 0 {
                        react.caps.push(CapacitorStamp {
                            terms,
                            n_terms,
                            history,
                            n_history,
                            value: lin_value(netlist, value)?,
                            p_unk: op.map(|i| i as u32),
                            n_unk: on.map(|j| j as u32),
                        });
                    }
                }
            }
            Element::Inductor {
                p, n: q, branch, ..
            } => {
                let b = net.branch_unknown(*branch);
                let one = LinValue::Static(1.0);
                if let Some(i) = node(*p) {
                    push(b, i, one, 1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, 1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(j) = node(*q) {
                    push(b, j, one, -1.0, ScaleKind::None, u32::MAX);
                    push(j, b, one, -1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(react) = reactive.as_deref_mut() {
                    extra_pattern.push((b, b));
                    react.inductors.push(InductorStamp {
                        value: lin_value(netlist, value)?,
                        diag_row: b as u32,
                        history_row: b as u32,
                    });
                }
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                ..
            } => {
                let v = lin_value(netlist, value)?;
                let branch = next_param_branch(&mut next_branch, &v);
                let (op, on, cp, cn) = (node(*out_p), node(*out_n), node(*ctrl_p), node(*ctrl_n));
                if let (Some(r), Some(c)) = (op, cp) {
                    push(r, c, v, 1.0, ScaleKind::None, branch);
                }
                if let (Some(r), Some(c)) = (op, cn) {
                    push(r, c, v, -1.0, ScaleKind::None, branch);
                }
                if let (Some(r), Some(c)) = (on, cp) {
                    push(r, c, v, -1.0, ScaleKind::None, branch);
                }
                if let (Some(r), Some(c)) = (on, cn) {
                    push(r, c, v, 1.0, ScaleKind::None, branch);
                }
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                branch,
                ..
            } => {
                let v = lin_value(netlist, value)?;
                let param_branch = next_param_branch(&mut next_branch, &v);
                let b = net.branch_unknown(*branch);
                let one = LinValue::Static(1.0);
                if let Some(i) = node(*out_p) {
                    push(b, i, one, 1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, 1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*out_n) {
                    push(b, i, one, -1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, -1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*ctrl_p) {
                    push(b, i, v, -1.0, ScaleKind::None, param_branch);
                }
                if let Some(i) = node(*ctrl_n) {
                    push(b, i, v, 1.0, ScaleKind::None, param_branch);
                }
            }
            Element::Cccs {
                out_p,
                out_n,
                sense,
                ..
            } => {
                let v = lin_value(netlist, value)?;
                let branch = next_param_branch(&mut next_branch, &v);
                let col = net.branch_unknown(*sense);
                if let Some(i) = node(*out_p) {
                    push(i, col, v, 1.0, ScaleKind::None, branch);
                }
                if let Some(i) = node(*out_n) {
                    push(i, col, v, -1.0, ScaleKind::None, branch);
                }
            }
            Element::Ccvs {
                out_p,
                out_n,
                sense,
                branch,
                ..
            } => {
                let v = lin_value(netlist, value)?;
                let param_branch = next_param_branch(&mut next_branch, &v);
                let b = net.branch_unknown(*branch);
                let col = net.branch_unknown(*sense);
                let one = LinValue::Static(1.0);
                if let Some(i) = node(*out_p) {
                    push(b, i, one, 1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, 1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*out_n) {
                    push(b, i, one, -1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, -1.0, ScaleKind::None, u32::MAX);
                }
                push(b, col, v, -1.0, ScaleKind::None, param_branch);
            }
            Element::IdealOpAmp {
                in_p,
                in_n,
                out,
                branch,
            } => {
                let b = net.branch_unknown(*branch);
                let one = LinValue::Static(1.0);
                if let Some(i) = node(*in_p) {
                    push(b, i, one, 1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*in_n) {
                    push(b, i, one, -1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*out) {
                    push(i, b, one, 1.0, ScaleKind::None, u32::MAX);
                }
            }
            Element::Vsrc {
                p, n: q, branch, ..
            } => {
                let b = net.branch_unknown(*branch);
                let one = LinValue::Static(1.0);
                if let Some(i) = node(*p) {
                    push(b, i, one, 1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, 1.0, ScaleKind::None, u32::MAX);
                }
                if let Some(i) = node(*q) {
                    push(b, i, one, -1.0, ScaleKind::None, u32::MAX);
                    push(i, b, one, -1.0, ScaleKind::None, u32::MAX);
                }
                if !skip(index) {
                    rhs.push(RhsStamp {
                        row: b as u32,
                        value: rhs_value(netlist, value)?,
                        sign: 1.0,
                    });
                }
            }
            Element::Isrc { p, n: q, .. } => {
                if skip(index) {
                    continue;
                }
                let v = rhs_value(netlist, value)?;
                if let Some(i) = node(*p) {
                    rhs.push(RhsStamp {
                        row: i as u32,
                        value: v,
                        sign: 1.0,
                    });
                }
                if let Some(i) = node(*q) {
                    rhs.push(RhsStamp {
                        row: i as u32,
                        value: v,
                        sign: -1.0,
                    });
                }
            }
        }
    }
    for &(row, col) in &extra_pattern {
        add_pattern(row, col);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zym_jit::Opcode;

    fn inverter() -> NonlinearNetlist {
        let mut net = NonlinearNetlist::new();
        let vdd = net.node("vdd");
        let vin = net.node("vin");
        let out = net.node("out");
        let vsym = net.param("vin");
        net.add_vsrc(vdd, GND, 1.8);
        net.add_vsrc(vin, GND, vsym);
        net.add_mosfet_smooth(out, vin, GND, 1e-3, 0.45, 0.02, 0.05)
            .unwrap();
        net.add_pmos_smooth(out, vin, vdd, 4e-4, 0.45, 0.02, 0.05)
            .unwrap();
        net
    }

    #[test]
    fn fused_program_shares_the_exponential() {
        let mut net = NonlinearNetlist::new();
        let a = net.node("a");
        net.add_vsrc(a, GND, 1.0);
        net.add_diode(a, GND, 1e-12, 0.025_852).unwrap();
        let plan = NonlinearDcPlan::compile(&net).unwrap();
        assert_eq!(plan.output_count(), 2, "current + one partial");
        let exps = plan
            .program()
            .instrs
            .iter()
            .filter(|ins| ins.op_kind() == Some(Opcode::Exp))
            .count();
        assert_eq!(exps, 1, "exp(V/Vt) must be CSE-shared by I and dI/dV");
    }

    #[test]
    fn symbolic_jacobian_matches_finite_differences() {
        let net = inverter();
        let plan = NonlinearDcPlan::compile(&net).unwrap();
        let n = plan.n;
        let x0 = [1.8, 0.9, 0.9, 0.0, 0.0];
        assert_eq!(n, x0.len());
        let mut base = vec![0.0; plan.n_outs];
        plan.eval_outputs_into(&x0, &[0.9], 1, SimdMode::Off, &mut base)
            .unwrap();

        // Reconstruct each device's current/derivative output layout.
        let mut cursor = 0u32;
        let mut devices = Vec::new();
        for device in net.devices() {
            let current = cursor;
            cursor += 1;
            let start = cursor;
            cursor += device.ports.len() as u32;
            devices.push((device.clone(), current, start..cursor));
        }
        let h = 1e-8;
        for (device, current, derivs) in devices {
            for node in 0..plan.n_nodes {
                let node_id = NodeId(node as u32 + 1);
                let mut plus = x0;
                let mut minus = x0;
                plus[node] += h;
                minus[node] -= h;
                let mut ip = vec![0.0; plan.n_outs];
                let mut im = vec![0.0; plan.n_outs];
                plan.eval_outputs_into(&plus, &[0.9], 1, SimdMode::Off, &mut ip)
                    .unwrap();
                plan.eval_outputs_into(&minus, &[0.9], 1, SimdMode::Off, &mut im)
                    .unwrap();
                let fd = (ip[current as usize] - im[current as usize]) / (2.0 * h);
                // Chain rule from per-port partials to the node columns.
                let mut symbolic = 0.0;
                for (pj, &(cp, cn)) in device.ports.iter().enumerate() {
                    let g = base[derivs.start as usize + pj];
                    if cp == node_id {
                        symbolic += g;
                    }
                    if cn == node_id {
                        symbolic -= g;
                    }
                }
                let err = (fd - symbolic).abs() / fd.abs().max(1e-6);
                assert!(
                    err < 1e-4,
                    "node {}: fd {fd} symbolic {symbolic} err {err}",
                    node_id.0
                );
            }
        }
    }
}
