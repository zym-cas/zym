//! Exact symbolic parameter derivatives for the differentiable circuit engine.
//!
//! Everything here is compiled once per plan and is completely invisible to the
//! forward Newton / transient loops: only the adjoint entry points touch these
//! structures, so a forward-only solve pays exactly zero overhead.
//!
//! Two kinds of derivative are produced:
//!
//! * **Structural stamps** (`LinearParamDeriv`, `RhsParamDeriv`,
//!   `ReactiveParamDeriv`): affine dependencies such as `G = 1/R`, `Vsrc = p`
//!   or `C = p`. Their derivative is known symbolically and is applied directly
//!   by the adjoint accumulation loops.
//! * **JIT partials** (`AdjointProgram` + `PartialStamp`): nonlinear device
//!   currents and symbolic `Waveform::Expr` sources. Every non-zero
//!   `d(expr)/dp_m` is fused into one multi-output [`FlatProgram`] so a whole
//!   block evaluates all parameter partials in one pass (and hits the native
//!   AVX-512 / AVX2 transcendental JIT).

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
use std::sync::Arc;

use zym_core::{Arena, ExprId, SymbolId};
use zym_jit::FlatProgram;

use crate::adjoint_kernels::{LinKernel, ReacKernel};
use crate::dc_nonlinear::{LinValue, LinearStamp, NonlinearNetlist, RhsStamp, RhsValue};
use crate::dc_simd::RealKernel;
use crate::CircuitError;

/// One row of a nonlinear parameter partial: `F[row] += f_sign * outs[out_idx]`.
///
/// `f_sign` is the sign of the partial in the residual `F` (not in the source
/// or KCL injection), so the adjoint can always accumulate `-lambda * f_sign`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PartialStamp {
    pub param: u32,
    pub out_idx: u32,
    pub row: u32,
    pub f_sign: f64,
}

/// A fused multi-output programme for parameter partials.
#[derive(Clone)]
pub(crate) struct AdjointProgram {
    program: FlatProgram,
    n_outs: usize,
    n_base: usize,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx2: Option<Arc<zym_jit::NativeKernel>>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx512: Option<Arc<zym_jit::NativeKernel>>,
}

impl AdjointProgram {
    /// An empty programme: no inputs, no outputs, no native kernels.
    pub(crate) fn empty() -> Self {
        Self {
            program: FlatProgram::default(),
            n_outs: 0,
            n_base: 0,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx2: None,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx512: None,
        }
    }

    /// Compiles `outputs` against the exact same input layout as the forward
    /// fused programme. Returns an empty programme when every partial was
    /// structurally zero.
    pub(crate) fn compile(
        arena: &Arena,
        base_outputs: &[ExprId],
        partial_outputs: &[ExprId],
        input_symbols: &[SymbolId],
        require_base: bool,
    ) -> Result<Self, CircuitError> {
        if partial_outputs.is_empty() && !(require_base && !base_outputs.is_empty()) {
            return Ok(Self {
                program: FlatProgram::default(),
                n_outs: 0,
                n_base: 0,
                #[cfg(all(
                    target_arch = "x86_64",
                    any(target_os = "linux", target_os = "macos", target_os = "windows")
                ))]
                native_avx2: None,
                #[cfg(all(
                    target_arch = "x86_64",
                    any(target_os = "linux", target_os = "macos", target_os = "windows")
                ))]
                native_avx512: None,
            });
        }
        let mut outputs = Vec::with_capacity(base_outputs.len() + partial_outputs.len());
        outputs.extend_from_slice(base_outputs);
        outputs.extend_from_slice(partial_outputs);
        {
            let known: std::collections::HashSet<u32> =
                input_symbols.iter().map(|sym| sym.0).collect();
            // One *shared* traversal over every output. The Hessian programme
            // owns O(n^2) partials and each partial is a large expression, so
            // calling `free_symbols` once per output re-walked the same
            // subgraphs once per partial and dominated the whole compile (Batch
            // C12f-fix: 20 s -> sub-second on a 13-parameter, 5-device op-amp).
            // The check is equivalent: a symbol outside the fused layout is
            // outside it in some output, and one walk sees every node once.
            let mut visited: std::collections::HashSet<ExprId> =
                std::collections::HashSet::with_capacity(outputs.len() * 64);
            let mut stack: Vec<ExprId> = outputs.clone();
            while let Some(id) = stack.pop() {
                if !visited.insert(id) {
                    continue;
                }
                let node = arena.node(id);
                if node.op() == zym_core::Op::Sym && !known.contains(&node.payload) {
                    return Err(CircuitError::Shape(
                        "adjoint partial references an input outside the fused layout".into(),
                    ));
                }
                if !node.is_leaf() {
                    stack.extend_from_slice(arena.children_of(id));
                }
            }
        }
        let compiler = zym_jit::Compiler::new(zym_jit::CompileConfig::default());
        let program = compiler
            .compile_multi(arena, &outputs, input_symbols, &[])
            .map_err(CircuitError::Jit)?;
        if program.n_inputs != input_symbols.len() || program.n_outputs() != outputs.len() {
            return Err(CircuitError::Shape(
                "adjoint parameter programme input/output mismatch".into(),
            ));
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        let (native_avx2, native_avx512) = {
            let avx2 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx2,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(Arc::new);
            let avx512 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx512,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(Arc::new);
            (avx2, avx512)
        };
        Ok(Self {
            n_outs: outputs.len(),
            n_base: base_outputs.len(),
            program,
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

    #[inline]
    pub(crate) fn output_count(&self) -> usize {
        self.n_outs
    }

    /// Number of leading outputs that are the forward programme's outputs.
    #[inline]
    pub(crate) fn base_output_count(&self) -> usize {
        self.n_base
    }

    #[inline]
    pub(crate) fn program(&self) -> &FlatProgram {
        &self.program
    }

    /// Whether the native AVX2 / AVX-512 kernels were emitted.
    #[inline]
    pub(crate) fn native_available(&self) -> (bool, bool) {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        {
            (self.native_avx2.is_some(), self.native_avx512.is_some())
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        )))]
        {
            (false, false)
        }
    }

    /// Evaluates the programme on `w` lanes of already-filled pointer tables.
    pub(crate) fn run_real(
        &self,
        kernel: RealKernel,
        var_ptrs: &[*const f64],
        out_ptrs: &[*mut f64],
        w: usize,
    ) -> Result<(), CircuitError> {
        if self.n_outs == 0 {
            return Ok(());
        }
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
                // SAFETY: the caller owns `n_inputs` and `n_outs` columns of
                // exactly `w` f64s for the duration of this call.
                unsafe {
                    native.run_real(var_ptrs, out_ptrs, std::ptr::null(), 1);
                }
                return Ok(());
            }
        }
        zym_jit::eval_multi_real_ptrs_into(&self.program, var_ptrs, &[], out_ptrs, w)
            .map_err(CircuitError::Jit)
    }
}

/// `d(linear stamp value)/dp` for an affine parameter stamp.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearParamDeriv {
    pub param: u32,
    pub row: u32,
    pub col: u32,
    /// Sign of the MNA stamp (`+1` diagonal, `-1` off-diagonal, ...).
    pub sign: f64,
    /// `true` for `1/p` stamps (resistor conductances).
    pub inverse: bool,
    /// The second parameter for a `p_a * p_b` monomial, or `u32::MAX`.
    pub other: u32,
}

/// `d(source value)/dp` for a parameter RHS stamp.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RhsParamDeriv {
    pub param: u32,
    pub row: u32,
    pub sign: f64,
}

/// Which reactive element a parameter derivative belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReactiveKind {
    Capacitor,
    Inductor,
}

/// `d(C or L)/dp` for one reactive element.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReactiveParamDeriv {
    pub param: u32,
    /// Index into the plan's capacitor / inductor list.
    pub index: u32,
    pub kind: ReactiveKind,
    pub inverse: bool,
    /// The second parameter for a `p_a * p_b` monomial, or `u32::MAX`.
    pub other: u32,
}

/// Collects the structural affine derivatives of the compiled linear stamps.
pub(crate) fn linear_param_derivs(linear: &[LinearStamp]) -> Vec<LinearParamDeriv> {
    let mut out = Vec::new();
    for stamp in linear {
        match stamp.value {
            LinValue::Param { index, inverse } => out.push(LinearParamDeriv {
                param: index,
                row: stamp.row,
                col: stamp.col,
                sign: stamp.sign,
                inverse,
                other: u32::MAX,
            }),
            LinValue::Scaled { coefficient, index } => out.push(LinearParamDeriv {
                param: index,
                row: stamp.row,
                col: stamp.col,
                sign: stamp.sign * coefficient,
                inverse: false,
                other: u32::MAX,
            }),
            LinValue::Pair { a, b, inverse } => {
                out.push(LinearParamDeriv {
                    param: a,
                    row: stamp.row,
                    col: stamp.col,
                    sign: stamp.sign,
                    inverse,
                    other: b,
                });
                out.push(LinearParamDeriv {
                    param: b,
                    row: stamp.row,
                    col: stamp.col,
                    sign: stamp.sign,
                    inverse,
                    other: a,
                });
            }
            LinValue::Static(_) => {}
        }
    }
    out
}

/// Collects the parameter derivatives of the static RHS stamps.
pub(crate) fn rhs_param_derivs(rhs: &[RhsStamp]) -> Vec<RhsParamDeriv> {
    let mut out = Vec::new();
    for stamp in rhs {
        if let RhsValue::Param(index) = stamp.value {
            out.push(RhsParamDeriv {
                param: index,
                row: stamp.row,
                sign: stamp.sign,
            });
        }
    }
    out
}

/// Every structurally non-zero `d(expr)/dp_m`, with `p_m` indices ascending.
pub(crate) fn param_partials(
    arena: &Arena,
    expr: ExprId,
    params: &[SymbolId],
) -> Vec<(u32, ExprId)> {
    let mut out = Vec::new();
    for (index, &sym) in params.iter().enumerate() {
        let raw = zym_rules::diff(arena, expr, sym);
        if raw == ExprId::ZERO {
            continue;
        }
        let raw = zym_rules::simplify_fast(arena, raw);
        if raw != ExprId::ZERO {
            out.push((index as u32, raw));
        }
    }
    out
}

/// Builds device-current parameter partials for every registered parameter.
///
/// Returns the fused outputs (each one tagged with its parameter index) and the
/// KCL row stamps that inject them into the residual.
pub(crate) fn device_partials(
    netlist: &NonlinearNetlist,
    params: &[SymbolId],
) -> (Vec<(u32, ExprId)>, Vec<PartialStamp>) {
    let arena = netlist.arena();
    let mut outputs: Vec<(u32, ExprId)> = Vec::new();
    let mut stamps: Vec<PartialStamp> = Vec::new();
    if params.is_empty() {
        return (outputs, stamps);
    }
    for device in netlist.devices() {
        let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(device.ports.len());
        for &(cp, cn) in &device.ports {
            let expr = if cp == cn {
                ExprId::ZERO
            } else {
                netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
            };
            pairs.push((netlist.port_symbol(pairs.len()), expr));
        }
        let out_p = netlist.net().node_unknown(device.out_p).map(|u| u as u32);
        let out_n = netlist.net().node_unknown(device.out_n).map(|u| u as u32);
        for (param, raw) in param_partials(arena, device.current, params) {
            let substituted = zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs));
            if substituted == ExprId::ZERO {
                continue;
            }
            let out_idx = outputs.len() as u32;
            outputs.push((param, substituted));
            if let Some(row) = out_p {
                stamps.push(PartialStamp {
                    param,
                    out_idx,
                    row,
                    f_sign: 1.0,
                });
            }
            if let Some(row) = out_n {
                stamps.push(PartialStamp {
                    param,
                    out_idx,
                    row,
                    f_sign: -1.0,
                });
            }
        }
    }
    (outputs, stamps)
}

/// One parameter derivative of a nonlinear charge `Q_q`.
///
/// Unlike [`PartialStamp`], the contraction weight is not a node adjoint but
/// the summation-by-parts effective charge co-state `eta_q`, so the stamp only
/// records which charge and parameter the fused output belongs to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QpStamp {
    pub charge: u32,
    pub param: u32,
    /// Index into the charge-partial output list.
    pub out_idx: u32,
}

/// Every structurally non-zero `dQ_q/dp_m`, fused into one programme.
pub(crate) fn charge_partials(
    netlist: &NonlinearNetlist,
    params: &[SymbolId],
) -> (Vec<(u32, ExprId)>, Vec<QpStamp>) {
    let arena = netlist.arena();
    let mut outputs: Vec<(u32, ExprId)> = Vec::new();
    let mut stamps: Vec<QpStamp> = Vec::new();
    if params.is_empty() || netlist.charges().is_empty() {
        return (outputs, stamps);
    }
    for (qi, charge) in netlist.charges().iter().enumerate() {
        let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(charge.ports.len());
        for &(cp, cn) in &charge.ports {
            let expr = if cp == cn {
                ExprId::ZERO
            } else {
                netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
            };
            pairs.push((netlist.port_symbol(pairs.len()), expr));
        }
        for (param, raw) in param_partials(arena, charge.charge, params) {
            let substituted = zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs));
            if substituted == ExprId::ZERO {
                continue;
            }
            let out_idx = outputs.len() as u32;
            outputs.push((param, substituted));
            stamps.push(QpStamp {
                charge: qi as u32,
                param,
                out_idx,
            });
        }
    }
    (outputs, stamps)
}

/// Builds parameter partials for one symbolic waveform expression.
pub(crate) fn waveform_partials(
    arena: &Arena,
    expr: ExprId,
    rows: &[(u32, f64)],
    params: &[SymbolId],
    base_out: u32,
) -> (Vec<(u32, ExprId)>, Vec<PartialStamp>) {
    let mut outputs = Vec::new();
    let mut stamps = Vec::new();
    if params.is_empty() || rows.is_empty() {
        return (outputs, stamps);
    }
    for (param, raw) in param_partials(arena, expr, params) {
        let out_idx = base_out + outputs.len() as u32;
        outputs.push((param, raw));
        for &(row, sign) in rows {
            stamps.push(PartialStamp {
                param,
                out_idx,
                row,
                // F = ... - source, so the partial enters with the opposite sign.
                f_sign: -sign,
            });
        }
    }
    (outputs, stamps)
}

/// Drops the parameter tags and returns the raw expression list.
pub(crate) fn untag(outputs: &[(u32, ExprId)]) -> Vec<ExprId> {
    outputs.iter().map(|&(_, expr)| expr).collect()
}

/// One parameter derivative attached to a hoisted branch accumulator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParamDeriv {
    pub param: u32,
    pub inverse: bool,
    /// The second parameter for a `p_a * p_b` monomial, or `u32::MAX`.
    pub other: u32,
}

/// A parametric linear element hoisted out of the time loop.
#[derive(Clone, Debug)]
pub(crate) struct LinearBranchPlan {
    pub kernel: LinKernel,
    pub derivs: Vec<ParamDeriv>,
}

/// A parametric reactive element hoisted out of the time loop.
#[derive(Clone, Debug)]
pub(crate) struct ReactiveBranchPlan {
    pub kernel: ReacKernel,
    pub derivs: Vec<ParamDeriv>,
}

/// Groups the consecutive stamps of every parametric linear element into one
/// normalized branch accumulator.
///
/// `n` is the number of MNA unknowns; index `n` is the always-zero padding slot
/// used when an element has only one row or one column.
pub(crate) fn linear_branch_plans(linear: &[LinearStamp], n: usize) -> Vec<LinearBranchPlan> {
    let zero = n as u32;
    let mut out = Vec::new();
    let mut i = 0;
    while i < linear.len() {
        let branch = linear[i].branch;
        if branch == u32::MAX {
            i += 1;
            continue;
        }
        let start = i;
        while i < linear.len() && linear[i].branch == branch {
            i += 1;
        }
        let group = &linear[start..i];
        let (mut r0, mut r1) = (u32::MAX, u32::MAX);
        let (mut c0, mut c1) = (u32::MAX, u32::MAX);
        for stamp in group {
            if r0 == u32::MAX {
                r0 = stamp.row;
            } else if stamp.row != r0 && r1 == u32::MAX {
                r1 = stamp.row;
            }
            if c0 == u32::MAX {
                c0 = stamp.col;
            } else if stamp.col != c0 && c1 == u32::MAX {
                c1 = stamp.col;
            }
        }
        if r0 == u32::MAX || c0 == u32::MAX {
            continue;
        }
        let r1 = if r1 == u32::MAX { zero } else { r1 };
        let c1 = if c1 == u32::MAX { zero } else { c1 };
        let first = &group[0];
        let row_sign = if first.row == r0 { 1.0 } else { -1.0 };
        let col_sign = if first.col == c0 { 1.0 } else { -1.0 };
        let k = first.sign * row_sign * col_sign;
        #[cfg(debug_assertions)]
        for stamp in group {
            let rs = if stamp.row == r0 { 1.0 } else { -1.0 };
            let cs = if stamp.col == c0 { 1.0 } else { -1.0 };
            debug_assert!((stamp.sign * rs * cs - k).abs() < 1e-12);
        }
        let derivs = match first.value {
            LinValue::Param { index, inverse } => vec![ParamDeriv {
                param: index,
                inverse,
                other: u32::MAX,
            }],
            LinValue::Scaled { .. } => vec![],
            LinValue::Pair { a, b, inverse } => vec![
                ParamDeriv {
                    param: a,
                    inverse,
                    other: b,
                },
                ParamDeriv {
                    param: b,
                    inverse,
                    other: a,
                },
            ],
            LinValue::Static(_) => Vec::new(),
        };
        if derivs.is_empty() {
            continue;
        }
        out.push(LinearBranchPlan {
            kernel: LinKernel { r0, r1, c0, c1, k },
            derivs,
        });
    }
    out
}

/// Contract a linear branch accumulator into the per-parameter gradient vector.
pub(crate) fn contract_linear(
    plans: &[LinearBranchPlan],
    acc: &[f64],
    w: usize,
    real: usize,
    params: &[f64],
    n_params: usize,
    grad: &mut [f64],
) {
    for (e, plan) in plans.iter().enumerate() {
        for deriv in &plan.derivs {
            for lane in 0..real {
                let dval = param_deriv_factor(deriv, params, lane, n_params);
                grad[deriv.param as usize * w + lane] -= acc[e * w + lane] * dval;
            }
        }
    }
}

/// Contract a reactive branch accumulator into the per-parameter gradient vector.
pub(crate) fn contract_reactive(
    plans: &[ReactiveBranchPlan],
    acc: &[f64],
    w: usize,
    real: usize,
    params: &[f64],
    n_params: usize,
    grad: &mut [f64],
) {
    for (e, plan) in plans.iter().enumerate() {
        for deriv in &plan.derivs {
            for lane in 0..real {
                let dval = param_deriv_factor(deriv, params, lane, n_params);
                grad[deriv.param as usize * w + lane] -= acc[e * w + lane] * dval;
            }
        }
    }
}

/// `d(stamp value)/dp` for one branch derivative, including the two-parameter
/// monomial case.
pub(crate) fn param_deriv_factor(
    deriv: &ParamDeriv,
    params: &[f64],
    lane: usize,
    n_params: usize,
) -> f64 {
    let p = params[lane * n_params + deriv.param as usize];
    let v = if deriv.other == u32::MAX {
        if deriv.inverse {
            1.0 / p
        } else {
            p
        }
    } else {
        let q = params[lane * n_params + deriv.other as usize];
        let product = p * q;
        if deriv.inverse {
            1.0 / product
        } else {
            product
        }
    };
    if deriv.inverse {
        -v / p
    } else {
        v / p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_contraction_handles_multiple_parameters() {
        let lin = LinearBranchPlan {
            kernel: LinKernel {
                r0: 0,
                r1: 1,
                c0: 0,
                c1: 1,
                k: 1.0,
            },
            derivs: vec![
                ParamDeriv {
                    param: 0,
                    inverse: false,
                    other: u32::MAX,
                },
                ParamDeriv {
                    param: 1,
                    inverse: true,
                    other: u32::MAX,
                },
            ],
        };
        let acc = [3.0f64, 0.0];
        // One real lane, two parameter columns.
        let params = [2.0f64, 4.0];
        let mut grad = vec![0.0f64; 4];
        contract_linear(&[lin], &acc, 2, 1, &params, 2, &mut grad);
        assert!((grad[0] + 3.0).abs() < 1e-14, "{grad:?}");
        assert!((grad[2] - 3.0 / 16.0).abs() < 1e-14, "{grad:?}");

        let reac = ReactiveBranchPlan {
            kernel: ReacKernel {
                la: 0,
                lb: 1,
                va: 0,
                vb: 1,
                bdf_sign: 1.0,
                mu_idx: u32::MAX,
                trap_lambda: false,
            },
            derivs: vec![
                ParamDeriv {
                    param: 0,
                    inverse: false,
                    other: u32::MAX,
                },
                ParamDeriv {
                    param: 1,
                    inverse: true,
                    other: u32::MAX,
                },
            ],
        };
        let mut grad = vec![0.0f64; 4];
        contract_reactive(&[reac], &acc, 2, 1, &params, 2, &mut grad);
        assert!((grad[0] + 3.0).abs() < 1e-14, "{grad:?}");
        assert!((grad[2] - 3.0 / 16.0).abs() < 1e-14, "{grad:?}");
    }
}
