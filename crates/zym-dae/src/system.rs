//! Domain-agnostic Index-1 implicit DAE system builder and representation.
//!
//! Models systems in semi-explicit affine-linear + templated-nonlinear form:
//!
//! ```text
//! d/dt (M_lin(p) x + q_nl(x, p)) + G_lin(p) x + f_nl(x, u(t), p, t) - b_lin(u(t), p, t) = 0
//! y(t) = g(x(t), u(t), p, t)
//! ```
//!
//! Reusable physics/discretization stencils can be stamped via
//! [`KernelTemplateDef`] + [`ParamBinding`] so compilation scales in `O(1)`
//! with respect to repeated instance count.

use zym_core::{Arena, ExprId, RegionKind, SymbolId};
use zym_rules::{diff, simplify_fast};

use crate::compile::DaeCompiledModel;
use crate::DaeError;

/// Canonical name of the DAE time symbol.
pub const TIME_SYMBOL_NAME: &str = "t";

/// Strongly-typed state index in [`DaeSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StateId(pub usize);

impl StateId {
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Strongly-typed control input index in [`DaeSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ControlId(pub usize);

impl ControlId {
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Strongly-typed global parameter index in [`DaeSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamId(pub usize);

impl ParamId {
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Strongly-typed observable index in [`DaeSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObservableId(pub usize);

impl ObservableId {
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Classification of a state variable in the Index-1 DAE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// Differential variable (typically receives pseudo-transient regularization).
    Differential,
    /// Algebraic constraint or multiplier variable.
    Algebraic,
}

/// Declaration of one state unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateDecl {
    pub id: StateId,
    pub symbol: SymbolId,
    pub kind: StateKind,
    /// Whether `SteadyPlan` PTC may add `g_ptc * (x - x_anchor)` on this diagonal.
    pub regularizable: bool,
}

/// How a local parameter slot of a [`KernelTemplateDef`] instance resolves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamBinding {
    /// Fixed compile-time or instance-specific constant.
    Const(f64),
    /// Global parameter `p[idx]`.
    Global(u32),
    /// Affine function `scale * p[param] + offset`.
    Affine {
        param: u32,
        scale: f64,
        offset: f64,
    },
}

impl ParamBinding {
    /// Evaluates the slot value for a parameter vector.
    #[inline(always)]
    pub fn resolve(self, params: &[f64]) -> f64 {
        match self {
            ParamBinding::Const(v) => v,
            ParamBinding::Global(idx) => params[idx as usize],
            ParamBinding::Affine {
                param,
                scale,
                offset,
            } => scale * params[param as usize] + offset,
        }
    }

    /// Returns `Some((param_idx, dslot/dp))` if this slot depends on a global parameter.
    #[inline(always)]
    pub fn param_deriv(self) -> Option<(u32, f64)> {
        match self {
            ParamBinding::Const(_) => None,
            ParamBinding::Global(idx) => Some((idx, 1.0)),
            ParamBinding::Affine { param, scale, .. } => Some((param, scale)),
        }
    }

    /// True if this slot depends on a global parameter.
    #[inline(always)]
    pub fn is_parametric(self) -> bool {
        !matches!(self, ParamBinding::Const(_))
    }
}

/// Coefficient of a linear matrix (`M_lin`, `G_lin`) or RHS (`b_lin`) stamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearCoeff {
    Const(f64),
    Param(ParamId),
    AffineParam {
        param: ParamId,
        scale: f64,
        offset: f64,
    },
    /// Symbolic expression in global parameters `p` (and `u(t), t` for `b_lin`).
    Expr(ExprId),
}

impl LinearCoeff {
    /// Converts the linear coefficient to a symbolic `ExprId` in `arena`.
    pub fn to_expr(self, arena: &Arena, params: &[SymbolId]) -> ExprId {
        match self {
            LinearCoeff::Const(v) => {
                if v == 0.0 {
                    ExprId::ZERO
                } else if v == 1.0 {
                    ExprId::ONE
                } else {
                    arena.float(RegionKind::Base, v)
                }
            }
            LinearCoeff::Param(pid) => arena.intern_sym(RegionKind::Base, params[pid.0]),
            LinearCoeff::AffineParam {
                param,
                scale,
                offset,
            } => {
                let psym = arena.intern_sym(RegionKind::Base, params[param.0]);
                let s = arena.float(RegionKind::Base, scale);
                let term = arena.mul(RegionKind::Base, &[s, psym]);
                if offset == 0.0 {
                    term
                } else {
                    let off = arena.float(RegionKind::Base, offset);
                    arena.add(RegionKind::Base, &[term, off])
                }
            }
            LinearCoeff::Expr(e) => e,
        }
    }
}

/// One stamped entry in `M_lin` or `G_lin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearEntry {
    pub row: usize,
    pub col: StateId,
    pub coeff: LinearCoeff,
}

/// One stamped entry in `b_lin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearRhsEntry {
    pub row: usize,
    pub coeff: LinearCoeff,
}

/// Reusable nonlinear/stencil kernel template definition.
///
/// The expressions `q_exprs` and `f_exprs` are written in terms of placeholder
/// local symbols (`state_ports`, `control_ports`, `param_slots`, `time_sym`),
/// never instance-specific names or numeric cards.
#[derive(Clone, Debug)]
pub struct KernelTemplateDef {
    pub state_ports: Vec<SymbolId>,
    pub control_ports: Vec<SymbolId>,
    pub param_slots: Vec<SymbolId>,
    pub time_sym: Option<SymbolId>,
    pub q_exprs: Vec<ExprId>,
    pub f_exprs: Vec<ExprId>,
}

/// One instantiated placement of a [`KernelTemplateDef`] into global DAE rows.
#[derive(Clone, Debug)]
pub struct KernelInstance {
    pub def: KernelTemplateDef,
    pub state_ports: Vec<StateId>,
    pub control_ports: Vec<ControlId>,
    pub param_bindings: Vec<ParamBinding>,
    pub target_rows: Vec<usize>,
}

/// Immutable description of an Index-1 DAE system ready for compilation.
#[derive(Clone, Debug)]
pub struct DaeSystem {
    pub(crate) arena_uid: u64,
    pub(crate) states: Vec<StateDecl>,
    pub(crate) controls: Vec<SymbolId>,
    pub(crate) params: Vec<SymbolId>,
    pub(crate) time_sym: SymbolId,
    pub(crate) n_rows: usize,
    pub(crate) linear_m: Vec<LinearEntry>,
    pub(crate) linear_g: Vec<LinearEntry>,
    pub(crate) linear_b: Vec<LinearRhsEntry>,
    pub(crate) q_nl: Vec<ExprId>,
    pub(crate) f_nl: Vec<ExprId>,
    pub(crate) observables: Vec<ExprId>,
    pub(crate) kernel_instances: Vec<KernelInstance>,
}

impl DaeSystem {
    pub fn arena_uid(&self) -> u64 {
        self.arena_uid
    }

    pub fn n_states(&self) -> usize {
        self.states.len()
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub fn n_controls(&self) -> usize {
        self.controls.len()
    }

    pub fn n_params(&self) -> usize {
        self.params.len()
    }

    pub fn n_observables(&self) -> usize {
        self.observables.len()
    }

    pub fn states(&self) -> &[StateDecl] {
        &self.states
    }

    pub fn controls(&self) -> &[SymbolId] {
        &self.controls
    }

    pub fn params(&self) -> &[SymbolId] {
        &self.params
    }

    pub fn time_symbol(&self) -> SymbolId {
        self.time_sym
    }

    /// Compiles this DAE system into an immutable, `Send + Sync` execution plan.
    pub fn compile(&self, arena: &Arena) -> Result<DaeCompiledModel, DaeError> {
        crate::compile::compile_system(arena, self)
    }
}

/// Ergonomic builder for constructing [`DaeSystem`]s over an [`Arena`].
pub struct DaeBuilder<'a> {
    arena: &'a Arena,
    states: Vec<StateDecl>,
    controls: Vec<SymbolId>,
    params: Vec<SymbolId>,
    time_sym: SymbolId,
    n_rows: usize,
    linear_m: Vec<LinearEntry>,
    linear_g: Vec<LinearEntry>,
    linear_b: Vec<LinearRhsEntry>,
    q_nl: Vec<ExprId>,
    f_nl: Vec<ExprId>,
    observables: Vec<ExprId>,
    kernel_instances: Vec<KernelInstance>,
}

impl<'a> DaeBuilder<'a> {
    /// Creates a new builder backed by `arena`.
    pub fn new(arena: &'a Arena) -> Self {
        let time_sym = arena.symbol(TIME_SYMBOL_NAME);
        Self {
            arena,
            states: Vec::new(),
            controls: Vec::new(),
            params: Vec::new(),
            time_sym,
            n_rows: 0,
            linear_m: Vec::new(),
            linear_g: Vec::new(),
            linear_b: Vec::new(),
            q_nl: Vec::new(),
            f_nl: Vec::new(),
            observables: Vec::new(),
            kernel_instances: Vec::new(),
        }
    }

    pub fn arena(&self) -> &'a Arena {
        self.arena
    }

    pub fn time_symbol(&self) -> SymbolId {
        self.time_sym
    }

    fn ensure_rows(&mut self, min_rows: usize) {
        if min_rows > self.n_rows {
            self.n_rows = min_rows;
            self.q_nl.resize(min_rows, ExprId::ZERO);
            self.f_nl.resize(min_rows, ExprId::ZERO);
        }
    }

    /// Registers a differential state (`regularizable = true` by default).
    pub fn add_differential_state(&mut self, sym: SymbolId) -> StateId {
        let id = StateId(self.states.len());
        self.states.push(StateDecl {
            id,
            symbol: sym,
            kind: StateKind::Differential,
            regularizable: true,
        });
        self.ensure_rows(self.states.len());
        id
    }

    /// Registers an algebraic state (`regularizable = false` by default).
    pub fn add_algebraic_state(&mut self, sym: SymbolId) -> StateId {
        let id = StateId(self.states.len());
        self.states.push(StateDecl {
            id,
            symbol: sym,
            kind: StateKind::Algebraic,
            regularizable: false,
        });
        self.ensure_rows(self.states.len());
        id
    }

    /// Overrides whether `SteadyPlan` PTC may add diagonal regularization on `state`.
    pub fn set_regularizable(&mut self, state: StateId, regularizable: bool) {
        self.states[state.0].regularizable = regularizable;
    }

    /// Registers a time-varying control input `u_k`.
    pub fn add_control(&mut self, sym: SymbolId) -> ControlId {
        let id = ControlId(self.controls.len());
        self.controls.push(sym);
        id
    }

    /// Registers a differentiable parameter `p_k`.
    pub fn add_param(&mut self, sym: SymbolId) -> ParamId {
        let id = ParamId(self.params.len());
        self.params.push(sym);
        id
    }

    /// Stamps `M_lin[row, col] += coeff`.
    pub fn add_linear_m(&mut self, row: usize, col: StateId, coeff: LinearCoeff) {
        self.ensure_rows(row + 1);
        self.linear_m.push(LinearEntry { row, col, coeff });
    }

    /// Stamps `G_lin[row, col] += coeff`.
    pub fn add_linear_g(&mut self, row: usize, col: StateId, coeff: LinearCoeff) {
        self.ensure_rows(row + 1);
        self.linear_g.push(LinearEntry { row, col, coeff });
    }

    /// Stamps `b_lin[row] += coeff` (subtracted in `M' + q' + G x + f - b = 0`).
    pub fn add_linear_b(&mut self, row: usize, coeff: LinearCoeff) {
        self.ensure_rows(row + 1);
        self.linear_b.push(LinearRhsEntry { row, coeff });
    }

    /// Accumulates a nonlinear generalized momentum/charge term `q_nl[row] += expr`.
    pub fn add_q_nl(&mut self, row: usize, expr: ExprId) {
        self.ensure_rows(row + 1);
        if expr == ExprId::ZERO {
            return;
        }
        if self.q_nl[row] == ExprId::ZERO {
            self.q_nl[row] = expr;
        } else {
            self.q_nl[row] = self.arena.add(RegionKind::Base, &[self.q_nl[row], expr]);
        }
    }

    /// Accumulates a nonlinear residual term `f_nl[row] += expr`.
    pub fn add_f_nl(&mut self, row: usize, expr: ExprId) {
        self.ensure_rows(row + 1);
        if expr == ExprId::ZERO {
            return;
        }
        if self.f_nl[row] == ExprId::ZERO {
            self.f_nl[row] = expr;
        } else {
            self.f_nl[row] = self.arena.add(RegionKind::Base, &[self.f_nl[row], expr]);
        }
    }

    /// Convenience alias for [`Self::add_f_nl`].
    pub fn add_residual(&mut self, row: usize, expr: ExprId) {
        self.add_f_nl(row, expr);
    }

    /// Convenience alias for [`Self::add_q_nl`].
    pub fn add_conservation(&mut self, row: usize, expr: ExprId) {
        self.add_q_nl(row, expr);
    }

    /// Registers an observable expression `y_k = g(x, u, p, t)`.
    pub fn add_observable(&mut self, expr: ExprId) -> ObservableId {
        let id = ObservableId(self.observables.len());
        self.observables.push(expr);
        id
    }

    /// Stamps an instance of a reusable [`KernelTemplateDef`] onto `target_rows`.
    pub fn add_kernel_instance(
        &mut self,
        def: &KernelTemplateDef,
        state_ports: &[StateId],
        control_ports: &[ControlId],
        param_bindings: &[ParamBinding],
        target_rows: &[usize],
    ) {
        if let Some(&max_r) = target_rows.iter().max() {
            self.ensure_rows(max_r + 1);
        }
        self.kernel_instances.push(KernelInstance {
            def: def.clone(),
            state_ports: state_ports.to_vec(),
            control_ports: control_ports.to_vec(),
            param_bindings: param_bindings.to_vec(),
            target_rows: target_rows.to_vec(),
        });
    }

    /// Symbolically differentiates a mechanical position constraint `h(q, t) = 0`
    /// twice via `zym_rules::diff` and appends the Baumgarte-stabilized Index-1
    /// algebraic constraint:
    ///
    /// ```text
    /// h_ddot + 2 * alpha * h_dot + beta^2 * h = 0
    /// ```
    ///
    /// When the velocity rows for every `v` in `v_vars` have already been stamped
    /// with a diagonal `M_lin` entry (mass `m_k`), their accelerations
    /// `dv_k/dt = -(G_lin x + f_nl - b_lin)_{r_v} / m_k` are substituted into
    /// `h_ddot` so the resulting constraint row is purely algebraic (Index-1) and
    /// gives a non-singular diagonal pivot for the Lagrange multiplier. Otherwise,
    /// `h_dot` is stamped into `q_nl[row]` and `2*alpha*h_dot + beta^2*h` into
    /// `f_nl[row]`.
    pub fn reduce_index_baumgarte(
        &mut self,
        row: usize,
        h_expr: ExprId,
        q_vars: &[StateId],
        v_vars: &[StateId],
        alpha: f64,
        beta: f64,
    ) {
        assert_eq!(
            q_vars.len(),
            v_vars.len(),
            "reduce_index_baumgarte: q_vars and v_vars must have equal length"
        );
        self.ensure_rows(row + 1);

        let arena = self.arena;
        // 1. h_dot = sum_k (dh/dq_k) * v_k + dh/dt
        let mut h_dot_terms: Vec<ExprId> = Vec::with_capacity(q_vars.len() + 1);
        for (&qid, &vid) in q_vars.iter().zip(v_vars.iter()) {
            let q_sym = self.states[qid.0].symbol;
            let v_sym = self.states[vid.0].symbol;
            let dh_dq = diff(arena, h_expr, q_sym);
            if dh_dq != ExprId::ZERO {
                let v_expr = arena.intern_sym(RegionKind::Base, v_sym);
                h_dot_terms.push(arena.mul(RegionKind::Base, &[dh_dq, v_expr]));
            }
        }
        let dh_dt = diff(arena, h_expr, self.time_sym);
        if dh_dt != ExprId::ZERO {
            h_dot_terms.push(dh_dt);
        }
        let h_dot = if h_dot_terms.is_empty() {
            ExprId::ZERO
        } else {
            let raw = arena.add(RegionKind::Base, &h_dot_terms);
            simplify_fast(arena, raw)
        };

        // 2. Try to resolve explicit symbolic accelerations a_k = dv_k/dt from existing rows.
        let accel_exprs = self.try_extract_accelerations(v_vars);

        let damp_term = if alpha != 0.0 && h_dot != ExprId::ZERO {
            let c = arena.float(RegionKind::Base, 2.0 * alpha);
            arena.mul(RegionKind::Base, &[c, h_dot])
        } else {
            ExprId::ZERO
        };
        let stiff_term = if beta != 0.0 && h_expr != ExprId::ZERO {
            let c = arena.float(RegionKind::Base, beta * beta);
            arena.mul(RegionKind::Base, &[c, h_expr])
        } else {
            ExprId::ZERO
        };

        if let Some(accels) = accel_exprs {
            // h_ddot = sum_k (dh_dot/dq_k)*v_k + sum_k (dh_dot/dv_k)*a_k + dh_dot/dt
            let mut h_ddot_terms: Vec<ExprId> = Vec::with_capacity(2 * q_vars.len() + 1);
            for (&qid, &vid) in q_vars.iter().zip(v_vars.iter()) {
                let q_sym = self.states[qid.0].symbol;
                let v_sym = self.states[vid.0].symbol;
                let d_q = diff(arena, h_dot, q_sym);
                if d_q != ExprId::ZERO {
                    let v_expr = arena.intern_sym(RegionKind::Base, v_sym);
                    h_ddot_terms.push(arena.mul(RegionKind::Base, &[d_q, v_expr]));
                }
            }
            for (&vid, &a_expr) in v_vars.iter().zip(accels.iter()) {
                let v_sym = self.states[vid.0].symbol;
                let d_v = diff(arena, h_dot, v_sym);
                if d_v != ExprId::ZERO && a_expr != ExprId::ZERO {
                    h_ddot_terms.push(arena.mul(RegionKind::Base, &[d_v, a_expr]));
                }
            }
            let d_t = diff(arena, h_dot, self.time_sym);
            if d_t != ExprId::ZERO {
                h_ddot_terms.push(d_t);
            }
            let h_ddot = if h_ddot_terms.is_empty() {
                ExprId::ZERO
            } else {
                arena.add(RegionKind::Base, &h_ddot_terms)
            };
            let full = arena.add(RegionKind::Base, &[h_ddot, damp_term, stiff_term]);
            let simp = simplify_fast(arena, full);
            self.add_f_nl(row, simp);
        } else {
            self.add_q_nl(row, h_dot);
            let fb = arena.add(RegionKind::Base, &[damp_term, stiff_term]);
            let simp = simplify_fast(arena, fb);
            self.add_f_nl(row, simp);
        }
    }

    fn try_extract_accelerations(&self, v_vars: &[StateId]) -> Option<Vec<ExprId>> {
        let arena = self.arena;
        let mut out = Vec::with_capacity(v_vars.len());
        for &vid in v_vars {
            let mut found_row: Option<usize> = None;
            for r in 0..self.n_rows {
                if self.q_nl[r] != ExprId::ZERO {
                    continue;
                }
                let mut has_v = false;
                let mut only_v = true;
                for m in &self.linear_m {
                    if m.row == r {
                        if m.col == vid {
                            has_v = true;
                        } else {
                            only_v = false;
                            break;
                        }
                    }
                }
                if has_v && only_v {
                    found_row = Some(r);
                    break;
                }
            }
            let r_v = found_row?;
            // Sum M_lin[r_v, vid]
            let mut m_terms: Vec<ExprId> = Vec::new();
            for m in &self.linear_m {
                if m.row == r_v && m.col == vid {
                    m_terms.push(m.coeff.to_expr(arena, &self.params));
                }
            }
            let m_expr = simplify_fast(arena, arena.add(RegionKind::Base, &m_terms));
            if m_expr == ExprId::ZERO {
                return None;
            }
            // Build rhs_v = sum(G_lin[r_v, c] * x_c) + f_nl[r_v] - sum(b_lin[r_v])
            let mut rhs_terms: Vec<ExprId> = Vec::new();
            for g in &self.linear_g {
                if g.row == r_v {
                    let c_expr = g.coeff.to_expr(arena, &self.params);
                    let x_expr = arena.intern_sym(RegionKind::Base, self.states[g.col.0].symbol);
                    rhs_terms.push(arena.mul(RegionKind::Base, &[c_expr, x_expr]));
                }
            }
            if self.f_nl[r_v] != ExprId::ZERO {
                rhs_terms.push(self.f_nl[r_v]);
            }
            for b in &self.linear_b {
                if b.row == r_v {
                    let b_expr = b.coeff.to_expr(arena, &self.params);
                    rhs_terms.push(arena.neg(RegionKind::Base, b_expr));
                }
            }
            let rhs_v = if rhs_terms.is_empty() {
                ExprId::ZERO
            } else {
                arena.add(RegionKind::Base, &rhs_terms)
            };
            let minus_one = arena.int(RegionKind::Base, -1);
            let inv_m = arena.pow(RegionKind::Base, m_expr, minus_one);
            let neg_rhs = arena.neg(RegionKind::Base, rhs_v);
            let a_k = simplify_fast(arena, arena.mul(RegionKind::Base, &[neg_rhs, inv_m]));
            out.push(a_k);
        }
        Some(out)
    }

    /// Finalizes the [`DaeSystem`] descriptor without compiling it.
    pub fn build(self) -> DaeSystem {
        DaeSystem {
            arena_uid: self.arena.uid(),
            states: self.states,
            controls: self.controls,
            params: self.params,
            time_sym: self.time_sym,
            n_rows: self.n_rows,
            linear_m: self.linear_m,
            linear_g: self.linear_g,
            linear_b: self.linear_b,
            q_nl: self.q_nl,
            f_nl: self.f_nl,
            observables: self.observables,
            kernel_instances: self.kernel_instances,
        }
    }

    /// Builds and compiles the DAE system into a reusable [`DaeCompiledModel`].
    pub fn compile(self) -> Result<DaeCompiledModel, DaeError> {
        let arena = self.arena;
        let sys = self.build();
        sys.compile(arena)
    }
}
