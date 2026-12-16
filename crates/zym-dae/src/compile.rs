//! Symbolic compilation of [`DaeSystem`] into immutable `Send + Sync`
//! [`FlatProgram`]s, equation-signature [`CompiledTemplate`]s, shared
//! [`SparseLuPlan`] with [`safe_pivot_order`], and reusable [`DaeWorkspace`].

use std::collections::{BTreeSet, HashMap};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use zym_core::{Arena, ExprId, RegionKind, SimdMode, SymbolId};
use zym_jit::{eval_multi_real_ptrs_into, eval_scalar_with_params, FlatProgram};
use zym_linalg::{compile_with_ordering, markowitz_order, safe_pivot_order, SparseLuPlan};
use zym_rules::{depends_on, diff, simplify_fast, subs};

use crate::lu_simd::{AlignedBuf, RealKernel, RealSched};
use crate::system::{DaeSystem, KernelInstance, LinearCoeff, ParamBinding};
use crate::DaeError;

// ---------------------------------------------------------------------------
// Template deduplication key
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RawTemplateCacheKey {
    state_ports: Vec<SymbolId>,
    control_ports: Vec<SymbolId>,
    param_slots: Vec<SymbolId>,
    time_sym: Option<SymbolId>,
    q_exprs: Vec<ExprId>,
    f_exprs: Vec<ExprId>,
    active_slot_mask: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TemplateSignature {
    n_state_ports: usize,
    n_control_ports: usize,
    n_param_slots: usize,
    has_time: bool,
    canonical_q: Vec<ExprId>,
    canonical_f: Vec<ExprId>,
    active_slot_mask: Vec<u64>,
}

// ---------------------------------------------------------------------------
// Compiled template structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplJacEntry {
    pub local_row: usize,
    pub local_col: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplParamEntry {
    pub local_row: usize,
    pub slot_idx: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplCtrlEntry {
    pub local_row: usize,
    pub local_ctrl: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplHessStateEntry {
    pub local_row: usize,
    pub col_j: usize,
    pub col_l: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplHessSlotEntry {
    pub local_row: usize,
    pub col_j: usize,
    pub slot_idx: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplHessCtrlStateEntry {
    pub local_row: usize,
    pub local_ctrl: usize,
    pub col_l: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplHessCtrlSlotEntry {
    pub local_row: usize,
    pub local_ctrl: usize,
    pub slot_idx: usize,
    pub out_idx: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledTemplateInstance {
    pub state_ports: Vec<usize>,
    pub control_ports: Vec<usize>,
    pub param_bindings: Vec<ParamBinding>,
    /// Pre-filtered `(slot_idx, global_param, dslot_dp)` for active slots.
    pub active_slot_derivs: Vec<(usize, usize, f64)>,
    pub target_rows: Vec<usize>,
    /// Global `SparseLuPlan` slot for each entry in `tpl.dq_dx`.
    pub jq_slots: Vec<usize>,
    /// Global `SparseLuPlan` slot for each entry in `tpl.df_dx`.
    pub jf_slots: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledTemplate {
    pub has_time: bool,
    pub n_fwd_inputs: usize,

    pub fwd_prog: FlatProgram,
    pub q_outs: Vec<(usize, usize)>, // (local_row, out_idx)
    pub f_outs: Vec<(usize, usize)>, // (local_row, out_idx)
    pub dq_dx: Vec<TplJacEntry>,
    pub df_dx: Vec<TplJacEntry>,

    pub adj_prog: Option<FlatProgram>,
    pub dq_dslot: Vec<TplParamEntry>,
    pub df_dslot: Vec<TplParamEntry>,
    pub df_du: Vec<TplCtrlEntry>,

    pub hess_prog: Option<FlatProgram>,
    pub d2q_dxdx: Vec<TplHessStateEntry>,
    pub d2f_dxdx: Vec<TplHessStateEntry>,
    pub d2q_dxds: Vec<TplHessSlotEntry>,
    pub d2f_dxds: Vec<TplHessSlotEntry>,
    pub d2f_dudx: Vec<TplHessCtrlStateEntry>,
    pub d2f_duds: Vec<TplHessCtrlSlotEntry>,

    pub instances: Vec<CompiledTemplateInstance>,
}

// ---------------------------------------------------------------------------
// Compiled linear skeleton & custom nonlinear terms
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) enum CompiledLinCoeff {
    Const(f64),
    Param(usize),
    Affine {
        param: usize,
        scale: f64,
        offset: f64,
    },
    ProgOut(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledLinEntry {
    pub row: usize,
    pub col: usize,
    pub slot: usize,
    pub kind: CompiledLinCoeff,
    /// Nonzero `(param_idx, deriv_out_idx)` in `lin_deriv_prog` when `kind` is `ProgOut`.
    pub param_derivs: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledRhsEntry {
    pub row: usize,
    pub kind: CompiledLinCoeff,
    pub param_derivs: Vec<(usize, usize)>,
    pub ctrl_derivs: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomJacEntry {
    pub slot: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomParamEntry {
    pub row: usize,
    pub param: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomCtrlEntry {
    pub row: usize,
    pub ctrl: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomHessStateEntry {
    pub row: usize,
    pub col_j: usize,
    pub col_l: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomHessParamEntry {
    pub row: usize,
    pub col_j: usize,
    pub param: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomHessCtrlStateEntry {
    pub row: usize,
    pub ctrl: usize,
    pub col_l: usize,
    pub out_idx: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CustomHessCtrlParamEntry {
    pub row: usize,
    pub ctrl: usize,
    pub param: usize,
    pub out_idx: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledObservables {
    pub prog: Option<FlatProgram>,
    pub g_outs: Vec<(usize, usize)>,
    pub dg_dx: Vec<(usize, usize, usize)>, // (obs, state, out_idx)
    pub dg_du: Vec<(usize, usize, usize)>, // (obs, ctrl, out_idx)
    pub hess_prog: Option<FlatProgram>,
    pub d2g_dxdx: Vec<(usize, usize, usize, usize)>, // (obs, col_j, col_l, out_idx)
    pub d2g_dxdp: Vec<(usize, usize, usize, usize)>, // (obs, col_j, param, out_idx)
    pub d2g_dudx: Vec<(usize, usize, usize, usize)>, // (obs, ctrl, col_l, out_idx)
    pub d2g_dudp: Vec<(usize, usize, usize, usize)>, // (obs, ctrl, param, out_idx)
}

// ---------------------------------------------------------------------------
// DaeCompiledModel
// ---------------------------------------------------------------------------

/// Immutable, `Send + Sync` compiled representation of a [`DaeSystem`].
#[derive(Clone, Debug)]
pub struct DaeCompiledModel {
    pub(crate) n_states: usize,
    pub(crate) n_controls: usize,
    pub(crate) n_params: usize,
    pub(crate) n_obs: usize,
    pub(crate) regularizable: Vec<bool>,
    pub(crate) is_differential: Vec<bool>,
    /// True for rows that have a nonzero time-derivative `M_lin` or `q_nl` term.
    pub(crate) has_q: Vec<bool>,

    pub(crate) lu_plan: SparseLuPlan,
    pub(crate) u_off: Vec<u32>,
    pub(crate) u_col: Vec<u32>,
    pub(crate) u_slot: Vec<u32>,
    pub(crate) l_off: Vec<u32>,
    pub(crate) l_op: Vec<u32>,
    pub(crate) slot_map: HashMap<(usize, usize), usize>,
    pub(crate) reg_diag_slots: Vec<(usize, usize)>, // (state_idx, lu_slot)

    pub(crate) m_lin: Vec<CompiledLinEntry>,
    pub(crate) g_lin: Vec<CompiledLinEntry>,
    /// Deduplicated `(row, col, slot)` triples for `M_lin` matrix-vector products.
    pub(crate) m_lin_nz: Vec<(usize, usize, usize)>,
    /// Deduplicated `(row, col, slot)` triples for `G_lin` matrix-vector products.
    pub(crate) g_lin_nz: Vec<(usize, usize, usize)>,
    /// Deduplicated `(row, col, slot)` triples for `J_q = d(q_nl)/dx` transpose products.
    pub(crate) jq_nz: Vec<(usize, usize, usize)>,
    /// Deduplicated `(row, col, slot)` triples for `J_f = d(f_nl)/dx` products.
    pub(crate) jf_nz: Vec<(usize, usize, usize)>,
    pub(crate) b_lin: Vec<CompiledRhsEntry>,

    pub(crate) lin_prog: Option<FlatProgram>,
    pub(crate) lin_deriv_prog: Option<FlatProgram>,
    pub(crate) rhs_prog: Option<FlatProgram>,
    pub(crate) rhs_deriv_prog: Option<FlatProgram>,
    pub(crate) rhs_hess_prog: Option<FlatProgram>,
    pub(crate) d2b_dudp: Vec<CustomHessCtrlParamEntry>,

    pub(crate) custom_fwd_prog: Option<FlatProgram>,
    pub(crate) custom_q_outs: Vec<(usize, usize)>,
    pub(crate) custom_f_outs: Vec<(usize, usize)>,
    pub(crate) custom_jq: Vec<CustomJacEntry>,
    pub(crate) custom_jf: Vec<CustomJacEntry>,

    pub(crate) custom_adj_prog: Option<FlatProgram>,
    pub(crate) custom_dq_dp: Vec<CustomParamEntry>,
    pub(crate) custom_df_dp: Vec<CustomParamEntry>,
    pub(crate) custom_df_du: Vec<CustomCtrlEntry>,

    pub(crate) custom_hess_prog: Option<FlatProgram>,
    pub(crate) custom_d2q_dxdx: Vec<CustomHessStateEntry>,
    pub(crate) custom_d2f_dxdx: Vec<CustomHessStateEntry>,
    pub(crate) custom_d2q_dxdp: Vec<CustomHessParamEntry>,
    pub(crate) custom_d2f_dxdp: Vec<CustomHessParamEntry>,
    pub(crate) custom_d2f_dudx: Vec<CustomHessCtrlStateEntry>,
    pub(crate) custom_d2f_dudp: Vec<CustomHessCtrlParamEntry>,

    pub(crate) templates: Vec<CompiledTemplate>,
    pub(crate) observables: CompiledObservables,

    /// True if `q_nl` and `f_nl` are both affine in `x` (no state-dependent Jacobian).
    pub(crate) is_linear_in_x: bool,
    /// True if Jacobian `(M_lin + J_q, G_lin + J_f)` is independent of `x, u, t`.
    pub(crate) is_lti_jacobian: bool,
    /// True if nonlinear `f_nl` expressions depend on `u` or `t`.
    pub(crate) lti_rhs_uses_nl: bool,
    pub(crate) compile_time_secs: f64,
}

impl DaeCompiledModel {
    pub fn n_states(&self) -> usize {
        self.n_states
    }

    pub fn n_controls(&self) -> usize {
        self.n_controls
    }

    pub fn n_params(&self) -> usize {
        self.n_params
    }

    pub fn n_observables(&self) -> usize {
        self.n_obs
    }

    /// Number of unique equation-signature [`KernelTemplateDef`] programs compiled.
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Total number of template instances stamped into this model.
    pub fn instance_count(&self) -> usize {
        self.templates.iter().map(|t| t.instances.len()).sum()
    }

    /// True if `M` and `G` (including affine template terms) do not depend on `x`.
    pub fn is_linear_in_x(&self) -> bool {
        self.is_linear_in_x
    }

    /// True if `M(p)` and `G(p)` are independent of `(x, u, t)` (enables 1-2 LU fast path).
    pub fn is_lti_jacobian(&self) -> bool {
        self.is_lti_jacobian
    }

    pub fn sparse_plan(&self) -> &SparseLuPlan {
        &self.lu_plan
    }

    pub fn compile_time_secs(&self) -> f64 {
        self.compile_time_secs
    }

    /// Allocates a reusable mutable workspace sized for this model.
    pub fn new_workspace(&self) -> DaeWorkspace {
        DaeWorkspace::new(self)
    }

    pub(crate) fn sched(&self) -> RealSched<'_> {
        RealSched::new(
            &self.lu_plan,
            &self.u_off,
            &self.u_col,
            &self.u_slot,
            &self.l_off,
            &self.l_op,
        )
    }

    #[inline]
    pub(crate) fn max_custom_inputs(&self) -> usize {
        self.n_states + self.n_controls + self.n_params + 1
    }
}

// ---------------------------------------------------------------------------
// DaeWorkspace — reusable zero-allocation hot-loop buffers
// ---------------------------------------------------------------------------

/// Reusable mutable scratch & trajectory storage for zero-allocation execution.
#[derive(Clone, Debug)]
pub struct DaeWorkspace {
    pub(crate) n_states: usize,
    pub(crate) n_slots: usize,

    // Single-point residual & Jacobian accumulation
    pub(crate) q_val: Vec<f64>,
    pub(crate) f_val: Vec<f64>,
    pub(crate) b_val: Vec<f64>,
    pub(crate) m_slots: Vec<f64>,
    pub(crate) g_slots: Vec<f64>,
    pub(crate) jq_slots: Vec<f64>,
    pub(crate) jf_slots: Vec<f64>,
    pub(crate) rhs: Vec<f64>,
    pub(crate) x_tmp: Vec<f64>,
    pub(crate) dx: Vec<f64>,
    pub(crate) anchor: Vec<f64>,
    pub(crate) entry_x: Vec<f64>,
    pub(crate) lu_vals: Vec<f64>,
    pub(crate) lu_inv: Vec<f64>,
    pub(crate) lu_tmp: Vec<f64>,

    // Scalar program evaluation scratch
    pub(crate) jit_in: Vec<f64>,
    pub(crate) jit_out: Vec<f64>,
    pub(crate) jit_scratch: Vec<f64>,

    // Template SoA evaluation scratch (supports W up to 8 lanes)
    pub(crate) tpl_in: Vec<f64>,
    pub(crate) tpl_out: Vec<f64>,
    pub(crate) tpl_in_ptrs: Vec<*const f64>,
    pub(crate) tpl_out_ptrs: Vec<*mut f64>,

    // Adjoint / VJP scratch
    pub(crate) lam: Vec<f64>,
    pub(crate) lam_next: Vec<f64>,
    pub(crate) lam_next2: Vec<f64>,
    pub(crate) mu_cur: Vec<f64>,
    pub(crate) eta_known: Vec<f64>,
    pub(crate) eta_total: Vec<f64>,
    pub(crate) adj_rhs: Vec<f64>,
    pub(crate) x_bar0: Vec<f64>,

    // Steady / transient auxiliary buffers
    pub(crate) u_buf: Vec<f64>,
    pub(crate) q_cur: Vec<f64>,
    pub(crate) q_prev: Vec<f64>,
    pub(crate) q_prev2: Vec<f64>,
    pub(crate) q_dot_prev: Vec<f64>,
    pub(crate) x_pred: Vec<f64>,
    pub(crate) x_save: Vec<f64>,

    // Dense fallback scratch (for small systems if static LU hits a zero pivot)
    pub(crate) dense_mat: Vec<f64>,
    pub(crate) dense_ipiv: Vec<usize>,

    // Complex frequency sweep & VJP scratch
    pub(crate) c_m_slots: Vec<[f64; 2]>,
    pub(crate) c_j_slots: Vec<[f64; 2]>,
    pub(crate) c_vals: Vec<[f64; 2]>,
    pub(crate) c_inv: Vec<[f64; 2]>,
    pub(crate) c_rhs: Vec<[f64; 2]>,
    pub(crate) c_sol: Vec<[f64; 2]>,
    pub(crate) c_lam: Vec<[f64; 2]>,
    pub(crate) c_tmp: Vec<[f64; 2]>,
    pub(crate) b_mat: Vec<f64>, // n_states * n_controls
    pub(crate) c_mat: Vec<f64>, // n_obs * n_states
    pub(crate) d_mat: Vec<f64>, // n_obs * n_controls
    pub(crate) w_f: Vec<f64>,   // n_slots
    pub(crate) w_q: Vec<f64>,   // n_slots
    pub(crate) w_b: Vec<f64>,   // n_states * n_controls
    pub(crate) w_c: Vec<f64>,   // n_obs * n_states
    pub(crate) w_d: Vec<f64>,   // n_obs * n_controls
    pub(crate) g_x_star: Vec<f64>,
    pub(crate) freq_x_cache: Vec<[f64; 2]>,

    // Batch SIMD scratch (width W <= 8)
    pub(crate) b_vals: AlignedBuf,
    pub(crate) b_inv: AlignedBuf,
    pub(crate) b_rhs: AlignedBuf,
    pub(crate) b_x_perm: AlignedBuf,
    pub(crate) b_x: AlignedBuf,
    pub(crate) b_x_prev: AlignedBuf,
    pub(crate) b_x_prev2: AlignedBuf,
    pub(crate) b_q_prev: AlignedBuf,
    pub(crate) b_q_prev2: AlignedBuf,
    pub(crate) b_q_dot_prev: AlignedBuf,
    pub(crate) b_res: AlignedBuf,
    pub(crate) b_dx: AlignedBuf,
    pub(crate) b_custom_in: Vec<f64>,
    pub(crate) b_custom_out: Vec<f64>,
    pub(crate) b_custom_in_ptrs: Vec<*const f64>,
    pub(crate) b_custom_out_ptrs: Vec<*mut f64>,

    // Adaptive transient & adjoint trajectory/LU caches
    pub(crate) lin_lu_bdf1_vals: Vec<f64>,
    pub(crate) lin_lu_bdf1_inv: Vec<f64>,
    pub(crate) lin_lu_main_vals: Vec<f64>,
    pub(crate) lin_lu_main_inv: Vec<f64>,
    pub(crate) lin_lu_bdf1_valid: bool,
    pub(crate) lin_lu_main_valid: bool,
    pub(crate) lin_lu_main_alpha0: f64,

    pub(crate) adj_x_traj: Vec<f64>,
    pub(crate) adj_dts: Vec<f64>,
    pub(crate) adj_times: Vec<f64>,
    pub(crate) adj_methods: Vec<u8>,
    pub(crate) adj_cached_vals: Vec<f64>,
    pub(crate) adj_cached_inv: Vec<f64>,
    pub(crate) adj_ckpt_x: Vec<f64>,
    pub(crate) adj_ckpt_q: Vec<f64>,
    pub(crate) adj_ckpt_q_prev: Vec<f64>,
    pub(crate) adj_ckpt_q_dot: Vec<f64>,
    pub(crate) adj_ckpt_steps: Vec<usize>,
    pub(crate) adj_seg_x: Vec<f64>,
    pub(crate) adj_n_steps: usize,
    pub(crate) adj_has_linear_factors: bool,

    // Adaptive forward trajectory scratch
    pub(crate) adap_times: Vec<f64>,
    pub(crate) adap_states: Vec<f64>,
}

// SAFETY: raw pointer tables (`tpl_*_ptrs`, `b_custom_*_ptrs`) are purely
// transient scratch overwritten on every call and never dereferenced across calls.
unsafe impl Send for DaeWorkspace {}
unsafe impl Sync for DaeWorkspace {}

impl DaeWorkspace {
    /// Creates a pre-sized workspace for `model`.
    pub fn new(model: &DaeCompiledModel) -> Self {
        let n = model.n_states;
        let s = model.lu_plan.n_slots;
        let nu = model.n_controls;

        let max_tpl_in = model
            .templates
            .iter()
            .map(|t| t.n_fwd_inputs)
            .max()
            .unwrap_or(0);
        let max_tpl_out = model
            .templates
            .iter()
            .map(|t| {
                t.fwd_prog
                    .n_outputs()
                    .max(t.adj_prog.as_ref().map_or(0, |p| p.n_outputs()))
                    .max(t.hess_prog.as_ref().map_or(0, |p| p.n_outputs()))
            })
            .max()
            .unwrap_or(0);
        let max_prog_in = max_tpl_in.max(model.max_custom_inputs());
        let max_prog_out = max_tpl_out
            .max(model.custom_fwd_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.custom_adj_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.custom_hess_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.lin_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.lin_deriv_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.rhs_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.rhs_deriv_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.rhs_hess_prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(model.observables.prog.as_ref().map_or(0, |p| p.n_outputs()))
            .max(
                model
                    .observables
                    .hess_prog
                    .as_ref()
                    .map_or(0, |p| p.n_outputs()),
            );

        let max_scratch = model
            .templates
            .iter()
            .flat_map(|t| [Some(&t.fwd_prog), t.adj_prog.as_ref(), t.hess_prog.as_ref()])
            .chain([
                model.lin_prog.as_ref(),
                model.lin_deriv_prog.as_ref(),
                model.rhs_prog.as_ref(),
                model.rhs_deriv_prog.as_ref(),
                model.rhs_hess_prog.as_ref(),
                model.custom_fwd_prog.as_ref(),
                model.custom_adj_prog.as_ref(),
                model.custom_hess_prog.as_ref(),
                model.observables.prog.as_ref(),
                model.observables.hess_prog.as_ref(),
            ])
            .flatten()
            .map(|p| p.scratch_len())
            .max()
            .unwrap_or(0);

        let max_w = 8usize;
        let mut wk = Self {
            n_states: n,
            n_slots: s,

            q_val: vec![0.0; n],
            f_val: vec![0.0; n],
            b_val: vec![0.0; n],
            m_slots: vec![0.0; s],
            g_slots: vec![0.0; s],
            jq_slots: vec![0.0; s],
            jf_slots: vec![0.0; s],
            rhs: vec![0.0; n],
            x_tmp: vec![0.0; n],
            dx: vec![0.0; n],
            anchor: vec![0.0; n],
            entry_x: vec![0.0; n],
            lu_vals: vec![0.0; s],
            lu_inv: vec![0.0; n],
            lu_tmp: vec![0.0; n],

            jit_in: vec![0.0; max_prog_in.max(1)],
            jit_out: vec![0.0; max_prog_out.max(1)],
            jit_scratch: vec![0.0; max_scratch.max(1)],

            tpl_in: vec![0.0; max_tpl_in.max(1) * max_w],
            tpl_out: vec![0.0; max_tpl_out.max(1) * max_w],
            tpl_in_ptrs: vec![std::ptr::null(); max_tpl_in.max(1)],
            tpl_out_ptrs: vec![std::ptr::null_mut(); max_tpl_out.max(1)],

            lam: vec![0.0; n],
            lam_next: vec![0.0; n],
            lam_next2: vec![0.0; n],
            mu_cur: vec![0.0; n],
            eta_known: vec![0.0; n],
            eta_total: vec![0.0; n],
            adj_rhs: vec![0.0; n],
            x_bar0: vec![0.0; n],

            u_buf: vec![0.0; nu.max(1)],
            q_cur: vec![0.0; n],
            q_prev: vec![0.0; n],
            q_prev2: vec![0.0; n],
            q_dot_prev: vec![0.0; n],
            x_pred: vec![0.0; n],
            x_save: vec![0.0; n],

            dense_mat: vec![0.0; if n <= 128 { n * n } else { 0 }],
            dense_ipiv: vec![0; if n <= 128 { n } else { 0 }],

            c_m_slots: vec![[0.0, 0.0]; s],
            c_j_slots: vec![[0.0, 0.0]; s],
            c_vals: vec![[0.0, 0.0]; s],
            c_inv: vec![[0.0, 0.0]; n],
            c_rhs: vec![[0.0, 0.0]; n],
            c_sol: vec![[0.0, 0.0]; n],
            c_lam: vec![[0.0, 0.0]; n],
            c_tmp: vec![[0.0, 0.0]; n],
            b_mat: vec![0.0; n * nu],
            c_mat: vec![0.0; model.n_obs * n],
            d_mat: vec![0.0; model.n_obs * nu],
            w_f: vec![0.0; s],
            w_q: vec![0.0; s],
            w_b: vec![0.0; n * nu],
            w_c: vec![0.0; model.n_obs * n],
            w_d: vec![0.0; model.n_obs * nu],
            g_x_star: vec![0.0; n],
            freq_x_cache: Vec::new(),

            b_vals: AlignedBuf::default(),
            b_inv: AlignedBuf::default(),
            b_rhs: AlignedBuf::default(),
            b_x_perm: AlignedBuf::default(),
            b_x: AlignedBuf::default(),
            b_x_prev: AlignedBuf::default(),
            b_x_prev2: AlignedBuf::default(),
            b_q_prev: AlignedBuf::default(),
            b_q_prev2: AlignedBuf::default(),
            b_q_dot_prev: AlignedBuf::default(),
            b_res: AlignedBuf::default(),
            b_dx: AlignedBuf::default(),
            b_custom_in: vec![0.0; model.max_custom_inputs().max(1) * max_w],
            b_custom_out: vec![0.0; max_prog_out.max(1) * max_w],
            b_custom_in_ptrs: vec![std::ptr::null(); model.max_custom_inputs().max(1)],
            b_custom_out_ptrs: vec![std::ptr::null_mut(); max_prog_out.max(1)],

            lin_lu_bdf1_vals: vec![0.0; s],
            lin_lu_bdf1_inv: vec![0.0; n],
            lin_lu_main_vals: vec![0.0; s],
            lin_lu_main_inv: vec![0.0; n],
            lin_lu_bdf1_valid: false,
            lin_lu_main_valid: false,
            lin_lu_main_alpha0: 0.0,

            adj_x_traj: Vec::new(),
            adj_dts: Vec::new(),
            adj_times: Vec::new(),
            adj_methods: Vec::new(),
            adj_cached_vals: Vec::new(),
            adj_cached_inv: Vec::new(),
            adj_ckpt_x: Vec::new(),
            adj_ckpt_q: Vec::new(),
            adj_ckpt_q_prev: Vec::new(),
            adj_ckpt_q_dot: Vec::new(),
            adj_ckpt_steps: Vec::new(),
            adj_seg_x: Vec::new(),
            adj_n_steps: 0,
            adj_has_linear_factors: false,

            adap_times: Vec::new(),
            adap_states: Vec::new(),
        };
        wk.ensure_batch(max_w);
        wk
    }

    /// Ensures batch SIMD scratch has capacity for `max_w` lockstep lanes.
    pub fn ensure_batch(&mut self, max_w: usize) {
        let w = max_w.max(1);
        let n = self.n_states;
        let s = self.n_slots;
        self.b_vals.ensure(s * w);
        self.b_inv.ensure(n * w);
        self.b_rhs.ensure(n * w);
        self.b_x_perm.ensure(n * w);
        self.b_x.ensure(n * w);
        self.b_x_prev.ensure(n * w);
        self.b_x_prev2.ensure(n * w);
        self.b_q_prev.ensure(n * w);
        self.b_q_prev2.ensure(n * w);
        self.b_q_dot_prev.ensure(n * w);
        self.b_res.ensure(n * w);
        self.b_dx.ensure(n * w);
    }

    /// Preallocates frequency-sweep buffers for `n_freqs` points.
    pub fn ensure_freq_points(&mut self, n_freqs: usize) {
        let need = n_freqs * self.n_states;
        if self.freq_x_cache.len() < need {
            self.freq_x_cache.resize(need, [0.0, 0.0]);
        }
    }

    /// Preallocates transient / discrete-adjoint horizon buffers for `n_steps`.
    pub fn ensure_horizon(&mut self, n_steps: usize, cache_lu: bool) {
        let traj_len = (n_steps + 1) * self.n_states;
        if self.adj_x_traj.len() < traj_len {
            self.adj_x_traj.resize(traj_len, 0.0);
        }
        if self.adj_dts.len() < n_steps + 1 {
            self.adj_dts.resize(n_steps + 1, 0.0);
        }
        if self.adj_times.len() < n_steps + 1 {
            self.adj_times.resize(n_steps + 1, 0.0);
        }
        if self.adj_methods.len() < n_steps + 1 {
            self.adj_methods.resize(n_steps + 1, 0);
        }
        if cache_lu {
            let need_vals = (n_steps + 1) * self.n_slots;
            let need_inv = (n_steps + 1) * self.n_states;
            if self.adj_cached_vals.len() < need_vals {
                self.adj_cached_vals.resize(need_vals, 0.0);
            }
            if self.adj_cached_inv.len() < need_inv {
                self.adj_cached_inv.resize(need_inv, 0.0);
            }
        }
    }

    /// Preallocates checkpoint buffers for `BinomialCheckpoint { max_snapshots }`.
    pub fn ensure_checkpoints(&mut self, max_snapshots: usize, seg_steps: usize) {
        let ck = max_snapshots.max(2);
        let n = self.n_states;
        if self.adj_ckpt_x.len() < ck * n {
            self.adj_ckpt_x.resize(ck * n, 0.0);
        }
        if self.adj_ckpt_q.len() < ck * n {
            self.adj_ckpt_q.resize(ck * n, 0.0);
        }
        if self.adj_ckpt_q_prev.len() < ck * n {
            self.adj_ckpt_q_prev.resize(ck * n, 0.0);
        }
        if self.adj_ckpt_q_dot.len() < ck * n {
            self.adj_ckpt_q_dot.resize(ck * n, 0.0);
        }
        if self.adj_ckpt_steps.len() < ck {
            self.adj_ckpt_steps.resize(ck, 0);
        }
        let seg_need = (seg_steps + 2) * n;
        if self.adj_seg_x.len() < seg_need {
            self.adj_seg_x.resize(seg_need, 0.0);
        }
    }

    /// Preallocates adaptive-step output buffers for at most `max_steps` points.
    pub fn ensure_adaptive(&mut self, max_steps: usize) {
        let pts = max_steps + 1;
        if self.adap_times.len() < pts {
            self.adap_times.resize(pts, 0.0);
        }
        let need_x = pts * self.n_states;
        if self.adap_states.len() < need_x {
            self.adap_states.resize(need_x, 0.0);
        }
    }

    /// Returns the last adaptive trajectory `(times, flat_states)` slices.
    pub fn adaptive_trajectory(&self, n_accepted_steps: usize) -> (&[f64], &[f64]) {
        let pts = n_accepted_steps + 1;
        (
            &self.adap_times[..pts],
            &self.adap_states[..pts * self.n_states],
        )
    }
}

// ---------------------------------------------------------------------------
// Compilation pipeline
// ---------------------------------------------------------------------------

struct RawTplMeta {
    n_control_ports: usize,
    has_time: bool,
    n_fwd_inputs: usize,
    is_affine_in_x: bool,
    is_lti_jacobian: bool,
    fwd_prog: FlatProgram,
    q_outs: Vec<(usize, usize)>,
    f_outs: Vec<(usize, usize)>,
    dq_dx: Vec<TplJacEntry>,
    df_dx: Vec<TplJacEntry>,
    adj_prog: Option<FlatProgram>,
    dq_dslot: Vec<TplParamEntry>,
    df_dslot: Vec<TplParamEntry>,
    df_du: Vec<TplCtrlEntry>,
    hess_prog: Option<FlatProgram>,
    d2q_dxdx: Vec<TplHessStateEntry>,
    d2f_dxdx: Vec<TplHessStateEntry>,
    d2q_dxds: Vec<TplHessSlotEntry>,
    d2f_dxds: Vec<TplHessSlotEntry>,
    d2f_dudx: Vec<TplHessCtrlStateEntry>,
    d2f_duds: Vec<TplHessCtrlSlotEntry>,
}

struct PendingTplInst {
    tpl_idx: usize,
    state_ports: Vec<usize>,
    control_ports: Vec<usize>,
    param_bindings: Vec<ParamBinding>,
    active_slot_derivs: Vec<(usize, usize, f64)>,
    target_rows: Vec<usize>,
}

/// Compiles a [`DaeSystem`] into a [`DaeCompiledModel`].
pub(crate) fn compile_system(arena: &Arena, sys: &DaeSystem) -> Result<DaeCompiledModel, DaeError> {
    #[cfg(not(target_arch = "wasm32"))]
    let t_start = Instant::now();
    if sys.arena_uid != arena.uid() {
        return Err(DaeError::ArenaMismatch);
    }
    let n_states = sys.states.len();
    let n_rows = sys.n_rows;
    if n_states == 0 || n_rows == 0 {
        return Err(DaeError::EmptySystem);
    }
    if n_states != n_rows {
        return Err(DaeError::NonSquareSystem { n_states, n_rows });
    }
    let n = n_states;
    let n_controls = sys.controls.len();
    let n_params = sys.params.len();
    let n_obs = sys.observables.len();

    let regularizable: Vec<bool> = sys.states.iter().map(|s| s.regularizable).collect();
    let is_differential: Vec<bool> = sys
        .states
        .iter()
        .map(|s| s.kind == crate::system::StateKind::Differential)
        .collect();
    let x_syms: Vec<SymbolId> = sys.states.iter().map(|s| s.symbol).collect();
    let u_syms: Vec<SymbolId> = sys.controls.clone();
    let p_syms: Vec<SymbolId> = sys.params.clone();
    let t_sym = sys.time_sym;

    // 1. Equation-signature deduplication and template compilation
    let mut raw_cache: HashMap<RawTemplateCacheKey, usize> = HashMap::new();
    let mut sig_map: HashMap<TemplateSignature, usize> = HashMap::new();
    let mut raw_tpls: Vec<RawTplMeta> = Vec::new();
    let mut pending_insts: Vec<PendingTplInst> = Vec::with_capacity(sys.kernel_instances.len());

    for inst in &sys.kernel_instances {
        validate_instance(inst, n_states, n_controls, n_params)?;
        let words = inst.def.param_slots.len().div_ceil(64);
        let mut mask = vec![0u64; words];
        for (i, b) in inst.param_bindings.iter().enumerate() {
            if b.is_parametric() {
                mask[i / 64] |= 1u64 << (i % 64);
            }
        }
        let raw_key = RawTemplateCacheKey {
            state_ports: inst.def.state_ports.clone(),
            control_ports: inst.def.control_ports.clone(),
            param_slots: inst.def.param_slots.clone(),
            time_sym: inst.def.time_sym,
            q_exprs: inst.def.q_exprs.clone(),
            f_exprs: inst.def.f_exprs.clone(),
            active_slot_mask: mask,
        };
        let tpl_idx = if let Some(&idx) = raw_cache.get(&raw_key) {
            idx
        } else {
            let sig = canonicalize_signature(arena, inst);
            let idx = if let Some(&idx) = sig_map.get(&sig) {
                idx
            } else {
                let idx = raw_tpls.len();
                let meta = compile_template(arena, &sig)?;
                raw_tpls.push(meta);
                sig_map.insert(sig, idx);
                idx
            };
            raw_cache.insert(raw_key, idx);
            idx
        };

        let mut active_slot_derivs = Vec::new();
        for (slot_idx, &b) in inst.param_bindings.iter().enumerate() {
            if let Some((g_param, scale)) = b.param_deriv() {
                active_slot_derivs.push((slot_idx, g_param as usize, scale));
            }
        }
        pending_insts.push(PendingTplInst {
            tpl_idx,
            state_ports: inst.state_ports.iter().map(|s| s.0).collect(),
            control_ports: inst.control_ports.iter().map(|c| c.0).collect(),
            param_bindings: inst.param_bindings.clone(),
            active_slot_derivs,
            target_rows: inst.target_rows.clone(),
        });
    }

    // 2. Compile linear skeleton expressions (if any use LinearCoeff::Expr)
    let mut lin_exprs: Vec<ExprId> = Vec::new();
    let mut lin_deriv_exprs: Vec<ExprId> = Vec::new();
    let mut lin_deriv_map: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut is_lti_jacobian = raw_tpls.iter().all(|t| t.is_lti_jacobian);

    let mut classify_lin =
        |coeff: LinearCoeff| -> Result<(CompiledLinCoeff, Vec<(usize, usize)>), DaeError> {
            match coeff {
                LinearCoeff::Const(v) => Ok((CompiledLinCoeff::Const(v), Vec::new())),
                LinearCoeff::Param(pid) => {
                    if pid.0 >= n_params {
                        return Err(DaeError::InvalidIndex("ParamId out of bounds"));
                    }
                    Ok((CompiledLinCoeff::Param(pid.0), Vec::new()))
                }
                LinearCoeff::AffineParam {
                    param,
                    scale,
                    offset,
                } => {
                    if param.0 >= n_params {
                        return Err(DaeError::InvalidIndex("ParamId out of bounds"));
                    }
                    Ok((
                        CompiledLinCoeff::Affine {
                            param: param.0,
                            scale,
                            offset,
                        },
                        Vec::new(),
                    ))
                }
                LinearCoeff::Expr(e) => {
                    let simp = simplify_fast(arena, e);
                    if depends_on(arena, simp, t_sym)
                        || u_syms.iter().any(|&u| depends_on(arena, simp, u))
                    {
                        is_lti_jacobian = false;
                    }
                    let out_idx = lin_exprs.len();
                    lin_exprs.push(simp);
                    let mut p_derivs = Vec::new();
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let dp = simplify_fast(arena, diff(arena, simp, ps));
                        if dp != ExprId::ZERO {
                            let d_idx = lin_deriv_exprs.len();
                            lin_deriv_exprs.push(dp);
                            p_derivs.push((pi, d_idx));
                        }
                    }
                    lin_deriv_map.push(p_derivs.clone());
                    Ok((CompiledLinCoeff::ProgOut(out_idx), p_derivs))
                }
            }
        };

    let mut raw_m = Vec::with_capacity(sys.linear_m.len());
    for entry in &sys.linear_m {
        if entry.row >= n || entry.col.0 >= n {
            return Err(DaeError::InvalidIndex("M_lin row/col out of bounds"));
        }
        let (kind, param_derivs) = classify_lin(entry.coeff)?;
        raw_m.push((entry.row, entry.col.0, kind, param_derivs));
    }
    let mut raw_g = Vec::with_capacity(sys.linear_g.len());
    for entry in &sys.linear_g {
        if entry.row >= n || entry.col.0 >= n {
            return Err(DaeError::InvalidIndex("G_lin row/col out of bounds"));
        }
        let (kind, param_derivs) = classify_lin(entry.coeff)?;
        raw_g.push((entry.row, entry.col.0, kind, param_derivs));
    }

    let mut lin_in_syms = Vec::with_capacity(n_controls + n_params + 1);
    lin_in_syms.extend_from_slice(&u_syms);
    lin_in_syms.extend_from_slice(&p_syms);
    lin_in_syms.push(t_sym);
    let lin_prog = if lin_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &lin_exprs,
            &lin_in_syms,
            &[],
        )?)
    };
    let lin_deriv_prog = if lin_deriv_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &lin_deriv_exprs,
            &lin_in_syms,
            &[],
        )?)
    };

    // RHS b_lin expressions
    let mut rhs_exprs: Vec<ExprId> = Vec::new();
    let mut rhs_deriv_exprs: Vec<ExprId> = Vec::new();
    let mut rhs_hess_exprs: Vec<ExprId> = Vec::new();
    let mut d2b_dudp: Vec<CustomHessCtrlParamEntry> = Vec::new();
    let mut b_lin: Vec<CompiledRhsEntry> = Vec::with_capacity(sys.linear_b.len());

    for entry in &sys.linear_b {
        if entry.row >= n {
            return Err(DaeError::InvalidIndex("b_lin row out of bounds"));
        }
        match entry.coeff {
            LinearCoeff::Const(v) => b_lin.push(CompiledRhsEntry {
                row: entry.row,
                kind: CompiledLinCoeff::Const(v),
                param_derivs: Vec::new(),
                ctrl_derivs: Vec::new(),
            }),
            LinearCoeff::Param(pid) => {
                if pid.0 >= n_params {
                    return Err(DaeError::InvalidIndex("ParamId out of bounds"));
                }
                b_lin.push(CompiledRhsEntry {
                    row: entry.row,
                    kind: CompiledLinCoeff::Param(pid.0),
                    param_derivs: Vec::new(),
                    ctrl_derivs: Vec::new(),
                });
            }
            LinearCoeff::AffineParam {
                param,
                scale,
                offset,
            } => {
                if param.0 >= n_params {
                    return Err(DaeError::InvalidIndex("ParamId out of bounds"));
                }
                b_lin.push(CompiledRhsEntry {
                    row: entry.row,
                    kind: CompiledLinCoeff::Affine {
                        param: param.0,
                        scale,
                        offset,
                    },
                    param_derivs: Vec::new(),
                    ctrl_derivs: Vec::new(),
                });
            }
            LinearCoeff::Expr(e) => {
                let simp = simplify_fast(arena, e);
                let out_idx = rhs_exprs.len();
                rhs_exprs.push(simp);
                let mut p_derivs = Vec::new();
                for (pi, &ps) in p_syms.iter().enumerate() {
                    let dp = simplify_fast(arena, diff(arena, simp, ps));
                    if dp != ExprId::ZERO {
                        let d_idx = rhs_deriv_exprs.len();
                        rhs_deriv_exprs.push(dp);
                        p_derivs.push((pi, d_idx));
                    }
                }
                let mut c_derivs = Vec::new();
                for (ci, &us) in u_syms.iter().enumerate() {
                    let du = simplify_fast(arena, diff(arena, simp, us));
                    if du != ExprId::ZERO {
                        let d_idx = rhs_deriv_exprs.len();
                        rhs_deriv_exprs.push(du);
                        c_derivs.push((ci, d_idx));
                        for (pi, &ps) in p_syms.iter().enumerate() {
                            let d2 = simplify_fast(arena, diff(arena, du, ps));
                            if d2 != ExprId::ZERO {
                                let h_idx = rhs_hess_exprs.len();
                                rhs_hess_exprs.push(d2);
                                d2b_dudp.push(CustomHessCtrlParamEntry {
                                    row: entry.row,
                                    ctrl: ci,
                                    param: pi,
                                    out_idx: h_idx,
                                });
                            }
                        }
                    }
                }
                b_lin.push(CompiledRhsEntry {
                    row: entry.row,
                    kind: CompiledLinCoeff::ProgOut(out_idx),
                    param_derivs: p_derivs,
                    ctrl_derivs: c_derivs,
                });
            }
        }
    }

    let rhs_prog = if rhs_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &rhs_exprs,
            &lin_in_syms,
            &[],
        )?)
    };
    let rhs_deriv_prog = if rhs_deriv_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &rhs_deriv_exprs,
            &lin_in_syms,
            &[],
        )?)
    };
    let rhs_hess_prog = if rhs_hess_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &rhs_hess_exprs,
            &lin_in_syms,
            &[],
        )?)
    };

    // 3. Compile custom (non-templated) nonlinear terms q_nl, f_nl
    let mut custom_in_syms = Vec::with_capacity(n_states + n_controls + n_params + 1);
    custom_in_syms.extend_from_slice(&x_syms);
    custom_in_syms.extend_from_slice(&u_syms);
    custom_in_syms.extend_from_slice(&p_syms);
    custom_in_syms.push(t_sym);

    let mut custom_fwd_exprs: Vec<ExprId> = Vec::new();
    let mut custom_q_outs: Vec<(usize, usize)> = Vec::new();
    let mut custom_f_outs: Vec<(usize, usize)> = Vec::new();
    let mut raw_custom_jq: Vec<(usize, usize, usize)> = Vec::new();
    let mut raw_custom_jf: Vec<(usize, usize, usize)> = Vec::new();

    let mut custom_adj_exprs: Vec<ExprId> = Vec::new();
    let mut custom_dq_dp: Vec<CustomParamEntry> = Vec::new();
    let mut custom_df_dp: Vec<CustomParamEntry> = Vec::new();
    let mut custom_df_du: Vec<CustomCtrlEntry> = Vec::new();

    let mut custom_hess_exprs: Vec<ExprId> = Vec::new();
    let mut custom_d2q_dxdx: Vec<CustomHessStateEntry> = Vec::new();
    let mut custom_d2f_dxdx: Vec<CustomHessStateEntry> = Vec::new();
    let mut custom_d2q_dxdp: Vec<CustomHessParamEntry> = Vec::new();
    let mut custom_d2f_dxdp: Vec<CustomHessParamEntry> = Vec::new();
    let mut custom_d2f_dudx: Vec<CustomHessCtrlStateEntry> = Vec::new();
    let mut custom_d2f_dudp: Vec<CustomHessCtrlParamEntry> = Vec::new();

    let mut is_linear_in_x = raw_tpls.iter().all(|t| t.is_affine_in_x);
    let mut lti_rhs_uses_nl = raw_tpls
        .iter()
        .any(|t| !t.f_outs.is_empty() && (t.n_control_ports > 0 || t.has_time));

    for r in 0..n {
        let q_r = simplify_fast(arena, sys.q_nl[r]);
        if q_r != ExprId::ZERO {
            let q_out = custom_fwd_exprs.len();
            custom_fwd_exprs.push(q_r);
            custom_q_outs.push((r, q_out));

            for (j, &xj) in x_syms.iter().enumerate() {
                let dqj = simplify_fast(arena, diff(arena, q_r, xj));
                if dqj != ExprId::ZERO {
                    if x_syms.iter().any(|&xs| depends_on(arena, dqj, xs)) {
                        is_linear_in_x = false;
                        is_lti_jacobian = false;
                    }
                    if depends_on(arena, dqj, t_sym)
                        || u_syms.iter().any(|&us| depends_on(arena, dqj, us))
                    {
                        is_lti_jacobian = false;
                    }
                    let j_out = custom_fwd_exprs.len();
                    custom_fwd_exprs.push(dqj);
                    raw_custom_jq.push((r, j, j_out));

                    for (l, &xl) in x_syms.iter().enumerate().skip(j) {
                        let d2 = simplify_fast(arena, diff(arena, dqj, xl));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2q_dxdx.push(CustomHessStateEntry {
                                row: r,
                                col_j: j,
                                col_l: l,
                                out_idx: h_out,
                            });
                        }
                    }
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, dqj, ps));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2q_dxdp.push(CustomHessParamEntry {
                                row: r,
                                col_j: j,
                                param: pi,
                                out_idx: h_out,
                            });
                        }
                    }
                }
            }
            for (pi, &ps) in p_syms.iter().enumerate() {
                let dqp = simplify_fast(arena, diff(arena, q_r, ps));
                if dqp != ExprId::ZERO {
                    let a_out = custom_adj_exprs.len();
                    custom_adj_exprs.push(dqp);
                    custom_dq_dp.push(CustomParamEntry {
                        row: r,
                        param: pi,
                        out_idx: a_out,
                    });
                }
            }
        }

        let f_r = simplify_fast(arena, sys.f_nl[r]);
        if f_r != ExprId::ZERO {
            if depends_on(arena, f_r, t_sym) || u_syms.iter().any(|&us| depends_on(arena, f_r, us))
            {
                lti_rhs_uses_nl = true;
            }
            let f_out = custom_fwd_exprs.len();
            custom_fwd_exprs.push(f_r);
            custom_f_outs.push((r, f_out));

            for (j, &xj) in x_syms.iter().enumerate() {
                let dfj = simplify_fast(arena, diff(arena, f_r, xj));
                if dfj != ExprId::ZERO {
                    if x_syms.iter().any(|&xs| depends_on(arena, dfj, xs)) {
                        is_linear_in_x = false;
                        is_lti_jacobian = false;
                    }
                    if depends_on(arena, dfj, t_sym)
                        || u_syms.iter().any(|&us| depends_on(arena, dfj, us))
                    {
                        is_lti_jacobian = false;
                    }
                    let j_out = custom_fwd_exprs.len();
                    custom_fwd_exprs.push(dfj);
                    raw_custom_jf.push((r, j, j_out));

                    for (l, &xl) in x_syms.iter().enumerate().skip(j) {
                        let d2 = simplify_fast(arena, diff(arena, dfj, xl));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2f_dxdx.push(CustomHessStateEntry {
                                row: r,
                                col_j: j,
                                col_l: l,
                                out_idx: h_out,
                            });
                        }
                    }
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, dfj, ps));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2f_dxdp.push(CustomHessParamEntry {
                                row: r,
                                col_j: j,
                                param: pi,
                                out_idx: h_out,
                            });
                        }
                    }
                }
            }
            for (pi, &ps) in p_syms.iter().enumerate() {
                let dfp = simplify_fast(arena, diff(arena, f_r, ps));
                if dfp != ExprId::ZERO {
                    let a_out = custom_adj_exprs.len();
                    custom_adj_exprs.push(dfp);
                    custom_df_dp.push(CustomParamEntry {
                        row: r,
                        param: pi,
                        out_idx: a_out,
                    });
                }
            }
            for (ci, &us) in u_syms.iter().enumerate() {
                let dfu = simplify_fast(arena, diff(arena, f_r, us));
                if dfu != ExprId::ZERO {
                    let a_out = custom_adj_exprs.len();
                    custom_adj_exprs.push(dfu);
                    custom_df_du.push(CustomCtrlEntry {
                        row: r,
                        ctrl: ci,
                        out_idx: a_out,
                    });

                    for (l, &xl) in x_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, dfu, xl));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2f_dudx.push(CustomHessCtrlStateEntry {
                                row: r,
                                ctrl: ci,
                                col_l: l,
                                out_idx: h_out,
                            });
                        }
                    }
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, dfu, ps));
                        if d2 != ExprId::ZERO {
                            let h_out = custom_hess_exprs.len();
                            custom_hess_exprs.push(d2);
                            custom_d2f_dudp.push(CustomHessCtrlParamEntry {
                                row: r,
                                ctrl: ci,
                                param: pi,
                                out_idx: h_out,
                            });
                        }
                    }
                }
            }
        }
    }

    let custom_fwd_prog = if custom_fwd_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &custom_fwd_exprs,
            &custom_in_syms,
            &[],
        )?)
    };
    let custom_adj_prog = if custom_adj_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &custom_adj_exprs,
            &custom_in_syms,
            &[],
        )?)
    };
    let custom_hess_prog = if custom_hess_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &custom_hess_exprs,
            &custom_in_syms,
            &[],
        )?)
    };

    // 4. Compile observables g(x, u, p, t)
    let mut obs_exprs = Vec::new();
    let mut g_outs = Vec::new();
    let mut dg_dx = Vec::new();
    let mut dg_du = Vec::new();
    let mut obs_hess_exprs = Vec::new();
    let mut d2g_dxdx = Vec::new();
    let mut d2g_dxdp = Vec::new();
    let mut d2g_dudx = Vec::new();
    let mut d2g_dudp = Vec::new();

    for (oi, &expr) in sys.observables.iter().enumerate() {
        let simp = simplify_fast(arena, expr);
        if simp != ExprId::ZERO {
            let out_idx = obs_exprs.len();
            obs_exprs.push(simp);
            g_outs.push((oi, out_idx));

            for (j, &xj) in x_syms.iter().enumerate() {
                let d = simplify_fast(arena, diff(arena, simp, xj));
                if d != ExprId::ZERO {
                    let k = obs_exprs.len();
                    obs_exprs.push(d);
                    dg_dx.push((oi, j, k));
                    for (l, &xl) in x_syms.iter().enumerate().skip(j) {
                        let d2 = simplify_fast(arena, diff(arena, d, xl));
                        if d2 != ExprId::ZERO {
                            let hk = obs_hess_exprs.len();
                            obs_hess_exprs.push(d2);
                            d2g_dxdx.push((oi, j, l, hk));
                        }
                    }
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, d, ps));
                        if d2 != ExprId::ZERO {
                            let hk = obs_hess_exprs.len();
                            obs_hess_exprs.push(d2);
                            d2g_dxdp.push((oi, j, pi, hk));
                        }
                    }
                }
            }
            for (ci, &us) in u_syms.iter().enumerate() {
                let d = simplify_fast(arena, diff(arena, simp, us));
                if d != ExprId::ZERO {
                    let k = obs_exprs.len();
                    obs_exprs.push(d);
                    dg_du.push((oi, ci, k));
                    for (l, &xl) in x_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, d, xl));
                        if d2 != ExprId::ZERO {
                            let hk = obs_hess_exprs.len();
                            obs_hess_exprs.push(d2);
                            d2g_dudx.push((oi, ci, l, hk));
                        }
                    }
                    for (pi, &ps) in p_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, d, ps));
                        if d2 != ExprId::ZERO {
                            let hk = obs_hess_exprs.len();
                            obs_hess_exprs.push(d2);
                            d2g_dudp.push((oi, ci, pi, hk));
                        }
                    }
                }
            }
            for (pi, &ps) in p_syms.iter().enumerate() {
                let _ = (pi, ps);
            }
        }
    }
    let obs_prog = if obs_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &obs_exprs,
            &custom_in_syms,
            &[],
        )?)
    };
    let obs_hess_prog = if obs_hess_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &obs_hess_exprs,
            &custom_in_syms,
            &[],
        )?)
    };
    let observables = CompiledObservables {
        prog: obs_prog,
        g_outs,
        dg_dx,
        dg_du,
        hess_prog: obs_hess_prog,
        d2g_dxdx,
        d2g_dxdp,
        d2g_dudx,
        d2g_dudp,
    };

    // 5. Build union sparsity pattern and safe-pivot pattern
    let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut safe: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

    for &(r, c, _, _) in &raw_m {
        pattern[r].insert(c);
        safe[r].insert(c);
    }
    for &(r, c, _, _) in &raw_g {
        pattern[r].insert(c);
        safe[r].insert(c);
    }
    for &(r, c, _) in &raw_custom_jq {
        pattern[r].insert(c);
    }
    for &(r, c, _) in &raw_custom_jf {
        pattern[r].insert(c);
    }
    for inst in &pending_insts {
        let tpl = &raw_tpls[inst.tpl_idx];
        for e in &tpl.dq_dx {
            pattern[inst.target_rows[e.local_row]].insert(inst.state_ports[e.local_col]);
        }
        for e in &tpl.df_dx {
            pattern[inst.target_rows[e.local_row]].insert(inst.state_ports[e.local_col]);
        }
    }
    // Regularizable differential states always reserve diagonal slots for PTC
    for (i, &reg) in regularizable.iter().enumerate() {
        if reg {
            pattern[i].insert(i);
            safe[i].insert(i);
        }
    }
    // All existing diagonals in `pattern` (including algebraic constraint
    // diagonals such as Baumgarte lambda) are eligible safe pivots.
    for i in 0..n {
        if pattern[i].contains(&i) {
            safe[i].insert(i);
        }
    }

    let ordering =
        safe_pivot_order(&pattern, n, &safe).unwrap_or_else(|| markowitz_order(&pattern, n));
    let lu_plan = compile_with_ordering(&pattern, &ordering)
        .or_else(|| {
            let mk = markowitz_order(&pattern, n);
            compile_with_ordering(&pattern, &mk)
        })
        .ok_or(DaeError::StructurallySingular)?;

    let (u_off, u_col, u_slot) = lu_plan.build_u_csr();
    let (l_off, l_op) = lu_plan.build_l_groups();
    let mut slot_map: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(lu_plan.input_map.len());
    for &(r, c, slot) in &lu_plan.input_map {
        slot_map.insert((r, c), slot);
    }

    let mut reg_diag_slots = Vec::new();
    for (i, &reg) in regularizable.iter().enumerate() {
        if reg {
            if let Some(&slot) = slot_map.get(&(i, i)) {
                reg_diag_slots.push((i, slot));
            }
        }
    }

    // 6. Map all linear and Jacobian entries to `SparseLuPlan` slots
    let mut m_nz_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let m_lin: Vec<CompiledLinEntry> = raw_m
        .into_iter()
        .map(|(row, col, kind, param_derivs)| {
            m_nz_set.insert((row, col));
            CompiledLinEntry {
                row,
                col,
                slot: slot_map[&(row, col)],
                kind,
                param_derivs,
            }
        })
        .collect();
    let m_lin_nz: Vec<(usize, usize, usize)> = m_nz_set
        .into_iter()
        .map(|(r, c)| (r, c, slot_map[&(r, c)]))
        .collect();

    let mut g_nz_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let g_lin: Vec<CompiledLinEntry> = raw_g
        .into_iter()
        .map(|(row, col, kind, param_derivs)| {
            g_nz_set.insert((row, col));
            CompiledLinEntry {
                row,
                col,
                slot: slot_map[&(row, col)],
                kind,
                param_derivs,
            }
        })
        .collect();
    let g_lin_nz: Vec<(usize, usize, usize)> = g_nz_set
        .into_iter()
        .map(|(r, c)| (r, c, slot_map[&(r, c)]))
        .collect();

    let mut jq_nz_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let custom_jq: Vec<CustomJacEntry> = raw_custom_jq
        .into_iter()
        .map(|(row, col, out_idx)| {
            jq_nz_set.insert((row, col));
            CustomJacEntry {
                slot: slot_map[&(row, col)],
                out_idx,
            }
        })
        .collect();
    let mut jf_nz_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let custom_jf = raw_custom_jf
        .into_iter()
        .map(|(row, col, out_idx)| {
            jf_nz_set.insert((row, col));
            CustomJacEntry {
                slot: slot_map[&(row, col)],
                out_idx,
            }
        })
        .collect();

    let mut templates: Vec<CompiledTemplate> = raw_tpls
        .into_iter()
        .map(|m| CompiledTemplate {
            has_time: m.has_time,
            n_fwd_inputs: m.n_fwd_inputs,
            fwd_prog: m.fwd_prog,
            q_outs: m.q_outs,
            f_outs: m.f_outs,
            dq_dx: m.dq_dx,
            df_dx: m.df_dx,
            adj_prog: m.adj_prog,
            dq_dslot: m.dq_dslot,
            df_dslot: m.df_dslot,
            df_du: m.df_du,
            hess_prog: m.hess_prog,
            d2q_dxdx: m.d2q_dxdx,
            d2f_dxdx: m.d2f_dxdx,
            d2q_dxds: m.d2q_dxds,
            d2f_dxds: m.d2f_dxds,
            d2f_dudx: m.d2f_dudx,
            d2f_duds: m.d2f_duds,
            instances: Vec::new(),
        })
        .collect();

    for inst in pending_insts {
        let tpl_idx = inst.tpl_idx;
        let tpl = &templates[tpl_idx];
        let jq_slots: Vec<usize> = tpl
            .dq_dx
            .iter()
            .map(|e| {
                let r = inst.target_rows[e.local_row];
                let c = inst.state_ports[e.local_col];
                jq_nz_set.insert((r, c));
                slot_map[&(r, c)]
            })
            .collect();
        let jf_slots = tpl
            .df_dx
            .iter()
            .map(|e| {
                let r = inst.target_rows[e.local_row];
                let c = inst.state_ports[e.local_col];
                jf_nz_set.insert((r, c));
                slot_map[&(r, c)]
            })
            .collect();
        templates[tpl_idx].instances.push(CompiledTemplateInstance {
            state_ports: inst.state_ports,
            control_ports: inst.control_ports,
            param_bindings: inst.param_bindings,
            active_slot_derivs: inst.active_slot_derivs,
            target_rows: inst.target_rows,
            jq_slots,
            jf_slots,
        });
    }
    let jq_nz: Vec<(usize, usize, usize)> = jq_nz_set
        .into_iter()
        .map(|(r, c)| (r, c, slot_map[&(r, c)]))
        .collect();
    let jf_nz: Vec<(usize, usize, usize)> = jf_nz_set
        .into_iter()
        .map(|(r, c)| (r, c, slot_map[&(r, c)]))
        .collect();

    let mut has_q = vec![false; n];
    for e in &m_lin {
        has_q[e.row] = true;
    }
    for &(r, _) in &custom_q_outs {
        has_q[r] = true;
    }
    for tpl in &templates {
        for inst in &tpl.instances {
            for &(lr, _) in &tpl.q_outs {
                has_q[inst.target_rows[lr]] = true;
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let compile_time_secs = t_start.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")]
    let compile_time_secs = 0.0;

    Ok(DaeCompiledModel {
        n_states,
        n_controls,
        n_params,
        n_obs,
        regularizable,
        is_differential,
        has_q,
        lu_plan,
        u_off,
        u_col,
        u_slot,
        l_off,
        l_op,
        slot_map,
        reg_diag_slots,
        m_lin,
        g_lin,
        m_lin_nz,
        g_lin_nz,
        jq_nz,
        jf_nz,
        b_lin,
        lin_prog,
        lin_deriv_prog,
        rhs_prog,
        rhs_deriv_prog,
        rhs_hess_prog,
        d2b_dudp,
        custom_fwd_prog,
        custom_q_outs,
        custom_f_outs,
        custom_jq,
        custom_jf,
        custom_adj_prog,
        custom_dq_dp,
        custom_df_dp,
        custom_df_du,
        custom_hess_prog,
        custom_d2q_dxdx,
        custom_d2f_dxdx,
        custom_d2q_dxdp,
        custom_d2f_dxdp,
        custom_d2f_dudx,
        custom_d2f_dudp,
        templates,
        observables,
        is_linear_in_x,
        is_lti_jacobian,
        lti_rhs_uses_nl,
        compile_time_secs,
    })
}

fn validate_instance(
    inst: &KernelInstance,
    n_states: usize,
    n_controls: usize,
    n_params: usize,
) -> Result<(), DaeError> {
    let def = &inst.def;
    if def.q_exprs.len() != def.f_exprs.len() || def.q_exprs.len() != inst.target_rows.len() {
        return Err(DaeError::InvalidTemplate(
            "q_exprs, f_exprs, and target_rows lengths must match",
        ));
    }
    if def.state_ports.len() != inst.state_ports.len()
        || def.control_ports.len() != inst.control_ports.len()
        || def.param_slots.len() != inst.param_bindings.len()
    {
        return Err(DaeError::InvalidTemplate(
            "instance port/binding counts must match KernelTemplateDef",
        ));
    }
    if inst.state_ports.iter().any(|s| s.0 >= n_states)
        || inst.control_ports.iter().any(|c| c.0 >= n_controls)
        || inst.target_rows.iter().any(|&r| r >= n_states)
    {
        return Err(DaeError::InvalidIndex("template port/row out of bounds"));
    }
    for b in &inst.param_bindings {
        if let Some((p, _)) = b.param_deriv() {
            if (p as usize) >= n_params {
                return Err(DaeError::InvalidIndex(
                    "template ParamBinding out of bounds",
                ));
            }
        }
    }
    Ok(())
}

fn canonicalize_signature(arena: &Arena, inst: &KernelInstance) -> TemplateSignature {
    let def = &inst.def;
    let n_sp = def.state_ports.len();
    let n_cp = def.control_ports.len();
    let n_ps = def.param_slots.len();

    let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(n_sp + n_cp + n_ps + 1);
    for (i, &sym) in def.state_ports.iter().enumerate() {
        let cs = arena.symbol(&format!("__zym_dae_x_{i}"));
        pairs.push((sym, arena.intern_sym(RegionKind::Base, cs)));
    }
    for (i, &sym) in def.control_ports.iter().enumerate() {
        let cs = arena.symbol(&format!("__zym_dae_u_{i}"));
        pairs.push((sym, arena.intern_sym(RegionKind::Base, cs)));
    }
    for (i, &sym) in def.param_slots.iter().enumerate() {
        let cs = arena.symbol(&format!("__zym_dae_s_{i}"));
        pairs.push((sym, arena.intern_sym(RegionKind::Base, cs)));
    }
    if let Some(ts) = def.time_sym {
        let ct = arena.symbol("__zym_dae_t");
        pairs.push((ts, arena.intern_sym(RegionKind::Base, ct)));
    }

    let canonical_q: Vec<ExprId> = def
        .q_exprs
        .iter()
        .map(|&e| simplify_fast(arena, subs(arena, e, &pairs)))
        .collect();
    let canonical_f: Vec<ExprId> = def
        .f_exprs
        .iter()
        .map(|&e| simplify_fast(arena, subs(arena, e, &pairs)))
        .collect();

    let words = n_ps.div_ceil(64);
    let mut active_slot_mask = vec![0u64; words];
    for (i, b) in inst.param_bindings.iter().enumerate() {
        if b.is_parametric() {
            active_slot_mask[i / 64] |= 1u64 << (i % 64);
        }
    }

    TemplateSignature {
        n_state_ports: n_sp,
        n_control_ports: n_cp,
        n_param_slots: n_ps,
        has_time: def.time_sym.is_some(),
        canonical_q,
        canonical_f,
        active_slot_mask,
    }
}

fn is_slot_active(mask: &[u64], slot: usize) -> bool {
    let w = slot / 64;
    w < mask.len() && (mask[w] & (1u64 << (slot % 64))) != 0
}

fn compile_template(arena: &Arena, sig: &TemplateSignature) -> Result<RawTplMeta, DaeError> {
    let n_sp = sig.n_state_ports;
    let n_cp = sig.n_control_ports;
    let n_ps = sig.n_param_slots;
    let n_local_rows = sig.canonical_q.len();

    let x_syms: Vec<SymbolId> = (0..n_sp)
        .map(|i| arena.symbol(&format!("__zym_dae_x_{i}")))
        .collect();
    let u_syms: Vec<SymbolId> = (0..n_cp)
        .map(|i| arena.symbol(&format!("__zym_dae_u_{i}")))
        .collect();
    let s_syms: Vec<SymbolId> = (0..n_ps)
        .map(|i| arena.symbol(&format!("__zym_dae_s_{i}")))
        .collect();
    let t_sym = arena.symbol("__zym_dae_t");

    let mut input_syms = Vec::with_capacity(n_sp + n_cp + n_ps + usize::from(sig.has_time));
    input_syms.extend_from_slice(&x_syms);
    input_syms.extend_from_slice(&u_syms);
    input_syms.extend_from_slice(&s_syms);
    if sig.has_time {
        input_syms.push(t_sym);
    }

    let mut fwd_exprs: Vec<ExprId> = Vec::new();
    let mut q_outs = Vec::new();
    let mut f_outs = Vec::new();
    let mut dq_dx = Vec::new();
    let mut df_dx = Vec::new();

    let mut adj_exprs: Vec<ExprId> = Vec::new();
    let mut dq_dslot = Vec::new();
    let mut df_dslot = Vec::new();
    let mut df_du = Vec::new();

    let mut hess_exprs: Vec<ExprId> = Vec::new();
    let mut d2q_dxdx = Vec::new();
    let mut d2f_dxdx = Vec::new();
    let mut d2q_dxds = Vec::new();
    let mut d2f_dxds = Vec::new();
    let mut d2f_dudx = Vec::new();
    let mut d2f_duds = Vec::new();

    let mut is_affine_in_x = true;
    let mut is_lti_jacobian = true;

    for r in 0..n_local_rows {
        let qr = sig.canonical_q[r];
        if qr != ExprId::ZERO {
            let q_idx = fwd_exprs.len();
            fwd_exprs.push(qr);
            q_outs.push((r, q_idx));

            for (j, &xj) in x_syms.iter().enumerate() {
                let dqj = simplify_fast(arena, diff(arena, qr, xj));
                if dqj != ExprId::ZERO {
                    if x_syms.iter().any(|&xs| depends_on(arena, dqj, xs)) {
                        is_affine_in_x = false;
                        is_lti_jacobian = false;
                    }
                    if (sig.has_time && depends_on(arena, dqj, t_sym))
                        || u_syms.iter().any(|&us| depends_on(arena, dqj, us))
                    {
                        is_lti_jacobian = false;
                    }
                    let j_idx = fwd_exprs.len();
                    fwd_exprs.push(dqj);
                    dq_dx.push(TplJacEntry {
                        local_row: r,
                        local_col: j,
                        out_idx: j_idx,
                    });

                    for (l, &xl) in x_syms.iter().enumerate().skip(j) {
                        let d2 = simplify_fast(arena, diff(arena, dqj, xl));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2q_dxdx.push(TplHessStateEntry {
                                local_row: r,
                                col_j: j,
                                col_l: l,
                                out_idx: h_idx,
                            });
                        }
                    }
                    for (si, &ss) in s_syms.iter().enumerate() {
                        if !is_slot_active(&sig.active_slot_mask, si) {
                            continue;
                        }
                        let d2 = simplify_fast(arena, diff(arena, dqj, ss));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2q_dxds.push(TplHessSlotEntry {
                                local_row: r,
                                col_j: j,
                                slot_idx: si,
                                out_idx: h_idx,
                            });
                        }
                    }
                }
            }

            for (si, &ss) in s_syms.iter().enumerate() {
                if !is_slot_active(&sig.active_slot_mask, si) {
                    continue;
                }
                let dqs = simplify_fast(arena, diff(arena, qr, ss));
                if dqs != ExprId::ZERO {
                    let a_idx = adj_exprs.len();
                    adj_exprs.push(dqs);
                    dq_dslot.push(TplParamEntry {
                        local_row: r,
                        slot_idx: si,
                        out_idx: a_idx,
                    });
                }
            }
        }

        let fr = sig.canonical_f[r];
        if fr != ExprId::ZERO {
            let f_idx = fwd_exprs.len();
            fwd_exprs.push(fr);
            f_outs.push((r, f_idx));

            for (j, &xj) in x_syms.iter().enumerate() {
                let dfj = simplify_fast(arena, diff(arena, fr, xj));
                if dfj != ExprId::ZERO {
                    if x_syms.iter().any(|&xs| depends_on(arena, dfj, xs)) {
                        is_affine_in_x = false;
                        is_lti_jacobian = false;
                    }
                    if (sig.has_time && depends_on(arena, dfj, t_sym))
                        || u_syms.iter().any(|&us| depends_on(arena, dfj, us))
                    {
                        is_lti_jacobian = false;
                    }
                    let j_idx = fwd_exprs.len();
                    fwd_exprs.push(dfj);
                    df_dx.push(TplJacEntry {
                        local_row: r,
                        local_col: j,
                        out_idx: j_idx,
                    });

                    for (l, &xl) in x_syms.iter().enumerate().skip(j) {
                        let d2 = simplify_fast(arena, diff(arena, dfj, xl));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2f_dxdx.push(TplHessStateEntry {
                                local_row: r,
                                col_j: j,
                                col_l: l,
                                out_idx: h_idx,
                            });
                        }
                    }
                    for (si, &ss) in s_syms.iter().enumerate() {
                        if !is_slot_active(&sig.active_slot_mask, si) {
                            continue;
                        }
                        let d2 = simplify_fast(arena, diff(arena, dfj, ss));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2f_dxds.push(TplHessSlotEntry {
                                local_row: r,
                                col_j: j,
                                slot_idx: si,
                                out_idx: h_idx,
                            });
                        }
                    }
                }
            }

            for (si, &ss) in s_syms.iter().enumerate() {
                if !is_slot_active(&sig.active_slot_mask, si) {
                    continue;
                }
                let dfs = simplify_fast(arena, diff(arena, fr, ss));
                if dfs != ExprId::ZERO {
                    let a_idx = adj_exprs.len();
                    adj_exprs.push(dfs);
                    df_dslot.push(TplParamEntry {
                        local_row: r,
                        slot_idx: si,
                        out_idx: a_idx,
                    });
                }
            }

            for (ci, &us) in u_syms.iter().enumerate() {
                let dfu = simplify_fast(arena, diff(arena, fr, us));
                if dfu != ExprId::ZERO {
                    let a_idx = adj_exprs.len();
                    adj_exprs.push(dfu);
                    df_du.push(TplCtrlEntry {
                        local_row: r,
                        local_ctrl: ci,
                        out_idx: a_idx,
                    });

                    for (l, &xl) in x_syms.iter().enumerate() {
                        let d2 = simplify_fast(arena, diff(arena, dfu, xl));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2f_dudx.push(TplHessCtrlStateEntry {
                                local_row: r,
                                local_ctrl: ci,
                                col_l: l,
                                out_idx: h_idx,
                            });
                        }
                    }
                    for (si, &ss) in s_syms.iter().enumerate() {
                        if !is_slot_active(&sig.active_slot_mask, si) {
                            continue;
                        }
                        let d2 = simplify_fast(arena, diff(arena, dfu, ss));
                        if d2 != ExprId::ZERO {
                            let h_idx = hess_exprs.len();
                            hess_exprs.push(d2);
                            d2f_duds.push(TplHessCtrlSlotEntry {
                                local_row: r,
                                local_ctrl: ci,
                                slot_idx: si,
                                out_idx: h_idx,
                            });
                        }
                    }
                }
            }
        }
    }

    if fwd_exprs.is_empty() {
        fwd_exprs.push(ExprId::ZERO);
    }
    let fwd_prog = zym_jit::compile_multi(arena, &fwd_exprs, &input_syms, &[])?;
    let adj_prog = if adj_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(arena, &adj_exprs, &input_syms, &[])?)
    };
    let hess_prog = if hess_exprs.is_empty() {
        None
    } else {
        Some(zym_jit::compile_multi(
            arena,
            &hess_exprs,
            &input_syms,
            &[],
        )?)
    };

    Ok(RawTplMeta {
        n_control_ports: n_cp,
        has_time: sig.has_time,
        n_fwd_inputs: input_syms.len(),
        is_affine_in_x,
        is_lti_jacobian,
        fwd_prog,
        q_outs,
        f_outs,
        dq_dx,
        df_dx,
        adj_prog,
        dq_dslot,
        df_dslot,
        df_du,
        hess_prog,
        d2q_dxdx,
        d2f_dxdx,
        d2q_dxds,
        d2f_dxds,
        d2f_dudx,
        d2f_duds,
    })
}

// ---------------------------------------------------------------------------
// Zero-allocation evaluation helpers used by steady/freq/transient/adjoint
// ---------------------------------------------------------------------------

impl DaeCompiledModel {
    /// Evaluates `M_lin(p)` into `wk.m_slots` and `G_lin(p)` into `wk.g_slots`.
    pub(crate) fn eval_linear_matrices(
        &self,
        params: &[f64],
        u: &[f64],
        t: f64,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        wk.m_slots[..self.lu_plan.n_slots].fill(0.0);
        wk.g_slots[..self.lu_plan.n_slots].fill(0.0);

        if let Some(prog) = &self.lin_prog {
            let nu = self.n_controls;
            let np = self.n_params;
            wk.jit_in[..nu].copy_from_slice(&u[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
        }

        for e in &self.m_lin {
            let v = eval_lin_coeff(e.kind, params, &wk.jit_out);
            wk.m_slots[e.slot] += v;
        }
        for e in &self.g_lin {
            let v = eval_lin_coeff(e.kind, params, &wk.jit_out);
            wk.g_slots[e.slot] += v;
        }
        Ok(())
    }

    /// Evaluates `b_lin(u, p, t)` into `wk.b_val`.
    pub(crate) fn eval_linear_rhs(
        &self,
        params: &[f64],
        u: &[f64],
        t: f64,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        wk.b_val[..self.n_states].fill(0.0);
        if let Some(prog) = &self.rhs_prog {
            let nu = self.n_controls;
            let np = self.n_params;
            wk.jit_in[..nu].copy_from_slice(&u[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
        }
        for e in &self.b_lin {
            wk.b_val[e.row] += eval_lin_coeff(e.kind, params, &wk.jit_out);
        }
        Ok(())
    }

    /// Evaluates nonlinear `q_nl, f_nl` and their sparse Jacobians `jq_slots, jf_slots`
    /// (zeroing `q_val, f_val, jq_slots, jf_slots` first).
    ///
    /// Uses single-corner instance-packed SIMD when a template has `>= 4` instances.
    pub(crate) fn eval_nonlinear_point(
        &self,
        params: &[f64],
        u: &[f64],
        t: f64,
        x: &[f64],
        simd_mode: SimdMode,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let n = self.n_states;
        let s = self.lu_plan.n_slots;
        wk.q_val[..n].fill(0.0);
        wk.f_val[..n].fill(0.0);
        wk.jq_slots[..s].fill(0.0);
        wk.jf_slots[..s].fill(0.0);

        // 1. Custom (non-templated) terms
        if let Some(prog) = &self.custom_fwd_prog {
            let nu = self.n_controls;
            let np = self.n_params;
            wk.jit_in[..n].copy_from_slice(&x[..n]);
            wk.jit_in[n..n + nu].copy_from_slice(&u[..nu]);
            wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[n + nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
            for &(r, out_idx) in &self.custom_q_outs {
                wk.q_val[r] += wk.jit_out[out_idx];
            }
            for &(r, out_idx) in &self.custom_f_outs {
                wk.f_val[r] += wk.jit_out[out_idx];
            }
            for e in &self.custom_jq {
                wk.jq_slots[e.slot] += wk.jit_out[e.out_idx];
            }
            for e in &self.custom_jf {
                wk.jf_slots[e.slot] += wk.jit_out[e.out_idx];
            }
        }

        // 2. Templated instances (dual-axis: instance-packed SIMD when n_inst >= 4)
        let simd_w = RealKernel::from_mode(simd_mode).width().max(4);
        for tpl in &self.templates {
            let n_inst = tpl.instances.len();
            if n_inst == 0 {
                continue;
            }
            let nin = tpl.n_fwd_inputs;
            let nout = tpl.fwd_prog.n_outputs();

            if n_inst >= 4 && simd_mode != SimdMode::Off {
                let mut idx = 0usize;
                while idx < n_inst {
                    let chunk = (n_inst - idx).min(simd_w);
                    for lane in 0..chunk {
                        let inst = &tpl.instances[idx + lane];
                        let mut col = 0usize;
                        for &sp in &inst.state_ports {
                            wk.tpl_in[col * chunk + lane] = x[sp];
                            col += 1;
                        }
                        for &cp in &inst.control_ports {
                            wk.tpl_in[col * chunk + lane] = u[cp];
                            col += 1;
                        }
                        for b in &inst.param_bindings {
                            wk.tpl_in[col * chunk + lane] = b.resolve(params);
                            col += 1;
                        }
                        if tpl.has_time {
                            wk.tpl_in[col * chunk + lane] = t;
                        }
                    }
                    for c in 0..nin {
                        wk.tpl_in_ptrs[c] = unsafe { wk.tpl_in.as_ptr().add(c * chunk) };
                    }
                    for o in 0..nout {
                        wk.tpl_out_ptrs[o] = unsafe { wk.tpl_out.as_mut_ptr().add(o * chunk) };
                    }
                    eval_multi_real_ptrs_into(
                        &tpl.fwd_prog,
                        &wk.tpl_in_ptrs[..nin],
                        &[],
                        &wk.tpl_out_ptrs[..nout],
                        chunk,
                    )?;
                    for lane in 0..chunk {
                        let inst = &tpl.instances[idx + lane];
                        for &(lr, out_idx) in &tpl.q_outs {
                            wk.q_val[inst.target_rows[lr]] += wk.tpl_out[out_idx * chunk + lane];
                        }
                        for &(lr, out_idx) in &tpl.f_outs {
                            wk.f_val[inst.target_rows[lr]] += wk.tpl_out[out_idx * chunk + lane];
                        }
                        for (k, e) in tpl.dq_dx.iter().enumerate() {
                            wk.jq_slots[inst.jq_slots[k]] += wk.tpl_out[e.out_idx * chunk + lane];
                        }
                        for (k, e) in tpl.df_dx.iter().enumerate() {
                            wk.jf_slots[inst.jf_slots[k]] += wk.tpl_out[e.out_idx * chunk + lane];
                        }
                    }
                    idx += chunk;
                }
            } else {
                for inst in &tpl.instances {
                    let mut col = 0usize;
                    for &sp in &inst.state_ports {
                        wk.jit_in[col] = x[sp];
                        col += 1;
                    }
                    for &cp in &inst.control_ports {
                        wk.jit_in[col] = u[cp];
                        col += 1;
                    }
                    for b in &inst.param_bindings {
                        wk.jit_in[col] = b.resolve(params);
                        col += 1;
                    }
                    if tpl.has_time {
                        wk.jit_in[col] = t;
                    }
                    eval_scalar_with_params(
                        &tpl.fwd_prog,
                        &wk.jit_in[..nin],
                        &[],
                        &mut wk.jit_out[..nout],
                        &mut wk.jit_scratch,
                    )?;
                    for &(lr, out_idx) in &tpl.q_outs {
                        wk.q_val[inst.target_rows[lr]] += wk.jit_out[out_idx];
                    }
                    for &(lr, out_idx) in &tpl.f_outs {
                        wk.f_val[inst.target_rows[lr]] += wk.jit_out[out_idx];
                    }
                    for (k, e) in tpl.dq_dx.iter().enumerate() {
                        wk.jq_slots[inst.jq_slots[k]] += wk.jit_out[e.out_idx];
                    }
                    for (k, e) in tpl.df_dx.iter().enumerate() {
                        wk.jf_slots[inst.jf_slots[k]] += wk.jit_out[e.out_idx];
                    }
                }
            }
        }
        Ok(())
    }

    /// Accumulates `grad_p += (dq/dp)^T eta_q - (dF/dp)^T lam` and
    /// `grad_u -= (dF/du)^T lam` at `(x, u, p, t)` with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_point_adjoints(
        &self,
        params: &[f64],
        u: &[f64],
        t: f64,
        x: &[f64],
        eta_q: &[f64],
        lam: &[f64],
        simd_mode: SimdMode,
        grad_p: &mut [f64],
        grad_u: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let n = self.n_states;
        let nu = self.n_controls;
        let np = self.n_params;

        // 1. Linear M_lin, G_lin, b_lin parameter & control sensitivities
        // Remember F = G_lin * x + f_nl - b_lin, and q = M_lin * x + q_nl.
        if let Some(prog) = &self.lin_deriv_prog {
            wk.jit_in[..nu].copy_from_slice(&u[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
        }
        for e in &self.m_lin {
            let w = eta_q[e.row] * x[e.col];
            if w != 0.0 {
                accum_lin_coeff_param_deriv(e.kind, &e.param_derivs, w, &wk.jit_out, grad_p);
            }
        }
        for e in &self.g_lin {
            let w = -lam[e.row] * x[e.col];
            if w != 0.0 {
                accum_lin_coeff_param_deriv(e.kind, &e.param_derivs, w, &wk.jit_out, grad_p);
            }
        }

        if let Some(prog) = &self.rhs_deriv_prog {
            wk.jit_in[..nu].copy_from_slice(&u[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
        }
        for e in &self.b_lin {
            // -(-db_lin) * lam = +lam * db_lin
            let w = lam[e.row];
            if w != 0.0 {
                accum_lin_coeff_param_deriv(e.kind, &e.param_derivs, w, &wk.jit_out, grad_p);
                for &(ci, out_idx) in &e.ctrl_derivs {
                    if !grad_u.is_empty() {
                        grad_u[ci] += w * wk.jit_out[out_idx];
                    }
                }
            }
        }

        // 2. Custom nonlinear q_nl, f_nl parameter & control sensitivities
        if let Some(prog) = &self.custom_adj_prog {
            wk.jit_in[..n].copy_from_slice(&x[..n]);
            wk.jit_in[n..n + nu].copy_from_slice(&u[..nu]);
            wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[n + nu + np] = t;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
            for e in &self.custom_dq_dp {
                grad_p[e.param] += eta_q[e.row] * wk.jit_out[e.out_idx];
            }
            for e in &self.custom_df_dp {
                grad_p[e.param] -= lam[e.row] * wk.jit_out[e.out_idx];
            }
            if !grad_u.is_empty() {
                for e in &self.custom_df_du {
                    grad_u[e.ctrl] -= lam[e.row] * wk.jit_out[e.out_idx];
                }
            }
        }

        // 3. Templated sensitivities (with instance-packed SIMD when n_inst >= 4)
        let simd_w = RealKernel::from_mode(simd_mode).width().max(4);
        for tpl in &self.templates {
            let Some(prog) = &tpl.adj_prog else {
                continue;
            };
            let n_inst = tpl.instances.len();
            if n_inst == 0 {
                continue;
            }
            let nin = tpl.n_fwd_inputs;
            let nout = prog.n_outputs();

            if n_inst >= 4 && simd_mode != SimdMode::Off {
                let mut idx = 0usize;
                while idx < n_inst {
                    let chunk = (n_inst - idx).min(simd_w);
                    for lane in 0..chunk {
                        let inst = &tpl.instances[idx + lane];
                        let mut col = 0usize;
                        for &sp in &inst.state_ports {
                            wk.tpl_in[col * chunk + lane] = x[sp];
                            col += 1;
                        }
                        for &cp in &inst.control_ports {
                            wk.tpl_in[col * chunk + lane] = u[cp];
                            col += 1;
                        }
                        for b in &inst.param_bindings {
                            wk.tpl_in[col * chunk + lane] = b.resolve(params);
                            col += 1;
                        }
                        if tpl.has_time {
                            wk.tpl_in[col * chunk + lane] = t;
                        }
                    }
                    for c in 0..nin {
                        wk.tpl_in_ptrs[c] = unsafe { wk.tpl_in.as_ptr().add(c * chunk) };
                    }
                    for o in 0..nout {
                        wk.tpl_out_ptrs[o] = unsafe { wk.tpl_out.as_mut_ptr().add(o * chunk) };
                    }
                    eval_multi_real_ptrs_into(
                        prog,
                        &wk.tpl_in_ptrs[..nin],
                        &[],
                        &wk.tpl_out_ptrs[..nout],
                        chunk,
                    )?;
                    for lane in 0..chunk {
                        let inst = &tpl.instances[idx + lane];
                        if !inst.active_slot_derivs.is_empty() {
                            for e in &tpl.dq_dslot {
                                let w = eta_q[inst.target_rows[e.local_row]]
                                    * wk.tpl_out[e.out_idx * chunk + lane];
                                if w != 0.0 {
                                    for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                        if slot_idx == e.slot_idx {
                                            grad_p[gp] += w * scale;
                                        }
                                    }
                                }
                            }
                            for e in &tpl.df_dslot {
                                let w = -lam[inst.target_rows[e.local_row]]
                                    * wk.tpl_out[e.out_idx * chunk + lane];
                                if w != 0.0 {
                                    for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                        if slot_idx == e.slot_idx {
                                            grad_p[gp] += w * scale;
                                        }
                                    }
                                }
                            }
                        }
                        if !grad_u.is_empty() {
                            for e in &tpl.df_du {
                                let gu = inst.control_ports[e.local_ctrl];
                                grad_u[gu] -= lam[inst.target_rows[e.local_row]]
                                    * wk.tpl_out[e.out_idx * chunk + lane];
                            }
                        }
                    }
                    idx += chunk;
                }
            } else {
                for inst in &tpl.instances {
                    let mut col = 0usize;
                    for &sp in &inst.state_ports {
                        wk.jit_in[col] = x[sp];
                        col += 1;
                    }
                    for &cp in &inst.control_ports {
                        wk.jit_in[col] = u[cp];
                        col += 1;
                    }
                    for b in &inst.param_bindings {
                        wk.jit_in[col] = b.resolve(params);
                        col += 1;
                    }
                    if tpl.has_time {
                        wk.jit_in[col] = t;
                    }
                    eval_scalar_with_params(
                        prog,
                        &wk.jit_in[..nin],
                        &[],
                        &mut wk.jit_out[..nout],
                        &mut wk.jit_scratch,
                    )?;
                    if !inst.active_slot_derivs.is_empty() {
                        for e in &tpl.dq_dslot {
                            let w = eta_q[inst.target_rows[e.local_row]] * wk.jit_out[e.out_idx];
                            if w != 0.0 {
                                for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                    if slot_idx == e.slot_idx {
                                        grad_p[gp] += w * scale;
                                    }
                                }
                            }
                        }
                        for e in &tpl.df_dslot {
                            let w = -lam[inst.target_rows[e.local_row]] * wk.jit_out[e.out_idx];
                            if w != 0.0 {
                                for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                    if slot_idx == e.slot_idx {
                                        grad_p[gp] += w * scale;
                                    }
                                }
                            }
                        }
                    }
                    if !grad_u.is_empty() {
                        for e in &tpl.df_du {
                            let gu = inst.control_ports[e.local_ctrl];
                            grad_u[gu] -=
                                lam[inst.target_rows[e.local_row]] * wk.jit_out[e.out_idx];
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Evaluates observables `y = g(x, u, p, t)` into `y_out`.
    pub fn eval_observables_into(
        &self,
        params: &[f64],
        u: &[f64],
        t: f64,
        x: &[f64],
        y_out: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        if y_out.len() != self.n_obs {
            return Err(DaeError::LengthMismatch {
                what: "observables",
                expected: self.n_obs,
                got: y_out.len(),
            });
        }
        y_out.fill(0.0);
        let Some(prog) = &self.observables.prog else {
            return Ok(());
        };
        let n = self.n_states;
        let nu = self.n_controls;
        let np = self.n_params;
        wk.jit_in[..n].copy_from_slice(&x[..n]);
        wk.jit_in[n..n + nu].copy_from_slice(&u[..nu]);
        wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
        wk.jit_in[n + nu + np] = t;
        let nin = prog.n_inputs;
        let nout = prog.n_outputs();
        eval_scalar_with_params(
            prog,
            &wk.jit_in[..nin],
            &[],
            &mut wk.jit_out[..nout],
            &mut wk.jit_scratch,
        )?;
        for &(oi, out_idx) in &self.observables.g_outs {
            y_out[oi] = wk.jit_out[out_idx];
        }
        Ok(())
    }

    /// Accumulates `out += M_lin * x` using deduplicated `(row, col, slot)` entries.
    #[inline]
    pub(crate) fn add_mul_m_lin(&self, x: &[f64], m_slots: &[f64], out: &mut [f64]) {
        for &(r, c, slot) in &self.m_lin_nz {
            out[r] += m_slots[slot] * x[c];
        }
    }

    /// Accumulates `out += G_lin * x` using deduplicated `(row, col, slot)` entries.
    #[inline]
    pub(crate) fn add_mul_g_lin(&self, x: &[f64], g_slots: &[f64], out: &mut [f64]) {
        for &(r, c, slot) in &self.g_lin_nz {
            out[r] += g_slots[slot] * x[c];
        }
    }

    /// Accumulates `out += (M_lin + J_q)^T * v` using deduplicated triples.
    #[inline]
    pub(crate) fn add_mul_e_transpose(
        &self,
        v: &[f64],
        m_slots: &[f64],
        jq_slots: &[f64],
        out: &mut [f64],
    ) {
        for &(r, c, slot) in &self.m_lin_nz {
            out[c] += m_slots[slot] * v[r];
        }
        for &(r, c, slot) in &self.jq_nz {
            out[c] += jq_slots[slot] * v[r];
        }
    }

    /// Solves `J * sol = rhs` (or `J^T * sol = rhs`) using `SparseLuPlan` on
    /// `wk.lu_vals` (which must already be populated before elimination), with a
    /// zero-allocation dense partial-pivoting fallback if `n <= 128` and a
    /// static pivot vanishes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_companion_system(
        &self,
        alpha0: f64,
        ptc_g: f64,
        gmin: f64,
        rhs: &[f64],
        sol: &mut [f64],
        transpose: bool,
        wk: &mut DaeWorkspace,
    ) -> bool {
        let n = self.n_states;
        let s = self.lu_plan.n_slots;
        if alpha0 == 0.0 {
            for i in 0..s {
                wk.lu_vals[i] = wk.g_slots[i] + wk.jf_slots[i];
            }
        } else {
            for i in 0..s {
                wk.lu_vals[i] =
                    alpha0 * (wk.m_slots[i] + wk.jq_slots[i]) + wk.g_slots[i] + wk.jf_slots[i];
            }
        }
        if ptc_g != 0.0 || gmin != 0.0 {
            for &(state_idx, slot) in &self.reg_diag_slots {
                let _ = state_idx;
                wk.lu_vals[slot] += ptc_g + gmin;
            }
        }

        if self
            .lu_plan
            .factor_f64_into(&mut wk.lu_vals, &mut wk.lu_inv)
        {
            if transpose {
                self.lu_plan.solve_transpose_into(
                    &wk.lu_vals,
                    &wk.lu_inv,
                    &self.l_off,
                    &self.l_op,
                    rhs,
                    sol,
                    &mut wk.lu_tmp,
                );
            } else {
                self.lu_plan.solve_factored_f64_into(
                    &wk.lu_vals,
                    &wk.lu_inv,
                    rhs,
                    sol,
                    &mut wk.lu_tmp,
                );
            }
            return true;
        }

        if n > 128 {
            return false;
        }

        // Reconstruct uneliminated dense matrix for partial-pivoting fallback.
        wk.dense_mat[..n * n].fill(0.0);
        for &(r, c, slot) in &self.lu_plan.input_map {
            let mut v = alpha0 * (wk.m_slots[slot] + wk.jq_slots[slot])
                + (wk.g_slots[slot] + wk.jf_slots[slot]);
            if r == c && self.regularizable[r] {
                v += ptc_g + gmin;
            }
            wk.dense_mat[r * n + c] = v;
        }
        if !crate::lu_simd::dense_lu_factor(n, &mut wk.dense_mat, &mut wk.dense_ipiv) {
            return false;
        }
        if transpose {
            crate::lu_simd::dense_lu_solve_transpose(n, &wk.dense_mat, &wk.dense_ipiv, rhs, sol);
        } else {
            crate::lu_simd::dense_lu_solve(n, &wk.dense_mat, &wk.dense_ipiv, rhs, sol);
        }
        true
    }

    /// Convenience wrapper that reads `wk.rhs` and writes `wk.dx` without borrow conflicts.
    #[inline]
    pub(crate) fn solve_companion_rhs_dx(
        &self,
        alpha0: f64,
        ptc_g: f64,
        gmin: f64,
        wk: &mut DaeWorkspace,
    ) -> bool {
        let rhs = std::mem::take(&mut wk.rhs);
        let mut dx = std::mem::take(&mut wk.dx);
        let ok = self.solve_companion_system(alpha0, ptc_g, gmin, &rhs, &mut dx, false, wk);
        wk.rhs = rhs;
        wk.dx = dx;
        ok
    }
}

#[inline(always)]
pub(crate) fn eval_lin_coeff(kind: CompiledLinCoeff, params: &[f64], prog_outs: &[f64]) -> f64 {
    match kind {
        CompiledLinCoeff::Const(v) => v,
        CompiledLinCoeff::Param(pid) => params[pid],
        CompiledLinCoeff::Affine {
            param,
            scale,
            offset,
        } => scale * params[param] + offset,
        CompiledLinCoeff::ProgOut(idx) => prog_outs[idx],
    }
}

#[inline(always)]
pub(crate) fn accum_lin_coeff_param_deriv(
    kind: CompiledLinCoeff,
    param_derivs: &[(usize, usize)],
    weight: f64,
    deriv_outs: &[f64],
    grad_p: &mut [f64],
) {
    match kind {
        CompiledLinCoeff::Const(_) => {}
        CompiledLinCoeff::Param(pid) => grad_p[pid] += weight,
        CompiledLinCoeff::Affine { param, scale, .. } => grad_p[param] += weight * scale,
        CompiledLinCoeff::ProgOut(_) => {
            for &(pi, out_idx) in param_derivs {
                grad_p[pi] += weight * deriv_outs[out_idx];
            }
        }
    }
}
