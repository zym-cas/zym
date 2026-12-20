//! Pure-Rust, zero-dependency box-constrained L-BFGS-B optimizer (`wasm32` safe).
//!
//! Operates over [`VarScale`] coordinate transforms (`Linear`, `Log`, `Logit`)
//! with automatic exact chain-rule gradient scaling and zero heap allocations
//! inside the optimization loop when reusing [`LbfgsbWorkspace`].

/// Coordinate transformation applied to each bounded optimization variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarScale {
    /// Identity coordinate `x = u` on `[lb, ub]`.
    Linear,
    /// Logarithmic coordinate `x = exp(u)` on `[lb, ub]` (requires `lb > 0`).
    Log,
    /// Smooth logistic coordinate `x = lb + (ub - lb) * sigmoid(u)` on `(lb, ub)`.
    Logit,
}

impl VarScale {
    /// Lowercase snake_case name used across Python/diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Log => "log",
            Self::Logit => "logit",
        }
    }
}

/// Configuration for the box-constrained L-BFGS-B optimizer.
#[derive(Clone, Debug)]
pub struct LbfgsbConfig {
    /// Maximum outer L-BFGS-B iterations (default: `60`).
    pub max_iters: usize,
    /// Projected gradient infinity-norm tolerance (default: `1e-6`).
    pub gtol: f64,
    /// Relative objective change stopping tolerance (default: `1e-10`).
    pub ftol: f64,
    /// Number of L-BFGS `(s, y)` curvature pairs stored (default: `8`).
    pub memory_m: usize,
    /// Maximum backtracking trials per line search (default: `20`).
    pub max_line_search: usize,
}

impl Default for LbfgsbConfig {
    fn default() -> Self {
        Self {
            max_iters: 60,
            gtol: 1e-6,
            ftol: 1e-10,
            memory_m: 8,
            max_line_search: 20,
        }
    }
}

/// Outcome returned by [`minimize_with_workspace`] / [`minimize_box`].
#[derive(Clone, Debug)]
pub struct LbfgsbOutcome {
    /// Best physical parameter vector `x` within `[lb, ub]`.
    pub x: Vec<f64>,
    /// Lowest objective value observed at `x`.
    pub f: f64,
    /// Final projected gradient infinity norm in transformed space.
    pub proj_grad_inf: f64,
    /// Number of outer L-BFGS-B iterations executed.
    pub iters: usize,
    /// Number of objective + gradient oracle evaluations executed.
    pub evals: usize,
    /// `true` if `gtol`, `ftol`, or feasibility early-stop triggered cleanly.
    pub converged: bool,
    /// `true` if terminated early by the caller feasibility predicate.
    pub early_stopped: bool,
}

/// Errors returned while validating bounds or running L-BFGS-B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LbfgsbError {
    /// Mismatched vector lengths.
    DimensionMismatch(&'static str),
    /// Invalid bounds (`lb > ub`, non-finite, or `lb <= 0` for `VarScale::Log`).
    InvalidBounds(String),
    /// Initial objective/gradient evaluation failed or returned non-finite values.
    InitialEvaluationFailed(String),
}

impl std::fmt::Display for LbfgsbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::InvalidBounds(msg) => write!(f, "invalid bounds: {msg}"),
            Self::InitialEvaluationFailed(msg) => {
                write!(f, "initial oracle evaluation failed: {msg}")
            }
        }
    }
}

impl std::error::Error for LbfgsbError {}

/// Pre-allocated scratch workspace for allocation-free L-BFGS-B iterations.
#[derive(Clone, Debug, Default)]
pub struct LbfgsbWorkspace {
    dim: usize,
    memory_m: usize,
    u: Vec<f64>,
    u_lb: Vec<f64>,
    u_ub: Vec<f64>,
    u_trial: Vec<f64>,
    x_phys: Vec<f64>,
    g_phys: Vec<f64>,
    g_u: Vec<f64>,
    g_u_trial: Vec<f64>,
    d: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    s_ring: Vec<f64>,
    y_ring: Vec<f64>,
    rho_ring: Vec<f64>,
    alpha_buf: Vec<f64>,
    free_mask: Vec<bool>,
    best_x: Vec<f64>,
    fixed: Vec<bool>,
}

const LOGIT_U_BOUND: f64 = 14.0;
const ARMIJO_C1: f64 = 1e-4;
const BOUND_EPS: f64 = 1e-12;

#[inline]
fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        let z = (-u).exp();
        1.0 / (1.0 + z)
    } else {
        let z = u.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn phys_to_u(x: f64, lb: f64, ub: f64, scale: VarScale) -> f64 {
    if ub - lb <= 1e-15 {
        return 0.0;
    }
    let xc = x.clamp(lb, ub);
    match scale {
        VarScale::Linear => xc,
        VarScale::Log => xc.max(lb.max(1e-300)).ln(),
        VarScale::Logit => {
            let span = ub - lb;
            let s = ((xc - lb) / span).clamp(1e-6, 1.0 - 1e-6);
            (s / (1.0 - s)).ln().clamp(-LOGIT_U_BOUND, LOGIT_U_BOUND)
        }
    }
}

#[inline]
fn u_to_phys_and_deriv(u: f64, lb: f64, ub: f64, scale: VarScale, fixed: bool) -> (f64, f64) {
    if fixed {
        return (0.5 * (lb + ub), 0.0);
    }
    match scale {
        VarScale::Linear => (u.clamp(lb, ub), 1.0),
        VarScale::Log => {
            let x = u.exp().clamp(lb, ub);
            (x, x)
        }
        VarScale::Logit => {
            let s = sigmoid(u);
            let span = ub - lb;
            let x = (lb + span * s).clamp(lb, ub);
            let dx_du = span * s * (1.0 - s);
            (x, dx_du)
        }
    }
}

impl LbfgsbWorkspace {
    /// Creates a workspace sized for `dim` variables and `memory_m` history pairs.
    pub fn new(dim: usize, memory_m: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(dim, memory_m);
        ws
    }

    /// Ensures all internal buffers fit `(dim, memory_m)` without shrinking existing capacity.
    pub fn ensure_capacity(&mut self, dim: usize, memory_m: usize) {
        let m = memory_m.max(1);
        self.dim = dim;
        self.memory_m = m;
        let ring_len = dim * m;
        self.u.resize(dim, 0.0);
        self.u_lb.resize(dim, 0.0);
        self.u_ub.resize(dim, 0.0);
        self.u_trial.resize(dim, 0.0);
        self.x_phys.resize(dim, 0.0);
        self.g_phys.resize(dim, 0.0);
        self.g_u.resize(dim, 0.0);
        self.g_u_trial.resize(dim, 0.0);
        self.d.resize(dim, 0.0);
        self.q.resize(dim, 0.0);
        self.r.resize(dim, 0.0);
        self.s_ring.resize(ring_len, 0.0);
        self.y_ring.resize(ring_len, 0.0);
        self.rho_ring.resize(m, 0.0);
        self.alpha_buf.resize(m, 0.0);
        self.free_mask.resize(dim, true);
        self.best_x.resize(dim, 0.0);
        self.fixed.resize(dim, false);
    }

    fn map_u_to_phys_grad(&mut self, scales: &[VarScale], lb: &[f64], ub: &[f64], trial: bool) {
        let n = self.dim;
        for i in 0..n {
            let ui = if trial { self.u_trial[i] } else { self.u[i] };
            let (x, dx_du) = u_to_phys_and_deriv(ui, lb[i], ub[i], scales[i], self.fixed[i]);
            self.x_phys[i] = x;
            let gu = self.g_phys[i] * dx_du;
            if trial {
                self.g_u_trial[i] = gu;
            } else {
                self.g_u[i] = gu;
            }
        }
    }

    fn map_u_only_to_phys(&mut self, scales: &[VarScale], lb: &[f64], ub: &[f64], trial: bool) {
        let n = self.dim;
        for i in 0..n {
            let ui = if trial { self.u_trial[i] } else { self.u[i] };
            let (x, _) = u_to_phys_and_deriv(ui, lb[i], ub[i], scales[i], self.fixed[i]);
            self.x_phys[i] = x;
        }
    }

    fn proj_grad_inf(&self) -> f64 {
        let mut max_pg = 0.0f64;
        for i in 0..self.dim {
            if self.fixed[i] {
                continue;
            }
            let p = (self.u[i] - self.g_u[i]).clamp(self.u_lb[i], self.u_ub[i]) - self.u[i];
            max_pg = max_pg.max(p.abs());
        }
        max_pg
    }

    /// Identifies the active bound set using Bertsekas two-metric projection rules:
    /// coordinates sitting on a bound whose gradient points outward are fixed
    /// (`free_mask[i] = false`); all other non-fixed coordinates remain free.
    fn compute_free_set(&mut self) {
        let eps = 1e-10;
        for i in 0..self.dim {
            if self.fixed[i] {
                self.free_mask[i] = false;
                continue;
            }
            let gi = self.g_u[i];
            let at_lo = self.u[i] <= self.u_lb[i] + eps && gi > 0.0;
            let at_hi = self.u[i] >= self.u_ub[i] - eps && gi < 0.0;
            self.free_mask[i] = !(at_lo || at_hi);
        }
    }

    fn compute_direction(
        &mut self,
        hist_count: usize,
        hist_head: usize,
        scales: &[VarScale],
    ) -> f64 {
        let n = self.dim;
        let m = self.memory_m;

        let theta = if hist_count > 0 {
            let newest = (hist_head + m - 1) % m;
            let off = newest * n;
            let mut sy = 0.0;
            let mut yy = 0.0;
            for i in 0..n {
                let s = self.s_ring[off + i];
                let y = self.y_ring[off + i];
                sy += s * y;
                yy += y * y;
            }
            if yy > 1e-30 && sy > 0.0 {
                (yy / sy).clamp(1e-8, 1e8)
            } else {
                1.0
            }
        } else {
            1.0
        };

        self.compute_free_set();

        // Two-loop L-BFGS on `q` restricted to the free subspace `free_mask`.
        if hist_count > 0 {
            for i in 0..n {
                self.q[i] = if self.free_mask[i] { self.g_u[i] } else { 0.0 };
            }
            for k in 0..hist_count {
                let slot = (hist_head + m - 1 - k) % m;
                let off = slot * n;
                let mut dot = 0.0;
                for i in 0..n {
                    if self.free_mask[i] {
                        dot += self.s_ring[off + i] * self.q[i];
                    }
                }
                let alpha = self.rho_ring[slot] * dot;
                self.alpha_buf[k] = alpha;
                for i in 0..n {
                    if self.free_mask[i] {
                        self.q[i] -= alpha * self.y_ring[off + i];
                    }
                }
            }
            let gamma = 1.0 / theta;
            for i in 0..n {
                self.r[i] = if self.free_mask[i] {
                    gamma * self.q[i]
                } else {
                    0.0
                };
            }
            for rev in 0..hist_count {
                let k = hist_count - 1 - rev;
                let slot = (hist_head + m - 1 - k) % m;
                let off = slot * n;
                let mut dot = 0.0;
                for i in 0..n {
                    if self.free_mask[i] {
                        dot += self.y_ring[off + i] * self.r[i];
                    }
                }
                let beta = self.rho_ring[slot] * dot;
                let alpha = self.alpha_buf[k];
                for i in 0..n {
                    if self.free_mask[i] {
                        self.r[i] += self.s_ring[off + i] * (alpha - beta);
                    }
                }
            }
            for i in 0..n {
                self.d[i] = if self.free_mask[i] { -self.r[i] } else { 0.0 };
            }
        } else {
            let mut max_lin_log = 0.0f64;
            for i in 0..n {
                let gi = if self.free_mask[i] { -self.g_u[i] } else { 0.0 };
                match scales[i] {
                    VarScale::Logit => {
                        self.d[i] = gi.clamp(-0.25, 0.25);
                    }
                    VarScale::Linear | VarScale::Log => {
                        self.d[i] = gi;
                        max_lin_log = max_lin_log.max(gi.abs());
                    }
                }
            }
            if max_lin_log > 1.0 {
                let sc = 1.0 / max_lin_log;
                for i in 0..n {
                    if !matches!(scales[i], VarScale::Logit) {
                        self.d[i] *= sc;
                    }
                }
            }
        }

        // Verify effective projected directional derivative along `P(u + eps * d) - u`.
        let slope = self.projected_directional_slope();
        if slope < -1e-16 {
            return slope;
        }

        for i in 0..n {
            if self.fixed[i] {
                self.d[i] = 0.0;
                continue;
            }
            let gi = self.g_u[i];
            let blocked_lo = self.u[i] <= self.u_lb[i] + BOUND_EPS && gi >= 0.0;
            let blocked_hi = self.u[i] >= self.u_ub[i] - BOUND_EPS && gi <= 0.0;
            self.d[i] = if blocked_lo || blocked_hi { 0.0 } else { -gi };
        }
        self.projected_directional_slope()
    }

    #[inline]
    fn projected_directional_slope(&self) -> f64 {
        let mut slope = 0.0;
        for i in 0..self.dim {
            if self.fixed[i] {
                continue;
            }
            let di = self.d[i];
            let blocked_lo = self.u[i] <= self.u_lb[i] + BOUND_EPS && di < 0.0;
            let blocked_hi = self.u[i] >= self.u_ub[i] - BOUND_EPS && di > 0.0;
            if !(blocked_lo || blocked_hi) {
                slope += di * self.g_u[i];
            }
        }
        slope
    }
}

/// Validates variable bounds and coordinate transforms.
fn validate_bounds(
    dim: usize,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    scales: &[VarScale],
) -> Result<(), LbfgsbError> {
    if x0.len() != dim || lb.len() != dim || ub.len() != dim || scales.len() != dim {
        return Err(LbfgsbError::DimensionMismatch(
            "x0, lb, ub, and scales must have identical length",
        ));
    }
    for i in 0..dim {
        if !lb[i].is_finite() || !ub[i].is_finite() || lb[i] > ub[i] {
            return Err(LbfgsbError::InvalidBounds(format!(
                "variable {i} has invalid bounds [{}, {}]",
                lb[i], ub[i]
            )));
        }
        if matches!(scales[i], VarScale::Log) && lb[i] <= 0.0 {
            return Err(LbfgsbError::InvalidBounds(format!(
                "variable {i} with Log scale requires lb > 0, got {}",
                lb[i]
            )));
        }
        if !x0[i].is_finite() {
            return Err(LbfgsbError::InvalidBounds(format!(
                "variable {i} initial guess is not finite"
            )));
        }
    }
    Ok(())
}

/// Minimizes a box-constrained differentiable objective using L-BFGS-B with a
/// caller-owned [`LbfgsbWorkspace`] (zero heap allocations inside iterations).
///
/// The `oracle` closure receives `(x_phys, out_grad_phys)` and returns
/// `Ok((objective, all_specs_satisfied))`.
pub fn minimize_with_workspace<E, F>(
    ws: &mut LbfgsbWorkspace,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    scales: &[VarScale],
    cfg: &LbfgsbConfig,
    oracle: F,
) -> Result<LbfgsbOutcome, LbfgsbError>
where
    E: std::fmt::Display,
    F: FnMut(&[f64], &mut [f64]) -> Result<(f64, bool), E>,
{
    let mut x_out = vec![0.0; x0.len()];
    let (f, proj_grad_inf, iters, evals, converged, early_stopped) =
        minimize_with_workspace_into(ws, x0, lb, ub, scales, cfg, oracle, &mut x_out)?;
    Ok(LbfgsbOutcome {
        x: x_out,
        f,
        proj_grad_inf,
        iters,
        evals,
        converged,
        early_stopped,
    })
}

/// Zero-allocation core loop writing the optimum directly into `x_out`.
#[allow(clippy::too_many_arguments)]
pub fn minimize_with_workspace_into<E, F>(
    ws: &mut LbfgsbWorkspace,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    scales: &[VarScale],
    cfg: &LbfgsbConfig,
    mut oracle: F,
    x_out: &mut [f64],
) -> Result<(f64, f64, usize, usize, bool, bool), LbfgsbError>
where
    E: std::fmt::Display,
    F: FnMut(&[f64], &mut [f64]) -> Result<(f64, bool), E>,
{
    let n = x0.len();
    if x_out.len() != n {
        return Err(LbfgsbError::DimensionMismatch("x_out must match x0 length"));
    }
    validate_bounds(n, x0, lb, ub, scales)?;
    if n == 0 {
        return Ok((0.0, 0.0, 0, 0, true, false));
    }

    ws.ensure_capacity(n, cfg.memory_m);

    for i in 0..n {
        let is_fixed = ub[i] - lb[i] <= 1e-15;
        ws.fixed[i] = is_fixed;
        ws.u[i] = phys_to_u(x0[i], lb[i], ub[i], scales[i]);
        match scales[i] {
            VarScale::Linear => {
                ws.u_lb[i] = lb[i];
                ws.u_ub[i] = ub[i];
            }
            VarScale::Log => {
                ws.u_lb[i] = lb[i].max(1e-300).ln();
                ws.u_ub[i] = ub[i].max(1e-300).ln();
            }
            VarScale::Logit => {
                ws.u_lb[i] = -LOGIT_U_BOUND;
                ws.u_ub[i] = LOGIT_U_BOUND;
            }
        }
        if is_fixed {
            ws.u[i] = 0.0;
            ws.u_lb[i] = 0.0;
            ws.u_ub[i] = 0.0;
        }
    }

    ws.map_u_only_to_phys(scales, lb, ub, false);
    ws.g_phys[..n].fill(0.0);
    let (mut f, mut all_met) = oracle(&ws.x_phys[..n], &mut ws.g_phys[..n])
        .map_err(|e| LbfgsbError::InitialEvaluationFailed(e.to_string()))?;
    if !f.is_finite() || ws.g_phys[..n].iter().any(|v| !v.is_finite()) {
        return Err(LbfgsbError::InitialEvaluationFailed(
            "non-finite initial objective or gradient".into(),
        ));
    }
    let mut evals = 1usize;
    ws.map_u_to_phys_grad(scales, lb, ub, false);
    let mut best_f = f;
    ws.best_x[..n].copy_from_slice(&ws.x_phys[..n]);

    let mut hist_count = 0usize;
    let mut hist_head = 0usize;
    let mut iters = 0usize;
    let mut converged = false;
    let mut early_stopped = false;
    let mut stall_steps = 0usize;

    let mut pg_inf = ws.proj_grad_inf();
    if all_met && f <= cfg.ftol {
        converged = true;
        early_stopped = true;
    } else if pg_inf <= cfg.gtol {
        converged = true;
    }

    while !converged && iters < cfg.max_iters {
        let dir_slope = ws.compute_direction(hist_count, hist_head, scales);
        if dir_slope >= 0.0 {
            if hist_count > 0 {
                // Curvature pairs may have gone stale; reset memory once and retry steepest descent.
                hist_count = 0;
                hist_head = 0;
                continue;
            }
            break;
        }

        // Unit step first, then safeguarded quadratic/backtracking line search.
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut f_new = f;
        let mut met_new = all_met;

        let max_ls = cfg.max_line_search.max(1);
        for ls in 0..max_ls {
            let mut step_len2 = 0.0;
            let mut g_dot_step = 0.0;
            for i in 0..n {
                let ut = (ws.u[i] + alpha * ws.d[i]).clamp(ws.u_lb[i], ws.u_ub[i]);
                ws.u_trial[i] = ut;
                let du = ut - ws.u[i];
                step_len2 += du * du;
                g_dot_step += ws.g_u[i] * du;
            }
            if step_len2 <= 1e-32 {
                break;
            }
            ws.map_u_only_to_phys(scales, lb, ub, true);
            ws.g_phys[..n].fill(0.0);
            let trial_res = oracle(&ws.x_phys[..n], &mut ws.g_phys[..n]);
            evals += 1;
            if let Ok((ft, met_t)) = trial_res {
                if ft.is_finite() && ws.g_phys[..n].iter().all(|v| v.is_finite()) {
                    let rhs = f + ARMIJO_C1 * g_dot_step;
                    if ft <= rhs || (ls + 2 >= max_ls && ft < f) {
                        ws.map_u_to_phys_grad(scales, lb, ub, true);
                        f_new = ft;
                        met_new = met_t;
                        accepted = true;
                        break;
                    }
                    // Quadratic interpolation step using `f`, `g_dot_step / alpha`, `ft`.
                    let d0 = g_dot_step;
                    let denom = 2.0 * (ft - f - d0);
                    let next_alpha = if denom > 1e-20 && d0 < 0.0 {
                        let a_q = (-d0 / denom) * alpha;
                        a_q.clamp(0.1 * alpha, 0.5 * alpha)
                    } else {
                        0.5 * alpha
                    };
                    alpha = next_alpha;
                    continue;
                }
            }
            alpha *= 0.4;
        }

        if !accepted {
            if hist_count > 0 {
                hist_count = 0;
                hist_head = 0;
                continue;
            }
            break;
        }

        iters += 1;

        // Update L-BFGS curvature ring buffer if `s^T y` passes curvature guard.
        let m = ws.memory_m;
        let slot = hist_head;
        let off = slot * n;
        let mut s_norm2 = 0.0;
        let mut y_norm2 = 0.0;
        let mut sy = 0.0;
        for i in 0..n {
            let s = ws.u_trial[i] - ws.u[i];
            let y = ws.g_u_trial[i] - ws.g_u[i];
            ws.s_ring[off + i] = s;
            ws.y_ring[off + i] = y;
            s_norm2 += s * s;
            y_norm2 += y * y;
            sy += s * y;
        }
        let s_norm = s_norm2.sqrt();
        let y_norm = y_norm2.sqrt();
        if sy > 1e-12 * s_norm * y_norm && sy > 1e-30 {
            ws.rho_ring[slot] = 1.0 / sy;
            hist_head = (hist_head + 1) % m;
            if hist_count < m {
                hist_count += 1;
            }
        }

        let rel_f_change = (f - f_new).abs() / f.abs().max(f_new.abs()).max(1.0);
        ws.u[..n].copy_from_slice(&ws.u_trial[..n]);
        ws.g_u[..n].copy_from_slice(&ws.g_u_trial[..n]);
        f = f_new;
        all_met = met_new;
        ws.map_u_only_to_phys(scales, lb, ub, false);
        if f < best_f {
            best_f = f;
            ws.best_x[..n].copy_from_slice(&ws.x_phys[..n]);
        }

        pg_inf = ws.proj_grad_inf();
        if all_met && f <= cfg.ftol {
            converged = true;
            early_stopped = true;
            break;
        }
        if pg_inf <= cfg.gtol {
            converged = true;
            break;
        }
        if rel_f_change <= cfg.ftol {
            stall_steps += 1;
            if pg_inf <= 10.0 * cfg.gtol || stall_steps >= 3 {
                converged = true;
                break;
            }
        } else {
            stall_steps = 0;
        }
    }

    x_out.copy_from_slice(&ws.best_x[..n]);
    Ok((best_f, pg_inf, iters, evals, converged, early_stopped))
}

/// Convenience wrapper allocating a fresh [`LbfgsbWorkspace`] and running [`minimize_with_workspace`].
pub fn minimize_box<E, F>(
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    scales: &[VarScale],
    cfg: &LbfgsbConfig,
    oracle: F,
) -> Result<LbfgsbOutcome, LbfgsbError>
where
    E: std::fmt::Display,
    F: FnMut(&[f64], &mut [f64]) -> Result<(f64, bool), E>,
{
    let mut ws = LbfgsbWorkspace::new(x0.len(), cfg.memory_m);
    minimize_with_workspace(&mut ws, x0, lb, ub, scales, cfg, oracle)
}
