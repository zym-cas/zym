//! Zym rules: iterative AC matching, feature-gated strategy DAG rewriting,
//! Fu trigonometric simplification, symbolic differentiation, algebra bridges
//! and solver routing.
//!
//! The SimpliPy-inspired monotonic TRS layer adds:
//! [`simplify_fast`] (top-down → bottom-up → retry with an `O(1)` ground
//! cache), the curated [`rules_table`] and the skeleton-normalization helpers
//! in [`skeleton`].

pub mod ac_matcher;
pub mod algebra;
pub mod api;
pub mod circuit;
pub mod complex;
pub mod cost;
pub mod diff;
pub mod discr_net;
pub mod dm;
pub mod engine;
pub mod fingerprint;
pub mod fxhash;
pub mod refine;
pub mod rules_table;
pub mod simp_extra;
pub mod skeleton;
pub mod solve;
pub mod trig;

pub use ac_matcher::{
    expr_eq, free_of, match_pattern, replace_all, AcMatcher, Checkpoint, MatchStack,
    MatchStackEntry, Pattern, SubSliceIterator, WildRestriction, DEFAULT_MAX_STEPS, MAX_AC_DEPTH,
    MAX_WILD_SLOTS,
};
pub use algebra::{
    apart, as_numer_denom_flat, cancel, cancel_exact, cancel_numeric_content, cancel_with_status,
    collect, collect_symbols, expand, factor_expr, factor_squarefree_expr, is_zero_algebraic_probe,
    is_zero_symbolic, rat_normal, together, CancelStatus, CANCEL_MAX_OPS, CANCEL_MAX_TERMS,
    MAX_EXPAND_EXPONENT,
};
pub use api::{factor_list, poly_coeffs, roots_with_multiplicity, try_factor_list, xreplace};
pub use circuit::{
    expand_parallel, expand_parallel_cancel, fold_parallel, fold_parallel_with_config,
    parallel_equivalent, symbol_occurrences, ParallelConfig,
};
pub use complex::{
    arg_expr, as_real_imag, as_real_imag_with, conjugate_expr, conjugate_expr_with, im_expr,
    im_expr_with, re_expr, re_expr_with,
};
pub use cost::{best_cost, best_measure, CostKey, Measure, MeasureMode};
pub use diff::{depends_on, diff, diff_in_region, free_symbols, jacobian, subs};
pub use discr_net::{DiscriminationNet, Head, NodeKinds, RuleGate};
pub use dm::{decompose as dm_decompose, maximum_matching, DmDecomposition};
pub use engine::{
    engine_rule_db, fold_ground_exact, ground_table, is_closed, monotonic_trs, rebuild_node,
    simplify_fast, simplify_fast_batch, simplify_fast_batch_with_config, simplify_fast_with_config,
    simplify_ground, simplify_local, EngineRuleIds, GroundCache, RewriteConfig, Rewriter, Rule,
    RuleCtx, RuleDb, RuleId, Strategy, BATCH_PARALLEL_MIN_EXPRS, DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_REWRITES,
};
pub use fingerprint::{
    definitely_different, is_definitely_nonzero, probably_equal, probably_zero, sample_points, K,
    REL_TOL,
};
pub use refine::{refine, refine_in_region, refine_in_region_with, refine_with};
pub use rules_table::{
    apply_table_rule, provably_nonneg_expr, provably_unit_expr, validate_all, validate_rule, Guard,
    Pat, RuleViolation, TableRule, MAX_RULE_WILDS, MAX_TABLE_ARITY, RULES,
};
pub use simp_extra::{
    expand_log, expand_trig, logcombine, nsimplify, powdenest, powsimp, radsimp, sqrtdenest,
};
pub use skeleton::{
    alpha_canonicalize, extract_skeleton, ExpressionSkeleton, SKELETON_CONST_SYMBOL,
    SKELETON_VAR_SYMBOL,
};
pub use solve::{
    free_of_all, invert, solve_expr, solve_inequality, solve_linear_system,
    solve_system_parametric, solve_system_parametric_guarded, solve_triangular_system,
    ParametricBranch, ParametricSolveError,
};
pub use trig::fu::{fu, fu_with, FuDb, FuRuleIds};
pub use trig::trigsimp::{
    fast_pass, simplify, trigsimp, FAST_PATTERN_COUNT, FAST_PATTERN_NAMES, SIMPLIFY_RATIO,
};
