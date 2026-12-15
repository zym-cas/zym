//! Zym linear algebra: multi-modular CRT, exact dense solvers (Cramer,
//! fraction-free Bareiss/LU, multi-modular CRT + rational reconstruction,
//! Dixon `p`-adic lifting), exact RREF/rank/inverse/nullspace, and the sparse
//! circuit MNA symbolic solver.

pub mod crt;
pub mod dense;
pub mod int_forms;
pub mod modular_sparse;
pub mod sparse;
pub mod symbolic;

pub use crt::{
    coeff_to_integer, integer_mod_u64, integer_to_coeff8, inv_mod_integer, reconstruct_rational,
    reconstruct_with_denominator, symmetric, CrtAccumulator,
};
#[cfg(not(target_arch = "wasm32"))]
pub use dense::GPU_LU_MIN_DIM;
pub use dense::{
    certify_solution, det, det_bareiss, det_cofactor, det_modular, det_modular_30, det_modular_59,
    rref_fflu, rref_mul, rref_uses_fflu, solve, solve_cramer, solve_dixon, solve_fflu,
    solve_multi_mod, DenseMatrix, BAREISS_MAX, COFACTOR_MAX, CRAMER_MAX, CRT_STABLE_BITS, FFLU_MAX,
    MULTI_MOD_PROBE_BATCH, NMOD_MAT_OPTIMAL_MODULUS_BITS, SIMD_LU_MIN_DIM,
};
pub use int_forms::{abs_det, hnf, lll, lll_with_delta, snf, IntFormsError, IntMatrix, LllResult};
pub use modular_sparse::{sparse_echelon_mod, SparseEchelonRow};
pub use sparse::{
    compile_sparse_lu, compile_with_ordering, exact_min_degree_order, fill_for_order,
    markowitz_order, permutation_odd, safe_pivot_order, solve_transfer_function,
    solve_transfer_function_with_report, solve_with_plan, solve_with_plan_cached, Coeff8Csr,
    CsrMatrix, ExprIdCsr, FourierPlan, MnaError, MnaPlan, MnaReport, MnaSystem, Ordering, SPoly,
    SPolyCsr, SparseElimOp, SparseLuPlan, SparseSolveMod, SparseSolveScratch, TransferFunction,
};
pub use sparse::{mod_mna_simd_mode, mod_mna_width, set_mod_mna_simd_mode};
pub use symbolic::{
    charpoly, charpoly_coeffs, det as sym_det, gauss_jordan_solve as sym_gauss_jordan_solve,
    gauss_jordan_solve_matrix as sym_gauss_jordan_solve_matrix, inv as sym_inv,
    is_zero_rational_expr, nullspace, rational_function_signature, rref as sym_rref,
    simplify_rational_expr, solve as sym_solve, BranchConfig, BranchOutcome, GaussJordanError,
    GaussJordanSolution, GuardedSolution, LinalgError, SolveBranch, SymMatrix,
};
pub use zym_core::SimdMode;
