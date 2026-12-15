//! Sparse circuit MNA pipeline: CSR storage, Markowitz and exact
//! minimum-degree ordering, static elimination-slot compilation, and the
//! symbolic transfer-function solver.

pub mod csr;
pub mod etree;
pub mod mna_simd;
pub mod mna_solver;
pub mod ordering;
pub mod spoly;

pub use csr::{Coeff8Csr, CsrMatrix, ExprIdCsr, SPolyCsr};
pub use etree::{
    compile_sparse_lu, compile_with_ordering, SparseElimOp, SparseLuPlan, SparseSolveMod,
    SparseSolveScratch,
};
pub use mna_simd::{mod_mna_simd_mode, mod_mna_width, set_mod_mna_simd_mode};
pub use mna_solver::{
    solve_transfer_function, solve_transfer_function_with_report, solve_with_plan,
    solve_with_plan_cached, FourierPlan, MnaError, MnaPlan, MnaReport, MnaSystem, TransferFunction,
};
pub use ordering::{
    exact_min_degree_order, fill_for_order, markowitz_order, permutation_odd, safe_pivot_order,
    Ordering,
};
pub use spoly::SPoly;
