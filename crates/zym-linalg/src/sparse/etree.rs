//! Static elimination-slot compiler.
//!
//! The sparsity pattern of a circuit MNA matrix is invariant across almost all
//! frequency/prime evaluation points. [`compile_sparse_lu`] performs symbolic
//! LU once, assigns a fixed slot to every nonzero of `L` and `U` (including
//! fill), and emits a flat, branch-free [`SparseElimOp`] schedule. The same
//! plan is then replayed for every `(prime, frequency)` instance without any
//! dynamic indexing or pivot search.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

/// One symbolic elimination step for a single lower-triangular factor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseElimOp {
    /// Slot of `U[k][k]`, the pivot.
    pub piv_diag_slot: usize,
    /// Slot of `L[i][k]`, which stores the multiplicative factor.
    pub factor_slot: usize,
    /// Range in `SparseLuPlan::src_slots` of `U[k][c]` for `c > k`.
    pub src_row_slots: Range<usize>,
    /// Range in `SparseLuPlan::dst_slots` of the matching `U[i][c]`.
    pub dst_row_slots: Range<usize>,
    /// Pivot row index `k`.
    pub pivot_row: usize,
    /// Target row index `i`.
    pub dst_row: usize,
}

/// A compiled straight-line sparse LU schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseLuPlan {
    pub n: usize,
    pub n_slots: usize,
    pub ops: Vec<SparseElimOp>,
    pub src_slots: Vec<usize>,
    pub dst_slots: Vec<usize>,
    /// `ops[range]` belong to one pivot.
    pub pivot_ops: Vec<Range<usize>>,
    /// Diagonals `U[k][k]` in pivot order.
    pub pivot_slots: Vec<usize>,
    /// Back-substitution pattern: `(column, slot)` for `c > row`.
    pub u_rows: Vec<Vec<(usize, usize)>>,
    /// `(original_row, original_col, slot)` for every input nonzero.
    pub input_map: Vec<(usize, usize, usize)>,
    pub row_perm: Vec<usize>,
    pub col_perm: Vec<usize>,
    /// Whether `row_perm * col_perm` is an odd permutation.
    pub odd_permutation: bool,
    pub fill: usize,
}

/// Result of replaying a plan modulo a prime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseSolveMod {
    /// Solution in the original (unpermuted) column order.
    pub x: Vec<u64>,
    pub det: u64,
}

/// Reusable work buffers for replaying a plan without per-point allocation.
#[derive(Clone, Debug)]
pub struct SparseSolveScratch {
    vals: Vec<u64>,
    rhs: Vec<u64>,
    x_perm: Vec<u64>,
    /// Solution in the original column order.
    pub x: Vec<u64>,
    /// Determinant of the (unpermuted) matrix modulo `p`.
    pub det: u64,
}

impl SparseSolveScratch {
    pub fn new(n: usize) -> Self {
        Self {
            vals: Vec::with_capacity(n * 4),
            rhs: Vec::with_capacity(n),
            x_perm: vec![0; n],
            x: vec![0; n],
            det: 0,
        }
    }
}

impl SparseLuPlan {
    /// Replays the compiled schedule modulo `p`.
    ///
    /// `entries(r, c)` must return the evaluated matrix entry for every
    /// structurally nonzero position `(r, c)` in the original matrix. Returns
    /// `None` when a numerical pivot vanishes (the caller must retry with a
    /// shifted evaluation base or a different prime).
    pub fn solve_mod(
        &self,
        entries: impl Fn(usize, usize) -> u64,
        rhs_orig: &[u64],
        p: u64,
    ) -> Option<SparseSolveMod> {
        let mut scratch = SparseSolveScratch::new(self.n);
        self.solve_mod_into(entries, rhs_orig, p, &mut scratch)?;
        Some(SparseSolveMod {
            x: std::mem::take(&mut scratch.x),
            det: scratch.det,
        })
    }

    /// Allocation-free variant of [`SparseLuPlan::solve_mod`].
    ///
    /// On success the solution is in `scratch.x` and the determinant in
    /// `scratch.det`; on a vanishing pivot the scratch contents are
    /// unspecified and `None` is returned.
    pub fn solve_mod_into(
        &self,
        entries: impl Fn(usize, usize) -> u64,
        rhs_orig: &[u64],
        p: u64,
        scratch: &mut SparseSolveScratch,
    ) -> Option<()> {
        let n = self.n;
        assert_eq!(rhs_orig.len(), n, "rhs length mismatch");
        scratch.vals.clear();
        scratch.vals.resize(self.n_slots, 0);
        for &(r, c, slot) in &self.input_map {
            scratch.vals[slot] = entries(r, c) % p;
        }
        scratch.rhs.clear();
        scratch.rhs.resize(n, 0);
        for k in 0..n {
            scratch.rhs[k] = rhs_orig[self.row_perm[k]] % p;
        }

        let vals = &mut scratch.vals;
        let rhs = &mut scratch.rhs;
        // Division-free Möller–Granlund arithmetic in the O(nnz * fill) hot
        // loop; `p` is prime in every call site, so non-zero pivots are
        // invertible.
        let m = zym_core::Nmod::new(p);
        let mut det = 1u64;
        for (group_idx, group) in self.pivot_ops.iter().enumerate() {
            let piv_slot = self.pivot_slots[group_idx];
            let piv = vals[piv_slot];
            if piv == 0 {
                return None;
            }
            det = m.mul(det, piv);
            let inv = m.pow(piv, p - 2);
            for op in &self.ops[group.clone()] {
                let factor = m.mul(vals[op.factor_slot], inv);
                vals[op.factor_slot] = factor;
                for (s, d) in op.src_row_slots.clone().zip(op.dst_row_slots.clone()) {
                    let src = self.src_slots[s];
                    let dst = self.dst_slots[d];
                    vals[dst] = m.sub(vals[dst], m.mul(factor, vals[src]));
                }
                rhs[op.dst_row] = m.sub(rhs[op.dst_row], m.mul(factor, rhs[op.pivot_row]));
            }
        }
        if self.odd_permutation {
            det = m.neg(det);
        }

        scratch.x_perm.clear();
        scratch.x_perm.resize(n, 0);
        let x_perm = &mut scratch.x_perm;
        for i in (0..n).rev() {
            let mut acc = rhs[i];
            for &(c, slot) in &self.u_rows[i] {
                acc = m.sub(acc, m.mul(vals[slot], x_perm[c]));
            }
            let diag = vals[self.pivot_slots[i]];
            if diag == 0 {
                return None;
            }
            x_perm[i] = m.mul(acc, m.pow(diag, p - 2));
        }
        scratch.x.clear();
        scratch.x.resize(n, 0);
        for (k, &c) in self.col_perm.iter().enumerate() {
            scratch.x[c] = x_perm[k];
        }
        scratch.det = det;
        Some(())
    }

    /// Groups elimination ops by destination row (`dst_row`) in CSR form
    /// `(l_off, l_op)` for zero-allocation `L^T` transpose substitution.
    pub fn build_l_groups(&self) -> (Vec<u32>, Vec<u32>) {
        let n = self.n;
        let mut off = vec![0u32; n + 1];
        for op in &self.ops {
            off[op.dst_row + 1] += 1;
        }
        for i in 0..n {
            off[i + 1] += off[i];
        }
        let mut cursor = off.clone();
        let mut l_op = vec![0u32; self.ops.len()];
        for (index, op) in self.ops.iter().enumerate() {
            let pos = cursor[op.dst_row] as usize;
            l_op[pos] = index as u32;
            cursor[op.dst_row] += 1;
        }
        (off, l_op)
    }

    /// Flattens `self.u_rows` into CSR arrays `(u_off, u_col, u_slot)`.
    pub fn build_u_csr(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let n = self.n;
        let mut u_off = Vec::with_capacity(n + 1);
        let total: usize = self.u_rows.iter().map(|r| r.len()).sum();
        let mut u_col = Vec::with_capacity(total);
        let mut u_slot = Vec::with_capacity(total);
        u_off.push(0);
        for row in &self.u_rows {
            for &(c, slot) in row {
                u_col.push(c as u32);
                u_slot.push(slot as u32);
            }
            u_off.push(u_col.len() as u32);
        }
        (u_off, u_col, u_slot)
    }

    /// Zero-allocation in-place `f64` static-slot LU factorization.
    ///
    /// `vals` must have length `>= self.n_slots` and be pre-populated with
    /// matrix entries via `self.input_map` (with fill slots zeroed).
    /// `inv_pivots` must have length `>= self.n`. Returns `false` if any
    /// numerical pivot vanishes (`!is_finite() || abs() < 1e-300`), substituting
    /// `1.0` so no `NaN`/`Inf` is produced during the sweep.
    pub fn factor_f64_into(&self, vals: &mut [f64], inv_pivots: &mut [f64]) -> bool {
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= self.n);
        let mut ok = true;
        for (g, group) in self.pivot_ops.iter().enumerate() {
            let piv = vals[self.pivot_slots[g]];
            let safe = if piv.is_finite() && piv.abs() >= 1e-300 {
                piv
            } else {
                ok = false;
                1.0
            };
            let inv = 1.0 / safe;
            inv_pivots[g] = inv;
            for op in &self.ops[group.clone()] {
                let factor = vals[op.factor_slot] * inv;
                vals[op.factor_slot] = factor;
                for (s, d) in op.src_row_slots.clone().zip(op.dst_row_slots.clone()) {
                    let src = self.src_slots[s];
                    let dst = self.dst_slots[d];
                    vals[dst] -= factor * vals[src];
                }
            }
        }
        ok
    }

    /// Zero-allocation forward solve `A * x_orig = rhs_orig` reusing an
    /// existing `f64` LU factorization from [`Self::factor_f64_into`].
    ///
    /// `tmp` must have length `>= self.n`.
    pub fn solve_factored_f64_into(
        &self,
        vals: &[f64],
        inv_pivots: &[f64],
        rhs_orig: &[f64],
        x_orig: &mut [f64],
        tmp: &mut [f64],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(rhs_orig.len() >= n);
        debug_assert!(x_orig.len() >= n);
        debug_assert!(tmp.len() >= n);

        for k in 0..n {
            tmp[k] = rhs_orig[self.row_perm[k]];
        }
        for op in &self.ops {
            let factor = vals[op.factor_slot];
            tmp[op.dst_row] -= factor * tmp[op.pivot_row];
        }
        for i in (0..n).rev() {
            let mut acc = tmp[i];
            for &(c, slot) in &self.u_rows[i] {
                acc -= vals[slot] * tmp[c];
            }
            tmp[i] = acc * inv_pivots[i];
        }
        for (k, &c) in self.col_perm.iter().enumerate() {
            x_orig[c] = tmp[k];
        }
    }

    /// Zero-allocation transpose solve `A^T * out_orig = rhs_orig` reusing an
    /// existing `f64` LU factorization and CSR `L`-groups from
    /// [`Self::build_l_groups`].
    ///
    /// `tmp` must have length `>= self.n`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_transpose_into(
        &self,
        vals: &[f64],
        inv_pivots: &[f64],
        l_off: &[u32],
        l_op: &[u32],
        rhs_orig: &[f64],
        out_orig: &mut [f64],
        tmp: &mut [f64],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(l_off.len() >= n + 1);
        debug_assert!(rhs_orig.len() >= n);
        debug_assert!(out_orig.len() >= n);
        debug_assert!(tmp.len() >= n);

        for k in 0..n {
            tmp[k] = rhs_orig[self.col_perm[k]];
        }
        // Forward substitution on U^T.
        for k in 0..n {
            let z = tmp[k] * inv_pivots[k];
            tmp[k] = z;
            for &(c, slot) in &self.u_rows[k] {
                tmp[c] -= vals[slot] * z;
            }
        }
        // Backward substitution on L^T.
        for i in (0..n).rev() {
            let y = tmp[i];
            let start = l_off[i] as usize;
            let end = l_off[i + 1] as usize;
            for &op_idx in &l_op[start..end] {
                let op = &self.ops[op_idx as usize];
                tmp[op.pivot_row] -= vals[op.factor_slot] * y;
            }
        }
        for (k, &r) in self.row_perm.iter().enumerate() {
            out_orig[r] = tmp[k];
        }
    }

    /// Zero-allocation in-place complex `[re, im]` static-slot LU factorization
    /// using Smith's overflow-safe reciprocal.
    pub fn factor_complex_into(&self, vals: &mut [[f64; 2]], inv_pivots: &mut [[f64; 2]]) -> bool {
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= self.n);
        let mut ok = true;
        for (g, group) in self.pivot_ops.iter().enumerate() {
            let piv = vals[self.pivot_slots[g]];
            let (inv, good) = complex_recip_smith(piv);
            if !good {
                ok = false;
            }
            inv_pivots[g] = inv;
            for op in &self.ops[group.clone()] {
                let factor = complex_mul(vals[op.factor_slot], inv);
                vals[op.factor_slot] = factor;
                for (s, d) in op.src_row_slots.clone().zip(op.dst_row_slots.clone()) {
                    let src = self.src_slots[s];
                    let dst = self.dst_slots[d];
                    let prod = complex_mul(factor, vals[src]);
                    vals[dst][0] -= prod[0];
                    vals[dst][1] -= prod[1];
                }
            }
        }
        ok
    }

    /// Zero-allocation complex forward solve `A * x_orig = rhs_orig` reusing
    /// an existing factorization from [`Self::factor_complex_into`].
    pub fn solve_factored_complex_into(
        &self,
        vals: &[[f64; 2]],
        inv_pivots: &[[f64; 2]],
        rhs_orig: &[[f64; 2]],
        x_orig: &mut [[f64; 2]],
        tmp: &mut [[f64; 2]],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(rhs_orig.len() >= n);
        debug_assert!(x_orig.len() >= n);
        debug_assert!(tmp.len() >= n);

        for k in 0..n {
            tmp[k] = rhs_orig[self.row_perm[k]];
        }
        for op in &self.ops {
            let prod = complex_mul(vals[op.factor_slot], tmp[op.pivot_row]);
            tmp[op.dst_row][0] -= prod[0];
            tmp[op.dst_row][1] -= prod[1];
        }
        for i in (0..n).rev() {
            let mut acc = tmp[i];
            for &(c, slot) in &self.u_rows[i] {
                let prod = complex_mul(vals[slot], tmp[c]);
                acc[0] -= prod[0];
                acc[1] -= prod[1];
            }
            tmp[i] = complex_mul(acc, inv_pivots[i]);
        }
        for (k, &c) in self.col_perm.iter().enumerate() {
            x_orig[c] = tmp[k];
        }
    }

    /// Zero-allocation unconjugated complex transpose solve
    /// `A^T * out_orig = rhs_orig` reusing an existing factorization from
    /// [`Self::factor_complex_into`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_transpose_complex_into(
        &self,
        vals: &[[f64; 2]],
        inv_pivots: &[[f64; 2]],
        l_off: &[u32],
        l_op: &[u32],
        rhs_orig: &[[f64; 2]],
        out_orig: &mut [[f64; 2]],
        tmp: &mut [[f64; 2]],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(l_off.len() >= n + 1);
        debug_assert!(rhs_orig.len() >= n);
        debug_assert!(out_orig.len() >= n);
        debug_assert!(tmp.len() >= n);

        for k in 0..n {
            tmp[k] = rhs_orig[self.col_perm[k]];
        }
        // Forward substitution on U^T.
        for k in 0..n {
            let z = complex_mul(tmp[k], inv_pivots[k]);
            tmp[k] = z;
            for &(c, slot) in &self.u_rows[k] {
                let prod = complex_mul(vals[slot], z);
                tmp[c][0] -= prod[0];
                tmp[c][1] -= prod[1];
            }
        }
        // Backward substitution on L^T.
        for i in (0..n).rev() {
            let y = tmp[i];
            let start = l_off[i] as usize;
            let end = l_off[i + 1] as usize;
            for &op_idx in &l_op[start..end] {
                let op = &self.ops[op_idx as usize];
                let prod = complex_mul(vals[op.factor_slot], y);
                tmp[op.pivot_row][0] -= prod[0];
                tmp[op.pivot_row][1] -= prod[1];
            }
        }
        for (k, &r) in self.row_perm.iter().enumerate() {
            out_orig[r] = tmp[k];
        }
    }

    /// Zero-allocation complex forward solve using pre-flattened U-CSR arrays
    /// directly in permuted coordinates (`rhs_perm` is overwritten in place and
    /// `x_perm[..n]` receives `A_perm^{-1} rhs_perm`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_factored_complex_perm_csr_into(
        &self,
        vals: &[[f64; 2]],
        inv_pivots: &[[f64; 2]],
        u_off: &[u32],
        u_col: &[u32],
        u_slot: &[u32],
        rhs_perm: &mut [[f64; 2]],
        x_perm: &mut [[f64; 2]],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(u_off.len() >= n + 1);
        debug_assert!(rhs_perm.len() >= n);
        debug_assert!(x_perm.len() >= n);

        for op in &self.ops {
            let prod = complex_mul(vals[op.factor_slot], rhs_perm[op.pivot_row]);
            rhs_perm[op.dst_row][0] -= prod[0];
            rhs_perm[op.dst_row][1] -= prod[1];
        }
        for i in (0..n).rev() {
            let mut acc = rhs_perm[i];
            let lo = u_off[i] as usize;
            let hi = u_off[i + 1] as usize;
            for idx in lo..hi {
                let c = u_col[idx] as usize;
                let slot = u_slot[idx] as usize;
                let prod = complex_mul(vals[slot], x_perm[c]);
                acc[0] -= prod[0];
                acc[1] -= prod[1];
            }
            x_perm[i] = complex_mul(acc, inv_pivots[i]);
        }
    }

    /// Zero-allocation unconjugated complex transpose solve using pre-flattened
    /// U-CSR and L-CSR arrays directly in permuted coordinates (`adj_perm` is
    /// overwritten in place: `A_perm^T * adj_out = adj_in`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_transpose_complex_perm_csr_into(
        &self,
        vals: &[[f64; 2]],
        inv_pivots: &[[f64; 2]],
        u_off: &[u32],
        u_col: &[u32],
        u_slot: &[u32],
        l_off: &[u32],
        l_op: &[u32],
        adj_perm: &mut [[f64; 2]],
    ) {
        let n = self.n;
        debug_assert!(vals.len() >= self.n_slots);
        debug_assert!(inv_pivots.len() >= n);
        debug_assert!(u_off.len() >= n + 1);
        debug_assert!(l_off.len() >= n + 1);
        debug_assert!(adj_perm.len() >= n);

        // Forward substitution on U^T.
        for k in 0..n {
            let w = complex_mul(adj_perm[k], inv_pivots[k]);
            adj_perm[k] = w;
            let lo = u_off[k] as usize;
            let hi = u_off[k + 1] as usize;
            for idx in lo..hi {
                let c = u_col[idx] as usize;
                let slot = u_slot[idx] as usize;
                let prod = complex_mul(vals[slot], w);
                adj_perm[c][0] -= prod[0];
                adj_perm[c][1] -= prod[1];
            }
        }
        // Backward substitution on L^T.
        for i in (0..n).rev() {
            let v = adj_perm[i];
            let lo = l_off[i] as usize;
            let hi = l_off[i + 1] as usize;
            for &op_idx in &l_op[lo..hi] {
                let op = &self.ops[op_idx as usize];
                let prod = complex_mul(vals[op.factor_slot], v);
                adj_perm[op.pivot_row][0] -= prod[0];
                adj_perm[op.pivot_row][1] -= prod[1];
            }
        }
    }
}

#[inline(always)]
fn complex_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn complex_recip_smith(z: [f64; 2]) -> ([f64; 2], bool) {
    let (ar, ai) = (z[0], z[1]);
    if !ar.is_finite() || !ai.is_finite() {
        return ([1.0, 0.0], false);
    }
    let abs_r = ar.abs();
    let abs_i = ai.abs();
    let amax = abs_r.max(abs_i);
    if amax == 0.0 {
        return ([1.0, 0.0], false);
    }
    if (1e-150..=1e150).contains(&amax) {
        let den = ar * ar + ai * ai;
        if den >= 1e-300 {
            let inv = 1.0 / den;
            return ([ar * inv, -ai * inv], true);
        }
    }
    if abs_r >= abs_i {
        let ratio = ai / ar;
        let denom = ar + ai * ratio;
        if denom == 0.0 || !denom.is_finite() {
            return ([1.0, 0.0], false);
        }
        ([1.0 / denom, -ratio / denom], true)
    } else {
        let ratio = ar / ai;
        let denom = ar * ratio + ai;
        if denom == 0.0 || !denom.is_finite() {
            return ([1.0, 0.0], false);
        }
        ([ratio / denom, -1.0 / denom], true)
    }
}

/// Compiles a sparse LU plan for a fixed pivot sequence.
pub fn compile_sparse_lu(
    pattern: &[BTreeSet<usize>],
    row_perm: &[usize],
    col_perm: &[usize],
) -> Option<SparseLuPlan> {
    let n = pattern.len();
    if row_perm.len() != n || col_perm.len() != n {
        return None;
    }
    let mut inv_row = vec![0usize; n];
    let mut inv_col = vec![0usize; n];
    for (k, &r) in row_perm.iter().enumerate() {
        inv_row[r] = k;
    }
    for (k, &c) in col_perm.iter().enumerate() {
        inv_col[c] = k;
    }
    let mut pats: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for r in 0..n {
        for &c in &pattern[r] {
            pats[inv_row[r]].insert(inv_col[c]);
        }
    }

    let mut slots: HashMap<(usize, usize), usize> = HashMap::new();
    let slot_of = |slots: &mut HashMap<(usize, usize), usize>, r: usize, c: usize| -> usize {
        if let Some(&s) = slots.get(&(r, c)) {
            return s;
        }
        let s = slots.len();
        slots.insert((r, c), s);
        s
    };

    // Materialise slots for all structural entries.
    for r in 0..n {
        for &c in &pats[r] {
            slot_of(&mut slots, r, c);
        }
    }

    let mut ops: Vec<SparseElimOp> = Vec::new();
    let mut src_slots: Vec<usize> = Vec::new();
    let mut dst_slots: Vec<usize> = Vec::new();
    let mut pivot_ops: Vec<Range<usize>> = Vec::new();
    let mut pivot_slots: Vec<usize> = Vec::new();
    let mut fill = 0usize;

    for k in 0..n {
        if !pats[k].contains(&k) {
            return None;
        }
        let piv_slot = slot_of(&mut slots, k, k);
        pivot_slots.push(piv_slot);
        let pivot_cols: Vec<usize> = pats[k].iter().copied().filter(|&c| c > k).collect();
        let affected: Vec<usize> = (k + 1..n).filter(|&i| pats[i].contains(&k)).collect();
        let start = ops.len();
        for i in affected {
            let factor_slot = slot_of(&mut slots, i, k);
            let src_start = src_slots.len();
            for &c in &pivot_cols {
                src_slots.push(slot_of(&mut slots, k, c));
            }
            let src_end = src_slots.len();
            let dst_start = dst_slots.len();
            for &c in &pivot_cols {
                if !pats[i].contains(&c) {
                    pats[i].insert(c);
                    fill += 1;
                }
                dst_slots.push(slot_of(&mut slots, i, c));
            }
            let dst_end = dst_slots.len();
            ops.push(SparseElimOp {
                piv_diag_slot: piv_slot,
                factor_slot,
                src_row_slots: src_start..src_end,
                dst_row_slots: dst_start..dst_end,
                pivot_row: k,
                dst_row: i,
            });
        }
        pivot_ops.push(start..ops.len());
    }

    let mut u_rows: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for r in 0..n {
        for &c in pats[r].iter().filter(|&&c| c > r) {
            u_rows[r].push((c, slot_of(&mut slots, r, c)));
        }
    }

    let mut input_map = Vec::with_capacity(pattern.iter().map(|s| s.len()).sum());
    for r in 0..n {
        for &c in &pattern[r] {
            let pr = inv_row[r];
            let pc = inv_col[c];
            input_map.push((r, c, slot_of(&mut slots, pr, pc)));
        }
    }
    input_map.zym_stable_by_key(|&(r, c, _)| (r, c));

    let odd_permutation = crate::sparse::ordering::permutation_odd(row_perm)
        ^ crate::sparse::ordering::permutation_odd(col_perm);
    Some(SparseLuPlan {
        n,
        n_slots: slots.len(),
        ops,
        src_slots,
        dst_slots,
        pivot_ops,
        pivot_slots,
        u_rows,
        input_map,
        row_perm: row_perm.to_vec(),
        col_perm: col_perm.to_vec(),
        odd_permutation,
        fill,
    })
}

/// Compiles a plan using a complete [`crate::sparse::ordering::Ordering`].
pub fn compile_with_ordering(
    pattern: &[BTreeSet<usize>],
    ordering: &crate::sparse::ordering::Ordering,
) -> Option<SparseLuPlan> {
    compile_sparse_lu(pattern, &ordering.row_perm, &ordering.col_perm)
}

use zym_core::sort::ZymSort;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::ordering::markowitz_order;

    #[test]
    fn f64_and_complex_factor_solve_and_transpose_match_dense() {
        // Non-symmetric 4x4 sparse matrix requiring row/col permutation (zeros on some diagonals)
        let n = 4usize;
        let dense = [
            [0.0, 2.5, -1.0, 0.0],
            [3.0, 0.0, 0.5, 4.0],
            [0.0, -1.5, 0.0, 2.0],
            [1.0, 0.0, 5.0, -2.5],
        ];
        let mut pattern = vec![BTreeSet::new(); n];
        for (r, row) in dense.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    pattern[r].insert(c);
                }
            }
        }
        let ord = markowitz_order(&pattern, n);
        let plan = compile_with_ordering(&pattern, &ord).expect("plan");
        let (l_off, l_op) = plan.build_l_groups();
        let (u_off, u_col, u_slot) = plan.build_u_csr();

        let mut vals = vec![0.0; plan.n_slots];
        for &(r, c, slot) in &plan.input_map {
            vals[slot] = dense[r][c];
        }
        let mut inv = vec![0.0; n];
        assert!(plan.factor_f64_into(&mut vals, &mut inv));

        let rhs = [1.2, -0.7, 3.4, 2.1];
        let mut x = vec![0.0; n];
        let mut tmp = vec![0.0; n];
        plan.solve_factored_f64_into(&vals, &inv, &rhs, &mut x, &mut tmp);
        for r in 0..n {
            let ax: f64 = (0..n).map(|c| dense[r][c] * x[c]).sum();
            assert!((ax - rhs[r]).abs() < 1e-12, "row {r}: {ax} != {}", rhs[r]);
        }

        let mut xt = vec![0.0; n];
        plan.solve_transpose_into(&vals, &inv, &l_off, &l_op, &rhs, &mut xt, &mut tmp);
        for r in 0..n {
            let atx: f64 = (0..n).map(|c| dense[c][r] * xt[c]).sum();
            assert!(
                (atx - rhs[r]).abs() < 1e-12,
                "t-row {r}: {atx} != {}",
                rhs[r]
            );
        }

        // Complex check
        let cdense: [[[f64; 2]; 4]; 4] = [
            [[0.0, 0.0], [2.5, 0.3], [-1.0, 0.4], [0.0, 0.0]],
            [[3.0, -0.5], [0.0, 0.0], [0.5, 0.2], [4.0, -1.1]],
            [[0.0, 0.0], [-1.5, 0.7], [0.0, 0.0], [2.0, 0.6]],
            [[1.0, 0.1], [0.0, 0.0], [5.0, -0.8], [-2.5, 0.9]],
        ];
        let mut cvals = vec![[0.0, 0.0]; plan.n_slots];
        for &(r, c, slot) in &plan.input_map {
            cvals[slot] = cdense[r][c];
        }
        let mut cinv = vec![[0.0, 0.0]; n];
        assert!(plan.factor_complex_into(&mut cvals, &mut cinv));

        let crhs = [[1.2, -0.3], [-0.7, 0.9], [3.4, 0.2], [2.1, -1.4]];
        let mut cx = vec![[0.0, 0.0]; n];
        let mut ctmp = vec![[0.0, 0.0]; n];
        plan.solve_factored_complex_into(&cvals, &cinv, &crhs, &mut cx, &mut ctmp);
        for r in 0..n {
            let mut sum = [0.0, 0.0];
            for c in 0..n {
                let p = complex_mul(cdense[r][c], cx[c]);
                sum[0] += p[0];
                sum[1] += p[1];
            }
            assert!((sum[0] - crhs[r][0]).abs() < 1e-12);
            assert!((sum[1] - crhs[r][1]).abs() < 1e-12);
        }

        let mut cxt = vec![[0.0, 0.0]; n];
        plan.solve_transpose_complex_into(&cvals, &cinv, &l_off, &l_op, &crhs, &mut cxt, &mut ctmp);
        for r in 0..n {
            let mut sum = [0.0, 0.0];
            for c in 0..n {
                let p = complex_mul(cdense[c][r], cxt[c]);
                sum[0] += p[0];
                sum[1] += p[1];
            }
            assert!((sum[0] - crhs[r][0]).abs() < 1e-12);
            assert!((sum[1] - crhs[r][1]).abs() < 1e-12);
        }

        // Flat perm-CSR complex forward + transpose check
        let mut rhs_perm = vec![[0.0, 0.0]; n];
        for (k, &r) in plan.row_perm.iter().enumerate() {
            rhs_perm[k] = crhs[r];
        }
        let mut x_perm = vec![[0.0, 0.0]; n];
        plan.solve_factored_complex_perm_csr_into(
            &cvals,
            &cinv,
            &u_off,
            &u_col,
            &u_slot,
            &mut rhs_perm,
            &mut x_perm,
        );
        for (k, &c) in plan.col_perm.iter().enumerate() {
            assert!((x_perm[k][0] - cx[c][0]).abs() < 1e-12);
            assert!((x_perm[k][1] - cx[c][1]).abs() < 1e-12);
        }

        let mut adj_perm = vec![[0.0, 0.0]; n];
        for (k, &c) in plan.col_perm.iter().enumerate() {
            adj_perm[k] = crhs[c];
        }
        plan.solve_transpose_complex_perm_csr_into(
            &cvals,
            &cinv,
            &u_off,
            &u_col,
            &u_slot,
            &l_off,
            &l_op,
            &mut adj_perm,
        );
        for (k, &r) in plan.row_perm.iter().enumerate() {
            assert!((adj_perm[k][0] - cxt[r][0]).abs() < 1e-12);
            assert!((adj_perm[k][1] - cxt[r][1]).abs() < 1e-12);
        }
    }
}
