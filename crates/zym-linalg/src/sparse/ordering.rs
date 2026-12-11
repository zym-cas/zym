//! Sparsity orderings for the circuit solver.
//!
//! * [`markowitz_order`] chooses the pivot `(i, j)` minimizing the Markowitz
//!   fill-in cost `(r_i - 1)(c_j - 1)` and returns both permutations.
//! * [`exact_min_degree_order`] is a textbook exact minimum-degree ordering
//!   (not SuiteSparse AMD): at each step it eliminates the active vertex of
//!   minimum current degree from the symmetrized adjacency graph, explicitly
//!   forming the clique among its remaining neighbours. Selecting the minimum
//!   and updating the graph costs `O(n^3)` in the worst case.
//!
//! The module deliberately keeps only these two orderings; the GPU-facing
//! static-slot compiler consumes the resulting permutations.

use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ordering {
    pub row_perm: Vec<usize>,
    pub col_perm: Vec<usize>,
    /// Number of fill-in entries created by the chosen pivot sequence.
    pub fill: usize,
}

impl Ordering {
    pub fn natural(n: usize) -> Self {
        Self {
            row_perm: (0..n).collect(),
            col_perm: (0..n).collect(),
            fill: 0,
        }
    }
}

/// Markowitz greedy pivot ordering.
///
/// At every step the remaining nonzero with the smallest
/// `(row_count - 1) * (col_count - 1)` is selected; the pivot row is then
/// added to every row sharing the pivot column, which is exactly the symbolic
/// elimination fill of an LU step.
pub fn markowitz_order(pattern: &[BTreeSet<usize>], ncols: usize) -> Ordering {
    let nrows = pattern.len();
    let mut row_sets: Vec<BTreeSet<usize>> = pattern.to_vec();
    let mut col_rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); ncols];
    for (r, cols) in row_sets.iter().enumerate() {
        for &c in cols {
            col_rows[c].insert(r);
        }
    }
    let mut row_active = vec![true; nrows];
    let mut col_active = vec![true; ncols];
    let mut row_perm = Vec::with_capacity(nrows.min(ncols));
    let mut col_perm = Vec::with_capacity(nrows.min(ncols));
    let mut fill = 0usize;

    for _ in 0..nrows.min(ncols) {
        let mut best: Option<(usize, usize, usize)> = None; // (cost, r, c)
        for r in 0..nrows {
            if !row_active[r] {
                continue;
            }
            let row_count = row_sets[r].iter().filter(|&&c| col_active[c]).count();
            let rc = row_count.saturating_sub(1);
            for &c in row_sets[r].iter().filter(|&&c| col_active[c]) {
                let col_count = col_rows[c].iter().filter(|&&rr| row_active[rr]).count();
                let cc = col_count.saturating_sub(1);
                let cost = rc * cc;
                let score = (cost, row_count + col_count, r * ncols + c);
                if best
                    .map(|(bc, br, bcc)| score < (bc, br, bcc))
                    .unwrap_or(true)
                {
                    best = Some((cost, r, c));
                }
            }
        }
        let Some((_, i, j)) = best else {
            break;
        };
        row_perm.push(i);
        col_perm.push(j);

        // Fill: every other row with a nonzero in column j receives the pivot
        // row's remaining pattern (symbolic LU).
        let pivot_cols: Vec<usize> = row_sets[i]
            .iter()
            .copied()
            .filter(|&c| c != j && col_active[c])
            .collect();
        let affected: Vec<usize> = col_rows[j].iter().copied().filter(|&r| r != i).collect();
        for r in affected {
            for &c in &pivot_cols {
                if row_sets[r].insert(c) {
                    col_rows[c].insert(r);
                    fill += 1;
                }
            }
        }

        row_active[i] = false;
        col_active[j] = false;
        for &c in row_sets[i].clone().iter() {
            col_rows[c].remove(&i);
        }
        for &r in col_rows[j].clone().iter() {
            row_sets[r].remove(&j);
        }
    }

    // Pad structurally deficient matrices with the remaining indices.
    for r in 0..nrows {
        if row_active[r] {
            row_perm.push(r);
        }
    }
    for c in 0..ncols {
        if col_active[c] {
            col_perm.push(c);
        }
    }
    Ordering {
        row_perm,
        col_perm,
        fill,
    }
}

/// Symbolic fill of a fixed pivot sequence (`row_perm[k]`, `col_perm[k]`).
pub fn fill_for_order(
    pattern: &[BTreeSet<usize>],
    row_perm: &[usize],
    col_perm: &[usize],
) -> usize {
    let nrows = pattern.len();
    let ncols = pattern
        .iter()
        .map(|s| s.iter().copied().max().map(|m| m + 1).unwrap_or(0))
        .max()
        .unwrap_or(0);
    let mut row_sets: Vec<BTreeSet<usize>> = pattern.to_vec();
    let mut row_active = vec![true; nrows];
    let mut col_active = vec![true; ncols];
    let mut fill = 0usize;
    for k in 0..row_perm.len().min(col_perm.len()) {
        let i = row_perm[k];
        let j = col_perm[k];
        if i >= nrows || j >= ncols || !row_sets[i].contains(&j) {
            continue;
        }
        let pivot_cols: Vec<usize> = row_sets[i]
            .iter()
            .copied()
            .filter(|&c| c != j && col_active[c])
            .collect();
        for r in 0..nrows {
            if r == i || !row_active[r] || !row_sets[r].contains(&j) {
                continue;
            }
            for &c in &pivot_cols {
                if row_sets[r].insert(c) {
                    fill += 1;
                }
            }
        }
        row_active[i] = false;
        col_active[j] = false;
    }
    fill
}

/// Exact minimum-degree ordering on the symmetrized pattern.
///
/// This is the textbook greedy algorithm, not SuiteSparse AMD: it repeatedly
/// picks the active vertex with the smallest current degree, then makes its
/// remaining neighbours a clique. Each step costs `O(n^2)` in the worst case,
/// for `O(n^3)` overall.
pub fn exact_min_degree_order(pattern: &[BTreeSet<usize>]) -> Vec<usize> {
    let n = pattern.len();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (r, cols) in pattern.iter().enumerate() {
        for &c in cols {
            if c < n && c != r {
                adj[r].insert(c);
                adj[c].insert(r);
            }
        }
    }
    let mut active = vec![true; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let Some(v) = (0..n)
            .filter(|&v| active[v])
            .min_by_key(|&v| (adj[v].iter().filter(|&&u| active[u]).count(), v))
        else {
            break;
        };
        order.push(v);
        active[v] = false;
        let neighbors: Vec<usize> = adj[v].iter().copied().filter(|&u| active[u]).collect();
        for i in 0..neighbors.len() {
            for j in i + 1..neighbors.len() {
                let (a, b) = (neighbors[i], neighbors[j]);
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
        for &u in &neighbors {
            adj[u].remove(&v);
        }
    }
    order
}

/// Parity of a permutation (`true` for odd).
pub fn permutation_odd(perm: &[usize]) -> bool {
    let n = perm.len();
    let mut seen = vec![false; n];
    let mut odd = false;
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut len = 0usize;
        let mut cur = start;
        while !seen[cur] {
            seen[cur] = true;
            cur = perm[cur];
            len += 1;
        }
        if len % 2 == 0 {
            odd = !odd;
        }
    }
    odd
}

/// Markowitz ordering that refuses to pivot on purely nonlinear off-diagonal
/// entries.
///
/// A static LU pivot must be structurally non-zero **for every** Newton iterate.
/// Linear stamps (resistor/conductance values, `Vsrc`/`Inductor` `±1`
/// incidences) and the voltage-node diagonals satisfy that. A MOSFET's
/// off-diagonal transconductance slot does not: at `x = 0` every device has
/// `V_ds = 0`, so `g_m` is identically `0` and the factorisation divides by
/// zero — even when `J + g * I_v` is diagonally dominant and perfectly
/// nonsingular.
///
/// `safe` holds the `(row, col)` pairs that may be pivots. The matching phase
/// runs Markowitz restricted to `safe`; the fill phase then runs on the full
/// pattern with those pivots fixed. Returns `None` when `safe` admits no
/// complete transversal, so the caller can fall back to the unconstrained
/// ordering.
pub fn safe_pivot_order(
    pattern: &[BTreeSet<usize>],
    ncols: usize,
    safe: &[BTreeSet<usize>],
) -> Option<Ordering> {
    let nrows = pattern.len();
    if safe.len() != nrows {
        return None;
    }
    // Markowitz over the restricted pattern, but keep the *full* pattern for
    // the fill computation so the resulting factorisation covers every entry.
    let mut row_sets: Vec<BTreeSet<usize>> = safe.to_vec();
    let mut col_rows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); ncols];
    for (r, cols) in row_sets.iter().enumerate() {
        for &c in cols {
            col_rows[c].insert(r);
        }
    }
    // Working copy of the full pattern, used only to accumulate fill.
    let mut full: Vec<BTreeSet<usize>> = pattern.to_vec();

    let mut row_active = vec![true; nrows];
    let mut col_active = vec![true; ncols];
    let mut row_perm = Vec::with_capacity(nrows.min(ncols));
    let mut col_perm = Vec::with_capacity(nrows.min(ncols));
    let mut fill = 0usize;

    for _ in 0..nrows.min(ncols) {
        let mut best: Option<(usize, usize, usize)> = None;
        for r in 0..nrows {
            if !row_active[r] {
                continue;
            }
            let row_count = row_sets[r].iter().filter(|&&c| col_active[c]).count();
            let rc = row_count.saturating_sub(1);
            for &c in row_sets[r].iter().filter(|&&c| col_active[c]) {
                let col_count = col_rows[c].iter().filter(|&&rr| row_active[rr]).count();
                let cc = col_count.saturating_sub(1);
                let cost = rc * cc;
                let score = (cost, row_count + col_count, r * ncols + c);
                if best
                    .map(|(bc, br, bcc)| score < (bc, br, bcc))
                    .unwrap_or(true)
                {
                    best = Some((cost, r, c));
                }
            }
        }
        let Some((_, i, j)) = best else {
            // No safe pivot left: refuse rather than silently choosing an
            // unsafe one.
            return None;
        };
        row_perm.push(i);
        col_perm.push(j);

        // Symbolic fill on the full pattern, exactly as `markowitz_order`.
        let pivot_cols: Vec<usize> = full[i]
            .iter()
            .copied()
            .filter(|&c| c != j && col_active[c])
            .collect();
        let affected: Vec<usize> = full
            .iter()
            .enumerate()
            .filter(|(_, cols)| cols.contains(&j))
            .map(|(r, _)| r)
            .filter(|&r| r != i && row_active[r])
            .collect();
        for r in affected {
            for &c in &pivot_cols {
                if full[r].insert(c) {
                    fill += 1;
                }
            }
        }

        row_active[i] = false;
        col_active[j] = false;
        for &c in row_sets[i].clone().iter() {
            col_rows[c].remove(&i);
        }
        for &r in col_rows[j].clone().iter() {
            row_sets[r].remove(&j);
        }
    }

    for r in 0..nrows {
        if row_active[r] {
            row_perm.push(r);
        }
    }
    for c in 0..ncols {
        if col_active[c] {
            col_perm.push(c);
        }
    }
    if row_perm.len() != nrows || col_perm.len() != ncols {
        return None;
    }
    Some(Ordering {
        row_perm,
        col_perm,
        fill,
    })
}
