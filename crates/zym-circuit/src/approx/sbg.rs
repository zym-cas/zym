//! Stage-2 Topology-Level SBG Pre-Pruning, Graph Pre-Elimination &
//! Minimal-Node Symbolic Transpose Solver.
//!
//! Never expands full-circuit symbolic equations before pruning:
//! 1. Collapses AC-grounded independent DC voltage sources.
//! 2. Ranks prunable elements/groups ascending by normalized adjoint sensitivity.
//! 3. Uses Union-Find connectivity + fast dense complex LU (`< 10 us`/trial)
//!    to binary-search the longest droppable prefix within `sbg_error_fraction * max_rel_error`
//!    and `<= max_reduced_nodes`.
//! 4. Folds parallel branches (`ExtKind::Parallel`), eliminates degree-1 dangling
//!    nodes and degree-2 passive series nodes on the integer adjacency list.
//! 5. Runs **one** symbolic transpose solve `Y_red^T(s) z(s) = e_out` inside the
//!    caller's temporary `work_arena`.

use std::collections::{BTreeMap, HashSet};

use zym_core::{Arena, ExprId, ExtKind, ExtNode, RegionKind, SymbolId};
use zym_linalg::SymMatrix;

use super::report::{rel_err_f64, DropStage, DroppedTerm, SensitivityEntry};
use crate::CircuitError;

/// One small-signal linear element in the pre-symbolic reduction graph.
#[derive(Clone, Debug)]
pub(crate) enum SmallSignalKind {
    /// `R` between `(p, n)` stamped as `1/R` (`val = R > 0`).
    Resistor { p: u32, n: u32 },
    /// `G` between `(p, n)` stamped as `G` (`val = G`).
    Conductance { p: u32, n: u32 },
    /// `C` between `(p, n)` stamped as `s*C` (`val = C >= 0`).
    Capacitor { p: u32, n: u32 },
    /// `L` between `(p, n)` stamped with an auxiliary branch (`val = L > 0`).
    Inductor { p: u32, n: u32 },
    /// `VCCS` pushing `gm * (V(ctrl_p) - V(ctrl_n))` from `out_p` to `out_n`.
    Vccs {
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
    },
    /// Independent AC voltage source (`V(p) - V(n) = val`).
    Vsrc { p: u32, n: u32 },
    /// Independent AC current source pushing `val` from `n` to `p` internally.
    Isrc { p: u32, n: u32 },
}

/// One element entry in [`SmallSignalGraph`].
#[derive(Clone, Debug)]
pub(crate) struct SmallSignalElement {
    pub name: String,
    pub kind: SmallSignalKind,
    pub numeric_val: f64,
    pub sym: ExprId,
    pub prunable: bool,
    /// Matched elements sharing `Some(group_id)` are pruned or kept atomically.
    pub group_id: Option<u32>,
    /// Normalized sensitivity `|S_e|` or fractional contribution share.
    pub sensitivity: f64,
}

/// Compact integer-node small-signal graph (`0 = GND`, `1..=n_nodes`).
#[derive(Clone, Debug)]
pub(crate) struct SmallSignalGraph {
    pub n_nodes: u32,
    pub elements: Vec<SmallSignalElement>,
}

/// Result of Stage-2 SBG + Graph Pre-Elimination.
#[derive(Clone, Debug)]
pub(crate) struct ReducedSmallSignal {
    pub graph: SmallSignalGraph,
    /// Mapping from original node id -> reduced compact node id (`0 = GND`, `u32::MAX` if removed).
    pub node_map: Vec<u32>,
    pub dropped_terms: Vec<DroppedTerm>,
    pub sensitivity_ranking: Vec<SensitivityEntry>,
}

/// Solution of `Y_red^T(s) z(s) = e_out` in `work_arena` (plus pure-DC `s = 0` solution).
#[derive(Clone, Debug)]
pub(crate) struct SymbolicTransposeSolution {
    /// Common denominator `det(Y_red)` when `z_num` was extracted without division,
    /// or `ExprId::ONE` when denominators are already reduced.
    pub det_sym: ExprId,
    /// Common DC denominator `det(Y_red(0))` for `z_dc_num` / `b_in_dc`.
    pub det_dc_sym: ExprId,
    /// Numerator expressions `z_num[u]` for compact unknown `u` (`z[u] = z_num[u] / det_sym`).
    pub z_num: Vec<ExprId>,
    /// Numerator expressions `z_dc_num[u]` evaluated directly from the `s = 0` matrix `Y_red(0)^T`.
    pub z_dc_num: Vec<ExprId>,
    /// Mapping from original node id -> compact unknown index (`None` if GND or eliminated).
    pub node_to_unk: Vec<Option<usize>>,
    /// Input excitation vector `b_in` over compact unknowns (for `H = z^T b_in`).
    pub b_in: Vec<ExprId>,
    /// Input excitation vector `b_in_dc` over compact unknowns for the `s = 0` matrix.
    pub b_in_dc: Vec<ExprId>,
}

// ----------------------------------------------------------------------
// Union-Find helper
// ----------------------------------------------------------------------

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb as usize] = ra;
        }
    }
}

/// Reusable scratch workspace for masked numeric SBG trials (avoids per-trial `Vec` allocs).
struct SbgEvalScratch {
    active_nodes: Vec<u32>,
    node_seen: Vec<bool>,
    node_to_unk: Vec<usize>,
    mat: Vec<[f64; 2]>,
    rhs: Vec<[f64; 2]>,
    uf_parent: Vec<u32>,
}

impl SbgEvalScratch {
    fn new(n_nodes: u32) -> Self {
        let cap = (n_nodes + 1) as usize;
        Self {
            active_nodes: Vec::with_capacity(cap),
            node_seen: vec![false; cap],
            node_to_unk: vec![usize::MAX; cap],
            mat: Vec::new(),
            rhs: Vec::new(),
            uf_parent: vec![0; cap],
        }
    }
}

impl SmallSignalGraph {
    pub fn new(n_nodes: u32) -> Self {
        Self {
            n_nodes,
            elements: Vec::new(),
        }
    }

    /// Collapses non-excitation independent `Vsrc` branches (`V(p) - V(n) = 0` in AC)
    /// by merging `p` and `n` (merging to `0` whenever either terminal is GND).
    /// Returns `(node_map, remapped_keep_src_elem)`.
    pub fn collapse_ac_ground_vsrcs(
        &mut self,
        keep_src_elem: Option<usize>,
    ) -> (Vec<u32>, Option<usize>) {
        let n = (self.n_nodes + 1) as usize;
        let mut uf = UnionFind::new(n);
        let mut remove = vec![false; self.elements.len()];
        for (idx, el) in self.elements.iter().enumerate() {
            if Some(idx) == keep_src_elem {
                continue;
            }
            if let SmallSignalKind::Vsrc { p, n: q } = el.kind {
                let rp = uf.find(p);
                let rq = uf.find(q);
                if rp != rq {
                    // Always keep GND (0) as root if present.
                    if rp == 0 {
                        uf.parent[rq as usize] = 0;
                    } else if rq == 0 {
                        uf.parent[rp as usize] = 0;
                    } else {
                        uf.union(rp, rq);
                    }
                }
                remove[idx] = true;
            }
        }
        let mut map = vec![0u32; n];
        for i in 0..n {
            map[i] = uf.find(i as u32);
        }
        let mut new_elems = Vec::with_capacity(self.elements.len());
        let mut new_keep = None;
        for (idx, mut el) in self.elements.drain(..).enumerate() {
            if remove[idx] {
                continue;
            }
            remap_element_nodes(&mut el.kind, &map);
            if !is_self_short(&el.kind) {
                if Some(idx) == keep_src_elem {
                    new_keep = Some(new_elems.len());
                }
                new_elems.push(el);
            }
        }
        self.elements = new_elems;
        (map, new_keep)
    }

    /// Evaluates the small-signal transfer `H(j*omega)` numerically at `omegas`
    /// using a compact dense complex LU over active unknowns.
    #[allow(dead_code)]
    pub fn eval_numeric_transfer(
        &self,
        omegas: &[f64],
        out_p: u32,
        out_n: u32,
        source_idx: usize,
    ) -> Result<(Vec<[f64; 2]>, f64), CircuitError> {
        self.eval_numeric_transfer_masked(omegas, out_p, out_n, source_idx, &[])
    }

    /// Evaluates `H(j*omega)` while skipping elements with `drop_mask[idx] == true`
    /// with zero graph/element/String cloning.
    pub fn eval_numeric_transfer_masked(
        &self,
        omegas: &[f64],
        out_p: u32,
        out_n: u32,
        source_idx: usize,
        drop_mask: &[bool],
    ) -> Result<(Vec<[f64; 2]>, f64), CircuitError> {
        let mut scratch = SbgEvalScratch::new(self.n_nodes);
        self.eval_numeric_transfer_masked_with_scratch(
            omegas,
            out_p,
            out_n,
            source_idx,
            drop_mask,
            &mut scratch,
        )
    }

    fn eval_numeric_transfer_masked_with_scratch(
        &self,
        omegas: &[f64],
        out_p: u32,
        out_n: u32,
        source_idx: usize,
        drop_mask: &[bool],
        scratch: &mut SbgEvalScratch,
    ) -> Result<(Vec<[f64; 2]>, f64), CircuitError> {
        if drop_mask.get(source_idx).copied().unwrap_or(false) {
            return Err(CircuitError::Empty);
        }
        scratch.active_nodes.clear();
        let seen_len = (self.n_nodes + 1) as usize;
        scratch.node_seen.resize(seen_len, false);
        scratch.node_seen.fill(false);
        scratch.node_to_unk.resize(seen_len, usize::MAX);
        scratch.node_to_unk.fill(usize::MAX);
        let mark_node = |nd: u32, node_seen: &mut [bool], active_nodes: &mut Vec<u32>| {
            if nd != 0 && (nd as usize) < node_seen.len() && !node_seen[nd as usize] {
                node_seen[nd as usize] = true;
                active_nodes.push(nd);
            }
        };
        if out_p != 0 {
            mark_node(out_p, &mut scratch.node_seen, &mut scratch.active_nodes);
        }
        if out_n != 0 {
            mark_node(out_n, &mut scratch.node_seen, &mut scratch.active_nodes);
        }
        let mut n_branches = 0usize;
        for (idx, el) in self.elements.iter().enumerate() {
            if drop_mask.get(idx).copied().unwrap_or(false) {
                continue;
            }
            match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n } => {
                    mark_node(p, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(n, &mut scratch.node_seen, &mut scratch.active_nodes);
                }
                SmallSignalKind::Inductor { p, n } | SmallSignalKind::Vsrc { p, n } => {
                    mark_node(p, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(n, &mut scratch.node_seen, &mut scratch.active_nodes);
                    n_branches += 1;
                }
                SmallSignalKind::Vccs {
                    out_p,
                    out_n,
                    ctrl_p,
                    ctrl_n,
                } => {
                    mark_node(out_p, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(out_n, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(ctrl_p, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(ctrl_n, &mut scratch.node_seen, &mut scratch.active_nodes);
                }
                SmallSignalKind::Isrc { p, n } => {
                    mark_node(p, &mut scratch.node_seen, &mut scratch.active_nodes);
                    mark_node(n, &mut scratch.node_seen, &mut scratch.active_nodes);
                }
            }
        }
        scratch.active_nodes.sort_unstable();
        for (i, &nd) in scratch.active_nodes.iter().enumerate() {
            scratch.node_to_unk[nd as usize] = i;
        }
        let n_node_unk = scratch.active_nodes.len();
        let n_unk = n_node_unk + n_branches;
        if n_unk == 0 {
            return Err(CircuitError::Empty);
        }

        let mut results = Vec::with_capacity(omegas.len());
        let mut min_pivot = f64::INFINITY;
        let node_to_unk = &scratch.node_to_unk;
        scratch.mat.resize(n_unk * n_unk, [0.0, 0.0]);
        scratch.rhs.resize(n_unk, [0.0, 0.0]);
        let mat = &mut scratch.mat[..n_unk * n_unk];
        let rhs = &mut scratch.rhs[..n_unk];

        for &w in omegas {
            mat.fill([0.0, 0.0]);
            rhs.fill([0.0, 0.0]);
            // Tiny gmin on voltage node diagonals guards against ideal DC-isolated capacitive nodes.
            for i in 0..n_node_unk {
                mat[i * n_unk + i][0] += 1e-15;
            }
            let mut br_cur = n_node_unk;
            for (idx, el) in self.elements.iter().enumerate() {
                if drop_mask.get(idx).copied().unwrap_or(false) {
                    continue;
                }
                let is_src = idx == source_idx;
                match el.kind {
                    SmallSignalKind::Resistor { p, n } => {
                        if el.numeric_val.abs() > 0.0 {
                            stamp_dense_admittance(
                                mat,
                                n_unk,
                                node_to_unk,
                                p,
                                n,
                                [1.0 / el.numeric_val, 0.0],
                            );
                        }
                    }
                    SmallSignalKind::Conductance { p, n } => {
                        stamp_dense_admittance(
                            mat,
                            n_unk,
                            node_to_unk,
                            p,
                            n,
                            [el.numeric_val, 0.0],
                        );
                    }
                    SmallSignalKind::Capacitor { p, n } => {
                        stamp_dense_admittance(
                            mat,
                            n_unk,
                            node_to_unk,
                            p,
                            n,
                            [0.0, w * el.numeric_val],
                        );
                    }
                    SmallSignalKind::Inductor { p, n } => {
                        let b = br_cur;
                        br_cur += 1;
                        if p != 0 {
                            let up = node_to_unk[p as usize];
                            mat[up * n_unk + b][0] += 1.0;
                            mat[b * n_unk + up][0] += 1.0;
                        }
                        if n != 0 {
                            let un = node_to_unk[n as usize];
                            mat[un * n_unk + b][0] -= 1.0;
                            mat[b * n_unk + un][0] -= 1.0;
                        }
                        mat[b * n_unk + b][1] -= w * el.numeric_val;
                    }
                    SmallSignalKind::Vccs {
                        out_p: op,
                        out_n: on,
                        ctrl_p: cp,
                        ctrl_n: cn,
                    } => {
                        let g = el.numeric_val;
                        for (ro, s_out) in [(op, 1.0), (on, -1.0)] {
                            if ro == 0 {
                                continue;
                            }
                            let r = node_to_unk[ro as usize];
                            for (co, s_in) in [(cp, 1.0), (cn, -1.0)] {
                                if co == 0 {
                                    continue;
                                }
                                let c = node_to_unk[co as usize];
                                mat[r * n_unk + c][0] += s_out * s_in * g;
                            }
                        }
                    }
                    SmallSignalKind::Vsrc { p, n } => {
                        let b = br_cur;
                        br_cur += 1;
                        if p != 0 {
                            let up = node_to_unk[p as usize];
                            mat[up * n_unk + b][0] += 1.0;
                            mat[b * n_unk + up][0] += 1.0;
                        }
                        if n != 0 {
                            let un = node_to_unk[n as usize];
                            mat[un * n_unk + b][0] -= 1.0;
                            mat[b * n_unk + un][0] -= 1.0;
                        }
                        if is_src {
                            rhs[b][0] += 1.0;
                        }
                    }
                    SmallSignalKind::Isrc { p, n } => {
                        if is_src {
                            if p != 0 {
                                rhs[node_to_unk[p as usize]][0] += 1.0;
                            }
                            if n != 0 {
                                rhs[node_to_unk[n as usize]][0] -= 1.0;
                            }
                        }
                    }
                }
            }
            let piv = dense_complex_solve(mat, rhs, n_unk)?;
            min_pivot = min_pivot.min(piv);
            let vp = if out_p != 0 && node_to_unk[out_p as usize] != usize::MAX {
                rhs[node_to_unk[out_p as usize]]
            } else {
                [0.0, 0.0]
            };
            let vn = if out_n != 0 && node_to_unk[out_n as usize] != usize::MAX {
                rhs[node_to_unk[out_n as usize]]
            } else {
                [0.0, 0.0]
            };
            results.push([vp[0] - vn[0], vp[1] - vn[1]]);
        }
        Ok((results, min_pivot))
    }

    /// Drops elements that are structurally disconnected from `out_p`/`out_n` and
    /// `protected_nodes` in backward AC signal flow (including disconnected bias
    /// mirrors in 32+ FET circuits) in `< 5 us` before dense adjoint LU.
    pub fn prune_ac_unreachable(
        &mut self,
        out_p: u32,
        out_n: u32,
        source_idx: usize,
        protected_nodes: &[u32],
    ) -> (Option<usize>, Vec<DroppedTerm>) {
        let n_nodes = (self.n_nodes as usize) + 1;
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];
        fn add_undir(adj: &mut [Vec<u32>], a: u32, b: u32) {
            let n = adj.len();
            if a != 0 && b != 0 && a != b && (a as usize) < n && (b as usize) < n {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
        for el in &self.elements {
            match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n }
                | SmallSignalKind::Inductor { p, n }
                | SmallSignalKind::Vsrc { p, n }
                | SmallSignalKind::Isrc { p, n } => add_undir(&mut adj, p, n),
                SmallSignalKind::Vccs {
                    out_p: op,
                    out_n: on,
                    ctrl_p: cp,
                    ctrl_n: cn,
                } => {
                    // Signal flows backward from output node to control node.
                    for o in [op, on] {
                        if o == 0 || (o as usize) >= n_nodes {
                            continue;
                        }
                        for c in [cp, cn] {
                            if c != 0 && (c as usize) < n_nodes {
                                adj[o as usize].push(c);
                            }
                        }
                    }
                    add_undir(&mut adj, op, on);
                }
            }
        }

        let mut vis = vec![false; n_nodes];
        let mut queue = Vec::new();
        for &seed in [out_p, out_n].iter().chain(protected_nodes.iter()) {
            if seed != 0 && (seed as usize) < n_nodes && !vis[seed as usize] {
                vis[seed as usize] = true;
                queue.push(seed);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &adj[u as usize] {
                if !vis[v as usize] {
                    vis[v as usize] = true;
                    queue.push(v);
                }
            }
        }

        let is_vis = |nd: u32| nd != 0 && (nd as usize) < n_nodes && vis[nd as usize];
        let mut kept = Vec::with_capacity(self.elements.len());
        let mut drops = Vec::new();
        let mut new_src_idx = None;
        for (i, el) in self.elements.drain(..).enumerate() {
            let touches_obs = match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n }
                | SmallSignalKind::Inductor { p, n }
                | SmallSignalKind::Vsrc { p, n }
                | SmallSignalKind::Isrc { p, n } => is_vis(p) || is_vis(n),
                SmallSignalKind::Vccs {
                    out_p: op,
                    out_n: on,
                    ..
                } => is_vis(op) || is_vis(on),
            };
            if i == source_idx || !el.prunable || touches_obs {
                if i == source_idx {
                    new_src_idx = Some(kept.len());
                }
                kept.push(el);
            } else {
                drops.push(DroppedTerm {
                    description: el.name,
                    stage: DropStage::SbgTopology,
                    estimated_impact: 0.0,
                });
            }
        }
        self.elements = kept;
        (new_src_idx, drops)
    }

    /// Computes exact `O(1)` adjoint normalized sensitivities `|S_e|` for every
    /// element over `omegas` using a single complex LU per frequency, returning `H(jw)`.
    pub fn compute_element_sensitivities(
        &mut self,
        omegas: &[f64],
        out_p: u32,
        out_n: u32,
        source_idx: usize,
    ) -> Result<Vec<[f64; 2]>, CircuitError> {
        let mut active_nodes: Vec<u32> = Vec::new();
        let mut node_seen = vec![false; (self.n_nodes + 1) as usize];
        let mut mark_node = |nd: u32| {
            if nd != 0 && (nd as usize) < node_seen.len() && !node_seen[nd as usize] {
                node_seen[nd as usize] = true;
                active_nodes.push(nd);
            }
        };
        mark_node(out_p);
        mark_node(out_n);
        let mut n_branches = 0usize;
        for el in &self.elements {
            match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n }
                | SmallSignalKind::Isrc { p, n } => {
                    mark_node(p);
                    mark_node(n);
                }
                SmallSignalKind::Inductor { p, n } | SmallSignalKind::Vsrc { p, n } => {
                    mark_node(p);
                    mark_node(n);
                    n_branches += 1;
                }
                SmallSignalKind::Vccs {
                    out_p: op,
                    out_n: on,
                    ctrl_p: cp,
                    ctrl_n: cn,
                } => {
                    mark_node(op);
                    mark_node(on);
                    mark_node(cp);
                    mark_node(cn);
                }
            }
        }
        active_nodes.sort_unstable();
        let mut node_to_unk = vec![usize::MAX; (self.n_nodes + 1) as usize];
        for (i, &nd) in active_nodes.iter().enumerate() {
            node_to_unk[nd as usize] = i;
        }
        let n_node_unk = active_nodes.len();
        let n_unk = n_node_unk + n_branches;
        if n_unk == 0 {
            return Err(CircuitError::Empty);
        }

        for el in &mut self.elements {
            if el.prunable {
                el.sensitivity = 0.0;
            }
        }

        let mut mat = vec![[0.0f64; 2]; n_unk * n_unk];
        let mut x = vec![[0.0f64; 2]; n_unk];
        let mut lam = vec![[0.0f64; 2]; n_unk];
        let mut br_of_elem = vec![usize::MAX; self.elements.len()];
        let mut ref_vals = Vec::with_capacity(omegas.len());

        for &w in omegas {
            mat.fill([0.0, 0.0]);
            x.fill([0.0, 0.0]);
            lam.fill([0.0, 0.0]);
            for i in 0..n_node_unk {
                mat[i * n_unk + i][0] += 1e-15;
            }
            let mut br_cur = n_node_unk;
            for (idx, el) in self.elements.iter().enumerate() {
                let is_src = idx == source_idx;
                match el.kind {
                    SmallSignalKind::Resistor { p, n } => {
                        if el.numeric_val.abs() > 0.0 {
                            stamp_dense_admittance(
                                &mut mat,
                                n_unk,
                                &node_to_unk,
                                p,
                                n,
                                [1.0 / el.numeric_val, 0.0],
                            );
                        }
                    }
                    SmallSignalKind::Conductance { p, n } => {
                        stamp_dense_admittance(
                            &mut mat,
                            n_unk,
                            &node_to_unk,
                            p,
                            n,
                            [el.numeric_val, 0.0],
                        );
                    }
                    SmallSignalKind::Capacitor { p, n } => {
                        stamp_dense_admittance(
                            &mut mat,
                            n_unk,
                            &node_to_unk,
                            p,
                            n,
                            [0.0, w * el.numeric_val],
                        );
                    }
                    SmallSignalKind::Inductor { p, n } => {
                        let b = br_cur;
                        br_cur += 1;
                        br_of_elem[idx] = b;
                        if p != 0 {
                            let up = node_to_unk[p as usize];
                            mat[up * n_unk + b][0] += 1.0;
                            mat[b * n_unk + up][0] += 1.0;
                        }
                        if n != 0 {
                            let un = node_to_unk[n as usize];
                            mat[un * n_unk + b][0] -= 1.0;
                            mat[b * n_unk + un][0] -= 1.0;
                        }
                        mat[b * n_unk + b][1] -= w * el.numeric_val;
                    }
                    SmallSignalKind::Vccs {
                        out_p: op,
                        out_n: on,
                        ctrl_p: cp,
                        ctrl_n: cn,
                    } => {
                        let g = el.numeric_val;
                        for (ro, s_out) in [(op, 1.0), (on, -1.0)] {
                            if ro == 0 {
                                continue;
                            }
                            let r = node_to_unk[ro as usize];
                            for (co, s_in) in [(cp, 1.0), (cn, -1.0)] {
                                if co == 0 {
                                    continue;
                                }
                                let c = node_to_unk[co as usize];
                                mat[r * n_unk + c][0] += s_out * s_in * g;
                            }
                        }
                    }
                    SmallSignalKind::Vsrc { p, n } => {
                        let b = br_cur;
                        br_cur += 1;
                        br_of_elem[idx] = b;
                        if p != 0 {
                            let up = node_to_unk[p as usize];
                            mat[up * n_unk + b][0] += 1.0;
                            mat[b * n_unk + up][0] += 1.0;
                        }
                        if n != 0 {
                            let un = node_to_unk[n as usize];
                            mat[un * n_unk + b][0] -= 1.0;
                            mat[b * n_unk + un][0] -= 1.0;
                        }
                        if is_src {
                            x[b][0] += 1.0;
                        }
                    }
                    SmallSignalKind::Isrc { p, n } => {
                        if is_src {
                            if p != 0 {
                                x[node_to_unk[p as usize]][0] += 1.0;
                            }
                            if n != 0 {
                                x[node_to_unk[n as usize]][0] -= 1.0;
                            }
                        }
                    }
                }
            }
            if out_p != 0 && node_to_unk[out_p as usize] != usize::MAX {
                lam[node_to_unk[out_p as usize]][0] += 1.0;
            }
            if out_n != 0 && node_to_unk[out_n as usize] != usize::MAX {
                lam[node_to_unk[out_n as usize]][0] -= 1.0;
            }
            if dense_complex_lu_solve_primal_and_adjoint(&mut mat, &mut x, &mut lam, n_unk).is_err()
            {
                ref_vals.push([0.0, 0.0]);
                continue;
            }
            let xp = if out_p != 0 && node_to_unk[out_p as usize] != usize::MAX {
                x[node_to_unk[out_p as usize]]
            } else {
                [0.0, 0.0]
            };
            let xn = if out_n != 0 && node_to_unk[out_n as usize] != usize::MAX {
                x[node_to_unk[out_n as usize]]
            } else {
                [0.0, 0.0]
            };
            let h_c = [xp[0] - xn[0], xp[1] - xn[1]];
            ref_vals.push(h_c);
            let h_mag = h_c[0].hypot(h_c[1]).max(1e-30);
            let node_diff = |vec: &[[f64; 2]], p: u32, n: u32| -> [f64; 2] {
                let vp = if p != 0 && node_to_unk[p as usize] != usize::MAX {
                    vec[node_to_unk[p as usize]]
                } else {
                    [0.0, 0.0]
                };
                let vn = if n != 0 && node_to_unk[n as usize] != usize::MAX {
                    vec[node_to_unk[n as usize]]
                } else {
                    [0.0, 0.0]
                };
                [vp[0] - vn[0], vp[1] - vn[1]]
            };
            let cmag = |c: [f64; 2]| c[0].hypot(c[1]);

            for (idx, el) in self.elements.iter_mut().enumerate() {
                let s_val = match el.kind {
                    SmallSignalKind::Resistor { p, n } => {
                        let dx = cmag(node_diff(&x, p, n));
                        let dl = cmag(node_diff(&lam, p, n));
                        (dx * dl) / (el.numeric_val.abs().max(1e-30) * h_mag)
                    }
                    SmallSignalKind::Conductance { p, n } => {
                        let dx = cmag(node_diff(&x, p, n));
                        let dl = cmag(node_diff(&lam, p, n));
                        (el.numeric_val.abs() * dx * dl) / h_mag
                    }
                    SmallSignalKind::Capacitor { p, n } => {
                        let dx = cmag(node_diff(&x, p, n));
                        let dl = cmag(node_diff(&lam, p, n));
                        (w * el.numeric_val.abs() * dx * dl) / h_mag
                    }
                    SmallSignalKind::Inductor { .. } => {
                        let b = br_of_elem[idx];
                        if b != usize::MAX {
                            (w * el.numeric_val.abs() * cmag(x[b]) * cmag(lam[b])) / h_mag
                        } else {
                            0.0
                        }
                    }
                    SmallSignalKind::Vccs {
                        out_p: op,
                        out_n: on,
                        ctrl_p: cp,
                        ctrl_n: cn,
                    } => {
                        let dx = cmag(node_diff(&x, cp, cn));
                        let dl = cmag(node_diff(&lam, op, on));
                        (el.numeric_val.abs() * dx * dl) / h_mag
                    }
                    SmallSignalKind::Vsrc { .. } | SmallSignalKind::Isrc { .. } => 1.0,
                };
                if s_val.is_finite() {
                    el.sensitivity = el.sensitivity.max(s_val);
                }
            }
        }
        Ok(ref_vals)
    }
}

#[inline]
fn stamp_dense_admittance(
    mat: &mut [[f64; 2]],
    n_unk: usize,
    node_to_unk: &[usize],
    p: u32,
    n: u32,
    y: [f64; 2],
) {
    if p != 0 {
        let i = node_to_unk[p as usize];
        mat[i * n_unk + i][0] += y[0];
        mat[i * n_unk + i][1] += y[1];
    }
    if n != 0 {
        let j = node_to_unk[n as usize];
        mat[j * n_unk + j][0] += y[0];
        mat[j * n_unk + j][1] += y[1];
    }
    if p != 0 && n != 0 {
        let i = node_to_unk[p as usize];
        let j = node_to_unk[n as usize];
        mat[i * n_unk + j][0] -= y[0];
        mat[i * n_unk + j][1] -= y[1];
        mat[j * n_unk + i][0] -= y[0];
        mat[j * n_unk + i][1] -= y[1];
    }
}

fn dense_complex_lu_solve_primal_and_adjoint(
    a: &mut [[f64; 2]],
    x: &mut [[f64; 2]],
    lam: &mut [[f64; 2]],
    n: usize,
) -> Result<f64, CircuitError> {
    let mut piv_stack = [0usize; 64];
    let mut piv_heap;
    let piv_idx: &mut [usize] = if n <= 64 {
        &mut piv_stack[..n]
    } else {
        piv_heap = vec![0usize; n];
        &mut piv_heap
    };
    let mut min_piv = f64::INFINITY;
    for k in 0..n {
        let mut best_row = k;
        let mut best_mag = a[k * n + k][0].hypot(a[k * n + k][1]);
        for r in (k + 1)..n {
            let mag = a[r * n + k][0].hypot(a[r * n + k][1]);
            if mag > best_mag {
                best_mag = mag;
                best_row = r;
            }
        }
        if best_mag < 1e-18 || !best_mag.is_finite() {
            return Err(CircuitError::Singular);
        }
        min_piv = min_piv.min(best_mag);
        piv_idx[k] = best_row;
        if best_row != k {
            for c in 0..n {
                a.swap(k * n + c, best_row * n + c);
            }
            x.swap(k, best_row);
        }
        let piv = a[k * n + k];
        let piv2 = piv[0] * piv[0] + piv[1] * piv[1];
        let inv = [piv[0] / piv2, -piv[1] / piv2];
        let xk = x[k];
        for r in (k + 1)..n {
            let ar = a[r * n + k];
            if ar[0] == 0.0 && ar[1] == 0.0 {
                continue;
            }
            let f = [
                ar[0] * inv[0] - ar[1] * inv[1],
                ar[0] * inv[1] + ar[1] * inv[0],
            ];
            a[r * n + k] = f;
            for c in (k + 1)..n {
                let akc = a[k * n + c];
                a[r * n + c][0] -= f[0] * akc[0] - f[1] * akc[1];
                a[r * n + c][1] -= f[0] * akc[1] + f[1] * akc[0];
            }
            x[r][0] -= f[0] * xk[0] - f[1] * xk[1];
            x[r][1] -= f[0] * xk[1] + f[1] * xk[0];
        }
    }
    for k in (0..n).rev() {
        let mut sum = x[k];
        for c in (k + 1)..n {
            let akc = a[k * n + c];
            let xc = x[c];
            sum[0] -= akc[0] * xc[0] - akc[1] * xc[1];
            sum[1] -= akc[0] * xc[1] + akc[1] * xc[0];
        }
        let piv = a[k * n + k];
        let piv2 = piv[0] * piv[0] + piv[1] * piv[1];
        x[k] = [
            (sum[0] * piv[0] + sum[1] * piv[1]) / piv2,
            (sum[1] * piv[0] - sum[0] * piv[1]) / piv2,
        ];
    }
    for k in 0..n {
        let mut sum = lam[k];
        for r in 0..k {
            let ark = a[r * n + k];
            let wr = lam[r];
            sum[0] -= ark[0] * wr[0] - ark[1] * wr[1];
            sum[1] -= ark[0] * wr[1] + ark[1] * wr[0];
        }
        let piv = a[k * n + k];
        let piv2 = piv[0] * piv[0] + piv[1] * piv[1];
        lam[k] = [
            (sum[0] * piv[0] + sum[1] * piv[1]) / piv2,
            (sum[1] * piv[0] - sum[0] * piv[1]) / piv2,
        ];
    }
    for k in (0..n).rev() {
        let mut sum = lam[k];
        for r in (k + 1)..n {
            let ark = a[r * n + k];
            let zr = lam[r];
            sum[0] -= ark[0] * zr[0] - ark[1] * zr[1];
            sum[1] -= ark[0] * zr[1] + ark[1] * zr[0];
        }
        lam[k] = sum;
    }
    for k in (0..n).rev() {
        let p = piv_idx[k];
        if p != k {
            lam.swap(k, p);
        }
    }
    Ok(min_piv)
}

fn dense_complex_solve(
    a: &mut [[f64; 2]],
    b: &mut [[f64; 2]],
    n: usize,
) -> Result<f64, CircuitError> {
    let mut min_piv = f64::INFINITY;
    for k in 0..n {
        let mut best_row = k;
        let mut best_mag = a[k * n + k][0].hypot(a[k * n + k][1]);
        for r in (k + 1)..n {
            let mag = a[r * n + k][0].hypot(a[r * n + k][1]);
            if mag > best_mag {
                best_mag = mag;
                best_row = r;
            }
        }
        if best_mag < 1e-18 || !best_mag.is_finite() {
            return Err(CircuitError::Singular);
        }
        min_piv = min_piv.min(best_mag);
        if best_row != k {
            for c in k..n {
                a.swap(k * n + c, best_row * n + c);
            }
            b.swap(k, best_row);
        }
        let piv = a[k * n + k];
        let piv2 = piv[0] * piv[0] + piv[1] * piv[1];
        let inv = [piv[0] / piv2, -piv[1] / piv2];
        for r in (k + 1)..n {
            let ar = a[r * n + k];
            if ar[0] == 0.0 && ar[1] == 0.0 {
                continue;
            }
            let f = [
                ar[0] * inv[0] - ar[1] * inv[1],
                ar[0] * inv[1] + ar[1] * inv[0],
            ];
            for c in (k + 1)..n {
                let akc = a[k * n + c];
                a[r * n + c][0] -= f[0] * akc[0] - f[1] * akc[1];
                a[r * n + c][1] -= f[0] * akc[1] + f[1] * akc[0];
            }
            let bk = b[k];
            b[r][0] -= f[0] * bk[0] - f[1] * bk[1];
            b[r][1] -= f[0] * bk[1] + f[1] * bk[0];
        }
    }
    for k in (0..n).rev() {
        let mut sum = b[k];
        for c in (k + 1)..n {
            let akc = a[k * n + c];
            let bc = b[c];
            sum[0] -= akc[0] * bc[0] - akc[1] * bc[1];
            sum[1] -= akc[0] * bc[1] + akc[1] * bc[0];
        }
        let piv = a[k * n + k];
        let piv2 = piv[0] * piv[0] + piv[1] * piv[1];
        b[k] = [
            (sum[0] * piv[0] + sum[1] * piv[1]) / piv2,
            (sum[1] * piv[0] - sum[0] * piv[1]) / piv2,
        ];
    }
    Ok(min_piv)
}

fn remap_node(nd: &mut u32, map: &[u32]) {
    if (*nd as usize) < map.len() {
        *nd = map[*nd as usize];
    }
}

fn remap_element_nodes(kind: &mut SmallSignalKind, map: &[u32]) {
    match kind {
        SmallSignalKind::Resistor { p, n }
        | SmallSignalKind::Conductance { p, n }
        | SmallSignalKind::Capacitor { p, n }
        | SmallSignalKind::Inductor { p, n }
        | SmallSignalKind::Vsrc { p, n }
        | SmallSignalKind::Isrc { p, n } => {
            remap_node(p, map);
            remap_node(n, map);
        }
        SmallSignalKind::Vccs {
            out_p,
            out_n,
            ctrl_p,
            ctrl_n,
        } => {
            remap_node(out_p, map);
            remap_node(out_n, map);
            remap_node(ctrl_p, map);
            remap_node(ctrl_n, map);
        }
    }
}

fn is_self_short(kind: &SmallSignalKind) -> bool {
    match kind {
        SmallSignalKind::Resistor { p, n }
        | SmallSignalKind::Conductance { p, n }
        | SmallSignalKind::Capacitor { p, n }
        | SmallSignalKind::Inductor { p, n }
        | SmallSignalKind::Vsrc { p, n }
        | SmallSignalKind::Isrc { p, n } => p == n,
        SmallSignalKind::Vccs {
            out_p,
            out_n,
            ctrl_p,
            ctrl_n,
        } => out_p == out_n || ctrl_p == ctrl_n,
    }
}

fn connectivity_ok_with_scratch(
    graph: &SmallSignalGraph,
    drop_mask: &[bool],
    protected_nodes: &[u32],
    parent: &mut [u32],
) -> bool {
    for (i, slot) in parent.iter_mut().enumerate() {
        *slot = i as u32;
    }
    #[inline]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }
    #[inline]
    fn union(parent: &mut [u32], a: u32, b: u32) {
        if (a as usize) < parent.len() && (b as usize) < parent.len() {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                parent[rb as usize] = ra;
            }
        }
    }
    for (i, el) in graph.elements.iter().enumerate() {
        if drop_mask[i] {
            continue;
        }
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Inductor { p, n }
            | SmallSignalKind::Vsrc { p, n } => {
                union(parent, p, n);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                if out_p != 0 && out_n != 0 {
                    union(parent, out_p, out_n);
                }
                if ctrl_p != 0 && out_p != 0 {
                    union(parent, ctrl_p, out_p);
                }
                if ctrl_n != 0 && out_n != 0 {
                    union(parent, ctrl_n, out_n);
                }
            }
            SmallSignalKind::Isrc { p, n } => {
                if p != 0 && n != 0 {
                    union(parent, p, n);
                }
            }
        }
    }
    let root0 = find(parent, 0);
    protected_nodes
        .iter()
        .all(|&nd| nd == 0 || find(parent, nd) == root0)
}

fn count_active_nodes(graph: &SmallSignalGraph, drop_mask: &[bool]) -> usize {
    let mut seen = vec![false; (graph.n_nodes + 1) as usize];
    for (i, el) in graph.elements.iter().enumerate() {
        if drop_mask[i] {
            continue;
        }
        let mut mark = |nd: u32| {
            if nd != 0 && (nd as usize) < seen.len() {
                seen[nd as usize] = true;
            }
        };
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Inductor { p, n }
            | SmallSignalKind::Vsrc { p, n }
            | SmallSignalKind::Isrc { p, n } => {
                mark(p);
                mark(n);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                mark(out_p);
                mark(out_n);
                mark(ctrl_p);
                mark(ctrl_n);
            }
        }
    }
    seen.into_iter().filter(|&b| b).count()
}

/// Runs Stage-2A sensitivity-ordered binary-prefix SBG + Stage-2B graph
/// parallel-folding & degree-1/2 node pre-elimination.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_and_reduce_sbg(
    work_arena: &Arena,
    graph: &SmallSignalGraph,
    out_p: u32,
    out_n: u32,
    source_idx: usize,
    protected_nodes: &[u32],
    eval_omegas: &[f64],
    precomputed_ref: Option<(&[f64], &[[f64; 2]])>,
    max_sbg_rel_err: f64,
    max_reduced_nodes: usize,
    fold_parallel_nodes: bool,
) -> Result<ReducedSmallSignal, CircuitError> {
    let mut scratch = SbgEvalScratch::new(graph.n_nodes);
    let owned_omegas;
    let owned_ref;
    let (omegas, ref_vals): (&[f64], &[[f64; 2]]) = if let Some((pre_w, pre_v)) = precomputed_ref {
        (pre_w, pre_v)
    } else {
        let mut om = vec![0.0f64];
        let pos_w: Vec<f64> = eval_omegas
            .iter()
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .collect();
        if !pos_w.is_empty() {
            om.push(pos_w[0]);
            if pos_w.len() > 2 {
                om.push(pos_w[pos_w.len() / 2]);
            }
            if pos_w.len() > 1 {
                om.push(*pos_w.last().expect("non-empty"));
            }
        }
        let (rv, _) = graph.eval_numeric_transfer_masked_with_scratch(
            &om,
            out_p,
            out_n,
            source_idx,
            &[],
            &mut scratch,
        )?;
        owned_omegas = om;
        owned_ref = rv;
        (&owned_omegas, &owned_ref)
    };

    // Build atomic groups of prunable elements (grouped by `group_id` or singleton).
    let mut group_map: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (idx, el) in graph.elements.iter().enumerate() {
        if !el.prunable {
            continue;
        }
        if let Some(gid) = el.group_id {
            group_map.entry(gid).or_default().push(idx);
        } else {
            groups.push(vec![idx]);
        }
    }
    groups.extend(group_map.into_values());

    // Sort groups ascending by maximum element sensitivity.
    groups.sort_by(|a, b| {
        let sa = a
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        let sb = b
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut drop_mask = vec![false; graph.elements.len()];
    let candidate_ok = |mask: &[bool], sc: &mut SbgEvalScratch| -> bool {
        if !connectivity_ok_with_scratch(graph, mask, protected_nodes, &mut sc.uf_parent) {
            return false;
        }
        let Ok((cand_vals, _)) = graph
            .eval_numeric_transfer_masked_with_scratch(omegas, out_p, out_n, source_idx, mask, sc)
        else {
            return false;
        };
        for (cv, rv) in cand_vals.iter().zip(ref_vals.iter()) {
            let cmag = cv[0].hypot(cv[1]);
            let rmag = rv[0].hypot(rv[1]);
            if rel_err_f64(cmag, rmag) > max_sbg_rel_err {
                return false;
            }
            // Check complex vector relative error when magnitude is significant.
            if rmag > 1e-12 {
                let diff = (cv[0] - rv[0]).hypot(cv[1] - rv[1]);
                if diff / rmag > max_sbg_rel_err * 2.0 {
                    return false;
                }
            }
        }
        true
    };

    // Fast pre-drop of all zero/near-zero sensitivity groups (`< 1e-12`, e.g., bias ladders).
    let mut zero_end = 0usize;
    while zero_end < groups.len() {
        let max_s = groups[zero_end]
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        if max_s < 1e-12 {
            zero_end += 1;
        } else {
            break;
        }
    }
    let mut lo = 0usize;
    if zero_end > 0 {
        drop_mask.fill(false);
        for g in &groups[..zero_end] {
            for &idx in g {
                drop_mask[idx] = true;
            }
        }
        if candidate_ok(&drop_mask, &mut scratch) {
            lo = zero_end;
        }
    }

    // Binary search longest droppable prefix of remaining groups.
    let mut hi = groups.len();
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        drop_mask.fill(false);
        for g in &groups[..mid] {
            for &idx in g {
                drop_mask[idx] = true;
            }
        }
        if candidate_ok(&drop_mask, &mut scratch) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    drop_mask.fill(false);
    for g in &groups[..lo] {
        for &idx in g {
            drop_mask[idx] = true;
        }
    }

    // Greedy pass on remaining groups (and enforce max_reduced_nodes circuit breaker).
    let mut active_nodes = count_active_nodes(graph, &drop_mask);
    let stop_sens = (max_sbg_rel_err * 8.0).max(0.20);
    for g in &groups[lo..] {
        let max_s = g
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        if active_nodes <= max_reduced_nodes && max_s > stop_sens {
            break;
        }
        for &idx in g {
            drop_mask[idx] = true;
        }
        if candidate_ok(&drop_mask, &mut scratch) {
            active_nodes = count_active_nodes(graph, &drop_mask);
        } else if active_nodes > max_reduced_nodes
            && connectivity_ok_with_scratch(
                graph,
                &drop_mask,
                protected_nodes,
                &mut scratch.uf_parent,
            )
            && graph
                .eval_numeric_transfer_masked_with_scratch(
                    omegas,
                    out_p,
                    out_n,
                    source_idx,
                    &drop_mask,
                    &mut scratch,
                )
                .is_ok()
        {
            active_nodes = count_active_nodes(graph, &drop_mask);
        } else {
            for &idx in g {
                drop_mask[idx] = false;
            }
        }
    }

    let mut dropped_terms = Vec::new();
    let mut sensitivity_ranking = Vec::with_capacity(graph.elements.len());
    let mut kept_graph = SmallSignalGraph::new(graph.n_nodes);
    for (i, el) in graph.elements.iter().enumerate() {
        sensitivity_ranking.push(SensitivityEntry {
            name: el.name.clone(),
            normalized_sensitivity: el.sensitivity,
            kept: !drop_mask[i],
        });
        if drop_mask[i] {
            dropped_terms.push(DroppedTerm {
                description: el.name.clone(),
                stage: DropStage::SbgTopology,
                estimated_impact: el.sensitivity,
            });
        } else {
            kept_graph.elements.push(el.clone());
        }
    }
    sensitivity_ranking.sort_by(|a, b| {
        b.normalized_sensitivity
            .partial_cmp(&a.normalized_sensitivity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Stage 2B: Graph-level series/parallel folding & degree-1/2 pre-elimination.
    let (compact_graph, node_map, elim_drops) =
        reduce_graph(work_arena, kept_graph, protected_nodes, fold_parallel_nodes);
    dropped_terms.extend(elim_drops);

    Ok(ReducedSmallSignal {
        graph: compact_graph,
        node_map,
        dropped_terms,
        sensitivity_ranking,
    })
}

fn canonical_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn reduce_graph(
    work_arena: &Arena,
    mut graph: SmallSignalGraph,
    protected_nodes: &[u32],
    fold_parallel_nodes: bool,
) -> (SmallSignalGraph, Vec<u32>, Vec<DroppedTerm>) {
    let mut dropped = Vec::new();
    let protected: HashSet<u32> = protected_nodes.iter().copied().collect();

    for _pass in 0..4 {
        let mut changed = false;

        // 1) Merge parallel Resistors, Conductances, and Capacitors between identical node pairs.
        let mut res_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut cond_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut cap_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (i, el) in graph.elements.iter().enumerate() {
            match el.kind {
                SmallSignalKind::Resistor { p, n } if p != n => {
                    res_groups.entry(canonical_pair(p, n)).or_default().push(i);
                }
                SmallSignalKind::Conductance { p, n } if p != n => {
                    cond_groups.entry(canonical_pair(p, n)).or_default().push(i);
                }
                SmallSignalKind::Capacitor { p, n } if p != n => {
                    cap_groups.entry(canonical_pair(p, n)).or_default().push(i);
                }
                _ => {}
            }
        }
        let mut skip = vec![false; graph.elements.len()];
        let mut merged_add: Vec<SmallSignalElement> = Vec::new();
        for ((a, b), idxs) in res_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut inv_r = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    inv_r += 1.0 / el.numeric_val.max(1e-30);
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                let sym = if fold_parallel_nodes {
                    work_arena.intern_ext(
                        RegionKind::Base,
                        ExtNode::with_aux_u64(ExtKind::Parallel, 0, 0),
                        &syms,
                    )
                } else {
                    let neg_one = work_arena.int(RegionKind::Base, -1);
                    let invs: Vec<ExprId> = syms
                        .iter()
                        .map(|&s| work_arena.pow(RegionKind::Base, s, neg_one))
                        .collect();
                    let sum = work_arena.add(RegionKind::Base, &invs);
                    work_arena.pow(RegionKind::Base, sum, neg_one)
                };
                merged_add.push(SmallSignalElement {
                    name: names.join("||"),
                    kind: SmallSignalKind::Resistor { p: a, n: b },
                    numeric_val: 1.0 / inv_r.max(1e-30),
                    sym,
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        for ((a, b), idxs) in cond_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut gsum = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    gsum += el.numeric_val;
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                merged_add.push(SmallSignalElement {
                    name: names.join("+"),
                    kind: SmallSignalKind::Conductance { p: a, n: b },
                    numeric_val: gsum,
                    sym: work_arena.add(RegionKind::Base, &syms),
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        for ((a, b), idxs) in cap_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut csum = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    csum += el.numeric_val;
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                merged_add.push(SmallSignalElement {
                    name: names.join("+"),
                    kind: SmallSignalKind::Capacitor { p: a, n: b },
                    numeric_val: csum,
                    sym: work_arena.add(RegionKind::Base, &syms),
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        if changed {
            let mut next = Vec::with_capacity(graph.elements.len());
            for (i, el) in graph.elements.drain(..).enumerate() {
                if !skip[i] {
                    next.push(el);
                }
            }
            next.extend(merged_add);
            graph.elements = next;
        }

        // 2) Degree-1 dangling & degree-2 passive series elimination on unprobed nodes.
        let n = (graph.n_nodes + 1) as usize;
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut has_active_ref = vec![false; n];
        for (i, el) in graph.elements.iter().enumerate() {
            match el.kind {
                SmallSignalKind::Resistor { p, n: q }
                | SmallSignalKind::Conductance { p, n: q }
                | SmallSignalKind::Capacitor { p, n: q } => {
                    incident[p as usize].push(i);
                    incident[q as usize].push(i);
                }
                SmallSignalKind::Inductor { p, n: q }
                | SmallSignalKind::Vsrc { p, n: q }
                | SmallSignalKind::Isrc { p, n: q } => {
                    has_active_ref[p as usize] = true;
                    has_active_ref[q as usize] = true;
                    incident[p as usize].push(i);
                    incident[q as usize].push(i);
                }
                SmallSignalKind::Vccs {
                    out_p,
                    out_n,
                    ctrl_p,
                    ctrl_n,
                } => {
                    for nd in [out_p, out_n, ctrl_p, ctrl_n] {
                        has_active_ref[nd as usize] = true;
                        incident[nd as usize].push(i);
                    }
                }
            }
        }

        let mut elim_pass = false;
        let mut remove = vec![false; graph.elements.len()];
        let mut add_series: Vec<SmallSignalElement> = Vec::new();
        for u in 1..n {
            let u32_nd = u as u32;
            if protected.contains(&u32_nd) || has_active_ref[u] {
                continue;
            }
            let inc = &incident[u];
            if inc.len() == 1 {
                let ei = inc[0];
                if !remove[ei] {
                    remove[ei] = true;
                    dropped.push(DroppedTerm {
                        description: format!("dangling_node_{u}:{}", graph.elements[ei].name),
                        stage: DropStage::GraphElim,
                        estimated_impact: 0.0,
                    });
                    elim_pass = true;
                }
            } else if inc.len() == 2 {
                let e1 = inc[0];
                let e2 = inc[1];
                if e1 == e2 || remove[e1] || remove[e2] {
                    continue;
                }
                let el1 = &graph.elements[e1];
                let el2 = &graph.elements[e2];
                let other = |el: &SmallSignalElement| -> Option<(u8, u32)> {
                    match el.kind {
                        SmallSignalKind::Resistor { p, n } => {
                            Some((0, if p == u32_nd { n } else { p }))
                        }
                        SmallSignalKind::Capacitor { p, n } => {
                            Some((1, if p == u32_nd { n } else { p }))
                        }
                        _ => None,
                    }
                };
                if let (Some((k1, a)), Some((k2, b))) = (other(el1), other(el2)) {
                    if k1 == k2 && a != b {
                        remove[e1] = true;
                        remove[e2] = true;
                        let merged = if k1 == 0 {
                            SmallSignalElement {
                                name: format!("{}+{}", el1.name, el2.name),
                                kind: SmallSignalKind::Resistor { p: a, n: b },
                                numeric_val: el1.numeric_val + el2.numeric_val,
                                sym: work_arena.add(RegionKind::Base, &[el1.sym, el2.sym]),
                                prunable: el1.prunable && el2.prunable,
                                group_id: None,
                                sensitivity: el1.sensitivity.max(el2.sensitivity),
                            }
                        } else {
                            let sym = if fold_parallel_nodes {
                                work_arena.intern_ext(
                                    RegionKind::Base,
                                    ExtNode::with_aux_u64(ExtKind::Parallel, 0, 0),
                                    &[el1.sym, el2.sym],
                                )
                            } else {
                                let num = work_arena.mul(RegionKind::Base, &[el1.sym, el2.sym]);
                                let den = work_arena.add(RegionKind::Base, &[el1.sym, el2.sym]);
                                let inv = work_arena.pow(
                                    RegionKind::Base,
                                    den,
                                    work_arena.int(RegionKind::Base, -1),
                                );
                                work_arena.mul(RegionKind::Base, &[num, inv])
                            };
                            SmallSignalElement {
                                name: format!("{}||{}", el1.name, el2.name),
                                kind: SmallSignalKind::Capacitor { p: a, n: b },
                                numeric_val: (el1.numeric_val * el2.numeric_val)
                                    / (el1.numeric_val + el2.numeric_val).max(1e-30),
                                sym,
                                prunable: el1.prunable && el2.prunable,
                                group_id: None,
                                sensitivity: el1.sensitivity.max(el2.sensitivity),
                            }
                        };
                        add_series.push(merged);
                        dropped.push(DroppedTerm {
                            description: format!("series_node_{u}"),
                            stage: DropStage::GraphElim,
                            estimated_impact: 0.0,
                        });
                        elim_pass = true;
                    }
                }
            }
        }
        if elim_pass {
            let mut next = Vec::with_capacity(graph.elements.len());
            for (i, el) in graph.elements.drain(..).enumerate() {
                if !remove[i] {
                    next.push(el);
                }
            }
            next.extend(add_series);
            graph.elements = next;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    // Compact node numbering 1..=n_red.
    let n_orig = (graph.n_nodes + 1) as usize;
    let mut used = vec![false; n_orig];
    for &nd in protected_nodes {
        if nd != 0 && (nd as usize) < n_orig {
            used[nd as usize] = true;
        }
    }
    for el in &graph.elements {
        let mut mark = |nd: u32| {
            if nd != 0 && (nd as usize) < n_orig {
                used[nd as usize] = true;
            }
        };
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Inductor { p, n }
            | SmallSignalKind::Vsrc { p, n }
            | SmallSignalKind::Isrc { p, n } => {
                mark(p);
                mark(n);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                mark(out_p);
                mark(out_n);
                mark(ctrl_p);
                mark(ctrl_n);
            }
        }
    }
    let mut node_map = vec![u32::MAX; n_orig];
    node_map[0] = 0;
    let mut next_id = 1u32;
    for nd in 1..n_orig {
        if used[nd] {
            node_map[nd] = next_id;
            next_id += 1;
        }
    }
    for el in &mut graph.elements {
        remap_element_nodes(&mut el.kind, &node_map);
    }
    graph.n_nodes = next_id - 1;

    (graph, node_map, dropped)
}

// ----------------------------------------------------------------------
// Stage 3: Single Symbolic Transpose Solve Y_red^T(s) z(s) = e_out
// ----------------------------------------------------------------------

fn sym_add(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO {
        b
    } else if b == ExprId::ZERO {
        a
    } else {
        arena.add(RegionKind::Base, &[a, b])
    }
}

fn sym_sub(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if b == ExprId::ZERO {
        a
    } else if a == ExprId::ZERO {
        arena.neg(RegionKind::Base, b)
    } else {
        arena.sub(RegionKind::Base, a, b)
    }
}

fn sym_mul(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO || b == ExprId::ZERO {
        ExprId::ZERO
    } else if a == ExprId::ONE {
        b
    } else if b == ExprId::ONE {
        a
    } else {
        arena.mul(RegionKind::Base, &[a, b])
    }
}

fn mat_det_2x2(arena: &Arena, m: &[ExprId; 4]) -> ExprId {
    sym_sub(
        arena,
        sym_mul(arena, m[0], m[3]),
        sym_mul(arena, m[1], m[2]),
    )
}

fn mat_det_3x3(arena: &Arena, m: &[ExprId]) -> ExprId {
    let c0 = mat_det_2x2(arena, &[m[4], m[5], m[7], m[8]]);
    let c1 = mat_det_2x2(arena, &[m[3], m[5], m[6], m[8]]);
    let c2 = mat_det_2x2(arena, &[m[3], m[4], m[6], m[7]]);
    let t0 = sym_mul(arena, m[0], c0);
    let t1 = sym_mul(arena, m[1], c1);
    let t2 = sym_mul(arena, m[2], c2);
    sym_add(arena, sym_sub(arena, t0, t1), t2)
}

pub(crate) fn sparse_laplace_det_rec(
    arena: &Arena,
    entries: &[ExprId],
    n: usize,
    row: usize,
    mask: u16,
    memo: &mut [Option<ExprId>],
) -> ExprId {
    if row == n {
        return ExprId::ONE;
    }
    let idx = mask as usize;
    if let Some(cached) = memo[idx] {
        return cached;
    }
    let mut acc = ExprId::ZERO;
    let mut active_pos = 0u32;
    for c in 0..n {
        let bit = 1u16 << c;
        if (mask & bit) == 0 {
            continue;
        }
        let val = entries[row * n + c];
        if val != ExprId::ZERO {
            let sub = sparse_laplace_det_rec(arena, entries, n, row + 1, mask & !bit, memo);
            if sub != ExprId::ZERO {
                let prod = sym_mul(arena, val, sub);
                if active_pos % 2 == 0 {
                    acc = sym_add(arena, acc, prod);
                } else {
                    acc = sym_sub(arena, acc, prod);
                }
            }
        }
        active_pos += 1;
    }
    memo[idx] = Some(acc);
    acc
}

pub(crate) fn sparse_laplace_det(arena: &Arena, entries: &[ExprId], n: usize) -> ExprId {
    let mut memo = vec![None; 1usize << n];
    let full_mask = ((1u32 << n) - 1) as u16;
    sparse_laplace_det_rec(arena, entries, n, 0, full_mask, &mut memo)
}

/// Stamps `Y_red(s)` inside `work_arena` and performs ONE symbolic transpose
/// solve `Y_red^T(s) z(s) = e_out`, plus builds `b_in` for the excitation source.
pub(crate) fn solve_symbolic_transpose(
    work_arena: &Arena,
    reduced: &ReducedSmallSignal,
    orig_out_p: u32,
    orig_out_n: u32,
    source_name: Option<&str>,
    s_sym: SymbolId,
) -> Result<SymbolicTransposeSolution, CircuitError> {
    let graph = &reduced.graph;
    let n_orig_nodes = graph.n_nodes as usize;

    // Identify if the excitation is a grounded Vsrc (`V(driven) - 0 = 1` or `0 - V(driven) = 1`).
    // Substituting the driven node directly eliminates both the driven node unknown and branch unknown!
    let mut driven_node_info: Option<(usize, u32, ExprId)> = None;
    for (idx, el) in graph.elements.iter().enumerate() {
        let is_src = source_name.map_or(false, |nm| el.name == nm);
        if !is_src {
            continue;
        }
        if let SmallSignalKind::Vsrc { p, n } = el.kind {
            if p != 0 && n == 0 {
                driven_node_info = Some((idx, p, ExprId::ONE));
            } else if p == 0 && n != 0 {
                driven_node_info = Some((idx, n, work_arena.int(RegionKind::Base, -1)));
            }
        }
    }

    // Identify nodes that actually participate in at least one KCL row (not solely as
    // dangling VCCS control terminals or disconnected post-SBG nodes).
    let mut node_has_row = vec![false; n_orig_nodes + 1];
    for (idx, el) in graph.elements.iter().enumerate() {
        if driven_node_info.map_or(false, |(si, _, _)| si == idx) {
            continue;
        }
        let is_src = source_name.map_or(false, |nm| el.name == nm);
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Inductor { p, n }
            | SmallSignalKind::Vsrc { p, n } => {
                if (p as usize) <= n_orig_nodes {
                    node_has_row[p as usize] = true;
                }
                if (n as usize) <= n_orig_nodes {
                    node_has_row[n as usize] = true;
                }
            }
            SmallSignalKind::Vccs { out_p, out_n, .. } => {
                if (out_p as usize) <= n_orig_nodes {
                    node_has_row[out_p as usize] = true;
                }
                if (out_n as usize) <= n_orig_nodes {
                    node_has_row[out_n as usize] = true;
                }
            }
            SmallSignalKind::Isrc { p, n } if is_src => {
                if (p as usize) <= n_orig_nodes {
                    node_has_row[p as usize] = true;
                }
                if (n as usize) <= n_orig_nodes {
                    node_has_row[n as usize] = true;
                }
            }
            SmallSignalKind::Isrc { .. } => {}
        }
    }

    // Build compact unknown mapping skipping the grounded-Vsrc driven node (if any)
    // and any node with no KCL row stamps.
    let mut node_compact = vec![usize::MAX; n_orig_nodes + 1];
    let mut n_node_unk = 0usize;
    for nd in 1..=n_orig_nodes {
        if !node_has_row[nd] {
            continue;
        }
        if let Some((_, driven_nd, _)) = driven_node_info {
            if nd as u32 == driven_nd {
                continue;
            }
        }
        node_compact[nd] = n_node_unk;
        n_node_unk += 1;
    }

    let mut n_branches = 0usize;
    for (idx, el) in graph.elements.iter().enumerate() {
        if driven_node_info.map_or(false, |(si, _, _)| si == idx) {
            continue;
        }
        if matches!(
            el.kind,
            SmallSignalKind::Inductor { .. } | SmallSignalKind::Vsrc { .. }
        ) {
            n_branches += 1;
        }
    }
    let n_unk = n_node_unk + n_branches;
    if n_unk == 0 {
        return Err(CircuitError::Empty);
    }

    let mut y = SymMatrix::zeros(work_arena, n_unk, n_unk);
    let mut y_dc = SymMatrix::zeros(work_arena, n_unk, n_unk);
    let mut b_in = vec![ExprId::ZERO; n_unk];
    let mut b_in_dc = vec![ExprId::ZERO; n_unk];
    let s_expr = work_arena.intern_sym(RegionKind::Base, s_sym);
    let neg_one_int = work_arena.int(RegionKind::Base, -1);

    let add_entry = |mat: &mut SymMatrix, r: usize, c: usize, val: ExprId| {
        if val != ExprId::ZERO {
            let cur = mat.get(r, c);
            mat.set(r, c, sym_add(work_arena, cur, val));
        }
    };
    let stamp_two_term =
        |mat: &mut SymMatrix, b_vec: &mut [ExprId], p: u32, q: u32, val: ExprId| {
            let driven = driven_node_info.map(|(_, d, sgn)| (d, sgn));
            let unk_of = |nd: u32| -> Option<usize> {
                if nd == 0 {
                    None
                } else {
                    let u = node_compact[nd as usize];
                    if u == usize::MAX {
                        None
                    } else {
                        Some(u)
                    }
                }
            };
            let is_driven = |nd: u32| -> Option<ExprId> {
                driven.and_then(|(d, sgn)| if nd == d { Some(sgn) } else { None })
            };
            if let Some(i) = unk_of(p) {
                add_entry(mat, i, i, val);
                if let Some(v_q) = is_driven(q) {
                    let term = sym_mul(work_arena, val, v_q);
                    b_vec[i] = sym_add(work_arena, b_vec[i], term);
                }
            }
            if let Some(j) = unk_of(q) {
                add_entry(mat, j, j, val);
                if let Some(v_p) = is_driven(p) {
                    let term = sym_mul(work_arena, val, v_p);
                    b_vec[j] = sym_add(work_arena, b_vec[j], term);
                }
            }
            if let (Some(i), Some(j)) = (unk_of(p), unk_of(q)) {
                let neg = work_arena.neg(RegionKind::Base, val);
                add_entry(mat, i, j, neg);
                add_entry(mat, j, i, neg);
            }
        };

    let mut br_cur = n_node_unk;
    let mut found_src = driven_node_info.is_some();
    for (idx, el) in graph.elements.iter().enumerate() {
        if driven_node_info.map_or(false, |(si, _, _)| si == idx) {
            continue;
        }
        let is_src = source_name.map_or(false, |nm| el.name == nm);
        match el.kind {
            SmallSignalKind::Resistor { p, n } => {
                let g = work_arena.pow(RegionKind::Base, el.sym, neg_one_int);
                stamp_two_term(&mut y, &mut b_in, p, n, g);
                stamp_two_term(&mut y_dc, &mut b_in_dc, p, n, g);
            }
            SmallSignalKind::Conductance { p, n } => {
                stamp_two_term(&mut y, &mut b_in, p, n, el.sym);
                stamp_two_term(&mut y_dc, &mut b_in_dc, p, n, el.sym);
            }
            SmallSignalKind::Capacitor { p, n } => {
                let adm = sym_mul(work_arena, s_expr, el.sym);
                stamp_two_term(&mut y, &mut b_in, p, n, adm);
            }
            SmallSignalKind::Inductor { p, n } => {
                let b = br_cur;
                br_cur += 1;
                let driven = driven_node_info.map(|(_, d, sgn)| (d, sgn));
                for (nd, sgn_term) in [(p, ExprId::ONE), (n, neg_one_int)] {
                    if nd == 0 {
                        continue;
                    }
                    if let Some((d_nd, v_d)) = driven.filter(|&(d, _)| d == nd) {
                        let _ = d_nd;
                        let rhs_t = sym_mul(work_arena, sgn_term, v_d);
                        b_in[b] = sym_add(work_arena, b_in[b], rhs_t);
                        b_in_dc[b] = sym_add(work_arena, b_in_dc[b], rhs_t);
                    } else {
                        let u = node_compact[nd as usize];
                        add_entry(&mut y, u, b, sgn_term);
                        add_entry(&mut y, b, u, sgn_term);
                        add_entry(&mut y_dc, u, b, sgn_term);
                        add_entry(&mut y_dc, b, u, sgn_term);
                    }
                }
                let neg_sl = work_arena.neg(RegionKind::Base, sym_mul(work_arena, s_expr, el.sym));
                add_entry(&mut y, b, b, neg_sl);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                let driven = driven_node_info.map(|(_, d, sgn)| (d, sgn));
                for (ro, s_out) in [(out_p, ExprId::ONE), (out_n, neg_one_int)] {
                    if ro == 0 {
                        continue;
                    }
                    let r = node_compact[ro as usize];
                    if r == usize::MAX {
                        continue;
                    }
                    for (co, s_in) in [(ctrl_p, ExprId::ONE), (ctrl_n, neg_one_int)] {
                        if co == 0 {
                            continue;
                        }
                        let sgn = sym_mul(work_arena, s_out, s_in);
                        let term = sym_mul(work_arena, sgn, el.sym);
                        if let Some((_, v_d)) = driven.filter(|&(d, _)| d == co) {
                            // Moves `-term * v_d` from LHS to RHS: `-s_out * s_in * gm * v_d`
                            let rhs_t =
                                work_arena.neg(RegionKind::Base, sym_mul(work_arena, term, v_d));
                            b_in[r] = sym_add(work_arena, b_in[r], rhs_t);
                            b_in_dc[r] = sym_add(work_arena, b_in_dc[r], rhs_t);
                        } else {
                            let c = node_compact[co as usize];
                            if c != usize::MAX {
                                add_entry(&mut y, r, c, term);
                                add_entry(&mut y_dc, r, c, term);
                            }
                        }
                    }
                }
            }
            SmallSignalKind::Vsrc { p, n } => {
                let b = br_cur;
                br_cur += 1;
                if p != 0 && node_compact[p as usize] != usize::MAX {
                    let up = node_compact[p as usize];
                    add_entry(&mut y, up, b, ExprId::ONE);
                    add_entry(&mut y, b, up, ExprId::ONE);
                    add_entry(&mut y_dc, up, b, ExprId::ONE);
                    add_entry(&mut y_dc, b, up, ExprId::ONE);
                }
                if n != 0 && node_compact[n as usize] != usize::MAX {
                    let un = node_compact[n as usize];
                    add_entry(&mut y, un, b, neg_one_int);
                    add_entry(&mut y, b, un, neg_one_int);
                    add_entry(&mut y_dc, un, b, neg_one_int);
                    add_entry(&mut y_dc, b, un, neg_one_int);
                }
                if is_src {
                    b_in[b] = ExprId::ONE;
                    b_in_dc[b] = ExprId::ONE;
                    found_src = true;
                }
            }
            SmallSignalKind::Isrc { p, n } => {
                if is_src {
                    if p != 0 && node_compact[p as usize] != usize::MAX {
                        let up = node_compact[p as usize];
                        b_in[up] = sym_add(work_arena, b_in[up], ExprId::ONE);
                        b_in_dc[up] = sym_add(work_arena, b_in_dc[up], ExprId::ONE);
                    }
                    if n != 0 && node_compact[n as usize] != usize::MAX {
                        let un = node_compact[n as usize];
                        b_in[un] = sym_sub(work_arena, b_in[un], ExprId::ONE);
                        b_in_dc[un] = sym_sub(work_arena, b_in_dc[un], ExprId::ONE);
                    }
                    found_src = true;
                }
            }
        }
    }

    if !found_src && source_name.is_none() {
        let mut br_scan = n_node_unk;
        for el in &graph.elements {
            match el.kind {
                SmallSignalKind::Inductor { .. } => br_scan += 1,
                SmallSignalKind::Vsrc { .. } => {
                    b_in[br_scan] = ExprId::ONE;
                    b_in_dc[br_scan] = ExprId::ONE;
                    break;
                }
                SmallSignalKind::Isrc { p, n } => {
                    if p != 0 && node_compact[p as usize] != usize::MAX {
                        b_in[node_compact[p as usize]] = ExprId::ONE;
                        b_in_dc[node_compact[p as usize]] = ExprId::ONE;
                    }
                    if n != 0 && node_compact[n as usize] != usize::MAX {
                        b_in[node_compact[n as usize]] = neg_one_int;
                        b_in_dc[node_compact[n as usize]] = neg_one_int;
                    }
                    break;
                }
                _ => {}
            }
        }
    }

    // Build e_out over compact unknowns.
    let mut e_out = vec![ExprId::ZERO; n_unk];
    let map_node = |orig: u32| -> Option<usize> {
        if orig == 0 || (orig as usize) >= reduced.node_map.len() {
            return None;
        }
        let mapped = reduced.node_map[orig as usize];
        if mapped == 0 || mapped == u32::MAX {
            None
        } else {
            let u = node_compact[mapped as usize];
            if u == usize::MAX {
                None
            } else {
                Some(u)
            }
        }
    };
    if let Some(up) = map_node(orig_out_p) {
        e_out[up] = ExprId::ONE;
    }
    if let Some(un) = map_node(orig_out_n) {
        e_out[un] = neg_one_int;
    }

    // Transpose Y_red and Y_red(0).
    let mut yt = SymMatrix::zeros(work_arena, n_unk, n_unk);
    let mut yt_dc = SymMatrix::zeros(work_arena, n_unk, n_unk);
    for r in 0..n_unk {
        for c in 0..n_unk {
            yt.set(c, r, y.get(r, c));
            yt_dc.set(c, r, y_dc.get(r, c));
        }
    }

    let solve_rhs_cramer = |mat: &SymMatrix| -> Result<(ExprId, Vec<ExprId>), CircuitError> {
        let mut nz_count = 0usize;
        let mut single_nz: Option<(usize, ExprId)> = None;
        for (r, &v) in e_out.iter().enumerate() {
            if v != ExprId::ZERO {
                nz_count += 1;
                single_nz = Some((r, v));
            }
        }
        if n_unk <= 3 {
            let det = match n_unk {
                1 => mat.get(0, 0),
                2 => mat_det_2x2(
                    work_arena,
                    &[mat.get(0, 0), mat.get(0, 1), mat.get(1, 0), mat.get(1, 1)],
                ),
                3 => mat_det_3x3(work_arena, &mat.entries),
                _ => unreachable!(),
            };
            if det == ExprId::ZERO {
                return Err(CircuitError::Singular);
            }
            let mut nums = vec![ExprId::ZERO; n_unk];
            for col in 0..n_unk {
                let mut m = mat.entries.clone();
                for r in 0..n_unk {
                    m[r * n_unk + col] = e_out[r];
                }
                nums[col] = match n_unk {
                    1 => m[0],
                    2 => mat_det_2x2(work_arena, &[m[0], m[1], m[2], m[3]]),
                    3 => mat_det_3x3(work_arena, &m),
                    _ => unreachable!(),
                };
            }
            Ok((det, nums))
        } else if n_unk <= 12 && nz_count == 1 {
            // Single-pass row-0 cofactor expansion: reorders `e_out`'s single non-zero row
            // `r0` to row 0 (multiplying both det and numerators by `(-1)^r0`) and shares
            // one `2^n_unk` cofactor memo across `det` and all `n_unk` Cramer numerators.
            let (r0, s0) = single_nz.expect("nz_count == 1");
            let mut a_reordered = Vec::with_capacity(n_unk * n_unk);
            a_reordered.extend_from_slice(&mat.entries[r0 * n_unk..(r0 + 1) * n_unk]);
            for r in 0..n_unk {
                if r != r0 {
                    a_reordered.extend_from_slice(&mat.entries[r * n_unk..(r + 1) * n_unk]);
                }
            }
            let mut memo = vec![None; 1usize << n_unk];
            let full_mask = ((1u32 << n_unk) - 1) as u16;
            let mut det_reordered = ExprId::ZERO;
            let mut nums = vec![ExprId::ZERO; n_unk];
            for col in 0..n_unk {
                let minor = sparse_laplace_det_rec(
                    work_arena,
                    &a_reordered,
                    n_unk,
                    1,
                    full_mask & !(1u16 << col),
                    &mut memo,
                );
                if minor == ExprId::ZERO {
                    continue;
                }
                let signed_minor = if col % 2 == 0 {
                    minor
                } else {
                    work_arena.neg(RegionKind::Base, minor)
                };
                nums[col] = if s0 == ExprId::ONE {
                    signed_minor
                } else {
                    sym_mul(work_arena, s0, signed_minor)
                };
                let a0c = a_reordered[col];
                if a0c != ExprId::ZERO {
                    det_reordered = sym_add(
                        work_arena,
                        det_reordered,
                        sym_mul(work_arena, a0c, signed_minor),
                    );
                }
            }
            if det_reordered == ExprId::ZERO {
                return Err(CircuitError::Singular);
            }
            Ok((det_reordered, nums))
        } else if n_unk <= 12 {
            let det = sparse_laplace_det(work_arena, &mat.entries, n_unk);
            if det == ExprId::ZERO {
                return Err(CircuitError::Singular);
            }
            let mut nums = vec![ExprId::ZERO; n_unk];
            for col in 0..n_unk {
                let mut m = mat.entries.clone();
                for r in 0..n_unk {
                    m[r * n_unk + col] = e_out[r];
                }
                nums[col] = sparse_laplace_det(work_arena, &m, n_unk);
            }
            Ok((det, nums))
        } else {
            let sol =
                zym_linalg::sym_solve(work_arena, mat, &e_out).ok_or(CircuitError::Singular)?;
            Ok((ExprId::ONE, sol))
        }
    };

    // Solve Y_red^T(s) z = e_out and Y_red(0)^T z_dc = e_out cleanly.
    let (det_sym, z_num) = solve_rhs_cramer(&yt)?;
    let (det_dc_sym, z_dc_num) =
        solve_rhs_cramer(&yt_dc).unwrap_or_else(|_| (det_sym, z_num.clone()));

    let node_to_unk: Vec<Option<usize>> = (0..reduced.node_map.len())
        .map(|orig| map_node(orig as u32))
        .collect();

    Ok(SymbolicTransposeSolution {
        det_sym,
        det_dc_sym,
        z_num,
        z_dc_num,
        node_to_unk,
        b_in,
        b_in_dc,
    })
}

/// Evaluates `H(s) = z(s)^T b_in` and `Z_i(s) = z[p_i] - z[n_i]`, cancelling
/// `det_sym` in `O(1)` when `det_sym != ExprId::ONE`.
impl SymbolicTransposeSolution {
    pub fn transfer_expr(&self, arena: &Arena) -> ExprId {
        let mut acc = ExprId::ZERO;
        for (&zn, &bi) in self.z_num.iter().zip(self.b_in.iter()) {
            acc = sym_add(arena, acc, sym_mul(arena, zn, bi));
        }
        if self.det_sym == ExprId::ONE {
            acc
        } else {
            let inv = arena.pow(
                RegionKind::Base,
                self.det_sym,
                arena.int(RegionKind::Base, -1),
            );
            sym_mul(arena, acc, inv)
        }
    }

    pub fn transfer_numer(&self, arena: &Arena) -> ExprId {
        let mut acc = ExprId::ZERO;
        for (&zn, &bi) in self.z_num.iter().zip(self.b_in.iter()) {
            acc = sym_add(arena, acc, sym_mul(arena, zn, bi));
        }
        acc
    }

    /// Pure-DC transfer numerator `H(0)` from `Y_red(0)^T`.
    pub fn transfer_dc_numer(&self, arena: &Arena) -> ExprId {
        let mut acc = ExprId::ZERO;
        for (&zn, &bi) in self.z_dc_num.iter().zip(self.b_in_dc.iter()) {
            acc = sym_add(arena, acc, sym_mul(arena, zn, bi));
        }
        acc
    }

    /// Pure-DC transfer expression `H(0)` from `Y_red(0)^T`.
    #[allow(dead_code)]
    pub fn transfer_dc_expr(&self, arena: &Arena) -> ExprId {
        let num = self.transfer_dc_numer(arena);
        if num == ExprId::ZERO || self.det_dc_sym == ExprId::ONE {
            num
        } else {
            let inv = arena.pow(
                RegionKind::Base,
                self.det_dc_sym,
                arena.int(RegionKind::Base, -1),
            );
            sym_mul(arena, num, inv)
        }
    }

    /// Pure-DC transimpedance numerator `Z_i_num(0) = z_dc[p] - z_dc[n]` from `Y_red(0)^T`.
    pub fn transimpedance_dc_numer(&self, arena: &Arena, orig_p: u32, orig_n: u32) -> ExprId {
        let zp = self
            .node_to_unk
            .get(orig_p as usize)
            .copied()
            .flatten()
            .map_or(ExprId::ZERO, |u| self.z_dc_num[u]);
        let zn = self
            .node_to_unk
            .get(orig_n as usize)
            .copied()
            .flatten()
            .map_or(ExprId::ZERO, |u| self.z_dc_num[u]);
        sym_sub(arena, zp, zn)
    }

    /// Pure-DC transimpedance expression `Z_i(0)` from `Y_red(0)^T`.
    #[allow(dead_code)]
    pub fn transimpedance_dc_expr(&self, arena: &Arena, orig_p: u32, orig_n: u32) -> ExprId {
        let num = self.transimpedance_dc_numer(arena, orig_p, orig_n);
        if num == ExprId::ZERO || self.det_dc_sym == ExprId::ONE {
            num
        } else {
            let inv = arena.pow(
                RegionKind::Base,
                self.det_dc_sym,
                arena.int(RegionKind::Base, -1),
            );
            sym_mul(arena, num, inv)
        }
    }

    /// Returns the numerator `Z_i_num(s) = z_num[p] - z_num[n]` (before dividing by `det_sym`).
    pub fn transimpedance_numer(&self, arena: &Arena, orig_p: u32, orig_n: u32) -> ExprId {
        let zp = self
            .node_to_unk
            .get(orig_p as usize)
            .copied()
            .flatten()
            .map_or(ExprId::ZERO, |u| self.z_num[u]);
        let zn = self
            .node_to_unk
            .get(orig_n as usize)
            .copied()
            .flatten()
            .map_or(ExprId::ZERO, |u| self.z_num[u]);
        sym_sub(arena, zp, zn)
    }

    /// Returns `Z_i(s) / H(s)` with common `det_sym` cancelled in `O(1)`!
    pub fn input_referred_ratio(&self, arena: &Arena, orig_p: u32, orig_n: u32) -> ExprId {
        let z_num_i = self.transimpedance_numer(arena, orig_p, orig_n);
        let h_num = self.transfer_numer(arena);
        if z_num_i == ExprId::ZERO || h_num == ExprId::ZERO {
            return ExprId::ZERO;
        }
        let inv_h = arena.pow(RegionKind::Base, h_num, arena.int(RegionKind::Base, -1));
        sym_mul(arena, z_num_i, inv_h)
    }
}
