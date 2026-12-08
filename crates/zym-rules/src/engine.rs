//! Feature-gated strategy DAG and explicit-stack bottom-up rewriter.
//!
//! * [`Strategy`] is a small compile-time DAG: `Chain` (SymPy `tuple`),
//!   `Choose` (SymPy `list`, minimum [`Measure`], original-first on ties),
//!   `Leaf(RuleId)` and `Fixpoint { body, max_iters }`.
//! * [`Rewriter`] applies a strategy with an explicit post-order stack and a
//!   `hashbrown::HashMap<ExprId, (ExprId, bool)>` settled memo
//!   (`docs/research/08-alkahest.md` §4.3), so shared sub-DAGs are rewritten
//!   once and fully settled subtrees are never revisited.
//! * [`ground_table`] holds exact special values and inverse function pairs
//!   (Fu `TR4` special angles with denominators `{1,2,3,4,6}`).
//! * [`monotonic_trs`] holds algebraic/log/exp/power identities that strictly
//!   reduce `count_ops`.
//!
//! Intermediate expressions live in [`RegionKind::Scratch`]; the public
//! entry points promote the final result with [`Arena::promote_to_base`].

use hashbrown::HashMap;
use smallvec::SmallVec;
use zym_core::{
    Arena, ConstId, ExprId, ExtKind, FeatFlags, FunKind, NodeFlags, Op, RegionKind, SymbolId,
};

use crate::cost::{Measure, MeasureMode};
use crate::discr_net::{DiscriminationNet, Head, RuleGate};
use crate::rules_table::{apply_table_rule, TableRule, RULES};

/// Identity of a rule inside a [`RuleDb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RuleId(pub u16);

impl RuleId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Rewrite context handed to a rule: the arena plus the region new nodes are
/// interned in.
pub struct RuleCtx<'a> {
    pub arena: &'a Arena,
    pub region: RegionKind,
}

/// A rewrite rule: head for discrimination-net indexing plus a total function
/// that returns `Some(new)` when it fires.
#[derive(Clone, Copy)]
pub struct Rule {
    pub name: &'static str,
    pub head: Option<Head>,
    pub apply: for<'a> fn(&RuleCtx<'a>, ExprId) -> Option<ExprId>,
}

/// Rule table with a discrimination net over root heads.
#[derive(Default)]
pub struct RuleDb {
    rules: Vec<Rule>,
    gates: Vec<RuleGate>,
    tables: Vec<Option<&'static TableRule>>,
    net: DiscriminationNet<RuleId>,
}

impl RuleDb {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, rule: Rule) -> RuleId {
        self.add_gated(rule, RuleGate::NONE)
    }

    /// Registers a rule with explicit `O(1)` feature/size gates.
    pub fn add_gated(&mut self, rule: Rule, gate: RuleGate) -> RuleId {
        let id = RuleId(self.rules.len() as u16);
        self.rules.push(rule);
        self.gates.push(gate);
        self.tables.push(None);
        match rule.head {
            Some(head) => self.net.insert_gated(head, id, gate),
            None => self.net.insert_any_gated(id, gate),
        }
        id
    }

    /// Registers a curated [`TableRule`] under its computed gate and head.
    pub fn add_table(&mut self, table: &'static TableRule) -> RuleId {
        let id = RuleId(self.rules.len() as u16);
        self.rules.push(Rule {
            name: table.name,
            head: Some(Head {
                op: table.head_op,
                fun: table.head_fun,
            }),
            apply: table_placeholder_rule,
        });
        let gate = RuleGate::new(table.req_feat_mask, table.min_ops, table.pattern_ops);
        self.gates.push(gate);
        self.tables.push(Some(table));
        self.net.insert_gated(
            Head {
                op: table.head_op,
                fun: table.head_fun,
            },
            id,
            gate,
        );
        id
    }

    pub fn gate(&self, id: RuleId) -> RuleGate {
        self.gates[id.index()]
    }

    pub fn is_table_rule(&self, id: RuleId) -> bool {
        self.tables[id.index()].is_some()
    }

    pub fn get(&self, id: RuleId) -> &Rule {
        &self.rules[id.index()]
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Applies a single rule, including table-rule interpretation.
    pub fn apply_rule(
        &self,
        ctx: &RuleCtx<'_>,
        id: RuleId,
        subject: ExprId,
        assume_real: bool,
    ) -> Option<ExprId> {
        match self.tables[id.index()] {
            Some(table) => apply_table_rule(ctx, table, subject, assume_real),
            None => (self.rules[id.index()].apply)(ctx, subject),
        }
    }

    /// Runs every rule whose head matches `id`'s root head (plus wildcard
    /// rules), in bucket order, returning the first rewrite.
    pub fn apply_at(&self, ctx: &RuleCtx<'_>, id: ExprId) -> Option<(RuleId, ExprId)> {
        let head = Head::of_node(ctx.arena, id);
        for rule_id in self.net.candidates(head) {
            if let Some(out) = self.apply_rule(ctx, rule_id, id, true) {
                return Some((rule_id, out));
            }
        }
        None
    }

    /// Gated candidate ids for a node, longest pattern first.
    pub fn candidates_gated(
        &self,
        arena: &Arena,
        id: ExprId,
        max_pattern_ops: Option<u16>,
        out: &mut Vec<RuleId>,
    ) {
        out.clear();
        let meta = arena.meta(id);
        self.net.candidates_gated_into(
            Head::of_node(arena, id),
            meta.feat_mask,
            meta.n_ops,
            max_pattern_ops,
            out,
        );
    }

    /// Rule ids that can fire at `id`, for tests/diagnostics.
    pub fn candidates_at(&self, arena: &Arena, id: ExprId) -> Vec<RuleId> {
        self.net.candidates(Head::of_node(arena, id))
    }
}

fn table_placeholder_rule(_ctx: &RuleCtx<'_>, _id: ExprId) -> Option<ExprId> {
    None
}

/// Whole-expression transform used by the `TR0` algebraic stage.
pub type GlobalFn = fn(&Arena, ExprId) -> ExprId;

/// Compile-time strategy DAG.
#[derive(Clone, Debug)]
pub enum Strategy {
    /// Identity.
    Nil,
    /// Single rule applied bottom-up over the input.
    Leaf(RuleId),
    /// Whole-expression transform applied once at the root (`TR0`).
    Global(GlobalFn),
    /// Sequential pipeline (SymPy `tuple`).
    Chain(Vec<Strategy>),
    /// Evaluate every branch on the same input and keep the minimum
    /// [`Measure`]; the original wins ties (SymPy `list` / `min`).
    Choose(Vec<Strategy>),
    /// Repeat `body` until a fixed point or `max_iters`.
    Fixpoint {
        body: Box<Strategy>,
        max_iters: usize,
    },
}

impl Strategy {
    pub fn chain(parts: Vec<Strategy>) -> Self {
        Self::Chain(parts)
    }

    pub fn choose(parts: Vec<Strategy>) -> Self {
        Self::Choose(parts)
    }

    pub fn fixpoint(body: Strategy, max_iters: usize) -> Self {
        Self::Fixpoint {
            body: Box::new(body),
            max_iters,
        }
    }

    /// SymPy `greedy(f)`: keep the smaller of the original and `f(original)`.
    pub fn greedy(body: Strategy) -> Self {
        Self::Choose(vec![Self::Nil, body])
    }
}

/// Default fixpoint iteration cap (`docs/research/08-alkahest.md` §4.3).
pub const DEFAULT_MAX_ITERATIONS: usize = 100;

/// Default cap on committed rewrites per [`Rewriter::normalize`] call. Every
/// committed rewrite strictly reduces the active measure, so the cap is a
/// safety belt rather than the termination argument.
pub const DEFAULT_MAX_REWRITES: usize = 4096;

/// Configuration for the monotonic Stage-1 normalizer (`simplify_fast`).
#[derive(Clone, Copy, Debug)]
pub struct RewriteConfig {
    /// Active simplicity measure.
    pub mode: MeasureMode,
    /// `L_max` budget: patterns whose structural op count exceeds this are
    /// never tested (SimpliPy Algorithm 5's longest-match-first knob).
    pub max_pattern_ops: Option<u16>,
    /// Outer fixed-point cap.
    pub max_iterations: usize,
    /// Total committed rewrite cap.
    pub max_rewrites: usize,
    /// Use the hash-indexed ground constant/special-value cache.
    pub ground_cache: bool,
    /// Enable the curated Stage-1 table rules.
    pub stage1_rules: bool,
    /// Treat symbols as real numbers. Disabling this skips identities that
    /// depend on real branch cuts (`sqrt(x^2) -> |x|`, `log(exp(x)) -> x`).
    pub assume_real: bool,
}

impl Default for RewriteConfig {
    fn default() -> Self {
        Self {
            mode: MeasureMode::Ops,
            max_pattern_ops: None,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_rewrites: DEFAULT_MAX_REWRITES,
            ground_cache: true,
            stage1_rules: true,
            assume_real: true,
        }
    }
}

impl RewriteConfig {
    /// General `simplify_fast` configuration: pure `count_ops`, full table.
    pub const fn fast() -> Self {
        Self {
            mode: MeasureMode::Ops,
            max_pattern_ops: None,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_rewrites: DEFAULT_MAX_REWRITES,
            ground_cache: true,
            stage1_rules: true,
            assume_real: true,
        }
    }

    /// `L_max`-limited configuration for throughput/compression trade-offs.
    pub const fn with_max_pattern_ops(mut self, max: u16) -> Self {
        self.max_pattern_ops = Some(max);
        self
    }

    /// Trig-aware measure (`(n_trig, n_ops)`) with the same safeguards.
    pub const fn trig_ops() -> Self {
        Self {
            mode: MeasureMode::TrigOps,
            ..Self::fast()
        }
    }

    /// Complex-safe configuration: real-branch identities are skipped.
    pub const fn complex_safe() -> Self {
        Self {
            assume_real: false,
            ..Self::fast()
        }
    }
}

/// Hash-indexed cache of exact ground folds.
///
/// Keyed by `NodeMeta::hash64`; entries carry the input `ExprId` and the fold
/// result (`None` caches "not exactly foldable") for structural verification
/// on hash collisions. The cache lives for one [`Rewriter::normalize`] call,
/// so it can never retain scratch ids or grow without bound.
pub struct GroundCache {
    entries: HashMap<u64, SmallVec<[(ExprId, Option<ExprId>); 1]>>,
    pub hits: u64,
    pub misses: u64,
}

impl Default for GroundCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }
}

impl GroundCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }

    fn lookup(&mut self, arena: &Arena, id: ExprId) -> Option<Option<ExprId>> {
        let h = arena.meta(id).hash64;
        let bucket = self.entries.get(&h)?;
        for &(input, out) in bucket {
            if input == id || crate::ac_matcher::expr_eq(arena, input, id) {
                self.hits += 1;
                return Some(out);
            }
        }
        None
    }

    fn insert(&mut self, arena: &Arena, id: ExprId, out: Option<ExprId>) {
        let h = arena.meta(id).hash64;
        self.entries.entry(h).or_default().push((id, out));
        self.misses += 1;
    }

    pub fn len(&self) -> usize {
        self.entries.values().map(|v| v.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Whether a rule head can occur anywhere in `root`'s subtree.
///
/// Uses the `O(1)` bottom-up `feat_mask` aggregate. Heads without a dedicated
/// feature bit (integers, zero, extensions) always pass, so the gate is
/// conservative: it can only skip passes that are provably inert.
#[inline]
fn head_present(arena: &Arena, root: ExprId, head: Head) -> bool {
    let feat = arena.meta(root).feat_mask;
    let bit = match head.op {
        Op::Fun => match head.fun {
            None => FeatFlags::HAS_FUN,
            Some(kind) => kind.feat_bit(),
        },
        Op::Mul => FeatFlags::HAS_MUL,
        Op::Add => FeatFlags::HAS_ADD,
        Op::Pow => FeatFlags::HAS_POW,
        Op::Sym => FeatFlags::HAS_SYM,
        Op::Rat => FeatFlags::HAS_RAT,
        _ => return true,
    };
    feat & bit != 0
}

/// Bottom-up rewriter with a settled memo.
pub struct Rewriter<'a> {
    pub arena: &'a Arena,
    pub db: &'a RuleDb,
    pub region: RegionKind,
    /// `original id -> (rewritten id, subtree fully settled)`.
    pub settled: HashMap<ExprId, (ExprId, bool)>,
    pub max_iterations: usize,
    /// Per-call ground cache used by [`Self::normalize`].
    pub ground_cache: GroundCache,
    candidate_buf: Vec<RuleId>,
}

impl<'a> Rewriter<'a> {
    pub fn new(arena: &'a Arena, db: &'a RuleDb) -> Self {
        Self {
            arena,
            db,
            region: RegionKind::Scratch,
            settled: HashMap::new(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            ground_cache: GroundCache::new(),
            candidate_buf: Vec::new(),
        }
    }

    pub fn with_region(mut self, region: RegionKind) -> Self {
        self.region = region;
        self
    }

    /// Runs `strategy` on `root` and returns the scratch-region result.
    pub fn run(&mut self, strategy: &Strategy, root: ExprId) -> ExprId {
        match strategy {
            Strategy::Nil => root,
            Strategy::Leaf(rule) => self.run_rule(*rule, root),
            Strategy::Global(f) => f(self.arena, root),
            Strategy::Chain(parts) => {
                let mut cur = root;
                for part in parts {
                    cur = self.run(part, cur);
                }
                cur
            }
            Strategy::Choose(parts) => {
                let mut best = root;
                let mut best_m = Measure::of(self.arena, root);
                for part in parts {
                    let cand = self.run(part, root);
                    let m = Measure::of(self.arena, cand);
                    if m < best_m {
                        best = cand;
                        best_m = m;
                    }
                }
                best
            }
            Strategy::Fixpoint { body, max_iters } => {
                let cap = (*max_iters).min(self.max_iterations);
                let mut cur = root;
                for _ in 0..cap {
                    let next = self.run(body, cur);
                    if next == cur {
                        break;
                    }
                    cur = next;
                }
                cur
            }
        }
    }

    /// Runs a single rule bottom-up with the settled memo.
    ///
    /// A rule whose exact head (operator and, for `Fun`, function kind) is
    /// absent from the whole tree cannot fire anywhere, so the pass returns
    /// the input without rebuilding the DAG. The feature mask is an
    /// `O(1)` bottom-up aggregate, which is what makes the repeated
    /// full-tree passes in the Fu strategy cheap when they are provably
    /// inert (p5d3 trigsimp gating).
    pub fn run_rule(&mut self, rule: RuleId, root: ExprId) -> ExprId {
        if let Some(head) = self.db.get(rule).head {
            if !head_present(self.arena, root, head) {
                return root;
            }
        }
        let db = self.db;
        self.bottom_up(root, |ctx, id| {
            db.apply_rule(ctx, rule, id, true).filter(|&out| out != id)
        })
    }

    /// Bottom-up pass applying `f` at every rebuilt node.
    ///
    /// Uses an explicit `(ExprId, next_child)` stack; no call-stack recursion
    /// over the expression DAG.
    pub fn bottom_up<F>(&mut self, root: ExprId, mut f: F) -> ExprId
    where
        F: FnMut(&RuleCtx<'_>, ExprId) -> Option<ExprId>,
    {
        self.settled.clear();
        let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
        let ctx = RuleCtx {
            arena: self.arena,
            region: self.region,
        };
        while let Some(&(id, next)) = stack.last() {
            let children = self.arena.children_of(id);
            if next < children.len() {
                let child = children[next];
                stack.last_mut().expect("non-empty").1 += 1;
                if child != id && !self.settled.contains_key(&child) {
                    stack.push((child, 0));
                }
                continue;
            }
            stack.pop();
            let node = self.arena.node(id);
            let mut unchanged = true;
            let rebuilt = if node.is_leaf() {
                id
            } else {
                let mut new_children = Vec::with_capacity(children.len());
                for &c in children {
                    let nc = self.settled.get(&c).map(|&(r, _)| r).unwrap_or(c);
                    if nc != c {
                        unchanged = false;
                    }
                    new_children.push(nc);
                }
                if unchanged {
                    id
                } else {
                    rebuild_node(self.arena, self.region, id, &new_children)
                }
            };
            let out = f(&ctx, rebuilt).unwrap_or(rebuilt);
            if out != rebuilt {
                unchanged = false;
            }
            self.settled.insert(id, (out, unchanged));
        }
        self.settled.get(&root).map(|&(r, _)| r).unwrap_or(root)
    }

    /// Result of the last [`Self::bottom_up`] pass for `id`.
    pub fn settled_result(&self, id: ExprId) -> Option<(ExprId, bool)> {
        self.settled.get(&id).copied()
    }

    // ------------------------------------------------------------------
    // Monotonic Stage-1 normalizer (SimpliPy Algorithm 5)
    // ------------------------------------------------------------------

    /// Top-down → bottom-up → retry normalization with a ground cache.
    ///
    /// The explicit-stack state machine mirrors SimpliPy's `ApplyRules`:
    ///
    /// * `Visit` tries Stage-0 ground folding and Stage-1 rules **before**
    ///   descending, so `log(exp(big)) -> big` prunes whole subtrees;
    /// * `Rebuild` rewrites children, rebuilds the canonical node in
    ///   [`Self::region`], and retries Stage 1 on the rebuilt node;
    /// * `Alias` records the settled result of a rewritten root.
    ///
    /// Every committed rewrite strictly reduces [`RewriteConfig::mode`] and
    /// never increases `count_ops`, so the pass terminates even without the
    /// `max_rewrites` safety cap.
    pub fn normalize(&mut self, root: ExprId, config: &RewriteConfig) -> ExprId {
        enum Frame {
            Visit(ExprId),
            Rebuild(ExprId),
            Alias(ExprId, ExprId),
        }

        self.settled.clear();
        self.ground_cache.clear();
        self.candidate_buf.clear();
        let mut stack: Vec<Frame> = vec![Frame::Visit(root)];
        let mut committed: usize = 0;
        let max_rewrites = config.max_rewrites.max(1);
        let ctx = RuleCtx {
            arena: self.arena,
            region: self.region,
        };

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Visit(id) => {
                    if self.settled.contains_key(&id) {
                        continue;
                    }
                    if committed < max_rewrites {
                        if let Some(out) = self.try_rewrite(&ctx, id, config) {
                            committed += 1;
                            stack.push(Frame::Alias(id, out));
                            stack.push(Frame::Visit(out));
                            continue;
                        }
                    }
                    let node = self.arena.node(id);
                    if node.is_leaf() {
                        self.settled.insert(id, (id, true));
                        continue;
                    }
                    stack.push(Frame::Rebuild(id));
                    for &child in self.arena.children_of(id).iter().rev() {
                        if !self.settled.contains_key(&child) {
                            stack.push(Frame::Visit(child));
                        }
                    }
                }
                Frame::Rebuild(id) => {
                    let children = self.arena.children_of(id);
                    let mut changed = false;
                    let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                    for &c in children {
                        let nc = self.settled.get(&c).map(|&(r, _)| r).unwrap_or(c);
                        if nc != c {
                            changed = true;
                        }
                        new_children.push(nc);
                    }
                    if !changed {
                        self.settled.insert(id, (id, true));
                        continue;
                    }
                    let rebuilt = rebuild_node(self.arena, self.region, id, &new_children);
                    if committed < max_rewrites {
                        if let Some(out) = self.try_rewrite(&ctx, rebuilt, config) {
                            committed += 1;
                            stack.push(Frame::Alias(id, out));
                            stack.push(Frame::Visit(out));
                            continue;
                        }
                    }
                    self.settled.insert(id, (rebuilt, true));
                }
                Frame::Alias(id, out) => {
                    let (result, changed) = self.settled.get(&out).copied().unwrap_or((out, false));
                    self.settled.insert(id, (result, changed || result != id));
                }
            }
        }

        self.settled.get(&root).map(|&(r, _)| r).unwrap_or(root)
    }

    /// One top-down rewrite attempt: ground fold first, then Stage-1 rules in
    /// longest-pattern-first bucket order, committing only strict reductions.
    pub fn try_rewrite(
        &mut self,
        ctx: &RuleCtx<'_>,
        id: ExprId,
        config: &RewriteConfig,
    ) -> Option<ExprId> {
        if config.ground_cache && is_closed(ctx.arena, id) {
            match self.ground_cache.lookup(ctx.arena, id) {
                Some(Some(out)) => {
                    if commit_ok(ctx.arena, config, out, id) {
                        return Some(out);
                    }
                }
                Some(None) => {}
                None => {
                    let folded = fold_ground_exact(ctx, id);
                    let committed = folded.filter(|&out| commit_ok(ctx.arena, config, out, id));
                    self.ground_cache.insert(ctx.arena, id, committed);
                    if committed.is_some() {
                        return committed;
                    }
                }
            }
        }

        if !config.stage1_rules {
            return None;
        }

        let mut buf = std::mem::take(&mut self.candidate_buf);
        self.db
            .candidates_gated(ctx.arena, id, config.max_pattern_ops, &mut buf);
        let mut chosen = None;
        for &rule_id in buf.iter() {
            if let Some(out) = self.db.apply_rule(ctx, rule_id, id, config.assume_real) {
                if commit_ok(ctx.arena, config, out, id) {
                    chosen = Some(out);
                    break;
                }
            }
        }
        self.candidate_buf = buf;
        chosen
    }
}

#[inline]
fn commit_ok(arena: &Arena, config: &RewriteConfig, candidate: ExprId, original: ExprId) -> bool {
    candidate != original
        && config.mode.strictly_reduces(arena, candidate, original)
        && arena.meta(candidate).n_ops <= arena.meta(original).n_ops
}

/// A closed subtree contains no free symbols and no custom functions.
#[inline]
pub fn is_closed(arena: &Arena, id: ExprId) -> bool {
    arena.meta(id).feat_mask & (FeatFlags::HAS_SYM | FeatFlags::HAS_CUSTOM_FUN) == 0
}

/// Stage-0 exact fold for a **closed** subtree.
///
/// Only mathematically exact operations are performed: special-angle values,
/// exact rational powers/roots, `|q|`, and the inverse-pair/ground entries of
/// [`ground_table`]. General transcendental floats are never materialized.
pub fn fold_ground_exact(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    match arena.op(id) {
        Op::Fun => {
            let kind = arena.fun_kind(id)?;
            let args = arena.children_of(id);
            if args.len() != 1 {
                return None;
            }
            if matches!(kind, FunKind::Abs) {
                // Exact complex literals have an exact modulus: |i| = 1,
                // |3+4i| = 5. This must run before any `abs(z)^2 -> z^2`
                // rewrite can be considered.
                if let Some(z) = exact_complex(arena, args[0], 0) {
                    if let Some((n, d)) = complex_abs(z) {
                        return exact_rat(ctx, n, d);
                    }
                }
                if let Some((n, d)) = expr_rational(arena, args[0]) {
                    let n = if n < 0 { -n } else { n };
                    return exact_rat(ctx, n, d);
                }
            }
            if kind == FunKind::Sqrt {
                // Principal exact square root of a genuinely complex literal:
                // sqrt(-7+24i) = 3+4i, so sqrt((3+4i)^2) = 3+4i. Purely real
                // arguments keep the real-domain `sqrt_value` policy below.
                if let Some(z) = exact_complex(arena, args[0], 0) {
                    if let Some(root) = complex_sqrt_principal(z) {
                        return complex_expr(ctx, root);
                    }
                }
                // sqrt(-k^2) = k*I for a positive exact square: align the
                // `Fun(Sqrt, ...)` leaf with `Pow(-1, 1/2) -> I`, so
                // sqrt(-1) -> I, sqrt(-4) -> 2*I and sqrt(-9/4) -> (3/2)*I.
                // Non-square negative radicands stay in the real-domain path.
                if let Some((n, d)) = expr_rational(arena, args[0]) {
                    if n < 0 {
                        if let Some((root_n, root_d)) = exact_sqrt_rational(-n, d) {
                            let i = arena.const_in_region(ctx.region, ConstId::I);
                            if (root_n, root_d) == (1, 1) {
                                return Some(i);
                            }
                            let coeff = exact_rat(ctx, root_n, root_d)?;
                            return Some(arena.mul(ctx.region, &[coeff, i]));
                        }
                    }
                }
            }
            ground_table(ctx, id)
        }
        Op::Pow => {
            let children = arena.children_of(id);
            if children.len() != 2 {
                return None;
            }
            fold_rational_pow(ctx, children[0], children[1])
        }
        _ => None,
    }
}

fn exact_rat(ctx: &RuleCtx<'_>, num: i128, den: i128) -> Option<ExprId> {
    if den == 0 {
        return None;
    }
    let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
    if num > i64::MAX as i128 || num < i64::MIN as i128 || den > i64::MAX as i128 {
        return None;
    }
    if den == 1 {
        Some(ctx.arena.int(ctx.region, num as i64))
    } else {
        Some(ctx.arena.rat(ctx.region, num as i64, den as i64))
    }
}

/// Exact `(p/q)^e` for an integer `e` with `|e| <= 64`, or `(p/q)^(1/2)` when
/// the rational is a perfect square.
fn fold_rational_pow(ctx: &RuleCtx<'_>, base: ExprId, exp: ExprId) -> Option<ExprId> {
    let (bn, bd) = expr_rational(ctx.arena, base)?;
    let (en, ed) = expr_rational(ctx.arena, exp)?;
    if ed != 1 {
        if (en, ed) == (1, 2) {
            let (n, d) = exact_sqrt_rational(bn, bd)?;
            return exact_rat(ctx, n, d);
        }
        return None;
    }
    if en.abs() > 64 {
        return None;
    }
    if bn == 0 && en < 0 {
        return None;
    }
    let mut num: i128 = 1;
    let mut den: i128 = 1;
    for _ in 0..en.abs() {
        num = num.checked_mul(bn)?;
        den = den.checked_mul(bd)?;
    }
    if en < 0 {
        if num == 0 {
            return None;
        }
        std::mem::swap(&mut num, &mut den);
        if den < 0 {
            num = -num;
            den = -den;
        }
    }
    exact_rat(ctx, num, den)
}

/// Rule database used by [`simplify_fast`]: the curated table plus the exact
/// numeric square-root product rule.
/// `(-1)^(1/2)` is the principal square root of -1, i.e. the canonical
/// imaginary unit. Closed-form quartic roots spell it as a power; folding it
/// keeps Python/SymPy dict keys (`I`) canonical.
fn sqrt_neg_unit(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    if ctx.arena.op(id) != Op::Pow {
        return None;
    }
    let ch = ctx.arena.children_of(id);
    if ch.len() != 2 || expr_rational(ctx.arena, ch[1]) != Some((1, 2)) {
        return None;
    }
    if expr_rational(ctx.arena, ch[0]) == Some((-1, 1)) {
        Some(ctx.arena.const_in_region(ctx.region, ConstId::I))
    } else {
        None
    }
}

fn fast_rule_db() -> &'static RuleDb {
    static DB: std::sync::OnceLock<RuleDb> = std::sync::OnceLock::new();
    DB.get_or_init(|| {
        let mut db = RuleDb::new();
        for rule in RULES {
            db.add_table(rule);
        }
        db.add_gated(
            Rule {
                name: "sqrt-product",
                head: Some(Head {
                    op: Op::Mul,
                    fun: None,
                }),
                apply: monotonic_mul,
            },
            RuleGate::new(FeatFlags::HAS_MUL | FeatFlags::HAS_SQRT, 1, 3),
        );
        db.add(Rule {
            name: "sqrt-neg-unit",
            head: Some(Head {
                op: Op::Pow,
                fun: None,
            }),
            apply: sqrt_neg_unit,
        });
        db
    })
}

/// Monotonic Stage-1 normalization with zero expression bloat.
pub fn simplify_fast(arena: &Arena, expr: ExprId) -> ExprId {
    simplify_fast_with_config(arena, expr, RewriteConfig::fast())
}

/// Monotonic Stage-1 normalization with an explicit configuration.
///
/// The result is guaranteed to satisfy `cost(out) <= cost(in)` under the
/// configured measure **and** `count_ops(out) <= count_ops(in)`; otherwise the
/// original expression is returned unchanged.
pub fn simplify_fast_with_config(arena: &Arena, expr: ExprId, config: RewriteConfig) -> ExprId {
    let _scratch = zym_core::ScratchScope::enter(arena);
    let db = fast_rule_db();
    let mut rw = Rewriter::new(arena, db);
    rw.max_iterations = config.max_iterations;
    let out = rw.normalize(expr, &config);
    let out = arena.promote_to_base(out);
    if config.mode.no_bloat(arena, out, expr) {
        out
    } else {
        arena.promote_to_base(expr)
    }
}

/// Minimum batch length for the parallel batch path.
///
/// Below it the serial loop already runs in microseconds and a Rayon dispatch
/// would cost more than the work it distributes.
pub const BATCH_PARALLEL_MIN_EXPRS: usize = 256;

/// Lowest number of expressions handed to one worker chunk.
#[cfg(not(target_arch = "wasm32"))]
const BATCH_MIN_CHUNK: usize = 64;

/// Highest number of expressions handed to one worker chunk.
#[cfg(not(target_arch = "wasm32"))]
const BATCH_MAX_CHUNK: usize = 512;

/// Normalizes a batch of independent expressions.
///
/// Equivalent to mapping [`simplify_fast`] over `exprs`, but independent
/// expressions are normalised in parallel when the host has more than one
/// thread and the batch is large enough. The results come back in input order
/// and are structurally identical to the sequential path (`Rayon` only
/// distributes the work; it never changes the rewrite order inside one
/// expression).
pub fn simplify_fast_batch(arena: &mut Arena, exprs: &[ExprId]) -> Vec<ExprId> {
    simplify_fast_batch_with_config(arena, exprs, &RewriteConfig::fast())
}

/// Batch [`simplify_fast_with_config`] with an explicit configuration.
///
/// Small batches and single-thread runs take the plain sequential loop, so a
/// microsecond-scale call pays no Rayon dispatch at all.
pub fn simplify_fast_batch_with_config(
    arena: &mut Arena,
    exprs: &[ExprId],
    config: &RewriteConfig,
) -> Vec<ExprId> {
    if exprs.len() < BATCH_PARALLEL_MIN_EXPRS {
        return simplify_fast_serial(arena, exprs, config);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if zym_core::parallel::par_width() > 1 {
            if let Some(out) = simplify_fast_parallel(arena, exprs, config) {
                return out;
            }
        }
    }
    simplify_fast_serial(arena, exprs, config)
}

fn simplify_fast_serial(arena: &Arena, exprs: &[ExprId], config: &RewriteConfig) -> Vec<ExprId> {
    exprs
        .iter()
        .map(|&expr| simplify_fast_with_config(arena, expr, *config))
        .collect()
}

/// Parallel batch normalization.
///
/// Each worker owns a private arena: the input DAG is copied in, rewritten
/// with the worker's own scratch region (so the caller's `ScratchScope` lock
/// and shard locks are never touched), and the final expressions are promoted
/// back into the caller's arena by the caller thread in input order, so the
/// `ExprId` sequence is deterministic for a given thread count.
///
/// Promotion is pipelined: the caller thread starts copying chunk 0 back as
/// soon as it lands, while the remaining chunks are still being rewritten.
/// Only published input nodes are read by the workers, so the caller thread is
/// the only writer to the caller arena.
///
/// Both directions use [`PreservingCopy`], not [`Arena::copy_expr_from`]: the
/// canonical `add`/`mul` constructors flatten nested sums and products, which
/// would hand the rewriter a different input DAG (and a different no-bloat
/// baseline) than the serial path receives.
///
/// Returns `None` when an expression cannot be reproduced across arenas
/// (unknown function or malformed extension record); the caller then runs the
/// whole batch on the serial path.
#[cfg(not(target_arch = "wasm32"))]
fn simplify_fast_parallel(
    arena: &Arena,
    exprs: &[ExprId],
    config: &RewriteConfig,
) -> Option<Vec<ExprId>> {
    type ChunkResult = (Arena, Vec<Option<ExprId>>, Vec<(u32, u32)>);

    let threads = zym_core::parallel::par_width().max(1);
    let chunk_size = (exprs.len() / (threads * 4)).clamp(BATCH_MIN_CHUNK, BATCH_MAX_CHUNK);
    let chunks: Vec<&[ExprId]> = exprs.chunks(chunk_size).collect();
    let n_chunks = chunks.len();
    let mut pending: Vec<Option<ChunkResult>> = (0..n_chunks).map(|_| None).collect();
    let mut out: Vec<ExprId> = Vec::with_capacity(exprs.len());
    let mut failed = false;
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Option<ChunkResult>)>();
    // `rayon::scope` requires its closure to be `Send`, and an `mpsc::Receiver`
    // is only `Send` behind a lock. Only the caller thread ever receives.
    let rx = std::sync::Mutex::new(rx);

    rayon::scope(|scope| {
        for (index, chunk) in chunks.iter().enumerate() {
            let tx = tx.clone();
            let chunk: &[ExprId] = chunk;
            scope.spawn(move |_| {
                let _ = tx.send((index, rewrite_chunk(chunk, arena, config)));
            });
        }
        drop(tx);
        // Promote in chunk order, buffering any chunk that lands early.
        let mut next = 0usize;
        while next < n_chunks {
            let received = rx.lock().expect("batch receiver").recv();
            let Ok((index, payload)) = received else {
                break;
            };
            pending[index] = payload;
            while next < n_chunks {
                let Some(payload) = pending[next].take() else {
                    break;
                };
                if !failed {
                    failed = promote_chunk(arena, chunks[next], payload, &mut out).is_none();
                }
                next += 1;
            }
        }
    });

    if failed || out.len() != exprs.len() {
        return None;
    }
    Some(out)
}

/// Rewrites one contiguous chunk in a private arena.
///
/// `None` marks a result whose canonical content equals the input: the
/// caller's original id is reused and no DAG is copied back at all.
#[cfg(not(target_arch = "wasm32"))]
fn rewrite_chunk(
    chunk: &[ExprId],
    shared: &Arena,
    config: &RewriteConfig,
) -> Option<(Arena, Vec<Option<ExprId>>, Vec<(u32, u32)>)> {
    let local = Arena::new(1);
    let mut copier = PreservingCopy::new(&local, shared);
    let mut outs: Vec<Option<ExprId>> = Vec::with_capacity(chunk.len());
    for &expr in chunk {
        let copy = copier.copy(expr, 0)?;
        let out = simplify_fast_with_config(&local, copy, *config);
        if local.meta(out).hash64 == local.meta(copy).hash64 {
            outs.push(None);
        } else {
            outs.push(Some(out));
        }
    }
    let pairs = copier.take_pairs();
    Some((local, outs, pairs))
}

/// Copies one chunk's results back into the caller arena, in input order.
#[cfg(not(target_arch = "wasm32"))]
fn promote_chunk(
    arena: &Arena,
    chunk: &[ExprId],
    payload: (Arena, Vec<Option<ExprId>>, Vec<(u32, u32)>),
    out: &mut Vec<ExprId>,
) -> Option<()> {
    let (local, ids, pairs) = payload;
    let mut copier = PreservingCopy::seeded(arena, &local, &pairs);
    for (k, id) in ids.into_iter().enumerate() {
        match id {
            None => out.push(chunk[k]),
            Some(id) => out.push(copier.copy(id, 0)?),
        }
    }
    Some(())
}

/// Structure-preserving DAG copy between two arenas.
///
/// Composite nodes are interned with the source's precomputed [`NodeMeta`]
/// (`intern_node_with_meta`), so `Add`/`Mul`/`Pow` keep their exact shape;
/// only leaves are translated (coefficients across `BigArena`s, symbols by
/// name). This mirrors `promote_to_base`, which is the one place `zym-core`
/// copies a DAG without re-canonicalizing it.
///
/// Two memo layouts are used. The copy-in direction hashes caller ids, which
/// are sparse in a large arena, so it uses a `HashMap` and records every
/// `(private id, caller id)` pair. The copy-out direction seeds a dense
/// `Vec<u32>` from those pairs (private base ids are `0..node_count`) and thus
/// returns the caller's existing id for every sub-DAG the rewriter left
/// untouched, copying only the nodes a rewrite actually produced.
#[cfg(not(target_arch = "wasm32"))]
enum CopyMemo {
    /// Copy-in: caller ids are sparse in a large arena, so they are hashed;
    /// every new node also records its `(private id, caller id)` pair.
    Map(HashMap<ExprId, ExprId>, Vec<(u32, u32)>),
    /// Copy-out: private base ids are dense (`0..node_count`), so the seed is
    /// a flat `Vec<u32>` and lookups are one array read. Nodes the rewriter
    /// created are absent and get interned normally.
    Dense(Vec<u32>),
}

#[cfg(not(target_arch = "wasm32"))]
struct PreservingCopy<'a> {
    dst: &'a Arena,
    src: &'a Arena,
    memo: CopyMemo,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> PreservingCopy<'a> {
    /// Copy-in copier: hash memo plus a record of the id correspondence.
    fn new(dst: &'a Arena, src: &'a Arena) -> Self {
        Self {
            dst,
            src,
            memo: CopyMemo::Map(HashMap::new(), Vec::new()),
        }
    }

    /// Copy-out copier seeded with the copy-in correspondence.
    fn seeded(dst: &'a Arena, src: &'a Arena, pairs: &[(u32, u32)]) -> Self {
        let mut dense = vec![u32::MAX; src.base_node_count()];
        for &(local, caller) in pairs {
            if let Some(slot) = dense.get_mut(local as usize) {
                *slot = caller;
            }
        }
        Self {
            dst,
            src,
            memo: CopyMemo::Dense(dense),
        }
    }

    fn take_pairs(&mut self) -> Vec<(u32, u32)> {
        match &mut self.memo {
            CopyMemo::Map(_, pairs) => std::mem::take(pairs),
            CopyMemo::Dense(_) => Vec::new(),
        }
    }

    #[inline]
    fn memo_get(&self, id: ExprId) -> Option<ExprId> {
        match &self.memo {
            CopyMemo::Map(map, _) => map.get(&id).copied(),
            CopyMemo::Dense(dense) => {
                if id.is_scratch() {
                    return None;
                }
                match dense.get(id.index()) {
                    Some(&v) if v != u32::MAX => Some(ExprId(v)),
                    _ => None,
                }
            }
        }
    }

    fn copy(&mut self, id: ExprId, depth: usize) -> Option<ExprId> {
        if let Some(out) = self.memo_get(id) {
            return Some(out);
        }
        if depth > zym_core::MAX_EXPR_DEPTH as usize {
            return None;
        }
        let node = self.src.node(id);
        let kind = RegionKind::Base;
        let out = match self.src.op(id) {
            Op::Zero => self.dst.intern_int(kind, zym_core::Coeff8::ZERO),
            Op::Int | Op::Rat => {
                let c = self.src.coeff_of(id)?;
                let c = if c.is_big() {
                    let v = self.src.big_of_coeff(c).get(c.big_id()?).as_ref().clone();
                    zym_core::Coeff8::demote(v, self.dst.big_for(kind))
                } else {
                    c
                };
                self.dst.intern_int(kind, c)
            }
            Op::Sym => {
                let data = self.src.symbols.get(SymbolId(node.payload));
                let sym = self.dst.symbols.intern_with_attrs(&data.name, data.attrs);
                self.dst.intern_sym(kind, sym)
            }
            Op::Ext => {
                let ext = self.src.ext_of(id)?;
                let kids = self.copy_children(id, depth)?;
                self.dst.intern_ext(kind, ext, &kids)
            }
            op => {
                let kids = self.copy_children(id, depth)?;
                if op == Op::Fun && zym_core::node::is_custom_fun_flags(node.flags) {
                    let sym = self.src.fun_custom_symbol(id)?;
                    let data = self.src.symbols.get(sym);
                    let sym = self.dst.symbols.intern_with_attrs(&data.name, data.attrs);
                    self.dst.intern_custom_fun(kind, sym, &kids)
                } else {
                    self.dst
                        .intern_node_with_meta(kind, op, node.flags, &kids, self.src.meta(id))
                }
            }
        };
        if let CopyMemo::Map(map, pairs) = &mut self.memo {
            map.insert(id, out);
            // Copy-in direction: `id` is the caller id, `out` the private id.
            // Only base ids are reusable by the caller after the batch: a
            // scratch input is reclaimed by its own `ScratchScope`.
            if !id.is_scratch() {
                pairs.push((out.0, id.0));
            }
        }
        Some(out)
    }

    fn copy_children(&mut self, id: ExprId, depth: usize) -> Option<SmallVec<[ExprId; 8]>> {
        let mut kids = SmallVec::with_capacity(self.src.children_of(id).len());
        for &c in self.src.children_of(id) {
            kids.push(self.copy(c, depth + 1)?);
        }
        Some(kids)
    }
}

/// Rebuilds `id` with `children` using the canonical constructors.
pub fn rebuild_node(arena: &Arena, region: RegionKind, id: ExprId, children: &[ExprId]) -> ExprId {
    match arena.op(id) {
        Op::Add => arena.add(region, children),
        Op::Mul => arena.mul(region, children),
        Op::Pow => {
            if children.len() == 2 {
                try_pow(arena, region, children[0], children[1]).unwrap_or(id)
            } else {
                id
            }
        }
        Op::Fun => match arena.fun_kind(id) {
            // Every builtin function is unary. Refuse to materialise a
            // malformed `sin()` from a rebuild that lost an argument; keeping
            // the original node is always sound.
            Some(_) if children.len() != 1 => id,
            Some(kind) => arena.intern_fun(region, kind, children),
            None => match arena.fun_custom_symbol(id) {
                // Physical storage is `[fun_sym_id, args...]`; `children`
                // here is the logical view, which already excludes the symbol.
                Some(sym) => arena.intern_custom_fun(region, sym, children),
                None => id,
            },
        },
        Op::Ext => match arena.ext_of(id) {
            Some(ext)
                if ext.kind == zym_core::ExtKind::Parallel
                    && ext.aux_u64() == 0
                    && children.len() >= 2 =>
            {
                arena.parallel(region, children)
            }
            Some(ext) if children.len() == arena.children_of(id).len() => {
                arena.intern_ext(region, ext, children)
            }
            _ => id,
        },
        _ => id,
    }
}

/// Towers over a rewritten-to-zero base: `0^-1` is undefined, so a rebuild
/// that would produce it is refused and the original node is kept. This
/// preserves `zym-core`'s canonical invariant (`Pow(0, non-positive)` is not
/// canonical) and never invents a value.
#[inline]
pub fn try_pow(arena: &Arena, region: RegionKind, base: ExprId, exp: ExprId) -> Option<ExprId> {
    if arena.op(base) == Op::Zero {
        if let Some((n, _)) = expr_rational(arena, exp) {
            if n <= 0 {
                return None;
            }
        }
    }
    Some(arena.pow(region, base, exp))
}

// ----------------------------------------------------------------------
// Exact value helpers
// ----------------------------------------------------------------------

fn kind_of(id: ExprId) -> RegionKind {
    if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

/// Exact rational value of a numeric leaf.
pub fn expr_rational(arena: &Arena, id: ExprId) -> Option<(i128, i128)> {
    let c = arena.coeff_of(id)?;
    let kind = kind_of(id);
    if let Some(v) = c.as_small_int() {
        return Some((v as i128, 1));
    }
    if let Some((n, d)) = c.as_small_rat() {
        return Some((n as i128, d as i128));
    }
    let v = c.to_bigval(arena.big_for(kind));
    let num = i128::try_from(&v.num).ok()?;
    let den = i128::try_from(&v.den).ok()?;
    Some((num, den))
}

fn int(ctx: &RuleCtx<'_>, v: i128) -> ExprId {
    let v = v.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    ctx.arena.int(ctx.region, v)
}

fn rat(ctx: &RuleCtx<'_>, num: i128, den: i128) -> ExprId {
    let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
    if den == 1 {
        return int(ctx, num);
    }
    let num = num.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let den = den.clamp(1, i64::MAX as i128) as i64;
    ctx.arena.rat(ctx.region, num, den)
}

fn isqrt_u128(v: u128) -> Option<u128> {
    if v == 0 {
        return Some(0);
    }
    let mut lo = 1u128;
    let mut hi = v.min(1u128 << 64);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        match mid.checked_mul(mid) {
            Some(sq) if sq == v => return Some(mid),
            Some(sq) if sq < v => lo = mid + 1,
            _ => hi = mid - 1,
        }
    }
    None
}

/// Exact square root of a non-negative rational, if both parts are squares.
pub fn exact_sqrt_rational(num: i128, den: i128) -> Option<(i128, i128)> {
    if num < 0 || den <= 0 {
        return None;
    }
    let n = isqrt_u128(num as u128)?;
    let d = isqrt_u128(den as u128)?;
    Some((n as i128, d as i128))
}

// ----------------------------------------------------------------------
// Exact complex literals and real-domain gates
// ----------------------------------------------------------------------

/// Exact Gaussian rational `re + im*i` with reduced positive denominators.
#[derive(Clone, Copy)]
struct Cplx {
    re: (i128, i128),
    im: (i128, i128),
}

fn gcd_i128(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a as i128
}

/// Reduces `n/d` with a positive denominator.
fn rat_norm(n: i128, d: i128) -> Option<(i128, i128)> {
    if d == 0 {
        return None;
    }
    let (mut n, mut d) = (n, d);
    if d < 0 {
        n = n.checked_neg()?;
        d = d.checked_neg()?;
    }
    let g = gcd_i128(n, d);
    if g > 1 {
        n /= g;
        d /= g;
    }
    Some((n, d))
}

fn c_zero() -> Cplx {
    Cplx {
        re: (0, 1),
        im: (0, 1),
    }
}

fn c_add(a: Cplx, b: Cplx) -> Option<Cplx> {
    let re = rat_norm(
        a.re.0
            .checked_mul(b.re.1)?
            .checked_add(b.re.0.checked_mul(a.re.1)?)?,
        a.re.1.checked_mul(b.re.1)?,
    )?;
    let im = rat_norm(
        a.im.0
            .checked_mul(b.im.1)?
            .checked_add(b.im.0.checked_mul(a.im.1)?)?,
        a.im.1.checked_mul(b.im.1)?,
    )?;
    Some(Cplx { re, im })
}

fn c_neg(a: Cplx) -> Option<Cplx> {
    Some(Cplx {
        re: (a.re.0.checked_neg()?, a.re.1),
        im: (a.im.0.checked_neg()?, a.im.1),
    })
}

fn c_mul(a: Cplx, b: Cplx) -> Option<Cplx> {
    // (ar + ai i)(br + bi i) = (ar br - ai bi) + (ar bi + ai br) i.
    let arbr = a.re.0.checked_mul(b.re.0)?;
    let aibi = a.im.0.checked_mul(b.im.0)?;
    let arbi = a.re.0.checked_mul(b.im.0)?;
    let aibr = a.im.0.checked_mul(b.re.0)?;
    let den = a.re.1.checked_mul(b.re.1)?;
    let re = rat_norm(arbr.checked_sub(aibi)?, den)?;
    let im = rat_norm(arbi.checked_add(aibr)?, den)?;
    Some(Cplx { re, im })
}

/// Exact value of a literal complex expression (`Int`/`Rat`, `I`, an
/// `ExtKind::Complex` leaf, and `Add`/`Mul`/small `Pow` over those).
fn exact_complex(arena: &Arena, id: ExprId, depth: u32) -> Option<Cplx> {
    if depth > 32 {
        return None;
    }
    if let Some((n, d)) = expr_rational(arena, id) {
        return Some(Cplx {
            re: rat_norm(n, d)?,
            im: (0, 1),
        });
    }
    if arena.const_id(id) == Some(ConstId::I) {
        return Some(Cplx {
            re: (0, 1),
            im: (1, 1),
        });
    }
    if let Some(ext) = arena.ext_of(id) {
        if ext.kind == ExtKind::Complex {
            let ch = arena.children_of(id);
            if ch.len() == 2 {
                let (rn, rd) = expr_rational(arena, ch[0])?;
                let (inn, ind) = expr_rational(arena, ch[1])?;
                return Some(Cplx {
                    re: rat_norm(rn, rd)?,
                    im: rat_norm(inn, ind)?,
                });
            }
        }
        return None;
    }
    match arena.op(id) {
        Op::Add => {
            let mut acc = c_zero();
            for &c in arena.children_of(id) {
                acc = c_add(acc, exact_complex(arena, c, depth + 1)?)?;
            }
            Some(acc)
        }
        Op::Mul => {
            let mut acc = Cplx {
                re: (1, 1),
                im: (0, 1),
            };
            for &c in arena.children_of(id) {
                acc = c_mul(acc, exact_complex(arena, c, depth + 1)?)?;
            }
            Some(acc)
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let (en, ed) = expr_rational(arena, ch[1])?;
            if ed != 1 || !(0..=8).contains(&en) {
                return None;
            }
            let base = exact_complex(arena, ch[0], depth + 1)?;
            let mut acc = Cplx {
                re: (1, 1),
                im: (0, 1),
            };
            for _ in 0..en {
                acc = c_mul(acc, base)?;
            }
            Some(acc)
        }
        _ => None,
    }
}

/// `|re + im*i|^2` as an exact rational.
fn complex_norm_sq(z: Cplx) -> Option<(i128, i128)> {
    let re2 = rat_norm(z.re.0.checked_mul(z.re.0)?, z.re.1.checked_mul(z.re.1)?)?;
    let im2 = rat_norm(z.im.0.checked_mul(z.im.0)?, z.im.1.checked_mul(z.im.1)?)?;
    c_add(
        Cplx {
            re: re2,
            im: (0, 1),
        },
        Cplx {
            re: im2,
            im: (0, 1),
        },
    )
    .map(|v| v.re)
}

/// Exact modulus of a complex literal, when the norm is a perfect rational
/// square (`|i| = 1`, `|3+4i| = 5`).
fn complex_abs(z: Cplx) -> Option<(i128, i128)> {
    let (n, d) = complex_norm_sq(z)?;
    exact_sqrt_rational(n, d)
}

/// Principal square root of a complex literal when both parts are exact
/// rational squares (`sqrt(-7+24i) = 3+4i`). Genuinely real arguments are left
/// to the real-domain path.
fn complex_sqrt_principal(z: Cplx) -> Option<Cplx> {
    if z.im.0 == 0 {
        return None;
    }
    let (rn, rd) = complex_abs(z)?;
    let two = rat_norm(2, 1)?;
    // x^2 = (r + re)/2, y^2 = (r - re)/2.
    let x2 = c_add(
        Cplx {
            re: (rn, rd),
            im: (0, 1),
        },
        Cplx {
            re: z.re,
            im: (0, 1),
        },
    )
    .and_then(|v| {
        c_mul(
            v,
            Cplx {
                re: (1, two.0),
                im: (0, 1),
            },
        )
    });
    let y2 = c_add(
        Cplx {
            re: (rn, rd),
            im: (0, 1),
        },
        c_neg(Cplx {
            re: z.re,
            im: (0, 1),
        })?,
    )
    .and_then(|v| {
        c_mul(
            v,
            Cplx {
                re: (1, two.0),
                im: (0, 1),
            },
        )
    });
    let (x2n, x2d) = x2?.re;
    let (y2n, y2d) = y2?.re;
    let (xn, xd) = exact_sqrt_rational(x2n, x2d)?;
    let (yn, yd) = exact_sqrt_rational(y2n, y2d)?;
    let ys = if z.im.0 < 0 { -yn } else { yn };
    Some(Cplx {
        re: rat_norm(xn, xd)?,
        im: rat_norm(ys, yd)?,
    })
}

/// Builds the canonical `re + im*I` expression for an exact complex value.
fn complex_expr(ctx: &RuleCtx<'_>, z: Cplx) -> Option<ExprId> {
    let arena = ctx.arena;
    let region = ctx.region;
    let re = (z.re.0 != 0).then(|| rat(ctx, z.re.0, z.re.1));
    let i = arena.const_in_region(region, ConstId::I);
    let im_term = if z.im.0 == 0 {
        None
    } else if z.im == (1, 1) {
        Some(i)
    } else if z.im == (-1, 1) {
        Some(arena.neg(region, i))
    } else {
        Some(arena.mul(region, &[rat(ctx, z.im.0, z.im.1), i]))
    };
    match (re, im_term) {
        (None, None) => Some(int(ctx, 0)),
        (Some(r), None) => Some(r),
        (None, Some(t)) => Some(t),
        (Some(r), Some(t)) => Some(arena.add(region, &[r, t])),
    }
}

/// Exact non-negative test used by the real-domain checks.
fn provably_nonneg(arena: &Arena, id: ExprId) -> bool {
    if let Some((n, d)) = expr_rational(arena, id) {
        return n >= 0 && d > 0;
    }
    if arena.ask(id, zym_core::Predicate::NonNegative).is_true()
        || arena.ask(id, zym_core::Predicate::Positive).is_true()
    {
        return true;
    }
    matches!(
        arena.fun_kind(id),
        Some(FunKind::Abs | FunKind::Exp | FunKind::Cosh | FunKind::Sqrt)
    )
}

/// Conservative realness for a bound wildcard of a `requires_real` table rule.
///
/// Bare symbols count as real (the caller's `assume_real` default), but an
/// explicit `I` / complex leaf, a complex-containing literal, or a function
/// outside its real domain rejects the rewrite. `ask(Real)` overrides the
/// structural test when assumptions prove the value real.
pub(crate) fn provably_real(arena: &Arena, id: ExprId) -> bool {
    if arena.ask(id, zym_core::Predicate::Real).is_true() {
        return true;
    }
    if expr_rational(arena, id).is_some() {
        return true;
    }
    match arena.op(id) {
        Op::Zero | Op::Int | Op::Rat | Op::Sym => true,
        Op::Add | Op::Mul => arena
            .children_of(id)
            .iter()
            .all(|&c| provably_real(arena, c)),
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 || !provably_real(arena, ch[0]) {
                return false;
            }
            match expr_rational(arena, ch[1]) {
                Some((_, 1)) => true,
                Some(_) => provably_nonneg(arena, ch[0]),
                None => false,
            }
        }
        Op::Fun => {
            let Some(kind) = arena.fun_kind(id) else {
                return false;
            };
            let ch = arena.children_of(id);
            if ch.len() != 1 || !provably_real(arena, ch[0]) {
                return false;
            }
            match kind {
                FunKind::Sqrt => provably_nonneg(arena, ch[0]),
                FunKind::Log => provably_nonneg(arena, ch[0]),
                FunKind::Asin => match expr_rational(arena, ch[0]) {
                    Some((n, d)) => n.abs() <= d,
                    None => false,
                },
                _ => true,
            }
        }
        Op::Ext => match arena.ext_of(id) {
            Some(ext) if ext.kind == ExtKind::Const => matches!(
                arena.const_id(id),
                Some(
                    ConstId::Pi
                        | ConstId::E
                        | ConstId::EulerGamma
                        | ConstId::Catalan
                        | ConstId::GoldenRatio
                )
            ),
            Some(ext) if ext.kind == ExtKind::Float => true,
            _ => false,
        },
    }
}

/// `(a + b*sqrt(sqrt_rad))/2` exact special-angle value.
#[derive(Clone, Copy)]
struct HalfVal {
    a: i32,
    b: i32,
    sqrt_rad: i32,
}

const fn hv(a: i32, b: i32, sqrt_rad: i32) -> HalfVal {
    HalfVal { a, b, sqrt_rad }
}

/// Reciprocal of `(a + b*sqrt(s))/2`, rationalising the denominator.
fn reciprocal_half_val(ctx: &RuleCtx<'_>, v: HalfVal) -> Option<ExprId> {
    if v.b == 0 {
        if v.a == 0 {
            return None;
        }
        return Some(rat(ctx, 2, v.a as i128));
    }
    let (a, b, s) = (v.a as i128, v.b as i128, v.sqrt_rad as i128);
    let denom = a * a - b * b * s;
    if denom == 0 {
        return None;
    }
    let root = ctx.arena.pow(ctx.region, int(ctx, s), rat(ctx, 1, 2));
    let constant = rat(ctx, 2 * a, denom);
    let rad_coeff = rat(ctx, -2 * b, denom);
    let radical = ctx.arena.mul(ctx.region, &[rad_coeff, root]);
    Some(ctx.arena.add(ctx.region, &[constant, radical]))
}

fn sqrt3(ctx: &RuleCtx<'_>) -> ExprId {
    ctx.arena.pow(ctx.region, int(ctx, 3), rat(ctx, 1, 2))
}

fn inv_sqrt3(ctx: &RuleCtx<'_>) -> ExprId {
    ctx.arena.pow(ctx.region, int(ctx, 3), rat(ctx, -1, 2))
}

/// Exact `tan(k*pi/d)` for the special-angle denominators.
fn special_tan(ctx: &RuleCtx<'_>, k: i128, d: i128) -> Option<ExprId> {
    let kk = k.rem_euclid(2 * d);
    if kk == 0 || kk == d {
        return Some(int(ctx, 0));
    }
    let neg = |e: ExprId| ctx.arena.neg(ctx.region, e);
    match (d, kk) {
        (4, 1) | (4, 5) => Some(int(ctx, 1)),
        (4, 3) | (4, 7) => Some(int(ctx, -1)),
        (3, 1) | (3, 4) => Some(sqrt3(ctx)),
        (3, 2) | (3, 5) => Some(neg(sqrt3(ctx))),
        (6, 1) | (6, 7) => Some(inv_sqrt3(ctx)),
        (6, 2) | (6, 8) => Some(sqrt3(ctx)),
        (6, 4) | (6, 10) => Some(neg(sqrt3(ctx))),
        (6, 5) | (6, 11) => Some(neg(inv_sqrt3(ctx))),
        _ => None,
    }
}

/// Exact `cot(k*pi/d)` for the special-angle denominators.
fn special_cot(ctx: &RuleCtx<'_>, k: i128, d: i128) -> Option<ExprId> {
    let kk = k.rem_euclid(2 * d);
    if kk == 0 || kk == d {
        // cot has poles at multiples of pi.
        return None;
    }
    let neg = |e: ExprId| ctx.arena.neg(ctx.region, e);
    match (d, kk) {
        (4, 1) | (4, 5) => Some(int(ctx, 1)),
        (4, 3) | (4, 7) => Some(int(ctx, -1)),
        (3, 1) | (3, 4) => Some(inv_sqrt3(ctx)),
        (3, 2) | (3, 5) => Some(neg(inv_sqrt3(ctx))),
        (6, 1) | (6, 7) => Some(sqrt3(ctx)),
        (6, 2) | (6, 8) => Some(inv_sqrt3(ctx)),
        (6, 4) | (6, 10) => Some(neg(inv_sqrt3(ctx))),
        (6, 5) | (6, 11) => Some(neg(sqrt3(ctx))),
        _ => None,
    }
}

fn build_half_val(ctx: &RuleCtx<'_>, v: HalfVal) -> ExprId {
    if v.b == 0 {
        if v.a % 2 == 0 {
            return int(ctx, (v.a / 2) as i128);
        }
        return rat(ctx, v.a as i128, 2);
    }
    let root = ctx
        .arena
        .pow(ctx.region, int(ctx, v.sqrt_rad as i128), rat(ctx, 1, 2));
    let radical = match v.b {
        1 => root,
        -1 => ctx.arena.neg(ctx.region, root),
        b => ctx.arena.mul(ctx.region, &[int(ctx, b as i128), root]),
    };
    let sum = if v.a == 0 {
        radical
    } else {
        ctx.arena.add(ctx.region, &[int(ctx, v.a as i128), radical])
    };
    ctx.arena.mul(ctx.region, &[rat(ctx, 1, 2), sum])
}

/// `(cos, sin)` of `k*pi/d` for `d in {1,2,3,4,6}`, reduced modulo `2d`.
fn special_cos_sin(k: i128, d: i128) -> Option<(HalfVal, HalfVal)> {
    let period = 2 * d;
    let k = k.rem_euclid(period);
    // 1, -1, 0, 1/2, -1/2, sqrt2/2, sqrt3/2
    const ONE: HalfVal = hv(2, 0, 0);
    const NEG_ONE: HalfVal = hv(-2, 0, 0);
    const ZERO: HalfVal = hv(0, 0, 0);
    const HALF: HalfVal = hv(1, 0, 0);
    const NEG_HALF: HalfVal = hv(-1, 0, 0);
    const S2: HalfVal = hv(0, 1, 2);
    const NEG_S2: HalfVal = hv(0, -1, 2);
    const S3: HalfVal = hv(0, 1, 3);
    const NEG_S3: HalfVal = hv(0, -1, 3);
    Some(match (d, k) {
        (1, 0) => (ONE, ZERO),
        (1, 1) => (NEG_ONE, ZERO),
        (2, 0) => (ONE, ZERO),
        (2, 1) => (ZERO, ONE),
        (2, 2) => (NEG_ONE, ZERO),
        (2, 3) => (ZERO, NEG_ONE),
        (3, 0) => (ONE, ZERO),
        (3, 1) => (HALF, S3),
        (3, 2) => (NEG_HALF, S3),
        (3, 3) => (NEG_ONE, ZERO),
        (3, 4) => (NEG_HALF, NEG_S3),
        (3, 5) => (HALF, NEG_S3),
        (4, 0) => (ONE, ZERO),
        (4, 1) => (S2, S2),
        (4, 2) => (ZERO, ONE),
        (4, 3) => (NEG_S2, S2),
        (4, 4) => (NEG_ONE, ZERO),
        (4, 5) => (NEG_S2, NEG_S2),
        (4, 6) => (ZERO, NEG_ONE),
        (4, 7) => (S2, NEG_S2),
        (6, 0) => (ONE, ZERO),
        (6, 1) => (S3, HALF),
        (6, 2) => (HALF, S3),
        (6, 3) => (ZERO, ONE),
        (6, 4) => (NEG_HALF, S3),
        (6, 5) => (NEG_S3, HALF),
        (6, 6) => (NEG_ONE, ZERO),
        (6, 7) => (NEG_S3, NEG_HALF),
        (6, 8) => (NEG_HALF, NEG_S3),
        (6, 9) => (ZERO, NEG_ONE),
        (6, 10) => (HALF, NEG_S3),
        (6, 11) => (S3, NEG_HALF),
        _ => return None,
    })
}

/// Whether `id` is the circle constant, either as the exact `ConstId::Pi`
/// extension leaf or as the legacy symbol named `pi`.
fn is_pi(arena: &Arena, id: ExprId) -> bool {
    if arena.const_id(id) == Some(ConstId::Pi) {
        return true;
    }
    let pi = symbol_expr(arena, arena.symbol("pi"));
    arena.cmp_canonical(id, pi) == std::cmp::Ordering::Equal
}

/// Extracts `k = arg/pi` when `arg` is exactly a rational multiple of `pi`.
fn pi_multiple(arena: &Arena, arg: ExprId) -> Option<(i128, i128)> {
    if is_pi(arena, arg) {
        return Some((1, 1));
    }
    if arena.op(arg) != Op::Mul {
        return None;
    }
    let node = arena.node(arg);
    if node.flags & NodeFlags::HAS_COEFF == 0 {
        return None;
    }
    let children = arena.children_of(arg);
    if children.len() != 2 {
        return None;
    }
    // Canonical Mul stores the coefficient first; verify the other factor is pi.
    let (coeff, other) = (children[0], children[1]);
    if !is_pi(arena, other) {
        return None;
    }
    expr_rational(arena, coeff)
}

/// `exp(k*I*pi) = (-1)^k` for integer `k`.
fn exp_imaginary_pi(ctx: &RuleCtx<'_>, arg: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(arg) != Op::Mul {
        return None;
    }
    let mut coeff: Option<(i128, i128)> = None;
    let mut has_i = false;
    let mut has_pi = false;
    for &c in arena.children_of(arg) {
        if arena.const_id(c) == Some(ConstId::I) {
            has_i = true;
        } else if is_pi(arena, c) {
            has_pi = true;
        } else if arena.coeff_of(c).is_some() && coeff.is_none() {
            coeff = expr_rational(arena, c);
        } else {
            return None;
        }
    }
    if !(has_i && has_pi) {
        return None;
    }
    let (num, den) = coeff.unwrap_or((1, 1));
    if den != 1 {
        return None;
    }
    Some(if num.rem_euclid(2) == 0 {
        int(ctx, 1)
    } else {
        int(ctx, -1)
    })
}

fn sqrt_value(ctx: &RuleCtx<'_>, arg: ExprId) -> Option<ExprId> {
    let (num, den) = expr_rational(ctx.arena, arg)?;
    if (num, den) == (0, 1) {
        return Some(int(ctx, 0));
    }
    if (num, den) == (1, 1) {
        return Some(int(ctx, 1));
    }
    if let Some((n, d)) = exact_sqrt_rational(num, den) {
        return Some(rat(ctx, n, d));
    }
    None
}

/// Stage 0: exact ground table (special values, inverse pairs, exact roots).
pub fn ground_table(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Fun {
        return None;
    }
    let kind = arena.fun_kind(id)?;
    let args = arena.children_of(id);
    if args.len() != 1 {
        return None;
    }
    let arg = args[0];

    // exp(log(x)) -> x and log(exp(x)) -> x (real/symbolic principal branch).
    if kind == FunKind::Exp && arena.fun_kind(arg) == Some(FunKind::Log) {
        return Some(arena.children_of(arg)[0]);
    }
    if kind == FunKind::Log && arena.fun_kind(arg) == Some(FunKind::Exp) {
        let inner = arena.children_of(arg)[0];
        // `log(exp(z)) = z` only on the real branch; for `z = 3i` the value is
        // `3i - 2*pi*i`. Leave non-real arguments inert.
        if provably_real(arena, inner) {
            return Some(inner);
        }
        return None;
    }

    // Euler's identity: exp(k*I*pi) = (-1)^k for integer k.
    if kind == FunKind::Exp {
        if let Some(v) = exp_imaginary_pi(ctx, arg) {
            return Some(v);
        }
    }

    let rational = expr_rational(arena, arg);

    if kind == FunKind::Sqrt {
        if let Some(root) = sqrt_value(ctx, arg) {
            return Some(root);
        }
    }

    if let Some((num, den)) = rational {
        if num == 0 {
            return match kind {
                FunKind::Sin | FunKind::Tan | FunKind::Sinh | FunKind::Tanh => Some(int(ctx, 0)),
                FunKind::Cos | FunKind::Cosh => Some(int(ctx, 1)),
                FunKind::Exp | FunKind::Sec => Some(int(ctx, 1)),
                FunKind::Sqrt | FunKind::Abs | FunKind::Asin | FunKind::Atan => Some(int(ctx, 0)),
                _ => None,
            };
        }
        if (num, den) == (1, 1) {
            match kind {
                FunKind::Log => return Some(int(ctx, 0)),
                FunKind::Exp => return None,
                FunKind::Sqrt => return Some(int(ctx, 1)),
                FunKind::Sin
                | FunKind::Cos
                | FunKind::Tan
                | FunKind::Cot
                | FunKind::Sec
                | FunKind::Csc
                | FunKind::Sinh
                | FunKind::Cosh
                | FunKind::Tanh
                | FunKind::Asin
                | FunKind::Atan
                | FunKind::Abs => return None,
            }
        }
        return None;
    }

    // Special angles: sin/cos/tan/cot/sec/csc of a rational multiple of pi
    // with denominator in {1, 2, 3, 4, 6}.
    if kind.is_trig() {
        let (k, d) = pi_multiple(arena, arg)?;
        return match kind {
            FunKind::Sin | FunKind::Cos => {
                let (cos_v, sin_v) = special_cos_sin(k, d)?;
                let v = if kind == FunKind::Cos { cos_v } else { sin_v };
                Some(build_half_val(ctx, v))
            }
            FunKind::Tan => special_tan(ctx, k, d),
            FunKind::Cot => special_cot(ctx, k, d),
            FunKind::Sec | FunKind::Csc => {
                let (cos_v, sin_v) = special_cos_sin(k, d)?;
                let v = if kind == FunKind::Sec { cos_v } else { sin_v };
                reciprocal_half_val(ctx, v)
            }
            _ => None,
        };
    }
    None
}

/// Stage 1: monotonic identities that strictly reduce `count_ops`.
pub fn monotonic_trs(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let candidate = match arena.op(id) {
        Op::Mul => monotonic_mul(ctx, id),
        Op::Fun => {
            let kind = arena.fun_kind(id)?;
            let args = arena.children_of(id);
            // log(exp(x)) / exp(log(x)) are handled in the ground table; here
            // only numeric arg cases remain.
            if kind == FunKind::Log && args.len() == 1 {
                if let Some((n, d)) = expr_rational(arena, args[0]) {
                    if (n, d) == (1, 1) {
                        return Some(int(ctx, 0));
                    }
                }
            }
            None
        }
        _ => None,
    }?;
    let before = Measure::of(arena, id);
    let after = Measure::of(arena, candidate);
    if after.ops < before.ops {
        Some(candidate)
    } else {
        None
    }
}

fn monotonic_mul(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let children = arena.children_of(id);
    // exp(a) * exp(b) -> exp(a + b)
    if children.len() == 2 {
        if let (Some(FunKind::Exp), Some(FunKind::Exp)) =
            (arena.fun_kind(children[0]), arena.fun_kind(children[1]))
        {
            let a = arena.children_of(children[0])[0];
            let b = arena.children_of(children[1])[0];
            let sum = arena.add(ctx.region, &[a, b]);
            return Some(arena.intern_fun(ctx.region, FunKind::Exp, &[sum]));
        }
        // exp(a) / exp(b) -> exp(a - b)
        if arena.op(children[1]) == Op::Pow {
            let pc = arena.children_of(children[1]);
            if pc.len() == 2
                && arena.fun_kind(pc[0]) == Some(FunKind::Exp)
                && expr_rational(arena, pc[1]) == Some((-1, 1))
                && arena.fun_kind(children[0]) == Some(FunKind::Exp)
            {
                let a = arena.children_of(children[0])[0];
                let b = arena.children_of(pc[0])[0];
                let diff = arena.sub(ctx.region, a, b);
                return Some(arena.intern_fun(ctx.region, FunKind::Exp, &[diff]));
            }
        }
    }
    // sqrt(a) * sqrt(b) -> sqrt(a*b) for exact non-negative numeric args.
    let mut sqrt_args = Vec::new();
    let mut others = Vec::new();
    for &c in children {
        if arena.fun_kind(c) == Some(FunKind::Sqrt) {
            if let Some((n, d)) = expr_rational(arena, arena.children_of(c)[0]) {
                if n >= 0 && d > 0 {
                    sqrt_args.push(arena.children_of(c)[0]);
                    continue;
                }
            }
        }
        others.push(c);
    }
    if sqrt_args.len() >= 2 {
        let mut prod = int(ctx, 1);
        let mut all: Vec<ExprId> = others;
        for a in &sqrt_args {
            prod = arena.mul(ctx.region, &[prod, *a]);
        }
        let root = arena.intern_fun(ctx.region, FunKind::Sqrt, &[prod]);
        all.push(root);
        return Some(arena.mul(ctx.region, &all));
    }
    None
}

/// Rule ids for the built-in engine rules.
#[derive(Clone, Copy, Debug)]
pub struct EngineRuleIds {
    pub ground: RuleId,
    pub monotonic: RuleId,
}

/// Builds a rule table holding the ground table and the monotonic TRS.
pub fn engine_rule_db() -> (RuleDb, EngineRuleIds) {
    let mut db = RuleDb::new();
    let ground = db.add(Rule {
        name: "ground",
        head: Some(Head {
            op: Op::Fun,
            fun: None,
        }),
        apply: ground_table,
    });
    let monotonic = db.add(Rule {
        name: "monotonic-tr",
        head: None,
        apply: monotonic_trs,
    });
    (db, EngineRuleIds { ground, monotonic })
}

/// Applies the stage-0 ground table bottom-up, promoting to the base region.
pub fn simplify_ground(arena: &Arena, expr: ExprId) -> ExprId {
    let _scratch = zym_core::ScratchScope::enter(arena);
    let (db, ids) = engine_rule_db();
    let mut rw = Rewriter::new(arena, &db);
    let out = rw.run(&Strategy::Leaf(ids.ground), expr);
    arena.promote_to_base(out)
}

/// Applies the stage-1 monotonic TRS bottom-up, promoting to the base region.
pub fn simplify_local(arena: &Arena, expr: ExprId) -> ExprId {
    let _scratch = zym_core::ScratchScope::enter(arena);
    let (db, ids) = engine_rule_db();
    let mut rw = Rewriter::new(arena, &db);
    let out = rw.run(&Strategy::Leaf(ids.monotonic), expr);
    arena.promote_to_base(out)
}

/// Convenience: substitute a symbol by an expression during ground-table work.
pub(crate) fn symbol_expr(arena: &Arena, sym: SymbolId) -> ExprId {
    arena.intern_sym(RegionKind::Base, sym)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_angles_are_exact() {
        let arena = Arena::new(4);
        let pi = symbol_expr(&arena, arena.symbol("pi"));
        let arg = arena.mul(RegionKind::Base, &[arena.rat(RegionKind::Base, 1, 6), pi]);
        let sin_pi6 = arena.fun(RegionKind::Base, FunKind::Sin, &[arg]);
        let out = simplify_ground(&arena, sin_pi6);
        assert_eq!(out, arena.rat(RegionKind::Base, 1, 2));

        let arg3 = arena.mul(RegionKind::Base, &[arena.rat(RegionKind::Base, 1, 3), pi]);
        let cos_pi3 = arena.fun(RegionKind::Base, FunKind::Cos, &[arg3]);
        assert_eq!(
            simplify_ground(&arena, cos_pi3),
            arena.rat(RegionKind::Base, 1, 2)
        );

        let arg4 = arena.mul(RegionKind::Base, &[arena.rat(RegionKind::Base, 1, 4), pi]);
        let tan_pi4 = arena.fun(RegionKind::Base, FunKind::Tan, &[arg4]);
        assert_eq!(
            simplify_ground(&arena, tan_pi4),
            arena.int(RegionKind::Base, 1)
        );
    }

    #[test]
    fn inverse_pairs_and_sqrt_extraction() {
        let arena = Arena::new(4);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let lx = arena.fun(RegionKind::Base, FunKind::Log, &[x]);
        let elx = arena.fun(RegionKind::Base, FunKind::Exp, &[lx]);
        assert_eq!(simplify_ground(&arena, elx), x);

        let four = arena.int(RegionKind::Base, 4);
        let sq = arena.fun(RegionKind::Base, FunKind::Sqrt, &[four]);
        assert_eq!(simplify_ground(&arena, sq), arena.int(RegionKind::Base, 2));
    }

    #[test]
    fn rule_db_discriminates_by_head() {
        let arena = Arena::new(4);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let sin_zero = arena.fun(RegionKind::Base, FunKind::Sin, &[ExprId::ZERO]);
        let (db, ids) = engine_rule_db();
        let ctx = RuleCtx {
            arena: &arena,
            region: RegionKind::Scratch,
        };
        // The ground rule is registered under `Fun`, so it is a candidate for
        // the sine node but not for a bare symbol (only the wildcard TRS is).
        let fun_candidates = db.candidates_at(&arena, sin_zero);
        assert!(fun_candidates.contains(&ids.ground));
        let sym_candidates = db.candidates_at(&arena, x);
        assert!(!sym_candidates.contains(&ids.ground));
        assert!(sym_candidates.contains(&ids.monotonic));
        assert!(db.apply_at(&ctx, sin_zero).is_some());
    }

    #[test]
    fn choose_keeps_original_on_ties() {
        let arena = Arena::new(4);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let y = arena.intern_sym(RegionKind::Base, arena.symbol("y"));
        let sum = arena.add(RegionKind::Base, &[x, y]);
        let expr = arena.add(RegionKind::Base, &[sum, arena.int(RegionKind::Base, 1)]);
        let (db, _) = engine_rule_db();
        let mut rw = Rewriter::new(&arena, &db);
        let out = rw.run(&Strategy::choose(vec![Strategy::Nil, Strategy::Nil]), expr);
        assert_eq!(out, expr);
    }

    #[test]
    fn simplify_fast_applies_ground_and_monotonic_rules() {
        let arena = Arena::new(8);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let one = arena.int(RegionKind::Base, 1);

        // Ground fold through the hash cache.
        let four = arena.int(RegionKind::Base, 4);
        let sqrt4 = arena.fun(RegionKind::Base, FunKind::Sqrt, &[four]);
        assert_eq!(simplify_fast(&arena, sqrt4), arena.int(RegionKind::Base, 2));

        // Top-down inverse pair: exp(log(x)) -> x.
        let logx = arena.fun(RegionKind::Base, FunKind::Log, &[x]);
        let explog = arena.fun(RegionKind::Base, FunKind::Exp, &[logx]);
        assert_eq!(simplify_fast(&arena, explog), x);

        // Pythagorean identity.
        let sinx = arena.fun(RegionKind::Base, FunKind::Sin, &[x]);
        let cosx = arena.fun(RegionKind::Base, FunKind::Cos, &[x]);
        let sin2 = arena.pow(RegionKind::Base, sinx, arena.int(RegionKind::Base, 2));
        let cos2 = arena.pow(RegionKind::Base, cosx, arena.int(RegionKind::Base, 2));
        let pyth = arena.add(RegionKind::Base, &[sin2, cos2]);
        assert_eq!(simplify_fast(&arena, pyth), one);

        // sqrt(x^2) -> |x| (real branch).
        let x2 = arena.pow(RegionKind::Base, x, arena.int(RegionKind::Base, 2));
        let sqrtx2 = arena.fun(RegionKind::Base, FunKind::Sqrt, &[x2]);
        let absx = arena.fun(RegionKind::Base, FunKind::Abs, &[x]);
        assert_eq!(simplify_fast(&arena, sqrtx2), absx);

        // Idempotence.
        let again = simplify_fast(&arena, absx);
        assert_eq!(again, absx);
    }

    #[test]
    fn simplify_fast_never_increases_cost() {
        let arena = Arena::new(8);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let y = arena.intern_sym(RegionKind::Base, arena.symbol("y"));
        let sinx = arena.fun(RegionKind::Base, FunKind::Sin, &[x]);
        let cosx = arena.fun(RegionKind::Base, FunKind::Cos, &[x]);
        let two = arena.int(RegionKind::Base, 2);
        let two_sin_cos = arena.mul(RegionKind::Base, &[two, sinx, cosx]);
        let out = simplify_fast(&arena, two_sin_cos);
        assert!(Measure::of(&arena, out).ops <= Measure::of(&arena, two_sin_cos).ops);
        let expected = arena.fun(
            RegionKind::Base,
            FunKind::Sin,
            &[arena.mul(RegionKind::Base, &[two, x])],
        );
        assert_eq!(out, expected);
        let _ = y;
    }

    #[test]
    fn ground_cache_structural_verification() {
        let arena = Arena::new(8);
        let four = arena.int(RegionKind::Base, 4);
        let sqrt4 = arena.fun(RegionKind::Base, FunKind::Sqrt, &[four]);
        let mut cache = GroundCache::new();
        let ctx = RuleCtx {
            arena: &arena,
            region: RegionKind::Scratch,
        };
        let out = fold_ground_exact(&ctx, sqrt4);
        cache.insert(&arena, sqrt4, out);
        assert_eq!(cache.len(), 1);
        assert!(cache.lookup(&arena, sqrt4).is_some());
        assert!(is_closed(&arena, sqrt4));
        assert!(!is_closed(
            &arena,
            arena.fun(
                RegionKind::Base,
                FunKind::Sqrt,
                &[arena.intern_sym(RegionKind::Base, arena.symbol("x"))]
            )
        ));
    }

    /// Deterministic pseudo-random expression corpus for the batch tests.
    fn batch_corpus(arena: &Arena, n: usize) -> Vec<ExprId> {
        fn next(state: &mut u64, m: u64) -> u64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*state >> 33) % m
        }
        fn build(arena: &Arena, syms: &[ExprId], state: &mut u64, depth: u32) -> ExprId {
            let leaf = |arena: &Arena, state: &mut u64| -> ExprId {
                match next(state, 12) {
                    0 => arena.int(RegionKind::Base, (next(state, 9) as i64) - 4),
                    1 => arena.rat(
                        RegionKind::Base,
                        (next(state, 7) as i64) - 3,
                        (next(state, 5) as i64) + 1,
                    ),
                    2 => arena.int(RegionKind::Base, 0),
                    3 => arena.int(RegionKind::Base, 1),
                    k => syms[(k as usize) % syms.len()],
                }
            };
            if depth == 0 {
                return leaf(arena, state);
            }
            match next(state, 10) {
                0 => {
                    let a = build(arena, syms, state, depth - 1);
                    let b = build(arena, syms, state, depth - 1);
                    arena.add(RegionKind::Base, &[a, b])
                }
                1 => {
                    let a = build(arena, syms, state, depth - 1);
                    let b = build(arena, syms, state, depth - 1);
                    arena.mul(RegionKind::Base, &[a, b])
                }
                2 => {
                    let b = build(arena, syms, state, depth - 1);
                    // Positive exponents only: `Pow(0, negative)` is outside
                    // the canonical invariant, and a random corpus must never
                    // hand the arena a node its constructors reject.
                    let e = arena.int(RegionKind::Base, 1 + next(state, 4) as i64);
                    arena.pow(RegionKind::Base, b, e)
                }
                3 => {
                    let f = [FunKind::Sin, FunKind::Cos, FunKind::Exp, FunKind::Log]
                        [next(state, 4) as usize];
                    let a = build(arena, syms, state, depth - 1);
                    arena.fun(RegionKind::Base, f, &[a])
                }
                4 => {
                    let a = build(arena, syms, state, depth - 1);
                    arena.neg(RegionKind::Base, a)
                }
                _ => leaf(arena, state),
            }
        }
        let syms: Vec<ExprId> = (0..4)
            .map(|i| arena.intern_sym(RegionKind::Base, arena.symbol(&format!("x{i}"))))
            .collect();
        let mut state = 0x1234_5678_9abc_def0u64;
        (0..n).map(|_| build(arena, &syms, &mut state, 3)).collect()
    }

    fn tree_nodes(arena: &Arena, id: ExprId) -> usize {
        1 + arena
            .children_of(id)
            .iter()
            .map(|&c| tree_nodes(arena, c))
            .sum::<usize>()
    }

    #[test]
    fn batch_simplify_is_identical_on_one_and_many_threads() {
        let mut arena = Arena::new(8);
        let exprs = batch_corpus(&arena, 1000);
        let solo = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("solo pool");
        let quad = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("quad pool");
        let one = solo.install(|| simplify_fast_batch(&mut arena, &exprs));
        let many = quad.install(|| simplify_fast_batch(&mut arena, &exprs));
        assert_eq!(one.len(), exprs.len());
        assert_eq!(many.len(), exprs.len());
        let direct: Vec<ExprId> = exprs.iter().map(|&e| simplify_fast(&arena, e)).collect();
        for i in 0..exprs.len() {
            for (label, other) in [("1t", one[i]), ("4t", many[i])] {
                assert_eq!(
                    arena.meta(direct[i]).hash64,
                    arena.meta(other).hash64,
                    "expr {i} diverged on {label}"
                );
                assert_eq!(
                    tree_nodes(&arena, direct[i]),
                    tree_nodes(&arena, other),
                    "expr {i} node count diverged on {label}"
                );
                assert_eq!(
                    zym_core::visitor::count_ops(&arena, direct[i]),
                    zym_core::visitor::count_ops(&arena, other),
                    "expr {i} op count diverged on {label}"
                );
            }
        }
    }

    #[test]
    fn batch_simplify_small_and_leaf_batches_use_identical_results() {
        let mut arena = Arena::new(4);
        let exprs = batch_corpus(&arena, 8);
        let out = simplify_fast_batch(&mut arena, &exprs);
        assert_eq!(out.len(), exprs.len());
        for (i, &expr) in exprs.iter().enumerate() {
            assert_eq!(out[i], simplify_fast(&arena, expr), "expr {i}");
        }
    }
}
