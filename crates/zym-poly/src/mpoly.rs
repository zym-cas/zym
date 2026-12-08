//! Sparse multivariate polynomials in SoA form, plus DAG conversion.

use foldhash::fast::FixedState;
use std::collections::HashMap as StdHashMap;

use malachite_base::num::arithmetic::traits::Gcd;
use malachite_nz::integer::Integer;
use zym_core::coeff::gcd_u64;
use zym_core::{Arena, BigArena, BigVal, Coeff8, ExprId, Nmod, NodeFlags, Op, RegionKind};

use crate::ctx::{MPolyCtx, Ordering};
use crate::monomial::monomial_cmp;
use crate::mul::{mul_johnson, mul_johnson_nmod};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyError {
    NonPolynomial,
    NegativeExponent,
    ExponentTooLarge,
    SymbolNotAGenerator,
    NotInvertibleModuloPrime,
}

/// Sparse multivariate polynomial with `Coeff8` coefficients.
///
/// Equality is structural over the term stream and packing context. The
/// coefficients are content values, so equal polynomials built in different
/// arenas compare equal.
impl PartialEq for MPoly {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
            && self.words_per_exp == other.words_per_exp
            && self.ctx == other.ctx
            && self.coeffs == other.coeffs
            && self.exps == other.exps
    }
}

impl Eq for MPoly {}

/// Sparse multivariate polynomial with `Coeff8` coefficients.
#[derive(Clone, Debug)]
pub struct MPoly {
    pub coeffs: Vec<Coeff8>,
    /// Row-major: `exps[i * words_per_exp .. (i+1) * words_per_exp]`.
    pub exps: Vec<u64>,
    pub bits: u8,
    pub words_per_exp: usize,
    pub ctx: MPolyCtx,
}

impl MPoly {
    pub fn new(ctx: MPolyCtx) -> Self {
        Self {
            coeffs: Vec::new(),
            exps: Vec::new(),
            bits: ctx.bits,
            words_per_exp: ctx.words_per_exp,
            ctx,
        }
    }

    pub fn with_capacity(ctx: MPolyCtx, cap: usize) -> Self {
        let mut p = Self::new(ctx);
        p.coeffs.reserve(cap);
        p.exps.reserve(cap * p.words_per_exp);
        p
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn exps_of(&self, i: usize) -> &[u64] {
        let w = self.words_per_exp;
        &self.exps[i * w..(i + 1) * w]
    }

    #[inline]
    pub fn coeff_of(&self, i: usize) -> Coeff8 {
        self.coeffs[i]
    }

    /// Appends a term verbatim.
    ///
    /// This does not maintain the descending monomial order that the
    /// multiplication kernels rely on. Call [`Self::normalize`] after building
    /// a polynomial from terms pushed in arbitrary order.
    pub fn push_term(&mut self, exp: &[u64], coeff: Coeff8) {
        self.exps.extend_from_slice(exp);
        self.coeffs.push(coeff);
    }

    pub fn zero(ctx: &MPolyCtx) -> Self {
        Self::new(ctx.clone())
    }

    pub fn one(ctx: &MPolyCtx) -> Self {
        let mut p = Self::new(ctx.clone());
        p.push_term(&vec![0u64; ctx.words_per_exp], Coeff8::ONE);
        p
    }

    pub fn constant(ctx: &MPolyCtx, c: Coeff8) -> Self {
        let mut p = Self::new(ctx.clone());
        // Big references are never zero (all constructors demote zero), and
        // small rationals have a non-zero numerator.
        if c.as_small_int() != Some(0) {
            p.push_term(&vec![0u64; ctx.words_per_exp], c);
        }
        p
    }

    pub fn term_from_vars(ctx: &MPolyCtx, vars: &[u64], coeff: Coeff8) -> Self {
        let mut p = Self::new(ctx.clone());
        p.push_term(&ctx.pack(vars), coeff);
        p
    }

    /// Sorts terms into descending monomial order and combines duplicates.
    pub fn normalize(&mut self, arena: &Arena) {
        let big = arena.big_for(self.ctx.region);
        let n = self.len();
        if n <= 1 {
            if n == 1 && self.coeffs[0].is_zero(big) {
                self.coeffs.clear();
                self.exps.clear();
            }
            return;
        }
        let w = self.words_per_exp;
        let ctx = &self.ctx;
        // Products assembled in monomial order (dense array kernels, Johnson)
        // need only the zero sweep; the O(n) scan is much cheaper than sorting.
        if self.coeffs.iter().all(|c| !c.is_zero(big))
            && (1..n).all(|i| monomial_cmp(ctx, self.exps_of(i - 1), self.exps_of(i)).is_gt())
        {
            return;
        }
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.zym_unstable_by(|&i, &j| {
            monomial_cmp(ctx, self.exps_of(i as usize), self.exps_of(j as usize)).reverse()
        });
        let mut new_exps = Vec::with_capacity(self.exps.len());
        let mut new_coeffs: Vec<Coeff8> = Vec::with_capacity(n);
        for &i in idx.iter() {
            let e = &self.exps[(i as usize) * w..(i as usize + 1) * w];
            if let Some(last_e) = new_exps.get(new_exps.len().saturating_sub(w)..) {
                if !last_e.is_empty() && last_e == e {
                    let last = new_coeffs.len() - 1;
                    let sum = new_coeffs[last].add(self.coeffs[i as usize], big);
                    if sum.is_zero(big) {
                        new_coeffs.pop();
                        new_exps.truncate(new_exps.len() - w);
                    } else {
                        new_coeffs[last] = sum;
                    }
                    continue;
                }
            }
            new_exps.extend_from_slice(e);
            new_coeffs.push(self.coeffs[i as usize]);
        }
        self.exps = new_exps;
        self.coeffs = new_coeffs;
    }

    /// Rational content of the coefficients together with the integer scale
    /// that clears every coefficient denominator.
    ///
    /// Returns `(content, lcm_den)`: `content` is the largest exact rational
    /// that divides every coefficient (`gcd` of the numerators over the `lcm`
    /// of the denominators) and `lcm_den` is the least positive integer that
    /// makes the whole coefficient vector integral. Both are `ONE` for an
    /// integer-primitive vector, which — because the scan folds a binary GCD
    /// and stops at the first unit — is reported after a single coefficient
    /// in the overwhelmingly common coprime case.
    ///
    /// The content is the divisor `cancel` has to remove in addition to the
    /// symbolic GCD: `gcd(6x + 9, 3y + 6)` is a unit, but both sides are
    /// divisible by `3`.
    pub fn int_content_and_clear_denoms(&self, big: &BigArena) -> (Coeff8, Coeff8) {
        // Fast path: every coefficient is an inline `SmallInt`. The membership
        // check runs first (it is the only way to know that a unit content is
        // minimal — `1/2` divides `1`), then the fold exits on the first unit,
        // so a primitive vector costs one GCD and no allocation.
        if self.coeffs.iter().all(|c| c.is_small_int()) {
            let mut g: u64 = 0;
            for &c in &self.coeffs {
                let v = match c.as_small_int() {
                    Some(v) => v.unsigned_abs(),
                    None => 0,
                };
                g = gcd_u64(g, v);
                if g == 1 {
                    return (Coeff8::ONE, Coeff8::ONE);
                }
            }
            return if g == 0 {
                (Coeff8::ONE, Coeff8::ONE)
            } else {
                (Coeff8::from_i128(g as i128, big), Coeff8::ONE)
            };
        }
        // General path: `SmallRat` / `BigInt` / `BigRat` coefficients. The
        // content of a rational vector is still a rational (`gcd` of the
        // numerators over the `lcm` of the denominators), so the same fold
        // works once the denominators are carried along. There is no early
        // exit here: `1/2` divides `1`, so a unit content seen so far says
        // nothing about the coefficients that follow.
        let mut content = Coeff8::ZERO;
        let mut lcm_den: Integer = Integer::from(1u32);
        for &c in &self.coeffs {
            content = content.content_gcd(c, big);
            let den = c.to_bigval(big).den;
            let g: Integer = Integer::from(lcm_den.unsigned_abs_ref().gcd(den.unsigned_abs_ref()));
            lcm_den = (lcm_den / g) * den;
        }
        if content.is_zero(big) {
            (Coeff8::ONE, Coeff8::ONE)
        } else {
            (content, Coeff8::demote(BigVal::from_integer(lcm_den), big))
        }
    }

    /// Repacks all exponents into a new field width.
    pub fn repack(&self, new_bits: u8) -> Self {
        let new_ctx = self.ctx.with_ord_bits(new_bits);
        let mut out = MPoly::with_capacity(new_ctx.clone(), self.len());
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            let packed = new_ctx.pack(&vars);
            out.push_term(&packed, self.coeffs[i]);
        }
        out.normalize_empty_safe();
        out
    }

    /// Repacks only when the width actually differs (no copy otherwise).
    pub fn repack_to(&self, new_bits: u8) -> Self {
        if new_bits == self.bits {
            self.clone()
        } else {
            self.repack(new_bits)
        }
    }

    /// Reconciles two operand packings when one side widened its exponent
    /// fields (e.g. a power whose exponent no longer fits 8-bit fields).
    ///
    /// The monomial universe (region, variables, order) must agree; only the
    /// field width may differ. Returns `None` when no repack is needed or when
    /// the contexts describe different universes (callers keep their assertion
    /// in that case).
    pub fn align_contexts(a: &Self, b: &Self) -> Option<(Self, Self)> {
        if a.ctx == b.ctx
            || a.ctx.nvars != b.ctx.nvars
            || a.ctx.ord != b.ctx.ord
            || a.ctx.region != b.ctx.region
        {
            return None;
        }
        let bits = a.ctx.bits.max(b.ctx.bits);
        Some((a.repack_to(bits), b.repack_to(bits)))
    }

    /// Whether every exponent (and, for degree orderings, the total degree)
    /// fits the guard-bit budget of `ctx`.
    pub fn fits_in_ctx(&self, ctx: &MPolyCtx) -> bool {
        if ctx.nvars != self.ctx.nvars || ctx.ord != self.ctx.ord {
            return false;
        }
        let limit = ctx.max_stored_exp();
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            let mut degree = 0u64;
            for &v in vars.iter() {
                if v >= limit {
                    return false;
                }
                degree = degree.saturating_add(v);
            }
            if ctx.ord.has_degree_field() && degree >= limit {
                return false;
            }
        }
        true
    }

    /// Repacks down to `ctx`'s width when needed; `None` when an exponent
    /// cannot be represented there (a wrong interpolation candidate).
    pub fn repack_to_fit(&self, ctx: &MPolyCtx) -> Option<Self> {
        if self.ctx.nvars != ctx.nvars || self.ctx.ord != ctx.ord {
            return None;
        }
        if self.bits == ctx.bits {
            return Some(self.clone());
        }
        if self.fits_in_ctx(ctx) {
            Some(self.repack(ctx.bits))
        } else {
            None
        }
    }

    pub(crate) fn normalize_empty_safe(&mut self) {
        // repacking preserves order; nothing to do unless coefficients vanished
        if self.coeffs.len() != self.exps.len() / self.words_per_exp {
            let keep = self.coeffs.len().min(self.exps.len() / self.words_per_exp);
            self.coeffs.truncate(keep);
            self.exps.truncate(keep * self.words_per_exp);
        }
    }

    /// Per-variable maximum exponents (zeros for the empty polynomial).
    pub fn max_per_var(&self) -> Vec<u64> {
        let mut maxes = vec![0u64; self.ctx.nvars];
        self.max_per_var_into(&mut maxes);
        maxes
    }

    /// [`Self::max_per_var`] on the stack for up to eight variables.
    pub fn max_per_var_small(&self) -> smallvec::SmallVec<[u64; 8]> {
        let mut maxes = smallvec::smallvec![0u64; self.ctx.nvars];
        self.max_per_var_into(&mut maxes);
        maxes
    }

    /// Writes the per-variable maximum exponents into `maxes`, which must have
    /// `ctx.nvars` entries; previous contents are overwritten. Callers that
    /// scan many polynomials can reuse one buffer and avoid the allocation
    /// made by [`Self::max_per_var`].
    pub fn max_per_var_into(&self, maxes: &mut [u64]) {
        assert_eq!(
            maxes.len(),
            self.ctx.nvars,
            "max_per_var buffer must have ctx.nvars entries"
        );
        maxes.fill(0);
        let ctx = &self.ctx;
        let mask = ctx.field_mask();
        for i in 0..self.len() {
            let words = self.exps_of(i);
            for (j, m) in maxes.iter_mut().enumerate() {
                let e = (words[ctx.var_word[j] as usize] >> ctx.var_shift[j]) & mask;
                *m = (*m).max(e);
            }
        }
    }

    // ------------------------------------------------------------------
    // DAG conversion
    // ------------------------------------------------------------------

    /// Converts a Base-region polynomial DAG.
    ///
    /// `gens` must be `Op::Sym` nodes; they are matched by symbol identity, so
    /// generator expressions from either region work with symbol leaves from
    /// either region.
    pub fn from_dag(
        arena: &Arena,
        root: ExprId,
        gens: &[ExprId],
        ord: Ordering,
    ) -> Result<MPoly, PolyError> {
        Self::from_dag_in_region(arena, RegionKind::Base, root, gens, ord)
    }

    /// Converts a polynomial DAG whose coefficients are owned by `region`.
    ///
    /// Every ingested coefficient is retagged with `arena.coeff_for(region,
    /// c)`, so a Scratch conversion never reads (or writes) `base_big`. All
    /// subsequent coefficient arithmetic uses `arena.big_for(region)` through
    /// the shared `MPolyCtx`.
    pub fn from_dag_in_region(
        arena: &Arena,
        region: RegionKind,
        root: ExprId,
        gens: &[ExprId],
        ord: Ordering,
    ) -> Result<MPoly, PolyError> {
        let ctx = MPolyCtx::new_in_region(region, gens.len(), ord);
        let big = arena.big_for(region);
        let mut gen_index: StdHashMap<u32, usize, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        for (i, &g) in gens.iter().enumerate() {
            if arena.op(g) != Op::Sym {
                return Err(PolyError::SymbolNotAGenerator);
            }
            // Match by symbol identity rather than `ExprId`: a Scratch DAG can
            // reference Base symbol leaves (and vice versa).
            gen_index.insert(arena.node(g).payload, i);
        }

        // The single context built above is borrowed by every constructor
        // below. The memo is a compact first-visit post-order vector; a small
        // id-to-slot index finds a node's entry. It is keyed by node id rather
        // than a dense per-region table because arenas are long-lived: a
        // subexpression may sit at a high id in a large arena, and sizing a
        // table to that id would cost more than the conversion itself.
        let mut memo: Vec<Option<MPoly>> = Vec::new();
        let mut slot_of: StdHashMap<ExprId, u32, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        let mut vars = vec![0u64; gens.len()];
        for item in arena.post_order(root) {
            let id = match item {
                Ok((id, _)) => id,
                Err(_) => return Err(PolyError::ExponentTooLarge),
            };
            if slot_of.contains_key(&id) {
                continue;
            }
            let n = arena.node(id);
            let p = match n.op() {
                Op::Zero => MPoly::zero(&ctx),
                Op::Int | Op::Rat => {
                    let c = arena.coeff_of(id).unwrap();
                    MPoly::constant(&ctx, arena.coeff_for(region, c))
                }
                Op::Sym => {
                    if let Some(&gi) = gen_index.get(&n.payload) {
                        vars.fill(0);
                        vars[gi] = 1;
                        MPoly::term_from_vars(&ctx, &vars, Coeff8::ONE)
                    } else {
                        return Err(PolyError::SymbolNotAGenerator);
                    }
                }
                Op::Add => {
                    let mut acc: Option<MPoly> = None;
                    for &c in arena.children_of(id) {
                        let cp = memo_poly(&memo, &slot_of, c).ok_or(PolyError::NonPolynomial)?;
                        acc = Some(match acc {
                            Some(a) => add_polys_move(a, cp, arena),
                            None => cp.clone(),
                        });
                    }
                    acc.unwrap_or_else(|| MPoly::zero(&ctx))
                }
                Op::Mul => {
                    let mut acc: Option<MPoly> = None;
                    for &c in arena.children_of(id) {
                        let cp = memo_poly(&memo, &slot_of, c).ok_or(PolyError::NonPolynomial)?;
                        // The router picks Johnson for tiny operands and the
                        // dense array kernel as soon as an intermediate is
                        // large enough to benefit.
                        acc = Some(match acc {
                            Some(a) => crate::mul::mul(&a, cp, arena),
                            None => cp.clone(),
                        });
                    }
                    acc.unwrap_or_else(|| MPoly::one(&ctx))
                }
                Op::Pow => {
                    let ch = arena.children_of(id);
                    let exp_coeff = arena.coeff_of(ch[1]).ok_or(PolyError::NonPolynomial)?;
                    let e = exp_coeff.to_i64(big).ok_or(PolyError::NonPolynomial)?;
                    if e < 0 {
                        return Err(PolyError::NegativeExponent);
                    }
                    if e > u32::MAX as i64 {
                        return Err(PolyError::ExponentTooLarge);
                    }
                    let base = memo_poly(&memo, &slot_of, ch[0]).ok_or(PolyError::NonPolynomial)?;
                    // A monomial power is exponent arithmetic only; general
                    // bases still go through the multiplication router.
                    pow_monomial(base, e as u64, arena)
                        .unwrap_or_else(|| pow_poly(base, e as u64, arena))
                }
                Op::Fun => return Err(PolyError::NonPolynomial),
                Op::Ext => return Err(PolyError::NonPolynomial),
            };
            memo.push(Some(p));
            slot_of.insert(id, (memo.len() - 1) as u32);
        }
        let slot = *slot_of.get(&root).ok_or(PolyError::NonPolynomial)?;
        let mut result = memo[slot as usize].take().ok_or(PolyError::NonPolynomial)?;
        result.normalize(arena);
        Ok(result)
    }

    /// Converts a polynomial DAG whose generators may include **opaque atom**
    /// expressions (`sin(x)`, `a(t)`, `x^(1/2)`, `pi`, ...).
    ///
    /// Symbol generator entries are still matched by symbol identity. Every
    /// non-`Sym` generator is matched by its hash-consed [`ExprId`]: the atom
    /// node becomes one indeterminate and its descendants are not inspected,
    /// so no temporary symbols are ever registered in the arena. Inside an
    /// atom, nodes that are also reachable from outside are still converted
    /// when they are rational; anything non-rational is marked skipped and
    /// only fails the conversion if a parent outside the atom actually needs
    /// it.
    ///
    /// This is the native opaque-atom lift used by the rational engine:
    /// `MPoly::to_dag` already accepts arbitrary generator expressions, so the
    /// round trip maps each atom straight back to its original `ExprId`.
    pub fn from_dag_atoms_in_region(
        arena: &Arena,
        region: RegionKind,
        root: ExprId,
        gens: &[ExprId],
        ord: Ordering,
    ) -> Result<MPoly, PolyError> {
        if gens.iter().all(|&g| arena.op(g) == Op::Sym) {
            // No opaque atoms: keep the original fast path (and its error
            // semantics) unchanged.
            return Self::from_dag_in_region(arena, region, root, gens, ord);
        }
        let ctx = MPolyCtx::new_in_region(region, gens.len(), ord);
        let big = arena.big_for(region);
        let mut gen_index: StdHashMap<u32, usize, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        let mut atom_index: StdHashMap<ExprId, usize, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        for (i, &g) in gens.iter().enumerate() {
            let n = arena.node(g);
            if n.op() == Op::Sym {
                gen_index.insert(n.payload, i);
            } else {
                atom_index.insert(g, i);
            }
        }
        // Every node strictly inside an atom. Only consulted for nodes that
        // are not themselves generators.
        let mut covered: StdHashMap<ExprId, (), FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        {
            let mut stack: Vec<ExprId> = Vec::new();
            for &g in gens.iter() {
                if atom_index.contains_key(&g) {
                    stack.extend(arena.children_of(g).iter().copied());
                }
            }
            while let Some(id) = stack.pop() {
                if covered.insert(id, ()).is_some() {
                    continue;
                }
                let n = arena.node(id);
                if !n.is_leaf() {
                    stack.extend(arena.children_of(id).iter().copied());
                }
            }
        }

        enum Entry {
            Poly(MPoly),
            Skipped,
        }
        let mut memo: Vec<Entry> = Vec::new();
        let mut slot_of: StdHashMap<ExprId, u32, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        let mut vars = vec![0u64; gens.len()];
        for item in arena.post_order(root) {
            let id = match item {
                Ok((id, _)) => id,
                Err(_) => return Err(PolyError::ExponentTooLarge),
            };
            if slot_of.contains_key(&id) {
                continue;
            }
            let mut skipped = false;
            let p = if let Some(&gi) = atom_index.get(&id) {
                vars.fill(0);
                vars[gi] = 1;
                MPoly::term_from_vars(&ctx, &vars, Coeff8::ONE)
            } else if covered.contains_key(&id)
                && !matches!(arena.op(id), Op::Zero | Op::Int | Op::Rat | Op::Sym)
            {
                // Strictly inside an atom and opaque from the polynomial
                // point of view: do not evaluate the subtree at all. A parent
                // outside the atom that needs this node reports NonPolynomial
                // (value-preserving fallback), never a wrong polynomial.
                skipped = true;
                MPoly::zero(&ctx)
            } else {
                let n = arena.node(id);
                match n.op() {
                    Op::Zero => MPoly::zero(&ctx),
                    Op::Int | Op::Rat => {
                        let c = arena.coeff_of(id).unwrap();
                        MPoly::constant(&ctx, arena.coeff_for(region, c))
                    }
                    Op::Sym => match gen_index.get(&n.payload) {
                        Some(&gi) => {
                            vars.fill(0);
                            vars[gi] = 1;
                            MPoly::term_from_vars(&ctx, &vars, Coeff8::ONE)
                        }
                        None => {
                            skipped = true;
                            MPoly::zero(&ctx)
                        }
                    },
                    Op::Add => {
                        let mut acc: Option<MPoly> = None;
                        for &c in arena.children_of(id) {
                            let cp = match slot_of.get(&c).and_then(|&s| match &memo[s as usize] {
                                Entry::Poly(p) => Some(p),
                                Entry::Skipped => None,
                            }) {
                                Some(p) => p,
                                None => {
                                    skipped = true;
                                    break;
                                }
                            };
                            acc = Some(match acc {
                                Some(a) => add_polys_move(a, cp, arena),
                                None => cp.clone(),
                            });
                        }
                        if skipped {
                            MPoly::zero(&ctx)
                        } else {
                            acc.unwrap_or_else(|| MPoly::zero(&ctx))
                        }
                    }
                    Op::Mul => {
                        let mut acc: Option<MPoly> = None;
                        for &c in arena.children_of(id) {
                            let cp = match slot_of.get(&c).and_then(|&s| match &memo[s as usize] {
                                Entry::Poly(p) => Some(p),
                                Entry::Skipped => None,
                            }) {
                                Some(p) => p,
                                None => {
                                    skipped = true;
                                    break;
                                }
                            };
                            acc = Some(match acc {
                                Some(a) => crate::mul::mul(&a, cp, arena),
                                None => cp.clone(),
                            });
                        }
                        if skipped {
                            MPoly::zero(&ctx)
                        } else {
                            acc.unwrap_or_else(|| MPoly::one(&ctx))
                        }
                    }
                    Op::Pow => {
                        let ch = arena.children_of(id);
                        let e = match arena
                            .coeff_of(ch[1])
                            .and_then(|c| c.to_i64(big))
                            .filter(|&e| e >= 0)
                        {
                            Some(e) if e <= u32::MAX as i64 => e as u64,
                            _ => {
                                skipped = true;
                                0
                            }
                        };
                        if skipped {
                            MPoly::zero(&ctx)
                        } else {
                            match slot_of.get(&ch[0]).and_then(|&s| match &memo[s as usize] {
                                Entry::Poly(p) => Some(p),
                                Entry::Skipped => None,
                            }) {
                                Some(base) => pow_monomial(base, e, arena)
                                    .unwrap_or_else(|| pow_poly(base, e, arena)),
                                None => {
                                    skipped = true;
                                    MPoly::zero(&ctx)
                                }
                            }
                        }
                    }
                    // Not an atom generator: the node is only legal if it is
                    // inside one (or otherwise reachable only from skipped
                    // parents), so record it as skipped and let the lookup
                    // decide.
                    Op::Fun | Op::Ext => {
                        skipped = true;
                        MPoly::zero(&ctx)
                    }
                }
            };
            memo.push(if skipped {
                Entry::Skipped
            } else {
                Entry::Poly(p)
            });
            slot_of.insert(id, (memo.len() - 1) as u32);
        }
        let slot = *slot_of.get(&root).ok_or(PolyError::NonPolynomial)?;
        let mut result = match &mut memo[slot as usize] {
            Entry::Poly(p) => std::mem::replace(p, MPoly::zero(&ctx)),
            Entry::Skipped => return Err(PolyError::NonPolynomial),
        };
        // A covered node that is reachable from outside also participates in
        // the polynomial; if it is non-rational the lookup above has already
        // reported the failure honestly.
        result.normalize(arena);
        Ok(result)
    }

    pub fn to_dag(&self, arena: &Arena, kind: RegionKind, gens: &[ExprId]) -> ExprId {
        let nvars = self.ctx.nvars;
        let mut vars = vec![0u64; nvars];
        let mut terms = Vec::with_capacity(self.len());
        // Every term is a monomial: a coefficient plus one power of each
        // generator. Building the canonical `Mul` directly (sorted children,
        // folded coefficient) skips the flatten/fold/merge machinery that a
        // general canonical `mul` runs for each of the (often thousands of)
        // expansion terms.
        let mut max_exp = 0u64;
        for ti in 0..self.len() {
            self.ctx.unpack(self.exps_of(ti), &mut vars);
            for &e in vars.iter() {
                max_exp = max_exp.max(e);
            }
        }
        let cache_ok = max_exp <= 4096;
        let mut power_cache: Vec<(ExprId, u8, u64)> = if cache_ok {
            vec![(ExprId::ZERO, 0, 0); nvars * (max_exp as usize + 1)]
        } else {
            Vec::new()
        };
        let gen_keys: Vec<(u8, u64)> = gens
            .iter()
            .map(|&g| (arena.op(g) as u8, arena.meta(g).hash64))
            .collect();
        let mut keyed: Vec<(u8, u64, ExprId)> = Vec::with_capacity(nvars);
        let mut children: Vec<ExprId> = Vec::with_capacity(1 + nvars);
        for ti in 0..self.len() {
            self.ctx.unpack(self.exps_of(ti), &mut vars);
            keyed.clear();
            for (vi, &e) in vars.iter().enumerate() {
                if e == 0 {
                    continue;
                }
                let (f, op, hash) = if e == 1 {
                    (gens[vi], gen_keys[vi].0, gen_keys[vi].1)
                } else if cache_ok {
                    let slot = vi * (max_exp as usize + 1) + e as usize;
                    let cached = power_cache[slot];
                    if cached.0 == ExprId::ZERO {
                        let e_node = arena.int(kind, e as i64);
                        let p = arena.pow(kind, gens[vi], e_node);
                        let key = (p, arena.op(p) as u8, arena.meta(p).hash64);
                        power_cache[slot] = key;
                        key
                    } else {
                        cached
                    }
                } else {
                    let e_node = arena.int(kind, e as i64);
                    let p = arena.pow(kind, gens[vi], e_node);
                    (p, arena.op(p) as u8, arena.meta(p).hash64)
                };
                keyed.push((op, hash, f));
            }
            keyed.zym_unstable_by_key(|&(op, hash, _)| (op, hash));
            // Hash collisions are rare; resolve equal groups structurally so
            // the child order matches `sort_ids_canonical` exactly.
            let mut k = 0;
            while k < keyed.len() {
                let (op, hash) = (keyed[k].0, keyed[k].1);
                let mut j = k + 1;
                while j < keyed.len() && keyed[j].0 == op && keyed[j].1 == hash {
                    j += 1;
                }
                if j - k > 1 {
                    keyed[k..j].zym_unstable_by(|a, b| arena.cmp_canonical(a.2, b.2));
                }
                k = j;
            }
            let has_coeff = self.coeffs[ti] != Coeff8::ONE;
            children.clear();
            if has_coeff {
                children.push(arena.intern_int(kind, self.coeffs[ti]));
            }
            for &(_, _, f) in &keyed {
                children.push(f);
            }
            let term = if children.is_empty() {
                // Constant term: the coefficient node itself (ONE when the
                // coefficient is one, which flips `has_coeff` false).
                arena.intern_int(kind, self.coeffs[ti])
            } else if children.len() == 1 {
                // A constant term with a coefficient other than one is its own
                // coefficient node; a one-element `Mul` is not canonical.
                children[0]
            } else {
                let mut flags = NodeFlags::COMMUTATIVE | NodeFlags::EXACT;
                if has_coeff {
                    flags |= NodeFlags::HAS_COEFF;
                }
                arena.intern_node(kind, Op::Mul, flags, &children)
            };
            terms.push(term);
        }
        // A single `add` sorts and merges every term at once; incrementally
        // folding `acc + term` is quadratic in the number of monomials.
        arena.add(kind, &terms)
    }
}

impl PartialEq for NmodMPoly {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
            && self.words_per_exp == other.words_per_exp
            && self.mod_ctx.n == other.mod_ctx.n
            && self.ctx == other.ctx
            && self.coeffs == other.coeffs
            && self.exps == other.exps
    }
}

impl Eq for NmodMPoly {}

/// Converts an `MPoly` into its `NmodMPoly` image.
#[derive(Clone, Debug)]
pub struct NmodMPoly {
    pub coeffs: Vec<u64>,
    pub exps: Vec<u64>,
    pub bits: u8,
    pub words_per_exp: usize,
    pub mod_ctx: Nmod,
    pub ctx: MPolyCtx,
}

impl NmodMPoly {
    pub fn new(ctx: MPolyCtx, mod_ctx: Nmod) -> Self {
        Self {
            coeffs: Vec::new(),
            exps: Vec::new(),
            bits: ctx.bits,
            words_per_exp: ctx.words_per_exp,
            mod_ctx,
            ctx,
        }
    }

    pub fn with_capacity(ctx: MPolyCtx, mod_ctx: Nmod, cap: usize) -> Self {
        let mut p = Self::new(ctx, mod_ctx);
        p.coeffs.reserve(cap);
        p.exps.reserve(cap * p.words_per_exp);
        p
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn exps_of(&self, i: usize) -> &[u64] {
        let w = self.words_per_exp;
        &self.exps[i * w..(i + 1) * w]
    }

    /// Appends a term verbatim, dropping it when its coefficient reduces to
    /// zero.
    ///
    /// This does not maintain the descending monomial order that the
    /// multiplication kernels rely on. Call [`Self::normalize`] after building
    /// a polynomial from terms pushed in arbitrary order.
    pub fn push_term(&mut self, exp: &[u64], coeff: u64) {
        let c = coeff % self.mod_ctx.n;
        if c == 0 {
            return;
        }
        self.exps.extend_from_slice(exp);
        self.coeffs.push(c);
    }

    pub fn zero(ctx: &MPolyCtx, mod_ctx: Nmod) -> Self {
        Self::new(ctx.clone(), mod_ctx)
    }

    pub fn one(ctx: &MPolyCtx, mod_ctx: Nmod) -> Self {
        let mut p = Self::new(ctx.clone(), mod_ctx);
        p.push_term(&vec![0u64; ctx.words_per_exp], 1);
        p
    }

    pub fn repack(&self, new_bits: u8) -> Self {
        let new_ctx = self.ctx.with_ord_bits(new_bits);
        let mut out = NmodMPoly::with_capacity(new_ctx.clone(), self.mod_ctx, self.len());
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            let packed = new_ctx.pack(&vars);
            out.push_term(&packed, self.coeffs[i]);
        }
        out
    }

    /// Repacks only when the width actually differs (no copy otherwise).
    pub fn repack_to(&self, new_bits: u8) -> Self {
        if new_bits == self.bits {
            self.clone()
        } else {
            self.repack(new_bits)
        }
    }

    /// Whether every exponent (and, for degree orderings, the total degree)
    /// fits the guard-bit budget of `ctx`.
    pub fn fits_in_ctx(&self, ctx: &MPolyCtx) -> bool {
        if ctx.nvars != self.ctx.nvars || ctx.ord != self.ctx.ord {
            return false;
        }
        let limit = ctx.max_stored_exp();
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            let mut degree = 0u64;
            for &v in vars.iter() {
                if v >= limit {
                    return false;
                }
                degree = degree.saturating_add(v);
            }
            if ctx.ord.has_degree_field() && degree >= limit {
                return false;
            }
        }
        true
    }

    /// Repacks down to `ctx`'s width when needed; `None` when an exponent
    /// cannot be represented there (a wrong interpolation candidate).
    pub fn repack_to_fit(&self, ctx: &MPolyCtx) -> Option<Self> {
        if self.ctx.nvars != ctx.nvars || self.ctx.ord != ctx.ord {
            return None;
        }
        if self.bits == ctx.bits {
            return Some(self.clone());
        }
        if self.fits_in_ctx(ctx) {
            Some(self.repack(ctx.bits))
        } else {
            None
        }
    }

    pub fn max_per_var(&self) -> Vec<u64> {
        let mut maxes = vec![0u64; self.ctx.nvars];
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            for (m, &v) in maxes.iter_mut().zip(vars.iter()) {
                *m = (*m).max(v);
            }
        }
        maxes
    }

    /// [`Self::max_per_var`] on the stack for up to eight variables.
    pub fn max_per_var_small(&self) -> smallvec::SmallVec<[u64; 8]> {
        let mut maxes: smallvec::SmallVec<[u64; 8]> = smallvec::smallvec![0u64; self.ctx.nvars];
        let mut vars: smallvec::SmallVec<[u64; 8]> = smallvec::smallvec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            for (m, &v) in maxes.iter_mut().zip(vars.iter()) {
                *m = (*m).max(v);
            }
        }
        maxes
    }

    pub fn normalize(&mut self) {
        let n = self.len();
        if n <= 1 {
            return;
        }
        let w = self.words_per_exp;
        let ctx = &self.ctx;
        // Already in strictly descending monomial order: no duplicates can
        // exist and no zero coefficients are stored by `push_term`.
        if self.coeffs.iter().all(|&c| c != 0)
            && (1..n).all(|i| monomial_cmp(ctx, self.exps_of(i - 1), self.exps_of(i)).is_gt())
        {
            return;
        }
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.zym_unstable_by(|&i, &j| {
            monomial_cmp(ctx, self.exps_of(i as usize), self.exps_of(j as usize)).reverse()
        });
        let mut new_exps = Vec::with_capacity(self.exps.len());
        let mut new_coeffs: Vec<u64> = Vec::with_capacity(n);
        for &i in idx.iter() {
            let e = &self.exps[(i as usize) * w..(i as usize + 1) * w];
            if new_coeffs.len() > 0 && &new_exps[new_exps.len() - w..] == e {
                let last = new_coeffs.len() - 1;
                new_coeffs[last] = self.mod_ctx.add(new_coeffs[last], self.coeffs[i as usize]);
                if new_coeffs[last] == 0 {
                    new_coeffs.pop();
                    new_exps.truncate(new_exps.len() - w);
                }
                continue;
            }
            new_exps.extend_from_slice(e);
            new_coeffs.push(self.coeffs[i as usize]);
        }
        self.exps = new_exps;
        self.coeffs = new_coeffs;
    }

    /// Multiplies every coefficient by a fixed scalar using Shoup
    /// precomputation (`floor(w * 2^64 / n)`), matching FLINT's fixed-scalar
    /// kernel.
    pub fn scalar_mul(&self, scalar: u64) -> Self {
        let m = self.mod_ctx;
        let w = scalar % m.n;
        let w_pre = m.precompute_shoup(w);
        let mut out = Self::with_capacity(self.ctx.clone(), m, self.len());
        for i in 0..self.len() {
            let c = m.mul_shoup(self.coeffs[i], w, w_pre);
            if c != 0 {
                out.push_term(self.exps_of(i), c);
            }
        }
        out
    }

    /// In-place Shoup-based scalar multiplication.
    pub fn scalar_mul_assign(&mut self, scalar: u64) {
        let m = self.mod_ctx;
        let w = scalar % m.n;
        let w_pre = m.precompute_shoup(w);
        let words = self.words_per_exp;
        let mut out = 0usize;
        for i in 0..self.coeffs.len() {
            let c = m.mul_shoup(self.coeffs[i], w, w_pre);
            if c != 0 {
                self.coeffs[out] = c;
                if out != i {
                    self.exps
                        .copy_within(i * words..(i + 1) * words, out * words);
                }
                out += 1;
            }
        }
        self.coeffs.truncate(out);
        self.exps.truncate(out * words);
    }

    pub fn from_mpoly(p: &MPoly, mod_ctx: Nmod, arena: &Arena) -> Result<Self, PolyError> {
        let big = arena.big_for(p.ctx.region);
        let mut out = NmodMPoly::with_capacity(p.ctx.clone(), mod_ctx, p.len());
        for i in 0..p.len() {
            let c = reduce_coeff(p.coeffs[i], mod_ctx, big)?;
            out.push_term(p.exps_of(i), c);
        }
        Ok(out)
    }

    pub fn from_dag(
        arena: &Arena,
        root: ExprId,
        gens: &[ExprId],
        ord: Ordering,
        mod_ctx: Nmod,
    ) -> Result<NmodMPoly, PolyError> {
        let region = if root.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        let ctx = MPolyCtx::new_in_region(region, gens.len(), ord);
        let big = arena.big_for(region);
        let mut gen_index: StdHashMap<u32, usize, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        for (i, &g) in gens.iter().enumerate() {
            if arena.op(g) != Op::Sym {
                return Err(PolyError::SymbolNotAGenerator);
            }
            gen_index.insert(arena.node(g).payload, i);
        }
        let mut memo: StdHashMap<ExprId, NmodMPoly, FixedState> =
            StdHashMap::with_hasher(FixedState::default());
        for item in arena.post_order(root) {
            let id = match item {
                Ok((id, _)) => id,
                Err(_) => return Err(PolyError::ExponentTooLarge),
            };
            if memo.contains_key(&id) {
                continue;
            }
            let n = arena.node(id);
            let p = match n.op() {
                Op::Zero => NmodMPoly::zero(&ctx, mod_ctx),
                Op::Int | Op::Rat => {
                    let c = reduce_coeff(arena.coeff_of(id).unwrap(), mod_ctx, big)?;
                    let mut p = NmodMPoly::new(ctx.clone(), mod_ctx);
                    p.push_term(&vec![0u64; ctx.words_per_exp], c);
                    p
                }
                Op::Sym => {
                    if let Some(&gi) = gen_index.get(&n.payload) {
                        let mut vars = vec![0u64; gens.len()];
                        vars[gi] = 1;
                        let mut p = NmodMPoly::new(ctx.clone(), mod_ctx);
                        p.push_term(&ctx.pack(&vars), 1);
                        p
                    } else {
                        return Err(PolyError::SymbolNotAGenerator);
                    }
                }
                Op::Add => {
                    let mut acc = NmodMPoly::zero(&ctx, mod_ctx);
                    for &c in arena.children_of(id) {
                        acc = add_polys_nmod(
                            &acc,
                            memo.get(&c).ok_or(PolyError::NonPolynomial)?,
                            mod_ctx,
                        );
                    }
                    acc
                }
                Op::Mul => {
                    let mut acc = NmodMPoly::one(&ctx, mod_ctx);
                    for &c in arena.children_of(id) {
                        acc = mul_johnson_nmod(&acc, memo.get(&c).ok_or(PolyError::NonPolynomial)?);
                    }
                    acc
                }
                Op::Pow => {
                    let ch = arena.children_of(id);
                    let e = arena
                        .coeff_of(ch[1])
                        .and_then(|c| c.to_i64(big))
                        .ok_or(PolyError::NonPolynomial)?;
                    if e < 0 {
                        return Err(PolyError::NegativeExponent);
                    }
                    if e > u32::MAX as i64 {
                        return Err(PolyError::ExponentTooLarge);
                    }
                    pow_poly_nmod(
                        memo.get(&ch[0]).ok_or(PolyError::NonPolynomial)?,
                        e as u64,
                        mod_ctx,
                    )
                }
                Op::Fun => return Err(PolyError::NonPolynomial),
                Op::Ext => return Err(PolyError::NonPolynomial),
            };
            memo.insert(id, p);
        }
        let mut result = memo.remove(&root).ok_or(PolyError::NonPolynomial)?;
        result.normalize();
        Ok(result)
    }

    pub fn to_dag(&self, arena: &Arena, kind: RegionKind, gens: &[ExprId]) -> ExprId {
        let mut acc = ExprId::ZERO;
        let mut vars = vec![0u64; self.ctx.nvars];
        for i in 0..self.len() {
            self.ctx.unpack(self.exps_of(i), &mut vars);
            let coeff = Coeff8::from_i128(self.coeffs[i] as i128, &arena.big_for(self.ctx.region));
            let mut term = arena.intern_int(kind, coeff);
            for (vi, &e) in vars.iter().enumerate() {
                if e == 0 {
                    continue;
                }
                let e_node = arena.int(kind, e as i64);
                let p = arena.pow(kind, gens[vi], e_node);
                term = arena.mul(kind, &[term, p]);
            }
            acc = arena.add(kind, &[acc, term]);
        }
        acc
    }
}

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

/// `from_dag` memo entry for `id`, `None` when the node has not been
/// converted yet.
#[inline]
fn memo_poly<'a>(
    memo: &'a [Option<MPoly>],
    slot_of: &StdHashMap<ExprId, u32, FixedState>,
    id: ExprId,
) -> Option<&'a MPoly> {
    memo.get(*slot_of.get(&id)? as usize)?.as_ref()
}

pub fn add_polys(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    if let Some((a, b)) = MPoly::align_contexts(a, b) {
        return add_polys(&a, &b, arena);
    }
    assert_eq!(a.ctx, b.ctx, "polynomial contexts must match");
    let mut out = MPoly::with_capacity(a.ctx.clone(), a.len() + b.len());
    merge_polys(&mut out, &a.exps, &a.coeffs, b, arena);
    out
}

/// `a + b` consuming `a`, so the accumulator's context allocation is moved
/// into the sum instead of cloned. `a` must be in descending monomial order.
fn add_polys_move(a: MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    if let Some((a, b)) = MPoly::align_contexts(&a, b) {
        return add_polys_move(a, &b, arena);
    }
    assert_eq!(a.ctx, b.ctx, "polynomial contexts must match");
    let MPoly {
        coeffs, exps, ctx, ..
    } = a;
    let mut out = MPoly::with_capacity(ctx, coeffs.len() + b.len());
    merge_polys(&mut out, &exps, &coeffs, b, arena);
    out
}

/// Merges the descending term streams `ae`/`ac` and `b` into `out`, which
/// must have the same packing as `b`.
fn merge_polys(out: &mut MPoly, ae: &[u64], ac: &[Coeff8], b: &MPoly, arena: &Arena) {
    let big = arena.big_for(b.ctx.region);
    let w = b.ctx.words_per_exp;
    let alen = ac.len();
    let (mut i, mut j) = (0usize, 0usize);
    while i < alen || j < b.len() {
        if j >= b.len() {
            out.push_term(&ae[i * w..(i + 1) * w], ac[i]);
            i += 1;
            continue;
        }
        if i >= alen {
            out.push_term(b.exps_of(j), b.coeffs[j]);
            j += 1;
            continue;
        }
        match monomial_cmp(&b.ctx, &ae[i * w..(i + 1) * w], b.exps_of(j)) {
            std::cmp::Ordering::Greater => {
                out.push_term(&ae[i * w..(i + 1) * w], ac[i]);
                i += 1;
            }
            std::cmp::Ordering::Less => {
                out.push_term(b.exps_of(j), b.coeffs[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let c = ac[i].add(b.coeffs[j], big);
                if !c.is_zero(big) {
                    out.push_term(&ae[i * w..(i + 1) * w], c);
                }
                i += 1;
                j += 1;
            }
        }
    }
}

pub fn add_polys_nmod(a: &NmodMPoly, b: &NmodMPoly, m: Nmod) -> NmodMPoly {
    assert_eq!(a.ctx, b.ctx, "polynomial contexts must match");
    let ctx = a.ctx.clone();
    let mut out = NmodMPoly::with_capacity(ctx, m, a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() || j < b.len() {
        if j >= b.len() {
            out.push_term(a.exps_of(i), a.coeffs[i]);
            i += 1;
            continue;
        }
        if i >= a.len() {
            out.push_term(b.exps_of(j), b.coeffs[j]);
            j += 1;
            continue;
        }
        match monomial_cmp(&a.ctx, a.exps_of(i), b.exps_of(j)) {
            std::cmp::Ordering::Greater => {
                out.push_term(a.exps_of(i), a.coeffs[i]);
                i += 1;
            }
            std::cmp::Ordering::Less => {
                out.push_term(b.exps_of(j), b.coeffs[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let c = m.add(a.coeffs[i], b.coeffs[j]);
                if c != 0 {
                    out.push_term(a.exps_of(i), c);
                }
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// `base^e` when `base` is a single monomial and every resulting exponent
/// fits the packing; `None` otherwise so the caller runs the general
/// exponentiation, which repacks to a wider field when needed.
fn pow_monomial(base: &MPoly, e: u64, arena: &Arena) -> Option<MPoly> {
    let ctx = &base.ctx;
    if e == 0 {
        return Some(MPoly::one(ctx));
    }
    if e == 1 {
        return Some(base.clone());
    }
    if base.len() != 1 {
        return None;
    }
    // A monomial's exponents scale by `e` field-wise; `fits` rejects a
    // scaling that would touch a guard bit. `unpack`/`pack` allocate small
    // scratch vectors, still far cheaper than multiplying polynomials `e`
    // times.
    let mut vars = vec![0u64; ctx.nvars];
    ctx.unpack(base.exps_of(0), &mut vars);
    for v in vars.iter_mut() {
        *v = v.checked_mul(e)?;
    }
    if !ctx.fits(&vars) {
        return None;
    }
    let big = arena.big_for(base.ctx.region);
    let mut k = e;
    let mut b = base.coeffs[0];
    let mut acc = Coeff8::ONE;
    while k > 0 {
        if k & 1 == 1 {
            acc = acc.mul(b, big);
        }
        k >>= 1;
        if k > 0 {
            b = b.mul(b, big);
        }
    }
    let mut out = MPoly::with_capacity(ctx.clone(), 1);
    if !acc.is_zero(big) {
        out.push_term(&ctx.pack(&vars), acc);
    }
    Some(out)
}

fn pow_poly(base: &MPoly, mut e: u64, arena: &Arena) -> MPoly {
    let ctx = base.ctx.clone();
    if e == 0 {
        return MPoly::one(&ctx);
    }
    if e == 1 {
        return base.clone();
    }
    // Very sparse bases multiplied by hand stay inside the Johnson regime:
    // every intermediate is smaller than the first squaring would be.
    if base.len() >= 2 && base.len() <= 8 && e <= 48 {
        let mut acc = MPoly::one(&ctx);
        for _ in 0..e {
            // Once the running power is large, the product leaves the
            // Johnson regime: the dense exact array kernel handles the
            // same pairs with far less heap traffic.
            acc = if acc.len() >= 128
                && acc.ctx.ord.has_degree_field()
                && crate::mul::array_eligible(&acc, base)
            {
                crate::mul::mul_array(&acc, base, arena)
            } else {
                mul_johnson(&acc, base, arena)
            };
        }
        return acc;
    }
    // Balanced exponentiation through the router, so an intermediate power
    // that becomes `array_eligible` uses the dense exact array kernel instead
    // of staying in the Johnson heap (this is the `(1+x+y+z)^8/12` case).
    let mut result = MPoly::one(&ctx);
    let mut b = base.clone();
    while e > 0 {
        if e & 1 == 1 {
            result = crate::mul::mul(&result, &b, arena);
        }
        e >>= 1;
        if e > 0 {
            b = crate::mul::mul(&b, &b, arena);
        }
    }
    result
}

fn pow_poly_nmod(base: &NmodMPoly, mut e: u64, m: Nmod) -> NmodMPoly {
    let ctx = base.ctx.clone();
    let mut result = NmodMPoly::one(&ctx, m);
    let mut b = base.clone();
    while e > 0 {
        if e & 1 == 1 {
            result = crate::mul::mul_nmod(&result, &b);
        }
        e >>= 1;
        if e > 0 {
            b = crate::mul::mul_nmod(&b, &b);
        }
    }
    result
}

fn reduce_coeff(c: Coeff8, m: Nmod, big: &BigArena) -> Result<u64, PolyError> {
    if let Some(v) = c.as_small_int() {
        return Ok(zym_core::reduce_i64_mod(v, m.n));
    }
    if let Some((n, d)) = c.as_small_rat() {
        let num = zym_core::reduce_i64_mod(n as i64, m.n);
        let den = (d as u64) % m.n;
        let inv = m.inv(den).ok_or(PolyError::NotInvertibleModuloPrime)?;
        return Ok(m.mul(num, inv));
    }
    let v = big.get(c.big_id().expect("big coefficient"));
    let num = mod_integer(&v.num, m.n);
    let den = mod_integer(&v.den, m.n);
    let inv = m.inv(den).ok_or(PolyError::NotInvertibleModuloPrime)?;
    Ok(m.mul(num, inv))
}

fn mod_integer(i: &malachite_nz::integer::Integer, p: u64) -> u64 {
    let s = i.to_string();
    let neg = s.starts_with('-');
    let mut acc: u64 = 0;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            acc = (((acc as u128) * 10 + (b - b'0') as u128) % (p as u128)) as u64;
        }
    }
    if neg && acc != 0 {
        p - acc
    } else {
        acc
    }
}

use zym_core::sort::ZymSort;
