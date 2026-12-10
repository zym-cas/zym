//! Eager, deterministic canonicalization.
//!
//! `Add` and `Mul` normalization runs entirely inside thread-local scratch
//! buffers (`SmallVec<[ExprId; 64]>`) before the intern table is queried:
//! flatten -> sort -> merge -> intern. A cache hit performs zero heap
//! allocations.
//!
//! Ordering is always content addressed: `(op, meta.hash64, structural_cmp)`.
//! Raw `ExprId` values are never used as sort keys, which makes canonical forms
//! independent of interning order (Alkahest's critical bug).

use std::cell::RefCell;

use smallvec::SmallVec;

use crate::arena::{Arena, RegionKind};
use crate::coeff::Coeff8;
use crate::node::{
    is_custom_fun_flags, ConstId, ExprId, ExtKind, ExtNode, FunKind, NodeFlags, Op, RelOp, SetOp,
    MAX_FLAT_ARITY,
};
use crate::symbol::{FunctionId, SymbolId};

type IdBuf = SmallVec<[ExprId; 64]>;

/// Numeric value of a leaf used by constant folding.
#[derive(Clone, Copy, Debug)]
enum NumericValue {
    Exact(Coeff8),
    Float(f64),
    Big(ExprId),
}

/// Normalizes an exact rational with a positive denominator.
fn rat_normalize(num: i128, den: i128) -> Option<(i128, i128)> {
    if den == 0 {
        return None;
    }
    let (mut num, mut den) = if den < 0 { (-num, -den) } else { (num, den) };
    if num == 0 {
        return Some((0, 1));
    }
    let (mut a, mut b) = (num.unsigned_abs(), den.unsigned_abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    let g = a.max(1);
    num /= g as i128;
    den /= g as i128;
    Some((num, den))
}

fn rat_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    let num = a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?;
    let den = a.1.checked_mul(b.1)?;
    rat_normalize(num, den)
}

fn rat_mul(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    rat_normalize(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?)
}

fn rat_neg(a: (i128, i128)) -> (i128, i128) {
    (-a.0, a.1)
}

/// Integer square root for a non-negative `u128` (Newton's method).
fn isqrt_u128(v: u128) -> Option<u128> {
    if v == 0 {
        return Some(0);
    }
    let mut x = 1u128 << ((128 - v.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + v / x) / 2;
        if y >= x {
            break;
        }
        x = y;
    }
    if x.checked_mul(x) == Some(v) {
        Some(x)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
enum NumericOp {
    Add,
    Mul,
}

fn parse_ratio_f64(s: &str) -> Option<f64> {
    match s.split_once('/') {
        Some((num, den)) => {
            let n: f64 = num.trim().parse().ok()?;
            let d: f64 = den.trim().parse().ok()?;
            Some(n / d)
        }
        None => s.trim().parse().ok(),
    }
}

thread_local! {
    static ID_POOL: RefCell<Vec<IdBuf>> = const { RefCell::new(Vec::new()) };
    static KEY_POOL: RefCell<Vec<SmallVec<[TermKey; 64]>>> = const { RefCell::new(Vec::new()) };
    static FACTOR_POOL: RefCell<Vec<SmallVec<[FactorKey; 64]>>> = const { RefCell::new(Vec::new()) };
    static CMP_STACK: RefCell<Vec<(ExprId, ExprId)>> = const { RefCell::new(Vec::new()) };
    static SORT_KEY_POOL: RefCell<Vec<Vec<(u8, u64, ExprId)>>> = const { RefCell::new(Vec::new()) };
}

fn with_sort_keys<R>(f: impl FnOnce(&mut Vec<(u8, u64, ExprId)>) -> R) -> R {
    let mut buf = SORT_KEY_POOL
        .with(|p| p.borrow_mut().pop())
        .unwrap_or_default();
    buf.clear();
    let r = f(&mut buf);
    SORT_KEY_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        if pool.len() < 4 {
            pool.push(buf);
        }
    });
    r
}

/// Sorts `items` by the `(op, hash64)` prefix of the canonical order and then
/// resolves equal-prefix runs with `tie`. `(op, hash64)` is a prefix of both
/// `cmp_term_keys` and `cmp_canonical`, so the result is the exact total order
/// while the hot comparisons become a cached-tuple comparison.
fn sort_by_op_hash<T, F>(items: &mut [T], key: impl Fn(&T) -> (u8, u64), tie: F)
where
    F: Fn(&T, &T) -> std::cmp::Ordering,
{
    items.zym_unstable_by_key(|x| key(x));
    let n = items.len();
    let mut i = 0;
    while i < n {
        let (op, hash) = key(&items[i]);
        let mut j = i + 1;
        while j < n && key(&items[j]) == (op, hash) {
            j += 1;
        }
        if j - i > 1 {
            items[i..j].zym_unstable_by(&tie);
        }
        i = j;
    }
}

fn with_ids<R>(f: impl FnOnce(&mut IdBuf) -> R) -> R {
    let mut buf = ID_POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
    buf.clear();
    let r = f(&mut buf);
    ID_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        if pool.len() < 8 {
            pool.push(buf);
        }
    });
    r
}

fn with_keys<R>(f: impl FnOnce(&mut SmallVec<[TermKey; 64]>) -> R) -> R {
    let mut buf = KEY_POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
    buf.clear();
    let r = f(&mut buf);
    KEY_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        if pool.len() < 8 {
            pool.push(buf);
        }
    });
    r
}

fn with_factors<R>(f: impl FnOnce(&mut SmallVec<[FactorKey; 64]>) -> R) -> R {
    let mut buf = FACTOR_POOL
        .with(|p| p.borrow_mut().pop())
        .unwrap_or_default();
    buf.clear();
    let r = f(&mut buf);
    FACTOR_POOL.with(|p| {
        let mut pool = p.borrow_mut();
        if pool.len() < 8 {
            pool.push(buf);
        }
    });
    r
}

/// Decomposed view of an `Add` term.
#[derive(Clone, Copy, Debug)]
struct TermKey {
    coeff: Coeff8,
    hash: u64,
    body_op: u8,
    /// The term exactly as it appeared in the (canonical) arena.
    orig: ExprId,
    /// Single body: the term itself. Mul body: the `Mul` node id.
    body_id: u32,
    body_start: u32,
    body_len: u32,
    is_const: bool,
    /// True when the body came from a `Mul` node (as opposed to a bare term).
    is_mul_body: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpKind {
    One,
    Int(i128),
}

#[derive(Clone, Copy, Debug)]
struct FactorKey {
    base: ExprId,
    exp: ExpKind,
    orig: ExprId,
}

/// Coefficient-free body of a parallel branch.
///
/// `None` means the branch is a pure numeric leaf; `One` is a single factor;
/// `Slice` is the canonical `Mul` factor list without its numeric coefficient.
#[derive(Clone, Copy, Debug)]
enum ParaBody<'a> {
    None,
    One(ExprId),
    Slice(&'a [ExprId]),
}

impl ParaBody<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::None => 0,
            Self::One(_) => 1,
            Self::Slice(ids) => ids.len(),
        }
    }

    #[inline]
    fn id_at(self, i: usize) -> Option<ExprId> {
        match self {
            Self::None => None,
            Self::One(id) if i == 0 => Some(id),
            Self::One(_) => None,
            Self::Slice(ids) => ids.get(i).copied(),
        }
    }
}

impl Arena {
    #[inline]
    pub fn const_coeff(&self, id: ExprId) -> Option<Coeff8> {
        self.coeff_of(id)
    }

    #[inline]
    fn is_const_node(&self, id: ExprId) -> bool {
        matches!(self.op(id), Op::Zero | Op::Int | Op::Rat)
    }

    /// Numeric value of a canonical numeric leaf.
    #[inline]
    fn numeric_leaf(&self, id: ExprId) -> Option<NumericValue> {
        match self.op(id) {
            Op::Zero | Op::Int | Op::Rat => self.coeff_of(id).map(NumericValue::Exact),
            Op::Ext => {
                if self.is_bigfloat(id) {
                    return Some(NumericValue::Big(id));
                }
                if let Some(v) = self.float_value(id) {
                    return Some(NumericValue::Float(v));
                }
                // The non-finite constants are genuine numeric values for
                // folding purposes (`oo + 1`, `0 * oo = nan`).
                match self.const_id(id) {
                    Some(ConstId::Infinity) => Some(NumericValue::Float(f64::INFINITY)),
                    Some(ConstId::NegInfinity) => Some(NumericValue::Float(f64::NEG_INFINITY)),
                    Some(ConstId::NaN) => Some(NumericValue::Float(f64::NAN)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Exact or approximate `f64` value of a coefficient.
    fn coeff_to_f64(&self, c: Coeff8) -> f64 {
        if let Some(v) = c.as_small_int() {
            return v as f64;
        }
        if let Some((n, d)) = c.as_small_rat() {
            return n as f64 / d as f64;
        }
        parse_ratio_f64(&c.to_string_value(self.big_of_coeff(c))).unwrap_or(f64::NAN)
    }

    /// Folds an all-numeric `Add`/`Mul` argument list when at least one `Float`
    /// leaf is present. Without a `Float` the exact coefficient machinery
    /// handles the same inputs, so this returns `None` to preserve exactness.
    fn fold_numeric(&self, kind: RegionKind, op: NumericOp, args: &[ExprId]) -> Option<ExprId> {
        let mut any_float = false;
        let mut max_big_prec = 0u32;
        for &id in args {
            match self.numeric_leaf(id)? {
                NumericValue::Exact(_) => {}
                NumericValue::Float(_) => any_float = true,
                NumericValue::Big(id) => {
                    max_big_prec = max_big_prec.max(self.bigfloat_of(id)?.prec);
                }
            }
        }
        if max_big_prec > 0 {
            // High-precision path: never downgrade a BigFloat to binary64.
            let prec = max_big_prec;
            let mut acc = match op {
                NumericOp::Add => crate::mp::BigFloat::zero(prec),
                NumericOp::Mul => crate::mp::BigFloat::one(prec),
            };
            for &id in args {
                let v = match self.numeric_leaf(id).expect("checked above") {
                    NumericValue::Exact(c) => {
                        crate::mp::BigFloat::from_coeff8(c, self.big_of_coeff(c), prec)
                    }
                    NumericValue::Float(v) => crate::mp::BigFloat::from_f64(v, prec),
                    NumericValue::Big(id) => self.bigfloat_of(id)?.clone().round(prec),
                };
                acc = match op {
                    NumericOp::Add => acc.add(&v, prec),
                    NumericOp::Mul => acc.mul(&v, prec),
                };
            }
            return Some(self.bigfloat(kind, acc));
        }
        if !any_float {
            return None;
        }
        let mut acc = match op {
            NumericOp::Add => 0.0f64,
            NumericOp::Mul => 1.0f64,
        };
        for &id in args {
            let v = match self.numeric_leaf(id).expect("checked above") {
                NumericValue::Exact(c) => self.coeff_to_f64(c),
                NumericValue::Float(v) => v,
                NumericValue::Big(_) => unreachable!("BigFloat handled above"),
            };
            acc = match op {
                NumericOp::Add => acc + v,
                NumericOp::Mul => acc * v,
            };
        }
        Some(self.float(kind, acc))
    }

    /// Exact `(numerator, denominator)` of a coefficient that fits in `i128`.
    #[inline]
    fn coeff_ratio_i128(&self, kind: RegionKind, c: Coeff8) -> Option<(i128, i128)> {
        if let Some(v) = c.as_small_int() {
            return Some((v as i128, 1));
        }
        if let Some((n, d)) = c.as_small_rat() {
            return Some((n as i128, d as i128));
        }
        // A canonical operation may receive a child interned in the other
        // region (e.g. `expand` over a Base expression writing to Scratch).
        // Materialise the coefficient in the caller's arena first; reading a
        // Base big id from the Scratch arena is out of bounds.
        let c = self.coeff_for(kind, c);
        let v = c.to_bigval(self.big_for(kind));
        Some((i128::try_from(&v.num).ok()?, i128::try_from(&v.den).ok()?))
    }

    /// Exact real/imaginary parts of a concrete complex expression, as
    /// `((re_num, re_den), (im_num, im_den))` in lowest terms.
    ///
    /// Recognizes rational leaves, `I`, products of those, and sums thereof.
    /// Anything else (symbols, transcendental constants, functions) returns
    /// `None`, so callers never "prove" a value they do not know.
    fn exact_complex_parts(&self, id: ExprId) -> Option<((i128, i128), (i128, i128))> {
        let kind = self.kind_of(id);
        if let Some(c) = self.const_coeff(id) {
            return Some((self.coeff_ratio_i128(kind, c)?, (0, 1)));
        }
        if self.const_id(id) == Some(ConstId::I) {
            return Some(((0, 1), (1, 1)));
        }
        match self.op(id) {
            Op::Add => {
                let mut acc = ((0i128, 1i128), (0i128, 1i128));
                for &c in self.children_of(id) {
                    let part = self.exact_complex_parts(c)?;
                    acc = (rat_add(acc.0, part.0)?, rat_add(acc.1, part.1)?);
                }
                Some(acc)
            }
            Op::Mul => {
                let mut acc = ((1i128, 1i128), (0i128, 1i128));
                for &c in self.children_of(id) {
                    let part = self.exact_complex_parts(c)?;
                    let (ar, ai) = acc;
                    let (br, bi) = part;
                    acc = (
                        rat_add(rat_mul(ar, br)?, rat_neg(rat_mul(ai, bi)?))?,
                        rat_add(rat_mul(ar, bi)?, rat_mul(ai, br)?)?,
                    );
                }
                Some(acc)
            }
            _ => None,
        }
    }

    /// Exact `sqrt` folding: `sqrt(4) -> 2`, `sqrt(1/4) -> 1/2`,
    /// `sqrt(-1) -> I`, `sqrt(-9/4) -> 3*I/2`.
    fn fold_sqrt(&self, kind: RegionKind, arg: ExprId) -> Option<ExprId> {
        let c = self.const_coeff(arg)?;
        let (n, d) = self.coeff_ratio_i128(kind, c)?;
        if n == 0 {
            return Some(ExprId::ZERO);
        }
        let negative = n < 0;
        let sn = i128::try_from(isqrt_u128(n.unsigned_abs())?).ok()?;
        let sd = i128::try_from(isqrt_u128(d.unsigned_abs())?).ok()?;
        if sd == 0 {
            return None;
        }
        let coeff = Coeff8::from_rat_i128(sn, sd, self.big_for(kind))?;
        if !negative {
            return Some(self.intern_int(kind, coeff));
        }
        let i = self.const_in_region(kind, ConstId::I);
        if sn == 1 && sd == 1 {
            return Some(i);
        }
        let c = self.intern_int(kind, coeff);
        Some(self.mul(kind, &[c, i]))
    }

    /// Exact `Abs` folding for concrete real/complex values:
    /// `Abs(-3) -> 3`, `Abs(-2/5) -> 2/5`, `Abs(3 + 4*I) -> 5`.
    fn fold_abs(&self, kind: RegionKind, arg: ExprId) -> Option<ExprId> {
        if let Some(bf) = self.bigfloat_of(arg) {
            return Some(self.bigfloat(kind, bf.abs()));
        }
        if let Some(v) = self.float_value(arg) {
            return Some(self.float(kind, v.abs()));
        }
        let ((rn, rd), (im_n, im_d)) = self.exact_complex_parts(arg)?;
        if im_n == 0 {
            let coeff = Coeff8::from_rat_i128(rn.abs(), rd, self.big_for(kind))?;
            return Some(self.intern_int(kind, coeff));
        }
        let re2 = rat_mul((rn, rd), (rn, rd))?;
        let im2 = rat_mul((im_n, im_d), (im_n, im_d))?;
        let sum = rat_add(re2, im2)?;
        if sum.0 <= 0 {
            return Some(ExprId::ZERO);
        }
        let sn = i128::try_from(isqrt_u128(sum.0 as u128)?).ok()?;
        let sd = i128::try_from(isqrt_u128(sum.1 as u128)?).ok()?;
        let coeff = Coeff8::from_rat_i128(sn, sd, self.big_for(kind))?;
        Some(self.intern_int(kind, coeff))
    }

    /// Folds a builtin function whose argument is an exact numeric value.
    fn fold_builtin_fun(&self, kind: RegionKind, f: FunKind, args: &[ExprId]) -> Option<ExprId> {
        if args.len() != 1 {
            return None;
        }
        match f {
            FunKind::Sqrt => {
                if let Some(bf) = self.bigfloat_of(args[0]) {
                    if !bf.is_negative() {
                        return Some(self.bigfloat(kind, bf.sqrt(bf.prec)));
                    }
                }
                self.fold_sqrt(kind, args[0])
            }
            FunKind::Abs => self.fold_abs(kind, args[0]),
            _ => None,
        }
    }

    /// Folds `base^exp` when both are exact numeric leaves and the result fits
    /// in `i128`. `checked_pow` bounds the work, so `2^1000000` is refused
    /// instead of materialising a million-bit integer.
    fn fold_exact_pow(&self, kind: RegionKind, base: ExprId, exp: ExprId) -> Option<ExprId> {
        let bc = self.const_coeff(base)?;
        let ec = self.const_coeff(exp)?;
        let e = self.coeff_to_i64(kind, ec)?;
        if e == 0 || e == 1 {
            return None;
        }
        let (bn, bd) = self.coeff_ratio_i128(kind, bc)?;
        let magnitude = e.unsigned_abs();
        if magnitude > 1_000_000 {
            return None;
        }
        let e32 = u32::try_from(magnitude).ok()?;
        let (num, den) = if e > 0 {
            (bn.checked_pow(e32)?, bd.checked_pow(e32)?)
        } else {
            if bn == 0 {
                return None;
            }
            (bd.checked_pow(e32)?, bn.checked_pow(e32)?)
        };
        if den == 0 {
            return None;
        }
        let coeff = Coeff8::from_rat_i128(num, den, self.big_for(kind))?;
        Some(self.intern_int(kind, coeff))
    }

    /// Sign of a term that is a determinate non-finite infinity, i.e. a bare
    /// `oo`/`-oo` or a product of those with a non-zero *exact* coefficient.
    /// Symbolic products (`x*oo`) are deliberately left untouched.
    fn mul_infinity_sign(&self, id: ExprId) -> Option<i8> {
        if self.op(id) != Op::Mul {
            return None;
        }
        let ch = self.children_of(id);
        let kind = self.kind_of(id);
        let has_coeff = self.node(id).flags & NodeFlags::HAS_COEFF != 0;
        let mut sign: i8 = 1;
        let mut start = 0;
        if has_coeff {
            let c = self.coeff_of(ch[0])?;
            if self.coeff_is_zero(kind, c) {
                return None;
            }
            if self.coeff_is_negative(kind, c) {
                sign = -1;
            }
            start = 1;
        }
        let mut found = false;
        for &c in &ch[start..] {
            match self.const_id(c) {
                Some(ConstId::Infinity) => found = true,
                Some(ConstId::NegInfinity) => {
                    found = true;
                    sign = -sign;
                }
                _ => return None,
            }
        }
        if found {
            Some(sign)
        } else {
            None
        }
    }

    fn intern_expr_int(&self, kind: RegionKind, v: i128) -> ExprId {
        self.intern_int(kind, Coeff8::from_i128(v, self.big_for(kind)))
    }

    // ------------------------------------------------------------------
    // Canonical ordering
    // ------------------------------------------------------------------

    /// Deterministic total order: `(op, hash64, structural_cmp)`.
    pub fn cmp_canonical(&self, a: ExprId, b: ExprId) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        if a == b {
            return Ordering::Equal;
        }
        let na = self.node(a);
        let nb = self.node(b);
        match (na.op as u8).cmp(&(nb.op as u8)) {
            Ordering::Equal => {}
            o => return o,
        }
        match self.meta(a).hash64.cmp(&self.meta(b).hash64) {
            Ordering::Equal => {}
            o => return o,
        }
        self.structural_cmp(a, b)
    }

    /// Iterative lexicographic structural comparison (explicit stack).
    pub fn structural_cmp(&self, a: ExprId, b: ExprId) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        if a == b {
            return Ordering::Equal;
        }
        CMP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            stack.clear();
            stack.push((a, b));
            while let Some((x, y)) = stack.pop() {
                if x == y {
                    continue;
                }
                let nx = self.node(x);
                let ny = self.node(y);
                match (nx.op as u8).cmp(&(ny.op as u8)) {
                    Ordering::Equal => {}
                    o => return o,
                }
                match nx.flags.cmp(&ny.flags) {
                    Ordering::Equal => {}
                    o => return o,
                }
                match nx.op() {
                    Op::Zero => {}
                    Op::Int | Op::Rat => {
                        let cx = self.coeff_of(x).unwrap();
                        let cy = self.coeff_of(y).unwrap();
                        match self.coeff_cmp(cx, cy) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                    }
                    Op::Sym => {
                        let sx = SymbolId(nx.payload);
                        let sy = SymbolId(ny.payload);
                        match self.symbols.name(sx).cmp(self.symbols.name(sy)) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                        // Different ids with the same name cannot occur.
                        return Ordering::Equal;
                    }
                    Op::Fun => {
                        if is_custom_fun_flags(nx.flags) {
                            let sx = self.fun_custom_symbol(x).expect("custom function symbol");
                            let sy = self.fun_custom_symbol(y).expect("custom function symbol");
                            match self.symbols.name(sx).cmp(self.symbols.name(sy)) {
                                Ordering::Equal => {}
                                o => return o,
                            }
                        }
                    }
                    Op::Ext => {
                        let ex = self.ext_of(x).expect("extension node");
                        let ey = self.ext_of(y).expect("extension node");
                        // BigFloat leaves compare by value; their side-table
                        // indices are region-local storage details.
                        if ex.kind == ExtKind::BigFloat && ey.kind == ExtKind::BigFloat {
                            let bx = self.bigfloat_of(x);
                            let by = self.bigfloat_of(y);
                            return match (bx, by) {
                                (Some(a), Some(b)) => match a.cmp(b) {
                                    Ordering::Equal => a.prec.cmp(&b.prec),
                                    o => o,
                                },
                                (None, None) => Ordering::Equal,
                                (None, Some(_)) => Ordering::Less,
                                (Some(_), None) => Ordering::Greater,
                            };
                        }
                        match (ex.kind as u8).cmp(&(ey.kind as u8)) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                        match ex.sub.cmp(&ey.sub) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                        match ex.aux_lo.cmp(&ey.aux_lo) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                        match ex.aux_hi.cmp(&ey.aux_hi) {
                            Ordering::Equal => {}
                            o => return o,
                        }
                    }
                    Op::Add | Op::Mul | Op::Pow => {}
                }
                let cx = self.children_of(x);
                let cy = self.children_of(y);
                match cx.len().cmp(&cy.len()) {
                    Ordering::Equal => {}
                    o => return o,
                }
                for i in (0..cx.len()).rev() {
                    stack.push((cx[i], cy[i]));
                }
            }
            Ordering::Equal
        })
    }

    // ------------------------------------------------------------------
    // Term decomposition for Add
    // ------------------------------------------------------------------

    fn term_key(&self, kind: RegionKind, term: ExprId) -> TermKey {
        let n = self.node(term);
        match n.op() {
            Op::Zero | Op::Int | Op::Rat => TermKey {
                coeff: self.coeff_for(kind, self.coeff_of(term).unwrap()),
                hash: self.meta(term).hash64,
                body_op: 0,
                orig: term,
                body_id: term.0,
                body_start: 0,
                body_len: 1,
                is_const: true,
                is_mul_body: false,
            },
            Op::Mul => {
                let children = self.children_of(term);
                let has_coeff = (n.flags & NodeFlags::HAS_COEFF) != 0;
                let (coeff, start) = if has_coeff {
                    (
                        self.coeff_for(kind, self.coeff_of(children[0]).unwrap()),
                        1u32,
                    )
                } else {
                    (Coeff8::ONE, 0u32)
                };
                let body_len = (children.len() as u32) - start;
                let (body_op, hash) = if body_len == 1 {
                    let b = children[start as usize];
                    (self.node(b).op as u8, self.meta(b).hash64)
                } else {
                    (
                        Op::Mul as u8,
                        self.hash_body(
                            Op::Mul,
                            NodeFlags::COMMUTATIVE | NodeFlags::EXACT,
                            body_len as usize,
                            children[start as usize..]
                                .iter()
                                .map(|&c| self.meta(c).hash64),
                        ),
                    )
                };
                TermKey {
                    coeff,
                    hash,
                    body_op,
                    orig: term,
                    body_id: term.0,
                    body_start: start,
                    body_len,
                    is_const: false,
                    is_mul_body: true,
                }
            }
            _ => TermKey {
                coeff: Coeff8::ONE,
                hash: self.meta(term).hash64,
                body_op: n.op as u8,
                orig: term,
                body_id: term.0,
                body_start: 0,
                body_len: 1,
                is_const: false,
                is_mul_body: false,
            },
        }
    }

    #[inline]
    fn body_children(&self, k: &TermKey) -> &[ExprId] {
        let children = self.children_of(ExprId(k.body_id));
        &children[k.body_start as usize..]
    }

    /// Canonical id of the single factor when `body_len == 1`.
    #[inline]
    fn single_body_id(&self, k: &TermKey) -> ExprId {
        if k.is_mul_body {
            self.body_children(k)[0]
        } else {
            ExprId(k.body_id)
        }
    }

    /// Content equality that also unifies same-content nodes living in
    /// different regions (a Base node and its Scratch twin have different
    /// `ExprId`s but must fold as like terms).
    #[inline]
    fn body_content_eq(&self, a: ExprId, b: ExprId) -> bool {
        a == b
            || (self.meta(a).hash64 == self.meta(b).hash64
                && self.cmp_canonical(a, b) == std::cmp::Ordering::Equal)
    }

    fn bodies_equal(&self, a: &TermKey, b: &TermKey) -> bool {
        if a.is_const || b.is_const {
            return a.is_const && b.is_const;
        }
        if a.body_op != b.body_op || a.body_len != b.body_len || a.hash != b.hash {
            return false;
        }
        if a.body_len == 1 {
            return self.body_content_eq(self.single_body_id(a), self.single_body_id(b));
        }
        if a.body_op == Op::Mul as u8 {
            let ca = self.body_children(a);
            let cb = self.body_children(b);
            ca.len() == cb.len()
                && ca
                    .iter()
                    .zip(cb.iter())
                    .all(|(&x, &y)| self.body_content_eq(x, y))
        } else {
            self.body_content_eq(ExprId(a.body_id), ExprId(b.body_id))
        }
    }

    /// Factor at position `i` of a term's body. For a bare term the body is
    /// the single term id; for a `Mul` body it is the factor slice.
    #[inline]
    fn body_factor(&self, k: &TermKey, i: usize) -> ExprId {
        if k.is_mul_body {
            self.body_children(k)[i]
        } else {
            debug_assert_eq!(i, 0);
            ExprId(k.body_id)
        }
    }

    /// Lexicographic comparison of body factor slices. The same routine is
    /// used for `body_len == 1` and `body_len > 1`, so the induced order on
    /// term keys is transitive even when 32-bit hashes collide.
    fn cmp_bodies(&self, a: &TermKey, b: &TermKey) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        if a.is_const || b.is_const {
            return match (a.is_const, b.is_const) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => unreachable!(),
            };
        }
        let la = a.body_len as usize;
        let lb = b.body_len as usize;
        let n = la.min(lb);
        for i in 0..n {
            let x = self.body_factor(a, i);
            let y = self.body_factor(b, i);
            if x == y {
                continue;
            }
            match self.cmp_canonical(x, y) {
                Ordering::Equal => {}
                o => return o,
            }
        }
        la.cmp(&lb)
    }

    fn cmp_term_keys(&self, a: &TermKey, b: &TermKey) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match a.body_op.cmp(&b.body_op) {
            Ordering::Equal => {}
            o => return o,
        }
        match a.hash.cmp(&b.hash) {
            Ordering::Equal => {}
            o => return o,
        }
        match self.cmp_bodies(a, b) {
            Ordering::Equal => {}
            o => return o,
        }
        a.coeff.0.cmp(&b.coeff.0)
    }

    fn rebuild_term(&self, kind: RegionKind, k: &TermKey, coeff: Coeff8) -> ExprId {
        if k.is_const {
            return self.intern_int(kind, coeff);
        }
        if k.is_mul_body {
            let body: &[ExprId] = self.body_children(k);
            if body.len() == 1 && self.coeff_is_one(kind, coeff) {
                return body[0];
            }
            with_ids(|buf| {
                if !self.coeff_is_one(kind, coeff) {
                    let c = self.intern_int(kind, coeff);
                    buf.push(c);
                }
                buf.extend_from_slice(body);
                self.mul(kind, buf)
            })
        } else {
            let base = ExprId(k.body_id);
            if self.coeff_is_one(kind, coeff) {
                base
            } else {
                let c = self.intern_int(kind, coeff);
                self.mul(kind, &[c, base])
            }
        }
    }

    // ------------------------------------------------------------------
    // Flattening
    // ------------------------------------------------------------------

    fn flatten_into(&self, op: Op, args: &[ExprId], out: &mut IdBuf) {
        with_ids(|stack| {
            stack.clear();
            for &a in args.iter().rev() {
                stack.push(a);
            }
            while let Some(id) = stack.pop() {
                let n = self.node(id);
                if n.op() == op && n.flags & NodeFlags::COMMUTATIVE != 0 {
                    let children = self.children_of(id);
                    if out.len() + children.len() <= MAX_FLAT_ARITY {
                        for &c in children.iter().rev() {
                            stack.push(c);
                        }
                        continue;
                    }
                }
                out.push(id);
            }
        });
    }

    fn sort_terms(&self, keys: &mut SmallVec<[TermKey; 64]>) {
        if keys.len() < 16 {
            for i in 1..keys.len() {
                let mut j = i;
                while j > 0 && self.cmp_term_keys(&keys[j - 1], &keys[j]).is_gt() {
                    keys.swap(j - 1, j);
                    j -= 1;
                }
            }
        } else {
            sort_by_op_hash(
                keys,
                |k| (k.body_op, k.hash),
                |a, b| self.cmp_term_keys(a, b),
            );
        }
    }

    fn sort_ids_canonical(&self, ids: &mut IdBuf) {
        if ids.len() < 16 {
            for i in 1..ids.len() {
                let mut j = i;
                while j > 0 && self.cmp_canonical(ids[j - 1], ids[j]).is_gt() {
                    ids.swap(j - 1, j);
                    j -= 1;
                }
            }
        } else {
            let n = ids.len();
            with_sort_keys(|keyed| {
                keyed.reserve(n);
                for &id in ids.iter() {
                    keyed.push((self.op(id) as u8, self.meta(id).hash64, id));
                }
                keyed.zym_unstable_by_key(|&(op, hash, _)| (op, hash));
                let mut i = 0;
                while i < n {
                    let (op, hash) = (keyed[i].0, keyed[i].1);
                    let mut j = i + 1;
                    while j < n && keyed[j].0 == op && keyed[j].1 == hash {
                        j += 1;
                    }
                    if j - i > 1 {
                        keyed[i..j].zym_unstable_by(|a, b| self.cmp_canonical(a.2, b.2));
                    }
                    i = j;
                }
                for (slot, &(_, _, id)) in ids.iter_mut().zip(keyed.iter()) {
                    *slot = id;
                }
            });
        }
    }

    // ------------------------------------------------------------------
    // Public eager constructors
    // ------------------------------------------------------------------

    #[inline]
    fn kind_of(&self, id: ExprId) -> RegionKind {
        if id.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        }
    }

    /// Debug-time structural invariant check for the canonical constructors.
    ///
    /// Verifies, for `Add`/`Mul`/`Pow`:
    ///
    /// * strictly sorted children (`cmp_canonical` is a strict order here);
    /// * no nested `Add` inside `Add` and no nested `Mul` inside `Mul`;
    /// * no redundant `0`/`1` terms or factors (a `Mul` coefficient is never
    ///   `0` or `1`, and no other child of a `Mul` is a constant);
    /// * `Add` has at most one constant term and it sits at slot 0;
    /// * `Pow` has exactly two children, neither the constant `0` nor `1`, and
    ///   an integer exponent never wraps another `Pow` base.
    ///
    /// Cheap enough for debug builds and never compiled into release builds.
    pub fn is_canonical(&self, id: ExprId) -> bool {
        match self.op(id) {
            Op::Zero | Op::Int | Op::Rat | Op::Sym | Op::Fun | Op::Ext => true,
            Op::Add => {
                let ch = self.children_of(id);
                if ch.len() < 2 {
                    return false;
                }
                let mut consts = 0usize;
                for &c in ch {
                    if self.op(c) == Op::Zero || self.op(c) == Op::Add {
                        return false;
                    }
                    if self.is_const_node(c) {
                        consts += 1;
                    }
                }
                if consts > 1 || (consts == 1 && !self.is_const_node(ch[0])) {
                    return false;
                }
                if (self.node(id).flags & NodeFlags::HAS_COEFF != 0) != (consts == 1) {
                    return false;
                }
                ch.windows(2)
                    .all(|w| self.cmp_canonical(w[0], w[1]).is_lt())
            }
            Op::Mul => {
                let ch = self.children_of(id);
                if ch.len() < 2 {
                    return false;
                }
                if ch.iter().any(|&c| self.op(c) == Op::Mul) {
                    return false;
                }
                let has_coeff = self.node(id).flags & NodeFlags::HAS_COEFF != 0;
                let kind = self.kind_of(id);
                let coeff_len = if has_coeff {
                    let Some(c) = self.const_coeff(ch[0]) else {
                        return false;
                    };
                    if self.coeff_is_zero(kind, c) || self.coeff_is_one(kind, c) {
                        return false;
                    }
                    1
                } else {
                    0
                };
                if ch[coeff_len..]
                    .iter()
                    .any(|&c| self.const_coeff(c).is_some())
                {
                    return false;
                }
                ch.windows(2)
                    .all(|w| self.cmp_canonical(w[0], w[1]).is_lt())
            }
            Op::Pow => {
                let ch = self.children_of(id);
                if ch.len() != 2 {
                    return false;
                }
                let kind = self.kind_of(id);
                if let Some(c) = self.const_coeff(ch[1]) {
                    if self.coeff_is_zero(kind, c) || self.coeff_is_one(kind, c) {
                        return false;
                    }
                }
                if let Some(c) = self.const_coeff(ch[0]) {
                    // `1^x` is always folded. `0^x` folds for constant
                    // exponents (0, positive -> 0, negative -> NaN); only a
                    // symbolic exponent keeps a genuine `Pow(0, x)` node.
                    let symbolic_exp = self.const_coeff(ch[1]).is_none();
                    if self.coeff_is_one(kind, c) || (self.coeff_is_zero(kind, c) && !symbolic_exp)
                    {
                        return false;
                    }
                }
                // An integer outer exponent flattens `(x^a)^b` only when the
                // inner exponent is a constant as well; a nested Pow with a
                // symbolic inner exponent is a genuine canonical node.
                if self.op(ch[0]) == Op::Pow {
                    let inner_children = self.children_of(ch[0]);
                    if inner_children.len() != 2 {
                        return false;
                    }
                    let inner_const = self.const_coeff(inner_children[1]);
                    let outer_const = self.const_coeff(ch[1]);
                    if let (Some(outer), Some(_)) = (outer_const, inner_const) {
                        if self.coeff_is_integer(kind, outer) {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    /// Canonical `Add`. Flattens, sorts, folds constants and merges like terms.
    pub fn add(&self, kind: RegionKind, args: &[ExprId]) -> ExprId {
        let id = self.add_impl(kind, args);
        debug_assert!(self.is_canonical(id), "add produced a non-canonical node");
        id
    }

    fn add_impl(&self, kind: RegionKind, args: &[ExprId]) -> ExprId {
        if args.is_empty() {
            return ExprId::ZERO;
        }
        if self.has_float.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(folded) = self.fold_numeric(kind, NumericOp::Add, args) {
                return folded;
            }
        }
        // Common rewrite shape: one constant plus one canonical non-constant
        // term. Nothing flattens, nothing merges, and the constant is already
        // in canonical (first) position because Int/Rat sort before every
        // compound operator. This skips the term-key/sort/rebuild machinery.
        if args.len() == 2 {
            let a = args[0];
            let b = args[1];
            if self.const_coeff(a).is_some() && self.const_coeff(b).is_none() {
                if let Some(out) = self.add_const_term(kind, a, b) {
                    return out;
                }
            } else if self.const_coeff(b).is_some() && self.const_coeff(a).is_none() {
                if let Some(out) = self.add_const_term(kind, b, a) {
                    return out;
                }
            }
        }
        with_ids(|flat| {
            self.flatten_into(Op::Add, args, flat);
            // Non-finite constants are absorbing, not ordinary terms: `oo - oo`
            // is NaN (IEEE/SymPy semantics), `oo + x` stays `oo` for any finite
            // `x`, and NaN absorbs everything. Handling this before term
            // merging is essential because `-oo` is otherwise exactly the
            // like-term `(-1)*oo` and would incorrectly cancel to zero.
            if self
                .has_non_finite
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                let mut has_nan = false;
                let mut pos_inf = false;
                let mut neg_inf = false;
                let mut zoos = 0usize;
                for &id in flat.iter() {
                    match self.const_id(id) {
                        Some(ConstId::NaN) => has_nan = true,
                        Some(ConstId::Zoo) => zoos += 1,
                        Some(ConstId::Infinity) => pos_inf = true,
                        Some(ConstId::NegInfinity) => neg_inf = true,
                        _ => {
                            if let Some(sign) = self.mul_infinity_sign(id) {
                                if sign > 0 {
                                    pos_inf = true;
                                } else {
                                    neg_inf = true;
                                }
                            }
                        }
                    }
                }
                // `zoo + zoo`, `zoo + oo` and `oo - oo` are all undefined.
                if has_nan || (pos_inf && neg_inf) || (zoos > 0 && (pos_inf || neg_inf || zoos > 1))
                {
                    return self.const_in_region(kind, ConstId::NaN);
                }
                if zoos == 1 {
                    return self.const_in_region(kind, ConstId::Zoo);
                }
                if pos_inf {
                    return self.const_in_region(kind, ConstId::Infinity);
                }
                if neg_inf {
                    return self.const_in_region(kind, ConstId::NegInfinity);
                }
            }
            with_keys(|keys| {
                for &id in flat.iter() {
                    keys.push(self.term_key(kind, id));
                }
                self.sort_terms(keys);

                with_ids(|out| {
                    out.clear();
                    let mut const_sum: Option<Coeff8> = None;
                    let mut i = 0;
                    while i < keys.len() {
                        let mut j = i + 1;
                        while j < keys.len() && self.bodies_equal(&keys[i], &keys[j]) {
                            j += 1;
                        }
                        let mut sum = keys[i].coeff;
                        for k in (i + 1)..j {
                            sum = self.coeff_add(kind, sum, keys[k].coeff);
                        }
                        if keys[i].is_const {
                            const_sum = Some(match const_sum {
                                Some(prev) => self.coeff_add(kind, prev, sum),
                                None => sum,
                            });
                        } else if !self.coeff_is_zero(kind, sum) {
                            // No like terms merged (and the input term is
                            // already canonical), so rebuilding through
                            // `mul` would reproduce exactly this id.
                            if j == i + 1 && self.is_canonical(keys[i].orig) {
                                out.push(keys[i].orig);
                            } else {
                                out.push(self.rebuild_term(kind, &keys[i], sum));
                            }
                        }
                        i = j;
                    }
                    if let Some(c) = const_sum {
                        if !self.coeff_is_zero(kind, c) {
                            out.push(self.intern_int(kind, c));
                        }
                    }

                    if out.is_empty() {
                        return ExprId::ZERO;
                    }
                    if out.len() == 1 {
                        return out[0];
                    }
                    self.sort_ids_canonical(out);
                    let has_coeff = self.is_const_node(out[0]);
                    let mut flags = NodeFlags::COMMUTATIVE | NodeFlags::EXACT;
                    if has_coeff {
                        flags |= NodeFlags::HAS_COEFF;
                    }
                    self.intern_node(kind, Op::Add, flags, out)
                })
            })
        })
    }

    /// Direct canonical `const + term` construction for the two-operand case.
    /// Returns `None` when the general path is required (zero constant or an
    /// `Add` operand that must be flattened).
    #[inline]
    fn add_const_term(&self, kind: RegionKind, c: ExprId, term: ExprId) -> Option<ExprId> {
        let cc = self.coeff_of(c)?;
        if self.coeff_is_zero(kind, cc) {
            return Some(term);
        }
        if self.op(term) == Op::Add {
            return None;
        }
        // A non-finite term is absorbing (`zoo + 1 == zoo`, `oo + 1 == oo`),
        // so it must go through the general scanner instead of this fast path.
        if self
            .has_non_finite
            .load(std::sync::atomic::Ordering::Relaxed)
            && (matches!(
                self.const_id(term),
                Some(ConstId::Infinity | ConstId::NegInfinity | ConstId::NaN | ConstId::Zoo)
            ) || self.mul_infinity_sign(term).is_some())
        {
            return None;
        }
        let out = [c, term];
        Some(self.intern_node(
            kind,
            Op::Add,
            NodeFlags::COMMUTATIVE | NodeFlags::EXACT | NodeFlags::HAS_COEFF,
            &out,
        ))
    }

    /// Interns a `Mul` whose child list is already canonical and sorted.
    ///
    /// This is the fast path after removing one non-numeric factor from an
    /// existing canonical `Mul` (the `var` factor peeled from a monomial
    /// term): the remaining children are still flat, sorted, deduplicated and
    /// number-folded, so only the node metadata and hash need recomputing.
    /// The caller must only pass such a subset; a general mixture still needs
    /// [`Arena::mul`].
    pub fn mul_precano_in(&self, kind: RegionKind, sorted_factors: &[ExprId]) -> ExprId {
        debug_assert!(
            sorted_factors.len() >= 2,
            "a pre-canonical Mul needs at least two factors"
        );
        let mut flags = NodeFlags::COMMUTATIVE | NodeFlags::EXACT;
        if matches!(self.op(sorted_factors[0]), Op::Int | Op::Rat) {
            flags |= NodeFlags::HAS_COEFF;
        }
        self.intern_node(kind, Op::Mul, flags, sorted_factors)
    }

    /// Canonical `Mul`. Folds coefficients, merges equal bases by adding
    /// exponents, sorts factors deterministically.
    pub fn mul(&self, kind: RegionKind, args: &[ExprId]) -> ExprId {
        let id = self.mul_impl(kind, args);
        debug_assert!(self.is_canonical(id), "mul produced a non-canonical node");
        id
    }

    fn mul_impl(&self, kind: RegionKind, args: &[ExprId]) -> ExprId {
        if args.is_empty() {
            return ExprId::ONE;
        }
        if self.has_float.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(folded) = self.fold_numeric(kind, NumericOp::Mul, args) {
                return folded;
            }
        }
        with_ids(|flat| {
            self.flatten_into(Op::Mul, args, flat);
            // Classify non-numeric factors before folding the coefficient:
            // `0 * oo` is NaN (not 0), while `2 * oo` is a determinate
            // infinity. Symbolic factors keep the product unevaluated.
            let mut inf_sign: Option<i8> = None;
            let mut extra_nonconst = false;
            let mut has_zoo = false;
            if self
                .has_non_finite
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                for &id in flat.iter() {
                    if self.const_coeff(id).is_some() {
                        continue;
                    }
                    match self.const_id(id) {
                        Some(ConstId::NaN) => return self.const_in_region(kind, ConstId::NaN),
                        Some(ConstId::Zoo) => has_zoo = true,
                        Some(ConstId::Infinity) => {
                            inf_sign = Some(inf_sign.unwrap_or(1));
                        }
                        Some(ConstId::NegInfinity) => {
                            inf_sign = Some(-inf_sign.unwrap_or(1));
                        }
                        _ => extra_nonconst = true,
                    }
                }
            }
            let zero_is_nan = |arena: &Arena| -> ExprId {
                if inf_sign.is_some() || has_zoo {
                    arena.const_in_region(kind, ConstId::NaN)
                } else {
                    ExprId::ZERO
                }
            };
            let mut coeff = Coeff8::ONE;
            let mut has_non_const = false;
            for &id in flat.iter() {
                match self.const_coeff(id) {
                    Some(c) => {
                        coeff = self.coeff_mul(kind, coeff, c);
                        if self.coeff_is_zero(kind, coeff) {
                            return zero_is_nan(self);
                        }
                    }
                    None => has_non_const = true,
                }
            }
            if !has_non_const {
                return self.intern_int(kind, coeff);
            }
            if self.coeff_is_zero(kind, coeff) {
                return zero_is_nan(self);
            }
            if has_zoo && !extra_nonconst {
                // `zoo * finite_nonzero`, `zoo * oo`, `zoo * zoo` are all zoo.
                return self.const_in_region(kind, ConstId::Zoo);
            }
            if let Some(sign) = inf_sign {
                if !extra_nonconst {
                    let sign = if self.coeff_is_negative(kind, coeff) {
                        -sign
                    } else {
                        sign
                    };
                    return self.const_in_region(
                        kind,
                        if sign > 0 {
                            ConstId::Infinity
                        } else {
                            ConstId::NegInfinity
                        },
                    );
                }
            }

            // With symbolic factors present, still absorb the numeric
            // coefficient into a single infinity constant. Otherwise
            // `9*oo*pi` (one n-ary call) and `(9*oo)*pi` (left-to-right) would
            // produce different canonical forms and break round-tripping.
            let folded_infinity: Option<ExprId> = if extra_nonconst {
                if has_zoo {
                    Some(self.const_in_region(kind, ConstId::Zoo))
                } else {
                    inf_sign.map(|sign| {
                        let sign = if self.coeff_is_negative(kind, coeff) {
                            -sign
                        } else {
                            sign
                        };
                        self.const_in_region(
                            kind,
                            if sign > 0 {
                                ConstId::Infinity
                            } else {
                                ConstId::NegInfinity
                            },
                        )
                    })
                }
            } else {
                None
            };

            with_factors(|factors| {
                factors.clear();
                for &id in flat.iter() {
                    if self.const_coeff(id).is_some() {
                        continue;
                    }
                    if folded_infinity.is_some()
                        && matches!(
                            self.const_id(id),
                            Some(ConstId::Infinity | ConstId::NegInfinity | ConstId::Zoo)
                        )
                    {
                        continue;
                    }
                    factors.push(self.factor_key(kind, id));
                }
                self.sort_factors(factors);

                with_ids(|merged| {
                    // A merge can *splice* a product base into the factor list:
                    // `(x*y)^2 -> x^2*y^2` and `(x*y)^1 -> x*y` both push the
                    // children straight out. Those children arrive after the
                    // sort/merge pass, so one of them can duplicate (or sort
                    // before) a factor that was already emitted -- the C12d
                    // `mul produced a non-canonical node`, and the milder
                    // `x * (x*y)^2 -> x*x^2*y^2` that merely fails to merge.
                    // Iterate the whole merge until a pass splices nothing;
                    // each pass strictly reduces the product nesting, so this
                    // terminates (and it is all thread-local scratch, so the
                    // hot path still performs zero heap allocations).
                    let mut spliced = true;
                    let mut passes = 0u32;
                    while spliced {
                        spliced = false;
                        merged.clear();
                        let mut i = 0;
                        while i < factors.len() {
                            let base = factors[i].base;
                            let mut sum: i128 = match factors[i].exp {
                                ExpKind::One => 1,
                                ExpKind::Int(v) => v,
                            };
                            let mut j = i + 1;
                            while j < factors.len() && self.body_content_eq(factors[j].base, base) {
                                match factors[j].exp {
                                    ExpKind::One => sum += 1,
                                    ExpKind::Int(v) => sum += v,
                                }
                                j += 1;
                            }
                            if sum == 1 {
                                // Factor bases were filtered to exclude numeric
                                // constants. A non-atomic base (e.g. `(L1*L2)^(1/2)
                                // * (L1*L2)^(1/2)`) must be flattened: pushing the
                                // nested `Mul` directly would leave a non-canonical
                                // factor list.
                                if self.op(base) == Op::Mul {
                                    merged.extend_from_slice(self.children_of(base));
                                    spliced = true;
                                } else {
                                    merged.push(base);
                                }
                            } else if sum != 0 {
                                let e = self.intern_expr_int(kind, sum);
                                let factor = self.pow(kind, base, e);
                                // Merging powers can produce a constant
                                // (I*I -> -1, x*x^-1 -> 1). Fold it into the
                                // numeric coefficient instead of emitting a Mul
                                // with two constant children.
                                if let Some(c) = self.const_coeff(factor) {
                                    coeff = self.coeff_mul(kind, coeff, c);
                                    if self.coeff_is_zero(kind, coeff) {
                                        return ExprId::ZERO;
                                    }
                                } else if self.op(factor) == Op::Mul {
                                    // `(x^a)^b` can collapse to a non-atomic base;
                                    // splice its factors (folding any coefficient)
                                    // so the product stays flat and canonical.
                                    spliced = true;
                                    for &child in self.children_of(factor) {
                                        if let Some(c) = self.const_coeff(child) {
                                            coeff = self.coeff_mul(kind, coeff, c);
                                            if self.coeff_is_zero(kind, coeff) {
                                                return ExprId::ZERO;
                                            }
                                        } else {
                                            merged.push(child);
                                        }
                                    }
                                } else {
                                    // `pow` can *re-key* the factor: `(x^a)^b`
                                    // collapses onto a new base (`(sqrt(xy))^2`
                                    // -> `xy`), and that new base may already have
                                    // been merged from an earlier group. Flag it so
                                    // the pass runs again and the two collide
                                    // properly instead of both being emitted.
                                    if self.factor_key(kind, factor).base != base {
                                        spliced = true;
                                    }
                                    merged.push(factor);
                                }
                            }
                            i = j;
                        }
                        if spliced {
                            passes += 1;
                            debug_assert!(passes <= 8, "mul merge did not converge");
                            factors.clear();
                            for &id in merged.iter() {
                                factors.push(self.factor_key(kind, id));
                            }
                            self.sort_factors(factors);
                        }
                    }
                    if let Some(infinity) = folded_infinity {
                        if merged.is_empty() {
                            return infinity;
                        }
                        let mut children: IdBuf = IdBuf::new();
                        children.push(infinity);
                        children.extend_from_slice(merged);
                        self.sort_ids_canonical(&mut children);
                        return self.intern_node(
                            kind,
                            Op::Mul,
                            NodeFlags::COMMUTATIVE | NodeFlags::EXACT,
                            &children,
                        );
                    }
                    if merged.is_empty() {
                        return self.intern_int(kind, coeff);
                    }
                    if merged.len() == 1 && self.coeff_is_one(kind, coeff) {
                        return merged[0];
                    }
                    self.sort_ids_canonical(merged);
                    let mut flags = NodeFlags::COMMUTATIVE | NodeFlags::EXACT;
                    if !self.coeff_is_one(kind, coeff) {
                        flags |= NodeFlags::HAS_COEFF;
                        let c = self.intern_int(kind, coeff);
                        with_ids(|with_coeff| {
                            with_coeff.clear();
                            with_coeff.push(c);
                            with_coeff.extend_from_slice(merged);
                            self.intern_node(kind, Op::Mul, flags, with_coeff)
                        })
                    } else {
                        self.intern_node(kind, Op::Mul, flags, merged)
                    }
                })
            })
        })
    }

    fn factor_key(&self, kind: RegionKind, id: ExprId) -> FactorKey {
        let n = self.node(id);
        if n.op() == Op::Pow {
            let children = self.children_of(id);
            let base = children[0];
            if let Some(c) = self.coeff_of(children[1]) {
                if let Some(v) = self.coeff_to_i64(kind, c) {
                    if v != 0 {
                        return FactorKey {
                            base,
                            exp: ExpKind::Int(v as i128),
                            orig: id,
                        };
                    }
                }
            }
            // Symbolic or non-integer exponent: treat the whole Pow as opaque.
            FactorKey {
                base: id,
                exp: ExpKind::One,
                orig: id,
            }
        } else {
            FactorKey {
                base: id,
                exp: ExpKind::One,
                orig: id,
            }
        }
    }

    fn sort_factors(&self, factors: &mut SmallVec<[FactorKey; 64]>) {
        let cmp = |a: &FactorKey, b: &FactorKey| -> std::cmp::Ordering {
            if a.base == b.base {
                return if a.orig == b.orig {
                    std::cmp::Ordering::Equal
                } else {
                    self.cmp_canonical(a.orig, b.orig)
                };
            }
            self.cmp_canonical(a.base, b.base)
        };
        if factors.len() < 16 {
            for i in 1..factors.len() {
                let mut j = i;
                while j > 0 && cmp(&factors[j - 1], &factors[j]).is_gt() {
                    factors.swap(j - 1, j);
                    j -= 1;
                }
            }
        } else {
            factors.zym_unstable_by(cmp);
        }
    }

    /// Canonical circuit-parallel constructor.
    ///
    /// `parallel(z_1, ..., z_k)` denotes `1 / (1/z_1 + ... + 1/z_k)`.
    ///
    /// Normalization rules:
    ///
    /// * nested `Parallel` children are flattened (`(a || b) || c == a || b || c`);
    /// * `NaN` absorbs, the open circuits `oo`/`-oo` are the identity
    ///   (`a || oo == a`), an empty branch list is `oo`, and a short circuit
    ///   (`0`) absorbs every finite branch;
    /// * branches are sorted with [`Arena::cmp_canonical`], so the node is
    ///   independent of interning order;
    /// * branches that share the same symbolic body and have exact numeric
    ///   coefficients are folded by the harmonic sum
    ///   `(1/c_1 + ... + 1/c_k)^-1` (`R || R -> R/2`, `6 || 3 -> 2`); a zero
    ///   reciprocal sum (`R || -R`) is left unmerged.
    pub fn parallel(&self, kind: RegionKind, args: &[ExprId]) -> ExprId {
        with_ids(|stack| {
            stack.clear();
            stack.extend(args.iter().rev().copied());
            let mut has_nan = false;
            let mut has_zero = false;
            with_ids(|flat| {
                flat.clear();
                while let Some(id) = stack.pop() {
                    if let Some(ext) = self.ext_of(id) {
                        if ext.kind == ExtKind::Parallel && ext.aux_u64() == 0 {
                            for &c in self.children_of(id).iter().rev() {
                                stack.push(c);
                            }
                            continue;
                        }
                    }
                    let cid = self.const_id(id);
                    if cid == Some(ConstId::NaN) {
                        has_nan = true;
                    }
                    if self.op(id) == Op::Zero {
                        has_zero = true;
                    }
                    if matches!(cid, Some(ConstId::Infinity) | Some(ConstId::NegInfinity)) {
                        continue;
                    }
                    flat.push(id);
                }
                if has_nan {
                    return self.const_in_region(kind, ConstId::NaN);
                }
                if flat.is_empty() {
                    return self.const_in_region(kind, ConstId::Infinity);
                }
                if has_zero {
                    return ExprId::ZERO;
                }
                if flat.len() == 1 {
                    return flat[0];
                }
                flat.zym_unstable_by(|&a, &b| self.cmp_canonical(a, b));

                with_ids(|out| {
                    out.clear();
                    let mut i = 0;
                    while i < flat.len() {
                        if flat[i] == ExprId::ZERO {
                            i += 1;
                            continue;
                        }
                        let (ci, body_i) = self.branch_parts(flat[i]);
                        // Two scans: the first decides whether the harmonic
                        // sum is well defined; only then are the consumed
                        // duplicates tombstoned. A zero sum (`R || -R`) keeps
                        // every branch.
                        let mut sum = match self.coeff_recip(kind, ci) {
                            Some(r) => r,
                            None => Coeff8::ZERO,
                        };
                        for &other in flat.iter().skip(i + 1) {
                            if other == ExprId::ZERO {
                                continue;
                            }
                            let (cj, body_j) = self.branch_parts(other);
                            if let Some(r) = self.coeff_recip(kind, cj) {
                                if self.same_body(&body_i, &body_j) {
                                    sum = self.coeff_add(kind, sum, r);
                                }
                            }
                        }
                        if self.coeff_is_zero(kind, sum) {
                            out.push(flat[i]);
                            i += 1;
                            continue;
                        }
                        let merged = self.coeff_recip(kind, sum).unwrap_or(Coeff8::ONE);
                        for j in (i + 1)..flat.len() {
                            if flat[j] == ExprId::ZERO {
                                continue;
                            }
                            let (_, body_j) = self.branch_parts(flat[j]);
                            if self.same_body(&body_i, &body_j) {
                                flat[j] = ExprId::ZERO;
                            }
                        }
                        out.push(self.rebuild_branch(kind, body_i, merged));
                        i += 1;
                    }
                    out.zym_unstable_by(|&a, &b| self.cmp_canonical(a, b));
                    if out.len() == 1 {
                        return out[0];
                    }
                    self.intern_ext(kind, ExtNode::new(ExtKind::Parallel, 0, 0, 0), out)
                })
            })
        })
    }

    /// Convenience wrapper interning into the base region.
    #[inline]
    pub fn parallel_base(&self, args: &[ExprId]) -> ExprId {
        self.parallel(RegionKind::Base, args)
    }

    /// Splits a parallel branch into `(numeric coefficient, symbolic body)`.
    fn branch_parts(&self, id: ExprId) -> (Coeff8, ParaBody<'_>) {
        let node = self.node(id);
        if let Some(c) = self.coeff_of(id) {
            return (c, ParaBody::None);
        }
        if node.op() == Op::Mul {
            let children = self.children_of(id);
            if node.flags & NodeFlags::HAS_COEFF != 0 && !children.is_empty() {
                let coeff = self.coeff_of(children[0]).unwrap_or(Coeff8::ONE);
                return match &children[1..] {
                    [only] => (coeff, ParaBody::One(*only)),
                    rest => (coeff, ParaBody::Slice(rest)),
                };
            }
            return match children {
                [only] => (Coeff8::ONE, ParaBody::One(*only)),
                rest => (Coeff8::ONE, ParaBody::Slice(rest)),
            };
        }
        (Coeff8::ONE, ParaBody::One(id))
    }

    #[inline]
    fn coeff_recip(&self, kind: RegionKind, c: Coeff8) -> Option<Coeff8> {
        if self.coeff_is_zero(kind, c) {
            return None;
        }
        self.coeff_div(kind, Coeff8::ONE, c)
    }

    /// Structural body equality (`R` equals the body of `2*R`).
    fn same_body(&self, a: &ParaBody<'_>, b: &ParaBody<'_>) -> bool {
        if a.len() != b.len() {
            return false;
        }
        for i in 0..a.len() {
            let (Some(x), Some(y)) = (a.id_at(i), b.id_at(i)) else {
                return false;
            };
            if x != y && self.meta(x).hash64 != self.meta(y).hash64 {
                return false;
            }
            if x != y && !self.structural_cmp(x, y).is_eq() {
                return false;
            }
        }
        true
    }

    /// Rebuilds `coeff * body` through the canonical constructors.
    fn rebuild_branch(&self, kind: RegionKind, body: ParaBody<'_>, coeff: Coeff8) -> ExprId {
        let is_one = self.coeff_is_one(kind, coeff);
        match body {
            ParaBody::None => self.intern_int(kind, coeff),
            ParaBody::One(id) => {
                if is_one {
                    id
                } else {
                    let c = self.intern_int(kind, coeff);
                    self.mul(kind, &[c, id])
                }
            }
            ParaBody::Slice(ids) => {
                if is_one {
                    self.mul(kind, ids)
                } else {
                    with_ids(|buf| {
                        buf.clear();
                        buf.push(self.intern_int(kind, coeff));
                        buf.extend_from_slice(ids);
                        self.mul(kind, buf)
                    })
                }
            }
        }
    }

    /// Canonical `Pow`: folds `x^0`, `x^1`, `0^n`, `1^x`, `(x^a)^b`.
    pub fn pow(&self, kind: RegionKind, base: ExprId, exp: ExprId) -> ExprId {
        let id = self.pow_impl(kind, base, exp);
        debug_assert!(self.is_canonical(id), "pow produced a non-canonical node");
        id
    }

    fn pow_impl(&self, kind: RegionKind, base: ExprId, exp: ExprId) -> ExprId {
        let mut base = base;
        let mut exp = exp;

        // High-precision bases: exact integer powers stay at the base's
        // precision instead of degrading to binary64.
        if let Some(bf) = self.bigfloat_of(base) {
            if let Some(ec) = self.const_coeff(exp) {
                if let Some(e) = self.coeff_to_i64(kind, ec) {
                    if e == 0 {
                        return ExprId::ONE;
                    }
                    if e == 1 {
                        return base;
                    }
                    return self.bigfloat(kind, bf.powi(e, bf.prec));
                }
            }
        }

        // 1^x = 1 for every exponent, including symbolic ones, except the
        // non-finite constants where IEEE/SymPy semantics give NaN
        // (`1^nan`, `1^oo`, `1^-oo`).
        if let Some(bc) = self.const_coeff(base) {
            if self.coeff_is_one(kind, bc) {
                return match self.const_id(exp) {
                    Some(ConstId::NaN | ConstId::Infinity | ConstId::NegInfinity) => {
                        self.const_in_region(kind, ConstId::NaN)
                    }
                    _ => ExprId::ONE,
                };
            }
        }

        // `sqrt(x)^(2k) = x^k` for every integer k (including negative k).
        // Without this, cross-multiplication in `cancel` turns a denominator
        // `sqrt(3)^2` into `sqrt(3)^24` instead of the constant 3.
        if self.op(base) == Op::Fun && self.fun_kind(base) == Some(FunKind::Sqrt) {
            if let Some(ec) = self.const_coeff(exp) {
                if let Some(e) = self.coeff_to_i64(self.kind_of(exp), ec) {
                    if e != 0 && e % 2 == 0 {
                        let args = self.children_of(base);
                        if args.len() == 1 {
                            let half = self.int(kind, e / 2);
                            return self.pow_impl(kind, args[0], half);
                        }
                    }
                }
            }
        }

        // SymPy distributes an integer power over a product: `(2*x)**-1` is
        // `(1/2)*x**-1` (so dividing by `2*x` cancels a matching factor), and
        // `(2*I*pi)**2` folds to `-4*pi**2` (so a denominator can be detected
        // as zero). Keeping the power nested leaves both unsimplified.
        if self.node(base).op() == Op::Mul
            && self.node(base).flags & NodeFlags::HAS_COEFF != 0
            && self.meta(base).feat_mask & crate::node::FeatFlags::HAS_SYM == 0
        {
            if let Some(ec) = self.const_coeff(exp) {
                if self.coeff_to_i64(self.kind_of(exp), ec).is_some() {
                    let factors: Vec<ExprId> = self.children_of(base).to_vec();
                    let parts: Vec<ExprId> = factors
                        .into_iter()
                        .map(|factor| self.pow_impl(kind, factor, exp))
                        .collect();
                    return self.mul(kind, &parts);
                }
            }
        }

        // The reciprocal of a product with an exact rational coefficient
        // extracts that factor: `(c*r).^-1 -> (1/c) * r^-1`. This is the
        // negative-power analogue of the distribution above for *symbolic*
        // products, and it is what makes `16/(3*(x - 2))` and `apart`'s
        // `(16/3)/(x - 2)` hash-cons to the same node. Only `-1` is
        // distributed; expanding `(2*x)^10000` would blow up both the arena
        // and the printed form. A symbolic product without a leading
        // coefficient (`(x*y)^-1`) stays nested.
        if self.node(base).op() == Op::Mul && self.node(base).flags & NodeFlags::HAS_COEFF != 0 {
            if let Some(ec) = self.const_coeff(exp) {
                if self.coeff_to_i64(self.kind_of(exp), ec) == Some(-1) {
                    let children = self.children_of(base);
                    if let Some(&first) = children.first() {
                        if matches!(self.node(first).op(), Op::Int | Op::Rat) {
                            if let Some(c) = self.coeff_of(first) {
                                if !self.coeff_is_zero(kind, c) && !self.coeff_is_one(kind, c) {
                                    if let Some(inv_c) = self.coeff_div(kind, Coeff8::ONE, c) {
                                        let rest = match &children[1..] {
                                            [only] => *only,
                                            tail => self.mul(kind, tail),
                                        };
                                        let inv = self.intern_int(kind, inv_c);
                                        let minus_one = self.intern_expr_int(kind, -1);
                                        let recip = self.pow(kind, rest, minus_one);
                                        return self.mul(kind, &[inv, recip]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        loop {
            let Some(ec) = self.const_coeff(exp) else {
                break;
            };
            if self.coeff_is_zero(kind, ec) {
                return ExprId::ONE;
            }
            if self.coeff_is_one(kind, ec) {
                return base;
            }
            // Extended-real powers: `oo^k = oo` (k > 0), `oo^k = 0` (k < 0),
            // `(-oo)^(2m) = oo`, `(-oo)^(2m+1) = -oo`. A non-integer exponent
            // of `-oo` is genuinely complex, so it stays symbolic.
            match self.const_id(base) {
                Some(ConstId::Zoo) => {
                    if self.coeff_is_positive(kind, ec) {
                        return base;
                    }
                    if self.coeff_is_negative(kind, ec) {
                        return ExprId::ZERO;
                    }
                }
                Some(ConstId::Infinity) => {
                    if self.coeff_is_positive(kind, ec) {
                        return base;
                    }
                    if self.coeff_is_negative(kind, ec) {
                        return ExprId::ZERO;
                    }
                }
                Some(ConstId::NegInfinity) => {
                    if self.coeff_is_negative(kind, ec) {
                        return ExprId::ZERO;
                    }
                    if self.coeff_is_positive(kind, ec) {
                        if let Some(k) = self.coeff_to_i64(kind, ec) {
                            return if k.rem_euclid(2) == 0 {
                                self.const_in_region(kind, ConstId::Infinity)
                            } else {
                                self.const_in_region(kind, ConstId::NegInfinity)
                            };
                        }
                        break;
                    }
                }
                _ => {}
            }
            // Exact powers of the imaginary unit: I^(4k+r) -> I^r, with
            // Euclidean reduction so negative exponents fold correctly
            // (I^-1 = -I).
            if self.const_id(base) == Some(ConstId::I) {
                if let Some(k) = self.coeff_to_i64(kind, ec) {
                    return match k.rem_euclid(4) {
                        0 => ExprId::ONE,
                        1 => base,
                        2 => self.intern_expr_int(kind, -1),
                        _ => self.neg(kind, base),
                    };
                }
            }
            let bn = self.node(base);
            if bn.op() == Op::Zero {
                if self.coeff_is_positive(kind, ec) {
                    return ExprId::ZERO;
                }
                if self.coeff_is_negative(kind, ec) {
                    // `0^-k` is undefined (division by zero). Returning a
                    // canonical `NaN` keeps `is_canonical`, `to_infix` and
                    // `parse` consistent instead of emitting an unparseable
                    // non-canonical `Pow(0, -k)`.
                    return self.const_in_region(kind, ConstId::NaN);
                }
                break;
            }
            // (x^a)^b -> x^(a*b) when b is an integer.
            if bn.op() == Op::Pow && self.coeff_is_integer(kind, ec) {
                let children = self.children_of(base);
                if let Some(inner) = self.const_coeff(children[1]) {
                    let prod = self.coeff_mul(kind, inner, ec);
                    base = children[0];
                    exp = self.intern_int(kind, prod);
                    continue;
                }
            }
            break;
        }

        // Exact numeric powers (`3^2`, `2^-1`, `(2/3)^-2`) are values, not
        // expression trees: fold them so substitution and construction agree
        // with ordinary arithmetic.
        if let Some(out) = self.fold_exact_pow(kind, base, exp) {
            return out;
        }

        let small_int_exp = {
            match self.const_coeff(exp) {
                Some(c) => self.coeff_to_i64(kind, c).is_some(),
                None => false,
            }
        };
        let mut flags = NodeFlags::EXACT;
        if self.node(base).op() == Op::Sym && small_int_exp {
            flags |= NodeFlags::SMALL_INT_EXP;
        }
        self.intern_node(kind, Op::Pow, flags, &[base, exp])
    }

    /// Canonical function application. Accepts either a built-in [`FunKind`]
    /// or a custom function symbol via [`FunctionId`].
    pub fn fun<F: Into<FunctionId>>(&self, kind: RegionKind, f: F, args: &[ExprId]) -> ExprId {
        match f.into() {
            FunctionId::Builtin(builtin) => {
                if let Some(out) = self.fold_builtin_fun(kind, builtin, args) {
                    return out;
                }
                self.intern_fun(kind, builtin, args)
            }
            FunctionId::Custom(sym) => self.intern_custom_fun(kind, sym, args),
        }
    }

    /// Canonical user-defined function application. `func` is the symbol naming
    /// the function; the number of distinct functions is unbounded.
    pub fn fun_custom(&self, kind: RegionKind, func: SymbolId, args: &[ExprId]) -> ExprId {
        self.intern_custom_fun(kind, func, args)
    }

    /// Negation, represented as `-1 * x`.
    ///
    /// The fast paths build the already-canonical `Mul` directly: a constant
    /// is negated in place, an existing coefficient is flipped, and otherwise
    /// `-1` is prepended to an already sorted factor list.
    pub fn neg(&self, kind: RegionKind, x: ExprId) -> ExprId {
        let n = self.node(x);
        match n.op() {
            Op::Zero => ExprId::ZERO,
            Op::Int | Op::Rat => {
                let c = self.coeff_of(x).expect("constant coefficient");
                self.intern_int(kind, self.coeff_neg(kind, c))
            }
            Op::Mul => {
                let children = self.children_of(x);
                let mut buf: SmallVec<[ExprId; 8]> = SmallVec::with_capacity(children.len() + 1);
                if n.flags & NodeFlags::HAS_COEFF != 0 {
                    let c = self.coeff_of(children[0]).expect("coefficient");
                    let nc = self.coeff_neg(kind, c);
                    if self.coeff_is_one(kind, nc) {
                        if children.len() == 2 {
                            return children[1];
                        }
                        return self.intern_node(
                            kind,
                            Op::Mul,
                            NodeFlags::COMMUTATIVE | NodeFlags::EXACT,
                            &children[1..],
                        );
                    }
                    buf.push(self.intern_int(kind, nc));
                    buf.extend_from_slice(&children[1..]);
                } else {
                    buf.push(self.intern_expr_int(kind, -1));
                    buf.extend_from_slice(children);
                }
                self.intern_node(
                    kind,
                    Op::Mul,
                    NodeFlags::COMMUTATIVE | NodeFlags::EXACT | NodeFlags::HAS_COEFF,
                    &buf,
                )
            }
            Op::Ext => {
                if let Some(bf) = self.bigfloat_of(x) {
                    return self.bigfloat(kind, bf.neg());
                }
                if let Some(v) = self.float_value(x) {
                    return self.float(kind, -v);
                }
                // `-oo` is the distinct extended-real value, not `(-1)*oo`;
                // keeping it as a constant makes `oo - oo -> nan` decidable
                // without pretending infinities are invertible terms.
                match self.const_id(x) {
                    Some(ConstId::Infinity) => {
                        return self.const_in_region(kind, ConstId::NegInfinity);
                    }
                    Some(ConstId::NegInfinity) => {
                        return self.const_in_region(kind, ConstId::Infinity);
                    }
                    Some(ConstId::NaN) => return self.const_in_region(kind, ConstId::NaN),
                    Some(ConstId::Zoo) => return self.const_in_region(kind, ConstId::Zoo),
                    _ => {}
                }
                let minus_one = self.intern_expr_int(kind, -1);
                self.intern_node(
                    kind,
                    Op::Mul,
                    NodeFlags::COMMUTATIVE | NodeFlags::EXACT | NodeFlags::HAS_COEFF,
                    &[minus_one, x],
                )
            }
            _ => {
                let minus_one = self.intern_expr_int(kind, -1);
                self.intern_node(
                    kind,
                    Op::Mul,
                    NodeFlags::COMMUTATIVE | NodeFlags::EXACT | NodeFlags::HAS_COEFF,
                    &[minus_one, x],
                )
            }
        }
    }

    pub fn sub(&self, kind: RegionKind, a: ExprId, b: ExprId) -> ExprId {
        let neg_b = self.neg(kind, b);
        self.add(kind, &[a, neg_b])
    }

    /// Convenience: builds `Int`/`Rat` from an `i64`.
    pub fn int(&self, kind: RegionKind, v: i64) -> ExprId {
        self.intern_expr_int(kind, v as i128)
    }

    /// Convenience: builds a small rational `num/den`.
    pub fn rat(&self, kind: RegionKind, num: i64, den: i64) -> ExprId {
        let c = Coeff8::from_rat_i128(num as i128, den as i128, self.big_for(kind))
            .expect("non-zero denominator");
        self.intern_int(kind, c)
    }

    // ------------------------------------------------------------------
    // Constants, complex and float leaves
    // ------------------------------------------------------------------

    /// Mathematical constant leaf in `region`.
    pub fn const_in_region(&self, region: RegionKind, id: ConstId) -> ExprId {
        if matches!(
            id,
            ConstId::Infinity | ConstId::NegInfinity | ConstId::NaN | ConstId::Zoo
        ) {
            // Non-finite constants participate in numeric folding like Float
            // leaves (`oo + 1`, `0 * oo = nan`). The second flag gates the
            // infinity scan in `Add`/`Mul`, so arenas without infinities pay
            // only one relaxed load.
            self.has_float
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.has_non_finite
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.intern_ext(region, ExtNode::new(ExtKind::Const, id as u16, 0, 0), &[])
    }

    pub fn pi(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::Pi)
    }

    pub fn euler_e(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::E)
    }

    pub fn imag_i(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::I)
    }

    pub fn infinity(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::Infinity)
    }

    pub fn neg_infinity(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::NegInfinity)
    }

    pub fn nan(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::NaN)
    }

    pub fn euler_gamma(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::EulerGamma)
    }

    pub fn catalan(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::Catalan)
    }

    pub fn golden_ratio(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::GoldenRatio)
    }

    /// `zoo`: complex infinity (`1/0` in the projective sense).
    pub fn zoo(&self) -> ExprId {
        self.const_in_region(RegionKind::Base, ConstId::Zoo)
    }

    /// Canonical `f64` leaf. `-0.0` normalizes to `0.0`, every NaN payload to
    /// `ConstId::NaN`, and infinities to the corresponding constant.
    pub fn float(&self, kind: RegionKind, val: f64) -> ExprId {
        if val.is_nan() {
            return self.const_in_region(kind, ConstId::NaN);
        }
        if val == f64::INFINITY {
            return self.const_in_region(kind, ConstId::Infinity);
        }
        if val == f64::NEG_INFINITY {
            return self.const_in_region(kind, ConstId::NegInfinity);
        }
        let val = if val == 0.0 { 0.0 } else { val };
        let bits = val.to_bits();
        self.intern_ext(kind, ExtNode::with_aux_u64(ExtKind::Float, 0, bits), &[])
    }

    /// Value of a canonical `Float` leaf.
    pub fn float_value(&self, id: ExprId) -> Option<f64> {
        let ext = self.ext_of(id)?;
        match ext.kind {
            ExtKind::Float => Some(f64::from_bits(ext.aux_u64())),
            // High-precision leaves expose their correctly rounded binary64
            // value so existing `f64` consumers (JIT, numeric rules) keep
            // working without knowing about the side table.
            ExtKind::BigFloat => self.bigfloat_of(id).map(|bf| bf.to_f64()),
            _ => None,
        }
    }

    /// Exact Gaussian/rational complex constructor.
    ///
    /// The canonical representation is the ordinary `re + im*I` expression, so
    /// `arena.complex(1, 2)` and the literal `1 + 2*I` intern to the same
    /// `ExprId` by construction. A zero imaginary part demotes to a real
    /// `Int`/`Rat` leaf.
    pub fn complex(&self, kind: RegionKind, re: Coeff8, im: Coeff8) -> ExprId {
        if self.coeff_is_zero(kind, im) {
            return self.intern_int(kind, re);
        }
        let re = self.intern_int(kind, re);
        let im = self.intern_int(kind, im);
        self.complex_from_parts(kind, re, im)
    }

    /// Builds the canonical `re + im*I` form from already-interned parts.
    pub fn complex_from_parts(&self, kind: RegionKind, re: ExprId, im: ExprId) -> ExprId {
        let i = self.const_in_region(kind, ConstId::I);
        let im_i = self.mul(kind, &[im, i]);
        self.add(kind, &[re, im_i])
    }

    // ------------------------------------------------------------------
    // RootOf
    // ------------------------------------------------------------------

    /// Canonical `RootOf(poly, var, index)` node.
    ///
    /// The modern encoding stores the children as `[poly, var]` and puts the
    /// (deterministic, `canonical_root_order`) root index in the extension
    /// node's 64-bit auxiliary field. `sub == 1` marks this layout, leaving
    /// the legacy two-child `[poly, index]` encoding from older `zym-poly`
    /// callers readable through [`Arena::root_of_parts`].
    pub fn root_of(&self, kind: RegionKind, poly: ExprId, var: ExprId, index: usize) -> ExprId {
        self.intern_ext(
            kind,
            ExtNode::with_aux_u64(ExtKind::RootOf, 1, index as u64),
            &[poly, var],
        )
    }

    /// Decodes a `RootOf` node into `(poly, var, index)`.
    ///
    /// Accepts the modern `[poly, var]` + `aux` layout, the legacy
    /// `[poly, index]` layout (with the variable inferred when the
    /// polynomial has exactly one free symbol) and an explicit three-child
    /// `[poly, var, index]` form.
    pub fn root_of_parts(&self, id: ExprId) -> Option<(ExprId, ExprId, usize)> {
        let ext = self.ext_of(id)?;
        if ext.kind != ExtKind::RootOf {
            return None;
        }
        let children = self.children_of(id);
        if ext.sub == 1 && children.len() == 2 {
            return Some((children[0], children[1], ext.aux_u64() as usize));
        }
        if children.len() == 3 {
            let index = self.integer_index(children[2])?;
            return Some((children[0], children[1], index));
        }
        if children.len() == 2 {
            let index = self.integer_index(children[1])?;
            let var = self.unique_symbol_expr(children[0])?;
            return Some((children[0], var, index));
        }
        None
    }

    /// Non-negative integer leaf value as `usize`.
    pub(crate) fn integer_index(&self, id: ExprId) -> Option<usize> {
        let coeff = self.coeff_of(id)?;
        let kind = if id.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        let value = self.coeff_to_i64(kind, coeff)?;
        usize::try_from(value).ok()
    }

    /// The unique free symbol of `expr` re-interned as a symbol node.
    ///
    /// Returns `None` when the subtree contains zero or two-or-more distinct
    /// symbols. Used only by the legacy `RootOf` decoder.
    fn unique_symbol_expr(&self, expr: ExprId) -> Option<ExprId> {
        let mut seen: hashbrown::hash_set::HashSet<ExprId> = hashbrown::hash_set::HashSet::new();
        let mut stack = vec![expr];
        let mut found: Option<SymbolId> = None;
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let node = self.node(cur);
            if node.op() == Op::Sym {
                let sym = SymbolId(node.payload);
                match found {
                    None => found = Some(sym),
                    Some(have) if have.0 == sym.0 => {}
                    Some(_) => return None,
                }
            }
            stack.extend_from_slice(self.children_of(cur));
        }
        let sym = found?;
        let kind = if expr.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        Some(self.intern_sym(kind, sym))
    }

    // ------------------------------------------------------------------
    // Relations and sets
    // ------------------------------------------------------------------

    /// Relation node `lhs <op> rhs`.
    pub fn relation(&self, kind: RegionKind, op: RelOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.intern_ext(
            kind,
            ExtNode::new(ExtKind::Relation, op as u16, 0, 0),
            &[lhs, rhs],
        )
    }

    fn set_node(&self, kind: RegionKind, op: SetOp, aux_lo: u32, children: &[ExprId]) -> ExprId {
        self.intern_ext(
            kind,
            ExtNode::new(ExtKind::Set, op as u16, aux_lo, 0),
            children,
        )
    }

    /// Interval with explicit endpoint openness flags.
    pub fn interval(
        &self,
        kind: RegionKind,
        lo: ExprId,
        hi: ExprId,
        left_open: bool,
        right_open: bool,
    ) -> ExprId {
        let mut flags = 0;
        if left_open {
            flags |= SetOp::INTERVAL_LEFT_OPEN;
        }
        if right_open {
            flags |= SetOp::INTERVAL_RIGHT_OPEN;
        }
        self.set_node(kind, SetOp::Interval, flags, &[lo, hi])
    }

    /// Sorted, duplicate-free finite set. An empty input yields the empty set.
    pub fn finite_set(&self, kind: RegionKind, items: &[ExprId]) -> ExprId {
        let mut sorted: SmallVec<[ExprId; 16]> = SmallVec::from_slice(items);
        sorted.zym_unstable_by(|&a, &b| self.cmp_canonical(a, b));
        sorted.dedup_by(|a, b| self.cmp_canonical(*a, *b) == std::cmp::Ordering::Equal);
        match sorted.len() {
            0 => self.empty_set_in_region(kind),
            1 => sorted[0],
            _ => self.set_node(kind, SetOp::FiniteSet, 0, &sorted),
        }
    }

    /// The empty set in the base region.
    pub fn empty_set(&self) -> ExprId {
        self.empty_set_in_region(RegionKind::Base)
    }

    /// The empty set in an explicit region.
    pub fn empty_set_in_region(&self, kind: RegionKind) -> ExprId {
        self.set_node(kind, SetOp::Empty, 0, &[])
    }

    /// The universal set in the base region.
    pub fn universal_set(&self) -> ExprId {
        self.universal_set_in_region(RegionKind::Base)
    }

    /// The universal set in an explicit region.
    pub fn universal_set_in_region(&self, kind: RegionKind) -> ExprId {
        self.set_node(kind, SetOp::Universal, 0, &[])
    }

    fn flatten_set_op(&self, op: SetOp, sets: &[ExprId]) -> IdBuf {
        let mut out: IdBuf = SmallVec::new();
        let mut stack: Vec<ExprId> = sets.iter().rev().copied().collect();
        while let Some(id) = stack.pop() {
            if let Some(ext) = self.ext_of(id) {
                if ext.kind == ExtKind::Set && ext.sub == op as u16 {
                    for &c in self.children_of(id).iter().rev() {
                        stack.push(c);
                    }
                    continue;
                }
                if ext.kind == ExtKind::Set && ext.sub == SetOp::Empty as u16 {
                    continue;
                }
            }
            out.push(id);
        }
        out.zym_unstable_by(|&a, &b| self.cmp_canonical(a, b));
        out.dedup_by(|a, b| self.cmp_canonical(*a, *b) == std::cmp::Ordering::Equal);
        out
    }

    /// Union of sets; flattens nested unions and drops the empty set.
    pub fn set_union(&self, kind: RegionKind, sets: &[ExprId]) -> ExprId {
        let flat = self.flatten_set_op(SetOp::Union, sets);
        match flat.len() {
            0 => self.empty_set_in_region(kind),
            1 => flat[0],
            _ => self.set_node(kind, SetOp::Union, 0, &flat),
        }
    }

    /// Intersection of sets; flattens nested intersections. An empty input or
    /// an explicit empty-set operand yields the empty set.
    pub fn set_intersection(&self, kind: RegionKind, sets: &[ExprId]) -> ExprId {
        let flat = self.flatten_set_op(SetOp::Intersection, sets);
        if flat.is_empty() {
            return self.universal_set_in_region(kind);
        }
        if flat.len() == 1 {
            return flat[0];
        }
        self.set_node(kind, SetOp::Intersection, 0, &flat)
    }

    /// Set complement `universal \\ set`.
    pub fn set_complement(&self, kind: RegionKind, set: ExprId) -> ExprId {
        self.set_node(kind, SetOp::Complement, 0, &[set])
    }
}

use crate::sort::ZymSort;
#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use crate::node::FunKind;

    fn setup() -> (Arena, ExprId, ExprId) {
        let arena = Arena::new(4);
        let x = arena.intern_sym(RegionKind::Base, arena.symbol("x"));
        let y = arena.intern_sym(RegionKind::Base, arena.symbol("y"));
        (arena, x, y)
    }

    #[test]
    fn neg_fast_path_matches_general_mul() {
        let (arena, x, y) = setup();
        let b = RegionKind::Base;
        let cases = [
            arena.int(b, 5),
            arena.rat(b, 2, 3),
            x,
            arena.pow(b, x, arena.int(b, 2)),
            arena.mul(b, &[arena.int(b, 3), x]),
            arena.mul(b, &[x, y]),
            arena.mul(b, &[arena.rat(b, -1, 2), x, y]),
            arena.add(b, &[x, y]),
        ];
        let minus_one = arena.int(b, -1);
        for e in cases {
            let fast = arena.neg(b, e);
            let general = arena.mul(b, &[minus_one, e]);
            assert_eq!(fast, general, "neg diverged for {:?}", arena.op(e));
            assert!(arena.is_canonical(fast));
        }
    }

    #[test]
    fn infinity_arithmetic_matches_extended_reals() {
        let (arena, x, _y) = setup();
        let b = RegionKind::Base;
        let oo = arena.infinity();
        let n_oo = arena.neg_infinity();
        let nan = arena.nan();

        assert_eq!(arena.add(b, &[oo, n_oo]), nan);
        assert_eq!(arena.sub(b, oo, oo), nan);
        assert_eq!(arena.add(b, &[oo, oo]), oo);
        assert_eq!(arena.sub(b, n_oo, oo), n_oo);
        assert_eq!(arena.sub(b, oo, x), oo);
        assert_eq!(arena.add(b, &[x, oo]), oo);
        assert_eq!(arena.mul(b, &[arena.int(b, 0), oo]), nan);
        assert_eq!(arena.mul(b, &[arena.int(b, 2), oo]), oo);
        assert_eq!(arena.mul(b, &[arena.int(b, -2), oo]), n_oo);
        assert_eq!(arena.neg(b, oo), n_oo);
        assert_eq!(arena.neg(b, n_oo), oo);

        // `oo / oo` is NaN, not 1: `oo^-1` folds to 0 and `oo * 0` is NaN.
        let inv = arena.pow(b, oo, arena.int(b, -1));
        assert_eq!(inv, ExprId::ZERO);
        assert_eq!(arena.mul(b, &[oo, inv]), nan);
        assert_eq!(arena.pow(b, oo, arena.int(b, 2)), oo);
        assert_eq!(arena.pow(b, n_oo, arena.int(b, 3)), n_oo);
        assert_eq!(arena.pow(b, n_oo, arena.int(b, 2)), oo);
    }

    #[test]
    fn exact_construction_folds_values() {
        let (arena, _, _) = setup();
        let b = RegionKind::Base;
        let i = arena.const_in_region(b, ConstId::I);

        // Exact small integer/rational powers.
        assert_eq!(
            arena.pow(b, arena.int(b, 3), arena.int(b, 2)),
            arena.int(b, 9)
        );
        assert_eq!(
            arena.pow(b, arena.int(b, 2), arena.int(b, -1)),
            arena.rat(b, 1, 2)
        );
        assert_eq!(
            arena.pow(b, arena.rat(b, 2, 3), arena.int(b, -2)),
            arena.rat(b, 9, 4)
        );
        assert_eq!(
            arena.pow(b, arena.int(b, -2), arena.int(b, 3)),
            arena.int(b, -8)
        );
        // A huge exponent is refused rather than materialised.
        let huge = arena.pow(b, arena.int(b, 2), arena.int(b, 1_000_000));
        assert_eq!(arena.op(huge), Op::Pow);
        assert!(arena.is_canonical(huge));

        // Exact Abs values.
        assert_eq!(
            arena.fun(b, FunKind::Abs, &[arena.int(b, -3)]),
            arena.int(b, 3)
        );
        assert_eq!(
            arena.fun(b, FunKind::Abs, &[arena.rat(b, -2, 5)]),
            arena.rat(b, 2, 5)
        );
        assert_eq!(arena.fun(b, FunKind::Abs, &[ExprId::ZERO]), ExprId::ZERO);
        let three_plus_four_i =
            arena.add(b, &[arena.int(b, 3), arena.mul(b, &[arena.int(b, 4), i])]);
        assert_eq!(
            arena.fun(b, FunKind::Abs, &[three_plus_four_i]),
            arena.int(b, 5)
        );
        assert_eq!(arena.fun(b, FunKind::Abs, &[i]), arena.int(b, 1));

        // Exact square roots.
        assert_eq!(
            arena.fun(b, FunKind::Sqrt, &[arena.int(b, 4)]),
            arena.int(b, 2)
        );
        assert_eq!(
            arena.fun(b, FunKind::Sqrt, &[arena.rat(b, 1, 4)]),
            arena.rat(b, 1, 2)
        );
        assert_eq!(arena.fun(b, FunKind::Sqrt, &[arena.int(b, -1)]), i);
        assert_eq!(
            arena.fun(b, FunKind::Sqrt, &[arena.int(b, -4)]),
            arena.mul(b, &[arena.int(b, 2), i])
        );
        let sqrt_two = arena.fun(b, FunKind::Sqrt, &[arena.int(b, 2)]);
        assert_eq!(arena.op(sqrt_two), Op::Fun);
    }

    #[test]
    fn add_const_term_fast_path_matches_general_path() {
        let (arena, x, y) = setup();
        let b = RegionKind::Base;
        let cos_x = arena.fun(b, FunKind::Cos, &[x]);
        let cos_sq = arena.pow(b, cos_x, arena.int(b, 2));
        let neg_cos_sq = arena.neg(b, cos_sq);
        let cases = [
            (arena.int(b, 1), neg_cos_sq),
            (arena.int(b, -3), arena.mul(b, &[x, y])),
            (arena.rat(b, 5, 7), x),
        ];
        for (c, term) in cases {
            let fast = arena.add(b, &[c, term]);
            // A zero operand bypasses the two-operand fast path and forces the
            // general term-key/sort/merge construction.
            let general = arena.add(b, &[c, term, ExprId::ZERO]);
            assert_eq!(fast, general);
            assert_eq!(fast, arena.add(b, &[term, c]));
            assert!(arena.is_canonical(fast));
        }
    }
}
