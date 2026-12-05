//! Hidden-zero engine: a probe-first, zero-blowup replacement for the
//! temporary `<= 512 ops` numerator expansion.
//!
//! A numerator such as `a + b - (a + b)` is identically zero but is not
//! structurally flat, so the monomial fast paths in `cancel_flat_pair` would
//! declare `(a + b - (a + b)) / c` coprime. Expanding the numerator is exact
//! but blows up on large non-zero expressions, so this module probes first:
//!
//! ```text
//! Stage 0  has_unexpanded_terms      O(terms) gate, 0 work on flat input
//! Stage 1  single-pass 8-lane F_p    non-zero result is a proof; no arena writes
//! Stage 2  linear accumulator        exact zero / structural monomial division
//! Stage 3  MPoly certification       exact fallback for non-linear identities
//! ```
//!
//! Soundness rules:
//!
//! * A non-zero evaluation in `F_p` proves the polynomial is non-zero (and,
//!   for a lane with `v_i = 0`, that `v_i` does not divide it). This is the
//!   only claim a probe is allowed to make.
//! * A zero evaluation only *gates* the exact stages: it never claims zero
//!   and never cancels on its own.
//! * Constants are always reduced exactly modulo `p`; big coefficients take
//!   the exact path instead of being treated as atoms (mapping a constant to
//!   an independent value would not be a ring homomorphism).
//!
//! The fingerprint cache is keyed on `(arena.uid(), epoch, expr_id, prime)`,
//! where `epoch` is 0 for immutable base nodes and the arena's scratch epoch
//! for scratch nodes. Scratch resets bump the epoch and private-arena resets
//! assign a fresh uid, so scratch-id reuse can never alias a stale entry.

use std::cell::RefCell;

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use malachite_nz::integer::Integer;
use zym_core::{Arena, Coeff8, ExprId, FeatFlags, Op, RegionKind, ScratchScope};
use zym_poly::mpoly::MPoly;
use zym_poly::Ordering as PolyOrdering;

use super::{as_numer_denom_flat, atom_generators, int_exp, is_opaque_atom, region_of};

/// 61-bit Mersenne primes (or near-Mersenne odd moduli). A non-zero image
/// modulo any odd modulus already proves the source polynomial is non-zero;
/// the prime shape keeps the arithmetic branchless.
const PRIMES: [u64; 4] = [
    (1u64 << 61) - 1,
    (1u64 << 61) - 15,
    (1u64 << 61) - 45,
    (1u64 << 61) - 75,
];

const MAX_LANES: usize = 8;
const DEN_ATOM_LANES: usize = MAX_LANES - 1;
const CACHE_SLOTS: usize = 4096;
const CACHE_MASK: usize = CACHE_SLOTS - 1;
const HIDDEN_ZERO_MPOLY_MAX_TERMS: usize = 50_000;
const MAX_LINEAR_VISITS: usize = 32_768;
const MAX_UNEXPANDED_SCAN: usize = 64;
const FIXED_SEED: u64 = 0x243F_6A88_85A3_08D3;

/// Outcome of the hidden-zero engine for one `num/den` pair.
pub(super) enum HiddenZero {
    /// Exactly zero; use the canonical zero numerator.
    Zero,
    /// Exactly coprime; the pair can be returned untouched.
    Coprime,
    /// An exact monomial factor was divided out of both sides.
    Reduced { num: ExprId, den: ExprId },
    /// Neither proven zero nor proven coprime; fall through to the exact path.
    Unknown,
}

/// Speed-optimised error channel: a bad prime is retried, `Unsupported`
/// (big coefficients) falls through to the exact engines.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeError {
    BadPrime,
    Unsupported,
}

// ----------------------------------------------------------------------
// Deterministic mixing and F_p arithmetic
// ----------------------------------------------------------------------

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(FIXED_SEED);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn atom_bit(hash: u64) -> u64 {
    1u64 << (mix64(hash) & 63)
}

#[inline(always)]
fn atom_value(hash: u64, prime_idx: usize) -> u64 {
    let p = PRIMES[prime_idx];
    // Values live in [2, p - 2]; zero is reserved for the substitution lanes.
    2 + mix64(hash ^ (prime_idx as u64).wrapping_mul(0xA24B_AED4_963E_E407)) % (p - 3)
}

#[inline(always)]
fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p {
        s - p
    } else {
        s
    }
}

#[inline(always)]
fn mul_mod(a: u64, b: u64, p: u64, prime_idx: usize) -> u64 {
    let x = u128::from(a) * u128::from(b);
    if prime_idx == 0 {
        // p = 2^61 - 1: fold the high bits once, then a bounded subtract.
        let mut r = ((x & u128::from(p)) as u64) + ((x >> 61) as u64);
        while r >= p {
            r -= p;
        }
        r
    } else {
        (x % u128::from(p)) as u64
    }
}

fn pow_mod(mut base: u64, mut exp: u64, p: u64, prime_idx: usize) -> u64 {
    let mut out = 1u64;
    base %= p;
    while exp > 0 {
        if exp & 1 == 1 {
            out = mul_mod(out, base, p, prime_idx);
        }
        base = mul_mod(base, base, p, prime_idx);
        exp >>= 1;
    }
    out
}

fn mod_inv(a: u64, p: u64) -> Option<u64> {
    let a = a % p;
    if a == 0 {
        return None;
    }
    // Extended Euclid on i128 so every intermediate fits.
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (i128::from(p), i128::from(a));
    while new_r != 0 {
        let q = r / new_r;
        let next_t = t - q * new_t;
        t = new_t;
        new_t = next_t;
        let next_r = r - q * new_r;
        r = new_r;
        new_r = next_r;
    }
    if r != 1 {
        return None;
    }
    Some(((t % i128::from(p)) + i128::from(p)) as u64 % p)
}

#[inline]
fn int_mod(v: i64, p: u64) -> u64 {
    let r = (v.unsigned_abs()) % p;
    if v < 0 && r != 0 {
        p - r
    } else {
        r
    }
}

/// Exact integer reduction modulo `p` (non-negative remainder).
fn integer_mod(value: &Integer, p: u64) -> Option<u64> {
    let modulus = Integer::from(p);
    let mut rem = value % &modulus;
    if rem < 0 {
        rem += modulus;
    }
    u64::try_from(&rem).ok()
}

/// Purely rational coefficients reduce exactly; big coefficients take the
/// same exact reduction (never a value reinterpretation, which would not be a
/// ring homomorphism).
fn coeff_mod(arena: &Arena, id: ExprId, p: u64, prime_idx: usize) -> Result<u64, ProbeError> {
    let coeff = arena.coeff_of(id).ok_or(ProbeError::Unsupported)?;
    if let Some(v) = coeff.as_small_int() {
        return Ok(int_mod(v, p));
    }
    if let Some((num, den)) = coeff.as_small_rat() {
        let den = u64::from(den) % p;
        if den == 0 {
            return Err(ProbeError::BadPrime);
        }
        let inv = mod_inv(den, p).ok_or(ProbeError::BadPrime)?;
        return Ok(mul_mod(int_mod(i64::from(num), p), inv, p, prime_idx));
    }
    let big = arena.big_for(region_of(id));
    let value = coeff.to_bigval(big);
    let den = integer_mod(&value.den, p).ok_or(ProbeError::Unsupported)?;
    if den == 0 {
        return Err(ProbeError::BadPrime);
    }
    let inv = mod_inv(den, p).ok_or(ProbeError::BadPrime)?;
    let num = integer_mod(&value.num, p).ok_or(ProbeError::Unsupported)?;
    Ok(mul_mod(num, inv, p, prime_idx))
}

// ----------------------------------------------------------------------
// TLS shared-subgraph fingerprint cache
// ----------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CacheEntry {
    arena_uid: u64,
    epoch: u64,
    expr_raw: u32,
    prime_idx: u8,
    base_val: u64,
    atom_bloom: u64,
}

impl CacheEntry {
    const EMPTY: Self = Self {
        arena_uid: 0,
        epoch: 0,
        expr_raw: 0,
        prime_idx: 0,
        base_val: 0,
        atom_bloom: 0,
    };
}

#[inline]
fn cache_slot(uid: u64, epoch: u64, raw: u32, prime_idx: usize) -> usize {
    // One multiply-xor round; the three call-constant components are folded in
    // with cheap multiplies instead of four full SplitMix rounds per lookup.
    let mut h = u64::from(raw);
    h ^= uid.wrapping_mul(0xD1B5_4A32_D192_ED03);
    h ^= epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (prime_idx as u64).wrapping_mul(0xA24B_AED4_963E_E407);
    h = (h ^ (h >> 32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((h ^ (h >> 29)) as usize) & CACHE_MASK
}

thread_local! {
    static PROBE_CACHE: RefCell<Box<[CacheEntry; CACHE_SLOTS]>> =
        RefCell::new(Box::new([CacheEntry::EMPTY; CACHE_SLOTS]));
}

fn cache_get(uid: u64, epoch: u64, raw: u32, prime_idx: usize) -> Option<CacheEntry> {
    PROBE_CACHE.with(|cache| {
        let cache = cache.borrow();
        let entry = cache[cache_slot(uid, epoch, raw, prime_idx)];
        (entry.arena_uid == uid
            && entry.epoch == epoch
            && entry.expr_raw == raw
            && usize::from(entry.prime_idx) == prime_idx)
            .then_some(entry)
    })
}

fn cache_put(uid: u64, epoch: u64, raw: u32, prime_idx: usize, base_val: u64, atom_bloom: u64) {
    PROBE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let slot = cache_slot(uid, epoch, raw, prime_idx);
        cache[slot] = CacheEntry {
            arena_uid: uid,
            epoch,
            expr_raw: raw,
            prime_idx: prime_idx as u8,
            base_val,
            atom_bloom,
        };
    });
}

// ----------------------------------------------------------------------
// Single-pass 8-lane probe
// ----------------------------------------------------------------------

#[derive(Clone, Copy)]
struct NodeEval {
    lanes: [u64; MAX_LANES],
    bloom: u64,
}

struct ProbeWorkspace {
    memo: HashMap<u32, NodeEval>,
    stack: Vec<(u32, bool)>,
    atoms: HashMap<u64, (u64, u64)>, // hash64 -> (point value, bloom bit)
}

impl ProbeWorkspace {
    fn new() -> Self {
        Self {
            memo: HashMap::default(),
            stack: Vec::new(),
            atoms: HashMap::default(),
        }
    }

    fn atom(&mut self, hash: u64, prime_idx: usize) -> (u64, u64) {
        *self
            .atoms
            .entry(hash)
            .or_insert_with(|| (atom_value(hash, prime_idx), atom_bit(hash)))
    }

    fn leaf_atom(&mut self, hash: u64, zero_hashes: &[u64], prime_idx: usize) -> NodeEval {
        let (value, bit) = self.atom(hash, prime_idx);
        let mut lanes = [0u64; MAX_LANES];
        lanes[0] = value;
        for (lane, &zero) in zero_hashes.iter().enumerate() {
            lanes[lane + 1] = if zero == hash { 0 } else { value };
        }
        NodeEval { lanes, bloom: bit }
    }

    fn compute(
        &mut self,
        arena: &Arena,
        id: ExprId,
        zero_hashes: &[u64],
        p: u64,
        prime_idx: usize,
    ) -> Result<NodeEval, ProbeError> {
        let active = zero_hashes.len().min(DEN_ATOM_LANES) + 1;
        match arena.op(id) {
            Op::Zero => Ok(NodeEval {
                lanes: [0; MAX_LANES],
                bloom: 0,
            }),
            Op::Int | Op::Rat => {
                let value = coeff_mod(arena, id, p, prime_idx)?;
                Ok(NodeEval {
                    lanes: [value; MAX_LANES],
                    bloom: 0,
                })
            }
            Op::Sym | Op::Fun | Op::Ext => {
                let hash = arena.meta(id).hash64;
                Ok(self.leaf_atom(hash, zero_hashes, prime_idx))
            }
            Op::Add => {
                let mut lanes = [0u64; MAX_LANES];
                let mut bloom = 0u64;
                for &child in arena.children_of(id) {
                    let value = *self.memo.get(&child.0).ok_or(ProbeError::Unsupported)?;
                    for lane in 0..active {
                        lanes[lane] = add_mod(lanes[lane], value.lanes[lane], p);
                    }
                    bloom |= value.bloom;
                }
                Ok(NodeEval { lanes, bloom })
            }
            Op::Mul => {
                let mut lanes = [1u64; MAX_LANES];
                let mut bloom = 0u64;
                for &child in arena.children_of(id) {
                    let value = *self.memo.get(&child.0).ok_or(ProbeError::Unsupported)?;
                    for lane in 0..active {
                        lanes[lane] = mul_mod(lanes[lane], value.lanes[lane], p, prime_idx);
                    }
                    bloom |= value.bloom;
                }
                Ok(NodeEval { lanes, bloom })
            }
            Op::Pow => {
                let children = arena.children_of(id);
                if children.len() == 2 {
                    if let Some(exp) = int_exp(arena, children[1]) {
                        if exp > 0 {
                            let base = *self
                                .memo
                                .get(&children[0].0)
                                .ok_or(ProbeError::Unsupported)?;
                            let mut lanes = [0u64; MAX_LANES];
                            let e = exp as u64;
                            for lane in 0..active {
                                lanes[lane] = pow_mod(base.lanes[lane], e, p, prime_idx);
                            }
                            return Ok(NodeEval {
                                lanes,
                                bloom: base.bloom,
                            });
                        }
                    }
                }
                // Non-positive / non-integer power: an opaque atom, matching
                // `atom_generators`' polynomial boundary.
                let hash = arena.meta(id).hash64;
                Ok(self.leaf_atom(hash, zero_hashes, prime_idx))
            }
        }
    }

    /// Evaluate `base^exp` when `base` is a leaf/opaque atom, directly from
    /// the leaf value. Used for cache-miss terms in a flat `Add`.
    fn simple_power(
        &mut self,
        arena: &Arena,
        id: ExprId,
        zero_hashes: &[u64],
        p: u64,
        prime_idx: usize,
    ) -> Option<NodeEval> {
        let children = arena.children_of(id);
        if children.len() != 2 {
            return None;
        }
        let exp = int_exp(arena, children[1])?;
        if exp <= 0 {
            return None;
        }
        let base = children[0];
        let base_value = match arena.op(base) {
            Op::Sym | Op::Fun | Op::Ext => {
                self.leaf_atom(arena.meta(base).hash64, zero_hashes, prime_idx)
            }
            Op::Pow => {
                let base_children = arena.children_of(base);
                let opaque = base_children.len() != 2
                    || !matches!(int_exp(arena, base_children[1]), Some(e) if e > 0);
                if !opaque {
                    return None;
                }
                self.leaf_atom(arena.meta(base).hash64, zero_hashes, prime_idx)
            }
            _ => return None,
        };
        let active = zero_hashes.len().min(DEN_ATOM_LANES) + 1;
        let mut lanes = [0u64; MAX_LANES];
        let exponent = exp as u64;
        for lane in 0..active {
            lanes[lane] = pow_mod(base_value.lanes[lane], exponent, p, prime_idx);
        }
        Some(NodeEval {
            lanes,
            bloom: base_value.bloom,
        })
    }

    /// One-pass evaluation of a flat `Add` whose direct children are either
    /// leaves/constants or disjoint TLS cache hits. This avoids a 72-byte memo
    /// entry and a stack push per term, which dominates large shared sums.
    #[allow(clippy::too_many_arguments)]
    fn try_flat_add(
        &mut self,
        arena: &Arena,
        id: ExprId,
        zero_hashes: &[u64],
        denom_bloom: u64,
        p: u64,
        prime_idx: usize,
        uid: u64,
        epoch: u64,
    ) -> Result<Option<NodeEval>, ProbeError> {
        let active = zero_hashes.len().min(DEN_ATOM_LANES) + 1;
        let mut lanes = [0u64; MAX_LANES];
        let mut bloom = 0u64;
        for &child in arena.children_of(id) {
            let op = arena.op(child);
            match op {
                Op::Zero => continue,
                Op::Int | Op::Rat => {
                    let value = coeff_mod(arena, child, p, prime_idx)?;
                    for lane in 0..active {
                        lanes[lane] = add_mod(lanes[lane], value, p);
                    }
                    continue;
                }
                _ => {}
            }
            // Most children of a large shared sum are disjoint cache hits; try
            // the cache before inspecting the op so the hot path is one slot
            // lookup plus `active` additions.
            let child_epoch = if child.is_scratch() { epoch } else { 0 };
            if let Some(hit) = cache_get(uid, child_epoch, child.0, prime_idx) {
                if hit.atom_bloom & denom_bloom == 0 {
                    for lane in 0..active {
                        lanes[lane] = add_mod(lanes[lane], hit.base_val, p);
                    }
                    bloom |= hit.atom_bloom;
                    continue;
                }
            }
            match op {
                Op::Sym | Op::Fun | Op::Ext => {
                    let value = self.leaf_atom(arena.meta(child).hash64, zero_hashes, prime_idx);
                    for lane in 0..active {
                        lanes[lane] = add_mod(lanes[lane], value.lanes[lane], p);
                    }
                    bloom |= value.bloom;
                }
                Op::Pow => {
                    let children = arena.children_of(child);
                    let opaque = children.len() != 2
                        || !matches!(int_exp(arena, children[1]), Some(exp) if exp > 0);
                    if opaque {
                        let value =
                            self.leaf_atom(arena.meta(child).hash64, zero_hashes, prime_idx);
                        for lane in 0..active {
                            lanes[lane] = add_mod(lanes[lane], value.lanes[lane], p);
                        }
                        bloom |= value.bloom;
                    } else {
                        // A cache miss/intersection here is a simple leaf
                        // power; evaluate it directly instead of dropping to
                        // the full post-order (keeps the one-pass sum alive
                        // across direct-mapped evictions).
                        let Some(value) =
                            self.simple_power(arena, child, zero_hashes, p, prime_idx)
                        else {
                            return Ok(None);
                        };
                        for lane in 0..active {
                            lanes[lane] = add_mod(lanes[lane], value.lanes[lane], p);
                        }
                        bloom |= value.bloom;
                    }
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(NodeEval { lanes, bloom }))
    }

    fn eval(
        &mut self,
        arena: &Arena,
        root: ExprId,
        zero_hashes: &[u64],
        p: u64,
        prime_idx: usize,
        uid: u64,
        epoch: u64,
    ) -> Result<[u64; MAX_LANES], ProbeError> {
        self.memo.clear();
        self.stack.clear();
        self.atoms.clear();

        let denom_bloom = zero_hashes
            .iter()
            .fold(0u64, |acc, &hash| acc | atom_bit(hash));

        self.stack.push((root.0, false));
        while let Some((raw, expanded)) = self.stack.pop() {
            if self.memo.contains_key(&raw) {
                continue;
            }
            let id = ExprId(raw);
            let node_epoch = if id.is_scratch() { epoch } else { 0 };
            if !expanded {
                if let Some(hit) = cache_get(uid, node_epoch, raw, prime_idx) {
                    if hit.atom_bloom & denom_bloom == 0 {
                        // This subgraph contains none of the substituted atoms:
                        // every lane has the same value, so skip its children.
                        self.memo.insert(
                            raw,
                            NodeEval {
                                lanes: [hit.base_val; MAX_LANES],
                                bloom: hit.atom_bloom,
                            },
                        );
                        continue;
                    }
                }
                if arena.op(id) == Op::Add {
                    if let Some(value) = self.try_flat_add(
                        arena,
                        id,
                        zero_hashes,
                        denom_bloom,
                        p,
                        prime_idx,
                        uid,
                        epoch,
                    )? {
                        cache_put(uid, node_epoch, raw, prime_idx, value.lanes[0], value.bloom);
                        self.memo.insert(raw, value);
                        continue;
                    }
                }
                self.stack.push((raw, true));
                for &child in arena.children_of(id) {
                    if !self.memo.contains_key(&child.0) {
                        self.stack.push((child.0, false));
                    }
                }
            } else {
                let value = self.compute(arena, id, zero_hashes, p, prime_idx)?;
                cache_put(uid, node_epoch, raw, prime_idx, value.lanes[0], value.bloom);
                self.memo.insert(raw, value);
            }
        }

        self.memo
            .get(&root.0)
            .map(|value| value.lanes)
            .ok_or(ProbeError::Unsupported)
    }
}

thread_local! {
    static PROBE_WORKSPACE: RefCell<ProbeWorkspace> = RefCell::new(ProbeWorkspace::new());
}

fn eval_lanes(
    arena: &Arena,
    root: ExprId,
    zero_hashes: &[u64],
    prime_idx: usize,
) -> Result<[u64; MAX_LANES], ProbeError> {
    let p = PRIMES[prime_idx];
    let uid = arena.uid();
    let epoch = arena.scratch_epoch();
    PROBE_WORKSPACE.with(|cell| {
        let mut workspace = cell.borrow_mut();
        workspace.eval(arena, root, zero_hashes, p, prime_idx, uid, epoch)
    })
}

struct ProbeSummary {
    lane0: u64,
    /// Lane value per denominator atom, in the input order.
    atom_lanes: Vec<u64>,
}

fn probe_batches(
    arena: &Arena,
    root: ExprId,
    atom_hashes: &[u64],
    prime_idx: usize,
) -> Result<ProbeSummary, ProbeError> {
    if atom_hashes.is_empty() {
        let lanes = eval_lanes(arena, root, &[], prime_idx)?;
        return Ok(ProbeSummary {
            lane0: lanes[0],
            atom_lanes: Vec::new(),
        });
    }
    let mut lane0 = 0;
    let mut atom_lanes = Vec::with_capacity(atom_hashes.len());
    let mut first = true;
    for chunk in atom_hashes.chunks(DEN_ATOM_LANES) {
        let lanes = eval_lanes(arena, root, chunk, prime_idx)?;
        if first {
            lane0 = lanes[0];
            first = false;
        }
        atom_lanes.extend_from_slice(&lanes[1..1 + chunk.len()]);
    }
    Ok(ProbeSummary { lane0, atom_lanes })
}

fn probe(arena: &Arena, root: ExprId, atom_hashes: &[u64]) -> Result<ProbeSummary, ()> {
    for prime_idx in 0..PRIMES.len() {
        match probe_batches(arena, root, atom_hashes, prime_idx) {
            Ok(summary) => return Ok(summary),
            Err(ProbeError::BadPrime) => continue,
            Err(ProbeError::Unsupported) => return Err(()),
        }
    }
    Err(())
}

fn probe_lane0(arena: &Arena, root: ExprId) -> Option<u64> {
    for prime_idx in 0..PRIMES.len() {
        match eval_lanes(arena, root, &[], prime_idx) {
            Ok(lanes) => return Some(lanes[0]),
            Err(ProbeError::BadPrime) => continue,
            Err(ProbeError::Unsupported) => return None,
        }
    }
    None
}

// ----------------------------------------------------------------------
// Stage 0: unexpanded-numerator gate
// ----------------------------------------------------------------------

/// Whether a top-level term can hide an Add behind a `Mul`/`Pow` factor.
fn term_is_unexpanded(arena: &Arena, term: ExprId) -> bool {
    match arena.op(term) {
        Op::Add => return true,
        Op::Mul | Op::Pow => {}
        _ => return false,
    }
    let mut stack = vec![term];
    let mut budget = MAX_UNEXPANDED_SCAN;
    while let Some(id) = stack.pop() {
        if budget == 0 {
            // Conservatively take the probe path; it never claims a wrong
            // cancellation, it only adds work.
            return true;
        }
        budget -= 1;
        match arena.op(id) {
            Op::Add => return true,
            Op::Mul => stack.extend(arena.children_of(id).iter().copied()),
            Op::Pow => {
                let children = arena.children_of(id);
                if children.len() == 2 {
                    if let Some(exp) = int_exp(arena, children[1]) {
                        if exp >= 2 {
                            stack.push(children[0]);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// The Stage 0 gate: flat canonical sums cannot hide a zero or a monomial
/// cancellation behind an unexpanded factor.
pub(super) fn has_unexpanded_terms(arena: &Arena, numerator: ExprId) -> bool {
    let uid = arena.uid();
    let epoch = if numerator.is_scratch() {
        arena.scratch_epoch()
    } else {
        0
    };
    if let Some(value) = unexpanded_cache_get(uid, epoch, numerator.0) {
        return value;
    }
    let value = compute_has_unexpanded(arena, numerator);
    unexpanded_cache_put(uid, epoch, numerator.0, value);
    value
}

fn compute_has_unexpanded(arena: &Arena, numerator: ExprId) -> bool {
    // Propagated flag: a flat subtree cannot hide an unexpanded factor, so
    // this is O(1) for the overwhelmingly common already-flat numerator.
    if arena.meta(numerator).feat_mask & FeatFlags::HAS_UNEXPANDED == 0 {
        return false;
    }
    if arena.op(numerator) == Op::Add {
        arena
            .children_of(numerator)
            .iter()
            .any(|&term| term_is_unexpanded(arena, term))
    } else {
        term_is_unexpanded(arena, numerator)
    }
}

// ----------------------------------------------------------------------
// Stage 2a: exact linear accumulator (zero arena allocations)
// ----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct Rat128 {
    num: i128,
    den: i128,
}

impl Rat128 {
    const ZERO: Self = Self { num: 0, den: 1 };
    const ONE: Self = Self { num: 1, den: 1 };

    fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
        if den == 1 {
            return Some(Self { num, den: 1 });
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        let g = gcd_u128(num.unsigned_abs(), den as u128);
        let g = i128::try_from(g).ok()?;
        Some(Self {
            num: num / g,
            den: den / g,
        })
    }

    fn from_coeff(coeff: Coeff8) -> Option<Self> {
        if let Some(v) = coeff.as_small_int() {
            return Some(Self {
                num: i128::from(v),
                den: 1,
            });
        }
        let (num, den) = coeff.as_small_rat()?;
        Self::new(i128::from(num), i128::from(den))
    }

    fn add(self, other: Self) -> Option<Self> {
        if self.den == 1 && other.den == 1 {
            return Some(Self {
                num: self.num.checked_add(other.num)?,
                den: 1,
            });
        }
        let num = self
            .num
            .checked_mul(other.den)?
            .checked_add(other.num.checked_mul(self.den)?)?;
        let den = self.den.checked_mul(other.den)?;
        Self::new(num, den)
    }

    fn mul(self, other: Self) -> Option<Self> {
        if self.den == 1 && other.den == 1 {
            return Some(Self {
                num: self.num.checked_mul(other.num)?,
                den: 1,
            });
        }
        Self::new(
            self.num.checked_mul(other.num)?,
            self.den.checked_mul(other.den)?,
        )
    }

    fn is_zero(self) -> bool {
        self.num == 0
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

struct LinearWorkspace {
    /// Pending linear keys, keyed by raw `ExprId`.
    coefficients: HashMap<u32, Rat128>,
    /// Irreducible non-`Add` terms; they can still cancel with later merges.
    terminals: HashMap<u32, Rat128>,
    /// Strict max-heap by `(n_ops, raw id)`: parents outrank their children, so
    /// a shared subexpression is peeled before any of its descendants.
    heap: std::collections::BinaryHeap<(u16, u32)>,
    constant: Rat128,
}

impl LinearWorkspace {
    fn new() -> Self {
        Self {
            coefficients: HashMap::default(),
            terminals: HashMap::default(),
            heap: std::collections::BinaryHeap::new(),
            constant: Rat128::ZERO,
        }
    }

    fn clear(&mut self) {
        self.coefficients.clear();
        self.terminals.clear();
        self.heap.clear();
        self.constant = Rat128::ZERO;
    }
}

thread_local! {
    static LINEAR_WORKSPACE: RefCell<LinearWorkspace> = RefCell::new(LinearWorkspace::new());
}

/// Direct-mapped cache of proven-exact-zero linear outcomes. A `true` result
/// is permanent for an immutable base node and epoch-scoped for scratch ids.
#[derive(Clone, Copy)]
struct LinearCacheEntry {
    arena_uid: u64,
    epoch: u64,
    expr_raw: u32,
    proven_zero: bool,
}

impl LinearCacheEntry {
    const EMPTY: Self = Self {
        arena_uid: 0,
        epoch: 0,
        expr_raw: 0,
        proven_zero: false,
    };
}

thread_local! {
    static LINEAR_CACHE: RefCell<Box<[LinearCacheEntry; CACHE_SLOTS]>> =
        RefCell::new(Box::new([LinearCacheEntry::EMPTY; CACHE_SLOTS]));
}

#[inline]
fn linear_cache_slot(uid: u64, epoch: u64, raw: u32) -> usize {
    (mix64(uid ^ mix64(epoch) ^ mix64(u64::from(raw))) as usize) & CACHE_MASK
}

fn linear_cache_hit(uid: u64, epoch: u64, raw: u32) -> bool {
    LINEAR_CACHE.with(|cache| {
        let cache = cache.borrow();
        let entry = cache[linear_cache_slot(uid, epoch, raw)];
        entry.arena_uid == uid && entry.epoch == epoch && entry.expr_raw == raw && entry.proven_zero
    })
}

fn linear_cache_put(uid: u64, epoch: u64, raw: u32) {
    LINEAR_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache[linear_cache_slot(uid, epoch, raw)] = LinearCacheEntry {
            arena_uid: uid,
            epoch,
            expr_raw: raw,
            proven_zero: true,
        };
    });
}

/// Direct-mapped cache for the Stage 0 gate. Unlike the linear cache this
/// stores both outcomes; the value is a pure function of the immutable DAG
/// (and the scratch epoch for scratch ids).
#[derive(Clone, Copy)]
struct UnexpandedCacheEntry {
    arena_uid: u64,
    epoch: u64,
    expr_raw: u32,
    value: bool,
}

impl UnexpandedCacheEntry {
    const EMPTY: Self = Self {
        arena_uid: 0,
        epoch: 0,
        expr_raw: 0,
        value: false,
    };
}

thread_local! {
    static UNEXPANDED_CACHE: RefCell<Box<[UnexpandedCacheEntry; CACHE_SLOTS]>> =
        RefCell::new(Box::new([UnexpandedCacheEntry::EMPTY; CACHE_SLOTS]));
}

#[inline]
fn unexpanded_cache_slot(uid: u64, epoch: u64, raw: u32) -> usize {
    (mix64(uid ^ mix64(epoch) ^ mix64(u64::from(raw)).wrapping_mul(0xD1B5_4A32_D192_ED03)) as usize)
        & CACHE_MASK
}

fn unexpanded_cache_get(uid: u64, epoch: u64, raw: u32) -> Option<bool> {
    UNEXPANDED_CACHE.with(|cache| {
        let cache = cache.borrow();
        let entry = cache[unexpanded_cache_slot(uid, epoch, raw)];
        (entry.arena_uid == uid && entry.epoch == epoch && entry.expr_raw == raw)
            .then_some(entry.value)
    })
}

fn unexpanded_cache_put(uid: u64, epoch: u64, raw: u32, value: bool) {
    UNEXPANDED_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache[unexpanded_cache_slot(uid, epoch, raw)] = UnexpandedCacheEntry {
            arena_uid: uid,
            epoch,
            expr_raw: raw,
            value,
        };
    });
}

enum Stripped {
    /// `inner * scale`, where `inner` is not a scalar `Mul`.
    Node(ExprId, Rat128),
    /// A pure exact rational, already multiplied out.
    Constant(Rat128),
    /// More than one non-constant `Mul` factor: a non-linear product.
    Barrier,
}

/// Strip leading exact rational scalars from a `Mul`; never touches the arena.
fn strip_scalar(arena: &Arena, id: ExprId) -> Option<Stripped> {
    match arena.op(id) {
        Op::Zero => Some(Stripped::Constant(Rat128::ZERO)),
        Op::Int | Op::Rat => Some(Stripped::Constant(
            arena.coeff_of(id).and_then(Rat128::from_coeff)?,
        )),
        Op::Mul => {
            let mut scale = Rat128::ONE;
            let mut symbolic: Option<ExprId> = None;
            let mut symbolic_count = 0usize;
            for &child in arena.children_of(id) {
                match arena.op(child) {
                    Op::Zero => return Some(Stripped::Constant(Rat128::ZERO)),
                    Op::Int | Op::Rat => {
                        let value = arena.coeff_of(child).and_then(Rat128::from_coeff)?;
                        scale = scale.mul(value)?;
                    }
                    _ => {
                        symbolic = Some(child);
                        symbolic_count += 1;
                    }
                }
            }
            if symbolic_count > 1 {
                return Some(Stripped::Barrier);
            }
            Some(match symbolic {
                None => Stripped::Constant(scale),
                Some(inner) => Stripped::Node(inner, scale),
            })
        }
        _ => Some(Stripped::Node(id, Rat128::ONE)),
    }
}

fn is_linear_barrier(arena: &Arena, id: ExprId) -> bool {
    if arena.op(id) != Op::Pow {
        return false;
    }
    let children = arena.children_of(id);
    children.len() == 2
        && matches!(int_exp(arena, children[1]), Some(exp) if exp > 0)
        && arena.op(children[0]) == Op::Add
}

/// Add `coeff` to the pending coefficient of `id`; returns `false` on exact
/// arithmetic overflow. Zero sums are removed so the final pass is O(1).
fn add_coefficient(
    arena: &Arena,
    workspace: &mut LinearWorkspace,
    id: ExprId,
    coeff: Rat128,
) -> bool {
    if coeff.is_zero() {
        return true;
    }
    let entry = workspace.coefficients.entry(id.0).or_insert(Rat128::ZERO);
    let Some(sum) = entry.add(coeff) else {
        return false;
    };
    if sum.is_zero() {
        workspace.coefficients.remove(&id.0);
    } else {
        *entry = sum;
        workspace.heap.push((arena.meta(id).n_ops, id.0));
    }
    true
}

/// Top-down shell peeling over strictly decreasing `n_ops`.
///
/// `Mul(exact_const, Add(...))` is the only distribution performed; shared
/// `Add`s cancel at their outermost node before any child is visited. Any
/// non-linear barrier hands the expression to Stage 3 (`false`).
fn certify_linear_zero(arena: &Arena, root: ExprId) -> bool {
    let uid = arena.uid();
    let epoch = if root.is_scratch() {
        arena.scratch_epoch()
    } else {
        0
    };
    if linear_cache_hit(uid, epoch, root.0) {
        return true;
    }
    let result = LINEAR_WORKSPACE.with(|cell| {
        let mut workspace = cell.borrow_mut();
        workspace.clear();

        match strip_scalar(arena, root) {
            Some(Stripped::Constant(value)) => return value.is_zero(),
            Some(Stripped::Node(inner, scale)) => {
                if !add_coefficient(arena, &mut workspace, inner, scale) {
                    return false;
                }
            }
            Some(Stripped::Barrier) | None => return false,
        }

        let mut visits = 0usize;
        while let Some((_, raw)) = workspace.heap.pop() {
            visits += 1;
            if visits > MAX_LINEAR_VISITS {
                return false;
            }
            let Some(coeff) = workspace.coefficients.remove(&raw) else {
                // Stale heap entry (the key already cancelled or was peeled).
                continue;
            };
            if coeff.is_zero() {
                continue;
            }
            let id = ExprId(raw);

            if arena.op(id) == Op::Add {
                for &child in arena.children_of(id) {
                    match strip_scalar(arena, child) {
                        Some(Stripped::Constant(value)) => {
                            let Some(value) = coeff.mul(value) else {
                                return false;
                            };
                            let Some(sum) = workspace.constant.add(value) else {
                                return false;
                            };
                            workspace.constant = sum;
                        }
                        Some(Stripped::Node(inner, child_scale)) => {
                            let Some(value) = coeff.mul(child_scale) else {
                                return false;
                            };
                            if !add_coefficient(arena, &mut workspace, inner, value) {
                                return false;
                            }
                        }
                        Some(Stripped::Barrier) | None => return false,
                    }
                }
                continue;
            }

            match strip_scalar(arena, id) {
                Some(Stripped::Constant(value)) => {
                    let Some(value) = coeff.mul(value) else {
                        return false;
                    };
                    let Some(sum) = workspace.constant.add(value) else {
                        return false;
                    };
                    workspace.constant = sum;
                }
                Some(Stripped::Node(inner, scale)) => {
                    if inner != id {
                        let Some(value) = coeff.mul(scale) else {
                            return false;
                        };
                        if !add_coefficient(arena, &mut workspace, inner, value) {
                            return false;
                        }
                    } else if is_linear_barrier(arena, id) {
                        return false;
                    } else {
                        let entry = workspace.terminals.entry(raw).or_insert(Rat128::ZERO);
                        let Some(sum) = entry.add(coeff) else {
                            return false;
                        };
                        *entry = sum;
                    }
                }
                Some(Stripped::Barrier) | None => return false,
            }
        }

        workspace.constant.is_zero()
            && workspace.coefficients.values().all(|c| c.is_zero())
            && workspace.terminals.values().all(|c| c.is_zero())
    });
    if result {
        linear_cache_put(uid, epoch, root.0);
    }
    result
}

// ----------------------------------------------------------------------
// Stage 2b: structural monomial power / division
// ----------------------------------------------------------------------

fn max_power(arena: &Arena, root: ExprId, atom_hash: u64) -> u32 {
    let mut memo: HashMap<u32, u32> = HashMap::default();
    let mut stack = vec![(root.0, false)];
    while let Some((raw, expanded)) = stack.pop() {
        if memo.contains_key(&raw) {
            continue;
        }
        let id = ExprId(raw);
        if !expanded {
            stack.push((raw, true));
            for &child in arena.children_of(id) {
                if !memo.contains_key(&child.0) {
                    stack.push((child.0, false));
                }
            }
            continue;
        }
        let value = match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat => 0,
            Op::Sym | Op::Fun | Op::Ext => {
                if arena.meta(id).hash64 == atom_hash {
                    1
                } else {
                    0
                }
            }
            Op::Add => arena
                .children_of(id)
                .iter()
                .map(|child| memo.get(&child.0).copied().unwrap_or(0))
                .min()
                .unwrap_or(0),
            Op::Mul => arena
                .children_of(id)
                .iter()
                .map(|child| memo.get(&child.0).copied().unwrap_or(0))
                .fold(0u32, u32::saturating_add),
            Op::Pow => {
                let children = arena.children_of(id);
                if children.len() == 2 {
                    if let Some(exp) = int_exp(arena, children[1]) {
                        if exp > 0 {
                            let base = memo.get(&children[0].0).copied().unwrap_or(0);
                            (base as u64)
                                .saturating_mul(exp as u64)
                                .min(u32::MAX as u64) as u32
                        } else if arena.meta(id).hash64 == atom_hash {
                            1
                        } else {
                            0
                        }
                    } else if arena.meta(id).hash64 == atom_hash {
                        1
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
        };
        memo.insert(raw, value);
    }
    memo.get(&root.0).copied().unwrap_or(0)
}

/// Exact structural division by one atom, without expanding `Add * Add` or
/// `Pow(Add, k)`.
fn structural_divide(
    arena: &Arena,
    region: RegionKind,
    root: ExprId,
    atom_hash: u64,
    power: u32,
) -> Option<ExprId> {
    if power == 0 {
        return Some(root);
    }
    let mut memo: HashMap<u32, Option<ExprId>> = HashMap::default();
    let mut stack = vec![(root.0, false)];
    while let Some((raw, expanded)) = stack.pop() {
        if memo.contains_key(&raw) {
            continue;
        }
        let id = ExprId(raw);
        if !expanded {
            stack.push((raw, true));
            for &child in arena.children_of(id) {
                if !memo.contains_key(&child.0) {
                    stack.push((child.0, false));
                }
            }
            continue;
        }
        let result = match arena.op(id) {
            Op::Sym | Op::Fun | Op::Ext => {
                if arena.meta(id).hash64 == atom_hash && power == 1 {
                    Some(ExprId::ONE)
                } else {
                    None
                }
            }
            Op::Int | Op::Rat | Op::Zero => None,
            Op::Add => {
                let mut parts = Vec::with_capacity(arena.children_of(id).len());
                let mut ok = true;
                for &child in arena.children_of(id) {
                    match memo.get(&child.0).copied().flatten() {
                        Some(part) => parts.push(part),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    Some(arena.add(region, &parts))
                } else {
                    None
                }
            }
            Op::Mul => {
                let mut remaining = power;
                let mut factors = Vec::with_capacity(arena.children_of(id).len());
                for &child in arena.children_of(id) {
                    if remaining > 0 {
                        let available = max_power(arena, child, atom_hash);
                        let take = available.min(remaining);
                        if take > 0 {
                            match structural_divide(arena, region, child, atom_hash, take) {
                                Some(factor) => {
                                    remaining -= take;
                                    if factor != ExprId::ONE {
                                        factors.push(factor);
                                    } else {
                                        factors.push(ExprId::ONE);
                                    }
                                    continue;
                                }
                                None => return None,
                            }
                        }
                    }
                    factors.push(child);
                }
                if remaining > 0 {
                    None
                } else {
                    Some(arena.mul(region, &factors))
                }
            }
            Op::Pow => {
                let children = arena.children_of(id);
                if children.len() != 2 {
                    return None;
                }
                let exp = int_exp(arena, children[1])?;
                if exp <= 0 {
                    return None;
                }
                let base = children[0];
                if arena.meta(base).hash64 == atom_hash {
                    let exp = u32::try_from(exp).ok()?;
                    if exp >= power {
                        let left = exp - power;
                        Some(if left == 0 {
                            ExprId::ONE
                        } else {
                            arena.pow(region, base, arena.int(region, i64::from(left)))
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        memo.insert(raw, result);
    }
    memo.get(&root.0).copied().flatten()
}

// ----------------------------------------------------------------------
// Stage 3: on-demand MPoly certification
// ----------------------------------------------------------------------

enum MpReduce {
    Zero,
    Reduced { num: ExprId, den: ExprId },
    Coprime,
    Unknown,
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_i128(a, b);
    (a / g).checked_mul(b.abs())
}

/// Exact rational coefficient parts of one `Coeff8`. `None` when the value
/// does not fit the i128 accumulator, in which case content cancellation is
/// skipped (never approximated).
fn coefficient_parts(coeff: Coeff8, big: &zym_core::BigArena) -> Option<(i128, i128)> {
    let value = coeff.to_bigval(big);
    let num = i128::try_from(&value.num).ok()?;
    let den = i128::try_from(&value.den).ok()?;
    Some((num, den))
}

/// Positive rational content `gcd(numerators) / lcm(denominators)`.
fn content_parts(mut values: impl Iterator<Item = (i128, i128)>) -> Option<(i128, i128)> {
    let (first_num, first_den) = values.next()?;
    let mut numerator = first_num.abs();
    let mut denominator = first_den.abs().max(1);
    for (num, den) in values {
        numerator = gcd_i128(numerator, num.abs());
        denominator = lcm_i128(denominator, den.abs().max(1))?;
        if numerator == 0 {
            return None;
        }
    }
    let g = gcd_i128(numerator, denominator);
    Some((numerator / g, (denominator / g).max(1)))
}

fn poly_content_parts(poly: &MPoly, big: &zym_core::BigArena) -> Option<(i128, i128)> {
    content_parts(
        poly.coeffs
            .iter()
            .map(|&coeff| coefficient_parts(coeff, big))
            .collect::<Option<Vec<_>>>()?
            .into_iter(),
    )
}

/// Numeric coefficient of a monomial denominator DAG.
fn monomial_coefficient(arena: &Arena, den: ExprId) -> Option<Coeff8> {
    let big = arena.big_for(region_of(den));
    let mut coefficient = Coeff8::ONE;
    let mut stack = vec![den];
    while let Some(id) = stack.pop() {
        match arena.op(id) {
            Op::Int | Op::Rat => {
                coefficient = coefficient.mul(arena.coeff_of(id)?, big);
            }
            Op::Mul => stack.extend(arena.children_of(id).iter().copied()),
            _ => {}
        }
    }
    Some(coefficient)
}

/// Rebuild `den / divisor` for a monomial denominator whose numeric content
/// is divisible by `divisor`.
fn divide_monomial_content(
    arena: &Arena,
    region: RegionKind,
    den: ExprId,
    divisor: Coeff8,
    big: &zym_core::BigArena,
) -> Option<ExprId> {
    let mut coefficient = Coeff8::ONE;
    let mut factors = Vec::new();
    let mut stack = vec![den];
    while let Some(id) = stack.pop() {
        match arena.op(id) {
            Op::Int | Op::Rat => {
                coefficient = coefficient.mul(arena.coeff_of(id)?, big);
            }
            Op::Mul => stack.extend(arena.children_of(id).iter().copied()),
            _ => factors.push(id),
        }
    }
    let quotient = coefficient.div_exact(divisor, big)?;
    if !quotient.is_one(big) {
        factors.push(arena.intern_int(region, quotient));
    }
    Some(if factors.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(region, &factors)
    })
}

/// Cancel the exact rational content shared by the numerator polynomial and
/// the monomial denominator. Returns `None` when there is no common content
/// or the values exceed the i128 accumulator.
fn divide_common_content(
    arena: &Arena,
    region: RegionKind,
    poly: &MPoly,
    den: ExprId,
) -> Option<(MPoly, ExprId)> {
    let big = arena.big_for(region);
    let (num_num, num_den) = poly_content_parts(poly, big)?;
    let den_coefficient = monomial_coefficient(arena, den)?;
    let (den_num, den_den) = coefficient_parts(den_coefficient, big)?;
    let numerator = gcd_i128(num_num, den_num.abs());
    let denominator = lcm_i128(num_den, den_den.abs())?;
    if numerator == 0 {
        return None;
    }
    let g = gcd_i128(numerator, denominator);
    let numerator = numerator / g;
    let denominator = (denominator / g).max(1);
    if numerator == 1 && denominator == 1 {
        return None;
    }
    let common = Coeff8::from_rat_i128(numerator, denominator, big)?;
    let mut reduced = poly.clone();
    for coeff in &mut reduced.coeffs {
        *coeff = coeff.div(common, big)?;
    }
    let denominator = divide_monomial_content(arena, region, den, common, big)?;
    Some((reduced, denominator))
}

/// Exact, read-only zero test through `MPoly` (no nodes are interned).
fn mpoly_is_zero(arena: &Arena, region: RegionKind, num: ExprId) -> Option<bool> {
    let generators = atom_generators(arena, &[num], region);
    let poly =
        MPoly::from_dag_atoms_in_region(arena, region, num, &generators.gens, PolyOrdering::Lex)
            .ok()?;
    if poly.len() > HIDDEN_ZERO_MPOLY_MAX_TERMS {
        return None;
    }
    Some(poly.is_empty())
}

fn mpoly_reduce(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
    atom_hashes: &[u64],
    atom_lanes: &[u64],
    monomial_den: bool,
) -> MpReduce {
    let generators = atom_generators(arena, &[num, den], region);
    let Ok(poly) =
        MPoly::from_dag_atoms_in_region(arena, region, num, &generators.gens, PolyOrdering::Lex)
    else {
        return MpReduce::Unknown;
    };
    if poly.len() > HIDDEN_ZERO_MPOLY_MAX_TERMS {
        return MpReduce::Unknown;
    }
    if poly.is_empty() {
        return MpReduce::Zero;
    }
    if !monomial_den || atom_hashes.is_empty() {
        // A non-zero polynomial was proven, but the exact divisor analysis
        // only applies to a monomial denominator.
        return MpReduce::Unknown;
    }

    let mut index_by_hash: HashMap<u64, usize> =
        HashMap::with_capacity_and_hasher(generators.gens.len(), Default::default());
    for (index, &generator) in generators.gens.iter().enumerate() {
        index_by_hash.insert(arena.meta(generator).hash64, index);
    }

    let nvars = poly.ctx.nvars;
    let words_per_exp = poly.words_per_exp;
    let mut vars = vec![0u64; nvars];
    let mut candidates: Vec<(u64, usize, u64)> = Vec::new(); // (hash, gen, min exp)
    for (&hash, &lane) in atom_hashes.iter().zip(atom_lanes) {
        if lane != 0 {
            continue;
        }
        let Some(&index) = index_by_hash.get(&hash) else {
            return MpReduce::Unknown;
        };
        let mut minimum = u64::MAX;
        for term in 0..poly.len() {
            poly.ctx.unpack(poly.exps_of(term), &mut vars);
            minimum = minimum.min(vars[index]);
        }
        if minimum == u64::MAX {
            minimum = 0;
        }
        candidates.push((hash, index, minimum));
    }

    let any_positive = candidates.iter().any(|&(_, _, min)| min > 0);
    if !any_positive {
        // Every substituted atom has exponent 0 in every term: exact coprime.
        return MpReduce::Coprime;
    }

    let mut quotient = poly.clone();
    let mut packed = vec![0u64; words_per_exp];
    for &(_, index, minimum) in &candidates {
        if minimum == 0 {
            continue;
        }
        for term in 0..quotient.len() {
            let start = term * words_per_exp;
            packed.copy_from_slice(&quotient.exps[start..start + words_per_exp]);
            quotient.ctx.unpack(&packed, &mut vars);
            vars[index] -= minimum;
            quotient.ctx.pack_into(&vars, &mut packed);
            quotient.exps[start..start + words_per_exp].copy_from_slice(&packed);
        }
    }

    let mut denominator = den;
    for &(hash, _, minimum) in &candidates {
        if minimum == 0 {
            continue;
        }
        let available = max_power(arena, denominator, hash);
        let take = available.min(u32::try_from(minimum).unwrap_or(u32::MAX));
        if take == 0 {
            return MpReduce::Unknown;
        }
        let Some(reduced) = structural_divide(arena, region, denominator, hash, take) else {
            return MpReduce::Unknown;
        };
        denominator = reduced;
    }

    // Cancel the exact rational content shared by `N` and the monomial `D`
    // after the atom powers. Both sides are divided by the same value, so the
    // fraction is unchanged; failure to fit the i128 accumulator leaves the
    // pair as it is.
    let (quotient, denominator) = match divide_common_content(arena, region, &quotient, denominator)
    {
        Some((poly, den)) => (poly, den),
        None => (quotient, denominator),
    };

    let numerator = quotient.to_dag(arena, region, &generators.gens);
    MpReduce::Reduced {
        num: numerator,
        den: denominator,
    }
}

// ----------------------------------------------------------------------
// Denominator shape
// ----------------------------------------------------------------------

/// Collects the generator hashes reachable from `root` without interning a
/// single node. Mirrors `atom_generators`' polynomial boundary: symbols and
/// maximal opaque atoms are leaves; everything else is traversed.
fn collect_atom_hashes(arena: &Arena, root: ExprId) -> HashSet<u64> {
    let mut hashes = HashSet::default();
    let mut seen: HashSet<u32> = HashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        if is_opaque_atom(arena, id) {
            hashes.insert(arena.meta(id).hash64);
            continue;
        }
        match arena.op(id) {
            Op::Sym => {
                hashes.insert(arena.meta(id).hash64);
            }
            Op::Zero | Op::Int | Op::Rat => {}
            _ => stack.extend(arena.children_of(id).iter().copied()),
        }
    }
    hashes
}

fn den_is_monomial(arena: &Arena, den: ExprId, hashes: &HashSet<u64>) -> bool {
    let mut stack = vec![den];
    while let Some(id) = stack.pop() {
        match arena.op(id) {
            Op::Int | Op::Rat => {}
            Op::Sym | Op::Fun | Op::Ext => {
                if !hashes.contains(&arena.meta(id).hash64) {
                    return false;
                }
            }
            Op::Mul => stack.extend(arena.children_of(id).iter().copied()),
            Op::Pow => {
                let children = arena.children_of(id);
                if children.len() != 2 {
                    return false;
                }
                if !matches!(int_exp(arena, children[1]), Some(exp) if exp > 0) {
                    return false;
                }
                if !hashes.contains(&arena.meta(children[0]).hash64) {
                    return false;
                }
            }
            Op::Zero | Op::Add => return false,
        }
    }
    true
}

// ----------------------------------------------------------------------
// Public entry points
// ----------------------------------------------------------------------

/// Resolve a `num/den` pair whose numerator has an unexpanded factor.
pub(super) fn resolve_pair(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
) -> HiddenZero {
    resolve_pair_impl(arena, region, num, den, true)
}

/// Read-only verdict: proves `Zero`/`Coprime` when the probe (plus exact
/// zero certification) suffices, but never performs a reduction that would
/// intern nodes. Used by the no-scratch fast split.
pub(super) fn probe_pair_readonly(arena: &Arena, num: ExprId, den: ExprId) -> HiddenZero {
    resolve_pair_impl(arena, region_of(num), num, den, false)
}

fn resolve_pair_impl(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
    reduce: bool,
) -> HiddenZero {
    let denominator_atoms = collect_atom_hashes(arena, den);
    let monomial_den = den_is_monomial(arena, den, &denominator_atoms);

    let mut atom_hashes: Vec<u64> = if monomial_den {
        denominator_atoms.into_iter().collect()
    } else {
        Vec::new()
    };
    // Deterministic lane order (hash-set iteration order is not).
    atom_hashes.sort_unstable();

    let Ok(summary) = probe(arena, num, &atom_hashes) else {
        return HiddenZero::Unknown;
    };

    if summary.lane0 != 0 {
        if !monomial_den {
            return HiddenZero::Unknown;
        }
        if summary.atom_lanes.iter().all(|&lane| lane != 0) {
            return HiddenZero::Coprime;
        }
        if !reduce {
            return HiddenZero::Unknown;
        }
        match structural_reduce(arena, region, num, den, &atom_hashes, &summary.atom_lanes) {
            HiddenZero::Unknown => {
                // The structural scan cannot see through `Pow(Add, k)`; let
                // the exact MPoly stage decide the monomial divisibility.
                match mpoly_reduce(
                    arena,
                    region,
                    num,
                    den,
                    &atom_hashes,
                    &summary.atom_lanes,
                    monomial_den,
                ) {
                    MpReduce::Zero => HiddenZero::Zero,
                    MpReduce::Reduced { num, den } => HiddenZero::Reduced { num, den },
                    MpReduce::Coprime => HiddenZero::Coprime,
                    MpReduce::Unknown => HiddenZero::Unknown,
                }
            }
            outcome => outcome,
        }
    } else {
        // The probe is zero: gate into the exact stages. A zero image is never
        // a proof of zero by itself.
        if certify_linear_zero(arena, num) {
            return HiddenZero::Zero;
        }
        if !reduce {
            return match mpoly_is_zero(arena, region_of(num), num) {
                Some(true) => HiddenZero::Zero,
                _ => HiddenZero::Unknown,
            };
        }
        match mpoly_reduce(
            arena,
            region,
            num,
            den,
            &atom_hashes,
            &summary.atom_lanes,
            monomial_den,
        ) {
            MpReduce::Zero => HiddenZero::Zero,
            MpReduce::Reduced { num, den } => HiddenZero::Reduced { num, den },
            MpReduce::Coprime => HiddenZero::Coprime,
            MpReduce::Unknown => HiddenZero::Unknown,
        }
    }
}

fn structural_reduce(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
    atom_hashes: &[u64],
    atom_lanes: &[u64],
) -> HiddenZero {
    let mut numerator = num;
    let mut denominator = den;
    let mut reduced = false;
    let mut unresolved = false;

    for (&hash, &lane) in atom_hashes.iter().zip(atom_lanes) {
        if lane != 0 {
            // Non-zero image of `N|_{v = 0}`: v does not divide N.
            continue;
        }
        let available = max_power(arena, numerator, hash);
        if available == 0 {
            // Structural analysis cannot prove non-divisibility; leave the
            // exact path to decide.
            unresolved = true;
            continue;
        }
        let den_power = max_power(arena, denominator, hash);
        let take = available.min(den_power);
        if take == 0 {
            unresolved = true;
            continue;
        }
        let Some(new_numerator) = structural_divide(arena, region, numerator, hash, take) else {
            unresolved = true;
            continue;
        };
        let Some(new_denominator) = structural_divide(arena, region, denominator, hash, take)
        else {
            unresolved = true;
            continue;
        };
        numerator = new_numerator;
        denominator = new_denominator;
        reduced = true;
    }

    if reduced {
        HiddenZero::Reduced {
            num: numerator,
            den: denominator,
        }
    } else if unresolved {
        HiddenZero::Unknown
    } else {
        HiddenZero::Coprime
    }
}

/// Probe-first exact zero test for algebraic expressions.
///
/// Returns:
/// * `Some(true)` when the expression is proven exactly zero (a canonical zero,
///   the linear shell-peeling certificate, or an exact `MPoly` collapse);
/// * `Some(false)` when the 61-bit Mersenne `F_p` probe proves it non-zero (the
///   answer is immediately valid for pure algebraic expressions without
///   transcendental functions);
/// * `None` when a transcendental identity or the `MPoly` budget prevents a
///   decision, and the caller must fall back to `simplify_fast` / `trigsimp`.
///
/// The `F_p` probe is read-only over the base region; scratch nodes created by
/// the flat split are reclaimed by the enclosing [`ScratchScope`].
pub fn is_zero_algebraic_probe(arena: &Arena, root: ExprId) -> Option<bool> {
    match arena.op(root) {
        Op::Zero => return Some(true),
        Op::Int | Op::Rat => return Some(false),
        _ => {}
    }

    // Fast non-zero certificate: a subtree without a denominator in the
    // variable needs no flat split at all. Probing the DAG directly is one
    // linear evaluation, while `as_numer_denom_flat` would distribute every
    // product of sums first (combinatorial on expanded transfer functions).
    let mask = arena.meta(root).feat_mask;
    if mask & FeatFlags::HAS_NON_POS_INT_POW == 0 {
        let has_fun = mask & FeatFlags::HAS_FUN != 0;
        let lane0 = {
            let _scope = ScratchScope::enter(arena);
            probe_lane0(arena, root)
        };
        if let Some(lane0) = lane0 {
            if lane0 != 0 {
                // A non-zero image proves a non-zero polynomial. With
                // transcendental functions present the probe cannot decide an
                // identity, so answer `None` here instead of paying for a
                // second identical probe on the slow path.
                return if has_fun { None } else { Some(false) };
            }
            // A zero image is only a sample hit; fall through to the exact
            // stages.
        }
    }

    // The flat split and the exact stages may intern scratch nodes; reclaim
    // them before returning so a nested call never leaks a scratch generation.
    let _scope = ScratchScope::enter(arena);
    let (numerator, denominator) = as_numer_denom_flat(arena, root);
    if denominator == ExprId::ZERO {
        return None;
    }
    if numerator == ExprId::ZERO {
        return Some(true);
    }

    let lane0 = match probe_lane0(arena, numerator) {
        Some(lane0) => lane0,
        None => return None,
    };
    let has_fun = arena.meta(root).feat_mask & FeatFlags::HAS_FUN != 0;

    if lane0 != 0 {
        if !has_fun {
            // A non-zero image is a proof of a non-zero polynomial.
            return Some(false);
        }
        // Transcendental identities (`sin^2 + cos^2 - 1`) are not visible to
        // the polynomial probe; keep the simplification fallback.
        return None;
    }

    if certify_linear_zero(arena, numerator) {
        return Some(true);
    }

    let region = region_of(numerator);
    let generators = atom_generators(arena, &[numerator], region);
    let poly = MPoly::from_dag_atoms_in_region(
        arena,
        region,
        numerator,
        &generators.gens,
        PolyOrdering::Lex,
    )
    .ok();
    match poly {
        Some(poly) if poly.len() <= HIDDEN_ZERO_MPOLY_MAX_TERMS => {
            if poly.is_empty() {
                Some(true)
            } else if has_fun {
                None
            } else {
                Some(false)
            }
        }
        _ => None,
    }
}

/// Backwards-compatible name for [`is_zero_algebraic_probe`].
///
/// The public [`zym_core::Expr`] facade adds the transcendental fallback when
/// this returns `None`.
pub fn is_zero_symbolic(arena: &Arena, root: ExprId) -> Option<bool> {
    is_zero_algebraic_probe(arena, root)
}
