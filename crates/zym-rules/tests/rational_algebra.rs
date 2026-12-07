//! rational-transform and cancellation regressions.
//!
//! Covers the five rational-function changes: the direct `(num, den)` split in
//! `apart`, denominator deduplication in `together`, the integer fraction-free
//! gcd in the dense `apart` arithmetic, the structural pre-cancellation in
//! `cancel`, and the `num_den` fast paths.

use std::time::{Duration, Instant};

use zym_core::{Arena, ExprId, FunKind, Op, RegionKind, ScratchScope, SymbolId};
use zym_rules::{apart, cancel, expand, is_zero_symbolic, rat_normal, together};

fn b() -> RegionKind {
    RegionKind::Base
}

fn sym(arena: &Arena, name: &str) -> ExprId {
    arena.intern_sym(b(), arena.symbol(name))
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(b(), v)
}

fn rat(arena: &Arena, n: i64, d: i64) -> ExprId {
    arena.rat(b(), n, d)
}

fn add(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.add(b(), args)
}

fn mul(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.mul(b(), args)
}

fn pow(arena: &Arena, base: ExprId, e: ExprId) -> ExprId {
    arena.pow(b(), base, e)
}

fn powi(arena: &Arena, base: ExprId, k: i64) -> ExprId {
    pow(arena, base, int(arena, k))
}

fn inv(arena: &Arena, e: ExprId) -> ExprId {
    powi(arena, e, -1)
}

fn x(arena: &Arena) -> ExprId {
    sym(arena, "x")
}

fn var(arena: &Arena) -> SymbolId {
    arena.symbol("x")
}

/// `(2x^2 + 3x + 4) / ((x-1)^2 (x^2+1))` and its denominator.
fn lowest_terms_rational(arena: &Arena) -> (ExprId, ExprId, ExprId) {
    let x = x(arena);
    let num = add(
        arena,
        &[
            mul(arena, &[int(arena, 2), powi(arena, x, 2)]),
            mul(arena, &[int(arena, 3), x]),
            int(arena, 4),
        ],
    );
    let den = mul(
        arena,
        &[
            powi(arena, add(arena, &[x, int(arena, -1)]), 2),
            add(arena, &[powi(arena, x, 2), int(arena, 1)]),
        ],
    );
    (mul(arena, &[num, inv(arena, den)]), num, den)
}

#[test]
fn together_keeps_a_reduced_rational_at_its_own_degree() {
    let arena = Arena::new(8);
    let (expr, num, den) = lowest_terms_rational(&arena);
    // The denominator is already the factored LCM of itself, so the combined
    // form is the input: no expansion of the denominator, no extra reciprocal.
    assert_eq!(together(&arena, expr), expr);
    // And the split it is built from is degree 2 over degree 4, not 14 over 16.
    let poly_deg = |e: ExprId| -> u64 {
        let gens = [x(&arena)];
        let p = zym_poly::mpoly::MPoly::from_dag(&arena, e, &gens, zym_poly::Ordering::Lex)
            .expect("polynomial");
        p.max_per_var()[0]
    };
    assert_eq!(poly_deg(num), 2);
    assert_eq!(poly_deg(den), 4);
}

#[test]
fn apart_of_a_lowest_terms_rational_matches_the_exact_decomposition() {
    let arena = Arena::new(8);
    let (expr, _, _) = lowest_terms_rational(&arena);
    let xv = x(&arena);
    let xm1 = add(&arena, &[xv, int(&arena, -1)]);
    let xp1sq = add(&arena, &[powi(&arena, xv, 2), int(&arena, 1)]);
    // 9/2/(x-1)^2 - 1/(x-1) + (x - 3/2)/(x^2+1)
    let expected = add(
        &arena,
        &[
            mul(&arena, &[rat(&arena, 9, 2), powi(&arena, xm1, -2)]),
            mul(&arena, &[int(&arena, -1), inv(&arena, xm1)]),
            mul(
                &arena,
                &[add(&arena, &[xv, rat(&arena, -3, 2)]), inv(&arena, xp1sq)],
            ),
        ],
    );
    assert_eq!(apart(&arena, expr, var(&arena)), expected);
}

#[test]
fn together_collects_repeated_denominators_once() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let xm1 = add(&arena, &[x, int(&arena, -1)]);
    let xp1 = add(&arena, &[x, int(&arena, 1)]);
    // `(1 + x)/(x-1) + 1/(x+1)`; the `expand` inside `together` splits the
    // first term into `1/(x-1) + x/(x-1)`, so `x-1` is a denominator three
    // times over while it must stay a first power in the LCM.
    let expr = add(
        &arena,
        &[
            mul(
                &arena,
                &[add(&arena, &[int(&arena, 1), x]), inv(&arena, xm1)],
            ),
            inv(&arena, xp1),
        ],
    );
    // (1+x)(x+1) + x(x+1) + (x-1) over the LCM (x-1)(x+1); the canonical
    // `Add` then collects the two `x` terms, so the numerator is built from
    // the per-denominator products.
    let lcm = mul(&arena, &[xm1, xp1]);
    let expected = mul(
        &arena,
        &[
            add(&arena, &[xp1, mul(&arena, &[x, xp1]), xm1]),
            inv(&arena, lcm),
        ],
    );
    assert_eq!(together(&arena, expr), expected);
    // The combined fraction still equals the input.
    assert_eq!(
        cancel(&arena, arena.sub(b(), together(&arena, expr), expr)),
        ExprId::ZERO
    );
}

#[test]
fn cancel_removes_a_cancelling_product_without_a_polynomial_gcd() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let y = sym(&arena, "y");
    let xp1 = add(&arena, &[x, int(&arena, 1)]);
    let yp2 = add(&arena, &[y, int(&arena, 2)]);
    let prod = mul(&arena, &[xp1, yp2]);
    // A product times the inverse of the *product node* does not fold in the
    // canonical `Mul`; only the top-level factor cancellation sees it.
    let expr = mul(&arena, &[prod, inv(&arena, prod)]);
    assert_eq!(arena.op(expr), Op::Mul);
    assert_eq!(cancel(&arena, expr), ExprId::ONE);

    // Partial cancellation: (x+1)(x+2)/(x+1) -> x+2.
    let xp2 = add(&arena, &[x, int(&arena, 2)]);
    let num = mul(&arena, &[xp1, xp2]);
    let partial = mul(&arena, &[num, inv(&arena, xp1)]);
    assert_eq!(cancel(&arena, partial), xp2);
}

#[test]
fn cancel_structural_pass_handles_non_polynomial_bases() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let s = arena.fun(b(), zym_core::FunKind::Sin, &[x]);
    let c = arena.fun(b(), zym_core::FunKind::Cos, &[x]);
    let prod = mul(&arena, &[s, c]);
    let expr = mul(&arena, &[prod, inv(&arena, prod)]);
    // No polynomial conversion is possible here, so the old path could not
    // reduce this at all.
    assert_eq!(cancel(&arena, expr), ExprId::ONE);
}

#[test]
fn apart_over_a_shared_denominator_matches_the_collected_split() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let xm1 = add(&arena, &[x, int(&arena, -1)]);
    let x2p1 = add(&arena, &[powi(&arena, x, 2), int(&arena, 1)]);
    // `(1+x)/(x-1) + 1/(x^2+1)`: the inner product expands to two terms that
    // share the denominator `x-1`, so a naive product denominator would be
    // degree 9 and the decomposition would have to cancel it back first.
    let shared = add(
        &arena,
        &[
            mul(
                &arena,
                &[add(&arena, &[int(&arena, 1), x]), inv(&arena, xm1)],
            ),
            inv(&arena, x2p1),
        ],
    );
    // 1 + 2/(x-1) + 1/(x^2+1)
    let expected = add(
        &arena,
        &[
            int(&arena, 1),
            mul(&arena, &[int(&arena, 2), inv(&arena, xm1)]),
            inv(&arena, x2p1),
        ],
    );
    let got = apart(&arena, shared, var(&arena));
    assert_eq!(got, expected);
    // Collecting the sum first must not change the decomposition.
    assert_eq!(
        apart(&arena, together(&arena, shared), var(&arena)),
        expected
    );
}

#[test]
fn apart_cancels_an_integer_content_common_factor() {
    let arena = Arena::new(8);
    let x = x(&arena);
    // (2x+2)/((x-1)(x+1)) = 2/(x-1)
    let num = add(&arena, &[mul(&arena, &[int(&arena, 2), x]), int(&arena, 2)]);
    let den = mul(
        &arena,
        &[
            add(&arena, &[x, int(&arena, -1)]),
            add(&arena, &[x, int(&arena, 1)]),
        ],
    );
    let expr = mul(&arena, &[num, inv(&arena, den)]);
    let expected = mul(
        &arena,
        &[
            int(&arena, 2),
            inv(&arena, add(&arena, &[x, int(&arena, -1)])),
        ],
    );
    assert_eq!(apart(&arena, expr, var(&arena)), expected);
}

#[test]
fn cancel_and_together_still_reduce_the_tower_cases() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let cases = [
        inv(&arena, add(&arena, &[powi(&arena, x, 2), int(&arena, -1)])),
        inv(&arena, add(&arena, &[powi(&arena, x, 3), int(&arena, -1)])),
    ];
    for e in cases {
        let t = together(&arena, e);
        assert_eq!(
            cancel(&arena, arena.sub(b(), t, e)),
            ExprId::ZERO,
            "together failed for {e:?}"
        );
        let a = apart(&arena, e, var(&arena));
        assert_eq!(
            cancel(&arena, arena.sub(b(), a, e)),
            ExprId::ZERO,
            "apart failed for {e:?}"
        );
    }
}

#[test]
fn together_merges_a_linear_denominator_with_its_multiple() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let xm1 = add(&arena, &[x, int(&arena, -1)]);
    let xp1 = add(&arena, &[x, int(&arena, 1)]);
    let x2m1 = add(&arena, &[powi(&arena, x, 2), int(&arena, -1)]);
    // 1/(x-1) + 1/(x^2-1) = (x+2)/((x-1)(x+1)): the linear denominator is
    // irreducible by degree, so it is taken without a factorization and still
    // merges with the matching factor of `x^2-1`.
    let expr = add(&arena, &[inv(&arena, xm1), inv(&arena, x2m1)]);
    let expected = mul(
        &arena,
        &[
            add(&arena, &[x, int(&arena, 2)]),
            inv(&arena, mul(&arena, &[xm1, xp1])),
        ],
    );
    assert_eq!(together(&arena, expr), expected);
}

#[test]
fn rat_normal_collapses_a_hidden_zero_numerator_over_a_monomial() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    // `a + b - (a + b)`: the parentheses keep the numerator unexpanded, so
    // the monomial fast path must not declare `(...)/c` coprime.
    let sum = add(&arena, &[a, b]);
    let num = add(&arena, &[a, b, mul(&arena, &[int(&arena, -1), sum])]);
    assert_eq!(arena.op(num), Op::Add, "the numerator stays unexpanded");
    let expr = mul(&arena, &[num, inv(&arena, c)]);
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
    assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
}

fn sub(arena: &Arena, lhs: ExprId, rhs: ExprId) -> ExprId {
    arena.sub(b(), lhs, rhs)
}

fn ratio(arena: &Arena, num: ExprId, den: ExprId) -> ExprId {
    mul(arena, &[num, inv(arena, den)])
}

/// `sum - sum` without letting the canonical `Add` fold it: keep the positive
/// copy as the outer sum's terms and the negative one as a `Mul` factor around
/// the original sum node.
fn hidden_sum_difference(arena: &Arena, sum: ExprId) -> ExprId {
    let mut terms: Vec<ExprId> = if arena.op(sum) == Op::Add {
        arena.children_of(sum).to_vec()
    } else {
        vec![sum]
    };
    terms.push(mul(arena, &[int(arena, -1), sum]));
    add(arena, &terms)
}

fn fun(arena: &Arena, kind: FunKind, arg: ExprId) -> ExprId {
    arena.intern_fun(b(), kind, &[arg])
}

#[test]
fn hidden_zero_with_exact_rational_coefficients() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let third = rat(&arena, 1, 3);
    let minus_third = rat(&arena, -1, 3);
    // `(1/3)(a+b) - a/3 - b/3`: the accumulator must keep exact rationals.
    let num = add(
        &arena,
        &[
            mul(&arena, &[third, add(&arena, &[a, b])]),
            mul(&arena, &[minus_third, a]),
            mul(&arena, &[minus_third, b]),
        ],
    );
    let expr = ratio(&arena, num, c);
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
    assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
}

#[test]
fn hidden_zero_with_transcendental_atoms_cancels_lexically() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let s = fun(&arena, FunKind::Sin, x);
    let co = fun(&arena, FunKind::Cos, x);
    let e = fun(&arena, FunKind::Exp, x);
    let sum = add(&arena, &[s, co]);
    let num = add(&arena, &[s, co, mul(&arena, &[int(&arena, -1), sum])]);
    let expr = ratio(&arena, num, e);
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
    assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
}

#[test]
fn large_linear_hidden_zero_over_three_thousand_ops() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let c = sym(&arena, "c");
    let terms: Vec<ExprId> = (0..3000).map(|i| powi(&arena, x, i)).collect();
    let sum = add(&arena, &terms);
    let num = hidden_sum_difference(&arena, sum);
    let expr = ratio(&arena, num, c);
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
    assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
}

#[test]
fn non_linear_hidden_zero_is_certified_by_mpoly() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let d = sym(&arena, "d");
    let r1 = sym(&arena, "R1");
    let c1 = sym(&arena, "C1");
    let sum = add(&arena, &[a, b, c, d]);
    let fourth = powi(&arena, sum, 4);
    let expanded = expand(&arena, fourth);
    let num = add(&arena, &[expanded, mul(&arena, &[int(&arena, -1), fourth])]);
    let expr = ratio(&arena, num, mul(&arena, &[r1, c1]));
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
    assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
}

#[test]
fn shared_dag_symmetry_scan_is_exact() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let base: Vec<ExprId> = (0..500).map(|i| powi(&arena, x, i)).collect();
    let shared = add(&arena, &base);
    for i in 0..128 {
        let rz = sym(&arena, &format!("Rz{i}"));
        let cz = sym(&arena, &format!("Cz{i}"));
        let den = mul(&arena, &[rz, cz]);
        let zero = ratio(&arena, hidden_sum_difference(&arena, shared), den);
        assert_eq!(rat_normal(&arena, zero), ExprId::ZERO, "zero entry {i}");
        assert_eq!(is_zero_symbolic(&arena, zero), Some(true), "zero entry {i}");

        let mut terms = base.clone();
        terms.push(rz);
        let nonzero = ratio(&arena, add(&arena, &terms), den);
        assert_eq!(
            is_zero_symbolic(&arena, nonzero),
            Some(false),
            "nonzero entry {i}"
        );
        assert_ne!(rat_normal(&arena, nonzero), ExprId::ZERO);
    }
}

#[test]
fn hidden_monomial_factor_is_divided_structurally() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let d = sym(&arena, "d");
    let eighth = powi(&arena, add(&arena, &[a, b]), 8);
    let num = add(
        &arena,
        &[
            mul(&arena, &[c, eighth]),
            mul(&arena, &[c, d, int(&arena, -1)]),
        ],
    );
    let expr = ratio(&arena, num, c);
    let expected = sub(&arena, eighth, d);
    assert_eq!(rat_normal(&arena, expr), expected);
}

#[test]
fn hidden_monomial_factor_inside_a_power_is_certified_exactly() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let c = sym(&arena, "c");
    let sum = add(&arena, &[a, c]);
    let fourth = powi(&arena, sum, 4);
    let a4 = powi(&arena, a, 4);
    let num = sub(&arena, fourth, a4);
    let expr = ratio(&arena, num, c);
    let result = rat_normal(&arena, expr);
    assert_ne!(result, expr, "the hidden c must be cancelled");
    // Exactness: multiplying the quotient by c recovers the numerator.
    let rebuilt = expand(&arena, mul(&arena, &[result, c]));
    let original = expand(&arena, num);
    assert_eq!(rebuilt, original);
    let (_, denominator) = zym_rules::as_numer_denom_flat(&arena, result);
    assert_eq!(denominator, ExprId::ONE, "the quotient is a polynomial");
}

#[test]
fn hidden_monomial_factor_and_content_are_divided() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let c = sym(&arena, "c");
    let sum = add(&arena, &[a, c]);
    let fourth = powi(&arena, sum, 4);
    let a4 = powi(&arena, a, 4);
    let two = int(&arena, 2);
    let minus_two = int(&arena, -2);
    // `2*((a+c)^4 - a^4) / (2c)`: the hidden `c` and the integer content 2
    // must both be divided out of the numerator *and* the denominator.
    let num = add(
        &arena,
        &[mul(&arena, &[two, fourth]), mul(&arena, &[minus_two, a4])],
    );
    let den = mul(&arena, &[two, c]);
    let expr = ratio(&arena, num, den);
    let result = rat_normal(&arena, expr);
    let expected = add(
        &arena,
        &[
            mul(&arena, &[int(&arena, 4), powi(&arena, a, 3)]),
            mul(&arena, &[int(&arena, 6), powi(&arena, a, 2), c]),
            mul(&arena, &[int(&arena, 4), a, powi(&arena, c, 2)]),
            powi(&arena, c, 3),
        ],
    );
    assert_eq!(result, expected, "c and the content 2 are both cancelled");
    let (_, denominator) = zym_rules::as_numer_denom_flat(&arena, result);
    assert_eq!(denominator, ExprId::ONE, "no numeric denominator is left");
}

#[test]
fn coprime_hidden_factor_stays_unexpanded() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let c = sym(&arena, "c");
    let sum = add(&arena, &[a, c]);
    let fourth = powi(&arena, sum, 4);
    let a4 = powi(&arena, a, 4);
    let num = add(
        &arena,
        &[fourth, mul(&arena, &[int(&arena, -1), a4]), int(&arena, 1)],
    );
    let expr = ratio(&arena, num, c);
    assert_eq!(rat_normal(&arena, expr), expr);
}

#[test]
fn ten_symbol_denominator_chunks_across_lanes() {
    let arena = Arena::new(8);
    let v: Vec<ExprId> = (1..=10).map(|i| sym(&arena, &format!("v{i}"))).collect();
    let denominator = mul(&arena, &v);
    let numerator = mul(&arena, &[v[8], add(&arena, &[v[0], v[1]])]);
    let expr = ratio(&arena, numerator, denominator);
    let rest = mul(
        &arena,
        &[v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[9]],
    );
    let expected = ratio(&arena, add(&arena, &[v[0], v[1]]), rest);
    assert_eq!(rat_normal(&arena, expr), expected);
}

/// The release benchmark is the performance gate; unoptimized test builds are
/// roughly 70x slower, so they only enforce a sanity bound. The release
/// numbers are recorded in `docs/perf/batch-r2-hidden-zero-2026-12.md`.
fn assert_probe_budget(label: &str, elapsed: Duration) {
    eprintln!("{label}: {:.3} us", elapsed.as_secs_f64() * 1e6);
    let budget = if cfg!(debug_assertions) {
        Duration::from_millis(50)
    } else {
        Duration::from_millis(1)
    };
    assert!(
        elapsed < budget,
        "{label} took {elapsed:?} (budget {budget:?})"
    );
}

#[test]
fn zero_explosion_coprime_powers_stay_fast() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let d = sym(&arena, "d");
    let e = sym(&arena, "e");
    let f = sym(&arena, "f");
    let g = sym(&arena, "g");
    let h = sym(&arena, "h");

    let fifth = powi(&arena, add(&arena, &[a, b, c, d, e]), 50);
    let expr = ratio(&arena, fifth, mul(&arena, &[f, g, h]));
    let start = Instant::now();
    assert_eq!(is_zero_symbolic(&arena, expr), Some(false));
    assert_probe_budget("power^50 stress", start.elapsed());

    let product = mul(
        &arena,
        &[
            powi(&arena, add(&arena, &[a, b]), 20),
            powi(&arena, add(&arena, &[c, d]), 20),
        ],
    );
    let expr = ratio(&arena, product, mul(&arena, &[e, f]));
    let start = Instant::now();
    assert_eq!(is_zero_symbolic(&arena, expr), Some(false));
    assert_probe_budget("product^20 stress", start.elapsed());
}

#[test]
fn bad_prime_denominator_switches_to_a_fallback_prime() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let p0 = (1i64 << 61) - 1;
    let one_over = rat(&arena, 1, p0);
    let minus_one_over = rat(&arena, -1, p0);
    let num = add(
        &arena,
        &[
            mul(&arena, &[one_over, add(&arena, &[a, b])]),
            mul(&arena, &[minus_one_over, a]),
            mul(&arena, &[minus_one_over, b]),
        ],
    );
    let expr = ratio(&arena, num, c);
    assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
}

#[test]
fn cache_epoch_and_uid_prevent_stale_fingerprints() {
    fn warm(arena: &Arena) {
        let scope = ScratchScope::enter(arena);
        let s1 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s1"));
        let s2 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s2"));
        let expr = add(arena, &[s1, s2]);
        assert_eq!(is_zero_symbolic(arena, expr), Some(false));
        drop(scope);
    }
    fn cold(arena: &Arena) {
        let scope = ScratchScope::enter(arena);
        let s1 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s1"));
        let s2 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s2"));
        let inner = add(arena, &[s1, s2]);
        // Same scratch ids as `warm`, but the outer sum is a hidden zero.
        let num = add(arena, &[s1, s2, mul(arena, &[int(arena, -1), inner])]);
        let c = sym(arena, "c");
        let expr = ratio(arena, num, c);
        assert_eq!(rat_normal(arena, expr), ExprId::ZERO);
        assert_eq!(is_zero_symbolic(arena, expr), Some(true));
        drop(scope);
    }

    let arena = Arena::new(8);
    warm(&arena);
    cold(&arena);

    let other = Arena::new(8);
    warm(&other);
    cold(&other);
}

#[test]
fn cache_epoch_and_uid_hold_in_both_directions() {
    fn warm_zero(arena: &Arena) {
        let scope = ScratchScope::enter(arena);
        let s1 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s1"));
        let s2 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s2"));
        let inner = add(arena, &[s1, s2]);
        let num = add(arena, &[s1, s2, mul(arena, &[int(arena, -1), inner])]);
        let c = sym(arena, "c");
        let expr = ratio(arena, num, c);
        assert_eq!(rat_normal(arena, expr), ExprId::ZERO);
        assert_eq!(is_zero_symbolic(arena, expr), Some(true));
        drop(scope);
    }
    fn cold_nonzero(arena: &Arena) {
        let scope = ScratchScope::enter(arena);
        let s1 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s1"));
        let s2 = arena.intern_sym(RegionKind::Scratch, arena.symbol("s2"));
        let inner = add(arena, &[s1, s2]);
        // Same scratch ids as `warm_zero`, plus a constant: the hidden zero
        // becomes `1`, so a stale zero fingerprint must not leak through.
        let num = add(
            arena,
            &[s1, s2, mul(arena, &[int(arena, -1), inner]), int(arena, 1)],
        );
        let c = sym(arena, "c");
        let expr = ratio(arena, num, c);
        assert_eq!(is_zero_symbolic(arena, expr), Some(false));
        assert_ne!(rat_normal(arena, expr), ExprId::ZERO);
        drop(scope);
    }

    let arena = Arena::new(8);
    warm_zero(&arena);
    cold_nonzero(&arena);

    let other = Arena::new(8);
    warm_zero(&other);
    cold_nonzero(&other);
}

#[test]
fn hidden_zero_pipeline_leaves_no_scratch_nodes() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let sum = add(&arena, &[a, b]);
    let num = hidden_sum_difference(&arena, sum);
    let expr = ratio(&arena, num, c);

    for _ in 0..200 {
        assert_eq!(rat_normal(&arena, expr), ExprId::ZERO);
        assert_eq!(is_zero_symbolic(&arena, expr), Some(true));
        assert_eq!(arena.scratch_node_count(), 0);
        assert_eq!(arena.scratch_ext_count(), 0);
    }
}

#[test]
fn nested_shared_shell_cancels_at_the_outermost_node() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let c = sym(&arena, "c");
    let x_terms: Vec<ExprId> = (0..2500).map(|i| powi(&arena, x, i)).collect();
    let y_terms: Vec<ExprId> = (0..2500).map(|i| powi(&arena, x, 2500 + i)).collect();
    let big_x = add(&arena, &x_terms);
    let big_y = add(&arena, &y_terms);
    let two = int(&arena, 2);
    let minus_two = int(&arena, -2);

    // `2*(X + Y) - 2*X - 2*Y` does not fold structurally: the shared sum is
    // peeled once and the outer coefficients cancel without descending.
    let num = add(
        &arena,
        &[
            mul(&arena, &[two, add(&arena, &[big_x, big_y])]),
            mul(&arena, &[minus_two, big_x]),
            mul(&arena, &[minus_two, big_y]),
        ],
    );
    assert_eq!(rat_normal(&arena, ratio(&arena, num, c)), ExprId::ZERO);

    let half = rat(&arena, 1, 2);
    let minus_half = rat(&arena, -1, 2);
    let num = add(
        &arena,
        &[
            mul(&arena, &[half, add(&arena, &[big_x, big_y])]),
            mul(&arena, &[minus_half, big_x]),
            mul(&arena, &[minus_half, big_y]),
        ],
    );
    assert_eq!(rat_normal(&arena, ratio(&arena, num, c)), ExprId::ZERO);

    // The directly foldable spellings are structurally zero.
    let doubled = mul(&arena, &[two, big_x]);
    assert_eq!(sub(&arena, doubled, doubled), ExprId::ZERO);
    let halved = mul(&arena, &[half, big_x]);
    assert_eq!(sub(&arena, halved, halved), ExprId::ZERO);
}

#[test]
fn mixed_linear_and_non_linear_hidden_zero_hands_off_to_mpoly() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let x_terms: Vec<ExprId> = (0..2500).map(|i| powi(&arena, x, i)).collect();
    let big_x = add(&arena, &x_terms);
    let mut num_terms = x_terms.clone();
    num_terms.push(mul(&arena, &[int(&arena, -1), big_x]));
    num_terms.push(powi(&arena, add(&arena, &[a, b]), 2));
    num_terms.push(mul(&arena, &[int(&arena, -1), powi(&arena, a, 2)]));
    num_terms.push(mul(&arena, &[int(&arena, -2), a, b]));
    num_terms.push(mul(&arena, &[int(&arena, -1), powi(&arena, b, 2)]));
    let num = add(&arena, &num_terms);
    // The linear shell cancels, the non-linear barrier hands off to MPoly.
    assert_eq!(rat_normal(&arena, ratio(&arena, num, c)), ExprId::ZERO);
}

#[test]
fn negative_powers_are_never_skipped_by_the_bypass() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let a = sym(&arena, "a");
    let c = sym(&arena, "c");
    let inv_x = powi(&arena, x, -1);
    let inv_y = powi(&arena, y, -1);

    let sum = add(&arena, &[inv_x, inv_y]);
    let num = add(
        &arena,
        &[inv_x, inv_y, mul(&arena, &[int(&arena, -1), sum])],
    );
    assert_eq!(rat_normal(&arena, ratio(&arena, num, c)), ExprId::ZERO);

    // `(1/x + a)/c` must still flatten both denominators; a bypass that
    // trusted the feat mask would leave `1/x` nested in the numerator.
    let expr = ratio(&arena, add(&arena, &[inv_x, a]), c);
    let (numerator, denominator) = zym_rules::as_numer_denom_flat(&arena, expr);
    assert_ne!(denominator, ExprId::ONE, "the denominator is split out");
    let fraction_bits = zym_core::FeatFlags::HAS_NON_POS_INT_POW;
    assert_eq!(arena.meta(numerator).feat_mask & fraction_bits, 0);
    assert_eq!(arena.meta(denominator).feat_mask & fraction_bits, 0);
    // Exactness: `(1 + a*x)/(x*c)`.
    let expected = add(&arena, &[int(&arena, 1), mul(&arena, &[a, x])]);
    let rebuilt = expand(
        &arena,
        mul(&arena, &[zym_rules::rat_normal(&arena, expr), x, c]),
    );
    assert_eq!(rebuilt, expand(&arena, expected));
}

#[test]
fn cancel_reduces_a_perfect_square_over_one_of_its_roots() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let lin = add(&arena, &[x, int(&arena, 1)]);
    let num = add(
        &arena,
        &[
            powi(&arena, x, 2),
            mul(&arena, &[int(&arena, 2), x]),
            int(&arena, 1),
        ],
    );
    let expr = mul(&arena, &[num, inv(&arena, lin)]);
    let out = cancel(&arena, expr);
    // The trial-division loop strips both powers of (x+1) from the numerator
    // and must restore the single power that the denominator actually had;
    // the old inverse rebuild returned 1/(x+1) instead of x+1.
    assert_eq!(
        is_zero_symbolic(&arena, arena.sub(b(), out, lin)),
        Some(true)
    );
    assert_eq!(arena.scratch_node_count(), 0, "cancel leaked scratch");
}
