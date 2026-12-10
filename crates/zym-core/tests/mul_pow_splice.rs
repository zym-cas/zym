//! `mul` must stay canonical when a merge *splices* a product base.
//!
//! Batch C12d hit `mul produced a non-canonical node` in `canonical.rs` while
//! building `lambda_clm`-style products in `ekv.rs`. The merge loop flattens a
//! product base by pushing its children straight into the merged factor list
//! (`(x*y)^1 -> x*y`) or by collapsing an outer integer power onto it
//! (`(sqrt(x*y))^2 -> x*y`). Those children arrive *after* the sort/merge pass,
//! so one of them can duplicate — or sort before — a factor that was already
//! emitted, leaving `[.., x, x, y]`.
//!
//! The fix iterates the merge until a pass splices nothing. These tests are the
//! fail-before-fix regression: with the loop removed, `mul` panics inside its
//! `debug_assert!(is_canonical)`.

use zym_core::{Arena, ExprId, Op, RegionKind};

const K: RegionKind = RegionKind::Base;

fn sym(a: &Arena, name: &str) -> ExprId {
    let s = a.symbol(name);
    a.intern_sym(K, s)
}

fn int(a: &Arena, v: i64) -> ExprId {
    a.int(K, v)
}

fn mul(a: &Arena, args: &[ExprId]) -> ExprId {
    let id = a.mul(K, args);
    assert!(a.is_canonical(id), "non-canonical mul: {id:?}");
    id
}

fn pow(a: &Arena, base: ExprId, exp: ExprId) -> ExprId {
    let id = a.pow(K, base, exp);
    assert!(a.is_canonical(id), "non-canonical pow: {id:?}");
    id
}

/// The merge key of one factor, mirroring `Arena::factor_key`: an integer
/// exponent makes the *base* the key, any other exponent leaves the whole
/// `Pow` opaque (two half-powers of the same base are *not* mergeable).
fn merge_base(a: &Arena, c: ExprId) -> ExprId {
    if a.op(c) == Op::Pow {
        let ch = a.children_of(c);
        if let Some(co) = a.const_coeff(ch[1]) {
            if a.coeff_is_integer(K, co) {
                return ch[0];
            }
        }
    }
    c
}

/// Merge keys of the factors of `id`.
fn factor_bases(a: &Arena, id: ExprId) -> Vec<ExprId> {
    if a.op(id) != Op::Mul {
        return vec![merge_base(a, id)];
    }
    a.children_of(id)
        .iter()
        .map(|&c| merge_base(a, c))
        .collect()
}

/// A fully merged product has pairwise distinct merge keys. (The final factor
/// order is by factor *id*, which is not the same order as the merge keys, so
/// only distinctness is asserted here; `is_canonical` pins the ordering.)
fn assert_fully_merged(a: &Arena, id: ExprId) {
    let bases = factor_bases(a, id);
    for i in 1..bases.len() {
        for j in 0..i {
            assert!(
                bases[i] != bases[j],
                "two factors share a merge key: {bases:?}"
            );
        }
    }
}

/// Two half-powers of the same product: `(sqrt(x*y))^2` collapses to `x*y`,
/// whose children then duplicate the leading `x`.
#[test]
fn colliding_half_powers_re_merge() {
    let a = Arena::new(4);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));
    let xy = mul(&a, &[x, y]);
    let half = a.rat(K, 1, 2);
    let p = pow(&a, xy, half);

    let out = mul(&a, &[x, p, p]);
    assert!(a.is_canonical(out));
    assert_fully_merged(&a, out);
    assert_eq!(out, mul(&a, &[pow(&a, x, int(&a, 2)), y]));
}

/// The same shape with negative and mixed half-powers.
#[test]
fn colliding_negative_and_mixed_powers_re_merge() {
    let a = Arena::new(4);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));
    let xy = mul(&a, &[x, y]);
    for (i, &(n, d)) in [(1i64, 2i64), (3, 2), (-1, 2), (-3, 2)].iter().enumerate() {
        let p = pow(&a, xy, a.rat(K, n, d));
        // `p * p` doubles the exponent; `p * p^-1` cancels back to the base.
        let out = mul(&a, &[x, p, p]);
        assert!(a.is_canonical(out), "case {i}");
        assert_fully_merged(&a, out);
        let out2 = mul(&a, &[x, p, pow(&a, p, int(&a, -1))]);
        assert!(a.is_canonical(out2), "case {i} cancel");
        assert_fully_merged(&a, out2);
    }
}

/// Integer powers of a product base must merge with an existing plain factor.
#[test]
fn integer_powers_of_a_product_base_merge() {
    let a = Arena::new(4);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));
    let xy = mul(&a, &[x, y]);
    for n in [2i64, 3, 5, -1, -2, -5] {
        let p = pow(&a, xy, int(&a, n));
        let out = mul(&a, &[x, p]);
        assert!(a.is_canonical(out), "n={n}");
        assert_fully_merged(&a, out);
        // Two powers of the same base still merge with each other.
        let q = pow(&a, xy, int(&a, n));
        let out = mul(&a, &[x, p, q]);
        assert!(a.is_canonical(out), "n={n} doubled");
        assert_fully_merged(&a, out);
        // ... and the result must not depend on the argument order.
        assert_eq!(out, mul(&a, &[q, x, p]));
        assert_eq!(out, mul(&a, &[p, q, x]));
    }
    // `x * (x*y)^2 * (x*y)^3` is exactly `x * (x*y)^5`.
    let p2 = pow(&a, xy, int(&a, 2));
    let p3 = pow(&a, xy, int(&a, 3));
    assert_eq!(
        mul(&a, &[x, p2, p3]),
        mul(&a, &[x, pow(&a, xy, int(&a, 5))])
    );
}

/// The exact expression shape that tripped C12d, plus the direct division the
/// `ekv.rs` workaround avoids. Both must be canonical.
#[test]
fn c12d_lambda_clm_vclm_shape_and_direct_division() {
    let a = Arena::new(4);
    let vds = sym(&a, "vds");
    let vclm = sym(&a, "vclm");
    let lam_clm = sym(&a, "lambda_clm");
    let eps = a.float(K, 1e-6);

    let safe_sq = a.add(K, &[pow(&a, vclm, int(&a, 2)), eps]);
    assert!(a.is_canonical(safe_sq));
    let safe = pow(&a, safe_sq, a.rat(K, 1, 2));
    assert!(a.is_canonical(safe));

    // The rationalised ratio `vds * safe / safe_sq` (what `ekv.rs` emits).
    let num = mul(&a, &[vds, safe]);
    let ratio = mul(&a, &[num, pow(&a, safe_sq, int(&a, -1))]);
    assert!(a.is_canonical(ratio));
    assert_fully_merged(&a, ratio);
    let out = mul(&a, &[lam_clm, ratio]);
    assert!(a.is_canonical(out));

    // The direct forms the workaround was avoiding.
    for divisor in [vclm, safe] {
        let direct = mul(&a, &[vds, pow(&a, divisor, int(&a, -1))]);
        assert!(a.is_canonical(direct), "direct division by {divisor:?}");
        assert_fully_merged(&a, direct);
        assert_eq!(direct, mul(&a, &[pow(&a, divisor, int(&a, -1)), vds]));
        // ... and under a further symbolic factor.
        let scaled = mul(&a, &[lam_clm, vds, pow(&a, divisor, int(&a, -1))]);
        assert!(a.is_canonical(scaled));
        assert_fully_merged(&a, scaled);
    }
}

/// Exhaustive sweep over the splice shapes. A fresh arena per combination keeps
/// a panic from poisoning the next case.
#[test]
fn splice_sweep_is_canonical_and_commutative() {
    for (i, &(e0, e1)) in [(1i64, 1i64), (2, 1), (-2, -1), (3, -1), (5, 2)]
        .iter()
        .enumerate()
    {
        for &four in &[false, true] {
            let a = Arena::new(4);
            let (x, y, z) = (sym(&a, "x"), sym(&a, "y"), sym(&a, "z"));
            let xy = mul(&a, &[x, y]);
            let yz = mul(&a, &[y, z]);
            let half = a.rat(K, 1, 2);
            let atoms = [
                x,
                y,
                z,
                pow(&a, x, int(&a, 2)),
                pow(&a, x, int(&a, -1)),
                pow(&a, xy, int(&a, e0)),
                pow(&a, xy, int(&a, e1)),
                pow(&a, yz, int(&a, 3)),
                pow(&a, xy, half),
                pow(&a, xy, a.rat(K, -3, 2)),
                pow(&a, pow(&a, xy, half), int(&a, if four { 2 } else { 3 })),
            ];
            for a0 in atoms {
                for a1 in atoms {
                    for a2 in atoms {
                        let forward = mul(&a, &[a0, a1, a2]);
                        assert!(a.is_canonical(forward), "case {i}/{four}");
                        assert_eq!(forward, mul(&a, &[a2, a1, a0]));
                        assert_eq!(forward, mul(&a, &[a1, a0, a2]));
                        if !four {
                            continue;
                        }
                        for a3 in atoms {
                            let id = mul(&a, &[a0, a1, a2, a3]);
                            assert!(a.is_canonical(id));
                            assert_eq!(id, mul(&a, &[a3, a2, a1, a0]));
                        }
                    }
                }
            }
        }
    }
}
