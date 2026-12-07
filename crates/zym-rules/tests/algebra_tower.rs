//! `factor_expr`, `collect`, `together`, `apart`, and the
//! upgraded solvers.

use zym_core::{Arena, ExprId, RegionKind, SymbolId};
use zym_rules::{
    apart, cancel, collect, expand, factor_expr, solve_expr, solve_inequality, together,
};

fn b() -> RegionKind {
    RegionKind::Base
}

fn sym(arena: &Arena, name: &str) -> ExprId {
    arena.intern_sym(b(), arena.symbol(name))
}

fn x(arena: &Arena) -> ExprId {
    sym(arena, "x")
}

fn pow(arena: &Arena, base: ExprId, e: i64) -> ExprId {
    arena.pow(b(), base, arena.int(b(), e))
}

#[test]
fn factor_expr_cyclotomic_and_multivariate() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let p = arena.sub(b(), pow(&arena, x, 12), arena.int(b(), 1));
    let f = factor_expr(&arena, p);
    let direct = x;
    // x^12 - 1 = (x-1)(x+1)(x^2+1)(x^2+x+1)(x^2-x+1)(x^4-x^2+1)
    let factors = [
        arena.sub(b(), direct, arena.int(b(), 1)),
        arena.add(b(), &[direct, arena.int(b(), 1)]),
        arena.add(b(), &[pow(&arena, direct, 2), arena.int(b(), 1)]),
        arena.add(b(), &[pow(&arena, direct, 2), direct, arena.int(b(), 1)]),
        arena.add(
            b(),
            &[
                pow(&arena, direct, 2),
                arena.neg(b(), direct),
                arena.int(b(), 1),
            ],
        ),
        arena.add(
            b(),
            &[
                pow(&arena, direct, 4),
                arena.neg(b(), pow(&arena, direct, 2)),
                arena.int(b(), 1),
            ],
        ),
    ];
    let expected = arena.mul(b(), &factors);
    assert_eq!(expand(&arena, f), expand(&arena, expected));

    let y = sym(&arena, "y");
    let p = arena.mul(
        b(),
        &[
            pow(&arena, arena.add(b(), &[x, y]), 2),
            arena.sub(b(), x, y),
        ],
    );
    let f = factor_expr(&arena, p);
    assert_eq!(expand(&arena, f), expand(&arena, p));
    // The canonical factored form is (x + y)^2 * (x - y).
    assert_eq!(arena.op(f), zym_core::Op::Mul);
    let ch = arena.children_of(f).to_vec();
    assert_eq!(ch.len(), 2, "{f:?}");
    assert!(ch.iter().any(|c| arena.op(*c) == zym_core::Op::Pow));
}

#[test]
fn factor_expr_opaque_generator() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let sinx = arena.fun(b(), zym_core::FunKind::Sin, &[x]);
    let p = arena.sub(b(), pow(&arena, sinx, 2), arena.int(b(), 1));
    let f = factor_expr(&arena, p);
    // (sin x - 1)(sin x + 1)
    let expected = arena.mul(
        b(),
        &[
            arena.sub(b(), sinx, arena.int(b(), 1)),
            arena.add(b(), &[sinx, arena.int(b(), 1)]),
        ],
    );
    assert_eq!(expand(&arena, f), expand(&arena, expected));
}

#[test]
fn collect_groups_symbolic_coefficients() {
    let arena = Arena::new(8);
    let (x, a, b_, c, d) = (
        x(&arena),
        sym(&arena, "a"),
        sym(&arena, "b"),
        sym(&arena, "c"),
        sym(&arena, "d"),
    );
    // a*x^2 + b*x^2 + c*x + d
    let expr = arena.add(
        b(),
        &[
            arena.mul(b(), &[a, pow(&arena, x, 2)]),
            arena.mul(b(), &[b_, pow(&arena, x, 2)]),
            arena.mul(b(), &[c, x]),
            d,
        ],
    );
    let got = collect(&arena, expr, arena.symbol("x"));
    let expected = arena.add(
        b(),
        &[
            arena.mul(b(), &[arena.add(b(), &[a, b_]), pow(&arena, x, 2)]),
            arena.mul(b(), &[c, x]),
            d,
        ],
    );
    assert_eq!(expand(&arena, got), expand(&arena, expected));
}

#[test]
fn together_and_apart_roundtrip() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let cases = [
        // 1/(x^2 - 1)
        arena.pow(
            b(),
            arena.sub(b(), pow(&arena, x, 2), arena.int(b(), 1)),
            arena.int(b(), -1),
        ),
        // 1/(x^3 - 1)
        arena.pow(
            b(),
            arena.sub(b(), pow(&arena, x, 3), arena.int(b(), 1)),
            arena.int(b(), -1),
        ),
        // (2x^2 + 3x + 4)/((x-1)^2 (x^2+1))
        arena.mul(
            b(),
            &[
                arena.add(
                    b(),
                    &[
                        arena.mul(b(), &[arena.int(b(), 2), pow(&arena, x, 2)]),
                        arena.mul(b(), &[arena.int(b(), 3), x]),
                        arena.int(b(), 4),
                    ],
                ),
                arena.pow(
                    b(),
                    arena.mul(
                        b(),
                        &[
                            pow(&arena, arena.sub(b(), x, arena.int(b(), 1)), 2),
                            arena.add(b(), &[pow(&arena, x, 2), arena.int(b(), 1)]),
                        ],
                    ),
                    arena.int(b(), -1),
                ),
            ],
        ),
    ];
    for e in cases {
        let t = together(&arena, e);
        let t2 = cancel(&arena, arena.sub(b(), t, e));
        assert_eq!(t2, ExprId::ZERO, "together failed");
        let a = apart(&arena, e, arena.symbol("x"));
        let diff = arena.sub(b(), a, e);
        let c = cancel(&arena, diff);
        assert_eq!(c, ExprId::ZERO, "apart failed: {a:?}");
    }
}

// ----------------------------------------------------------------------
// Solver upgrades
// ----------------------------------------------------------------------

fn eval_complex_root(arena: &Arena, expr: ExprId) -> Option<[f64; 2]> {
    let program =
        zym_jit::ir::compile(arena, &[], &[expr], zym_jit::ir::CompileConfig::default()).ok()?;
    let mut out = [[0.0f64, 0.0f64]];
    let mut scratch = vec![[0.0f64, 0.0f64]; program.scratch_len()];
    zym_jit::interp::eval_complex(&program, &[], &mut out, &mut scratch).ok()?;
    Some(out[0])
}

fn poly_value(arena: &Arena, p: ExprId, var: SymbolId, z: [f64; 2]) -> f64 {
    // Compile `p` as a function of the variable and evaluate at `z`.
    let var_expr = arena.intern_sym(b(), var);
    let program = zym_jit::ir::compile(
        arena,
        &[var_expr],
        &[p],
        zym_jit::ir::CompileConfig::default(),
    )
    .expect("compile polynomial");
    let mut out = [[0.0f64, 0.0f64]];
    let mut scratch = vec![[0.0f64, 0.0f64]; program.scratch_len()];
    zym_jit::interp::eval_complex(&program, &[z], &mut out, &mut scratch).expect("eval");
    (out[0][0] * out[0][0] + out[0][1] * out[0][1]).sqrt()
}

#[test]
fn solve_cubic_and_quartic_closed_forms() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let var = arena.symbol("x");

    // x^3 - 1 = (x - 1)(x^2 + x + 1)
    let p = arena.sub(b(), pow(&arena, x, 3), arena.int(b(), 1));
    let roots = solve_expr(&arena, p, var);
    assert_eq!(roots.len(), 3, "{roots:?}");
    for r in &roots {
        let z = eval_complex_root(&arena, *r).expect("radical evaluates");
        let residual = poly_value(&arena, p, var, z);
        assert!(residual < 1e-9, "residual {residual} root {z:?}");
    }

    // Casus irreducibilis: x^3 - 3x + 1 has three real roots.
    let p = arena.add(
        b(),
        &[
            pow(&arena, x, 3),
            arena.mul(b(), &[arena.int(b(), -3), x]),
            arena.int(b(), 1),
        ],
    );
    let roots = solve_expr(&arena, p, var);
    assert_eq!(roots.len(), 3);
    let mut real_count = 0;
    for r in &roots {
        let z = eval_complex_root(&arena, *r).expect("radical evaluates");
        let residual = poly_value(&arena, p, var, z);
        assert!(residual < 1e-8, "residual {residual}");
        if z[1].abs() < 1e-7 {
            real_count += 1;
        }
    }
    assert_eq!(real_count, 3, "three real roots");

    // General cubic with a quadratic term: x^3 + 3x^2 - 2x + 1.
    let p = arena.add(
        b(),
        &[
            pow(&arena, x, 3),
            arena.mul(b(), &[arena.int(b(), 3), pow(&arena, x, 2)]),
            arena.mul(b(), &[arena.int(b(), -2), x]),
            arena.int(b(), 1),
        ],
    );
    let roots = solve_expr(&arena, p, var);
    assert_eq!(roots.len(), 3);
    for r in &roots {
        let z = eval_complex_root(&arena, *r).expect("radical evaluates");
        let residual = poly_value(&arena, p, var, z);
        assert!(residual < 1e-8, "residual {residual}");
    }

    // Quartic x^4 - 5x^2 + 4 = (x-1)(x+1)(x-2)(x+2): all rational.
    let p = arena.add(
        b(),
        &[
            pow(&arena, x, 4),
            arena.mul(b(), &[arena.int(b(), -5), pow(&arena, x, 2)]),
            arena.int(b(), 4),
        ],
    );
    let mut roots = solve_expr(&arena, p, var);
    roots.sort_by_key(|&r| {
        arena
            .coeff_to_i64(b(), arena.coeff_of(r).unwrap())
            .unwrap_or(i64::MAX)
    });
    assert_eq!(
        roots,
        vec![
            arena.int(b(), -2),
            arena.int(b(), -1),
            arena.int(b(), 1),
            arena.int(b(), 2)
        ]
    );
}

#[test]
fn solve_degree_five_emits_rootof() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let var = arena.symbol("x");
    let p = arena.add(
        b(),
        &[pow(&arena, x, 5), arena.neg(b(), x), arena.int(b(), -1)],
    );
    let roots = solve_expr(&arena, p, var);
    assert_eq!(roots.len(), 5, "{roots:?}");
    for r in &roots {
        assert_eq!(
            arena.ext_of(*r).map(|e| e.kind),
            Some(zym_core::ExtKind::RootOf),
            "expected RootOf, got {r:?}"
        );
    }
}

fn interval_endpoints(arena: &Arena, set: ExprId) -> Vec<(ExprId, ExprId, bool, bool)> {
    let mut out = Vec::new();
    let mut stack = vec![set];
    while let Some(id) = stack.pop() {
        if let Some(ext) = arena.ext_of(id) {
            if ext.kind == zym_core::ExtKind::Set {
                match zym_core::SetOp::from_u16(ext.sub) {
                    Some(zym_core::SetOp::Union) => {
                        for &c in arena.children_of(id) {
                            stack.push(c);
                        }
                        continue;
                    }
                    Some(zym_core::SetOp::Interval) => {
                        let ch = arena.children_of(id);
                        let lo = ch[0];
                        let hi = ch[1];
                        let flags = ext.aux_lo;
                        out.push((
                            lo,
                            hi,
                            flags & zym_core::SetOp::INTERVAL_LEFT_OPEN != 0,
                            flags & zym_core::SetOp::INTERVAL_RIGHT_OPEN != 0,
                        ));
                        continue;
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

#[test]
fn solve_inequality_irrational_cubic_and_product() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let var = arena.symbol("x");

    // x^3 - 2 > 0  <=>  x > 2^(1/3)
    let p = arena.sub(b(), pow(&arena, x, 3), arena.int(b(), 2));
    let rel = arena.relation(b(), zym_core::RelOp::Gt, p, arena.int(b(), 0));
    let set = solve_inequality(&arena, rel, var);
    let ivs = interval_endpoints(&arena, set);
    assert_eq!(ivs.len(), 1, "{set:?}");
    let (lo, hi, left_open, _) = ivs[0];
    assert!(left_open);
    assert_eq!(hi, arena.infinity());
    let z = eval_complex_root(&arena, lo).expect("cbrt radical evaluates");
    assert!((z[0] - 2f64.cbrt()).abs() < 1e-9, "{z:?}");

    // (x^2 - 2)(x - 3) < 0  <=>  (-inf, -sqrt 2) u (sqrt 2, 3)
    let p = arena.mul(
        b(),
        &[
            arena.sub(b(), pow(&arena, x, 2), arena.int(b(), 2)),
            arena.sub(b(), x, arena.int(b(), 3)),
        ],
    );
    let rel = arena.relation(b(), zym_core::RelOp::Lt, p, arena.int(b(), 0));
    let set = solve_inequality(&arena, rel, var);
    let mut ivs = interval_endpoints(&arena, set);
    ivs.sort_by(|a, b| {
        let av = if a.0 == arena.neg_infinity() {
            f64::NEG_INFINITY
        } else {
            eval_complex_root(&arena, a.0)
                .map(|z| z[0])
                .unwrap_or(f64::NAN)
        };
        let bv = if b.0 == arena.neg_infinity() {
            f64::NEG_INFINITY
        } else {
            eval_complex_root(&arena, b.0)
                .map(|z| z[0])
                .unwrap_or(f64::NAN)
        };
        av.total_cmp(&bv)
    });
    assert_eq!(ivs.len(), 2, "{set:?}");
    assert_eq!(ivs[0].0, arena.neg_infinity());
    let z1 = eval_complex_root(&arena, ivs[0].1).expect("sqrt2");
    assert!((z1[0] + 2f64.sqrt()).abs() < 1e-9, "{z1:?}");
    let z2 = eval_complex_root(&arena, ivs[1].0).expect("sqrt2");
    assert!((z2[0] - 2f64.sqrt()).abs() < 1e-9, "{z2:?}");
    let z3 = eval_complex_root(&arena, ivs[1].1).expect("3");
    assert!((z3[0] - 3.0).abs() < 1e-12, "{z3:?}");
}

#[test]
fn solve_inequality_degree_five_uses_rootof() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let var = arena.symbol("x");
    let p = arena.add(
        b(),
        &[pow(&arena, x, 5), arena.neg(b(), x), arena.int(b(), -1)],
    );
    let rel = arena.relation(b(), zym_core::RelOp::Lt, p, arena.int(b(), 0));
    let set = solve_inequality(&arena, rel, var);
    let ivs = interval_endpoints(&arena, set);
    assert_eq!(ivs.len(), 1, "{set:?}");
    assert_eq!(ivs[0].0, arena.neg_infinity());
    assert_eq!(
        arena.ext_of(ivs[0].1).map(|e| e.kind),
        Some(zym_core::ExtKind::RootOf),
        "irrational quintic endpoint must be RootOf"
    );
}

// ----------------------------------------------------------------------
// Closed-form quartic roots through the public solver
// ----------------------------------------------------------------------

fn build_poly_expr(arena: &Arena, coeffs: &[i64]) -> ExprId {
    let xv = x(arena);
    let terms: Vec<ExprId> = coeffs
        .iter()
        .enumerate()
        .filter(|(_, &c)| c != 0)
        .map(|(e, &c)| {
            let ce = arena.int(b(), c);
            match e {
                0 => ce,
                1 => arena.mul(b(), &[ce, xv]),
                _ => arena.mul(b(), &[ce, pow(arena, xv, e as i64)]),
            }
        })
        .collect();
    arena.add(b(), &terms)
}

/// Regression for F1: every quartic root returned by `solve_expr` must be a
/// true root under complex evaluation, and all Vieta identities must hold.
#[test]
fn solve_quartic_closed_form_residuals_and_vieta() {
    let arena = Arena::new(8);
    let var = arena.symbol("x");
    // All cases have four distinct roots, so the solver returns four entries.
    let cases: &[(&str, &[i64], usize)] = &[
        ("4real_casus", &[1, -4, -4, 1, 1], 4),
        ("biquadratic_4real", &[4, 0, -5, 0, 1], 4),
        ("biquadratic_4complex", &[1, 0, 0, 0, 1], 0),
        ("2real_2complex", &[-1, -1, 0, 1, 1], 2),
        ("4complex_phi5", &[1, 1, 1, 1, 1], 0),
        ("nonmonic_4real", &[2, 2, -8, -8, 2], 4),
        ("nonmonic_4complex", &[2, -3, 5, -7, 11], 0),
        ("2real_2complex_distinct", &[-5, -2, 4, 2, 1], 2),
    ];
    for &(label, coeffs, real_count) in cases {
        let deg = coeffs.len() - 1;
        let p = build_poly_expr(&arena, coeffs);
        let roots = solve_expr(&arena, p, var);
        assert_eq!(roots.len(), deg, "{label}: root count");
        let lead = coeffs[deg] as f64;
        let mut sum = [0.0f64, 0.0];
        let mut prod = [1.0f64, 0.0];
        let mut real_roots = 0usize;
        for (i, &r) in roots.iter().enumerate() {
            let z = eval_complex_root(&arena, r)
                .unwrap_or_else(|| panic!("{label}: root {i} did not evaluate"));
            let mag = poly_value(&arena, p, var, z);
            assert!(mag < 1e-10, "{label}: root {i} residual {mag} at {z:?}");
            sum = [sum[0] + z[0], sum[1] + z[1]];
            prod = [
                prod[0] * z[0] - prod[1] * z[1],
                prod[0] * z[1] + prod[1] * z[0],
            ];
            if z[1].abs() < 1e-7 * z[0].abs().max(1.0) {
                real_roots += 1;
            }
        }
        assert_eq!(real_roots, real_count, "{label}: real root count");
        let expected_sum = -(coeffs[deg - 1] as f64) / lead;
        assert!(
            (sum[0] - expected_sum).abs() <= 1e-9 * expected_sum.abs().max(1.0)
                && sum[1].abs() <= 1e-8,
            "{label}: sum {sum:?} != {expected_sum}"
        );
        let expected_prod = if deg % 2 == 0 {
            coeffs[0] as f64 / lead
        } else {
            -(coeffs[0] as f64) / lead
        };
        assert!(
            (prod[0] - expected_prod).abs() <= 1e-8 * expected_prod.abs().max(1.0)
                && prod[1].abs() <= 1e-8,
            "{label}: product {prod:?} != {expected_prod}"
        );
    }
}

// ----------------------------------------------------------------------
// Leak regressions: rewrite entry points must not grow `base_big`
// ----------------------------------------------------------------------

#[test]
fn factor_expr_apart_and_inequalities_do_not_grow_base_big() {
    let arena = Arena::new(8);
    let xv = x(&arena);
    let yv = sym(&arena, "y");
    let mut factor_inputs = Vec::new();
    let mut apart_inputs = Vec::new();
    let mut relations = Vec::new();
    let den = arena.mul(
        b(),
        &[
            pow(&arena, arena.add(b(), &[xv, arena.int(b(), -1)]), 2),
            arena.add(b(), &[pow(&arena, xv, 2), arena.int(b(), 1)]),
        ],
    );
    for k in 0..200i64 {
        factor_inputs.push(arena.mul(
            b(),
            &[
                arena.sub(b(), pow(&arena, xv, 2), pow(&arena, yv, 2)),
                arena.add(b(), &[xv, yv, arena.int(b(), k)]),
            ],
        ));
        apart_inputs.push(arena.mul(
            b(),
            &[
                arena.add(b(), &[xv, arena.int(b(), k)]),
                arena.pow(b(), den, arena.int(b(), -1)),
            ],
        ));
        relations.push(arena.relation(
            b(),
            zym_core::RelOp::Lt,
            pow(&arena, xv, 2),
            arena.add(b(), &[arena.int(b(), 4), arena.int(b(), k)]),
        ));
    }
    let before = arena.base_big.len();
    for &e in &factor_inputs {
        std::hint::black_box(factor_expr(&arena, e));
    }
    assert_eq!(arena.base_big.len(), before, "factor_expr appended BigVals");
    for &e in &apart_inputs {
        std::hint::black_box(apart(&arena, e, arena.symbol("x")));
    }
    assert_eq!(arena.base_big.len(), before, "apart appended BigVals");
    for &r in &relations {
        std::hint::black_box(solve_inequality(&arena, r, arena.symbol("x")));
    }
    assert_eq!(
        arena.base_big.len(),
        before,
        "solve_inequality appended BigVals"
    );
}

#[test]
fn solve_rational_equation_factors_the_numerator_and_excludes_denominator_zeros() {
    let arena = Arena::new(8);
    let x = x(&arena);
    let var = arena.symbol("x");
    // 2*x/(x+2) - 1 = (x-2)/(x+2): the numerator gives x = 2, and the
    // denominator zero x = -2 is not a root anyway.
    let inv = arena.pow(
        b(),
        arena.add(b(), &[x, arena.int(b(), 2)]),
        arena.int(b(), -1),
    );
    let expr = arena.sub(
        b(),
        arena.mul(b(), &[arena.int(b(), 2), x, inv]),
        arena.int(b(), 1),
    );
    let roots = solve_expr(&arena, expr, var);
    assert_eq!(roots.len(), 1, "roots {roots:?}");
    let residual = zym_rules::subs(&arena, expr, &[(var, roots[0])]);
    assert!(
        cancel(&arena, residual) == ExprId::ZERO,
        "residual {residual:?}"
    );

    // x + 1/x - 1 = (x^2 - x + 1)/x: two complex roots, no x = 0 artifact.
    let expr = arena.add(
        b(),
        &[x, arena.pow(b(), x, arena.int(b(), -1)), arena.int(b(), -1)],
    );
    let roots = solve_expr(&arena, expr, var);
    assert_eq!(roots.len(), 2, "roots {roots:?}");
    for root in roots {
        let residual = zym_rules::subs(&arena, expr, &[(var, root)]);
        let residual = cancel(&arena, residual);
        assert!(residual == ExprId::ZERO, "residual {residual:?}");
    }
    assert_eq!(arena.scratch_node_count(), 0, "solve leaked scratch");
}
