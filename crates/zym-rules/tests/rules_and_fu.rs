//! Fu trig identities, 45-pattern trigsimp,
//! AC matching, algebra bridge, differentiation + JIT Jacobian, numerical
//! fingerprinting and solver routing.

use zym_core::{Arena, ExprId, FunKind, RegionKind, SymbolId};
use zym_rules::*;

fn sym(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(RegionKind::Base, v)
}

fn rat(arena: &Arena, n: i64, d: i64) -> ExprId {
    arena.rat(RegionKind::Base, n, d)
}

fn add(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.add(RegionKind::Base, args)
}

fn mul(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.mul(RegionKind::Base, args)
}

fn pow(arena: &Arena, b: ExprId, e: ExprId) -> ExprId {
    arena.pow(RegionKind::Base, b, e)
}

fn powi(arena: &Arena, b: ExprId, k: i64) -> ExprId {
    pow(arena, b, int(arena, k))
}

fn fun(arena: &Arena, k: FunKind, x: ExprId) -> ExprId {
    arena.fun(RegionKind::Base, k, &[x])
}

fn neg(arena: &Arena, x: ExprId) -> ExprId {
    arena.neg(RegionKind::Base, x)
}

fn sin(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Sin, x)
}

fn cos(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Cos, x)
}

fn tan(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Tan, x)
}

fn cot(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Cot, x)
}

fn sec(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Sec, x)
}

fn csc(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Csc, x)
}

fn tw(arena: &Arena, x: ExprId) -> ExprId {
    mul(arena, &[int(arena, 2), x])
}

// ----------------------------------------------------------------------
// Canonical identities & Fu trig suite
// ----------------------------------------------------------------------

#[test]
fn fu_pythagorean_identity() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = add(
        &arena,
        &[
            powi(&arena, sin(&arena, x), 2),
            powi(&arena, cos(&arena, x), 2),
        ],
    );
    assert_eq!(fu(&arena, lhs), int(&arena, 1));
}

#[test]
fn fu_sec_tan_identity() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = add(
        &arena,
        &[
            powi(&arena, sec(&arena, x), 2),
            neg(&arena, powi(&arena, tan(&arena, x), 2)),
        ],
    );
    assert_eq!(fu(&arena, lhs), int(&arena, 1));
    assert_eq!(trigsimp(&arena, lhs), int(&arena, 1));
}

#[test]
fn fu_cos_addition() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let lhs = add(
        &arena,
        &[
            mul(&arena, &[cos(&arena, x), cos(&arena, y)]),
            neg(&arena, mul(&arena, &[sin(&arena, x), sin(&arena, y)])),
        ],
    );
    let expected = cos(&arena, add(&arena, &[x, y]));
    assert_eq!(fu(&arena, lhs), expected);
}

#[test]
fn fu_half_angle_ratio() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = mul(
        &arena,
        &[
            sin(&arena, tw(&arena, x)),
            pow(
                &arena,
                mul(&arena, &[int(&arena, 2), cos(&arena, x)]),
                int(&arena, -1),
            ),
        ],
    );
    let expected = sin(&arena, x);
    assert_eq!(fu(&arena, lhs), expected);
}

#[test]
fn fu_tr14_artifact() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = mul(
        &arena,
        &[
            add(&arena, &[cos(&arena, x), int(&arena, -1)]),
            add(&arena, &[cos(&arena, x), int(&arena, 1)]),
        ],
    );
    let expected = neg(&arena, powi(&arena, sin(&arena, x), 2));
    assert_eq!(fu(&arena, lhs), expected);
    assert_eq!(simplify(&arena, lhs), expected);
}

#[test]
fn fu_morrie_law() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = mul(
        &arena,
        &[
            cos(&arena, x),
            cos(&arena, tw(&arena, x)),
            cos(&arena, mul(&arena, &[int(&arena, 4), x])),
        ],
    );
    let sin8x = sin(&arena, mul(&arena, &[int(&arena, 8), x]));
    let expected = mul(
        &arena,
        &[
            rat(&arena, 1, 8),
            sin8x,
            pow(&arena, sin(&arena, x), int(&arena, -1)),
        ],
    );
    assert_eq!(fu(&arena, lhs), expected);
}

#[test]
fn fu_special_angles() {
    let arena = Arena::new(8);
    let pi = sym(&arena, "pi");
    let arg6 = mul(&arena, &[rat(&arena, 1, 6), pi]);
    let arg3 = mul(&arena, &[rat(&arena, 1, 3), pi]);
    let arg4 = mul(&arena, &[rat(&arena, 1, 4), pi]);
    assert_eq!(fu(&arena, sin(&arena, arg6)), rat(&arena, 1, 2));
    assert_eq!(fu(&arena, cos(&arena, arg3)), rat(&arena, 1, 2));
    assert_eq!(fu(&arena, tan(&arena, arg4)), int(&arena, 1));
}

#[test]
fn trigsimp_csc_cot_identity() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let lhs = add(
        &arena,
        &[
            powi(&arena, csc(&arena, x), 2),
            neg(&arena, powi(&arena, cot(&arena, x), 2)),
        ],
    );
    assert_eq!(trigsimp(&arena, lhs), int(&arena, 1));
}

#[test]
fn trigsimp_ratio_and_quotients() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let ratio = mul(
        &arena,
        &[sin(&arena, x), pow(&arena, cos(&arena, x), int(&arena, -1))],
    );
    assert_eq!(trigsimp(&arena, ratio), tan(&arena, x));

    let csc_ratio = mul(&arena, &[sin(&arena, x), csc(&arena, x)]);
    assert_eq!(trigsimp(&arena, csc_ratio), int(&arena, 1));
}

// ----------------------------------------------------------------------
// AC pattern matcher
// ----------------------------------------------------------------------

fn pattern_sum_wildcards(n: u16) -> Pattern {
    Pattern::add((0..n).map(Pattern::wild).collect())
}

#[test]
fn ac_matcher_commutative_associative_wildcards() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let z = sym(&arena, "z");
    let sum = add(&arena, &[x, y, z]);
    // `Wild0 + y` against x + y + z: the wildcard must collect {x, z}.
    let pat = Pattern::add(vec![Pattern::wild(0), Pattern::lit(y)]);
    let binds = match_pattern(&arena, &pat, sum, 512).expect("AC match");
    assert_eq!(binds.len(), 1);
    assert!(expr_eq(&arena, binds[0].1, add(&arena, &[x, z])));

    // Product matching: x * y * z against Wild0 * z.
    let prod = mul(&arena, &[x, y, z]);
    let ppat = Pattern::mul(vec![Pattern::wild(0), Pattern::lit(z)]);
    let pb = match_pattern(&arena, &ppat, prod, 512).expect("product match");
    assert!(expr_eq(&arena, pb[0].1, mul(&arena, &[x, y])));
}

#[test]
fn ac_matcher_restrictions_and_backtracking() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let two = int(&arena, 2);
    let sum = add(&arena, &[x, y, two]);
    let sym_x = arena.symbol("x");
    let sym_y = arena.symbol("y");

    // FreeOf(x): the restricted wildcard must avoid x.
    let pat = Pattern::add(vec![
        Pattern::wild_with(0, WildRestriction::FreeOf(sym_x)),
        Pattern::wild(1),
    ]);
    let binds = match_pattern(&arena, &pat, sum, 1024).expect("free-of match");
    let b0 = binds.iter().find(|(s, _)| *s == 0).expect("slot 0").1;
    assert!(free_of(&arena, b0, sym_x));

    // Constant wildcard must bind the numeric term.
    let cpat = Pattern::add(vec![
        Pattern::wild_with(0, WildRestriction::Constant),
        Pattern::wild(1),
    ]);
    let cb = match_pattern(&arena, &cpat, sum, 1024).expect("constant match");
    let c0 = cb.iter().find(|(s, _)| *s == 0).expect("slot 0").1;
    assert_eq!(c0, two);

    // Checkpoint/rollback truncates only the inner bindings.
    let mut stack = MatchStack::new();
    let outer = stack.checkpoint();
    stack.push_bind(0, x);
    let inner = stack.checkpoint();
    stack.push_bind(1, y);
    assert_eq!(stack.len(), 2);
    stack.rollback(inner);
    assert_eq!(stack.len(), 1);
    assert_eq!(stack.get(0), Some(x));
    stack.rollback(outer);
    assert!(stack.is_empty());
    let _ = sym_y;
}

#[test]
fn ac_matcher_backtracking_literal_placement() {
    let arena = Arena::new(8);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let d = sym(&arena, "d");
    let sum = add(&arena, &[a, b, c, d]);
    // Two fixed literals in reverse canonical order force backtracking before
    // the wildcard can take the remaining pair.
    let pat = Pattern::add(vec![Pattern::lit(d), Pattern::wild(0), Pattern::lit(a)]);
    let binds = match_pattern(&arena, &pat, sum, 2048).expect("literal backtracking match");
    let w = binds.iter().find(|(s, _)| *s == 0).expect("slot 0").1;
    assert!(expr_eq(&arena, w, add(&arena, &[b, c])));
}

#[test]
fn ac_matcher_budget_terminates_wide_nodes() {
    let arena = Arena::new(8);
    let mut terms = Vec::new();
    for i in 0..400 {
        terms.push(sym(&arena, &format!("v{i}")));
    }
    let wide = add(&arena, &terms);
    let pat = pattern_sum_wildcards(3);
    assert!(match_pattern(&arena, &pat, wide, 1).is_none());
    // With a sufficient budget the same search succeeds.
    assert!(match_pattern(&arena, &pat, wide, 4096).is_some());

    let wide_mul = mul(&arena, &terms);
    let mpat = Pattern::mul(vec![Pattern::wild(0), Pattern::wild(1), Pattern::wild(2)]);
    assert!(match_pattern(&arena, &mpat, wide_mul, 1).is_none());
    assert!(match_pattern(&arena, &mpat, wide_mul, 4096).is_some());
}

#[test]
fn sub_slice_iterator_enumerates_contiguous_groups() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let terms = [x, y];
    let used = [false, false];
    let got: Vec<(usize, usize)> = SubSliceIterator::new(&terms, &used, 1).collect();
    assert_eq!(got, vec![(0, 1), (1, 2)]);
    let got2: Vec<(usize, usize)> = SubSliceIterator::new(&terms, &used, 0).collect();
    assert_eq!(got2, vec![(0, 1), (0, 2), (1, 2)]);
}

#[test]
fn replace_all_rewrites_thousand_term_sum() {
    let arena = Arena::new(16);
    let mut terms = Vec::new();
    for i in 0..1000 {
        terms.push(mul(
            &arena,
            &[int(&arena, i as i64 + 1), sym(&arena, &format!("t{i}"))],
        ));
    }
    let sum = add(&arena, &terms);
    // Rewrite every two-term wildcard split into a product; one bottom-up
    // round has to visit all 1000 terms without stack recursion.
    let pat = Pattern::add(vec![Pattern::wild(0), Pattern::wild(1)]);
    let out = replace_all(
        &arena,
        RegionKind::Scratch,
        sum,
        &pat,
        |arena, region, binds| {
            let a = binds[0].1;
            let b = binds[1].1;
            arena.mul(region, &[a, b])
        },
        1,
    );
    let _ = arena.promote_to_base(out);
}

// ----------------------------------------------------------------------
// Algebra bridge
// ----------------------------------------------------------------------

#[test]
fn cancel_difference_of_squares() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let num = add(
        &arena,
        &[powi(&arena, x, 2), neg(&arena, powi(&arena, y, 2))],
    );
    let den = add(&arena, &[x, neg(&arena, y)]);
    let expr = mul(&arena, &[num, pow(&arena, den, int(&arena, -1))]);
    assert_eq!(cancel(&arena, expr), add(&arena, &[x, y]));
}

#[test]
fn cancel_multivariate_difference_of_cubes() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let num = add(
        &arena,
        &[powi(&arena, x, 3), neg(&arena, powi(&arena, y, 3))],
    );
    let den = add(&arena, &[x, neg(&arena, y)]);
    let expr = mul(&arena, &[num, pow(&arena, den, int(&arena, -1))]);
    let expected = add(
        &arena,
        &[powi(&arena, x, 2), mul(&arena, &[x, y]), powi(&arena, y, 2)],
    );
    assert_eq!(cancel(&arena, expr), expected);
}

#[test]
fn factor_squarefree_recovers_perfect_square() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let expr = add(
        &arena,
        &[
            powi(&arena, x, 2),
            neg(&arena, mul(&arena, &[int(&arena, 2), x, y])),
            powi(&arena, y, 2),
        ],
    );
    let d = add(&arena, &[x, neg(&arena, y)]);
    assert_eq!(factor_squarefree_expr(&arena, expr), powi(&arena, d, 2));
}

#[test]
fn expand_distributes_products() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let expr = mul(
        &arena,
        &[
            add(&arena, &[x, int(&arena, 1)]),
            add(&arena, &[y, int(&arena, 1)]),
        ],
    );
    let expected = add(&arena, &[mul(&arena, &[x, y]), x, y, int(&arena, 1)]);
    assert_eq!(expand(&arena, expr), expected);
}

// ----------------------------------------------------------------------
// Differentiation + JIT Jacobian
// ----------------------------------------------------------------------

#[test]
fn jacobian_matches_central_differences() {
    let arena = Arena::new(16);
    let names = ["u", "v", "w", "p", "q"];
    let vars: Vec<SymbolId> = names.iter().map(|n| arena.symbol(n)).collect();
    let xs: Vec<ExprId> = names.iter().map(|n| sym(&arena, n)).collect();
    let (u, v, w, p, q) = (xs[0], xs[1], xs[2], xs[3], xs[4]);

    // f = u*v + sin(u*w) + exp(0.3*p) - log(q + 3) + w^3 + tanh(u + q)
    let f = add(
        &arena,
        &[
            mul(&arena, &[u, v]),
            sin(&arena, mul(&arena, &[u, w])),
            fun(&arena, FunKind::Exp, mul(&arena, &[rat(&arena, 3, 10), p])),
            neg(
                &arena,
                fun(&arena, FunKind::Log, add(&arena, &[q, int(&arena, 3)])),
            ),
            powi(&arena, w, 3),
            fun(&arena, FunKind::Tanh, add(&arena, &[u, q])),
        ],
    );

    let jac = jacobian(&arena, &[f], &vars);
    assert_eq!(jac.len(), 1);
    assert_eq!(jac[0].len(), 5);
    let flat: Vec<ExprId> = jac[0].clone();

    let f_prog =
        zym_jit::CompiledProgram::compile(&arena, &xs, &[f], zym_jit::CompileConfig::default())
            .expect("compile f");
    let j_prog =
        zym_jit::CompiledProgram::compile(&arena, &xs, &flat, zym_jit::CompileConfig::default())
            .expect("compile jacobian");

    let point = [0.37f64, 0.83, 1.21, 0.64, 0.52];
    let mut f_out = [0.0f64; 1];
    f_prog.eval_point(&point, &mut f_out).unwrap();
    let mut j_out = [0.0f64; 5];
    j_prog.eval_point(&point, &mut j_out).unwrap();

    let h = 1e-6;
    for i in 0..5 {
        let mut plus = point;
        let mut minus = point;
        plus[i] += h;
        minus[i] -= h;
        let mut fp = [0.0f64; 1];
        let mut fm = [0.0f64; 1];
        f_prog.eval_point(&plus, &mut fp).unwrap();
        f_prog.eval_point(&minus, &mut fm).unwrap();
        let fd = (fp[0] - fm[0]) / (2.0 * h);
        let scale = fd.abs().max(j_out[i].abs()).max(1.0);
        assert!(
            (fd - j_out[i]).abs() <= 1e-8 * scale,
            "d/d{} mismatch: jit {} vs finite diff {}",
            names[i],
            j_out[i],
            fd
        );
    }
}

// ----------------------------------------------------------------------
// Numerical fingerprinting
// ----------------------------------------------------------------------

#[test]
fn fingerprint_catches_trig_identity_and_rejects_variants() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let var = [arena.symbol("x")];
    let sin2x = sin(&arena, tw(&arena, x));
    let doubled = mul(&arena, &[int(&arena, 2), sin(&arena, x), cos(&arena, x)]);
    assert!(probably_equal(&arena, sin2x, doubled, &var));
    let shifted = add(&arena, &[doubled, int(&arena, 1)]);
    assert!(!probably_equal(&arena, sin2x, shifted, &var));
    let diff = add(&arena, &[sin2x, neg(&arena, doubled)]);
    assert!(!is_definitely_nonzero(&arena, diff, &var));
    assert!(is_definitely_nonzero(&arena, shifted, &var));
}

#[test]
fn fingerprint_modular_check_for_polynomials() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let vars = [arena.symbol("x"), arena.symbol("y")];
    let lhs = add(
        &arena,
        &[powi(&arena, x, 2), neg(&arena, powi(&arena, y, 2))],
    );
    let rhs = mul(
        &arena,
        &[add(&arena, &[x, y]), add(&arena, &[x, neg(&arena, y)])],
    );
    assert!(probably_equal(&arena, lhs, rhs, &vars));
    let wrong = add(&arena, &[rhs, int(&arena, 1)]);
    assert!(!probably_equal(&arena, lhs, wrong, &vars));
}

// ----------------------------------------------------------------------
// Solvers
// ----------------------------------------------------------------------

#[test]
fn solve_linear_quadratic_and_cubic() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let var = arena.symbol("x");

    let lin = add(
        &arena,
        &[mul(&arena, &[int(&arena, 2), x]), int(&arena, -6)],
    );
    assert_eq!(solve_expr(&arena, lin, var), vec![int(&arena, 3)]);

    let quad = add(
        &arena,
        &[
            powi(&arena, x, 2),
            mul(&arena, &[int(&arena, -5), x]),
            int(&arena, 6),
        ],
    );
    let mut roots = solve_expr(&arena, quad, var);
    roots.sort_by_key(|&r| {
        arena
            .coeff_to_i64(RegionKind::Base, arena.coeff_of(r).unwrap())
            .unwrap_or(0)
    });
    assert_eq!(roots, vec![int(&arena, 2), int(&arena, 3)]);

    // Expanded cubic x^3 - 6x^2 + 11x - 6 = (x-1)(x-2)(x-3).
    let cubic = add(
        &arena,
        &[
            powi(&arena, x, 3),
            mul(&arena, &[int(&arena, -6), powi(&arena, x, 2)]),
            mul(&arena, &[int(&arena, 11), x]),
            int(&arena, -6),
        ],
    );
    let mut c_roots = solve_expr(&arena, cubic, var);
    c_roots.sort_by_key(|&r| {
        arena
            .coeff_to_i64(RegionKind::Base, arena.coeff_of(r).unwrap())
            .unwrap_or(0)
    });
    assert_eq!(
        c_roots,
        vec![int(&arena, 1), int(&arena, 2), int(&arena, 3)]
    );

    // Factored form also splits at the top-level Mul.
    let factored = mul(
        &arena,
        &[
            add(&arena, &[x, int(&arena, -1)]),
            add(&arena, &[x, int(&arena, -2)]),
            add(&arena, &[x, int(&arena, -3)]),
        ],
    );
    let mut f_roots = solve_expr(&arena, factored, var);
    f_roots.sort_by_key(|&r| {
        arena
            .coeff_to_i64(RegionKind::Base, arena.coeff_of(r).unwrap())
            .unwrap_or(0)
    });
    assert_eq!(
        f_roots,
        vec![int(&arena, 1), int(&arena, 2), int(&arena, 3)]
    );
}

#[test]
fn solve_exp_and_log_isolation() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let var = arena.symbol("x");
    let ex = fun(&arena, FunKind::Exp, x);
    let eq = add(&arena, &[ex, int(&arena, -3)]);
    assert_eq!(
        solve_expr(&arena, eq, var),
        vec![fun(&arena, FunKind::Log, int(&arena, 3))]
    );

    let lx = fun(&arena, FunKind::Log, x);
    let eq2 = add(&arena, &[lx, int(&arena, -5)]);
    assert_eq!(
        solve_expr(&arena, eq2, var),
        vec![fun(&arena, FunKind::Exp, int(&arena, 5))]
    );
}

#[test]
fn solve_linear_system_components_and_exact_rationals() {
    let arena = Arena::new(16);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let z = sym(&arena, "z");
    let w = sym(&arena, "w");
    let vars = [
        arena.symbol("x"),
        arena.symbol("y"),
        arena.symbol("z"),
        arena.symbol("w"),
    ];
    // x + y = 3 ; y + z = 5 ; x + z = 4  (connected) ; w = 1/2 (isolated).
    let e1 = add(&arena, &[x, y, int(&arena, -3)]);
    let e2 = add(&arena, &[y, z, int(&arena, -5)]);
    let e3 = add(&arena, &[x, z, int(&arena, -4)]);
    let e4 = add(&arena, &[w, rat(&arena, -1, 2)]);
    let sol = solve_linear_system(&arena, &[e1, e2, e3, e4], &vars).expect("linear system");
    assert_eq!(
        sol,
        vec![
            int(&arena, 1),
            int(&arena, 2),
            int(&arena, 3),
            rat(&arena, 1, 2)
        ]
    );
}

#[test]
fn solve_parametric_linear_system_symbolically() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let eq = add(&arena, &[mul(&arena, &[a, x]), neg(&arena, b)]);
    let sol = solve_linear_system(&arena, &[eq], &[arena.symbol("x")]).expect("parametric");
    let expected = mul(&arena, &[b, pow(&arena, a, int(&arena, -1))]);
    assert_eq!(sol, vec![expected]);
}

#[test]
fn solve_large_diagonal_system_exact_rationals() {
    // Two disconnected 8x8 components with diagonal 10000..10015. The
    // component determinant (~1e32) far exceeds i64, so this exercises the
    // exact `Coeff8` solution path rather than any fixed-width conversion.
    let arena = Arena::new(8);
    let n = 16usize;
    let vars: Vec<SymbolId> = (0..n).map(|i| arena.symbol(&format!("v{i}"))).collect();
    let xs: Vec<ExprId> = vars
        .iter()
        .map(|&s| arena.intern_sym(RegionKind::Base, s))
        .collect();
    let mut eqs = Vec::with_capacity(n);
    for i in 0..n {
        let local = i % 8;
        let mut terms = vec![mul(&arena, &[int(&arena, 10_000 + i as i64), xs[i]])];
        if local + 1 < 8 {
            terms.push(xs[i + 1]);
            terms.push(mul(&arena, &[int(&arena, 2), xs[i]]));
        }
        if local + 3 < 8 {
            terms.push(neg(&arena, xs[i + 3]));
        }
        let b = ((i as i64) * 7 + 3) % 11 - 5;
        terms.push(int(&arena, -b));
        eqs.push(add(&arena, &terms));
    }
    let sol = solve_linear_system(&arena, &eqs, &vars).expect("large-diagonal system");
    assert_eq!(sol.len(), n);
    let expected: [(i128, i128); 16] = [
        (
            -20088165471595871725542659543,
            100420756760666167869133651962240,
        ),
        (5018829183840793457766547, 10040067662534109964920381120),
        (100360529395249352753, 1003705654557043883327040),
        (-30092105353310063, 100330433282391431760),
        (4009106851705, 10028029313582352),
        (40031, 1002201610392),
        (-40031, 100150056),
        (3, 10007),
        (
            -3364456670584523797894950923,
            33688304307393378755965140288000,
        ),
        (-1680782812431022457637361, 3365464965773564311285228800),
        (67164817883992554253, 336176702204931007020800),
        (-6709435675396587, 33577377367651918400),
        (1674445389557, 3353378344916800),
        (100340289, 1004607053600),
        (-30049, 100310240),
        (4, 10015),
    ];
    for (i, &(num, den)) in expected.iter().enumerate() {
        let got = arena.coeff_of(sol[i]).expect("numeric solution");
        let want =
            zym_core::Coeff8::from_rat_i128(num, den, &arena.base_big).expect("exact rational");
        assert!(
            got.content_eq(want, &arena.base_big),
            "solution {i}: got {} expected {num}/{den}",
            got.to_string_value(&arena.base_big)
        );
    }
}

#[test]
fn public_entry_points_reclaim_scratch() {
    // Varying inputs defeat scratch hash-consing, so without an ownership
    // guard every call would append new scratch nodes forever. The public
    // entry points now hold a depth-0 `ScratchScope`, which resets the region
    // once the promoted result has been returned.
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    for k in 0..1000i64 {
        let off = int(&arena, k);
        let sh = add(&arena, &[x, off]);
        let trig = add(
            &arena,
            &[
                powi(&arena, sin(&arena, sh), 2),
                powi(&arena, cos(&arena, sh), 2),
                cos(&arena, mul(&arena, &[sh, y])),
            ],
        );
        let _ = fu(&arena, trig);
        assert_eq!(arena.scratch_node_count(), 0, "fu leaked at {k}");
        let _ = trigsimp(&arena, trig);
        assert_eq!(arena.scratch_node_count(), 0, "trigsimp leaked at {k}");
        let _ = simplify(&arena, trig);
        assert_eq!(arena.scratch_node_count(), 0, "simplify leaked at {k}");

        let poly = pow(
            &arena,
            add(&arena, &[int(&arena, 1), x, y, off]),
            int(&arena, 3),
        );
        let _ = expand(&arena, poly);
        assert_eq!(arena.scratch_node_count(), 0, "expand leaked at {k}");

        let yk = add(&arena, &[y, off]);
        let num = add(
            &arena,
            &[powi(&arena, x, 2), neg(&arena, powi(&arena, yk, 2))],
        );
        let den = add(&arena, &[x, neg(&arena, yk)]);
        let rational = mul(&arena, &[num, pow(&arena, den, int(&arena, -1))]);
        let _ = cancel(&arena, rational);
        assert_eq!(arena.scratch_node_count(), 0, "cancel leaked at {k}");
    }
    let _ = &arena;
}

#[test]
fn any_feat_mask_tests_presence_not_all_families() {
    use zym_core::FeatFlags;
    let gate = RuleGate::new(FeatFlags::HAS_MUL, 2, 2).with_any_feat_mask(FeatFlags::HAS_ANY_TRIG);
    // One trig family is enough for the "any" gate.
    assert!(gate.admits(FeatFlags::HAS_MUL | FeatFlags::HAS_SIN, 2, None));
    assert!(gate.admits(FeatFlags::HAS_MUL | FeatFlags::HAS_TAN, 2, None));
    // A non-trig product does not pass, and the required bits still apply.
    assert!(!gate.admits(FeatFlags::HAS_MUL | FeatFlags::HAS_EXP, 2, None));
    assert!(!gate.admits(FeatFlags::HAS_SIN, 2, None));
    assert!(!gate.admits(FeatFlags::HAS_MUL | FeatFlags::HAS_SIN, 1, None));
    // `HAS_TRIG` as `req_feat_mask` keeps the historical all-six semantics,
    // which is exactly the footgun the "any" mask avoids.
    let all_six = RuleGate::new(FeatFlags::HAS_TRIG, 0, 0);
    assert!(!all_six.admits(FeatFlags::HAS_SIN | FeatFlags::HAS_COS, 2, None));
    assert!(FeatFlags::has_any(
        FeatFlags::HAS_SIN | FeatFlags::HAS_COS,
        FeatFlags::HAS_ANY_TRIG
    ));
}

#[test]
fn fast_pattern_table_has_45_entries() {
    assert_eq!(FAST_PATTERN_COUNT, 45);
    assert_eq!(FAST_PATTERN_NAMES.len(), 45);
}

#[test]
fn trig_pythagoras_keeps_the_coefficients() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let sin2 = powi(&arena, sin(&arena, x), 2);
    let cos2 = powi(&arena, cos(&arena, x), 2);
    // 2 sin^2 + 2 cos^2 = 2 (the old pattern collapsed it to 1).
    let lhs = add(
        &arena,
        &[
            mul(&arena, &[int(&arena, 2), sin2]),
            mul(&arena, &[int(&arena, 2), cos2]),
        ],
    );
    assert_eq!(simplify(&arena, lhs), int(&arena, 2));
    // 5 cos^2 + 2 sin^2 = 2 + 3 cos^2 (the old pattern collapsed it to 1).
    let lhs = add(
        &arena,
        &[
            mul(&arena, &[int(&arena, 5), cos2]),
            mul(&arena, &[int(&arena, 2), sin2]),
        ],
    );
    let expected = add(
        &arena,
        &[int(&arena, 2), mul(&arena, &[int(&arena, 3), cos2])],
    );
    assert_eq!(
        is_zero_symbolic(
            &arena,
            arena.sub(RegionKind::Base, simplify(&arena, lhs), expected)
        ),
        Some(true)
    );
    assert_eq!(arena.scratch_node_count(), 0, "simplify leaked scratch");
}

#[test]
fn trig_reciprocal_artifacts_keep_the_positive_sign() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let sin_inv2 = powi(&arena, sin(&arena, x), -2);
    let lhs = add(&arena, &[sin_inv2, int(&arena, -1)]);
    let cot2 = powi(&arena, cot(&arena, x), 2);
    assert_eq!(trigsimp(&arena, lhs), cot2);
    let cos_inv2 = powi(&arena, cos(&arena, x), -2);
    let lhs = add(&arena, &[cos_inv2, int(&arena, -1)]);
    let tan2 = powi(&arena, tan(&arena, x), 2);
    assert_eq!(trigsimp(&arena, lhs), tan2);
    assert_eq!(arena.scratch_node_count(), 0, "trigsimp leaked scratch");
}

#[test]
fn fu_angle_addition_does_not_double_the_coefficient() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let lhs = add(
        &arena,
        &[
            mul(&arena, &[sin(&arena, x), cos(&arena, y)]),
            neg(&arena, mul(&arena, &[cos(&arena, x), sin(&arena, y)])),
        ],
    );
    let expected = sin(&arena, arena.sub(RegionKind::Base, x, y));
    let out = fu(&arena, lhs);
    assert_eq!(
        simplify(&arena, arena.sub(RegionKind::Base, out, expected)),
        int(&arena, 0)
    );
    assert_eq!(arena.scratch_node_count(), 0, "fu leaked scratch");

    // Same identity with the doubled angle: no spurious factor of two.
    let three = mul(&arena, &[int(&arena, 3), x]);
    let lhs = add(
        &arena,
        &[
            mul(&arena, &[sin(&arena, three), cos(&arena, x)]),
            neg(&arena, mul(&arena, &[cos(&arena, three), sin(&arena, x)])),
        ],
    );
    let expected = sin(&arena, tw(&arena, x));
    let out = fu(&arena, lhs);
    assert_eq!(
        simplify(&arena, arena.sub(RegionKind::Base, out, expected)),
        int(&arena, 0)
    );
}
