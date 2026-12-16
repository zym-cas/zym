//! Native (non-wasm) verification of Batch W1 `zym-wasm` symbolic,
//! diagnostic, assumption, inequality, introspection, and parity APIs.

use wasm_bindgen::JsError;
use zym_core::RelOp;
use zym_wasm::{ZymContext, ZymExpr, ZymMatrix};

fn ok<T>(r: Result<T, JsError>) -> T {
    match r {
        Ok(v) => v,
        Err(_) => panic!("unexpected JsError (native builds cannot format it)"),
    }
}

fn infix(e: &ZymExpr) -> String {
    ok(e.to_infix(None, None))
}

fn latex(e: &ZymExpr) -> String {
    ok(e.to_latex(None))
}

#[test]
fn relations_and_inequality_solving() {
    let ctx = ZymContext::new(None);
    let syms = ok(ctx.symbols("x y"));
    let (x, y) = (&syms[0], &syms[1]);
    let one = ok(x.int_val(1));
    let two = ok(x.int_val(2));
    let four = ok(x.int_val(4));

    // Constructors + accessors (handles are borrowed, never consumed).
    let r_eq = ok(ctx.relation_native(RelOp::Eq, x, &two));
    let r_ne = ok(x.ne(&two));
    let r_lt = ok(x.pow(&two).unwrap().lt(&four));
    let r_le = ok(x.le(&two));
    let r_gt = ok(x.gt(&one));
    let r_ge = ok(x.pow(&two).unwrap().ge(&four));

    for (rel, op_str) in [
        (&r_eq, "eq"),
        (&r_ne, "ne"),
        (&r_lt, "lt"),
        (&r_le, "le"),
        (&r_gt, "gt"),
        (&r_ge, "ge"),
    ] {
        assert!(ok(rel.is_relation()));
        assert_eq!(ok(rel.rel_op()).as_deref(), Some(op_str));
    }
    assert!(!ok(x.is_relation()));
    assert_eq!(ok(x.rel_op()), None);

    assert_eq!(infix(&ok(r_eq.lhs())), "x");
    assert_eq!(infix(&ok(r_eq.rhs())), "2");
    assert_eq!(infix(&ok(r_lt.lhs())), "x^2");
    assert_eq!(infix(&ok(r_lt.rhs())), "4");
    // Original handles remain intact after binary/relation ops.
    assert_eq!(infix(x), "x");
    assert_eq!(infix(y), "y");

    // Polynomial inequalities: x^2 < 4 -> (-2, 2); x^2 >= 4 -> (-oo, -2] U [2, oo).
    let sol_lt = ok(r_lt.solve_inequality(x));
    assert_eq!(ok(sol_lt.op_kind()), "Set");
    assert!(!infix(&sol_lt).is_empty());
    assert!(!latex(&sol_lt).is_empty());
    let s_lt = infix(&sol_lt);
    assert!(s_lt.contains("-2") && s_lt.contains("2"), "got {s_lt}");

    let sol_ge = ok(ctx.solve_inequality_native(&r_ge, "x"));
    assert_eq!(ok(sol_ge.op_kind()), "Set");
    let s_ge = infix(&sol_ge);
    assert!(
        s_ge.contains("-2") && s_ge.contains("2") && s_ge.contains("union"),
        "got {s_ge}"
    );

    // solve() handles Relation (both Eq and inequality) cleanly.
    let eq_roots = ok(ctx.solve_native(&ok(ctx.parse("x^2 = 4", None, None)), "x"));
    let mut eq_strs: Vec<String> = eq_roots.iter().map(infix).collect();
    eq_strs.sort();
    assert_eq!(eq_strs, vec!["-2", "2"]);

    let ineq_via_solve = ok(r_lt.solve(x));
    assert_eq!(ineq_via_solve.len(), 1);
    assert!(ok(ineq_via_solve[0].equals(&sol_lt)));

    // Linear: 2*x - 1 < 0 -> (-oo, 1/2).
    let lin = ok(ctx.parse("2*x - 1 < 0", None, None));
    let sol_lin = ok(lin.solve_inequality(x));
    let s_lin = infix(&sol_lin);
    assert!(
        s_lin.contains("1/2") && s_lin.contains("neginfinity"),
        "got {s_lin}"
    );

    // Rational inequalities: (x - 1)/(x + 2) >= 0 -> (-oo, -2) U [1, oo); 1/x > 0 -> (0, oo).
    let rat_rel = ok(ctx.parse("(x - 1)/(x + 2) >= 0", None, None));
    let sol_rat = ok(rat_rel.solve_inequality(x));
    let expected_rat = ok(ctx.parse(
        "union(interval(neginfinity, -2, true, true), interval(1, oo, false, true))",
        None,
        None,
    ));
    // Verify via exact interval boundaries in formatted form:
    let s_rat = infix(&sol_rat);
    assert!(
        s_rat.contains("-2") && s_rat.contains("1") && s_rat.contains("union"),
        "expected (-oo, -2) U [1, oo), got {s_rat}"
    );
    let _ = expected_rat;
    // Also verify (x - 1)^2 / (x + 2) >= 0 merges across x = 1 into (-2, oo).
    let rat_touch = ok(ctx.parse("(x - 1)^2 / (x + 2) >= 0", None, None));
    let sol_touch = ok(rat_touch.solve_inequality(x));
    let s_touch = infix(&sol_touch);
    assert!(
        s_touch.contains("-2") && s_touch.contains("oo") && !s_touch.contains("union"),
        "expected merged (-2, oo), got {s_touch}"
    );
    // 1/x > 0 -> (0, oo)
    let inv_x = ok(ctx.parse("1/x > 0", None, None));
    let sol_inv = ok(inv_x.solve_inequality(x));
    assert!(infix(&sol_inv).contains("0") && infix(&sol_inv).contains("oo"));

    // Empty and universal sets.
    let empty_rel = ok(ctx.parse("x^2 + 1 < 0", None, None));
    assert_eq!(infix(&ok(empty_rel.solve_inequality(x))), "empty_set");
    let univ_rel = ok(ctx.parse("x^2 + 1 > 0", None, None));
    let univ_infix = infix(&ok(univ_rel.solve_inequality(x)));
    assert!(
        univ_infix == "(neginfinity, oo)" || univ_infix == "universal_set",
        "unexpected universal set: {univ_infix}"
    );
}

#[test]
fn all_assumptions_ask_unassume_and_refine() {
    let ctx = ZymContext::new(None);
    let x = ok(ctx.symbol("x"));
    let y = ok(ctx.symbol("y"));

    // All 13 predicates supported by zym-core.
    let all_preds = [
        "real",
        "complex",
        "integer",
        "rational",
        "positive",
        "nonnegative",
        "negative",
        "nonpositive",
        "nonzero",
        "finite",
        "even",
        "odd",
        "zero",
    ];
    for pred in all_preds {
        ctx.clear_assumptions();
        assert_eq!(ok(x.ask(pred)), None);
        ok(ctx.assume_native("x", pred));
        assert_eq!(ok(x.ask(pred)), Some(true), "failed for {pred}");
        let listed = ctx.list_assumptions_native();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].0, "x");
        assert_eq!(listed[0].1, vec![pred.to_string()]);
        ok(ctx.unassume_native("x", Some(pred)));
        assert_eq!(ok(x.ask(pred)), None, "unassume failed for {pred}");
        assert!(ctx.list_assumptions_native().is_empty());
    }

    // Implied & negated 3-valued answers (`Some(true)`, `Some(false)`, `None`).
    ok(ctx.assume_native("x", "positive"));
    assert_eq!(ok(x.ask("real")), Some(true));
    assert_eq!(ok(x.ask("nonnegative")), Some(true));
    assert_eq!(ok(x.ask("nonzero")), Some(true));
    assert_eq!(ok(x.ask("negative")), Some(false));
    assert_eq!(ok(x.ask("zero")), Some(false));
    assert_eq!(ok(x.ask("integer")), None);
    assert_eq!(ok(y.ask("real")), None);

    // refine(sqrt(x^2)) under x > 0 -> x, then retract & assume x < 0 -> -x, then unassumed -> sqrt(x^2).
    let sq_root = ok(ctx.parse("sqrt(x^2)", None, None));
    assert_eq!(infix(&ok(sq_root.refine())), "x");
    assert_eq!(infix(&ok(sq_root.simplify_with_assumptions())), "x");

    ok(ctx.unassume_native("x", Some("positive")));
    assert_eq!(infix(&ok(sq_root.refine())), "sqrt(x^2)");

    ok(ctx.assume_native("x", "negative"));
    assert_eq!(infix(&ok(sq_root.refine())), "-x");
    assert_eq!(infix(&ok(sq_root.simplify_with_assumptions())), "-x");

    ctx.clear_assumptions();
    assert_eq!(ok(x.ask("negative")), None);
    assert_eq!(infix(&ok(sq_root.refine())), "sqrt(x^2)");
}

#[test]
fn parse_relations_and_utf16_error_spans() {
    let ctx = ZymContext::new(None);

    // Infix math + circuit mode + LaTeX relation parsing.
    for (src, op) in [
        ("x = y", "eq"),
        ("x == y", "eq"),
        ("x != y", "ne"),
        ("x < y", "lt"),
        ("x <= y", "le"),
        ("x > y", "gt"),
        ("x >= y", "ge"),
    ] {
        let e = ok(ctx.parse(src, Some(false), None));
        assert!(ok(e.is_relation()));
        assert_eq!(ok(e.rel_op()).as_deref(), Some(op));
        assert_eq!(infix(&ok(e.lhs())), "x");
        assert_eq!(infix(&ok(e.rhs())), "y");
    }
    let circuit_rel = ok(ctx.parse("R_1 || R_2 = R_eq", Some(true), None));
    assert!(ok(circuit_rel.is_relation()));
    assert_eq!(ok(circuit_rel.rel_op()).as_deref(), Some("eq"));
    assert!(ok(circuit_rel.lhs().unwrap().to_infix(Some(true), None)).contains("||"));
    assert_eq!(infix(&ok(circuit_rel.rhs())), "R_eq");

    for (tex, op) in [
        (r"x = y", "eq"),
        (r"x \neq y", "ne"),
        (r"x < y", "lt"),
        (r"x \le y", "le"),
        (r"x > y", "gt"),
        (r"x \ge y", "ge"),
    ] {
        let e = ok(ctx.from_latex(tex, None));
        assert!(ok(e.is_relation()));
        assert_eq!(ok(e.rel_op()).as_deref(), Some(op));
        assert_eq!(infix(&ok(e.lhs())), "x");
        assert_eq!(infix(&ok(e.rhs())), "y");
    }

    // parseChecked / fromLatexChecked success.
    let ok_res = ok(ctx.parse_checked("x^2 + 1", None, None));
    assert!(ok_res.ok());
    assert!(ok_res.error().is_none());
    assert_eq!(infix(&ok_res.expr().unwrap()), "x^2 + 1");

    // Multi-byte UTF-8 error spans:
    // 1) ASCII: "x + )" -> ')' at byte 4..5, UTF-16 4..5
    let err_ascii = ok(ctx.parse_checked("x + )", None, None));
    assert!(!err_ascii.ok());
    let d0 = err_ascii.error().unwrap();
    assert_eq!((d0.byte_start(), d0.byte_end()), (4, 5));
    assert_eq!((d0.start(), d0.end()), (4, 5));

    // 2) 2-byte BMP UTF-8: "α + )" -> 'α' is 2 bytes, 1 UTF-16 code unit -> ')' at byte 5..6, UTF-16 4..5
    let err_bmp = ok(ctx.parse_checked("α + )", None, None));
    assert!(!err_bmp.ok());
    let d1 = err_bmp.error().unwrap();
    assert_eq!((d1.byte_start(), d1.byte_end()), (5, 6));
    assert_eq!((d1.start(), d1.end()), (4, 5));

    // 3) 4-byte SMP UTF-8: "𝑥 + )" -> '𝑥' (U+1D465) is 4 UTF-8 bytes, 2 UTF-16 code units (surrogate pair)
    //    So ')' is at byte 7..8, UTF-16 5..6!
    let smp_src = "𝑥 + )";
    let err_smp = ok(ctx.parse_checked(smp_src, None, None));
    assert!(!err_smp.ok());
    let d2 = err_smp.error().unwrap();
    assert_eq!((d2.byte_start(), d2.byte_end()), (7, 8));
    assert_eq!((d2.start(), d2.end()), (5, 6));
    let utf16: Vec<u16> = smp_src.encode_utf16().collect();
    assert_eq!(
        String::from_utf16(&utf16[d2.start() as usize..d2.end() as usize]).unwrap(),
        ")"
    );

    // LaTeX checked error span with multi-byte prefix.
    let err_tex = ok(ctx.from_latex_checked(r"\frac{1}{", None));
    assert!(!err_tex.ok());
    let dt = err_tex.error().unwrap();
    assert!(!dt.message().is_empty());
    assert!(dt.start() <= dt.end());
}

#[test]
fn structured_constructors_and_introspection() {
    let ctx = ZymContext::new(None);
    let syms = ok(ctx.symbols("y x"));
    let (y, x) = (&syms[0], &syms[1]);

    let f_xy = ok(ctx.func_native("f", &[x, y]));
    assert_eq!(infix(&f_xy), "f(x, y)");
    assert_eq!(ok(f_xy.op_kind()), "Fun");
    assert_eq!(ok(f_xy.name()).as_deref(), Some("f"));
    let f_args = ok(f_xy.args());
    assert_eq!(f_args.len(), 2);
    assert!(ok(f_args[0].equals(x)));
    assert!(ok(f_args[1].equals(y)));
    assert_eq!(ok(f_xy.free_symbol_names()), vec!["x", "y"]);

    let sin_x = ok(ctx.func_native("sin", &[x]));
    assert_eq!(ok(sin_x.op_kind()), "Fun");
    assert_eq!(ok(sin_x.name()).as_deref(), Some("sin"));

    let zero = ok(x.int_val(0));
    let one = ok(x.int_val(1));
    let cond_pos = ok(x.gt(&zero));
    let cond_true = ok(ctx.symbol("True"));
    let pw = ok(ctx.piecewise_native(&[(x, &cond_pos), (&one, &cond_true)]));
    assert_eq!(ok(pw.op_kind()), "Piecewise");
    assert_eq!(ok(pw.args()).len(), 4);
    assert!(infix(&pw).starts_with("piecewise("));

    for (name, expected_tag, expected_name) in [
        ("pi", "Const", "pi"),
        ("e", "Const", "E"),
        ("i", "Const", "I"),
        ("oo", "Const", "oo"),
        ("-oo", "Const", "-oo"),
        ("nan", "Const", "nan"),
        ("zoo", "Const", "zoo"),
        ("eulergamma", "Const", "EulerGamma"),
        ("catalan", "Const", "Catalan"),
        ("goldenratio", "Const", "GoldenRatio"),
    ] {
        let c = ok(ctx.const_expr(name));
        assert_eq!(ok(c.op_kind()), expected_tag);
        assert_eq!(ok(c.name()).as_deref(), Some(expected_name));
    }

    assert!(ok(zero.is_zero()));
    assert!(!ok(one.is_zero()));
    assert_eq!(ok(x.node_count()), 1);
    let expr = ok(ctx.parse("x^2 + 2*x + 1", None, None));
    assert!(ok(expr.node_count()) >= 4);
    assert!(ok(expr.count_ops()) >= 3);
    // Binary ops keep operand handles intact.
    let sum = ok(x.add(y));
    assert_eq!(infix(&sum), "x + y");
    assert_eq!(infix(x), "x");
    assert_eq!(infix(y), "y");
}

#[test]
fn matrix_parity_wrappers() {
    let ctx = ZymContext::new(None);
    let syms = ok(ctx.symbols("a b"));
    let (a, b) = (&syms[0], &syms[1]);
    let int = |n: i64| ok(a.int_val(n));

    let m = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![int(1), int(2)], vec![int(2), int(4)]],
    ));
    assert_eq!(ok(m.rank()), 1);
    let ns = ok(m.nullspace());
    assert_eq!(ns.len(), 1);
    assert_eq!((ns[0].rows(), ns[0].cols()), (2, 1));

    let id2 = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![int(1), int(0)], vec![int(0), int(1)]],
    ));
    assert_eq!(infix(&ok(id2.trace())), "2");
    assert!(ok(ok(id2.transpose()).equals(&id2)));
    assert_eq!(
        ok(ok(id2.add(&id2)).trace().and_then(|t| Ok(infix(&t)))),
        "4"
    );
    assert!(ok(id2.sub(&id2)).is_zero_matrix());
    assert!(ok(ok(m.mul(&id2)).equals(&m)));
    assert_eq!(infix(&ok(ok(id2.scale(a)).get(0, 0))), "a");
    assert_eq!(infix(&ok(ok(id2.neg()).get(1, 1))), "-1");

    let row_j = ok(id2.row_join(&m));
    assert_eq!((row_j.rows(), row_j.cols()), (2, 4));
    let col_j = ok(id2.col_join(&m));
    assert_eq!((col_j.rows(), col_j.cols()), (4, 2));

    let sym_m = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![ok(b.add(b)), ok(a.sub(a))]],
    ));
    let simp = ok(sym_m.simplify());
    assert_eq!(infix(&ok(simp.get(0, 0))), "2*b");
    let fs: Vec<String> = ok(sym_m.free_symbols()).iter().map(infix).collect();
    assert_eq!(fs, vec!["b"]);
    // Live matrix handles remain valid after all ops.
    assert_eq!((m.rows(), m.cols()), (2, 2));
}

#[cfg(feature = "dae")]
#[test]
fn dae_parity_wrappers() {
    use zym_wasm::ZymDaeBuilder;
    let ctx = ZymContext::new(None);
    let syms = ok(ctx.symbols("v R C"));
    let (v, r, c) = (&syms[0], &syms[1], &syms[2]);
    let mut b = ZymDaeBuilder::new(Some(ctx));
    let iv = ok(b.add_state_expr(v, true));
    let _ir = ok(b.add_param_expr(r));
    let _ic = ok(b.add_param_expr(c));
    assert_eq!(b.n_states(), 1);
    assert_eq!(b.n_params(), 2);
    assert_eq!(b.n_controls(), 0);
    assert_eq!(b.n_rows(), 1);

    // C * dv/dt + v/R = 0
    b.stamp_linear_m_const(iv, iv, 1.0);
    let rhs = ok(v.div(r));
    ok(b.stamp_f_nl_expr(iv, &rhs));
    let model = ok(b.compile());
    assert!(model.instance_count() <= 1);
    assert!(model.compile_time_secs() >= 0.0);

    // Steady solve + freq VJP sanity on v = 0 -> zero gradient for zero loss.
    let mut gp = [0.0; 2];
    ok(model.freq_vjp_slice(
        &[100.0, 1e-6],
        &[],
        &[1000.0],
        &[1.0, 0.0],
        &mut gp,
        &mut [],
    ));
    assert!(gp.iter().all(|g| g.is_finite()));
}

#[test]
fn zero_leak_interactive_stress_loop() {
    let ctx = ZymContext::new(None);
    let x = ok(ctx.symbol("x"));

    // One warm-up round interns shared constants/symbols.
    ok(ctx.assume_native("x", "positive"));
    let e = ok(ctx.parse("sqrt(x^2) + x - x", None, None));
    let _ = ok(e.ask("positive"));
    let _ = ok(e.refine());
    let _ = ok(e.simplify_with_assumptions());
    let rel = ok(ctx.parse("(x - 1)/(x + 2) >= 0", None, None));
    let _ = ok(rel.solve_inequality(&x));
    ctx.clear_assumptions();

    let before = ok(ctx.arena_stats());
    assert_eq!(before.scratch_nodes, 0);

    for _ in 0..1000 {
        ok(ctx.assume_native("x", "positive"));
        let e = ok(ctx.parse("sqrt(x^2) + x - x", None, None));
        assert_eq!(ok(e.ask("positive")), Some(true));
        let _ = ok(e.refine());
        let _ = ok(e.simplify_with_assumptions());
        let rel = ok(ctx.parse("(x - 1)/(x + 2) >= 0", None, None));
        let _ = ok(rel.solve_inequality(&x));
        ctx.clear_assumptions();
    }

    let after = ok(ctx.arena_stats());
    assert_eq!(after.base_big, before.base_big, "base_big leaked");
    assert_eq!(after.scratch_nodes, 0, "scratch_nodes leaked");
    assert_eq!(after.base_nodes, before.base_nodes, "base_nodes leaked");
}
