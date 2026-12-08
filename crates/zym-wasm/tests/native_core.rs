//! Native (non-wasm) verification of the pure-Rust core behind `zym-wasm`.
//!
//! JavaScript-FFI-only entry points (`JsValue` / `BigInt` / `Float64Array`
//! conversion) cannot run on a non-wasm target — `wasm-bindgen` panics when an
//! imported function is called — so this suite exercises every path that is
//! plain Rust: the symbolic engine surface, buffer layouts, the fused
//! multi-output kernels, the WGSL descriptor and the zero-leak invariant. The
//! JS-facing glue (views, `BigInt`, `close()` rejection, `memory.grow()`) is
//! covered end-to-end by `tests/node_suite.mjs` against the built package.

use wasm_bindgen::JsError;
use zym_wasm::{compile_exprs, simplify_batch_exprs, ZymContext, ZymExpr, ZymIntMatrix, ZymMatrix};

/// Unwraps a crate result without formatting the `JsError` (whose `Debug` impl
/// would call into JavaScript and panic on a non-wasm target).
fn ok<T>(r: Result<T, JsError>) -> T {
    match r {
        Ok(v) => v,
        Err(_) => panic!("unexpected JsError (native builds cannot format it)"),
    }
}

fn infix(e: &ZymExpr) -> String {
    ok(e.to_infix(None, None))
}

fn ctx_and_symbols(names: &str) -> (ZymContext, Vec<ZymExpr>) {
    let ctx = ZymContext::new(None);
    let syms = ok(ctx.symbols(names));
    (ctx, syms)
}

/// Circuit workflow: parse -> foldParallel -> toLatex -> diff.
#[test]
fn circuit_fold_latex_and_diff() {
    let (ctx, v) = ctx_and_symbols("s R_1 R_2 C gm");
    let (s, r1, cap) = (&v[0], &v[1], &v[3]);

    let h = ok(ctx.parse(
        "gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)",
        Some(true),
        None,
    ));
    assert_eq!(infix(&h), "R_1*R_2*gm/(C*R_1*R_2*s + R_1 + R_2)");

    let folded = ok(h.fold_parallel());
    let folded_infix = ok(folded.to_infix(Some(true), None));
    assert!(
        folded_infix.contains("||"),
        "expected a folded parallel node, got {folded_infix}"
    );
    let latex = ok(folded.to_latex(None));
    assert!(
        latex.contains("\\parallel"),
        "expected LaTeX parallel, got {latex}"
    );

    // Expanding the folded circuit restores the impedance-domain rational form.
    let expanded = ok(folded.expand_parallel(Some(true)));
    assert_eq!(infix(&expanded), "gm/(C*s + 1/R_1 + 1/R_2)");

    // dH/dR1 = gm * R2^2 / D^2 and dH/dC = -gm * s * R1^2 R2^2 / D^2.
    let d1 = ok(folded.diff(r1, None));
    assert_eq!(infix(&d1), "gm*parallel(R_2, R_1, 1/(C*s))^2/R_1^2");
    let dcap = ok(folded.diff(cap, None));
    assert_eq!(infix(&dcap), "-gm*s*parallel(R_2, R_1, 1/(C*s))^2");
    let d2 = ok(folded.diff(s, Some(2)));
    assert!(infix(&d2).contains("parallel"));

    // Structural equality is hash-consed id equality; foreign operands are
    // rejected (checked in the Node suite, where the error can be inspected).
    assert!(ok(h.equals(&h.dup())));
    assert!(!ok(h.equals(&folded)));

    let free = ok(h.free_symbols());
    let mut names: Vec<String> = free.iter().map(infix).collect();
    names.sort();
    assert_eq!(names, vec!["C", "R_1", "R_2", "gm", "s"]);
}

/// SymPy-parity simplifiers and calculus.
#[test]
fn simplifiers_and_calculus() {
    let (ctx, v) = ctx_and_symbols("x y z a b");
    let x = &v[0];
    let one = ok(x.int_val(1));
    let zero = ok(x.int_val(0));
    #[cfg(not(feature = "calculus"))]
    let _ = &zero;
    let parse = |t: &str| ok(ctx.parse(t, None, None));

    assert_eq!(infix(&ok(parse("x**2 - 1").factor())), "(x - 1)*(x + 1)");
    assert_eq!(infix(&ok(parse("sin(x)**2 + cos(x)**2").trigsimp())), "1");
    assert_eq!(infix(&ok(parse("(x**2 - 1)/(x - 1)").cancel())), "x + 1");
    assert_eq!(
        infix(&ok(parse("log(x*y)").expand_log(Some(true)))),
        "log(x) + log(y)"
    );
    assert_eq!(
        infix(&ok(parse("sin(x + y)").expand_trig())),
        "cos(x)*sin(y) + sin(x)*cos(y)"
    );
    assert_eq!(infix(&ok(parse("x**a*x**b").powsimp(None))), "x^(a + b)");
    assert_eq!(infix(&ok(parse("1/sqrt(2)").radsimp())), "sqrt(2)/2");
    assert_eq!(
        infix(&ok(parse("sqrt(3 + 2*sqrt(2))").sqrtdenest())),
        "sqrt(2) + 1"
    );
    assert_eq!(infix(&ok(parse("x*y + x*z").collect(x))), "x*(y + z)");
    assert_eq!(infix(&ok(parse("1/(x*(x+1))").apart(x))), "1/x - 1/(x + 1)");
    assert_eq!(infix(&ok(parse("1/x + 1/y").together())), "(x + y)/(x*y)");
    assert_eq!(
        infix(&ok(ok(ctx.float_val(0.3333333333)).nsimplify(None))),
        "1/3"
    );
    assert_eq!(
        infix(&ok(parse("x**2 + y").subs_native(&[(x, &one)]))),
        "y + 1"
    );
    assert_eq!(infix(&ok(parse("x**2").powdenest(Some(true)))), "x^2");

    // Calculus: series, limit, integral, definite integral, summation, solve.
    #[cfg(feature = "calculus")]
    {
        let series = ok(parse("sin(x)").series_native(x, Some(&zero), 5));
        assert_eq!(infix(&series), "x + O(x^5) - x^3/6");
        let lim = ok(parse("sin(x)/x").limit_native(x, &zero, None));
        assert_eq!(infix(&lim), "1");
        let anti = ok(parse("x**2").integrate_native(x, None));
        assert_eq!(infix(&anti), "x^3/3");
        let one_expr = ok(x.int_val(1));
        let def = ok(parse("x**2").integrate_native(x, Some((&zero, &one_expr))));
        assert_eq!(infix(&def), "1/3");
        let k = ok(ctx.symbol("k"));
        let ten = ok(x.int_val(10));
        let sum = ok(parse("k").summation_native(&k, &one_expr, &ten));
        assert_eq!(infix(&sum), "55");
    }
    let roots = ok(parse("x**2 - 1").solve(x));
    let mut roots_infix: Vec<String> = roots.iter().map(infix).collect();
    roots_infix.sort();
    assert_eq!(roots_infix, vec!["-1", "1"]);

    // Assumptions: a symbol registered positive refines sqrt(x**2) to x.
    let assumed = ZymContext::new(None);
    ok(assumed.assume_positive("x"));
    ok(assumed.symbol("x"));
    let refined = ok(ok(assumed.parse("sqrt(x**2)", None, None)).refine());
    assert_eq!(ok(refined.to_infix(None, None)), "x");
}

/// Symbolic and exact-integer matrices.
#[test]
fn matrices() {
    let (ctx, v) = ctx_and_symbols("x a b c d");
    let (a, b, c, d) = (&v[1], &v[2], &v[3], &v[4]);
    let x = &v[0];
    let int = |n: i64| ok(x.int_val(n));

    let sym = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![a.dup(), b.dup()], vec![c.dup(), d.dup()]],
    ));
    assert_eq!((sym.rows(), sym.cols()), (2, 2));
    assert_eq!(infix(&ok(sym.det())), "a*d - b*c");
    assert_eq!(
        ok(sym.to_latex()),
        "\\left[\\begin{matrix} a & b \\\\ c & d \\end{matrix}\\right]"
    );

    let m = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![int(1), int(2)], vec![int(3), int(4)]],
    ));
    let (rref, pivots) = m.rref_parts();
    assert_eq!(pivots, vec![0, 1]);
    assert_eq!(ok(rref.fmt_to_string()), "ZymMatrix([[1, 0], [0, 1]])");
    assert_eq!(
        ok(ok(m.inv()).fmt_to_string()),
        "ZymMatrix([[-2, 1], [3/2, -1/2]])"
    );
    assert_eq!(infix(&ok(m.charpoly(x))), "x^2 - 5*x - 2");

    let rhs = vec![int(2), int(8)];
    let system = ok(ZymMatrix::from_rows(
        &ctx,
        vec![vec![int(2), int(0)], vec![int(0), int(4)]],
    ));
    let sol = ok(system.solve_native(&rhs));
    let sol_infix: Vec<String> = sol.iter().map(infix).collect();
    assert_eq!(sol_infix, vec!["1", "2"]);

    // Integer forms: det, HNF, SNF, LLL.
    let im = ok(ZymIntMatrix::from_i64_rows(vec![vec![3, 1], vec![1, 2]]));
    assert_eq!(im.det_text().as_deref(), Some("5"));
    let hnf = im.hnf_parts();
    assert_eq!(hnf[0].fmt_to_string(), "ZymIntMatrix([[1, 2], [0, 5]])");
    assert_eq!(hnf[1].fmt_to_string(), "ZymIntMatrix([[0, 1], [-1, 3]])");
    let snf = im.snf_parts();
    assert_eq!(snf[0].fmt_to_string(), "ZymIntMatrix([[1, 0], [0, 5]])");
    let lll = ok(im.lll_parts());
    assert_eq!(lll[0].fmt_to_string(), "ZymIntMatrix([[1, 2], [2, -1]])");
    assert_eq!(ok(lll[1].get_text(0, 0)), "0");
}

/// Closed-form Bode transfer function: `H = gm R1 R2 / (R1 + R2 + s C R1 R2)`.
fn bode_h(r1: f64, r2: f64, c: f64, gm: f64, s_re: f64, s_im: f64) -> (f64, f64) {
    let d_re = r1 + r2 + s_re * c * r1 * r2;
    let d_im = s_im * c * r1 * r2;
    let den = d_re * d_re + d_im * d_im;
    let num = gm * r1 * r2;
    (num * d_re / den, -num * d_im / den)
}

fn assert_close(got: f64, want: f64, what: &str) {
    let err = (got - want).abs();
    assert!(
        err < 1e-12,
        "{what}: got {got:.17e}, want {want:.17e} (err {err:.3e})"
    );
}

/// Builds the 3-output Bode programme `[H, dH/dR1, dH/dC]` over `s`.
fn bode_program() -> (ZymContext, zym_wasm::ZymCompiledProgram) {
    let (ctx, v) = ctx_and_symbols("s R_1 R_2 C gm");
    let (s, r1, r2, cap, gm) = (&v[0], &v[1], &v[2], &v[3], &v[4]);
    let h = ok(ctx.parse(
        "gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)",
        Some(true),
        None,
    ));
    let h = ok(h.fold_parallel());
    let d1 = ok(h.diff(r1, None));
    let dcap = ok(h.diff(cap, None));
    let prog = ok(compile_exprs(
        &[h, d1, dcap],
        &[s.dup()],
        &[r1.dup(), r2.dup(), cap.dup(), gm.dup()],
    ));
    (ctx, prog)
}

/// Programme metadata + one-shot evaluation against the closed form.
#[test]
fn program_metadata_and_one_shot_evaluation() {
    let (_ctx, prog) = bode_program();
    assert_eq!(prog.num_outputs(), 3);
    assert_eq!(prog.num_vars(), 1);
    assert_eq!(prog.num_params(), 4);
    assert!(prog.has_params());
    assert!(prog.num_instructions() > 0);
    assert!(prog
        .fmt_to_string()
        .starts_with("<ZymCompiledProgram: 3 output(s)"));

    let (r1, r2, c, gm) = (1e3, 1e3, 1e-9, 2e-3);
    let params = vec![r1, r2, c, gm];
    let ws = [0.1f64, 1.0, 10.0];

    // Real sweep.
    let flat = ok(prog.eval_real(&ws, ws.len(), Some(params.clone())));
    assert_eq!(flat.len(), 3 * ws.len());
    for (p, x) in ws.iter().enumerate() {
        let (h_re, _) = bode_h(r1, r2, c, gm, *x, 0.0);
        assert_close(flat[p], h_re, "evalReal H");
    }

    // Complex one-shot (interleaved in and out).
    let mut inter = Vec::with_capacity(2 * ws.len());
    for w in ws {
        inter.push(0.0);
        inter.push(w);
    }
    let out = ok(prog.eval_complex(&inter, ws.len(), Some(params.clone())));
    assert_eq!(out.len(), 6 * ws.len());
    for (p, w) in ws.iter().enumerate() {
        let (h_re, h_im) = bode_h(r1, r2, c, gm, 0.0, *w);
        assert_close(out[2 * p], h_re, "evalComplex H.re");
        assert_close(out[2 * p + 1], h_im, "evalComplex H.im");
    }
}

/// Zero-copy sweep sessions: layout invariants + all three kernel layouts.
#[test]
fn sweep_session_layouts_and_zero_copy() {
    let (_ctx, prog) = bode_program();
    let (r1, r2, c, gm) = (1e3, 1e3, 1e-9, 2e-3);
    let params = [r1, r2, c, gm];
    let ws = [0.1f64, 1.0, 10.0];
    let n = ws.len();

    // ---- real session ----
    let mut real = ok(prog.create_real_session(n));
    assert_eq!(real.num_points(), n);
    assert_eq!(real.num_outputs(), 3);
    assert_eq!(real.num_vars(), 1);
    assert_eq!(real.plane_len(), n);
    assert_eq!(real.var_len() as usize, n);
    assert_eq!(real.out_len() as usize, 3 * n);
    assert_eq!(
        ok(real.var_ptr(0)) % 8,
        0,
        "input plane must be 8-byte aligned"
    );
    assert_eq!(real.out_ptr() % 8, 0, "output block must be 8-byte aligned");
    assert_ne!(ok(real.var_ptr(0)), real.out_ptr());
    ok(real.write_var(0, &ws));
    ok(real.run_params(&params));
    for (k, expect) in [0usize, 1, 2].iter().enumerate() {
        let plane = ok(real.read_out(k));
        assert_eq!(plane.len(), n);
        let _ = (k, expect);
    }
    let h0 = ok(real.read_out(0));
    for (p, w) in ws.iter().enumerate() {
        let (h_re, _) = bode_h(r1, r2, c, gm, *w, 0.0);
        assert_close(h0[p], h_re, "real session H");
    }

    // ---- complex AoS session ----
    let mut aos = ok(prog.create_complex_session(n));
    assert_eq!(aos.plane_len(), 2 * n);
    assert_eq!(aos.var_len() as usize, 2 * n);
    assert_eq!(aos.out_len() as usize, 6 * n);
    let mut inter = Vec::with_capacity(2 * n);
    for w in ws {
        inter.push(0.0);
        inter.push(w);
    }
    ok(aos.write_var(0, &inter));
    ok(aos.run_params(&params));
    let out = ok(aos.read_out(0));
    let out1 = ok(aos.read_out(1));
    let out2 = ok(aos.read_out(2));
    for (p, w) in ws.iter().enumerate() {
        let (h_re, h_im) = bode_h(r1, r2, c, gm, 0.0, *w);
        assert_close(out[2 * p], h_re, "AoS H.re");
        assert_close(out[2 * p + 1], h_im, "AoS H.im");
    }
    // dH/dR1 at s = jw equals gm R2^2 / D^2.
    for (p, w) in ws.iter().enumerate() {
        let d_re = r1 + r2;
        let d_im = *w * c * r1 * r2;
        let den = d_re * d_re + d_im * d_im;
        let k = gm * r2 * r2;
        let want_re = k * (d_re * d_re - d_im * d_im) / (den * den);
        let want_im = k * (-2.0 * d_re * d_im) / (den * den);
        assert_close(out1[2 * p], want_re, "AoS dH/dR1.re");
        assert_close(out1[2 * p + 1], want_im, "AoS dH/dR1.im");
    }
    // dH/dC = -gm s R1^2 R2^2 / D^2.
    for (p, w) in ws.iter().enumerate() {
        let d_re = r1 + r2;
        let d_im = *w * c * r1 * r2;
        let den = d_re * d_re + d_im * d_im;
        let k = -gm * r1 * r1 * r2 * r2;
        // s = jw  =>  -gm * j w * R1^2 R2^2 / D^2
        let n_re = 0.0;
        let n_im = k * *w;
        let e_re = d_re * d_re - d_im * d_im;
        let e_im = 2.0 * d_re * d_im;
        let want_re = (n_re * e_re + n_im * e_im) / (den * den);
        let want_im = (n_im * e_re - n_re * e_im) / (den * den);
        assert_close(out2[2 * p], want_re, "AoS dH/dC.re");
        assert_close(out2[2 * p + 1], want_im, "AoS dH/dC.im");
    }

    // ---- complex SoA session ----
    let mut soa = ok(prog.create_complex_soa_session(n));
    assert_eq!(soa.plane_len(), n);
    assert_eq!(soa.var_len() as usize, n);
    assert_eq!(soa.out_len() as usize, 3 * n);
    assert_eq!(soa.out_re_ptr(), soa.out_ptr());
    assert_ne!(ok(soa.out_im_ptr()), soa.out_ptr());
    ok(soa.write_var(0, &[0.0; 3]));
    ok(soa.write_var_im(0, &ws));
    ok(soa.run_params(&params));
    let re = ok(soa.read_out(0));
    let im = ok(soa.read_out_im(0));
    let re_aos = ok(aos.read_out(0));
    for p in 0..n {
        assert_close(re[p], re_aos[2 * p], "SoA re matches AoS");
        assert_close(im[p], re_aos[2 * p + 1], "SoA im matches AoS");
    }
    // The complex-parameter kernel with zero imaginary params is identical.
    let re_snapshot: Vec<f64> = re.to_vec();
    let _ = re;
    let _ = im;
    ok(soa.run_complex_params(&params, &[0.0; 4]));
    let re2 = ok(soa.read_out(0));
    for p in 0..n {
        assert_close(re2[p], re_snapshot[p], "runComplexParams == runParams");
    }

    // close() deterministically drops the pinned planes.
    soa.close();
    assert!(soa.is_closed());
    assert!(soa.closed());
    assert_eq!(soa.plane_len(), 0);
    assert_eq!(soa.point_count(), 0);
    assert_eq!(soa.out_len(), 0);
}

/// WGSL descriptor contract for both precisions.
#[test]
fn wgsl_descriptor_contract() {
    let (_ctx, prog) = bode_program();
    let f32d = ok(prog.wgsl_descriptor_fields("f32"));
    assert_eq!(f32d.precision, "f32");
    assert_eq!(f32d.workgroup_size, 256);
    assert_eq!(f32d.num_vars, 1);
    assert_eq!(f32d.num_params, 4);
    assert_eq!(f32d.num_outputs, 3);
    assert!(f32d.has_params);
    assert_eq!(f32d.bindings.inputs, 0);
    assert_eq!(f32d.bindings.outputs, 1);
    assert_eq!(f32d.bindings.meta, 2);
    assert_eq!(f32d.bindings.params, Some(3));
    let shader = &f32d.shader;
    assert!(shader.contains("@group(0) @binding(0) var<storage, read> inputs"));
    assert!(shader.contains("@binding(1) var<storage, read_write> outputs"));
    assert!(shader.contains("@binding(2) var<uniform> params"));
    assert!(shader.contains("@binding(3) var<storage, read> param_vals"));
    assert!(shader.contains("@workgroup_size(256)"));
    // One store per fused output.
    for k in 0..3 {
        assert!(
            shader.contains(&format!("outputs[{k}u * n + p] = s")),
            "missing output store {k}"
        );
    }
    assert!(!shader.contains("f64"));

    let f64d = ok(prog.wgsl_descriptor_fields("f64"));
    assert_eq!(f64d.precision, "f64");
    assert!(f64d.shader.contains("array<f64>"));
}

/// A parameter-free programme omits binding 3 and reports `params: null`.
#[test]
fn wgsl_descriptor_without_params() {
    let (ctx, v) = ctx_and_symbols("x");
    let x = &v[0];
    let expr = ok(ctx.parse("x*x + 1", None, None));
    let prog = ok(compile_exprs(&[expr], &[x.dup()], &[]));
    let d = ok(prog.wgsl_descriptor_fields("f32"));
    assert!(!d.has_params);
    assert_eq!(d.bindings.params, None);
    assert!(!d.shader.contains("@binding(3)"));
}

/// Batch simplification and the 1,000-iteration zero-leak audit.
#[test]
fn batch_simplify_and_zero_leak() {
    let (ctx, v) = ctx_and_symbols("x y z");
    let (x, y, z) = (&v[0], &v[1], &v[2]);

    // Batch simplification keeps one context and returns one result per input.
    let exprs: Vec<ZymExpr> = (0..1000)
        .map(|i| {
            let n = ok(x.int_val(i));
            ok(ok(x.mul(&n)).add(y))
        })
        .collect();
    let simplified = ok(simplify_batch_exprs(&exprs));
    assert_eq!(simplified.len(), 1000);
    assert_eq!(ok(simplified[0].to_infix(None, None)), "y");

    // Zero-leak: one warm-up iteration interns the shared rational constants,
    // then 1,000 parse/simplify/fold/integrate/toLatex rounds must leave the
    // big-coefficient pool unchanged and the scratch region empty.
    let one = x.int_val(1);
    let _ = one;
    for _ in 0..1 {
        let e = ok(ctx.parse("x**2 + y*z", None, None));
        let e = ok(e.simplify());
        let e = ok(e.fold_parallel());
        #[cfg(feature = "calculus")]
        let e = ok(e.integrate_native(x, None));
        let _ = ok(e.to_latex(None));
    }
    let before = ok(ctx.arena_stats());
    assert_eq!(before.scratch_nodes, 0);
    for _ in 0..1000 {
        let e = ok(ctx.parse("x**2 + y*z", None, None));
        let e = ok(e.simplify());
        let e = ok(e.fold_parallel());
        #[cfg(feature = "calculus")]
        let e = ok(e.integrate_native(x, None));
        let _ = ok(e.to_latex(None));
        let _ = z;
    }
    let after = ok(ctx.arena_stats());
    assert_eq!(
        after.base_big, before.base_big,
        "big-coefficient pool must not grow across rewrites"
    );
    assert_eq!(after.scratch_nodes, 0, "scratch region must be empty");
    assert_eq!(
        after.base_nodes, before.base_nodes,
        "arena must be hash-consed"
    );
}
