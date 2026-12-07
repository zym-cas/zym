//! Integration suite for the `zym` facade.
//!
//! Covers the operator-overloading matrix, context isolation, the full
//! symbolic/circuit/calculus/Gröbner surface, symbolic and integer matrix
//! algebra (including `eigenvals`), lock-free concurrent compilation,
//! zero-allocation sweep sessions, WGSL generation and the zero-leak audit.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::thread;

use zym::prelude::*;

// ----------------------------------------------------------------------
// A thread-local allocation counter for the zero-allocation sweep test
// ----------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Runs `f` on this thread and returns the heap allocations it made.
fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOCS.with(|c| c.set(0));
    let out = f();
    (out, ALLOCS.with(|c| c.get()))
}

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

/// `|got - want| <= tol * max(1, |want|)`.
fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol * scale,
        "{what}: got {got:.17e}, want {want:.17e} (|diff| = {:.3e}, tol = {tol:.1e})",
        (got - want).abs()
    );
}

/// The example circuit used by the numerical tests:
/// `H(s) = gm*R1*R2 / (R1 + R2 + s*C*R1*R2)`.
struct Circuit {
    ctx: Context,
    h: Expr,
    s: Expr,
    params: Vec<Expr>,
}

impl Circuit {
    fn new() -> Self {
        let ctx = Context::new();
        let syms = ctx.symbols("s R_1 R_2 C gm");
        let h = ctx
            .parse_circuit("gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)")
            .unwrap()
            .fold_parallel();
        Self {
            s: syms[0].clone(),
            params: syms[1..].to_vec(),
            ctx,
            h,
        }
    }

    fn program(&self, outputs: &[Expr]) -> CompiledProgram {
        self.ctx
            .compile(outputs, std::slice::from_ref(&self.s), &self.params)
            .unwrap()
    }
}

const R1: f64 = 1.0e3;
const R2: f64 = 2.0e3;
const C: f64 = 1.0e-9;
const GM: f64 = 2.0e-3;

/// Closed-form complex transfer function at `s = [re, im]`.
fn closed_form(s: [f64; 2]) -> [f64; 2] {
    // D = R1 + R2 + s*C*R1*R2
    let k = C * R1 * R2;
    let d_re = R1 + R2 + s[0] * k;
    let d_im = s[1] * k;
    let den = d_re * d_re + d_im * d_im;
    let num = GM * R1 * R2;
    [num * d_re / den, -num * d_im / den]
}

// ----------------------------------------------------------------------
// 1. Operator overloading matrix
// ----------------------------------------------------------------------

#[test]
fn operator_overloading_all_combinations() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));

    // All four reference/owned combinations, for all four operators.
    let sum = ctx.parse("x + y").unwrap();
    assert_eq!(x.clone() + y.clone(), sum);
    assert_eq!(x.clone() + &y, sum);
    assert_eq!(&x + y.clone(), sum);
    assert_eq!(&x + &y, sum);

    let diff = ctx.parse("x - y").unwrap();
    assert_eq!(x.clone() - y.clone(), diff);
    assert_eq!(x.clone() - &y, diff);
    assert_eq!(&x - y.clone(), diff);
    assert_eq!(&x - &y, diff);

    let prod = ctx.parse("x*y").unwrap();
    assert_eq!(x.clone() * y.clone(), prod);
    assert_eq!(x.clone() * &y, prod);
    assert_eq!(&x * y.clone(), prod);
    assert_eq!(&x * &y, prod);

    let quot = x.clone() / y.clone();
    assert_eq!(quot, &x / &y);
    assert_eq!(quot, x.clone() / &y);
    assert_eq!(quot, &x / y.clone());
    assert_eq!(quot.to_infix(), "x/y");

    // Negation, owned and borrowed.
    assert_eq!(-x.clone(), -&x);
    assert_eq!((-&x).to_infix(), "-x");
}

#[test]
fn operator_integer_scalars() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));

    // Bare integer literals on both sides (they infer through the single
    // left-hand `i64` impl).
    assert_eq!((&x + 1).simplify().to_infix(), "x + 1");
    assert_eq!((1 + &x).simplify().to_infix(), "x + 1");
    assert_eq!((x.clone() * 2 - 3).to_infix(), "2*x - 3");
    assert_eq!((2 * &x / (&x + &y)).simplify().to_infix(), "2*x/(x + y)");

    // Right-hand scalars accept both `i32` and `i64` (and any integer type
    // convertible to `i64`).
    assert_eq!((&x + 2i32).simplify(), ctx.parse("x + 2").unwrap());
    assert_eq!((&x + 2i64).simplify(), ctx.parse("x + 2").unwrap());
    assert_eq!((&x - 2i32).simplify(), ctx.parse("x - 2").unwrap());
    assert_eq!((&x * 2i32).simplify(), ctx.parse("2*x").unwrap());
    assert_eq!((&x * 2i64).simplify(), ctx.parse("2*x").unwrap());
    assert_eq!((&x / 2i32).simplify(), ctx.parse("x/2").unwrap());
    assert_eq!((&x / 2i64).simplify(), ctx.parse("x/2").unwrap());
    assert_eq!(x.clone() + 7u16, ctx.parse("x + 7").unwrap());

    // Left-hand explicit `i64`.
    assert_eq!((2i64 + &x).simplify(), ctx.parse("x + 2").unwrap());
    assert_eq!((2i64 * &x).simplify(), ctx.parse("2*x").unwrap());
    assert_eq!((2i64 - &x).simplify(), ctx.parse("2 - x").unwrap());
    assert_eq!((2i64 / &x).simplify(), ctx.parse("2/x").unwrap());

    // Chained scalar arithmetic keeps working without annotations.
    let f = (x.clone() * 2 - 3) / 4;
    assert_eq!(f.simplify().to_infix(), "(2*x - 3)/4");
}

#[test]
fn numbers_constants_and_builders() {
    let ctx = Context::new();

    // Exact integers and rationals.
    assert_eq!(ctx.int(-7).to_infix(), "-7");
    let big = "123456789012345678901234567890";
    assert_eq!(ctx.bigint(big).unwrap().to_infix(), big);
    assert!(ctx.bigint("not a number").is_err());
    assert_eq!(ctx.rat(1, 3).unwrap().to_infix(), "1/3");
    assert_eq!(ctx.rat(-2, 4).unwrap().to_infix(), "-1/2");
    assert!(ctx.rat(1, 0).is_err());

    // Floats are their own leaf kind.
    let half = ctx.float(0.5);
    assert_eq!(half.op_kind(), "Float");
    assert!(
        half.to_infix().contains("0.5"),
        "float = {}",
        half.to_infix()
    );
    assert_close(half.evalf().unwrap(), 0.5, 0.0, "float evalf");

    // Constants.
    for (expr, kind) in [
        (ctx.zero(), "Zero"),
        (ctx.one(), "Int"),
        (ctx.pi(), "Const"),
        (ctx.e(), "Const"),
        (ctx.i(), "Const"),
        (ctx.oo(), "Const"),
        (ctx.neg_oo(), "Const"),
        (ctx.nan(), "Const"),
    ] {
        assert_eq!(expr.op_kind(), kind, "{}", expr.to_infix());
    }
    assert_eq!(ctx.pi().to_infix(), "pi");
    assert_eq!(ctx.neg_oo().name().as_deref(), Some("-oo"));
    assert_eq!(ctx.oo().name().as_deref(), Some("oo"));

    // parallel() accepts a slice, a Vec and an iterator of expressions.
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let from_slice = ctx.parallel(&[x.clone(), y.clone()]).unwrap();
    let from_vec = ctx.parallel(vec![x.clone(), y.clone()]).unwrap();
    let from_iter = ctx.parallel([&x, &y].into_iter()).unwrap();
    assert_eq!(from_slice, from_vec);
    assert_eq!(from_slice, from_iter);
    assert!(ctx.parallel(Vec::<Expr>::new()).is_err());
}

#[test]
fn operators_panic_on_foreign_context() {
    let a = Context::new();
    let b = Context::new();
    let (x, y) = (a.symbol("x"), b.symbol("y"));

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = &x + &y;
    }))
    .unwrap_err();
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_else(|| "<non-string panic>".to_string());
    assert!(
        msg.contains("import_expr"),
        "panic should point at import_expr, got: {msg}"
    );

    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = &x * &y;
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = &x - &y;
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = &x / &y;
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = x.pow(&y);
    }))
    .is_err());
}

// ----------------------------------------------------------------------
// 2. Context isolation and import_expr
// ----------------------------------------------------------------------

#[test]
fn context_isolation_and_import_round_trip() {
    let a = Context::new();
    let b = Context::new();
    let (x, y) = (a.symbol("x"), b.symbol("y"));
    assert!(!a.same(&b));
    assert_ne!(a.id(), b.id());

    assert_eq!(x.try_add(&y), Err(ZymError::ForeignContext));
    assert_eq!(x.try_sub(&y), Err(ZymError::ForeignContext));
    assert_eq!(x.try_mul(&y), Err(ZymError::ForeignContext));
    assert_eq!(x.try_div(&y), Err(ZymError::ForeignContext));
    assert_eq!(
        x.try_subs(&[(y.clone(), a.one())]),
        Err(ZymError::ForeignContext)
    );
    assert_eq!(
        a.parallel(&[x.clone(), y.clone()]),
        Err(ZymError::ForeignContext)
    );
    assert_eq!(
        a.compile(&[x.clone()], &[y.clone()], &[]).unwrap_err(),
        ZymError::ForeignContext
    );
    assert_eq!(
        a.simplify_batch(&[x.clone(), y.clone()]),
        Err(ZymError::ForeignContext)
    );
    assert_eq!(
        a.groebner(&[y.clone()], &[y.clone()], MonomialOrder::Lex, None),
        Err(ZymError::ForeignContext)
    );
    assert_eq!(
        Matrix::new(&a, vec![vec![y.clone()]]),
        Err::<Matrix, _>(ZymError::ForeignContext)
    );

    // import_expr copies the DAG across arenas; same-context values pass
    // through unchanged.
    let imported = a.import_expr(&y);
    assert_eq!(imported.to_infix(), "y");
    assert!(a.same(imported.context()));
    assert_eq!(imported, a.symbol("y"));
    assert_eq!(a.import_expr(&x), x);
    // The imported symbol now combines normally.
    assert_eq!(
        (&x + &imported).simplify(),
        a.parse("x + y").unwrap().simplify()
    );

    // Structural equality never crosses contexts, but hashing is content-based.
    assert_ne!(x, y);
    let x2 = a.symbol("x");
    assert_eq!(x, x2);
    assert_eq!(x.hash64(), x2.hash64());
}

// ----------------------------------------------------------------------
// 3. Symbolic rewriting (SymPy-level simplifiers)
// ----------------------------------------------------------------------

#[test]
fn basic_simplification() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    assert_eq!(
        ctx.parse("(x + 1)^2 - x^2 - 2*x")
            .unwrap()
            .expand()
            .simplify()
            .to_infix(),
        "1"
    );
    assert_eq!(
        ctx.parse("sin(x)^2 + cos(x)^2")
            .unwrap()
            .trigsimp()
            .to_infix(),
        "1"
    );
    assert_eq!(
        ctx.parse("sin(x)^2 + cos(x)^2").unwrap().fu().to_infix(),
        "1"
    );
    assert!(ctx
        .parse("(x + 1)^3")
        .unwrap()
        .expand()
        .to_infix()
        .contains("3*x^2"));
    assert_eq!(
        ctx.parse("x^2 - 1").unwrap().factor().to_infix(),
        "(x - 1)*(x + 1)"
    );
    assert_eq!(
        ctx.parse("(x^2 - 1)/(x - 1)")
            .unwrap()
            .cancel()
            .simplify()
            .to_infix(),
        "x + 1"
    );
    // `simplify_fast` is the non-growing stage-1 pass.
    assert_eq!(
        ctx.parse("sin(x)^2 + cos(x)^2")
            .unwrap()
            .simplify_fast()
            .to_infix(),
        "1"
    );
    // `apart` / `together` / `collect`.
    let apart = ctx.parse("1/(x*(x + 1))").unwrap().apart(&x);
    // `simplify` now runs the rational normal form (SymPy-compatible), so it
    // recombines the partial fractions into one canceled quotient.
    assert_eq!(apart.simplify().to_infix(), "1/(x*(x + 1))");
    assert_eq!(
        ctx.parse("1/x + 1/(x + 1)")
            .unwrap()
            .together()
            .simplify()
            .to_infix(),
        ctx.parse("(2*x + 1)/(x*(x + 1))")
            .unwrap()
            .simplify()
            .to_infix()
    );
    let collected = ctx.parse("a*x + b*x + x^2").unwrap().collect(&x);
    assert!(collected.to_infix().contains("x^2"));
}

#[test]
fn sympy_simplifiers() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (a, b) = (ctx.symbol("a"), ctx.symbol("b"));

    // powsimp combines same-base powers.
    assert_eq!(
        (x.pow(&a) * x.pow(&b)).powsimp(true).to_infix(),
        "x^(a + b)"
    );
    // powdenest collapses nested powers.
    assert_eq!(x.powi(2).sqrt().powdenest(true).to_infix(), "x");
    assert_eq!(
        ctx.parse("(x^(1/2))^(1/2)")
            .unwrap()
            .powdenest(true)
            .to_infix(),
        "x^(1/4)"
    );

    // logcombine only combines when forced (no positivity assumption).
    let logs = ctx.parse("log(x) + log(b)").unwrap();
    assert_eq!(logs.clone().logcombine(true).to_infix(), "log(b*x)");
    assert_eq!(logs.logcombine(false).to_infix(), "log(b) + log(x)");

    // expand_log splits products and powers.
    assert_eq!(
        ctx.parse("log(x*b)").unwrap().expand_log(true).to_infix(),
        "log(b) + log(x)"
    );
    assert_eq!(
        ctx.parse("log(x^2)").unwrap().expand_log(true).to_infix(),
        "2*log(x)"
    );

    // radsimp rationalises the denominator.
    assert_eq!(
        ctx.parse("1/sqrt(2)").unwrap().radsimp().to_infix(),
        "sqrt(2)/2"
    );
    // sqrtdenest denests nested radicals.
    assert_eq!(
        ctx.parse("sqrt(3 + 2*sqrt(2))")
            .unwrap()
            .sqrtdenest()
            .to_infix(),
        "sqrt(2) + 1"
    );
    // nsimplify recovers exact constants from floats.
    assert_eq!(
        ctx.float(3.141592653589793).nsimplify(1e-10).to_infix(),
        "pi"
    );
    assert_eq!(
        ctx.float(1.4142135623730951).nsimplify(1e-10).to_infix(),
        "sqrt(2)"
    );
}

#[test]
fn assumptions_scope_and_refine() {
    let ctx2 = Context::new();
    // Symbols registered inside `with_assumptions` carry the bits.
    let refined = ctx2.with_assumptions(Assumptions::POSITIVE, |c| {
        let u = c.symbol("u");
        u.powi(2).sqrt().refine().to_infix()
    });
    assert_eq!(refined, "u");
    // The scope is closed again afterwards...
    assert_eq!(ctx2.assumptions(), Assumptions::NONE);
    // ...but symbol attributes are immutable and persist.
    assert_eq!(ctx2.symbol("u").powi(2).sqrt().refine().to_infix(), "u");
    // A symbol first registered outside any scope has no assumption bits.
    assert_eq!(
        ctx2.symbol("w").powi(2).sqrt().refine().to_infix(),
        "sqrt(w^2)"
    );

    // RAII guard form.
    {
        let _guard = ctx2.assumptions_guard(Assumptions::REAL);
        assert!(ctx2.assumptions().contains(Assumptions::REAL));
    }
    assert_eq!(ctx2.assumptions(), Assumptions::NONE);

    // A symbol already registered without the requested assumption is an
    // error rather than a silent no-op.
    let err = ctx2.with_assumptions(Assumptions::NONZERO, |c| c.try_symbol("w"));
    assert!(matches!(err, Err(ZymError::Value(_))));
    ctx2.clear_assumptions();
}

#[test]
fn substitution_and_introspection() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol("y");

    // subs
    let expr = ctx.parse("x^2 + y").unwrap();
    assert_eq!(
        expr.subs(&[(x.clone(), ctx.int(3)), (y.clone(), ctx.int(4))])
            .simplify()
            .to_infix(),
        "13"
    );
    assert_eq!(
        expr.subs(&[(x.clone(), y.clone()), (y.clone(), ctx.int(0))])
            .simplify()
            .to_infix(),
        "y^2"
    );

    // as_numer_denom
    let (num, den) = ctx.parse("x/(y*z)").unwrap().as_numer_denom();
    assert_eq!(num.to_infix(), "x");
    assert_eq!(den.to_infix(), "y*z");
    let (num, den) = ctx.int(3).as_numer_denom();
    assert_eq!(
        (num.to_infix().as_str(), den.to_infix().as_str()),
        ("3", "1")
    );

    // Introspection
    assert_eq!(ctx.int(3).op_kind(), "Int");
    assert_eq!(x.op_kind(), "Sym");
    assert_eq!(ctx.parse("x + 1").unwrap().op_kind(), "Add");
    assert_eq!(ctx.pi().op_kind(), "Const");
    assert_eq!(ctx.parse("x*y").unwrap().op_kind(), "Mul");
    assert_eq!(ctx.parse("x^2").unwrap().op_kind(), "Pow");
    assert_eq!(x.sin().op_kind(), "Fun");
    assert_eq!(
        ctx.parallel(&[x.clone(), y.clone()]).unwrap().op_kind(),
        "Parallel"
    );

    let sum = ctx.parse("x + 1").unwrap();
    assert!(sum.is_add() && !sum.is_mul() && !sum.is_pow());
    assert_eq!(sum.args().len(), 2);
    assert!(ctx.int(3).is_number());
    assert!(!x.is_number());
    assert!(x.is_symbol());
    assert!(ctx.zero().is_zero());
    assert!(ctx.one().is_one());
    assert!(ctx.pi().name().is_some());

    let fs = ctx.parse("x + y*x").unwrap().free_symbols();
    assert_eq!(fs.len(), 2);
    assert!(fs.contains(&x));
    assert!(fs.contains(&y));
    assert!(ctx.int(5).free_symbols().is_empty());

    // n_ops / n_trig are the saturated metadata counters.
    assert!(ctx.parse("x + y").unwrap().n_ops() > 0);
    assert_eq!(ctx.parse("x + y").unwrap().n_trig(), 0);
    assert_eq!(x.sin().n_trig(), 1);

    // Numeric evaluation.
    assert_close(
        ctx.pi().evalf().unwrap(),
        std::f64::consts::PI,
        1e-15,
        "evalf(pi)",
    );
    assert_eq!(ctx.i().evalf_complex().unwrap(), [0.0, 1.0]);
    assert!(ctx.i().evalf().is_err());
    assert!(x.evalf().is_err());
}

#[test]
fn relations_and_custom_functions() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let eq = ctx.eq(&x, &ctx.int(1)).unwrap();
    assert_eq!(eq.op_kind(), "Relation");
    assert_eq!(eq.to_infix(), "(x==1)");
    let f = ctx.custom_fun("f", &[x.clone(), ctx.int(2)]).unwrap();
    assert_eq!(f.op_kind(), "Fun");
    assert_eq!(f.to_infix(), "f(x, 2)");
    assert_eq!(f.name().as_deref(), Some("f"));
}

// ----------------------------------------------------------------------
// 4. Circuit workflow
// ----------------------------------------------------------------------

#[test]
fn circuit_parallel_folding_and_expansion() {
    let ctx = Context::new();
    let syms = ctx.symbols("R_1 R_2 R_3");
    let (r1, r2, r3) = (&syms[0], &syms[1], &syms[2]);

    // `||` parses to a native Parallel node in circuit mode.
    let p = ctx.parse_circuit("R_1 || R_2").unwrap();
    assert!(p.is_parallel());
    // `expand_parallel` emits `1/(1/R_1 + 1/R_2)`; `simplify` then applies
    // the rational normal form and returns the folded physical formula.
    assert_eq!(
        p.expand_parallel().simplify().to_infix(),
        "R_1*R_2/(R_1 + R_2)"
    );
    // ...and the expanded rational form folds straight back.
    let folded = ctx
        .parse_circuit("R_1*R_2/(R_1 + R_2)")
        .unwrap()
        .fold_parallel();
    assert!(folded.is_parallel());
    assert_eq!(folded.to_infix_circuit(), p.to_infix_circuit());

    // Nested parallels fold into one node with the branches flattened.
    let nested = ctx
        .parse_circuit("R_1 || (R_2 || R_3)")
        .unwrap()
        .fold_parallel();
    assert_eq!(nested.to_infix_circuit().matches("||").count(), 2);
    assert_eq!(
        nested.expand_parallel().simplify().to_infix(),
        ctx.parse("1/(1/R_1 + 1/R_2 + 1/R_3)")
            .unwrap()
            .simplify()
            .to_infix()
    );
    assert_eq!(
        nested.expand_parallel_cancel().simplify().to_infix(),
        nested.expand_parallel().simplify().to_infix()
    );

    // LaTeX always renders the parallel operator as `\parallel`.
    assert!(p.to_latex().contains("parallel"));
    // The RC branch folds too: R || (1/(s*C)) expands to R/(1 + s*R*C).
    let rc = ctx.parse_circuit("R_1 || (1/(s*C))").unwrap();
    assert!(rc.is_parallel());
    assert_eq!(
        rc.expand_parallel().simplify().to_infix(),
        ctx.parse("1/(C*s + 1/R_1)").unwrap().simplify().to_infix()
    );
    let folded_rc = ctx
        .parse_circuit("R_1/(1 + s*C*R_1)")
        .unwrap()
        .fold_parallel();
    assert!(folded_rc.to_infix_circuit().contains("||"));
    // Guards: a plain voltage divider must not be folded into a parallel.
    let divider = ctx
        .parse_circuit("R_1/(R_1 + R_2)")
        .unwrap()
        .fold_parallel();
    assert!(!divider.is_parallel());
    let _ = r1;
    let _ = r2;
    let _ = r3;
}

// ----------------------------------------------------------------------
// 5. Calculus and solving
// ----------------------------------------------------------------------

#[test]
fn calculus_operations() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let n = ctx.symbol("n");
    let k = ctx.symbol("k");

    // Derivatives, including higher order.
    assert_eq!(x.powi(3).diff(&x).to_infix(), "3*x^2");
    assert_eq!(x.sin().diff(&x).to_infix(), "cos(x)");
    assert_eq!(x.powi(5).diff_n(&x, 2).simplify().to_infix(), "20*x^3");
    assert_eq!(x.powi(3).diff_n(&x, 0), x.powi(3));

    // Series around 0 and around a point.
    let taylor = x.sin().series(&x, &ctx.zero(), 6);
    let text = taylor.to_infix();
    assert!(text.contains("O(x^6)"), "series = {text}");
    assert!(text.contains("x^3/6"), "series = {text}");
    let around = x.powi(2).series(&x, &ctx.one(), 3);
    assert!(
        around.to_infix().contains("(x - 1)"),
        "series = {}",
        around.to_infix()
    );

    // Limits.
    assert_eq!(
        (x.sin() / x.clone())
            .limit(&x, &ctx.zero(), LimitDir::Both)
            .to_infix(),
        "1"
    );
    assert_eq!(
        (ctx.one() / x.clone())
            .limit(&x, &ctx.zero(), LimitDir::Right)
            .to_infix(),
        "oo"
    );

    // Integrals.
    assert_eq!(x.powi(2).integrate(&x).to_infix(), "x^3/3");
    assert_eq!(
        x.powi(2)
            .integrate_definite(&x, &ctx.zero(), &ctx.one())
            .to_infix(),
        "1/3"
    );
    assert_eq!(
        x.exp()
            .integrate_definite(&x, &ctx.zero(), &ctx.one())
            .simplify()
            .to_infix(),
        ctx.parse("exp(1) - 1").unwrap().simplify().to_infix()
    );

    // Summation.
    assert_eq!(
        k.summation(&k, &ctx.one(), &n).simplify().to_infix(),
        ctx.parse("n^2/2 + n/2").unwrap().simplify().to_infix()
    );

    // Solving.
    let roots: Vec<String> = (x.powi(2) - 1)
        .solve(&x)
        .iter()
        .map(|e| e.to_infix())
        .collect();
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().any(|r| r == "1"));
    assert!(roots.iter().any(|r| r == "-1"));
    let roots = (x.powi(2) - 5 * x.clone() + 6).solve(&x);
    assert_eq!(roots.len(), 2);
}

#[test]
fn groebner_and_polynomial_systems() {
    let ctx = Context::new();
    let vars = ctx.symbols("x y");
    let (x, y) = (&vars[0], &vars[1]);
    let polys = [x.powi(2) + y.powi(2) - 1, x.clone() - y.clone()];

    let basis = ctx
        .groebner(&polys, &vars, MonomialOrder::GRevLex, None)
        .unwrap();
    let text: Vec<String> = basis.iter().map(|e| e.simplify().to_infix()).collect();
    assert!(text.iter().any(|t| t.contains("x - y")), "basis = {text:?}");
    assert!(
        text.iter().any(|t| t.contains("y^2") && t.contains("1/2")),
        "basis = {text:?}"
    );

    // The same ideal over F_p.
    let fp = ctx
        .groebner(&polys, &vars, MonomialOrder::Lex, Some(1_000_000_007))
        .unwrap();
    assert!(!fp.is_empty());
    assert!(fp.iter().all(|e| e.free_symbols().len() <= 2));

    // Zero-dimensional solving.
    let solutions = ctx.solve_system(&polys, &vars).unwrap();
    assert_eq!(solutions.len(), 2);
    for solution in &solutions {
        assert_eq!(solution.len(), 2);
        let (vx, ex) = &solution[0];
        assert_eq!(*vx, *x);
        let (vy, ey) = &solution[1];
        assert_eq!(*vy, *y);
        // x == y on every branch of x^2 + y^2 = 1, x = y.
        assert_eq!(ex.to_infix(), ey.to_infix());
    }

    // An inconsistent system has no solutions.
    let inconsistent = [x.clone(), x.clone() + 1];
    assert!(ctx
        .solve_system(&inconsistent, &[x.clone()])
        .unwrap()
        .is_empty());
    // An under-determined system is rejected.
    assert!(ctx.solve_system(&[x.clone() + y.clone()], &vars).is_err());
}

// ----------------------------------------------------------------------
// 6. Matrix algebra
// ----------------------------------------------------------------------

#[test]
fn matrix_construction_and_ops() {
    let ctx = Context::new();
    let syms = ctx.symbols("a b c d");
    let (a, b, c, d) = (&syms[0], &syms[1], &syms[2], &syms[3]);
    let m = Matrix::new(
        &ctx,
        vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]],
    )
    .unwrap();
    assert_eq!(m.shape(), (2, 2));
    assert_eq!(m.rows(), 2);
    assert_eq!(m.cols(), 2);
    assert_eq!(m.get(0, 0), *a);
    assert_eq!(m[(1, 1)], *d);
    assert!(m.try_get(2, 0).is_err());
    assert_eq!(m, m.clone());

    // Transpose and LaTeX.
    assert_eq!(m.transpose()[(0, 1)], *c);
    assert!(m.to_latex().contains("\\begin{matrix}"));

    // Determinant and characteristic polynomial.
    assert_eq!(m.det().simplify().to_infix(), "a*d - b*c");
    let lam = ctx.symbol("lam");
    let cp = m.charpoly(&lam).simplify();
    assert!(cp.to_infix().contains("lam^2"));

    // Element-wise sums/differences and the matrix product.
    let eye = Matrix::eye(&ctx, 2);
    assert_eq!(((&m + &eye) - &eye).simplify(), m.simplify());
    assert_eq!((&eye * &eye).simplify(), eye);
    assert_eq!((&m - &m).simplify().to_string(), "Matrix([[0, 0], [0, 0]])");
    let prod = &m * &eye;
    assert_eq!(prod, m);
    let column = Matrix::new(&ctx, vec![vec![ctx.one()], vec![ctx.zero()]]).unwrap();
    let out = &m * &column;
    assert_eq!(out.shape(), (2, 1));
    assert_eq!(out[(0, 0)], *a);

    // Scalar scaling in both orders.
    assert_eq!((&m * ctx.int(2))[(0, 0)], (a.clone() * 2));
    assert_eq!((ctx.int(2) * &m)[(0, 0)], (a.clone() * 2));
    assert_eq!((-&m)[(0, 0)], -a.clone());

    // apply / simplify / subs.
    let scaled = m.apply(|e| e * ctx.int(2));
    assert_eq!(scaled[(0, 0)], (a.clone() * 2));
    let substituted = m.subs(&[
        (a.clone(), ctx.int(1)),
        (b.clone(), ctx.int(2)),
        (c.clone(), ctx.int(3)),
        (d.clone(), ctx.int(4)),
    ]);
    assert_eq!(substituted.det().simplify().to_infix(), "-2");
    assert_eq!(Matrix::zeros(&ctx, 2, 3).shape(), (2, 3));

    // rref / solve / inv.
    let numeric = Matrix::new(
        &ctx,
        vec![vec![ctx.int(2), ctx.one()], vec![ctx.one(), ctx.one()]],
    )
    .unwrap();
    let (rref, pivots) = numeric.rref().unwrap();
    assert_eq!(
        (
            rref[(0, 0)].to_infix().as_str(),
            rref[(1, 1)].to_infix().as_str()
        ),
        ("1", "1")
    );
    assert_eq!(pivots, vec![0, 1]);
    let solution = numeric.solve(&[ctx.int(3), ctx.int(2)]).unwrap();
    assert_eq!(solution[0].simplify().to_infix(), "1");
    assert_eq!(solution[1].simplify().to_infix(), "1");
    let inverse = numeric.inv().unwrap();
    assert_eq!(
        (&numeric * &inverse).simplify().to_string(),
        "Matrix([[1, 0], [0, 1]])"
    );
    let singular = Matrix::new(
        &ctx,
        vec![vec![ctx.one(), ctx.one()], vec![ctx.one(), ctx.one()]],
    )
    .unwrap();
    assert!(singular.inv().is_err());
    // A rank-deficient coefficient matrix is rejected even when the system is
    // consistent: returning one arbitrary point would silently drop the
    // affine solution family. Use `gauss_jordan_solve` for the family.
    assert!(singular.solve(&[ctx.one(), ctx.one()]).is_err());
    assert!(singular.solve(&[ctx.one(), ctx.int(2)]).is_err());
    let (solution, params) = singular
        .gauss_jordan_solve(&[ctx.one(), ctx.one()])
        .unwrap();
    assert_eq!(solution.shape(), (2, 1));
    assert_eq!(params.shape(), (1, 1));

    // Shape validation.
    assert!(Matrix::new(&ctx, vec![vec![a.clone()], vec![b.clone(), c.clone()]]).is_err());
    assert!(Matrix::from_flat(&ctx, 2, 2, vec![a.clone()]).is_err());
    assert_eq!(Matrix::new(&ctx, vec![]).unwrap().shape(), (0, 0));
}

#[test]
fn matrix_eigenvalues() {
    let ctx = Context::new();

    // 2x2 symbolic: two eigenvalues.
    let syms = ctx.symbols("a b c d");
    let (a, b, c, d) = (&syms[0], &syms[1], &syms[2], &syms[3]);
    let m = Matrix::new(
        &ctx,
        vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]],
    )
    .unwrap();
    let roots = m.eigenvals().unwrap();
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().all(|(_, mult)| *mult == 1));

    // 3x3 defective/repeated spectrum: 1 (twice) and 2.
    let m3 = Matrix::new(
        &ctx,
        vec![
            vec![ctx.one(), ctx.one(), ctx.zero()],
            vec![ctx.zero(), ctx.one(), ctx.zero()],
            vec![ctx.zero(), ctx.zero(), ctx.int(2)],
        ],
    )
    .unwrap();
    let roots = m3.eigenvals().unwrap();
    assert_eq!(roots.len(), 2);
    assert!(roots.iter().any(|(e, m)| e.to_infix() == "1" && *m == 2));
    assert!(roots.iter().any(|(e, m)| e.to_infix() == "2" && *m == 1));

    // Diagonal symbolic 3x3.
    let diag = Matrix::new(
        &ctx,
        vec![
            vec![a.clone(), ctx.zero(), ctx.zero()],
            vec![ctx.zero(), b.clone(), ctx.zero()],
            vec![ctx.zero(), ctx.zero(), c.clone()],
        ],
    )
    .unwrap();
    let roots = diag.eigenvals().unwrap();
    let names: Vec<String> = roots.iter().map(|(e, _)| e.to_infix()).collect();
    for expected in ["a", "b", "c"] {
        assert!(names.iter().any(|n| n == expected), "roots = {names:?}");
    }

    // 0x0 and 1x1 edge cases.
    assert!(Matrix::new(&ctx, vec![])
        .unwrap()
        .eigenvals()
        .unwrap()
        .is_empty());
    let single = Matrix::new(&ctx, vec![vec![a.clone()]]).unwrap();
    assert_eq!(single.eigenvals().unwrap(), vec![(a.clone(), 1)]);

    // A matrix whose characteristic polynomial has an irreducible degree-5
    // factor (the companion matrix of x^5 - x - 1) has no closed form.
    let (z, o) = (ctx.zero(), ctx.one());
    let companion = Matrix::new(
        &ctx,
        vec![
            vec![z.clone(), z.clone(), z.clone(), z.clone(), o.clone()],
            vec![o.clone(), z.clone(), z.clone(), z.clone(), o.clone()],
            vec![z.clone(), o.clone(), z.clone(), z.clone(), z.clone()],
            vec![z.clone(), z.clone(), o.clone(), z.clone(), z.clone()],
            vec![z.clone(), z.clone(), z.clone(), o.clone(), z.clone()],
        ],
    )
    .unwrap();
    let x = ctx.symbol("x");
    assert_eq!(companion.charpoly(&x).simplify().to_infix(), "x^5 - x - 1");
    assert_eq!(
        companion.eigenvals().unwrap_err(),
        ZymError::UnsupportedDegree5
    );
}

#[test]
fn integer_matrix_forms() {
    // det(3, 2; 1, 4) = 10; hnf/snf keep unimodular transforms.
    let m = IntMatrix::new(vec![vec![3, 2], vec![1, 4]]).unwrap();
    assert_eq!(m.shape(), (2, 2));
    assert_eq!(m.det_i64(), Some(10));
    assert_eq!(m.det().unwrap().to_string(), "10");
    assert_eq!(m.get(0, 1).to_string(), "2");

    let (h, u) = m.hnf();
    assert_eq!(h.shape(), (2, 2));
    assert_eq!(u.shape(), (2, 2));
    // H = U * A: check the identity entrywise.
    for r in 0..2 {
        for c in 0..2 {
            let prod: BigInt = (0..2)
                .map(|k| u.get(r, k) * m.get(k, c))
                .fold(BigInt::from(0), |acc, x| acc + x);
            assert_eq!(prod, h.get(r, c), "H = U*A at ({r}, {c})");
        }
    }

    let (s, su, sv) = m.snf();
    assert_eq!(s.to_rows()[0][0].to_string(), "1");
    assert_eq!(s.to_rows()[1][1].to_string(), "10");
    for r in 0..2 {
        for c in 0..2 {
            let mut prod = BigInt::from(0);
            for i in 0..2 {
                for j in 0..2 {
                    prod += su.get(r, i) * m.get(i, j) * sv.get(j, c);
                }
            }
            assert_eq!(prod, s.get(r, c), "S = U*A*V at ({r}, {c})");
        }
    }

    // LLL on a full-rank basis.
    let basis = IntMatrix::new(vec![vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 10]]).unwrap();
    let (reduced, transform) = basis.lll().unwrap();
    assert_eq!(reduced.shape(), (3, 3));
    assert_eq!(transform.shape(), (3, 3));
    assert_eq!(
        reduced.det_i64().unwrap().abs(),
        basis.det_i64().unwrap().abs()
    );
    // A dependent row set is rejected.
    let dependent = IntMatrix::new(vec![vec![1, 0], vec![2, 0]]).unwrap();
    assert!(dependent.lll().is_err());
    // Non-square shapes are allowed for HNF/SNF but not det.
    let rect = IntMatrix::new(vec![vec![1, 2, 3], vec![4, 5, 6]]).unwrap();
    assert_eq!(rect.shape(), (2, 3));
    assert!(rect.det().is_none());
    assert!(IntMatrix::new(vec![]).is_err());
}

// ----------------------------------------------------------------------
// 7. Lock-free concurrent evaluation
// ----------------------------------------------------------------------

#[test]
fn compiled_program_is_lock_free_across_threads() {
    let circuit = Circuit::new();
    let program = Arc::new(circuit.program(&[circuit.h.clone()]));
    assert!(program.num_outputs() == 1);
    assert_eq!(program.num_vars(), 1);
    assert_eq!(program.num_params(), 4);
    assert!(program.has_params());
    assert!(program.num_instructions() > 0);

    let handles: Vec<_> = (0..4)
        .map(|t| {
            let program = Arc::clone(&program);
            thread::spawn(move || {
                // Distinct parameters per thread.
                let scale = 10f64.powi(t);
                let (r1, r2) = (R1 * scale, R2 * scale);
                let params = [r1, r2, C, GM];
                let mut worst = 0.0f64;
                for i in 0..200 {
                    let s = 0.5 + i as f64 * 0.25;
                    let got = program.eval_scalar(&[s], &params).unwrap()[0];
                    let want = GM * r1 * r2 / (r1 + r2 + s * C * r1 * r2);
                    worst = worst.max((got - want).abs() / want.abs().max(1.0));
                }
                assert!(
                    worst < 1e-13,
                    "thread {t} worst deviation {worst:e} exceeds 1e-13"
                );
                scale
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn compiled_program_eval_variants() {
    let circuit = Circuit::new();
    let program = circuit.program(&[circuit.h.clone()]);

    // The folded circuit form has a `1/(s*C)` branch, whose exact pole at
    // s = 0 is evaluated away from zero here (the rational form is used for
    // the zero-frequency checks elsewhere).
    let values = [1.0, 10.0, 100.0, 1000.0];
    let real = program.eval_real(&[&values], &[R1, R2, C, GM]).unwrap();
    assert_eq!(real.len(), 1);
    assert_eq!(real[0].len(), values.len());
    for (k, s) in values.iter().enumerate() {
        assert_close(real[0][k], closed_form([*s, 0.0])[0], 1e-13, "eval_real");
    }

    // eval_real_into
    let mut out = [0.0f64; 4];
    program
        .eval_real_into(&[&values], &[R1, R2, C, GM], &mut [&mut out])
        .unwrap();
    assert_eq!(out, real[0].as_slice());

    // eval_complex (single point)
    let s = [0.0, 2.0 * std::f64::consts::PI * 1.0e4];
    let got = program.eval_complex(&[s], &[R1, R2, C, GM]).unwrap();
    let want = closed_form(s);
    assert_close(got[0][0], want[0], 1e-13, "eval_complex re");
    assert_close(got[0][1], want[1], 1e-13, "eval_complex im");

    // eval_complex_aos_into
    let vars: Vec<[f64; 2]> = values.iter().map(|&s| [0.0, s]).collect();
    let mut aos = vec![[0.0f64; 2]; values.len()];
    program
        .eval_complex_aos_into(&[&vars], &[R1, R2, C, GM], &mut [&mut aos])
        .unwrap();
    for (k, s) in values.iter().enumerate() {
        let want = closed_form([0.0, *s]);
        assert_close(aos[k][0], want[0], 1e-13, "eval_complex_aos_into");
    }

    // eval_complex_soa_into with complex params, and the real-params variant.
    let re = vec![0.0f64; values.len()];
    let im: Vec<f64> = values.to_vec();
    let mut out_re = vec![0.0f64; values.len()];
    let mut out_im = vec![0.0f64; values.len()];
    program
        .eval_complex_soa_into(
            &[&re],
            &[&im],
            &[R1, R2, C, GM],
            &[0.0; 4],
            &mut [&mut out_re],
            &mut [&mut out_im],
        )
        .unwrap();
    for (k, s) in values.iter().enumerate() {
        let want = closed_form([0.0, *s]);
        assert_close(out_re[k], want[0], 1e-13, "eval_complex_soa_into re");
        assert_close(out_im[k], want[1], 1e-13, "eval_complex_soa_into im");
    }

    let mut out_re2 = vec![0.0f64; values.len()];
    let mut out_im2 = vec![0.0f64; values.len()];
    program
        .eval_complex_soa_real_params_into(
            &[&re],
            &[&im],
            &[R1, R2, C, GM],
            &mut [&mut out_re2],
            &mut [&mut out_im2],
        )
        .unwrap();
    assert_eq!(out_re, out_re2);
    assert_eq!(out_im, out_im2);

    // A parameter-length mismatch is reported, not silently ignored.
    assert!(program.eval_scalar(&[1.0], &[1.0]).is_err());
    assert!(program.eval_real(&[&values], &[1.0, 2.0, 3.0, 4.0]).is_ok());
    assert!(program
        .eval_real_into(&[&values], &[1.0], &mut [&mut out])
        .is_err());
}

// ----------------------------------------------------------------------
// 8. Sweep sessions: accuracy and zero allocation
// ----------------------------------------------------------------------

#[test]
fn sweep_session_accuracy() {
    let circuit = Circuit::new();
    let program = circuit.program(&[circuit.h.clone()]);
    let params = [R1, R2, C, GM];
    let frequencies = [1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7];

    // Real session.
    let mut real = program.create_real_session(frequencies.len());
    for (k, f) in frequencies.iter().enumerate() {
        real.var_mut(0)[k] = *f;
    }
    real.run_params(&params).unwrap();
    for (k, f) in frequencies.iter().enumerate() {
        assert_close(
            real.out(0)[k],
            closed_form([*f, 0.0])[0],
            1e-13,
            "real session",
        );
    }
    assert_eq!(real.num_points(), frequencies.len());
    assert_eq!(real.num_vars(), 1);
    assert_eq!(real.num_outputs(), 1);
    assert_eq!(real.num_params(), 4);
    assert_eq!(real.params(), params);

    // Interleaved complex session.
    let mut complex = program.create_complex_session(frequencies.len());
    for (k, f) in frequencies.iter().enumerate() {
        complex.var_mut(0)[k] = [0.0, 2.0 * std::f64::consts::PI * f];
    }
    complex.run_params(&params).unwrap();
    for (k, f) in frequencies.iter().enumerate() {
        let want = closed_form([0.0, 2.0 * std::f64::consts::PI * f]);
        assert_close(complex.out(0)[k][0], want[0], 1e-13, "complex session re");
        assert_close(complex.out(0)[k][1], want[1], 1e-13, "complex session im");
    }

    // Split (SoA) complex session.
    let mut soa = program.create_complex_soa_session(frequencies.len());
    for (k, f) in frequencies.iter().enumerate() {
        soa.var_re_mut(0)[k] = 0.0;
        soa.var_im_mut(0)[k] = 2.0 * std::f64::consts::PI * f;
    }
    soa.run_params(&params).unwrap();
    for (k, f) in frequencies.iter().enumerate() {
        let want = closed_form([0.0, 2.0 * std::f64::consts::PI * f]);
        assert_close(soa.out_re(0)[k], want[0], 1e-13, "soa session re");
        assert_close(soa.out_im(0)[k], want[1], 1e-13, "soa session im");
    }
    // The complex-parameter path agrees bit-for-bit on real parameters.
    soa.run_complex_params(&params, &[0.0; 4]).unwrap();
    for (k, f) in frequencies.iter().enumerate() {
        let want = closed_form([0.0, 2.0 * std::f64::consts::PI * f]);
        assert_close(soa.out_re(0)[k], want[0], 1e-13, "soa complex params re");
        assert_close(soa.out_im(0)[k], want[1], 1e-13, "soa complex params im");
    }
}

#[test]
fn sweep_sessions_are_zero_allocation() {
    let circuit = Circuit::new();
    let outputs = [
        circuit.h.clone(),
        circuit.h.diff(&circuit.params[0]),
        circuit.h.diff(&circuit.params[2]),
    ];
    let program = circuit.program(&outputs);
    let params = [R1, R2, C, GM];
    // 1024 points x 22 instructions stays below the parallel-dispatch
    // threshold, so the whole sweep runs on this thread with no scratch
    // growth after the warm-up.
    const N: usize = 1024;

    // Real session.
    let mut real = program.create_real_session(N);
    for k in 0..N {
        real.var_mut(0)[k] = 0.5 + k as f64;
    }
    real.run_params(&params).unwrap(); // warm-up
    let (_, allocs) = count_allocations(|| real.run_params(&params).unwrap());
    assert_eq!(
        allocs, 0,
        "RealSweepSession::run_params allocated {allocs} time(s)"
    );
    // The stored parameters are reused by `run()` with no allocation either.
    let (_, allocs) = count_allocations(|| real.run().unwrap());
    assert_eq!(
        allocs, 0,
        "RealSweepSession::run allocated {allocs} time(s)"
    );

    // Interleaved complex session.
    let mut complex = program.create_complex_session(N);
    for k in 0..N {
        complex.var_mut(0)[k] = [0.0, 0.5 + k as f64];
    }
    complex.run_params(&params).unwrap();
    let (_, allocs) = count_allocations(|| complex.run_params(&params).unwrap());
    assert_eq!(
        allocs, 0,
        "ComplexSweepSession::run_params allocated {allocs} time(s)"
    );

    // Split complex session.
    let mut soa = program.create_complex_soa_session(N);
    for k in 0..N {
        soa.var_re_mut(0)[k] = 0.0;
        soa.var_im_mut(0)[k] = 0.5 + k as f64;
    }
    soa.run_params(&params).unwrap();
    let (_, allocs) = count_allocations(|| soa.run_params(&params).unwrap());
    assert_eq!(
        allocs, 0,
        "ComplexSoaSweepSession::run_params allocated {allocs} time(s)"
    );
    soa.run_complex_params(&params, &[0.0; 4]).unwrap();
    let (_, allocs) = count_allocations(|| soa.run_complex_params(&params, &[0.0; 4]).unwrap());
    assert_eq!(
        allocs, 0,
        "ComplexSoaSweepSession::run_complex_params allocated {allocs} time(s)"
    );
}

// ----------------------------------------------------------------------
// 9. WGSL generation
// ----------------------------------------------------------------------

#[test]
fn wgsl_generation() {
    let circuit = Circuit::new();
    let program = circuit.program(&[circuit.h.clone()]);
    for precision in [WgslPrecision::F32, WgslPrecision::F64] {
        let wgsl = program.emit_wgsl(precision).unwrap();
        assert!(wgsl.contains("@compute"), "precision {precision:?}");
        assert!(wgsl.contains("@workgroup_size"), "precision {precision:?}");
        assert!(wgsl.contains("fn main"), "precision {precision:?}");
        // The program reads per-sweep parameters, so the parameter binding and
        // its storage buffer must be emitted.
        assert!(wgsl.contains("@binding(3)"), "precision {precision:?}");
    }
}

// ----------------------------------------------------------------------
// 10. Zero-leak audit
// ----------------------------------------------------------------------

#[test]
fn zero_leak_audit() {
    let ctx = Context::new();
    let syms = ctx.symbols("x y a b c d R_1 R_2");
    let x = &syms[0];
    let (a, b, c, d) = (&syms[2], &syms[3], &syms[4], &syms[5]);
    let (r1, r2) = (&syms[6], &syms[7]);

    // One warm-up round so lazily-created internals are not part of the delta.
    for i in 0..1 {
        let expr = ctx
            .parse(&format!("(x + {i})^2 + sin(x)*y + R_1*R_2/(R_1 + R_2)"))
            .unwrap();
        let _ = expr.simplify();
        let _ = expr.fold_parallel();
        let _ = expr.integrate(x);
        let m = Matrix::new(
            &ctx,
            vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]],
        )
        .unwrap();
        let _ = m.eigenvals();
        let _ = expr.to_latex();
        let _ = r1;
        let _ = r2;
    }
    let start = ctx.stats();

    for i in 0..500 {
        let expr = ctx
            .parse(&format!("(x + {i})^2 + sin(x)*y + R_1*R_2/(R_1 + R_2)"))
            .unwrap();
        let simplified = expr.simplify();
        let folded = simplified.clone().fold_parallel();
        let _ = simplified.integrate(x);
        let matrix = Matrix::new(
            &ctx,
            vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]],
        )
        .unwrap();
        let _ = matrix.eigenvals().unwrap();
        let _ = folded.to_latex();
        let _ = folded.to_infix_circuit();
    }

    let stats = ctx.stats();
    assert_eq!(
        stats.base_big,
        start.base_big,
        "base_big grew from {} to {} over 500 rounds (delta = {})",
        start.base_big,
        stats.base_big,
        stats.base_big as i64 - start.base_big as i64
    );
    assert_eq!(
        stats.scratch_nodes, 0,
        "scratch_nodes leaked: {} node(s) left behind",
        stats.scratch_nodes
    );
}

// ----------------------------------------------------------------------
// 11. Raw escape hatches and stats
// ----------------------------------------------------------------------

#[test]
fn raw_escape_hatches() {
    use zym::raw;

    let ctx = Context::new();
    let x = ctx.symbol("x");

    // Raw id round-trip.
    let id = x.raw_id();
    assert_eq!(ctx.wrap_raw(id), x);
    assert_eq!(raw::zym_core::ExprId::ZERO, ctx.zero().raw_id());

    // with_arena / with_arena_mut.
    let n_children = ctx.with_arena(|arena| {
        arena
            .children_of(ctx.parse("x + 1").unwrap().raw_id())
            .len()
    });
    assert_eq!(n_children, 2);
    let y = ctx.with_arena_mut(|arena| {
        let id = arena.fun(
            raw::zym_core::RegionKind::Base,
            raw::zym_core::FunKind::Cos,
            &[x.raw_id()],
        );
        ctx.wrap_raw(id)
    });
    assert_eq!(y, x.cos());
    assert_eq!(y.to_infix(), "cos(x)");

    // Raw engine crates are re-exported.
    let infix = ctx.with_arena(|arena| raw::zym_syntax::format_infix(arena, x.raw_id()));
    assert_eq!(infix, "x");
    let _ = raw::zym_jit::WgslProfile::F32;
    let _ = raw::zym_groebner::MonomialOrder::Lex;
    let _ = raw::zym_calculus::Direction::Both;
    let _ = raw::zym_linalg::IntMatrix::identity(2);
    let _ = raw::zym_poly::MAX_ARRAY_SIZE;
    let _: Option<raw::zym_factor::Factorization> = None;
    let _ = raw::zym_rules::BATCH_PARALLEL_MIN_EXPRS;
}

#[test]
fn context_stats_and_batch_simplification() {
    let ctx = Context::new();
    let before = ctx.stats();
    // Interning the same expression twice must not grow the base region.
    let _ = ctx.parse("x^2 + 1").unwrap();
    let mid = ctx.stats();
    let _ = ctx.parse("x^2 + 1").unwrap();
    let after = ctx.stats();
    assert_eq!(mid.base_nodes, after.base_nodes);
    assert_eq!(after.scratch_nodes, 0);
    assert_eq!(after.base_big, before.base_big);

    // Batch simplification delegates to the multi-core stage-1 pass.
    let batch = vec![
        ctx.parse("sin(x)^2 + cos(x)^2").unwrap(),
        ctx.parse("x + 0").unwrap(),
        ctx.parse("1*x").unwrap(),
    ];
    let out = ctx.simplify_batch(&batch).unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].to_infix(), "1");
    assert_eq!(out[1].to_infix(), "x");
    assert_eq!(out[2].to_infix(), "x");
    assert_eq!(ctx.stats().scratch_nodes, 0);
}

#[test]
fn formatting_round_trips() {
    let ctx = Context::new();
    let exprs = [
        "x + y*z",
        "sin(x)/2",
        "R_1 || R_2",
        "(x + 1)/(x - 1)",
        "sqrt(x^2 + 1)",
    ];
    for text in exprs {
        let parsed = ctx.parse_circuit(text).unwrap();
        let printed = parsed.to_infix_circuit();
        let reparsed = ctx.parse_circuit(&printed).unwrap();
        assert_eq!(reparsed, parsed, "round trip of {text:?} via {printed:?}");
        // LaTeX printing never panics and is non-empty.
        assert!(!parsed.to_latex().is_empty());
        assert!(!parsed.to_infix_with(&FormatConfig::canonical()).is_empty());
    }
    // Display uses infix.
    assert_eq!(format!("{}", ctx.parse("x + 1").unwrap()), "x + 1");
    assert_eq!(format!("{:?}", ctx.int(1)), "Expr(1)");
}

#[test]
fn custom_function_arguments_survive_simplification() {
    let ctx = Context::new();

    let expr = ctx.parse("g(sin(x)^2 + cos(x)^2, y)").unwrap();
    assert_eq!(
        expr.simplify(),
        ctx.parse("g(1, y)").unwrap(),
        "two-argument custom function lost or shifted an argument"
    );
    assert_eq!(
        expr.simplify().to_infix(),
        "g(1, y)",
        "display form of the simplified custom function"
    );

    let nested = ctx.parse("f(g(sin(x)^2 + cos(x)^2, x + 0), y)").unwrap();
    assert_eq!(
        nested.simplify(),
        ctx.parse("f(g(1, x), y)").unwrap(),
        "nested custom functions lost or shifted an argument"
    );

    let zero_arg = ctx.parse("h()").unwrap();
    assert_eq!(
        zero_arg.simplify(),
        zero_arg,
        "zero-argument custom function did not survive simplify"
    );
}

#[test]
fn arbitrary_precision_facade_surface() {
    let ctx = Context::new();
    let tiny = ctx.bigfloat_str("1.380649e-23", 40).unwrap();
    assert_eq!(tiny.to_infix(), "1.380649e-23");
    assert!(tiny.to_latex().contains("10^{-23}"));

    let pi40 = ctx.pi().evalf_mp(40);
    assert!(
        pi40.to_infix()
            .starts_with("3.141592653589793238462643383279502884197"),
        "{}",
        pi40.to_infix()
    );

    // 1/(1 + 3i): real part 1/10, imaginary part -3/10.
    let h = ctx.parse("1/(1 + 3*i)").unwrap();
    let (re, im) = h.as_real_imag();
    let re_v = re.evalf().unwrap();
    let im_v = im.evalf().unwrap();
    assert!((re_v - 0.1).abs() < 1e-12, "{re_v}");
    assert!((im_v + 0.3).abs() < 1e-12, "{im_v}");

    let s = ctx.symbol("s");
    let poly = ctx.parse("(s + 100)*(s + 10^6)*(s + 10^10)").unwrap();
    let roots = poly.poly_nroots(&s, 40).unwrap();
    assert_eq!(roots.len(), 3);
    let mut values: Vec<f64> = roots.iter().map(|r| r.evalf().unwrap()).collect();
    values.sort_by(|a, b| a.total_cmp(b));
    for (got, want) in values.iter().zip([-1e10, -1e6, -1e2]) {
        assert!(((got - want) / want).abs() < 1e-12, "{got} vs {want}");
    }
    assert_eq!(ctx.pi().conjugate(), ctx.pi());
}

#[test]
fn recursive_assumptions_are_shared_with_wasm_and_python() {
    let ctx = Context::new();
    let (r1, r2, c, w) = (
        ctx.symbol("R1"),
        ctx.symbol("R2"),
        ctx.symbol("C"),
        ctx.symbol("w"),
    );
    let h = ctx.one() + ctx.i() * w.clone() * r1.clone() * r2.clone() * c.clone();
    let inv = h.powi(-1);
    ctx.with_arena(|a| {
        use zym::raw::zym_core::{Predicate, Tri};
        assert_eq!(a.ask(inv.raw_id(), Predicate::Finite), Tri::Unknown);
    });

    // Explicit positivity makes the same shape finite.
    let ctx2 = Context::new();
    ctx2.assume(zym::Assumptions::POSITIVE).unwrap();
    let r1 = ctx2.symbol("R1");
    let r2 = ctx2.symbol("R2");
    let c = ctx2.symbol("C");
    let w = ctx2.symbol("w");
    let h = ctx2.one() + ctx2.i() * w.clone() * r1.clone() * r2.clone() * c.clone();
    let inv = h.powi(-1);
    ctx2.with_arena(|a| {
        use zym::raw::zym_core::{Predicate, Tri};
        assert_eq!(a.ask(inv.raw_id(), Predicate::Finite), Tri::True);
        assert_eq!(
            a.ask(
                (r1.clone() + ctx2.i() * w.clone()).raw_id(),
                Predicate::Real
            ),
            Tri::False
        );
    });
}
