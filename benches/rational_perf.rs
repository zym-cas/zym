//! native opaque-atom rational engine and factored
//! denominator `together` / `cancel` / `rat_normal`.
//!
//! The workload mirrors the Gravica benchmark (Schwarzschild / FLRW metric
//! inverse and Christoffel symbols, Reissner–Nordström and Kerr components):
//! every algebraic result goes through `simplify(e) = cancel(together(e))`,
//! exactly like Gravica's `Expression.together().cancel()`.
//!
//! Run a subset with e.g. `cargo bench --bench rational_perf -- flrw`.
//! Set `ZYM_STAGE_TRACE=1` to print the internal stage breakdown.

use std::time::Instant;

use zym_core::{Arena, ExprId, FunKind, RegionKind, SymbolId};
use zym_rules::{cancel, diff, rat_normal, together};

// ----------------------------------------------------------------------
// Expression helpers
// ----------------------------------------------------------------------

fn b() -> RegionKind {
    RegionKind::Base
}

fn sym(a: &Arena, name: &str) -> ExprId {
    a.intern_sym(b(), a.symbol(name))
}

fn int(a: &Arena, v: i64) -> ExprId {
    a.int(b(), v)
}

fn add(a: &Arena, xs: &[ExprId]) -> ExprId {
    a.add(b(), xs)
}

fn mul(a: &Arena, xs: &[ExprId]) -> ExprId {
    a.mul(b(), xs)
}

fn powi(a: &Arena, base: ExprId, k: i64) -> ExprId {
    a.pow(b(), base, int(a, k))
}

fn inv(a: &Arena, e: ExprId) -> ExprId {
    powi(a, e, -1)
}

fn fun(a: &Arena, k: FunKind, arg: ExprId) -> ExprId {
    a.intern_fun(b(), k, &[arg])
}

fn sin(a: &Arena, x: ExprId) -> ExprId {
    fun(a, FunKind::Sin, x)
}

fn cos(a: &Arena, x: ExprId) -> ExprId {
    fun(a, FunKind::Cos, x)
}

fn exp(a: &Arena, x: ExprId) -> ExprId {
    fun(a, FunKind::Exp, x)
}

fn custom_fun(a: &Arena, name: &str, args: &[ExprId]) -> ExprId {
    a.intern_custom_fun(b(), a.symbol(name), args)
}

/// `cancel(together(e))`, matching Gravica's `simplify`.
fn simplify(a: &Arena, e: ExprId) -> ExprId {
    cancel(a, together(a, e))
}

fn report(label: &str, iters: u64, secs: f64, extra: &str) {
    println!(
        "  {label:<44} {:>11.3} us/iter  {:>6} iters  {extra}",
        secs * 1e6 / iters as f64,
        iters
    );
}

fn time<F: FnMut()>(iters: u64, mut f: F) -> f64 {
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64()
}

/// Picks an iteration count targeting ~0.15 s from one warm-up sample.
fn auto_iters<F: FnMut()>(mut f: F) -> u64 {
    let t0 = Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64().max(1e-9);
    ((0.15 / one) as u64).clamp(1, 200_000)
}

// ----------------------------------------------------------------------
// Metric pipeline (Gravica-shaped)
// ----------------------------------------------------------------------

fn zero() -> ExprId {
    ExprId::ZERO
}

/// Laplace-expansion determinant, exactly like Gravica's `symbolic_det`.
fn symbolic_det(a: &Arena, m: &[Vec<ExprId>]) -> ExprId {
    let n = m.len();
    if n == 1 {
        return m[0][0];
    }
    if n == 2 {
        return simplify(
            a,
            a.sub(
                b(),
                mul(a, &[m[0][0], m[1][1]]),
                mul(a, &[m[0][1], m[1][0]]),
            ),
        );
    }
    let mut det = zero();
    for j in 0..n {
        if m[0][j] == zero() {
            continue;
        }
        let mut minor = Vec::with_capacity(n - 1);
        for i in 1..n {
            let mut row = Vec::with_capacity(n - 1);
            for c in 0..n {
                if c != j {
                    row.push(m[i][c]);
                }
            }
            minor.push(row);
        }
        let cofactor = symbolic_det(a, &minor);
        let term = mul(a, &[m[0][j], cofactor]);
        det = if j % 2 == 0 {
            add(a, &[det, term])
        } else {
            a.sub(b(), det, term)
        };
    }
    simplify(a, det)
}

/// Cofactor inverse, exactly like Gravica's `symbolic_inverse`.
fn symbolic_inverse(a: &Arena, m: &[Vec<ExprId>]) -> Vec<Vec<ExprId>> {
    let n = m.len();
    let det = symbolic_det(a, m);
    let inv_det = inv(a, det);
    let mut cof = vec![vec![zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut minor = Vec::with_capacity(n - 1);
            for r in 0..n {
                if r == i {
                    continue;
                }
                let mut row = Vec::with_capacity(n - 1);
                for c in 0..n {
                    if c != j {
                        row.push(m[r][c]);
                    }
                }
                minor.push(row);
            }
            let dm = symbolic_det(a, &minor);
            let signed = if (i + j) % 2 == 0 { dm } else { a.neg(b(), dm) };
            cof[i][j] = simplify(a, mul(a, &[signed, inv_det]));
        }
    }
    let mut out = vec![vec![zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = cof[j][i];
        }
    }
    out
}

fn identity_4() -> Vec<Vec<ExprId>> {
    let mut m = vec![vec![zero(); 4]; 4];
    for i in 0..4 {
        m[i][i] = ExprId::ONE;
    }
    m
}

/// Raw first-kind Christoffel entries `½(∂_b g_ac + ∂_c g_ab - ∂_a g_bc)`,
/// with the `(b,c)` symmetry filled in.
fn christoffel_first_raw(
    a: &Arena,
    g: &[Vec<ExprId>],
    coords: &[SymbolId],
) -> Vec<Vec<Vec<ExprId>>> {
    let n = coords.len();
    let mut first = vec![vec![vec![zero(); n]; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in j..n {
                let d = |e: ExprId, v: usize| diff(a, e, coords[v]);
                let term = add(
                    a,
                    &[d(g[i][k], j), d(g[i][j], k), a.neg(b(), d(g[j][k], i))],
                );
                let val = simplify(a, mul(a, &[a.rat(b(), 1, 2), term]));
                first[i][j][k] = val;
                first[i][k][j] = val;
            }
        }
    }
    first
}

/// Second-kind entries `g^{ad} Γ_{dbc}`.
fn christoffel_second_raw(
    a: &Arena,
    g_inv: &[Vec<ExprId>],
    first: &[Vec<Vec<ExprId>>],
) -> Vec<Vec<Vec<ExprId>>> {
    let n = first.len();
    let mut second = vec![vec![vec![zero(); n]; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in j..n {
                let mut terms = Vec::new();
                for d in 0..n {
                    let gad = g_inv[i][d];
                    if gad == zero() {
                        continue;
                    }
                    let gdbc = first[d][j][k];
                    if gdbc == zero() {
                        continue;
                    }
                    terms.push(mul(a, &[gad, gdbc]));
                }
                let val = simplify(a, add(a, &terms));
                second[i][j][k] = val;
                second[i][k][j] = val;
            }
        }
    }
    second
}

// ----------------------------------------------------------------------
// Metric definitions
// ----------------------------------------------------------------------

fn flrw_metric(a: &Arena) -> (Vec<Vec<ExprId>>, Vec<SymbolId>, Vec<ExprId>) {
    let t = a.symbol("t");
    let r = a.symbol("r");
    let th = a.symbol("theta");
    let ph = a.symbol("phi");
    let tr = sym(a, "t");
    let rr = sym(a, "r");
    let theta = sym(a, "theta");
    let kk = sym(a, "k");
    let _ = ph;
    let scale = custom_fun(a, "a", &[tr]);
    let a2 = powi(a, scale, 2);
    let sinth = sin(a, theta);
    let mut g = identity_4();
    g[0][0] = ExprId::ONE;
    g[1][1] = a.neg(
        b(),
        mul(
            a,
            &[
                a2,
                inv(a, a.sub(b(), ExprId::ONE, mul(a, &[kk, powi(a, rr, 2)]))),
            ],
        ),
    );
    g[2][2] = a.neg(b(), mul(a, &[a2, powi(a, rr, 2)]));
    g[3][3] = a.neg(b(), mul(a, &[a2, powi(a, rr, 2), powi(a, sinth, 2)]));
    let coords = vec![t, r, th, ph];
    let syms = vec![tr, rr, theta, kk, scale];
    (g, coords, syms)
}

fn flrw_inverse_direct(a: &Arena, syms: &[ExprId]) -> Vec<Vec<ExprId>> {
    let (tr, rr, theta, kk, scale) = (syms[0], syms[1], syms[2], syms[3], syms[4]);
    let _ = tr;
    let a2 = powi(a, scale, 2);
    let sinth = sin(a, theta);
    let mut g = identity_4();
    g[0][0] = ExprId::ONE;
    g[1][1] = a.neg(b(), a.sub(b(), ExprId::ONE, mul(a, &[kk, powi(a, rr, 2)])));
    g[1][1] = a.mul(b(), &[g[1][1], inv(a, a2)]);
    // The canonical form above is `-(1-k r^2)/a²`; keep the reciprocal.
    g[2][2] = a.neg(b(), inv(a, mul(a, &[a2, powi(a, rr, 2)])));
    g[3][3] = a.neg(
        b(),
        inv(a, mul(a, &[a2, powi(a, rr, 2), powi(a, sinth, 2)])),
    );
    g
}

fn schwarzschild_metric(a: &Arena) -> (Vec<Vec<ExprId>>, Vec<SymbolId>) {
    let t = a.symbol("t");
    let r = a.symbol("r");
    let th = a.symbol("theta");
    let ph = a.symbol("phi");
    let rr = sym(a, "r");
    let theta = sym(a, "theta");
    let rss = sym(a, "r_s");
    let f = a.sub(b(), ExprId::ONE, mul(a, &[rss, inv(a, rr)]));
    let sinth = sin(a, theta);
    let mut g = identity_4();
    g[0][0] = f;
    g[1][1] = a.neg(b(), inv(a, f));
    g[2][2] = a.neg(b(), powi(a, rr, 2));
    g[3][3] = a.neg(b(), mul(a, &[powi(a, rr, 2), powi(a, sinth, 2)]));
    (g, vec![t, r, th, ph])
}

fn rn_metric(a: &Arena) -> (Vec<Vec<ExprId>>, Vec<SymbolId>) {
    let t = a.symbol("t");
    let r = a.symbol("r");
    let th = a.symbol("theta");
    let ph = a.symbol("phi");
    let rr = sym(a, "r");
    let theta = sym(a, "theta");
    let rss = sym(a, "r_s");
    let rqq = sym(a, "r_q");
    let f = add(
        a,
        &[
            ExprId::ONE,
            a.neg(b(), mul(a, &[rss, inv(a, rr)])),
            mul(a, &[powi(a, rqq, 2), inv(a, powi(a, rr, 2))]),
        ],
    );
    let sinth = sin(a, theta);
    let mut g = identity_4();
    g[0][0] = f;
    g[1][1] = a.neg(b(), inv(a, f));
    g[2][2] = a.neg(b(), powi(a, rr, 2));
    g[3][3] = a.neg(b(), mul(a, &[powi(a, rr, 2), powi(a, sinth, 2)]));
    (g, vec![t, r, th, ph])
}

fn kerr_metric(a: &Arena) -> (Vec<Vec<ExprId>>, Vec<SymbolId>, Vec<ExprId>) {
    let t = a.symbol("t");
    let r = a.symbol("r");
    let th = a.symbol("theta");
    let ph = a.symbol("phi");
    let tr = sym(a, "t");
    let rr = sym(a, "r");
    let theta = sym(a, "theta");
    let rss = sym(a, "r_s");
    let aa = sym(a, "a");
    let a2 = powi(a, aa, 2);
    let sinth = sin(a, theta);
    let costh = cos(a, theta);
    let sigma = add(a, &[powi(a, rr, 2), mul(a, &[a2, powi(a, costh, 2)])]);
    let delta = add(a, &[powi(a, rr, 2), a.neg(b(), mul(a, &[rss, rr])), a2]);
    let mut g = vec![vec![zero(); 4]; 4];
    g[0][0] = a.neg(
        b(),
        a.sub(b(), ExprId::ONE, mul(a, &[rss, rr, inv(a, sigma.clone())])),
    );
    g[1][1] = mul(a, &[sigma.clone(), inv(a, delta.clone())]);
    g[2][2] = sigma.clone();
    let sin2 = powi(a, sinth, 2);
    g[0][3] = a.neg(
        b(),
        mul(a, &[rss, rr, aa, sin2.clone(), inv(a, sigma.clone())]),
    );
    g[3][0] = g[0][3];
    g[3][3] = mul(
        a,
        &[
            add(
                a,
                &[
                    powi(a, rr, 2),
                    a2,
                    mul(a, &[rss, rr, a2, sin2, inv(a, sigma.clone())]),
                ],
            ),
            sin2,
        ],
    );
    let coords = vec![t, r, th, ph];
    let syms = vec![tr, rr, theta, rss, aa, sigma, delta];
    (g, coords, syms)
}

// ----------------------------------------------------------------------
// Workloads
// ----------------------------------------------------------------------

fn micro_bench(a: &Arena) {
    println!("== micro: no-op fast paths ==");
    let x = sym(a, "x");
    let y = sym(a, "y");
    let z = sym(a, "z");
    // Tiny already-collected polynomial `x^2 + 3x + 2`.
    let tiny = add(a, &[powi(a, x, 2), mul(a, &[int(a, 3), x]), int(a, 2)]);
    let n = auto_iters(|| {
        std::hint::black_box(together(a, tiny));
    });
    let secs = time(n, || {
        std::hint::black_box(together(a, tiny));
    });
    report("together(tiny polynomial)", n, secs, "");

    let n = auto_iters(|| {
        std::hint::black_box(cancel(a, tiny));
    });
    let secs = time(n, || {
        std::hint::black_box(cancel(a, tiny));
    });
    report("cancel(tiny polynomial)", n, secs, "");

    // Larger flat polynomial `(x+1)^8` (45 terms).
    let mut poly = ExprId::ONE;
    let xp1 = add(a, &[x, ExprId::ONE]);
    for _ in 0..8 {
        poly = mul(a, &[poly, xp1]);
    }
    let poly = zym_rules::expand(a, poly);
    let n = auto_iters(|| {
        std::hint::black_box(together(a, poly));
    });
    let secs = time(n, || {
        std::hint::black_box(together(a, poly));
    });
    report("together(45-term polynomial)", n, secs, "");

    let n = auto_iters(|| {
        std::hint::black_box(cancel(a, poly));
    });
    let secs = time(n, || {
        std::hint::black_box(cancel(a, poly));
    });
    report("cancel(45-term polynomial)", n, secs, "");

    // Single quotient with a pure monomial denominator: term-wise cancel.
    let monomial_den = mul(a, &[x, y, z]);
    let frac = mul(
        a,
        &[
            add(a, &[mul(a, &[x, y]), z, ExprId::ONE]),
            inv(a, monomial_den),
        ],
    );
    let n = auto_iters(|| {
        std::hint::black_box(together(a, frac));
    });
    let secs = time(n, || {
        std::hint::black_box(together(a, frac));
    });
    report("together(single monomial fraction)", n, secs, "");

    let n = auto_iters(|| {
        std::hint::black_box(cancel(a, frac));
    });
    let secs = time(n, || {
        std::hint::black_box(cancel(a, frac));
    });
    report("cancel(single monomial fraction)", n, secs, "");

    let normal = rat_normal(a, frac);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, normal));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, normal));
    });
    report("rat_normal(monomial idempotent)", n, secs, "");

    // Single quotient with a sum denominator (exact-GCD path).
    let sum_den = add(a, &[mul(a, &[y, z]), ExprId::ONE]);
    let sum_frac = mul(
        a,
        &[add(a, &[mul(a, &[x, y]), z, ExprId::ONE]), inv(a, sum_den)],
    );
    let n = auto_iters(|| {
        std::hint::black_box(cancel(a, sum_frac));
    });
    let secs = time(n, || {
        std::hint::black_box(cancel(a, sum_frac));
    });
    report("cancel(single sum-den fraction)", n, secs, "");
}

fn opaque_bench(a: &Arena) {
    println!("== opaque atoms ==");
    let x = sym(a, "x");
    let t = sym(a, "t");
    let st = sin(a, t);
    let a_t = custom_fun(a, "a", &[t]);
    let d_a = diff(a, a_t, a.symbol("t"));
    let d2_a = diff(a, d_a, a.symbol("t"));
    let ex = exp(a, x);

    let cases: [(&str, ExprId); 5] = [
        (
            "cancel (sin^2-1)/(sin-1)",
            mul(
                a,
                &[
                    a.sub(b(), powi(a, st, 2), ExprId::ONE),
                    inv(a, a.sub(b(), st, ExprId::ONE)),
                ],
            ),
        ),
        (
            "cancel (a(t)^2-1)/(a(t)-1)",
            mul(
                a,
                &[
                    a.sub(b(), powi(a, a_t, 2), ExprId::ONE),
                    inv(a, a.sub(b(), a_t, ExprId::ONE)),
                ],
            ),
        ),
        (
            "cancel derivative ratio",
            mul(
                a,
                &[
                    a.sub(b(), mul(a, &[powi(a, d_a, 2), a_t]), a_t),
                    inv(a, mul(a, &[a_t, a.sub(b(), d_a, ExprId::ONE)])),
                ],
            ),
        ),
        (
            "cancel (exp^2-1)/(exp+1)",
            mul(
                a,
                &[
                    a.sub(b(), powi(a, ex, 2), ExprId::ONE),
                    inv(a, add(a, &[ex, ExprId::ONE])),
                ],
            ),
        ),
        (
            "rat_normal FLRW Ricci a''/a",
            mul(a, &[a.neg(b(), mul(a, &[int(a, 3), d2_a])), inv(a, a_t)]),
        ),
    ];
    for (label, e) in cases {
        let n = auto_iters(|| {
            std::hint::black_box(cancel(a, e));
        });
        let secs = time(n, || {
            std::hint::black_box(cancel(a, e));
        });
        report(label, n, secs, "");
    }
}

fn flrw_bench(a: &Arena, full: bool) {
    println!("== FLRW ==");
    let (g, coords, syms) = flrw_metric(a);
    let ginv = flrw_inverse_direct(a, &syms);
    let t0 = Instant::now();
    let first = christoffel_first_raw(a, &g, &coords);
    let t_first = t0.elapsed().as_secs_f64();
    println!(
        "  christoffel first kind (40 simplify calls): {:.3} ms",
        t_first * 1e3
    );
    let t0 = Instant::now();
    let _second = christoffel_second_raw(a, &ginv, &first);
    let t_second = t0.elapsed().as_secs_f64();
    println!(
        "  christoffel second kind (40 simplify calls): {:.3} ms",
        t_second * 1e3
    );

    // 854-call `together + cancel` workload over the raw first-kind bodies and
    // the assembled second-kind sums (rebuilt here so the timed loop sees the
    // unsimplified shapes).
    let mut raw: Vec<ExprId> = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            for k in j..4 {
                let d = |e: ExprId, v: usize| diff(a, e, coords[v]);
                let term = add(
                    a,
                    &[d(g[i][k], j), d(g[i][j], k), a.neg(b(), d(g[j][k], i))],
                );
                raw.push(mul(a, &[a.rat(b(), 1, 2), term]));
            }
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            for k in j..4 {
                let mut terms = Vec::new();
                for d in 0..4 {
                    let gad = ginv[i][d];
                    if gad == zero() {
                        continue;
                    }
                    let gdbc = first[d][j][k];
                    if gdbc == zero() {
                        continue;
                    }
                    terms.push(mul(a, &[gad, gdbc]));
                }
                raw.push(add(a, &terms));
            }
        }
    }
    let calls = 854u64;
    let units = raw.len() as u64;
    let n = (calls + units - 1) / units;
    let t0 = Instant::now();
    for _ in 0..n {
        for &e in &raw {
            std::hint::black_box(simplify(a, e));
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    report("854-call together+cancel workload", n * units, secs, "");

    if full {
        // Metric inverse through the same cofactor pipeline Gravica uses.
        let t0 = Instant::now();
        let inv = symbolic_inverse(a, &g);
        let secs = t0.elapsed().as_secs_f64();
        println!("  FLRW 4x4 metric_inverse: {:.3} ms", secs * 1e3);
        std::hint::black_box(inv);
    }
}

fn schwarzschild_bench(a: &Arena) {
    println!("== Schwarzschild ==");
    let (g, coords) = schwarzschild_metric(a);
    let t0 = Instant::now();
    let first = christoffel_first_raw(a, &g, &coords);
    println!(
        "  christoffel first kind: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let ginv = symbolic_inverse(a, &g);
    let t0 = Instant::now();
    let _second = christoffel_second_raw(a, &ginv, &first);
    println!(
        "  christoffel second kind: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
}

fn rn_bench(a: &Arena, full: bool) {
    println!("== Reissner-Nordstrom ==");
    let (g, coords) = rn_metric(a);
    let t0 = Instant::now();
    let first = christoffel_first_raw(a, &g, &coords);
    println!(
        "  christoffel first kind: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let t0 = Instant::now();
    let ginv = symbolic_inverse(a, &g);
    println!(
        "  metric inverse: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let t0 = Instant::now();
    let _second = christoffel_second_raw(a, &ginv, &first);
    println!(
        "  christoffel second kind: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    if full {
        // Ricci components for `ds² = f dt² - f⁻¹ dr² - r² dΩ²`.
        let r = sym(a, "r");
        let rs = sym(a, "r_s");
        let rq = sym(a, "r_q");
        let f = add(
            a,
            &[
                ExprId::ONE,
                a.neg(b(), mul(a, &[rs, inv(a, r)])),
                mul(a, &[powi(a, rq, 2), inv(a, powi(a, r, 2))]),
            ],
        );
        let fp = diff(a, f, a.symbol("r"));
        let fpp = diff(a, fp, a.symbol("r"));
        let r_tt = add(
            a,
            &[
                mul(a, &[a.rat(b(), 1, 2), f, fpp]),
                mul(a, &[f, fp, inv(a, r)]),
            ],
        );
        let r_rr = add(
            a,
            &[
                a.neg(b(), mul(a, &[a.rat(b(), 1, 2), fpp, inv(a, f)])),
                mul(a, &[fp, inv(a, mul(a, &[r, f]))]),
            ],
        );
        let t0 = Instant::now();
        let _ = simplify(a, r_tt);
        let _ = simplify(a, r_rr);
        println!(
            "  Ricci R_tt + R_rr: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

fn kerr_bench(a: &Arena, full: bool) {
    println!("== Kerr ==");
    let (g, coords, syms) = kerr_metric(a);
    let (rr, theta, aa, sigma, delta) = (syms[1], syms[2], syms[4], syms[5], syms[6]);

    // Representative Christoffel-shaped terms: Γ^r_tt ∝ Δ(Σ-2r²)/(2Σ³),
    // Γ^t_tφ etc. combine `A/(Σ²Δ) + B/(ΣΔ²)`.
    let sinth = sin(a, theta);
    let fp_delta = add(a, &[mul(a, &[int(a, 2), rr]), a.neg(b(), sym(a, "r_s"))]);
    let fp_sigma = mul(a, &[int(a, 2), rr]);
    let a_term = mul(a, &[delta, fp_sigma]);
    let b_term = mul(a, &[sigma, fp_delta]);
    let g_r_tt = mul(
        a,
        &[
            a.rat(b(), 1, 2),
            add(a, &[a_term, a.neg(b(), b_term)]),
            inv(a, delta),
        ],
    );
    let g_r_phph = a.neg(
        b(),
        mul(
            a,
            &[
                sinth,
                cos(a, theta),
                add(a, &[powi(a, rr, 2), powi(a, aa, 2)]),
                inv(a, sigma),
            ],
        ),
    );
    let combo = add(
        a,
        &[
            mul(a, &[g_r_phph, inv(a, mul(a, &[powi(a, sigma, 2), delta]))]),
            mul(a, &[g_r_tt, inv(a, mul(a, &[sigma, powi(a, delta, 2)]))]),
        ],
    );
    let n = auto_iters(|| {
        std::hint::black_box(simplify(a, combo));
    });
    let secs = time(n, || {
        std::hint::black_box(simplify(a, combo));
    });
    report("A/(Σ²Δ)+B/(ΣΔ²) simplify", n, secs, "");

    if full {
        let t0 = Instant::now();
        let first = christoffel_first_raw(a, &g, &coords);
        println!(
            "  christoffel first kind: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
        let t0 = Instant::now();
        let ginv = symbolic_inverse(a, &g);
        println!(
            "  metric inverse: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
        let t0 = Instant::now();
        let _second = christoffel_second_raw(a, &ginv, &first);
        println!(
            "  christoffel second kind: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

fn r2_hidden_zero_bench(a: &Arena) {
    println!("== R2 hidden-zero: Stage 0/1/2/3 ==");
    let (sa, sb, sc, sd, se, sf, sg, sh) = (
        sym(a, "a"),
        sym(a, "b"),
        sym(a, "c"),
        sym(a, "d"),
        sym(a, "e"),
        sym(a, "f"),
        sym(a, "g"),
        sym(a, "h"),
    );
    let x = sym(a, "x");

    // 1. Already-flat rational: Stage 0 must keep this on the old fast path.
    let flat_num = add(a, &[mul(a, &[sa, powi(a, x, 2)]), mul(a, &[sb, x]), sc]);
    let flat = mul(a, &[flat_num, inv(a, sd)]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, flat));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, flat));
    });
    report("R2 flat rational (Stage 0 gate)", n, secs, "");

    // 2. Medium non-zero unexpanded: the blind `<= 512 ops` expand paid for
    //    this denominator even though the pair is coprime.
    let sum3 = add(a, &[sa, sb, sc]);
    let medium_num = mul(a, &[powi(a, sum3, 3), add(a, &[sd, se])]);
    let medium = mul(a, &[medium_num, inv(a, mul(a, &[sf, sg]))]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, medium));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, medium));
    });
    report("R2 medium unexpanded coprime", n, secs, "");

    // 3. Large coprime power: the probe proves non-zero without expanding.
    let sum5 = add(a, &[sa, sb, sc, sd, se]);
    let large = mul(a, &[powi(a, sum5, 12), inv(a, mul(a, &[sf, sg, sh]))]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, large));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, large));
    });
    report("R2 large coprime power ^12", n, secs, "");

    // 3b. Numeric content behind an unexpanded power. The content scan folds
    //     the top-level coefficients and never expands, so `(sum)^12` stays a
    //     single node: expanding it would be 1 820 terms.
    let content = mul(
        a,
        &[
            int(a, 6),
            powi(a, sum5, 12),
            inv(a, mul(a, &[int(a, 9), sf, sg, sh])),
        ],
    );
    let content_out = rat_normal(a, content);
    let content_ops = a.meta(content_out).n_ops;
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, content));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, content));
    });
    report(
        "R2 numeric content ^12 (no expansion)",
        n,
        secs,
        &format!("{content_ops} ops"),
    );
    let n = auto_iters(|| {
        std::hint::black_box(cancel(a, content));
    });
    let secs = time(n, || {
        std::hint::black_box(cancel(a, content));
    });
    report(
        "R2 numeric content ^12 cancel",
        n,
        secs,
        &format!("{} ops", a.meta(cancel(a, content)).n_ops),
    );

    // 4a. 2,500-op linear hidden zero: probe zero + exact accumulator.
    let terms: Vec<ExprId> = (0..2500).map(|i| powi(a, x, i as i64)).collect();
    let big_sum = add(a, &terms);
    let mut hidden_terms = terms.clone();
    hidden_terms.push(mul(a, &[a.int(b(), -1), big_sum]));
    let hidden = mul(a, &[add(a, &hidden_terms), inv(a, sc)]);
    let cancelled = rat_normal(a, hidden) == ExprId::ZERO;
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, hidden));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, hidden));
    });
    report(
        "R2 2500-op hidden zero",
        n,
        secs,
        if cancelled {
            "exact 0"
        } else {
            "NOT cancelled"
        },
    );

    // 4a2. Shared-shell spellings. `2S - 2S` folds structurally; the nested
    // `2(X+Y) - 2X - 2Y` keeps its outer shell and exercises one-level peeling.
    let two = a.int(b(), 2);
    let minus_two = a.int(b(), -2);
    let doubled = mul(a, &[two, big_sum]);
    let folded = a.sub(b(), doubled, doubled);
    let expr = mul(a, &[folded, inv(a, sc)]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, expr));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, expr));
    });
    report("R2 shared-shell 2S-2S", n, secs, "exact 0");

    let half = a.rat(b(), 1, 2);
    let halved = mul(a, &[half, big_sum]);
    let folded = a.sub(b(), halved, halved);
    let expr = mul(a, &[folded, inv(a, sc)]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, expr));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, expr));
    });
    report("R2 shared-shell (1/2)S-(1/2)S", n, secs, "exact 0");

    let y_terms: Vec<ExprId> = (2500..5000).map(|i| powi(a, x, i)).collect();
    let big_y = add(a, &y_terms);
    let nested = add(
        a,
        &[
            mul(a, &[two, add(a, &[big_sum, big_y])]),
            mul(a, &[minus_two, big_sum]),
            mul(a, &[minus_two, big_y]),
        ],
    );
    let expr = mul(a, &[nested, inv(a, sc)]);
    let n = auto_iters(|| {
        std::hint::black_box(rat_normal(a, expr));
    });
    let secs = time(n, || {
        std::hint::black_box(rat_normal(a, expr));
    });
    let cancelled = rat_normal(a, expr) == ExprId::ZERO;
    report(
        "R2 nested shell 2(X+Y)-2X-2Y",
        n,
        secs,
        if cancelled {
            "exact 0"
        } else {
            "NOT cancelled"
        },
    );

    // 4b. 16x16 shared-DAG pattern: 256 entries over one 500-op subgraph.
    let shared_terms = terms[..500].to_vec();
    let shared_sum = add(a, &shared_terms);
    let mut entries = Vec::with_capacity(256);
    for i in 0..128 {
        let rz = sym(a, &format!("Rz{i}"));
        let cz = sym(a, &format!("Cz{i}"));
        let den = mul(a, &[rz, cz]);
        let mut zero_terms = shared_terms.clone();
        zero_terms.push(mul(a, &[a.int(b(), -1), shared_sum]));
        entries.push(mul(a, &[add(a, &zero_terms), inv(a, den)]));
        let mut nonzero_terms = shared_terms.clone();
        nonzero_terms.push(rz);
        entries.push(mul(a, &[add(a, &nonzero_terms), inv(a, den)]));
    }
    let start_zero = Instant::now();
    let mut zeros = 0usize;
    for &entry in entries.iter().step_by(2) {
        if rat_normal(a, entry) == ExprId::ZERO {
            zeros += 1;
        }
    }
    let zero_secs = start_zero.elapsed().as_secs_f64();
    let start_nonzero = Instant::now();
    for &entry in entries.iter().skip(1).step_by(2) {
        let _ = std::hint::black_box(rat_normal(a, entry));
    }
    let nonzero_secs = start_nonzero.elapsed().as_secs_f64();
    report(
        "R2 shared-DAG 16x16 scan (256 entries)",
        1,
        zero_secs + nonzero_secs,
        &format!(
            "zero={zeros}/128 zero_scan={:.3}ms nonzero_scan={:.3}ms",
            zero_secs * 1e3,
            nonzero_secs * 1e3
        ),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = |name: &str| args.is_empty() || args.iter().any(|a| a == name);
    let arena = Arena::new(8);

    println!("Batch R1 rational engine benchmark");
    if want("micro") {
        micro_bench(&arena);
    }
    if want("opaque") {
        opaque_bench(&arena);
    }
    if want("flrw") {
        flrw_bench(&arena, args.iter().any(|a| a == "full"));
    }
    if want("schwarzschild") {
        schwarzschild_bench(&arena);
    }
    if want("rn") {
        rn_bench(&arena, args.iter().any(|a| a == "full"));
    }
    if want("kerr") {
        kerr_bench(&arena, args.iter().any(|a| a == "full"));
    }
    if want("r2") {
        r2_hidden_zero_bench(&arena);
    }
    zym_core::dump_stage_trace("rational_perf");
}
