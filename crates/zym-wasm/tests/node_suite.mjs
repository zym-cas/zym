//! End-to-end Node.js verification + benchmark for the built `zym-wasm`
//! package.
//!
//! Run against a `wasm-bindgen --target nodejs` package directory:
//!
//! ```bash
//! cargo build --target wasm32-unknown-unknown --release -p zym-wasm
//! wasm-bindgen --target nodejs --out-dir crates/zym-wasm/pkg \
//!   target/wasm32-unknown-unknown/release/zym_wasm.wasm
//! node crates/zym-wasm/tests/node_suite.mjs
//! ```
//!
//! `ZYM_PKG` overrides the package directory, `ZYM_LABEL` names this build in
//! the printed report (e.g. `baseline` / `simd128`), and `ZYM_BENCH=0` skips
//! the timing section. The suite prints a final `RESULTS_JSON=<json>` line.
//!
//! What is verified:
//!
//! * the full symbolic/circuit workflow (`parse` → `foldParallel` → LaTeX →
//!   `compile`), every simplifier, calculus, Gröbner and both matrix classes;
//! * zero-copy real / complex-AoS / complex-SoA sweeps: fresh `outView()`
//!   matches the JS closed form to < 1e-13, `close()` rejects later runs, and
//!   1,000 parameter updates cause **0 `memory.grow()`** events;
//! * `emitWgsl` / `wgslDescriptor` textual and structural contract;
//! * a 1,000-iteration zero-leak audit (`stats().baseBig` delta == 0,
//!   `stats().scratchNodes == 0`);
//! * the benchmarks listed in the Phase 6D report.

import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = process.env.ZYM_PKG
  ? resolve(process.env.ZYM_PKG)
  : resolve(HERE, "..", "pkg");
const LABEL = process.env.ZYM_LABEL ?? "baseline";
const BENCH = process.env.ZYM_BENCH !== "0";

const require = createRequire(import.meta.url);
const zymProbe = require(resolve(PKG, "zym_wasm.js"));
// The Gröbner and calculus exports exist only in the `full` bundle.
const hasAdvanced = typeof zymProbe.groebner === "function";
// The wasm-bindgen `nodejs` target emits CommonJS.
const zym = zymProbe;

let checks = 0;
let failures = 0;

function check(cond, msg) {
  checks += 1;
  if (!cond) {
    failures += 1;
    console.error(`  FAIL  ${msg}`);
  }
}

function close(got, want, what, tol = 1e-13) {
  const err = Math.abs(got - want);
  check(err <= tol, `${what}: got ${got}, want ${want} (|err|=${err})`);
}

/** Relative comparison for swept values (dH/dC reaches ~1e9 in f64). */
function closeRel(got, want, what, rtol = 1e-13) {
  const rel = Math.abs(got - want) / Math.max(1, Math.abs(want));
  check(rel <= rtol, `${what}: got ${got}, want ${want} (rel=${rel})`);
}

function throws(fn, what) {
  let threw = false;
  try {
    fn();
  } catch {
    threw = true;
  }
  check(threw, `${what} must throw`);
}

function section(name) {
  console.log(`\n## ${name}`);
}

// ----------------------------------------------------------------------
// 1. Symbolic / circuit workflow
// ----------------------------------------------------------------------
section("symbolic workflow");

const ctx = zym.defaultContext();
const [s, R1, R2, C, gm] = zym.symbols("s R_1 R_2 C gm");
check(s instanceof zym.ZymExpr, "symbols() returns ZymExpr instances");
check(R1.toString() === "R_1", `symbol toString (${R1.toString()})`);

const raw = zym.parse(
  "gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)",
  true
);
const H = raw.foldParallel();
const foldedInfix = H.toInfix(true);
const foldedLatex = H.toLatex();
check(foldedInfix.includes("||"), `foldParallel infix (${foldedInfix})`);
check(foldedLatex.includes("\\parallel"), `foldParallel LaTeX (${foldedLatex})`);

// Operands are borrowed, never consumed: both handles stay usable afterwards.
check(!raw.equals(H), "folded expression differs from the input");
check(raw.toString().length > 0, "input expression still usable after folding");

const dHdR1 = H.diff(R1);
const dHdC = H.diff(C);
check(dHdR1.toString() !== H.toString(), "diff(R1) changed the expression");
const d2 = H.diff(s, 2);
check(d2.toString().length > 0, "second derivative evaluates");
check(typeof H.hash64() === "bigint", "hash64() is a BigInt");
check(H.equals(H), "equals(self)");
check(!H.equals(R1), "equals(other) is false");

// LaTeX / infix round-trip through the parser.
const reparsed = zym.parseLatex(H.toLatex());
check(reparsed.equals(H), "parseLatex(toLatex()) round-trips");

// Concurrency of contexts is rejected with a clear error.
const isolated = new zym.ZymContext();
const [ix] = isolated.symbols("x");
throws(() => R1.add(ix), "mixing two ZymContext instances");

// Integer / rational / float constructors.
const two = ctx.integer(2);
const big = ctx.integer("123456789012345678901234567890");
const third = ctx.rational(1, 3);
const half = ctx.floatVal(0.5);
check(big.toString().includes("123456789012345678901234567890"), "big integer");
check(two.toString() === "2", "integer(2)");
check(ctx.integer(7n).toString() === "7", "integer(BigInt)");
check(third.toString() === "1/3", "rational(1, 3)");
check(half.toString() === "float(0.5)", `floatVal(0.5) -> ${half}`);
check(zym.parallel([R1, R2]).toString().length > 0, "parallel() free function");
check(ctx.parallel([R1, R2, C]).toString().length > 0, "ctx.parallel()");

// Arbitrary-precision leaves and adaptive evaluation.
const bf = ctx.bigFloat("3.141592653589793238462643383279502884197", 40);
check(bf.toString().startsWith("3.141592653589793238462643383279502884197"),
  `bigFloat() pretty display (${bf})`);
check(!bf.toString().includes("bigfloat("), "bigFloat() display has no escape leak");
const pi40 = ctx.parse("pi").evalfMp(40);
check(pi40.toString().startsWith("3.141592653589793238462643383279502884197"),
  `evalfMp(40) on pi (${pi40})`);
const cancel = ctx.parse("(1 + 10^-30) - 1").evalfMp(40);
const cancelValue = Number(cancel.toString());
check(Math.abs(cancelValue - 1e-30) < 1e-38,
  `evalfMp cancellation recovery (${cancel}, ${cancelValue})`);
{
  const ac = new zym.ZymContext();
  ac.assumePositive("w");
  ac.assumePositive("R");
  ac.assumePositive("C");
  const [wc, rc, cc] = ac.symbols("w R C");
  const Hc = ac.parse("1/(1 + I*w*R*C)");
  const [re, im] = Hc.asRealImag();
  check(re.equals(Hc.re()) && im.equals(Hc.im()), "asRealImag() matches re()/im()");
  const values = [ac.floatVal(1000), ac.floatVal(1000), ac.floatVal(1e-6)];
  const reNum = Number(re.subs([wc, rc, cc], values).evalfMp(40).toString());
  const imNum = Number(im.subs([wc, rc, cc], values).evalfMp(40).toString());
  check(Math.abs(reNum - 0.5) < 1e-30, `asRealImag() real part (${reNum})`);
  check(Math.abs(imNum + 0.5) < 1e-30, `asRealImag() imaginary part (${imNum})`);
  check(Hc.conjugate().toString().length > 0, "conjugate()");
}

// Substitution borrows both arrays' elements.
const sub = zym.parse("x^2 + y").subs([zym.symbols("x y")[0]], [two]);
// Constant folding now evaluates 2^2 at substitution time.
check(sub.toString() === "y + 4", `subs() substitutes and folds (${sub})`);

// Explicit parse flags and cross-context import.
check(zym.parse("2 x", false, true).toString().includes("2"), "implicit multiplication on");
throws(() => zym.parse("2x", false, false), "implicitMul=false rejects juxtaposition");
{
  const multi = ctx.parseLatex("xy", false);
  check(multi.toString() === "xy", `parseLatex(splitMulticharVars=false) (${multi})`);
  const split = ctx.parseLatex("xy", true);
  check(split.toString() !== "xy", `parseLatex(splitMulticharVars=true) (${split})`);
}
{
  const [foreign] = isolated.symbols("foreign");
  const imported = ctx.importExpr(foreign);
  check(imported.toString() === "foreign", "importExpr() copies the expression");
  check(imported.context.toString() === ctx.toString(), "importExpr() rebinds the context");
}
{
  const syms = H.freeSymbols().map(String).sort();
  check(
    JSON.stringify(syms) === JSON.stringify(["C", "R_1", "R_2", "gm", "s"]),
    `freeSymbols() (${syms})`
  );
}

// ----------------------------------------------------------------------
// 2. Simplifiers, calculus, Gröbner, matrices
// ----------------------------------------------------------------------
section("simplifiers and calculus");

const [x, y, z, a, b] = zym.symbols("x y z a b");
const parse = (t) => zym.parse(t);

check(parse("x^2 - 1").factor().toString() === "(x - 1)*(x + 1)", "factor");
check(parse("sin(x)^2 + cos(x)^2").trigsimp().toString() === "1", "trigsimp");
check(parse("(x^2 - 1)/(x - 1)").cancel().toString() === "x + 1", "cancel");
check(parse("x*(y + z)").expand().toString().includes("x*y"), "expand");
check(parse("1/x + 1/y").together().toString().includes("(x + y)"), "together");
check(parse("x^a*x^b").powsimp().toString() === "x^(a + b)", "powsimp");
check(parse("1/sqrt(2)").radsimp().toString() === "sqrt(2)/2", "radsimp");
check(parse("sqrt(3 + 2*sqrt(2))").sqrtdenest().toString() === "sqrt(2) + 1", "sqrtdenest");
check(parse("x*y + x*z").collect(x).toString() === "x*(y + z)", "collect");
check(parse("1/(x*(x+1))").apart(x).toString() === "1/x - 1/(x + 1)", "apart");
check(parse("log(x*y)").expandLog(true).toString() === "log(x) + log(y)", "expandLog");
check(parse("sin(x + y)").expandTrig().toString() === "sin(x)*cos(y) + cos(x)*sin(y)", "expandTrig");
check(parse("log(x) + log(y)").logcombine(true).toString() === "log(x*y)", "logcombine");
check(parse("x^2").powdenest(true).toString() === "x^2", "powdenest");
check(parse("sin(x)*cos(x)").fu().toString().length > 0, "fu");
check(ctx.floatVal(0.3333333333).nsimplify().toString() === "1/3", "nsimplify");
check(parse("sqrt(x^2)").refine().toString().length > 0, "refine");
check(parse("x^2 + y").simplify().toString() === "x^2 + y", "simplify");
check(parse("x*1 + 0").simplifyFast().toString() === "x", "simplifyFast");

if (hasAdvanced) {
  check(parse("sin(x)").series(x, 0, 5).toString() === "x + O(x^5) - x^3/6", "series");
  check(parse("sin(x)/x").limit(x, 0).toString() === "1", "limit");
  check(parse("x^2").integrate(x).toString() === "x^3/3", "integrate");
  check(parse("x^2").integrate(x, 0, 1).toString() === "1/3", "definite integrate");
  check(parse("k").summation(zym.symbols("k")[0], 1, 10).toString() === "55", "summation");
} else {
  check(typeof parse("x").series === "undefined", "series absent in circuit-lite");
  check(typeof parse("x").integrate === "undefined", "integrate absent in circuit-lite");
}
const roots = parse("x^2 - 1").solve(x).map(String).sort();
check(JSON.stringify(roots) === JSON.stringify(["-1", "1"]), "solve");

// Circuit expansion round-trip.
check(H.expandParallel(true).toString().includes("gm"), "expandParallel");

// Assumptions: a positive symbol refines sqrt(u^2) to u.
{
  const actx = new zym.ZymContext();
  actx.assumePositive("u");
  const u = actx.symbol("u");
  check(u.toString() === "u", "assumed symbol");
  const refined = actx.parse("sqrt(u^2)").refine();
  check(refined.toString() === "u", `assumePositive refines sqrt(u^2) (${refined})`);
  actx.clearAssumptions();
  check(actx.parse("u + 1").toString().includes("u"), "clearAssumptions() keeps symbols");
  actx.assumeReal("u"); // implied by POSITIVE: idempotent, must not throw
  check(actx.symbol("u").toString() === "u", "re-assuming a compatible symbol is idempotent");
}

// Gröbner basis and polynomial system solving.
if (hasAdvanced) {
  const gb = zym.groebner(
    [x.mul(x).add(y.mul(y)).sub(zym.parse("1")), x.sub(y)],
    [x, y],
    "lex"
  );
  check(gb.length > 0, "groebner() returns a basis");
  check(gb.every((e) => e instanceof zym.ZymExpr), "basis entries are ZymExpr");
  const sols = zym.solveSystem([x.mul(x).sub(zym.parse("1"))], [x]);
  check(sols.length === 2, `solveSystem() returns two roots (${sols.length})`);
  check(sols.every((sol) => Array.isArray(sol) && sol.length === 1), "each solution is a 1-vector");
  const rootNames = sols.map((sol) => sol[0].toString()).sort();
  check(JSON.stringify(rootNames) === JSON.stringify(["-1", "1"]), `solveSystem roots (${rootNames})`);
  const gbp = zym.groebner([x.mul(x).sub(x)], [x], "grevlex", 65521);
  check(gbp.length > 0, "groebner(modP)");
} else {
  check(zym.groebner === undefined, "groebner absent in circuit-lite");
  check(zym.solveSystem === undefined, "solveSystem absent in circuit-lite");
}

// Matrices.
const one = ctx.integer(1);
const m = new zym.ZymMatrix([
  [x, y],
  [z, one],
]);
check(m.rows === 2 && m.cols === 2, "matrix shape");
const det = m.det();
check(det.toString().includes("x"), `symbolic det (${det})`);
const [rref, pivots] = m.rref();
check(rref instanceof zym.ZymMatrix, "rref() returns a matrix");
check(Array.isArray(pivots) && pivots.length > 0, "rref() returns pivots");
check(m.toLatex().startsWith("\\left[\\begin{matrix}"), "matrix toLatex");
const inv = new zym.ZymMatrix([
  [ctx.integer(1), ctx.integer(2)],
  [ctx.integer(3), ctx.integer(4)],
]).inv();
check(inv.get(0, 0).toString() === "-2", "matrix inv");
const cp = new zym.ZymMatrix([
  [ctx.integer(1), ctx.integer(2)],
  [ctx.integer(3), ctx.integer(4)],
]).charpoly(x);
check(cp.toString() === "x^2 - 5*x - 2", "charpoly");
const sol = new zym.ZymMatrix([
  [ctx.integer(2), ctx.integer(0)],
  [ctx.integer(0), ctx.integer(4)],
]).solve([ctx.integer(2), ctx.integer(8)]);
check(sol.map(String).join(",") === "1,2", "matrix solve");

const im = new zym.ZymIntMatrix([
  [3, 1],
  [1, 2],
]);
check(im.det() === 5n, `IntMatrix det (${im.det()})`);
const [hnf, hnfU] = im.hnf();
check(hnf instanceof zym.ZymIntMatrix && hnfU instanceof zym.ZymIntMatrix, "hnf");
check(hnf.get(0, 0) === 1n, "hnf entry");
const snf = im.snf();
check(snf.length === 3, "snf returns three matrices");
const lll = im.lll();
check(lll.length === 2, "lll returns [basis, transform]");
check(typeof im.get(0, 0) === "bigint", "IntMatrix get is BigInt");

// ----------------------------------------------------------------------
// 3. Compile + zero-copy sweep sessions
// ----------------------------------------------------------------------
section("compile and zero-copy sessions");

const prog = zym.compile([H, dHdR1, dHdC], [s], [R1, R2, C, gm]);
check(prog.numOutputs === 3, "numOutputs");
check(prog.numVars === 1, "numVars");
check(prog.numParams === 4, "numParams");
check(prog.hasParams === true, "hasParams");
check(prog.numInstructions > 0, "numInstructions");
check(prog.toString().startsWith("<ZymCompiledProgram"), "program toString");

const R1V = 1e3;
const R2V = 1e3;
const CV = 1e-9;
const GMV = 2e-3;
const PARAMS = [R1V, R2V, CV, GMV];

/** Closed-form `[H, dH/dR1, dH/dC]` at `s = j w`. */
function bodeRef(w, r1 = R1V, r2 = R2V, c = CV, gmv = GMV) {
  const D_re = r1 + r2;
  const D_im = w * c * r1 * r2;
  const den = D_re * D_re + D_im * D_im;
  const E_re = D_re * D_re - D_im * D_im;
  const E_im = 2 * D_re * D_im;
  const den2 = den * den;
  const num = gmv * r1 * r2;
  const H_re = (num * D_re) / den;
  const H_im = (-num * D_im) / den;
  const k1 = gmv * r2 * r2;
  const d1_re = (k1 * E_re) / den2;
  const d1_im = (-k1 * E_im) / den2;
  // dH/dC = -gm * j w * R1^2 R2^2 / D^2
  const n_im = -gmv * w * r1 * r1 * r2 * r2;
  const dc_re = (n_im * E_im) / den2;
  const dc_im = (n_im * E_re) / den2;
  return [H_re, H_im, d1_re, d1_im, dc_re, dc_im];
}

const N_SWEEP = 100_000;
const W_BASE = 2 * Math.PI;
const omega = new Float64Array(N_SWEEP);
for (let p = 0; p < N_SWEEP; p++) {
  omega[p] = W_BASE * 10 ** ((6 * p) / N_SWEEP);
}

// ---- complex AoS session ----
const aos = prog.createComplexSession(N_SWEEP);
check(aos.numPoints === N_SWEEP, "session numPoints");
check(aos.numOutputs === 3, "session numOutputs");
check(aos.numParams === 4, "session numParams");
check(aos.varLen() === 2 * N_SWEEP, "AoS varLen is 2*N");
check(aos.outLen() === 6 * N_SWEEP, "AoS outLen is 6*N");
check(aos.varPtr(0) % 8 === 0, "AoS input pointer is 8-byte aligned");
check(aos.outPtr() % 8 === 0, "AoS output pointer is 8-byte aligned");
{
  const sPlane = aos.varView(0);
  check(sPlane instanceof Float64Array, "varView is a Float64Array");
  check(sPlane.length === 2 * N_SWEEP, "varView length");
  for (let p = 0; p < N_SWEEP; p++) {
    sPlane[2 * p] = 0;
    sPlane[2 * p + 1] = omega[p];
  }
  aos.runParams(PARAMS);
  const out = aos.outView();
  check(out.length === 6 * N_SWEEP, "outView length");
  let worst = 0;
  for (let p = 0; p < N_SWEEP; p += 97) {
    const ref = bodeRef(omega[p]);
    for (let k = 0; k < 3; k++) {
      const scale = Math.max(1, Math.abs(ref[2 * k]), Math.abs(ref[2 * k + 1]));
      worst = Math.max(
        worst,
        Math.abs(out[(2 * k) * N_SWEEP + 2 * p] - ref[2 * k]) / scale,
        Math.abs(out[(2 * k) * N_SWEEP + 2 * p + 1] - ref[2 * k + 1]) / scale
      );
    }
  }
  check(worst < 1e-13, `AoS outView matches closed form (worst rel=${worst})`);
}

// ---- complex SoA session ----
const soa = prog.createComplexSoaSession(N_SWEEP);
check(soa.outRePtr() === soa.outPtr(), "SoA outRePtr aliases outPtr");
check(soa.outImPtr() !== soa.outRePtr(), "SoA outImPtr is a separate plane");
{
  const re = soa.varReView(0);
  const im = soa.varImView(0);
  check(re.length === N_SWEEP && im.length === N_SWEEP, "SoA view lengths");
  re.fill(0);
  im.set(omega);
  soa.runParams(PARAMS);
  const outRe = soa.outReView();
  const outIm = soa.outImView();
  let worst = 0;
  for (let p = 0; p < N_SWEEP; p += 97) {
    const ref = bodeRef(omega[p]);
    for (let k = 0; k < 3; k++) {
      const scale = Math.max(1, Math.abs(ref[2 * k]), Math.abs(ref[2 * k + 1]));
      worst = Math.max(
        worst,
        Math.abs(outRe[k * N_SWEEP + p] - ref[2 * k]) / scale,
        Math.abs(outIm[k * N_SWEEP + p] - ref[2 * k + 1]) / scale
      );
    }
  }
  check(worst < 1e-13, `SoA outView matches closed form (worst rel=${worst})`);
  // Real-parameter and complex-parameter kernels agree when Im(params) == 0.
  soa.runComplexParams(PARAMS, [0, 0, 0, 0]);
  const outRe2 = soa.outReView();
  let delta = 0;
  for (let p = 0; p < N_SWEEP; p += 991) delta = Math.max(delta, Math.abs(outRe2[p] - outRe[p]));
  check(delta === 0, "runComplexParams(real params) is bit-identical");
}

// ---- real session ----
const real = prog.createRealSession(N_SWEEP);
check(real.varLen() === N_SWEEP, "real varLen is N");
check(real.outLen() === 3 * N_SWEEP, "real outLen is 3*N");
{
  const varPlane = real.varView(0);
  varPlane.set(omega);
  real.runParams(PARAMS);
  const out = real.outView();
  let worst = 0;
  for (let p = 0; p < N_SWEEP; p += 97) {
    // Real evaluation: s = omega (not j*omega).
    const D = R1V + R2V + omega[p] * CV * R1V * R2V;
    const want = (GMV * R1V * R2V) / D;
    worst = Math.max(worst, Math.abs(out[p] - want) / Math.max(1, Math.abs(want)));
  }
  check(worst < 1e-13, `real outView matches closed form (worst rel=${worst})`);
}

// ---- one-shot helpers agree with the sessions ----
{
  const inter = new Float64Array(2 * 64);
  for (let p = 0; p < 64; p++) {
    inter[2 * p] = 0;
    inter[2 * p + 1] = omega[p];
  }
  const oneShot = prog.evalComplex(inter, 64, PARAMS);
  check(oneShot.length === 6 * 64, "evalComplex result length");
  let worst = 0;
  for (let p = 0; p < 64; p++) {
    const ref = bodeRef(omega[p]);
    worst = Math.max(
      worst,
      Math.abs(oneShot[2 * p] - ref[0]),
      Math.abs(oneShot[2 * p + 1] - ref[1])
    );
  }
  check(worst < 1e-13, "evalComplex matches closed form");
  const reals = prog.evalReal(omega.subarray(0, 64), 64, PARAMS);
  check(reals.length === 3 * 64, "evalReal result length");
}

// ---- close() rejects further sweeps ----
{
  const tmp = prog.createRealSession(16);
  tmp.close();
  check(tmp.closed === true, "session.closed after close()");
  throws(() => tmp.runParams(PARAMS), "runParams() after close()");
  throws(() => tmp.run(), "run() after close()");
  tmp.close(); // idempotent
}

// ---- 1,000 parameter updates: zero memory.grow() ----
{
  const N = 10_000;
  const sess = prog.createComplexSession(N);
  const plane = sess.varView(0);
  for (let p = 0; p < N; p++) {
    plane[2 * p] = 0;
    plane[2 * p + 1] = W_BASE * 10 ** ((6 * p) / N);
  }
  sess.runParams(PARAMS); // warm-up: JIT scratch + params staging
  const stale = sess.outView();
  const before = stale.buffer.byteLength;
  for (let i = 0; i < 1000; i++) {
    const r1 = 100 + i;
    sess.runParams([r1, R2V, CV, GMV]);
  }
  const after = sess.outView().buffer.byteLength;
  const detached = stale.byteLength === 0;
  check(!detached, "no cached view was detached (no memory.grow())");
  check(after === before, `memory.buffer.byteLength unchanged (${before} -> ${after})`);
  // A fresh view is still valid after the 1,000 runs.
  const fresh = sess.outView();
  check(fresh.length === 6 * N, "fresh outView after 1,000 sweeps");

  // The fully copy-free path: write the pinned parameter plane, then run().
  sess.runParams([R1V, R2V, CV, GMV]);
  const ref = sess.outView().slice();
  const pv = sess.paramsView();
  check(pv.length === 4, "paramsView() length");
  pv.set([R1V, R2V, CV, GMV]);
  sess.run();
  const afterPinned = sess.outView();
  let delta = 0;
  for (let i = 0; i < ref.length; i += 101) delta = Math.max(delta, Math.abs(afterPinned[i] - ref[i]));
  check(delta < 1e-12, `paramsView()+run() matches runParams() (${delta})`);
  sess.close();
}

// ----------------------------------------------------------------------
// 4. WGSL / WebGPU descriptor
// ----------------------------------------------------------------------
section("wgsl descriptor");

const shader = prog.emitWgsl("f32");
check(typeof shader === "string" && shader.length > 0, "emitWgsl returns text");
check(shader.includes("@binding(0) var<storage, read> inputs"), "binding 0 inputs");
check(shader.includes("@binding(1) var<storage, read_write> outputs"), "binding 1 outputs");
check(shader.includes("@binding(2) var<uniform> params"), "binding 2 meta");
check(shader.includes("@binding(3) var<storage, read> param_vals"), "@binding(3) params");
check(shader.includes("@workgroup_size(256)"), "workgroup size");
for (let k = 0; k < 3; k++) {
  check(
    shader.includes(`outputs[${k}u * n + p] = s`),
    `output store ${k} of 3 present`
  );
}
check(!shader.includes("f64"), "f32 shader has no f64");
check(prog.emitWgsl("f64").includes("array<f64>"), "f64 shader uses f64");
throws(() => prog.emitWgsl("f16"), "invalid precision");

const desc = prog.wgslDescriptor("f32");
check(desc.precision === "f32", "descriptor precision");
check(desc.workgroupSize === 256, "descriptor workgroupSize");
check(desc.numVars === 1 && desc.numParams === 4 && desc.numOutputs === 3, "descriptor counts");
check(desc.hasParams === true, "descriptor hasParams");
check(desc.bindings.inputs === 0, "descriptor binding inputs");
check(desc.bindings.outputs === 1, "descriptor binding outputs");
check(desc.bindings.meta === 2, "descriptor binding meta");
check(desc.bindings.params === 3, "descriptor binding params");
check(typeof desc.shader === "string" && desc.shader === shader, "descriptor shader text");

const noParamProg = zym.compile([zym.parse("x*x + 1")], [zym.symbols("x")[0]], []);
const noParamDesc = noParamProg.wgslDescriptor("f32");
check(noParamDesc.hasParams === false, "param-free hasParams");
check(noParamDesc.bindings.params === null, "param-free binding is null");
check(!noParamDesc.shader.includes("@binding(3)"), "param-free shader omits binding 3");

// Parameter-free one-shot evaluation (params argument omitted).
{
  const xs = new Float64Array([1, 2, 3]);
  const out = noParamProg.evalReal(xs, 3);
  check(
    out.length === 3 && out[0] === 2 && out[1] === 5 && out[2] === 10,
    `evalReal() without params (${out})`
  );
}

// Symbols may be passed by name wherever an expression is expected.
{
  const byName = zym.compile([H], ["s"], ["R_1", "R_2", "C", "gm"]);
  check(byName.numParams === 4 && byName.numVars === 1, "compile() accepts symbol names");
  if (hasAdvanced) {
    const gbNamed = zym.groebner([x.mul(x).sub(one)], ["x"]);
    check(gbNamed.length > 0, "groebner() accepts symbol names");
  }
}

// The browser helper module is importable and exposes its API without WebGPU.
{
  const helper = await import(
    pathToFileURL(resolve(HERE, "..", "js", "webgpu_bode.mjs")).href,
  );
  check(typeof helper.BodeGpu?.create === "function", "webgpu helper exports BodeGpu");
  check(typeof helper.createBodeGpu === "function", "webgpu helper exports factory");
  let threw = false;
  try {
    await helper.BodeGpu.create({ prog, nPts: 8 });
  } catch (e) {
    threw = /WebGPU is not available/.test(String(e));
  }
  check(threw, "helper fails cleanly without a WebGPU device");
}

// ----------------------------------------------------------------------
// 5. Zero-leak audit
// ----------------------------------------------------------------------
section("zero-leak audit");

{
  const lctx = new zym.ZymContext();
  const [lx, ly, lz] = lctx.symbols("x y z");
  const round = () => {
    const e = lctx.parse("x^2 + y*z");
    const f = (hasAdvanced ? e.simplify().integrate(lx) : e.simplify().diff(lx)).toLatex();
    return f.length;
  };
  round(); // warm-up interns the shared rational constants
  const before = lctx.stats();
  check(before.scratchNodes === 0, "scratch nodes empty before the audit");
  let sink = 0;
  for (let i = 0; i < 1000; i++) sink += round();
  const after = lctx.stats();
  check(sink > 0, "audit loop produced output");
  check(
    after.baseBig === before.baseBig,
    `stats().baseBig delta == 0 (${before.baseBig} -> ${after.baseBig})`
  );
  check(after.scratchNodes === 0, "stats().scratchNodes == 0 after 1,000 rounds");
  check(after.baseNodes === before.baseNodes, "base arena is hash-consed");
  void ly;
  void lz;
}

// ----------------------------------------------------------------------
// 6. Benchmarks
// ----------------------------------------------------------------------
const results = { label: LABEL, pkg: PKG, checks, failures, bench: {} };

function bench(label, fn, iters) {
  fn(0); // warm-up
  const times = new Float64Array(iters);
  for (let i = 0; i < iters; i++) {
    const t0 = process.hrtime.bigint();
    fn(i);
    const t1 = process.hrtime.bigint();
    times[i] = Number(t1 - t0) / 1e6;
  }
  const sorted = Float64Array.from(times).sort();
  const median = sorted[sorted.length >> 1];
  const min = sorted[0];
  console.log(
    `  ${label.padEnd(42)} median ${median.toFixed(3).padStart(9)} ms   min ${min
      .toFixed(3)
      .padStart(9)} ms   (${iters} iters)`
  );
  results.bench[label] = { median, min, iters };
  return median;
}

if (BENCH) {
  section("benchmarks");

  // 100k-point fused 3-output complex Bode sweep.
  {
    const N = N_SWEEP;
    const sess = prog.createComplexSession(N);
    const plane = sess.varView(0);
    for (let p = 0; p < N; p++) {
      plane[2 * p] = 0;
      plane[2 * p + 1] = omega[p];
    }
    sess.runParams(PARAMS);
    bench(
      "complex AoS 100k session.runParams",
      (i) => sess.runParams([100 + i, R2V, CV, GMV]),
      40
    );

    const inter = new Float64Array(2 * N);
    for (let p = 0; p < N; p++) {
      inter[2 * p] = 0;
      inter[2 * p + 1] = omega[p];
    }
    bench(
      "complex AoS 100k one-shot evalComplex",
      (i) => {
        const out = prog.evalComplex(inter, N, [100 + i, R2V, CV, GMV]);
        checks += out.length === 0 ? 1 : 0;
      },
      20
    );

    let jsSink = 0;
    bench(
      "complex 100k pure JS Float64Array",
      () => {
        let acc = 0;
        for (let p = 0; p < N; p++) {
          const r = bodeRef(omega[p]);
          acc += r[0] + r[2] + r[4];
        }
        jsSink = acc;
      },
      20
    );
    check(Number.isFinite(jsSink), "pure-JS reference checksum");

    const soaSess = prog.createComplexSoaSession(N);
    soaSess.varReView(0).fill(0);
    soaSess.varImView(0).set(omega);
    soaSess.runParams(PARAMS);
    bench(
      "complex SoA 100k session.runParams",
      (i) => soaSess.runParams([100 + i, R2V, CV, GMV]),
      40
    );

    const realSess = prog.createRealSession(N);
    realSess.varView(0).set(omega);
    realSess.runParams(PARAMS);
    bench(
      "real 100k session.runParams",
      (i) => realSess.runParams([100 + i, R2V, CV, GMV]),
      40
    );

    let realJsSink = 0;
    bench(
      "real 100k pure JS Float64Array",
      () => {
        let acc = 0;
        for (let p = 0; p < N; p++) {
          const w = omega[p];
          acc += (GMV * R1V * R2V) / (R1V + R2V + w * CV * R1V * R2V);
        }
        realJsSink = acc;
      },
      20
    );
    check(Number.isFinite(realJsSink), "real pure-JS checksum");

    sess.close();
    soaSess.close();
    realSess.close();
  }

  // 10k-expression batch simplification.
  {
    const bctx = new zym.ZymContext();
    const [bx, by] = bctx.symbols("x y");
    const exprs = [];
    for (let i = 0; i < 10_000; i++) {
      exprs.push(bx.mul(bctx.integer(i)).add(by).simplifyFast());
    }
    bench(
      "simplifyBatch 10k expressions",
      () => zym.simplifyBatch(exprs),
      5
    );
  }
}

// ----------------------------------------------------------------------
// 6. P1-10: impossible point counts must be clean JS errors
// ----------------------------------------------------------------------
section("n_pts overflow hardening");

function throwsClean(fn, what) {
  let err = null;
  try {
    fn();
  } catch (e) {
    err = e;
  }
  checks += 1;
  if (!err) {
    failures += 1;
    console.error(`  FAIL  ${what} must throw`);
    return;
  }
  const trap =
    err instanceof WebAssembly.RuntimeError ||
    String(err).includes("unreachable");
  if (trap) {
    failures += 1;
    console.error(`  FAIL  ${what} trapped instead of a clean error: ${err}`);
  }
}

// A zero-variable, one-output programme makes the point count the only
// size input, which is exactly where the old arithmetic wrapped.
const zeroVar = zym.compile([zym.parse("7")], [], []);
throwsClean(() => zeroVar.evalComplex(new Float64Array(0), 2 ** 31), "evalComplex nPts=2**31");
throwsClean(() => zeroVar.createComplexSession(2 ** 31), "createComplexSession nPts=2**31");
throwsClean(() => zeroVar.createComplexSession(2 ** 31 + 1), "createComplexSession nPts=2**31+1");
throwsClean(() => zeroVar.createRealSession(2 ** 29), "createRealSession nPts=2**29");
// A small zero-variable session is still valid and evaluates the constant.
{
  const sess = zeroVar.createRealSession(4);
  sess.run();
  const out = sess.outView();
  check(out.length === 4 && out[0] === 7 && out[3] === 7, "small zero-var session works");
  sess.close();
}

// ----------------------------------------------------------------------
// Summary
// ----------------------------------------------------------------------
results.checks = checks;
results.failures = failures;
console.log(`\n${LABEL}: ${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  console.error(`FAILED (${failures} checks)`);
}
console.log(`RESULTS_JSON=${JSON.stringify(results)}`);
process.exit(failures === 0 ? 0 : 1);
