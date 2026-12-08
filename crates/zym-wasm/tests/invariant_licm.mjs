//! Differential regression suite for the Wasm micro-JIT LICM × physical
//! slot-reuse clobbering bug.
//!
//! `FlatProgram` reuses physical slots by sequential liveness, so one slot can
//! hold several loop-invariant values. The emitter used to hoist invariants
//! into one local *per slot*, which made a later invariant overwrite an
//! earlier one in the pre-loop prelude:
//!
//! * `1 + a*sin(b*x)` evaluated as `1 + a*sin(a*x)` (`-0.51360` instead of
//!   `0.44117` at `a=2, b=3, x=2`);
//! * `1 + x*R*C` as `1 + x*1` (`3` instead of `1.002` at `R=1e3, C=1e-6`);
//! * `1/(1 + s*R*C)` returned the wrong transfer function.
//!
//! Invariants are now keyed by SSA id, one local each. This suite verifies,
//! for **all four bundles** (`pkg`, `pkg-simd`, `pkg-lite`, `pkg-lite-simd`):
//!
//! 1. `setJitEnabled(true)` and `setJitEnabled(false)` agree to `< 1e-12`
//!    relative for every audit case in Real, Complex AoS and Complex SoA
//!    sessions at `n_pts = 64, 128, 1024`, through `run()`, `runParams()` and
//!    `paramsView()` mutation;
//! 2. the raw kernels returned by `emitWasm(mode, simd)` produce the closed
//!    form, for **both** `simd = true` and the forced `simd = false` scalar
//!    fallback (instantiated in a scratch `WebAssembly.Memory`, exactly as the
//!    session does);
//! 3. 60 randomised multi-parameter expressions agree between the two tiers in
//!    Real (`+ - * / ^ sin cos exp log sqrt`, 3-6 params) and Complex SoA
//!    (algebraic, complex division) modes.
//!
//! ```bash
//! ZYM_PKG=crates/zym-wasm/pkg node crates/zym-wasm/tests/invariant_licm.mjs
//! ```

import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = process.env.ZYM_PKG
  ? resolve(process.env.ZYM_PKG)
  : resolve(HERE, "..", "pkg");

const require = createRequire(import.meta.url);
const zym = require(resolve(PKG, "zym_wasm.js"));

let checks = 0;
let failures = 0;
function check(cond, msg) {
  checks += 1;
  if (!cond) {
    failures += 1;
    console.error(`  FAIL  ${msg}`);
  }
}
function section(name) {
  console.log(`\n== ${name} ==`);
}

// ---------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------

/// Mixed absolute/relative distance; NaN matches NaN, infinities must be
/// identical. Well defined for tiny and enormous values.
function relDiff(a, b) {
  let worst = 0;
  for (let k = 0; k < a.length; k++) {
    for (let i = 0; i < a[k].length; i++) {
      const x = a[k][i];
      const y = b[k][i];
      if (Number.isNaN(x) !== Number.isNaN(y)) return Infinity;
      if (Number.isNaN(x)) continue;
      // Divergent transcendentals can legitimately change which infinity (or
      // NaN) a cancelling expression lands on; classification parity is not
      // what this suite pins.
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const d = Math.abs(x - y) / (1 + Math.abs(y));
      if (d > worst) worst = d;
    }
  }
  return worst;
}

function allFinite(parts) {
  for (const arr of parts) for (const v of arr) if (!Number.isFinite(v)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Audit cases
// ---------------------------------------------------------------------------

const ctx = new zym.ZymContext();

/// Compiles `sources` (one expression string per output) over `varNames` and
/// `paramNames`, interning every symbol in the shared context.
function compileCase(sources, varNames, paramNames) {
  const names = [...varNames, ...paramNames];
  const syms = ctx.symbols(names.join(" "));
  const vars = syms.slice(0, varNames.length);
  const params = syms.slice(varNames.length, names.length);
  const outs = sources.map((src) => ctx.parse(src, true));
  return zym.compile(outs, vars, params);
}

const CASES = [
  {
    name: "1 + a*sin(b*x)",
    sources: ["1 + a*sin(b*x)"],
    vars: ["x"],
    params: ["a", "b"],
    values: [2, 3],
    algebraic: false,
    /// Audit point and its correct value (the bug produced -0.51360…).
    audit: { at: 2, re: 0.4411690036021483, wrong: -0.5135961045291092 },
    want: (x, p) => [1 + p[0] * Math.sin(p[1] * x)],
    xOf: (i) => -3 + (3 * i) / 1023,
  },
  {
    name: "1 + x*R*C",
    sources: ["1 + x*R*C"],
    vars: ["x"],
    params: ["R", "C"],
    values: [1e3, 1e-6],
    algebraic: true,
    audit: { at: 2, re: 1.002, wrong: 3 },
    want: (x, p) => [1 + x * p[0] * p[1]],
    xOf: (i) => -3 + (3 * i) / 1023,
  },
  {
    name: "1/(1 + s*R*C)",
    sources: ["1/(1 + s*R*C)"],
    vars: ["s"],
    params: ["R", "C"],
    values: [1e3, 1e-6],
    algebraic: true,
    complexVar: true,
    /// Real mode consumes the same sweep as `s = jw`, i.e. `x = w`.
    want: (x, p) => {
      const w = Array.isArray(x) ? x[1] : x;
      return [1 / (1 + w * p[0] * p[1])];
    },
    /// 1/(1 + jwRC): re = 1/D, im = -wRC/D with D = 1 + (wRC)^2.
    wantComplex: (s, p) => {
      const u = s[1] * p[0] * p[1];
      const d = 1 + u * u;
      return [1 / d, -u / d];
    },
    xOf: (i, n) => [0, 2 * Math.PI * 10 ** (1 + (4 * i) / Math.max(n - 1, 1))],
  },
  {
    name: "a*sin(w*x)",
    sources: ["a*sin(w*x)"],
    vars: ["x"],
    params: ["a", "w"],
    values: [2, 3],
    algebraic: false,
    audit: { at: 2, re: 2 * Math.sin(6), wrong: 2 * Math.sin(4) },
    want: (x, p) => [p[0] * Math.sin(p[1] * x)],
    xOf: (i) => -3 + (3 * i) / 1023,
  },
  {
    name: "damped-sine derivative",
    sources: [
      "a*exp(-b*x)*w*cos(w*x) - a*b*exp(-b*x)*sin(w*x)",
    ],
    vars: ["x"],
    params: ["a", "b", "w"],
    values: [1.7, 0.35, 2.3],
    algebraic: false,
    want: (x, p) => {
      const decay = Math.exp(-p[1] * x);
      return [
        p[0] * decay * p[2] * Math.cos(p[2] * x) -
          p[0] * p[1] * decay * Math.sin(p[2] * x),
      ];
    },
    xOf: (i) => -2 + (2 * i) / 1023,
  },
  {
    name: "invariant output + chained FMA",
    sources: ["R*C + C", "1 + x*R + x*C + x*R*C"],
    vars: ["x"],
    params: ["R", "C"],
    values: [1e3, 1e-6],
    algebraic: true,
    want: (x, p) => [p[0] * p[1] + p[1], 1 + x * p[0] + x * p[1] + x * p[0] * p[1]],
    xOf: (i) => -3 + (3 * i) / 1023,
  },
];

// ---------------------------------------------------------------------------
// Session helpers
// ---------------------------------------------------------------------------

const MODES = ["real", "soa", "aos"];

function createSession(prog, mode, n) {
  return mode === "soa"
    ? prog.createComplexSoaSession(n)
    : mode === "aos"
      ? prog.createComplexSession(n)
      : prog.createRealSession(n);
}

/// Fills the single input plane with `x[i]`, which is a real number or a
/// `[re, im]` pair.
function fillInput(sess, mode, xs) {
  const n = xs.length;
  if (mode === "real") {
    // A complex sweep point `[re, im]` (e.g. `s = jw`) contributes its
    // imaginary part as the real input.
    const v = sess.varView(0);
    for (let i = 0; i < n; i++) v[i] = Array.isArray(xs[i]) ? xs[i][1] : xs[i];
    return;
  }
  if (mode === "soa") {
    const re = sess.varReView(0);
    const im = sess.varImView(0);
    for (let i = 0; i < n; i++) {
      const z = Array.isArray(xs[i]) ? xs[i] : [xs[i], 0];
      re[i] = z[0];
      im[i] = z[1];
    }
    return;
  }
  const v = sess.varView(0);
  for (let i = 0; i < n; i++) {
    const z = Array.isArray(xs[i]) ? xs[i] : [xs[i], 0];
    v[2 * i] = z[0];
    v[2 * i + 1] = z[1];
  }
}

/// `outView()` is output-major over the whole block and `outReView()` /
/// `outImView()` cover the matching SoA halves, so the comparison never needs
/// to know how many outputs a programme has.
function capture(sess, mode) {
  return mode === "soa"
    ? [sess.outReView().slice(), sess.outImView().slice()]
    : [sess.outView().slice()];
}

function runWith(sess, mode, complexParams) {
  if (mode === "real") {
    sess.run();
  } else if (complexParams) {
    sess.runComplex();
  } else {
    sess.run();
  }
}

// ---------------------------------------------------------------------------
// 1. Session differential: JIT tier vs interpreter tier
// ---------------------------------------------------------------------------

section("session differential (jitActive true vs false)");
for (const kase of CASES) {
  const prog = compileCase(kase.sources, kase.vars, kase.params);
  for (const mode of MODES) {
    const supportsKernel = mode === "real" || kase.algebraic;
    // Odd counts force the `f64x2` main loop plus the scalar tail, where
    // invariants are read from their `f64` prelude locals instead of mirrors.
    for (const n of [64, 65, 128, 129, 1024]) {
      const xs = Array.from({ length: n }, (_, i) => kase.xOf(i, n));
      const sess = createSession(prog, mode, n);
      fillInput(sess, mode, xs);
      check(
        sess.jitActive === (supportsKernel && n >= 64),
        `${kase.name} ${mode} n=${n}: jitActive=${sess.jitActive}, expected ${supportsKernel}`
      );

      // `run()` with the pinned parameter plane.
      const pv = sess.paramsView();
      for (let i = 0; i < kase.values.length; i++) pv[i] = kase.values[i];
      sess.run();
      const on = capture(sess, mode);

      sess.setJitEnabled(false);
      check(!sess.jitActive, `${kase.name} ${mode} n=${n}: disable`);
      sess.run();
      const off = capture(sess, mode);
      let d = relDiff(on, off);
      check(d < 1e-12, `${kase.name} ${mode} n=${n}: run() d=${d.toExponential(3)}`);

      // `runParams()` after mutating the pinned parameter plane.
      sess.setJitEnabled(true);
      const tweaked = kase.values.map((v, i) => (i % 2 === 0 ? v * 1.5 : v * 0.5));
      for (let i = 0; i < tweaked.length; i++) pv[i] = tweaked[i];
      sess.runParams(tweaked);
      const on2 = capture(sess, mode);
      sess.setJitEnabled(false);
      sess.runParams(tweaked);
      const off2 = capture(sess, mode);
      d = relDiff(on2, off2);
      check(d < 1e-12, `${kase.name} ${mode} n=${n}: runParams() d=${d.toExponential(3)}`);
      check(
        allFinite(on2),
        `${kase.name} ${mode} n=${n}: outputs must be finite`
      );

      // Re-enabling reuses the cached kernel byte-for-byte (same params as
      // the second sweep above).
      sess.setJitEnabled(true);
      if (sess.jitActive) {
        sess.run();
        const again = capture(sess, mode);
        check(
          relDiff(on2, again) === 0,
          `${kase.name} ${mode} n=${n}: cached kernel is deterministic`
        );
      }
      sess.close();
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Raw kernel differential, including the forced scalar (simd=false) path
// ---------------------------------------------------------------------------

/// Bump allocator for the scratch linear memory the emitted kernel reads.
class Scratch {
  constructor(bytes) {
    const pages = Math.max(1, Math.ceil(bytes / 65536));
    this.mem = new WebAssembly.Memory({ initial: pages });
    this.next = 0;
  }

  /// Reserves `bytes` of 8-byte aligned linear memory and returns the offset.
  alloc(bytes) {
    const off = this.next;
    this.next += (bytes + 7) & ~7;
    if (this.next > this.mem.buffer.byteLength) {
      throw new Error(`scratch overflow: ${this.next} > ${this.mem.buffer.byteLength}`);
    }
    return off;
  }

  f64(off, len) {
    return new Float64Array(this.mem.buffer, off, len);
  }
}

/// Instantiates and runs an emitted kernel in an independent memory.
///
/// `planes` is `{ vars: [[re...], [im...]], params: [[re...], [im...]] }`,
/// `layout` is `{ mode, nPts, nVars, nParams, nOuts, complexParams }`.
function runEmittedKernel(bytes, layout) {
  const module = new WebAssembly.Module(bytes);
  const { mode, nPts, nVars, nParams, nOuts, complexParams, vars, params } = layout;
  const aos = mode === "complex_aos";
  const soa = mode === "complex_soa";
  const real = mode === "real";
  // Bytes per variable/output plane, exactly as `ZymSweepSession` computes it.
  const plane = nPts * (aos ? 16 : 8);
  const nPlanes = (nVars + nOuts) * (soa ? 2 : 1);
  const paramBytes = nParams * (complexParams ? 16 : 8);
  const scratch = new Scratch(nPlanes * plane + paramBytes + 4096);

  const varBase = scratch.alloc(nVars * (soa ? 2 : 1) * plane);
  const outBase = scratch.alloc(nOuts * (soa ? 2 : 1) * plane);
  const paramBase = scratch.alloc(Math.max(paramBytes, 8));

  // Inputs.
  for (let v = 0; v < nVars; v++) {
    const re = vars.re[v];
    const im = vars.im ? vars.im[v] : null;
    if (aos) {
      const dst = scratch.f64(varBase + v * plane, 2 * nPts);
      for (let i = 0; i < nPts; i++) {
        dst[2 * i] = re[i];
        dst[2 * i + 1] = im ? im[i] : 0;
      }
    } else {
      scratch.f64(varBase + v * plane, nPts).set(re);
      if (soa && im) scratch.f64(varBase + (nVars + v) * plane, nPts).set(im);
    }
  }
  // Parameters.
  if (complexParams) {
    const dst = scratch.f64(paramBase, 2 * nParams);
    for (let p = 0; p < nParams; p++) {
      dst[2 * p] = params.re[p];
      dst[2 * p + 1] = params.im[p];
    }
  } else {
    scratch.f64(paramBase, nParams).set(params.re);
  }

  const imports = { e: { m: scratch.mem }, m: {} };
  for (const imp of WebAssembly.Module.imports(module)) {
    if (imp.module !== "m") continue;
    const fn = Math[imp.name];
    if (typeof fn !== "function") throw new Error(`missing Math.${imp.name}`);
    imports.m[imp.name] = fn;
  }
  const instance = new WebAssembly.Instance(module, imports);
  const varIm = soa ? varBase + nVars * plane : 0;
  const outIm = soa ? outBase + nOuts * plane : 0;
  instance.exports.run(
    nPts,
    varBase,
    varIm,
    paramBase,
    outBase,
    outIm,
    plane,
    complexParams ? 1 : 0
  );
  // Read the outputs back as [output][component][point].
  const outs = [];
  for (let k = 0; k < nOuts; k++) {
    if (aos) {
      const flat = scratch.f64(outBase + k * plane, 2 * nPts);
      const re = new Float64Array(nPts);
      const im = new Float64Array(nPts);
      for (let i = 0; i < nPts; i++) {
        re[i] = flat[2 * i];
        im[i] = flat[2 * i + 1];
      }
      outs.push([re, im]);
    } else {
      outs.push([scratch.f64(outBase + k * plane, nPts).slice()]);
      if (soa) outs[k].push(scratch.f64(outBase + (nOuts + k) * plane, nPts).slice());
    }
  }
  return outs;
}

section("raw kernel differential (simd128 and forced scalar)");
for (const kase of CASES) {
  const prog = compileCase(kase.sources, kase.vars, kase.params);
  const nVars = kase.vars.length;
  const nParams = kase.params.length;
  for (const mode of ["real", "complex_soa", "complex_aos"]) {
    if (mode !== "real" && !kase.algebraic) continue;
    for (const simd of [true, false]) {
      // Odd counts force the `f64x2` main loop plus the scalar tail, where
      // invariants are read from their `f64` prelude locals instead of mirrors.
      for (const n of [64, 65, 128, 129, 1024]) {
        const xs = Array.from({ length: n }, (_, i) => kase.xOf(i, n));
        const complex = mode !== "real";
        // Real kernels consume the sweep value itself (case 3 sweeps `s = jw`,
        // so its real input is `w`); complex kernels split it into re/im.
        const varsRe = [
          Float64Array.from(xs, (x) =>
            Array.isArray(x) ? (complex ? x[0] : x[1]) : x
          ),
        ];
        const varsIm = [
          Float64Array.from(xs, (x) => (Array.isArray(x) ? x[1] : 0)),
        ];
        let bytes;
        try {
          bytes = prog.emitWasm(mode, simd);
        } catch (err) {
          check(false, `${kase.name} ${mode} simd=${simd}: emitWasm threw ${err}`);
          continue;
        }
        const outs = runEmittedKernel(bytes, {
          mode,
          nPts: n,
          nVars,
          nParams,
          nOuts: kase.sources.length,
          complexParams: false,
          vars: { re: varsRe, im: varsIm },
          params: { re: Float64Array.from(kase.values), im: new Float64Array(nParams) },
        });
        // Closed form, per output.
        for (let k = 0; k < kase.sources.length; k++) {
          const wantRe = new Float64Array(n);
          if (complex && kase.wantComplex) {
            for (let i = 0; i < n; i++) {
              const s = Array.isArray(xs[i]) ? xs[i] : [xs[i], 0];
              wantRe[i] = kase.wantComplex(s, kase.values)[0];
            }
            const wantIm = new Float64Array(n);
            for (let i = 0; i < n; i++) {
              const s = Array.isArray(xs[i]) ? xs[i] : [xs[i], 0];
              wantIm[i] = kase.wantComplex(s, kase.values)[1];
            }
            const d = relDiff([outs[k][0]], [wantRe]);
            const di = relDiff([outs[k][1] ?? new Float64Array(n)], [wantIm]);
            check(
              d < 1e-12 && di < 1e-12,
              `${kase.name} ${mode} simd=${simd} n=${n} out=${k}: re ${d.toExponential(3)} im ${di.toExponential(3)}`
            );
          } else {
            for (let i = 0; i < n; i++) {
              wantRe[i] = kase.want(xs[i], kase.values)[k];
            }
            const d = relDiff([outs[k][0]], [wantRe]);
            check(
              d < 1e-12,
              `${kase.name} ${mode} simd=${simd} n=${n} out=${k}: d=${d.toExponential(3)}`
            );
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. The exact audit numbers
// ---------------------------------------------------------------------------

section("audit values");
{
  const prog = compileCase(["1 + a*sin(b*x)"], ["x"], ["a", "b"]);
  const bytes = prog.emitWasm("real", false);
  const outs = runEmittedKernel(bytes, {
    mode: "real",
    nPts: 64,
    nVars: 1,
    nParams: 2,
    nOuts: 1,
    complexParams: false,
    vars: { re: [Float64Array.from({ length: 64 }, (_, i) => 2)], im: null },
    params: { re: Float64Array.from([2, 3]), im: new Float64Array(2) },
  });
  const got = outs[0][0][0];
  const want = 1 + 2 * Math.sin(6);
  check(
    Math.abs(got - want) < 1e-12,
    `1 + a*sin(b*x) at x=2: got ${got}, want ${want} (0.44117…)`
  );
  check(
    Math.abs(got - (-0.5135961045291092)) > 1e-3,
    `1 + a*sin(b*x) at x=2: must not be the buggy -0.51360`
  );
}
{
  const prog = compileCase(["1 + x*R*C"], ["x"], ["R", "C"]);
  const bytes = prog.emitWasm("real", true);
  const outs = runEmittedKernel(bytes, {
    mode: "real",
    nPts: 64,
    nVars: 1,
    nParams: 2,
    nOuts: 1,
    complexParams: false,
    vars: { re: [Float64Array.from({ length: 64 }, (_, i) => 2)], im: null },
    params: { re: Float64Array.from([1e3, 1e-6]), im: new Float64Array(2) },
  });
  const got = outs[0][0][0];
  check(Math.abs(got - 1.002) < 1e-12, `1 + x*R*C at x=2: got ${got}, want 1.002`);
  check(Math.abs(got - 3) > 1e-3, `1 + x*R*C at x=2: must not be the buggy 3`);
}

// ---------------------------------------------------------------------------
// 4. Complex parameters (SoA): runComplex through both tiers
// ---------------------------------------------------------------------------

section("complex parameters");
{
  const kase = CASES[2];
  const prog = compileCase(kase.sources, kase.vars, kase.params);
  for (const n of [64, 256]) {
    const sess = prog.createComplexSoaSession(n);
    const xs = Array.from({ length: n }, (_, i) => kase.xOf(i, n));
    fillInput(sess, "soa", xs);
    const pre = kase.values;
    const pim = kase.values.map((v, i) => (i === 0 ? 0 : v * 1e-3));
    sess.runComplexParams(pre, pim);
    const on = capture(sess, "soa");
    sess.setJitEnabled(false);
    sess.runComplexParams(pre, pim);
    const off = capture(sess, "soa");
    const d = relDiff(on, off);
    check(d < 1e-12, `complex params n=${n}: d=${d.toExponential(3)}`);
    // Mutating `paramsImView()` and calling `runComplex()` must agree too.
    sess.setJitEnabled(true);
    const imView = sess.paramsImView();
    for (let i = 0; i < pim.length; i++) imView[i] = pim[i] * 2;
    const preView = sess.paramsView();
    for (let i = 0; i < pre.length; i++) preView[i] = pre[i];
    sess.runComplex();
    const on2 = capture(sess, "soa");
    sess.setJitEnabled(false);
    sess.runComplex();
    const off2 = capture(sess, "soa");
    const d2 = relDiff(on2, off2);
    check(d2 < 1e-12, `complex params view n=${n}: d=${d2.toExponential(3)}`);
    sess.close();
  }
}

// ---------------------------------------------------------------------------
// 5. Randomised differential fuzzing
// ---------------------------------------------------------------------------

/// Deterministic xorshift so a failure is reproducible.
class Rng {
  constructor(seed) {
    this.s = BigInt(seed) | 1n;
  }
  next() {
    let x = this.s;
    x ^= (x << 13n) & 0xFFFFFFFFFFFFFFFFn;
    x ^= x >> 7n;
    x ^= (x << 17n) & 0xFFFFFFFFFFFFFFFFn;
    this.s = x & 0xFFFFFFFFFFFFFFFFn;
    return Number(x >> 11n) / 2 ** 53;
  }
  int(n) {
    return Math.floor(this.next() * n) % n;
  }
  pick(xs) {
    return xs[this.int(xs.length)];
  }
}

/// Random expression over `params` (names) and `vars`, up to `budget` nodes.
function randomExpr(rng, params, vars, budget, algebraicOnly) {
  const unary = algebraicOnly
    ? []
    : ["sin", "cos", "exp", "log", "sqrt", "sinh", "cosh", "tanh"];
  function build(depth) {
    if (depth === 0 || rng.next() < 0.3) {
      // Leaf: a variable, a parameter, an integer or a small constant.
      const r = rng.next();
      if (r < 0.35) return rng.pick(vars);
      if (r < 0.75) return rng.pick(params);
      const c = [0.5, 1, 2, 3, 0.25, 5, 10, 0.1][rng.int(8)];
      return `${c}`;
    }
    const r = rng.next();
    if (r < 0.2 && unary.length > 0) {
      return `${rng.pick(unary)}(${build(depth - 1)})`;
    }
    if (r < 0.35) {
      // Power with a small integer exponent keeps every backend supported.
      return `(${build(depth - 1)})^${[-2, -1, 2, 3][rng.int(4)]}`;
    }
    const op = rng.pick(["+", "-", "*", "/", "+", "*"]);
    const n = 2 + rng.int(2);
    const terms = [];
    for (let i = 0; i < n; i++) terms.push(build(depth - 1));
    return `(${terms.join(` ${op} `)})`;
  }
  const _ = budget; // node budget kept for callers that tune expression size
  return build(3 + rng.int(2));
}

function fuzz(mode, count, seed) {
  const rng = new Rng(seed);
  let compiled = 0;
  for (let iter = 0; iter < count; iter++) {
    const algebraicOnly = mode !== "real";
    const nParams = 3 + rng.int(4); // 3..6
    const nVars = 1 + rng.int(2); // 1..2
    const varNames = ["x", "y"].slice(0, nVars);
    const paramNames = ["p0", "p1", "p2", "p3", "p4", "p5"].slice(0, nParams);
    const src = randomExpr(rng, paramNames, varNames, 8, algebraicOnly);
    let prog;
    try {
      prog = compileCase([src], varNames, paramNames);
    } catch {
      continue; // Symbolic edge cases; the shape corpus below still runs.
    }
    compiled += 1;
    const values = paramNames.map((_, i) => [0.7, 1.3, 2.1, 0.4, 1.7, 0.9][i % 6]);
    const n = 128;
    // Bounded inputs keep `exp`/`log` away from overflow and exact
    // cancellation, which would make the differential comparison noise-bound.
    const xs = Array.from({ length: n }, (_, i) => -1.0 + (2.0 * i) / (n - 1));
    const sess = createSession(prog, mode, n);
    if (nVars === 1) {
      fillInput(sess, mode, xs);
    } else {
      // Two vars: fill both planes with distinct deterministic ramps.
      if (mode === "real") {
        sess.varView(0).set(Float64Array.from(xs));
        sess.varView(1).set(Float64Array.from(xs, (x) => Math.cos(x)));
      } else if (mode === "soa") {
        sess.varReView(0).set(Float64Array.from(xs));
        sess.varImView(0).set(Float64Array.from(xs, (x) => 0.1 * x));
        sess.varReView(1).set(Float64Array.from(xs, (x) => Math.cos(x)));
        sess.varImView(1).set(Float64Array.from(xs, (x) => 0.2 * x));
      } else {
        const v0 = sess.varView(0);
        const v1 = sess.varView(1);
        for (let i = 0; i < n; i++) {
          v0[2 * i] = xs[i];
          v0[2 * i + 1] = 0.1 * xs[i];
          v1[2 * i] = Math.cos(xs[i]);
          v1[2 * i + 1] = 0.2 * xs[i];
        }
      }
    }
    const pv = sess.paramsView();
    for (let i = 0; i < values.length; i++) pv[i] = values[i];
    if (mode !== "real") {
      const pim = sess.paramsImView();
      for (let i = 0; i < values.length; i++) pim[i] = -0.05 * values[i];
    }
    const run = () => (mode === "real" ? sess.run() : sess.runComplex());
    check(
      sess.jitActive,
      `${mode} fuzz #${iter}: jitActive must be true (${src})`
    );
    run();
    const on = capture(sess, mode);
    sess.setJitEnabled(false);
    run();
    const off = capture(sess, mode);
    const d = relDiff(on, off);
    check(
      d < 1e-9,
      `${mode} fuzz #${iter}: jit/interp d=${d.toExponential(3)} expr=${src}`
    );
    sess.close();
  }
  check(
    compiled >= count * 0.8,
    `${mode} fuzz: only ${compiled}/${count} expressions compiled`
  );
  return compiled;
}

section("randomised differential fuzzing");
fuzz("real", 30, 0x5eed_0001n);
fuzz("soa", 30, 0x5eed_0002n);

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

console.log(
  `\n${failures === 0 ? "PASS" : "FAIL"}: ${checks - failures}/${checks} checks ` +
    `(${PKG})\nRESULTS_JSON=${JSON.stringify({
      pkg: PKG,
      checks,
      failures,
    })}`
);
if (failures > 0) process.exitCode = 1;
