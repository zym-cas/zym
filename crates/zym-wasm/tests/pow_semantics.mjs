//! `Pow` semantics and half-integer `Sqrt` lowering through the Wasm bundles.
//!
//! Run against a wasm-bindgen nodejs package:
//! `node crates/zym-wasm/tests/pow_semantics.mjs <pkg>`
//!
//! Covers `x^y` (general power), `x^(1/2)`, `x^(-1/2)`, `x^(3/2)`,
//! `x^(-3/2)` and a junction-charge-shaped `(1 - v/0.7)^(1 - 0.333)` against
//! JavaScript's `Math.pow`, including NaN / infinity / zero lanes.

import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = process.argv[2]
  ? resolve(process.argv[2])
  : process.env.ZYM_PKG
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

const ctx = new zym.ZymContext();
const [x, y] = ctx.symbols("x y");

// The lowering only applies to constant exponents; a symbolic exponent keeps
// the general power path.
const exprs = [
  ctx.parse("x^y"),
  ctx.parse("x^(1/2)"),
  ctx.parse("x^(-1/2)"),
  ctx.parse("x^(3/2)"),
  ctx.parse("x^(-3/2)"),
  ctx.parse("(1 - x/0.7)^(1 - 0.333)"),
];
const program = zym.compile(exprs, [x, y], []);
check(program.numOutputs === exprs.length, "program outputs");
check(program.numVars === 2, "program vars");

const N = 41;

function expected(exprIndex, xv, yv) {
  switch (exprIndex) {
    case 0:
      return Math.pow(xv, yv);
    case 1:
      return Math.pow(xv, 0.5);
    case 2:
      return Math.pow(xv, -0.5);
    case 3:
      return Math.pow(xv, 1.5);
    case 4:
      return Math.pow(xv, -1.5);
    default:
      return Math.pow(1 - xv / 0.7, 1 - 0.333);
  }
}

section("value parity vs Math.pow");
const sess = program.createRealSession(N);
{
  const xv = sess.varView(0);
  const yv = sess.varView(1);
  // Positive grid plus a few special lanes; `Math.pow` defines the reference.
  const specials = [0.0, -0.0, -2.0, 2.0, 1e300, 1e-308, Infinity, NaN];
  for (let i = 0; i < N; i++) {
    if (i < N - specials.length) {
      xv[i] = 0.05 + (3.0 * i) / (N - specials.length);
      yv[i] = -2.0 + (4.0 * (i % 7)) / 7.0;
    } else {
      xv[i] = specials[N - 1 - i];
      yv[i] = 0.5;
    }
  }
  sess.runParams([]);
  const out = sess.outView();
  let worst = 0;
  for (let o = 0; o < exprs.length; o++) {
    for (let i = 0; i < N; i++) {
      const got = out[o * N + i];
      const want = expected(o, xv[i], yv[i]);
      if (Number.isNaN(want)) {
        check(Number.isNaN(got), `o${o} lane ${i}: ${got} vs NaN`);
        continue;
      }
      if (!Number.isFinite(want) || want === 0) {
        check(got === want, `o${o} lane ${i}: ${got} vs ${want}`);
        continue;
      }
      const rel = Math.abs(got - want) / Math.abs(want);
      worst = Math.max(worst, rel);
      check(rel < 1e-13, `o${o} lane ${i}: ${got} vs ${want} (rel ${rel})`);
    }
  }
  console.log(`  worst relative error: ${worst.toExponential(3)}`);
}

section("junction-charge identity w^(1-M) = w*exp(-M ln w)");
{
  // The engine builds the SPICE depletion charge with the exp/log identity;
  // the value must match the exact real power to well below the AC tolerance.
  const w = 0.35;
  const m = 0.333;
  const viaIdentity = w * Math.exp(-m * Math.log(w));
  const exact = Math.pow(w, 1 - m);
  check(
    Math.abs(viaIdentity - exact) / exact < 1e-14,
    `identity ${viaIdentity} vs ${exact}`,
  );
}

section("integer and repeated-exponent lowering");
{
  const p2 = zym.compile([ctx.parse("x^2"), ctx.parse("x^3"), ctx.parse("x^(-2)")], [x], []);
  const s2 = p2.createRealSession(8);
  const xv = s2.varView(0);
  for (let i = 0; i < 8; i++) xv[i] = 0.5 + 0.25 * i;
  s2.runParams([]);
  const out = s2.outView();
  for (let i = 0; i < 8; i++) {
    const v = xv[i];
    const want = [v * v, v * v * v, 1 / (v * v)];
    for (let o = 0; o < 3; o++) {
      const rel = Math.abs(out[o * 8 + i] - want[o]) / Math.abs(want[o]);
      check(rel < 1e-15, `int pow o${o} lane ${i}: rel ${rel}`);
    }
  }
}

console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  process.exit(1);
}
