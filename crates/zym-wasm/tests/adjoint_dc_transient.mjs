//! Batch C7: exact DC / transient discrete-adjoint sensitivities.
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `npm test` runs both, or `ZYM_PKG=<pkg> node tests/adjoint_dc_transient.mjs`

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
function relErr(got, want) {
  return Math.abs(got - want) / Math.max(Math.abs(want), Math.abs(got), 1e-30);
}

const VT = 0.025852;
const ctx = new zym.ZymContext();

// ----------------------------------------------------------------------
// Nonlinear DC adjoint
// ----------------------------------------------------------------------
section("DC VJP / sensitivities");
{
  const net = new zym.ZymNonlinearNetlist(ctx);
  const vdd = net.node("vdd");
  const a = net.node("a");
  net.addParam("vdd");
  net.addParam("r");
  net.addParam("is");
  net.addParam("nvt");
  net.addVsrc(vdd, 0, "vdd");
  net.addResistor(vdd, a, "r");
  net.addDiode(a, 0, "is", "nvt");
  const plan = net.compileDcPlan();
  check(plan.numParams === 4, `DC params ${plan.numParams}`);

  const base = [2.0, 500.0, 1e-13, 0.9 * VT];
  const corners = new Float64Array(base);
  const probe = a - 1;
  const dloss = new Float64Array([1.0]);
  const vjp = plan.solveBatchVjp(
    corners,
    new Uint32Array([probe]),
    dloss,
    "auto",
  );
  check(vjp[2] === 0, `DC VJP failed ${vjp[2]}`);
  const grads = vjp[1];
  for (let i = 0; i < 4; i++) {
    const delta = 1e-4;
    const plus = base.slice();
    const minus = base.slice();
    plus[i] = base[i] * Math.exp(delta);
    minus[i] = base[i] * Math.exp(-delta);
    const xp = plan.solveSingle(new Float64Array(plus), "auto");
    const xm = plan.solveSingle(new Float64Array(minus), "auto");
    const fd = (xp[probe] - xm[probe]) / (2 * delta) / base[i];
    check(relErr(grads[i], fd) < 1e-8, `DC grad ${i}: ${grads[i]} vs ${fd}`);
  }
  check(
    Math.abs(vjp[0][0] - plan.solveSingle(new Float64Array(base), "auto")[probe]) <
      1e-13,
    "DC probe value",
  );

  const sens = plan.solveBatchSensitivities(
    corners,
    new Uint32Array([probe]),
    "auto",
  );
  check(sens[2] === 0, `DC sensitivities failed ${sens[2]}`);
  for (let i = 0; i < 4; i++) {
    const delta = 1e-4;
    const plus = base.slice();
    const minus = base.slice();
    plus[i] = base[i] * Math.exp(delta);
    minus[i] = base[i] * Math.exp(-delta);
    const xp = plan.solveSingle(new Float64Array(plus), "auto");
    const xm = plan.solveSingle(new Float64Array(minus), "auto");
    const fd = (xp[probe] - xm[probe]) / (2 * delta) / base[i];
    check(relErr(sens[1][i], fd) < 1e-8, `sens ${i}: ${sens[1][i]} vs ${fd}`);
  }
}

// ----------------------------------------------------------------------
// Transient discrete adjoint
// ----------------------------------------------------------------------
section("transient VJP");
{
  const net = new zym.ZymNonlinearNetlist(ctx);
  const src = net.node("src");
  const out = net.node("out");
  net.addParam("v0");
  net.addParam("r");
  net.addParam("c");
  net.addVsrc(src, 0, "v0");
  net.addResistor(src, out, "r");
  net.addCapacitor(out, 0, "c");
  const plan = net.compileTransientPlan("bdf2", "zero");
  check(plan.numParams === 3, `transient params ${plan.numParams}`);

  const base = [1.0, 1000.0, 1e-9];
  const nSteps = 60;
  const tStop = 6e-7;
  const stride = nSteps + 1;
  const weights = new Float64Array(stride);
  for (let n = 0; n < stride; n++) {
    weights[n] = 1.0 / (1.0 + n) + (n === 0 ? 0.25 : 0.0);
  }
  const probe = out - 1;
  const forwardBuf = new Float64Array(stride);
  const stats = plan.solveFixedStep(
    new Float64Array(base),
    tStop,
    nSteps,
    new Uint32Array([probe]),
    forwardBuf,
    "auto",
  );
  check(stats[1] === 0, `forward failed ${stats[1]}`);

  const vjp = plan.solveFixedStepVjp(
    new Float64Array(base),
    tStop,
    nSteps,
    new Uint32Array([probe]),
    weights,
    "auto",
  );
  check(vjp[2] === 0, `transient VJP failed ${vjp[2]}`);
  check(vjp[3] === 0, `transient VJP fallbacks ${vjp[3]}`);
  const probes = vjp[0];
  const grads = vjp[1];
  let worstProbe = 0;
  for (let n = 0; n < stride; n++) {
    worstProbe = Math.max(worstProbe, Math.abs(probes[n] - forwardBuf[n]));
  }
  check(worstProbe < 1e-14, `probe parity ${worstProbe}`);

  const loss = (values) => {
    let sum = 0;
    for (let n = 0; n < stride; n++) sum += weights[n] * values[n];
    return sum;
  };
  for (let i = 0; i < 3; i++) {
    const delta = 1e-4;
    const plus = base.slice();
    const minus = base.slice();
    plus[i] = base[i] * Math.exp(delta);
    minus[i] = base[i] * Math.exp(-delta);
    const bp = new Float64Array(stride);
    const bm = new Float64Array(stride);
    plan.solveFixedStep(
      new Float64Array(plus),
      tStop,
      nSteps,
      new Uint32Array([probe]),
      bp,
      "auto",
    );
    plan.solveFixedStep(
      new Float64Array(minus),
      tStop,
      nSteps,
      new Uint32Array([probe]),
      bm,
      "auto",
    );
    const fd = (loss(bp) - loss(bm)) / (2 * delta) / base[i];
    check(
      relErr(grads[i], fd) < 1e-8,
      `transient grad ${i}: ${grads[i]} vs ${fd}`,
    );
  }
}

console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) process.exit(1);
