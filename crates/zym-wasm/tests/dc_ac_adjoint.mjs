//! Coupled DC→AC total-derivative adjoint: compiled O(1) gradients in Wasm.
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `ZYM_PKG=<pkg> node crates/zym-wasm/tests/dc_ac_adjoint.mjs`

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
function maxAbs(a, b) {
  let worst = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}
function close(a, b, tol) {
  return Math.abs(a - b) <= tol * Math.max(Math.abs(a), Math.abs(b), 1e-300);
}

const DECK = `* coupled dc-ac adjoint bjt ce
.param rc=2k cje=2p cjc=1p rb=1k vbb=0.65
Vb b0 0 DC {vbb} AC 1
VCC vcc 0 5
Rb b0 b {rb}
Q1 c b 0 QN
Rc vcc c {rc}
.model QN NPN(IS=1e-14 BF=100 BR=2 NF=1.0 CJE={cje} VJE=0.75 MJE=0.33 CJC={cjc} VJC=0.75 MJC=0.33 TF=0.5n)
.op
.end
`;

const VALUES = {
  rc: 2000.0,
  cje: 2e-12,
  cjc: 1e-12,
  rb: 1e3,
  vbb: 0.65,
};

section("compiled coupled plan");
const circuit = zym.parseSpice(DECK, ["rc", "cje", "cjc", "rb", "vbb"]);
const probe = circuit.nodeId("c");
const plan = circuit.compileDcAcAdjointPlan(Uint32Array.from([probe]));
check(plan.numProbes === 1, `numProbes ${plan.numProbes}`);
check(plan.numParams === 5, `numParams ${plan.numParams}`);
check(plan.paramNames().join(",") === "rc,cje,cjc,rb,vbb", `paramNames ${plan.paramNames()}`);
const base = Float64Array.from(plan.paramNames(), (name) => VALUES[name]);

section("forward + VJP");
const omegas = Float64Array.from([
  2 * Math.PI * 1e4,
  2 * Math.PI * 4.31e6,
]);
const zero = new Float64Array(2);
const fwd = plan.solveVjp(base, 1, omegas, zero, zero, undefined, 1e-12);
check(fwd.acRe.length === 2 && fwd.acIm.length === 2, "forward shape");
const mag = [Math.hypot(fwd.acRe[0], fwd.acIm[0]), Math.hypot(fwd.acRe[1], fwd.acIm[1])];
check(mag[0] > 30 && mag[0] < 50, `midband |H| ${mag[0]}`);
check(mag[1] > 20 && mag[1] < 40, `-3dB |H| ${mag[1]}`);

const u = Float64Array.from([fwd.acRe[0] / mag[0], fwd.acRe[1] / mag[1]]);
const v = Float64Array.from([fwd.acIm[0] / mag[0], fwd.acIm[1] / mag[1]]);
const grads = plan.solveVjp(base, 1, omegas, u, v, undefined, 1e-12).paramGrads;
check(grads.length === 5, "gradient shape");
check(Math.abs(grads[3]) > 1e-4, `bias-only d|H|/dRb = ${grads[3]}`);

section("VJP vs forward FD");
for (const [index, name, delta] of [
  [0, "rc", 1e-3],
  [3, "rb", 1e-4],
  [4, "vbb", 1e-5],
]) {
  const h = base[index] * delta;
  const sum = (offset) => {
    const p = Float64Array.from(base);
    p[index] += offset;
    const f = plan.solveVjp(p, 1, omegas, zero, zero, undefined, 1e-12);
    return Math.hypot(f.acRe[0], f.acIm[0]) + Math.hypot(f.acRe[1], f.acIm[1]);
  };
  const fd = (sum(h) - sum(-h)) / (2 * h);
  check(close(grads[index], fd, 1e-5), `d|H|/d${name}: ${grads[index]} vs FD ${fd}`);
}

section("full sensitivities");
const sens = plan.solveSensitivities(base, 1, omegas, true, 1e-12);
check(sens.sensRe.length === 10 && sens.sensIm.length === 10, "sensitivity shape");
// Re(H) cotangent isolates the real part; compare with the sensitivity row.
const cotRe = Float64Array.from([1, 0]);
const cotIm = new Float64Array([0, 0]);
const realGrad = plan.solveVjp(base, 1, omegas, cotRe, cotIm, undefined, 1e-12).paramGrads;
const sensRe0 = Float64Array.from([sens.sensRe[0], sens.sensRe[1]]);
check(maxAbs(realGrad.slice(0, 2), sensRe0) < 1e-6 * Math.max(Math.abs(realGrad[0]), 1), "dReH sensitivities == VJP");

section("Bode MSE loss decreases");
const target = Float64Array.from([
  20 * Math.log10(mag[0]) + 1.0,
  20 * Math.log10(mag[1]) + 1.0,
]);
const before = plan.solveBodeMseVjp(base, 1, omegas, "mag_db_mse", target, undefined, undefined, 1e-12);
check(before.losses[0] > 0, "positive Bode loss");
// Normalized per-parameter step (raw gradients span 15 orders of magnitude).
const step = Float64Array.from(base);
for (let i = 0; i < step.length; i++) {
  const g = before.paramGrads[i];
  step[i] -= 1e-6 * base[i] * (g / Math.max(Math.abs(g), 1e-300));
}
const after = plan.solveBodeMseVjp(step, 1, omegas, "mag_db_mse", target, undefined, undefined, 1e-12);
check(after.losses[0] < before.losses[0], `loss ${before.losses[0]} -> ${after.losses[0]}`);

section(`${checks} checks`);
if (failures > 0) {
  console.error(`\n${checks - failures}/${checks} checks passed`);
  process.exit(1);
}
console.log(`\n${checks}/${checks} checks passed`);
