//! Batch C12: compiled .noise, mutual inductance K and smooth switch S.
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `ZYM_PKG=<pkg> node crates/zym-wasm/tests/noise_and_k.mjs`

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

const ctx = new zym.ZymContext();
const net = new zym.ZymNonlinearNetlist(ctx);
const vin = net.node("vin");
const out = net.node("out");
net.addVsrc(vin, 0, 0);
net.addResistor(vin, out, 1000);
net.addCapacitor(out, 0, 1e-6);
const plan = net.compileNoisePlan(out, 0);
check(plan.numNoiseSources === 1, "one resistor noise source");
check(plan.noiseSourceNames().length === 1, "source name table");
const freqs = new Float64Array([1, 10, 100, 1000, 1e4, 1e5]);
const res = plan.solveNoise(new Float64Array([]), 1, freqs);
check(res.length === 3, "solveNoise returns 3 arrays");
const inoise = res[1];
const expected = 4 * 1.38064852e-23 * 300.15 * 1000;
for (let k = 0; k < freqs.length; k++) {
  check(Math.abs(inoise[k] - expected) <= 1e-12 * expected, `inoise[${k}]`);
}

// Mutual inductance + smooth switch builders.
const kn = new zym.ZymNetlist(ctx);
const a = kn.node("a");
const b = kn.node("b");
const l1 = kn.addInductor(a, 0, 1e-3);
const l2 = kn.addInductor(b, 0, 4e-3);
kn.addMutualInductance(l1, l2, 0.95);
kn.addVsrc(a, 0, 1);
kn.addResistor(b, 0, 1e3);
const ac = kn.compileAcPlan(b, 0);
const h = ac.sweep(new Float64Array([2 * Math.PI * 1e6]));
check(Math.hypot(h[0][0], h[1][0]) > 0, "transformer AC response");

const sn = new zym.ZymNonlinearNetlist(ctx);
const c = sn.node("c");
const o = sn.node("o");
sn.addSmoothSwitch(o, 0, c, 0, 10, 1e9, 0, 0.2);
const dc = sn.compileDcPlan();
check(dc.unknowns > 0, "smooth switch DC plan");

if (failures > 0) {
  console.error(`\n${failures}/${checks} checks failed`);
  process.exit(1);
}
console.log(`noise_and_k: ${checks}/${checks} checks passed`);
