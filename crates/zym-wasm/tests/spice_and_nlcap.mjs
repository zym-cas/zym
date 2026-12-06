//! Charge-conserving nonlinear capacitors and the SPICE `.cir` frontend.
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `node crates/zym-wasm/tests/spice_and_nlcap.mjs <pkg>`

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

const DECK = `D1N4148 clipper
.param cjo=4p tt=5n
Vin in 0 SIN(0 1 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO={cjo} VJ=0.7 M=0.333 TT={tt})
.tran 5n 1u
.ac dec 10 1k 100meg
.end
`;

section("parseSpice metadata");
const circuit = zym.parseSpice(DECK, ["cjo", "tt"]);
check(circuit.title === "D1N4148 clipper", `title ${circuit.title}`);
check(circuit.numNodes >= 2, `nodes ${circuit.numNodes}`);
check(circuit.numParams === 2, `params ${circuit.numParams}`);
check(circuit.nodeId("GND") === 0, "GND maps to 0");
const outNode = circuit.nodeId("out");
check(outNode > 0, `out node ${outNode}`);
const defaults = circuit.paramDefaults();
check(defaults.length === 2, `paramDefaults length ${defaults.length}`);
check(defaults[0][0] === "cjo" && Math.abs(defaults[0][1] - 4e-12) < 1e-24, "cjo default");
check(defaults[1][0] === "tt" && Math.abs(defaults[1][1] - 5e-9) < 1e-20, "tt default");
check(Math.abs(circuit.paramDefault("CJO") - 4e-12) < 1e-24, "paramDefault case-insensitive");
check(circuit.initialConditions().length === 0, "no .ic");
const analyses = circuit.analyses().map((a) => Array.from(a));
check(analyses.length === 2, `analyses ${analyses.length}`);
check(analyses[0][0] === "tran", `analysis 0 ${analyses[0]}`);
check(analyses[1][0] === "ac" && analyses[1][1] === "dec", `analysis 1 ${analyses[1]}`);

section("parsed clipper: forward + discrete adjoint");
const net = circuit.netlist;
check(net.numUnknowns >= 3, `unknowns ${net.numUnknowns}`);
check(net.numCharges === 1, `charges ${net.numCharges}`);
const plan = net.compileTransientPlan("bdf2", "dc", undefined);
const steps = 80;
const tStop = 4e-7;
const stride = steps + 1;
const probe = outNode - 1;
const base = Float64Array.from([4e-12, 5e-9]);
const targetCorners = Float64Array.from([5e-12, 8e-9]);
const target = new Float64Array(stride);
plan.solveFixedStep(targetCorners, tStop, steps, Uint32Array.from([probe]), target, "off");
const values = new Float64Array(stride);
const fwd = plan.solveFixedStep(base, tStop, steps, Uint32Array.from([probe]), values, "off");
check(Number(fwd[1]) === 0, `forward failed ${fwd[1]}`);
const dloss = new Float64Array(stride);
let manualLoss = 0;
for (let i = 0; i < stride; i++) {
  const d = values[i] - target[i];
  dloss[i] = (2 * d) / stride;
  manualLoss += d * d;
}
manualLoss /= stride;
const vjp = plan.solveFixedStepVjp(
  base,
  tStop,
  steps,
  Uint32Array.from([probe]),
  dloss,
  "off",
);
check(Number(vjp[2]) === 0, `vjp failed ${vjp[2]}`);
const grads = vjp[1];
check(grads.length === 2, `grads length ${grads.length}`);
check(
  grads.every((g) => Number.isFinite(g) && Math.abs(g) > 0),
  `grads ${Array.from(grads)}`,
);
// Finite differences (Richardson) of the forward loss.
function lossOf(corners) {
  const v = new Float64Array(stride);
  plan.solveFixedStep(corners, tStop, steps, Uint32Array.from([probe]), v, "off");
  let loss = 0;
  for (let i = 0; i < stride; i++) loss += (v[i] - target[i]) ** 2;
  return loss / stride;
}
const delta = 1e-3;
for (let i = 0; i < 2; i++) {
  const minus = Float64Array.from(base);
  const plus = Float64Array.from(base);
  plus[i] = base[i] * Math.exp(delta);
  minus[i] = base[i] * Math.exp(-delta);
  const coarse = (lossOf(plus) - lossOf(minus)) / (2 * delta) / base[i];
  const hPlus = Float64Array.from(base);
  const hMinus = Float64Array.from(base);
  hPlus[i] = base[i] * Math.exp(delta * 0.5);
  hMinus[i] = base[i] * Math.exp(-delta * 0.5);
  const fine = (lossOf(hPlus) - lossOf(hMinus)) / delta / base[i];
  const fd = (4 * fine - coarse) / 3;
  check(
    Math.abs(grads[i] - fd) <= 1e-6 * Math.max(Math.abs(fd), Math.abs(grads[i]), 1e-12),
    `grad ${i}: ${grads[i]} vs fd ${fd}`,
  );
}

section("charge conservation through addJunctionCap");
const ctx = new zym.ZymContext();
const conserved = new zym.ZymNonlinearNetlist(ctx);
const src = conserved.node("src");
conserved.addVsrcPulse(src, 0, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0);
conserved.addJunctionCap(src, 0, 10e-12, 0.7, 0.5, 0.5);
check(conserved.numCharges === 1, "one charge element");
const cplan = conserved.compileTransientPlan("trap", "zero", undefined);
const branch = conserved.numUnknowns - 1;
const cSteps = 50;
const cStop = 1e-9;
const cvals = new Float64Array(cSteps + 1);
cplan.solveFixedStep(new Float64Array(0), cStop, cSteps, Uint32Array.from([branch]), cvals, "off");
let integral = 0;
for (let k = 1; k <= cSteps; k++) integral += cvals[k] * (cStop / cSteps);
check(Math.abs(integral) < 1e-13, `conserved integral ${integral}`);

section("addDiodeWithCap + addNonlinearCharge");
const nl = new zym.ZymNonlinearNetlist(ctx);
const n0 = nl.node("n");
nl.addParam("is");
nl.addParam("nvt");
const indices = Array.from(nl.addDiodeWithCap(n0, 0, "is", "nvt", 4e-12, 0.7, 0.333, 0.5, 5e-9));
check(indices.length === 2, `diode indices ${indices}`);
check(nl.numNonlinear === 1, `nonlinear ${nl.numNonlinear}`);
check(nl.numCharges === 1, `charges ${nl.numCharges}`);
const portName = zym.ZymNonlinearNetlist.portSymbolName(0);
check(typeof portName === "string" && portName.length > 0, "port symbol name");
const port = ctx.symbol(portName);
const c0 = ctx.symbol("c0");
const fifth = ctx.parse("0.2");
const expr = c0.mul(port.add(port.mul(port).mul(fifth)));
nl.addParam("c0");
nl.addNonlinearCharge(n0, 0, [[n0, 0]], expr);
check(nl.numCharges === 2, `charges after add ${nl.numCharges}`);

console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  process.exit(1);
}
