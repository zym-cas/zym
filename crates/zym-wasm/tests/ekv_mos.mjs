//! Batch C12b: four-terminal C-infinity smooth EKV MOSFET (`addEkvMos`) and
//! the compiled operating-point small-signal extractor (`extractMosOp`).
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `ZYM_PKG=<pkg> node crates/zym-wasm/tests/ekv_mos.mjs`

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
function close(a, b, rel, what) {
  const scale = Math.max(Math.abs(a), Math.abs(b), 1e-300);
  check(Math.abs(a - b) / scale <= rel, `${what}: ${a} vs ${b}`);
}

const KP = 1e-4;
const VTO = 0.5;
const N = 1.3;
const UT = 0.025864917007157463;
const W = 10e-6;
const L = 1e-6;
const COX = 1e-2;

section("EKV device, wide-swing operating point");
{
  const ctx = new zym.ZymContext();
  const net = new zym.ZymNonlinearNetlist(ctx);
  const vdd = net.node("vdd");
  const vg = net.node("vg");
  const out = net.node("out");
  net.addVsrc(vdd, 0, 1.8);
  net.addParam("vg0");
  net.addParam("rl");
  net.addParam("cl");
  net.addVsrc(vg, 0, "vg0");
  net.addResistor(vdd, out, "rl");
  net.addCapacitor(out, 0, "cl");
  const device = net.addEkvMos(out, vg, 0, 0, {
    w: W,
    l: L,
    kp: KP,
    vto: VTO,
    n: N,
    ut: UT,
    cox: COX,
    cgso: 1e-10,
    cgdo: 1e-10,
    name: "M1",
  });
  check(device >= 0, "addEkvMos returned a device index");
  check(net.mosDeviceNames[0] === "M1", "instance name recorded");
  const plan = net.compileDcPlan();
  check(plan.numMosDevices === 1, "numMosDevices");
  const params = new Float64Array([0.9, 1e4, 1e-12]);
  const dc = plan.solveSingle(params, "auto");
  const ops = plan.extractMosOp(dc, params);
  check(ops.length === 1, "one operating point");
  const op = ops[0];
  check(op.name === "M1", "op name");
  check(op.kind === "ekv", "op kind");
  check(op.polarity === "nmos", "op polarity");
  check(op.id > 10e-6 && op.id < 1e-3, `drain current ${op.id}`);
  check(op.gm > 0 && op.gds >= 0 && op.gmb > 0, "positive conductances");
  check(op.gmOverId > 3 && op.gmOverId < 40, `gm/Id ${op.gmOverId}`);
  check(op.cgs > 0 && op.cgd > 0, "capacitances");
  check(op.inversionCoeff > 1, `inversion coefficient ${op.inversionCoeff}`);
  check(op.region === "StrongInversionSat", `region ${op.region}`);
  check(Number.isFinite(op.ro), "ro finite");
  // The gm/Id metric is consistent with gm / |id|.
  close(op.gmOverId, op.gm / Math.abs(op.id), 1e-12, "gm/Id identity");
  // ro = 1/gds.
  close(op.ro * op.gds, 1, 1e-9, "ro * gds");

  const dict = plan.mosOpDict(dc, params);
  check(Math.abs(dict["M1_gm"] - op.gm) <= 1e-12 * op.gm, "dict gm");
  check(Math.abs(dict["M1_ro"] - op.ro) <= 1e-9 * op.ro, "dict ro");
  check(Math.abs(dict["M1_cgs"] - op.cgs) <= 1e-12 * op.cgs, "dict cgs");
  const names = plan.mosOpNames();
  check(names.length === 15, "15 flat names");
  check(names[0] === "M1_id", "first flat name");
  const flat = plan.mosOpFlat(dc, params);
  check(flat.length === 15, "15 flat values");
  check(flat[4] === op.gm, "flat gm matches");
}

section("gm/Id sweep across inversion regions");
{
  const ctx = new zym.ZymContext();
  const net = new zym.ZymNonlinearNetlist(ctx);
  const d = net.node("d");
  const g = net.node("g");
  net.addVsrc(d, 0, 0);
  net.addVsrc(g, 0, 0);
  net.addEkvMos(d, g, 0, 0, {
    w: W,
    l: L,
    kp: KP,
    vto: VTO,
    n: N,
    ut: UT,
    cox: COX,
  });
  const plan = net.compileDcPlan();
  const regions = [];
  let prevGmOverId = Infinity;
  let monotone = true;
  for (const vg of [0.2, 0.4, 0.55, 0.7, 0.9, 1.2, 1.6]) {
    const dc = plan.solveSingle(new Float64Array([]), "off");
    // Override the two ideal sources by re-solving with a patched solution:
    // the DC plan's sources are numeric, so rebuild through the extractor
    // bias contract instead.
    const n = plan.unknowns;
    const x = new Float64Array(n);
    x[d - 1] = 0.6;
    x[g - 1] = vg;
    const op = plan.extractMosOp(x, new Float64Array([]))[0];
    regions.push(op.region);
    if (!(op.gmOverId > 0)) {
      monotone = false;
    }
    if (op.gmOverId > prevGmOverId * 1.0001) {
      monotone = false;
    }
    prevGmOverId = op.gmOverId;
  }
  check(monotone, `gm/Id decreases with V_gs: ${prevGmOverId}`);
  check(regions.includes("WeakInversion"), `weak region seen: ${regions}`);
  check(regions.includes("StrongInversionSat"), `strong region seen: ${regions}`);
}

section("PMOS polarity and negative drain current");
{
  const ctx = new zym.ZymContext();
  const net = new zym.ZymNonlinearNetlist(ctx);
  const d = net.node("d");
  const g = net.node("g");
  const s = net.node("s");
  net.addVsrc(d, 0, 0.9);
  net.addVsrc(g, 0, 0.9);
  net.addVsrc(s, 0, 1.8);
  net.addEkvMos(d, g, s, s, {
    w: W,
    l: L,
    kp: KP,
    vto: VTO,
    n: N,
    ut: UT,
    cox: COX,
    pmos: true,
  });
  const plan = net.compileDcPlan();
  const n = plan.unknowns;
  const x = new Float64Array(n);
  x[d - 1] = 0.9;
  x[g - 1] = 0.9;
  x[s - 1] = 1.8;
  const op = plan.extractMosOp(x, new Float64Array([]))[0];
  check(op.polarity === "pmos", "pmos polarity");
  check(op.id < 0, `pmos drain current ${op.id}`);
  check(op.gm > 0 && op.gmb > 0, "pmos conductances positive");
  close(op.vgs, 0.9, 1e-12, "pmos vgs in the device frame");
  // `vgs`/`vds` are reported in the device's own polarity frame, so a PMOS
  // reads positive source-referenced quantities.
  close(op.vds, 0.9, 1e-12, "pmos vds in the device frame");
}

section("symbolic geometry keeps the extractor differentiable");
{
  const ctx = new zym.ZymContext();
  const net = new zym.ZymNonlinearNetlist(ctx);
  const d = net.node("d");
  const g = net.node("g");
  net.addVsrc(d, 0, 0);
  net.addVsrc(g, 0, 0);
  net.addParam("w");
  net.addParam("l");
  net.addParam("vg");
  net.addEkvMos(d, g, 0, 0, {
    w: "w",
    l: "l",
    kp: KP,
    vto: VTO,
    n: N,
    ut: UT,
    cox: COX,
  });
  const plan = net.compileDcPlan();
  const n = plan.unknowns;
  const x = new Float64Array(n);
  x[d - 1] = 1.2;
  x[g - 1] = 0.9;
  const a = plan.extractMosOp(x, new Float64Array([10e-6, 1e-6, 0.9]))[0];
  const b = plan.extractMosOp(x, new Float64Array([20e-6, 1e-6, 0.9]))[0];
  close(b.id / a.id, 2, 1e-9, "id doubles with W");
  close(b.gm / a.gm, 2, 1e-9, "gm doubles with W");
  close(b.cgs / a.cgs, 2, 1e-9, "cgs doubles with W");
}

section("summary");
console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  process.exit(1);
}
