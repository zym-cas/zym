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

// ---------------------------------------------------------------------------
// Batch C12d: smooth short-channel extensions (`dibl`, `theta`, `lambdaClm`,
// `vClm`, `ntnoi`). Everything here also runs in the `circuit-lite` bundle.
// ---------------------------------------------------------------------------

/** One EKV device with the drain and gate held by parameter'd ideal sources. */
function scDevice(opts) {
  const ctx = new zym.ZymContext();
  const net = new zym.ZymNonlinearNetlist(ctx);
  const d = net.node("d");
  const g = net.node("g");
  net.addParam("vg0");
  net.addParam("vd0");
  net.addVsrc(g, 0, "vg0");
  net.addVsrc(d, 0, "vd0");
  net.addEkvMos(
    d,
    g,
    0,
    0,
    Object.assign({ w: W, l: L, kp: KP, vto: VTO, n: N, ut: UT }, opts),
  );
  const plan = net.compileDcPlan();
  return {
    net,
    plan,
    op(vg, vd) {
      const params = new Float64Array([vg, vd]);
      return plan.extractMosOp(plan.solveSingle(params, "off"), params)[0];
    },
  };
}

section("short-channel defaults are a byte-exact no-op");
{
  const plain = scDevice({});
  const explicit = scDevice({ dibl: 0, theta: 0, lambdaClm: 0, vClm: 0.5, ntnoi: 1 });
  for (const [vg, vd] of [
    [0.4, 0.2],
    [0.9, 0.9],
    [1.6, 1.6],
  ]) {
    const a = plain.op(vg, vd);
    const b = explicit.op(vg, vd);
    check(
      a.id === b.id,
      `defaults change i_d at vg=${vg} vd=${vd}: ${a.id} vs ${b.id}`,
    );
    check(a.gds === b.gds, `defaults change g_ds at vg=${vg} vd=${vd}`);
  }
}

section("dibl raises saturated current with drain bias");
{
  const off = scDevice({});
  const on = scDevice({ dibl: 0.03 });
  // Same gate bias, two drain biases: with DIBL the current must *rise*.
  const rise = (d) => d.op(0.7, 1.6).id / d.op(0.7, 0.6).id;
  const plain = rise(off);
  const dibled = rise(on);
  check(
    dibled > plain,
    `DIBL did not steepen the output family: ${dibled} vs ${plain}`,
  );
  // The weak-inversion point is where DIBL bites hardest.
  const weak = on.op(0.3, 1.6).id / off.op(0.3, 1.6).id;
  check(weak > 1.5, `DIBL barely moved sub-threshold current: ratio ${weak}`);
  check(on.op(0.7, 0.6).gds > 0, "g_ds stays positive with DIBL on");
}

section("theta is a monotone mobility degradation");
{
  const off = scDevice({});
  const on = scDevice({ theta: 0.4 });
  const strongOff = off.op(1.6, 1.0).id;
  const strongOn = on.op(1.6, 1.0).id;
  check(
    strongOn < strongOff,
    `THETA did not degrade strong-inversion current: ${strongOn} vs ${strongOff}`,
  );
  // Weak inversion is essentially untouched (f_mob -> 1).  At vg=0.25 the
  // current is ~1 nA, so the DC solve's own tolerance (~3e-13 A) is far larger
  // than the model's ~8e-6 mobility shift: gate the *ratio*, not the value.
  const relWeak = Math.abs(on.op(0.25, 1.0).id / off.op(0.25, 1.0).id - 1);
  const relStrong = Math.abs(strongOn / strongOff - 1);
  check(relWeak < 1e-2, `THETA moved weak-inversion current by ${relWeak}`);
  check(
    relStrong > 10 * relWeak,
    `THETA is not inversion-dependent: strong ${relStrong} vs weak ${relWeak}`,
  );
  check(on.op(1.6, 1.0).gds > 0, "g_ds stays positive with THETA on");
}

section("lambdaClm adds a concave output-conductance slope");
{
  const off = scDevice({});
  const on = scDevice({ lambdaClm: 0.15, vClm: 0.3 });
  const slope = (d) => (d.op(0.9, 1.2).id - d.op(0.9, 0.4).id) / 0.8;
  check(
    slope(on) > slope(off),
    `LAMBDA_CLM did not increase dI/dV_DS: ${slope(on)} vs ${slope(off)}`,
  );
  check(on.op(0.9, 1.2).gds > off.op(0.9, 1.2).gds, "g_ds grew with LAMBDA_CLM");
  // `vClm` is dormant until `lambdaClm` is non-zero.
  const kneeA = scDevice({ vClm: 0.1 });
  const kneeB = scDevice({ vClm: 2.0 });
  check(
    kneeA.op(0.9, 1.2).id === kneeB.op(0.9, 1.2).id,
    "vClm must be inert while lambdaClm is zero",
  );
  // ... and live once it is.
  const liveA = scDevice({ lambdaClm: 0.15, vClm: 0.1 });
  const liveB = scDevice({ lambdaClm: 0.15, vClm: 2.0 });
  check(
    liveA.op(0.9, 1.2).id !== liveB.op(0.9, 1.2).id,
    "vClm did not change the CLM shape",
  );
}

section("ntnoi scales the thermal noise PSD");
{
  const noiseAt = (ntnoi) => {
    const ctx = new zym.ZymContext();
    const net = new zym.ZymNonlinearNetlist(ctx);
    const d = net.node("d");
    const g = net.node("g");
    const rail = net.node("rail");
    net.addParam("vg0");
    net.addParam("vd0");
    net.addParam("rl");
    net.addVsrc(g, 0, "vg0");
    net.addVsrc(rail, 0, "vd0");
    net.addResistor(d, rail, "rl");
    net.addEkvMos(d, g, 0, 0, {
      w: W,
      l: L,
      kp: KP,
      vto: VTO,
      n: N,
      ut: UT,
      cox: COX,
      ntnoi,
      name: "M1",
    });
    const plan = net.compileNoisePlan(d, 0, 0, 300.15);
    const corners = new Float64Array([0.9, 1.8, 1e4]);
    const freqs = new Float64Array([1e8]);
    return plan.solveNoise(corners, 1, freqs, "off")[0][0];
  };
  // `solveNoise` returns `[onoise_psd, inoise_psd, |H|]` with the PSDs in
  // V^2/Hz, so the values add in power directly.  The load resistor carries
  // its own thermal noise, which `ntnoi` must not scale; `ntnoi = 0` therefore
  // isolates the device term exactly.
  const p0 = noiseAt(0);
  const p1 = noiseAt(1);
  const p35 = noiseAt(3.5);
  const mos = p1 - p0;
  check(p1 > 0, "reference thermal noise is positive");
  check(
    mos > 0.5 * p1,
    `the device should dominate the output PSD, but only ${mos / p1} of it is`,
  );
  close((p35 - p0) / mos, 3.5, 1e-6, "NTNOI scales only the MOS thermal PSD");
}

section("summary");
console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  process.exit(1);
}
