//! compiled lockstep Harmonic Balance (periodic steady state) and its exact
//! frequency-domain adjoint.
//!
//! Works in both `full` and `circuit-lite` bundles:
//! `ZYM_PKG=<pkg> node crates/zym-wasm/tests/harmonic_balance.mjs`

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
/** `null` when `fn()` throws an error whose text contains `needle`. */
function throws(fn, needle) {
  try {
    fn();
  } catch (error) {
    return String(error).includes(needle) ? null : `wrong message: ${error}`;
  }
  return `expected an error containing '${needle}'`;
}
/** `null` when `fn()` does not throw. */
function ok(fn) {
  try {
    fn();
  } catch (error) {
    return `unexpected error: ${error}`;
  }
  return null;
}

const F0 = 1.0e6;
const VT = 0.025852;

// Electrical parameters of the diode clipper, by name.
const CLIPPER = {
  amp: 2.0, // sine amplitude (V)
  voff: 0.05, // sine offset (V)
  r: 50.0, // series resistor (ohm)
  is: 1.0e-12, // diode saturation current (A)
  nvt: 2.0 * VT, // diode thermal voltage n*VT (V)
  cjo: 1.0e-12, // zero-bias junction capacitance (F)
  vj: 0.7, // built-in potential (V)
  m: 0.35, // grading coefficient
  tt: 0.5e-9, // transit time (s)
  c: 1.0e-9, // shunt capacitance (F)
};

/** Series R, diode with junction charge, shunt C, symbolic sine drive. */
function buildClipper(net) {
  const vin = net.node("vin");
  const out = net.node("out");
  net.addVsrcSineExpr(vin, 0, "voff", "amp", F0);
  net.addResistor(vin, out, "r");
  net.addDiodeWithCap(out, 0, "is", "nvt", "cjo", "vj", "m", 0.5, "tt");
  net.addCapacitor(out, 0, "c");
  return out;
}

function clipper(ctx, harmonics = 7, options = {}) {
  const net = new zym.ZymNonlinearNetlist(ctx);
  const out = buildClipper(net);
  const plan = net.compileHbPlan(F0, harmonics, options);
  return { net, plan, out };
}

/** CLIPPER values in the plan's parameter order. */
function corner(plan, overrides = {}) {
  const values = Object.assign({}, CLIPPER, overrides);
  return Float64Array.from(plan.paramNames(), (name) => values[name]);
}

/** Packed `[c0, c1, s1, ..., cH, sH]` spectrum of one unknown. */
function row(spectrum, plan, probe) {
  const k = plan.spectrumLen;
  return spectrum.subarray(probe * k, (probe + 1) * k);
}

/** A one-probe spectrum padded to the plan's `solutionLen`. */
function fullSpectrum(plan, r, probe) {
  const out = new Float64Array(plan.solutionLen);
  out.set(r, probe * plan.spectrumLen);
  return out;
}

/** THD of one packed spectrum and `dTHD / d(coefficient)`. */
function thdAndCotangent(r, numHarmonics) {
  let distortion = 0;
  for (let h = 2; h <= numHarmonics; h++) {
    distortion += r[2 * h - 1] ** 2 + r[2 * h] ** 2;
  }
  distortion = Math.sqrt(distortion);
  const fundamental = Math.hypot(r[1], r[2]);
  const thd = distortion / fundamental;
  const d = new Float64Array(r.length);
  for (let h = 2; h <= numHarmonics; h++) {
    d[2 * h - 1] = r[2 * h - 1] / (distortion * fundamental);
    d[2 * h] = r[2 * h] / (distortion * fundamental);
  }
  d[1] = (-thd * r[1]) / fundamental ** 2;
  d[2] = (-thd * r[2]) / fundamental ** 2;
  return { thd, d };
}

function thdOfRow(plan, r, probe) {
  return plan.thd(fullSpectrum(plan, r, probe), probe);
}

/** `d(probe spectrum) / d(param)` by Richardson-extrapolated central differences. */
function fdSensitivities(plan, base, probe) {
  const step = 0.01;
  const at = (q, sign, relative) => {
    const p = base[q];
    const delta = p !== 0 ? p * Math.expm1(sign * relative) : sign * relative;
    const plus = base.slice();
    plus[q] = p + delta;
    return [row(plan.solveSingle(plus), plan, probe), delta];
  };
  const out = [];
  for (let q = 0; q < base.length; q++) {
    const [cp, cpD] = at(q, 1, step);
    const [cm, cmD] = at(q, -1, step);
    const [fp, fpD] = at(q, 1, step / 2);
    const [fm, fmD] = at(q, -1, step / 2);
    const values = new Float64Array(plan.spectrumLen);
    for (let j = 0; j < values.length; j++) {
      const coarse = (cp[j] - cm[j]) / (cpD - cmD);
      const fine = (fp[j] - fm[j]) / (fpD - fmD);
      values[j] = (4 * fine - coarse) / 3;
    }
    out.push(values);
  }
  return out;
}

const ctx = new zym.ZymContext();

// ----------------------------------------------------------------------
// Linear circuit: analytic transfer
// ----------------------------------------------------------------------
section("linear RC low-pass: analytic phasor, metrics, zero-copy buffers");
{
  const net = new zym.ZymNonlinearNetlist(ctx);
  const vin = net.node("vin");
  const out = net.node("out");
  net.addVsrcSineExpr(vin, 0, 0.0, "amp", F0);
  net.addResistor(vin, out, "r");
  net.addCapacitor(out, 0, "c");
  const plan = net.compileHbPlan(F0, 6, { gmin: 0.0 });
  check(plan instanceof zym.ZymHbPlan, "compileHbPlan returns ZymHbPlan");
  // The canonical-name spelling compiles the same circuit with the same API.
  const canonical = net.compileHarmonicBalancePlan(F0, 6, { gmin: 0.0 });
  check(canonical instanceof zym.ZymHarmonicBalancePlan, "canonical plan class");
  check(canonical.spectrumLen === plan.spectrumLen, "canonical spectrumLen");
  check(plan.unknowns === 3, `unknowns ${plan.unknowns}`);
  check(plan.numHarmonics === 6, `numHarmonics ${plan.numHarmonics}`);
  check(plan.spectrumLen === 13, `spectrumLen ${plan.spectrumLen}`);
  check(plan.solutionLen === 39, `solutionLen ${plan.solutionLen}`);
  check(plan.numSamples === 32, `numSamples ${plan.numSamples}`);
  check(plan.fundamental === F0, `fundamental ${plan.fundamental}`);
  check(plan.linearSolver === "direct_sparse", `auto resolves (${plan.linearSolver})`);
  check(plan.isMatrixFree === false, "isMatrixFree");
  check(plan.numDevices === 0, `numDevices ${plan.numDevices}`);
  check(plan.numWaveforms === 1, `numWaveforms ${plan.numWaveforms}`);
  check(Math.abs(plan.timeStep - 1 / (32 * F0)) < 1e-30, "timeStep");
  check(plan.paramNames().join(",") === "amp,r,c", `paramNames ${plan.paramNames()}`);
  check(plan.slots > 0, `slots ${plan.slots}`);
  check(plan.lanes >= 1 && plan.numCharges === 0, "lanes/numCharges");
  const times = plan.sampleTimes();
  check(times.length === 32 && times[0] === 0, "sampleTimes");
  check(Math.abs(times[31] - 31 * plan.timeStep) < 1e-30, "sampleTimes[-1]");
  const into = new Float64Array(32);
  plan.sampleTimesInto(into);
  check(maxAbs(into, times) === 0, "sampleTimesInto");

  const [amp, r, c] = [2.0, 1.0e3, 470e-12];
  const x = plan.solveSingle(Float64Array.from([amp, r, c]));
  check(x.length === 39, `solveSingle length ${x.length}`);
  check(maxAbs(canonical.solveSingle(Float64Array.from([amp, r, c])), x) === 0, "ZymHbPlan == ZymHarmonicBalancePlan");
  // `amp * sin(w t)` has phasor `-j amp`: `(c_1, s_1) = (0, amp)`.
  const source = row(x, plan, vin - 1);
  check(Math.abs(source[1]) < 1e-12 && Math.abs(source[2] - amp) < 1e-12, "source phasor");
  // H = 1 / (1 + j w R C) drives `-j amp`; the phasor is `V = c_1 - j s_1`.
  const wRc = 2 * Math.PI * F0 * r * c;
  const hRe = 1 / (1 + wRc * wRc);
  const hIm = -wRc / (1 + wRc * wRc);
  const vRe = amp * hIm;
  const vIm = -amp * hRe;
  const probe = out - 1;
  const got = row(x, plan, probe);
  check(Math.abs(got[1] - vRe) < 1e-12, `c_1 ${got[1]} vs ${vRe}`);
  check(Math.abs(got[2] + vIm) < 1e-12, `s_1 ${got[2]} vs ${-vIm}`);
  check(Math.abs(got[0]) < 1e-12, "no DC");
  check(plan.thd(x, probe) < 1e-12, `linear thd ${plan.thd(x, probe)}`);
  const [magnitude, phase] = plan.harmonicMagPhase(x, probe, 1);
  check(Math.abs(magnitude - amp * Math.hypot(hRe, hIm)) < 1e-12, `|H| ${magnitude}`);
  check(Math.abs(phase - Math.atan2(vIm, vRe)) < 1e-9, `phase ${phase}`);
  const dbm = 10 * Math.log10((magnitude * magnitude) / 100e-3);
  check(Math.abs(plan.harmonicDbm(x, probe, 1) - dbm) < 1e-9, "harmonicDbm 50 ohm");
  const dbm75 = 10 * Math.log10((magnitude * magnitude) / 150e-3);
  check(Math.abs(plan.harmonicDbm(x, probe, 1, 75.0) - dbm75) < 1e-9, "harmonicDbm 75 ohm");
  const [dc] = plan.harmonicMagPhase(x, probe, 0);
  check(Math.abs(dc) < 1e-12, "harmonic 0 magnitude");

  // Zero-copy single solve into a caller-owned buffer.
  const buf = new Float64Array(39);
  const status = plan.solveSingleInto(Float64Array.from([amp, r, c]), buf);
  check(maxAbs(buf, x) === 0, "solveSingleInto writes the same spectrum");
  check(status[0] === 1 && status[1] === 0, `solveSingleInto status ${status[0]}/${status[1]}`);
  // A purely linear circuit is solved by the first Newton step (the
  // damped step is zero because there is no nonlinear node to limit), so the
  // count dropped from C9's two iterations to one.
  check(status[4].length === 1 && status[4][0] >= 1, `iterations ${status[4]}`);
  check(status[6].length === 1 && status[6][0] === 1, "convergedMask");
  // An empty parameter list needs no buffer at all.
  const bare = new zym.ZymNonlinearNetlist(ctx);
  const a = bare.node("a");
  bare.addVsrcSine(a, 0, 0.0, 1.0, F0, 0.0, 0.0, 0.0);
  const barePlan = bare.compileHbPlan(F0, 3);
  check(barePlan.numParams === 0, "no-parameter plan");
  check(barePlan.solveSingle(new Float64Array(0)).length === barePlan.solutionLen, "no-parameter solve");
  // The analytic RC answer through the explicit oversampling option.
  const oversampled = net.compileHbPlan(F0, 6, { nSamples: 64 });
  check(oversampled.numSamples === 64, `nSamples option (${oversampled.numSamples})`);
  check(throws(() => net.compileHbPlan(F0, 6, { nSamples: 20 }), "is not a power of two") === null, "nSamples must be a power of two");
  check(throws(() => net.compileHbPlan(F0, 6, { nSamples: 8 }), "below the minimum") === null, "nSamples must cover 2H + 2");
}

// ----------------------------------------------------------------------
// Nonlinear circuit: batch, zero copy, parity
// ----------------------------------------------------------------------
section("diode clipper: zero-copy batch == allocating == cold singles, THD grows");
{
  const { plan, out } = clipper(ctx);
  const probe = out - 1;
  check(plan.linearSolver === "direct_sparse", `linearSolver ${plan.linearSolver}`);
  check(plan.numDevices === 1 && plan.numCharges === 1, "device/charge counts");
  const amplitudes = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
  const n = plan.numParams;
  const corners = new Float64Array(amplitudes.length * n);
  amplitudes.forEach((amp, i) => corners.set(corner(plan, { amp }), i * n));
  const outBuf = new Float64Array(amplitudes.length * plan.solutionLen).fill(NaN);
  const status = plan.solveBatchInto(corners, amplitudes.length, outBuf);
  check(status[0] === amplitudes.length && status[1] === 0, `batch status ${status[0]}/${status[1]}`);
  check(status[2] === 0, `fallbackCases ${status[2]}`);
  check(status[4].length === amplitudes.length, "iterations length");
  check(status[6].length === amplitudes.length && status[6].every((b) => b === 1), "convergedMask");
  check(!outBuf.some((v) => Number.isNaN(v)), "no NaN in the batch output");
  check(status[7] < 1e-9, `maxResidual ${status[7]}`);
  check(status[8] >= 2, `avgIterations ${status[8]}`);

  const batch = plan.solveBatch(corners, amplitudes.length);
  check(maxAbs(batch[0], outBuf) === 0, "solveBatch == solveBatchInto");
  check(batch[1] === amplitudes.length && batch[2] === 0, "solveBatch status");
  const thds = [];
  for (let i = 0; i < amplitudes.length; i++) {
    const single = plan.solveSingle(corners.subarray(i * n, (i + 1) * n));
    const block = outBuf.subarray(i * plan.solutionLen, (i + 1) * plan.solutionLen);
    check(maxAbs(single, block) < 1e-10, `cold single ${amplitudes[i]} V`);
    thds.push(plan.thd(single, probe));
  }
  check(thds.every((t, i) => i === 0 || t >= thds[i - 1]), `THD monotone ${thds.map((t) => t.toFixed(4))}`);
  check(thds[0] < 1e-3 && thds[thds.length - 1] > 0.2, `THD ${thds[0]} .. ${thds[thds.length - 1]}`);
  // The NumPy-free THD formula agrees with the plan's.
  const { thd } = thdAndCotangent(row(plan.solveSingle(corner(plan)), plan, probe), plan.numHarmonics);
  check(Math.abs(thd - plan.thd(plan.solveSingle(corner(plan)), probe)) < 1e-15, "THD formula");
}

// ----------------------------------------------------------------------
// Cross-validation against the transient engine
// ----------------------------------------------------------------------
section("cross-validation: HB (15 harmonics) vs the transient periodic steady state");
{
  const { plan, out } = clipper(ctx, 15);
  const probe = out - 1;
  const params = corner(plan);
  const r = row(plan.solveSingle(params), plan, probe);
  const top = r.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

  const net = new zym.ZymNonlinearNetlist(ctx);
  const outT = buildClipper(net);
  const tran = net.compileTransientPlan("bdf2", "dc");
  const periods = 16;
  const per = 2048;
  const trace = new Float64Array(periods * per + 1);
  const tranStatus = tran.solveFixedStep(params, periods / F0, periods * per, Uint32Array.from([outT - 1]), trace, "auto");
  check(tranStatus[0] === 1 && tranStatus[1] === 0, `transient status ${tranStatus[0]}/${tranStatus[1]}`);
  const last = trace.slice(trace.length - per - 1, trace.length - 1);
  check(last.length === per, `trace length ${trace.length}`);
  const mean = last.reduce((a, b) => a + b, 0) / per;
  check(Math.abs(r[0] - mean) < 1e-4 * top, `DC ${r[0]} vs ${mean}`);
  for (const h of [1, 2, 3, 4]) {
    let cH = 0;
    let sH = 0;
    for (let i = 0; i < per; i++) {
      const angle = (2 * Math.PI * h * i) / per;
      cH += last[i] * Math.cos(angle);
      sH += last[i] * Math.sin(angle);
    }
    cH *= 2 / per;
    sH *= 2 / per;
    check(Math.abs(r[2 * h - 1] - cH) < 2e-3 * top, `harmonic ${h} cosine ${r[2 * h - 1]} vs ${cH}`);
    check(Math.abs(r[2 * h] - sH) < 2e-3 * top, `harmonic ${h} sine ${r[2 * h]} vs ${sH}`);
  }
}

// ----------------------------------------------------------------------
// Exact adjoint vs finite differences
// ----------------------------------------------------------------------
section("exact adjoint: VJP and full Jacobian vs Richardson finite differences");
{
  const tolerances = { absTolI: 1e-14, absTolV: 1e-13, relTolV: 1e-12 };
  const { plan, out } = clipper(ctx, 7, { linearSolver: "direct_sparse", ...tolerances });
  const probe = out - 1;
  const base = corner(plan);
  const n = plan.numParams;
  const k = plan.spectrumLen;
  const probes = new Float64Array(k);
  const sens = new Float64Array(k * n);
  const status = plan.solveBatchSensitivitiesInto(base, Uint32Array.from([probe]), probes, sens);
  check(status[0] === 1 && status[1] === 0, "sensitivity status");
  check(maxAbs(probes, row(plan.solveSingle(base), plan, probe)) === 0, "sensitivities return the forward probes");

  const truth = fdSensitivities(plan, base, probe);
  let worst = 0;
  for (let q = 0; q < n; q++) {
    let scale = 0;
    for (let j = 0; j < k; j++) scale = Math.max(scale, Math.abs(truth[q][j]));
    check(scale > 1e-9, `parameter ${plan.paramNames()[q]} has a sensitivity`);
    for (let j = 0; j < k; j++) {
      const adj = sens[j * n + q];
      const error = Math.abs(adj - truth[q][j]) / scale;
      // Roundoff floor of a difference of two solves.
      const floor = 1e-14 / (scale * Math.abs(base[q]) * 1e-2);
      check(error < 1e-5 + floor, `${plan.paramNames()[q]} coefficient ${j}: ${adj} vs ${truth[q][j]} (${error})`);
      worst = Math.max(worst, Math.min(error, 1e-6));
    }
  }
  check(worst < 1e-5, `worst relative adjoint error ${worst}`);
  console.log(`  adjoint vs finite differences: worst relative error ${worst.toExponential(2)}`);

  // The VJP is the same Jacobian contracted with a cotangent.
  const weights = Float64Array.from({ length: k }, (_, j) => j / 3 - 2);
  const grads = new Float64Array(n);
  const vjpProbes = new Float64Array(k);
  const vjp = plan.solveBatchVjpInto(base, Uint32Array.from([probe]), weights, vjpProbes, grads);
  check(vjp[0] === 1 && vjp[1] === 0, "vjp status");
  check(maxAbs(vjpProbes, probes) === 0, "vjp probes");
  for (let q = 0; q < n; q++) {
    let want = 0;
    let scale = 0;
    for (let j = 0; j < k; j++) {
      want += weights[j] * sens[j * n + q];
      scale = Math.max(scale, Math.abs(truth[q][j]));
    }
    check(Math.abs(grads[q] - want) < 1e-9 * scale, `${plan.paramNames()[q]}: vjp ${grads[q]} want ${want}`);
  }
  const alloc = plan.solveBatchVjp(base, Uint32Array.from([probe]), weights);
  check(maxAbs(alloc[0], probes) === 0 && maxAbs(alloc[1], grads) === 0, "allocating vjp");
  const allocSens = plan.solveBatchSensitivities(base, Uint32Array.from([probe]));
  check(maxAbs(allocSens[1], sens) === 0, "allocating sensitivities");

  // Transpose GMRES reaches the same gradient, matrix-free.
  const gmres = clipper(ctx, 7, { linearSolver: "gmres", gmresTol: 1e-12, ...tolerances });
  check(gmres.plan.isMatrixFree === true && gmres.plan.linearSolver === "gmres", "gmres plan");
  const gmresGrads = new Float64Array(n);
  gmres.plan.solveBatchVjpInto(base, Uint32Array.from([gmres.out - 1]), weights, new Float64Array(k), gmresGrads);
  let top = 0;
  let gap = 0;
  for (let q = 0; q < n; q++) {
    top = Math.max(top, Math.abs(grads[q]));
    gap = Math.max(gap, Math.abs(gmresGrads[q] - grads[q]));
  }
  check(gap < 1e-8 * top, `transpose GMRES gradient gap ${gap}`);
  const gmresX = gmres.plan.solveSingle(base);
  const directX = plan.solveSingle(base);
  check(maxAbs(gmresX, directX) < 1e-9, "gmres vs direct spectrum");

  // `dTHD/dp` really is a gradient: a central finite difference agrees.
  const amp = 1.5;
  const at = corner(plan, { amp });
  const r = row(plan.solveSingle(at), plan, probe);
  const { d } = thdAndCotangent(r, plan.numHarmonics);
  const thdGrads = new Float64Array(n);
  plan.solveBatchVjpInto(at, Uint32Array.from([probe]), d, new Float64Array(k), thdGrads);
  const thdOf = (p) => thdOfRow(plan, row(plan.solveSingle(p), plan, probe), probe);
  const iAmp = plan.paramNames().indexOf("amp");
  const h = 1e-3 * at[iAmp];
  const plus = at.slice();
  const minus = at.slice();
  plus[iAmp] += h;
  minus[iAmp] -= h;
  const fd = (thdOf(plus) - thdOf(minus)) / (2 * h);
  const thdTop = thdGrads.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  check(Math.abs(fd - thdGrads[iAmp]) < 1e-6 * thdTop + 1e-4 * Math.abs(fd), `dTHD/d(amp) ${thdGrads[iAmp]} vs ${fd}`);
  check(thdGrads[iAmp] > 0, "more drive means more distortion");
}

// ----------------------------------------------------------------------
// Warm-started sweep
// ----------------------------------------------------------------------
section("RF sweep: warm-started == cold batch, never more Newton iterations");
{
  const { plan, out } = clipper(ctx);
  const probe = out - 1;
  const iAmp = plan.paramNames().indexOf("amp");
  const amplitudes = Float64Array.from({ length: 19 }, (_, i) => 0.5 + (i * 5.5) / 18);
  const base = corner(plan, { amp: 0.0 });
  const outBuf = new Float64Array(amplitudes.length * plan.solutionLen).fill(NaN);
  const status = plan.solveSweepInto(iAmp, amplitudes, base, outBuf);
  check(status[0] === amplitudes.length && status[1] === 0, "sweep status");
  check(status[4].length === amplitudes.length, "sweep iterations length");
  check(status[6].every((b) => b === 1), "sweep convergedMask");
  check(!outBuf.some((v) => Number.isNaN(v)), "sweep output");
  const n = plan.numParams;
  const corners = new Float64Array(amplitudes.length * n);
  for (let i = 0; i < amplitudes.length; i++) corners.set(corner(plan, { amp: amplitudes[i] }), i * n);
  const coldBuf = new Float64Array(outBuf.length);
  const cold = plan.solveBatchInto(corners, amplitudes.length, coldBuf);
  const sweepTop = outBuf.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  check(maxAbs(outBuf, coldBuf) < 1e-9 * sweepTop, `sweep == cold batch (${maxAbs(outBuf, coldBuf)})`);
  check(status[8] <= cold[8], `avgIterations sweep ${status[8]} vs cold ${cold[8]}`);
  const alloc = plan.solveSweep(iAmp, amplitudes, base);
  check(maxAbs(alloc[0], outBuf) === 0, "allocating sweep");
  check(alloc[0].length === amplitudes.length * plan.solutionLen, "sweep length");
  // The sweep makes a monotone distortion curve.
  let previous = 0;
  for (let i = 0; i < amplitudes.length; i++) {
    const t = plan.thd(outBuf.subarray(i * plan.solutionLen, (i + 1) * plan.solutionLen), probe);
    check(t >= previous - 1e-15, `sweep THD monotone at ${amplitudes[i].toFixed(2)} V`);
    previous = t;
  }
}

// ----------------------------------------------------------------------
// Waveform reconstruction and residual
// ----------------------------------------------------------------------
section("waveform reconstruction, sample times and residual");
{
  const { plan, out } = clipper(ctx);
  const probe = out - 1;
  const params = corner(plan);
  const x = plan.solveSingle(params);
  const r = row(x, plan, probe);
  const times = plan.sampleTimes();
  const wave = plan.reconstructWaveform(x, probe);
  check(wave.length === plan.numSamples, "waveform length");
  let worst = 0;
  for (let i = 0; i < wave.length; i++) {
    let value = r[0];
    for (let h = 1; h <= plan.numHarmonics; h++) {
      value += r[2 * h - 1] * Math.cos(2 * Math.PI * h * F0 * times[i]) + r[2 * h] * Math.sin(2 * Math.PI * h * F0 * times[i]);
    }
    worst = Math.max(worst, Math.abs(wave[i] - value));
  }
  check(worst < 1e-12, `reconstruction ${worst}`);
  const into = new Float64Array(plan.numSamples + 5).fill(NaN);
  plan.reconstructWaveformInto(x, probe, into);
  check(maxAbs(into.subarray(0, wave.length), wave) === 0, "reconstructWaveformInto");
  check(into.subarray(wave.length).every((v) => Number.isNaN(v)), "tail untouched");
  // The reconstructed source waveform is the sine itself (`vin` is unknown 0).
  const source = plan.reconstructWaveform(x, 0);
  let sourceWorst = 0;
  for (let i = 0; i < source.length; i++) {
    sourceWorst = Math.max(sourceWorst, Math.abs(source[i] - (CLIPPER.voff + CLIPPER.amp * Math.sin(2 * Math.PI * F0 * times[i]))));
  }
  check(sourceWorst < 1e-9, `source waveform ${sourceWorst}`);
  const residual = new Float64Array(plan.solutionLen);
  plan.residualInto(x, params, residual);
  const norm = plan.residualInfNorm(x, params);
  const residualTop = residual.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  check(Math.abs(norm - residualTop) < 1e-20 + 1e-6 * residualTop, `residualInfNorm ${norm} vs ${residualTop}`);
  check(norm < 1e-11, `converged residual ${norm}`);
  const bad = Float64Array.from(x, (v, i) => v + 1e-3 * Math.cos(i));
  check(plan.residualInfNorm(bad, params) > 1e-6, "perturbed residual");
  check(Math.abs(plan.thd(Float64Array.from(x, (v) => 2 * v), probe) - plan.thd(x, probe)) < 1e-15, "THD scale invariant");
  check(Number.isNaN(plan.thd(new Float64Array(plan.solutionLen), probe)), "THD without fundamental");
}

// ----------------------------------------------------------------------
// SPICE `.hb` decks
// ----------------------------------------------------------------------
section("SPICE `.hb` deck: directive, live SINE parameters, static parity");
const SPICE_CLIPPER = `* D1N4148 clipper at 1 MHz with a live sine amplitude / offset
.param amp=2 voff=0.05
Vin in 0 SIN({voff} {amp} 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO=4p VJ=0.7 M=0.333 TT=5n)
.hb 1meg 7
.end
`;
{
  const circuit = zym.parseSpice(SPICE_CLIPPER, ["amp", "voff"]);
  const analyses = circuit.analyses();
  check(analyses.length === 1 && analyses[0][0] === "hb" && analyses[0][1] === F0 && analyses[0][2] === 7, `analyses ${JSON.stringify(analyses)}`);
  check(circuit.paramDefault("amp") === 2.0, "paramDefault");
  const plan = circuit.compileHbPlan();
  check(plan.fundamental === F0 && plan.numHarmonics === 7, "directive f0 / nharm");
  check(plan.paramNames().join(",") === "amp,voff", `paramNames ${plan.paramNames()}`);
  const probe = circuit.nodeId("out") - 1;
  const x = plan.solveSingle(Float64Array.from([2.0, 0.05]));
  const thd = plan.thd(x, probe);
  check(thd > 0.1 && thd < 0.3, `deck THD ${thd}`);
  // The netlist is still there afterwards (unlike `.netlist`, which moves it).
  const overridden = circuit.compileHbPlan(2.0e6, 3, { linearSolver: "gmres" });
  check(overridden.fundamental === 2.0e6 && overridden.numHarmonics === 3, "override f0 / nharm");
  check(overridden.linearSolver === "gmres", "override solver");
  check(ok(() => circuit.compileHbPlan(1e6, undefined)) === null, "nharm defaults to the directive");
  check(ok(() => circuit.compileHbPlan(undefined, 9)) === null, "f0 defaults to the directive");
  check(circuit.compileHbPlan(2e6, undefined).fundamental === 2e6, "explicit f0 with the directive's nharm");
  check(circuit.compileHbPlan(undefined, 9).numHarmonics === 9, "explicit nharm with the directive's f0");

  // The hand-built twin gives the same spectrum.
  const net = new zym.ZymNonlinearNetlist(ctx);
  const vin = net.node("vin");
  const out = net.node("out");
  net.addParam("amp");
  net.addParam("voff");
  net.addVsrcSineExpr(vin, 0, "voff", "amp", F0);
  net.addResistor(vin, out, 100.0);
  net.addDiodeWithCap(out, 0, 2.52e-9, 1.752 * 0.025_864_917_007_157_463, 4.0e-12, 0.7, 0.333, 0.5, 5.0e-9);
  const twin = net.compileHbPlan(F0, 7);
  check(maxAbs(plan.solveSingle(Float64Array.from([2.0, 0.05])), twin.solveSingle(Float64Array.from([2.0, 0.05]))) < 1e-11, "deck == hand-built");
  // `ZymExpr` and numbers are accepted where a parameter name is.
  const mixed = new zym.ZymNonlinearNetlist(ctx);
  const mVin = mixed.node("vin");
  const mOut = mixed.node("out");
  const ampExpr = ctx.parse("2 * amp");
  mixed.addVsrcSineExpr(mVin, 0, 0.05, ampExpr, F0);
  mixed.addResistor(mVin, mOut, 100.0);
  mixed.addCapacitor(mOut, 0, 1.0e-12);
  const mixedPlan = mixed.compileHbPlan(F0, 3);
  check(mixedPlan.numParams === 1, `expression amplitude params ${mixedPlan.paramNames()}`);
  const mixedX = mixedPlan.solveSingle(Float64Array.from([1.0]));
  check(Math.abs(row(mixedX, mixedPlan, mVin - 1)[2] - 2.0) < 1e-12, "expression amplitude value");

  // The live amplitude stays differentiable through the deck.
  const grads = new Float64Array(2);
  const cotangent = new Float64Array(plan.spectrumLen);
  cotangent[3] = 1.0; // d(c_2) / dp
  const vjp = plan.solveBatchVjpInto(Float64Array.from([2.0, 0.05]), Uint32Array.from([probe]), cotangent, new Float64Array(plan.spectrumLen), grads);
  check(vjp[0] === 1 && vjp[1] === 0, "deck vjp status");
  const c2 = (amp) => row(plan.solveSingle(Float64Array.from([amp, 0.05])), plan, probe)[3];
  const fd = (c2(2.02) - c2(1.98)) / 0.04;
  check(Math.abs(grads[0] - fd) < 1e-4 * Math.abs(fd), `deck d(c_2)/d(amp) ${grads[0]} vs ${fd}`);

  // A static deck keeps the host-evaluated SINE with the same solution.
  const staticDeck = SPICE_CLIPPER.replace("{voff} {amp}", "0.05 2").replace(".param amp=2 voff=0.05\n", "");
  const staticPlan = zym.parseSpice(staticDeck).compileHbPlan();
  check(staticPlan.numParams === 0, "static deck parameters");
  check(maxAbs(staticPlan.solveSingle(new Float64Array(0)), x) < 1e-11, "static deck == live deck");

  // A deck without `.hb` needs explicit f0 / nharm, and the directive
  // parser reports malformed lines.
  const noDirective = zym.parseSpice("* no directive\nV1 in 0 1\n.op\n.end\n");
  check(throws(() => noDirective.compileHbPlan(), "needs f0 and harmonics") === null, "compileHbPlan needs a directive");
  check(ok(() => noDirective.compileHbPlan(1e6, 7)) === null, "explicit f0 / nharm work without a directive");
  check(throws(() => zym.parseSpice("* bad\nV1 in 0 1\n.hb 1meg\n.end\n"), ".hb needs") === null, ".hb needs nharm");
  check(throws(() => zym.parseSpice("* bad\nV1 in 0 1\n.hb 0 7\n.end\n"), "finite and positive") === null, ".hb f0 must be positive");
  check(throws(() => zym.parseSpice("* bad\nV1 in 0 1\n.hb 1meg 0\n.end\n"), "at least 1") === null, ".hb nharm must be >= 1");
  check(throws(() => zym.parseSpice("* bad\nV1 in 0 SIN(0 {amp} 1meg 1n)\nR1 in 0 1k\n", ["amp"]), "t_delay") === null, "delayed live SINE");
  const moved = zym.parseSpice(SPICE_CLIPPER, ["amp", "voff"]);
  moved.netlist;
  check(throws(() => moved.compileHbPlan(1e6, 7), "already been taken") === null, "netlist taken");
}

// ----------------------------------------------------------------------
// Options and shape errors
// ----------------------------------------------------------------------
section("options and shape errors are reported, never panic");
{
  const empty = new zym.ZymNonlinearNetlist(ctx);
  check(throws(() => empty.compileHbPlan(0.0, 7), "finite and positive") === null, "f0 must be positive");
  check(throws(() => empty.compileHbPlan(F0, 0), "at least 1") === null, "harmonics must be >= 1");
  check(throws(() => empty.compileHbPlan(F0, 7, { linearSolver: "cholesky" }), "linearSolver must be") === null, "unknown solver");
  check(throws(() => empty.compileHbPlan(F0, 7, { mode: "sse" }), "mode must be") === null, "unknown mode");
  check(throws(() => empty.compileHbPlan(F0, 7, { maxIters: 2.5 }), "non-negative integer") === null, "fractional maxIters");
  check(throws(() => empty.compileHbPlan(F0, 7, { gmresTol: "tight" }), "must be a number") === null, "string gmresTol");
  check(throws(() => empty.compileHbPlan(F0, 7, { dcWarmStart: "yes" }), "must be a boolean") === null, "string dcWarmStart");
  check(throws(() => empty.compileHbPlan(F0, 7), "no unknowns or no excitation") === null, "empty netlist");
  const gmresPlan = clipper(ctx, 7, { linearSolver: "gmres", mode: "off", maxIters: 20, gmresMaxIters: 40 }).plan;
  check(gmresPlan.linearSolver === "gmres" && gmresPlan.isMatrixFree === true, "gmres options");
  check(gmresPlan.lanes === 1, `scalar mode lanes ${gmresPlan.lanes}`);
  const scalar = clipper(ctx, 7, { mode: "off" }).plan;
  check(scalar.lanes === 1 && scalar.linearSolver === "direct_sparse", "scalar direct plan");
  // The x86 lockstep kernels do not exist on wasm32: every mode runs the
  // scalar kernel, so the explicit names must not change the answer.
  const scalarX = scalar.solveSingle(corner(scalar));
  for (const mode of ["avx2", "avx512"]) {
    const other = clipper(ctx, 7, { mode }).plan;
    check(other.lanes === 1, `${mode} runs the scalar kernel on wasm (${other.lanes} lanes)`);
    check(maxAbs(other.solveSingle(corner(other)), scalarX) === 0, `${mode} == scalar spectrum`);
  }

  const { plan, out } = clipper(ctx);
  const probe = out - 1;
  const n = plan.numParams;
  const k = plan.spectrumLen;
  const base = corner(plan);
  const solution = new Float64Array(plan.solutionLen);
  const cotangent = new Float64Array(k);
  check(throws(() => plan.solveBatchInto(new Float64Array(n + 1), 1, solution), "expected 10 parameter values, got 11") === null, "corner length");
  check(throws(() => plan.solveBatchInto(base, 1, new Float64Array(3)), "output buffer needs") === null, "output length");
  check(throws(() => plan.solveSingleInto(base, new Float64Array(3)), "output buffer needs") === null, "single output length");
  check(throws(() => plan.solveBatchVjpInto(new Float64Array(n + 1), Uint32Array.from([probe]), cotangent, new Float64Array(k), new Float64Array(n)), "whole number of 10-value corner rows") === null, "vjp corner length");
  check(throws(() => plan.solveBatchVjpInto(base, Uint32Array.from([probe]), new Float64Array(k - 1), new Float64Array(k), new Float64Array(n)), "dLoss needs") === null, "cotangent length");
  check(throws(() => plan.solveBatchVjpInto(base, Uint32Array.from([probe]), cotangent, new Float64Array(k - 1), new Float64Array(n)), "output buffer needs") === null, "vjp probe output length");
  check(throws(() => plan.solveBatchVjpInto(base, Uint32Array.from([probe]), cotangent, new Float64Array(k), new Float64Array(n - 1)), "output buffer needs") === null, "vjp gradient output length");
  check(throws(() => plan.solveBatchSensitivitiesInto(base, Uint32Array.from([probe]), new Float64Array(k), new Float64Array(k * n - 1)), "output buffer needs") === null, "sensitivity output length");
  check(throws(() => plan.harmonicMagPhase(solution, 99, 1), "probe 99 is outside") === null, "probe range");
  check(throws(() => plan.harmonicMagPhase(solution, probe, 8), "harmonic 8 exceeds") === null, "harmonic range");
  check(throws(() => plan.thd(new Float64Array(3), probe), "spectrum needs") === null, "thd spectrum length");
  check(throws(() => plan.reconstructWaveformInto(solution, probe, new Float64Array(3)), "output buffer needs") === null, "waveform output length");
  check(throws(() => plan.sampleTimesInto(new Float64Array(3)), "output buffer needs") === null, "sample times output length");
  check(throws(() => plan.residualInto(new Float64Array(3), base, solution), "spectrum buffer is too short") === null, "residual spectrum length");
  check(throws(() => plan.residualInto(solution, new Float64Array(3), new Float64Array(plan.solutionLen)), "expected 10 parameter values, got 3") === null, "residual parameter length");
  check(throws(() => plan.residualInto(solution, base, new Float64Array(3)), "output buffer needs") === null, "residual output length");
  check(throws(() => plan.solveSweepInto(99, Float64Array.from([1.0]), base, solution), "sweep parameter 99 out of range") === null, "sweep parameter range");
  check(throws(() => plan.solveSweepInto(0, Float64Array.from([1.0]), base.subarray(0, n - 1), solution), "expected 10 base parameters, got 9") === null, "sweep base length");
  // Disjoint views of one array are fine (the bindings copy into wasm memory).
  const shared = new Float64Array(n + plan.solutionLen);
  shared.set(base, 0);
  plan.solveBatchInto(shared.subarray(0, n), 1, shared.subarray(n));
  check(maxAbs(shared.subarray(n), plan.solveSingle(base)) < 1e-12, "disjoint views of one buffer");
}

console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  process.exit(1);
}
