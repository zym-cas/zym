//! Canonical Wasm API parity: pure `camelCase`, 1:1 `Zym` + Rust class names,
//! and the symbolic / parametric / batch-compile entry points.
//!
//! ```bash
//! ZYM_PKG=crates/zym-wasm/pkg node crates/zym-wasm/tests/api_parity.mjs
//! ZYM_PKG=crates/zym-wasm/pkg-lite node crates/zym-wasm/tests/api_parity.mjs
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

const ctx = new zym.ZymContext();
const im = new zym.ZymIntMatrix([
  [3, 1],
  [1, 2],
]);

// Canonical camelCase exports.
check(im.getText(0, 0) === "3", "getText(0,0)");
check(im.detText() === "5", `detText (${im.detText()})`);
const hnf = im.hnfParts();
check(hnf.length === 2 && hnf[0] instanceof zym.ZymIntMatrix, "hnfParts");
const snf = im.snfParts();
check(snf.length === 3, "snfParts");
const lll = im.lllParts();
check(lll.length === 2, "lllParts");

// The snake_case shims are gone for good.
for (const legacy of ["get_text", "det_text", "hnf_parts", "snf_parts", "lll_parts"]) {
  check(typeof im[legacy] === "undefined", `legacy ${legacy} removed`);
}

// Class names are `Zym` + the Rust canonical name, exactly.
check(typeof zym.ZymCompiledProgram === "function", "ZymCompiledProgram");
check(typeof zym.ZymSparseAcPlan === "function", "ZymSparseAcPlan");
check(typeof zym.ZymNonlinearDcPlan === "function", "ZymNonlinearDcPlan");
check(typeof zym.ZymNonlinearTransientPlan === "function", "ZymNonlinearTransientPlan");
check(typeof zym.ZymHarmonicBalancePlan === "function", "ZymHarmonicBalancePlan");
// Batch C9 mandates the `ZymHbPlan` class name; `ZymHarmonicBalancePlan` is the
// same class under the `Zym` + Rust-canonical-name spelling. Both are real
// classes with the same generated API, and `compileHbPlan` returns `ZymHbPlan`
// exactly as the Batch C9 specification states.
check(typeof zym.ZymHbPlan === "function", "ZymHbPlan");
{
  const net = new zym.ZymNonlinearNetlist(ctx);
  const vin = net.node("vin");
  const out = net.node("out");
  net.addVsrcSineExpr(vin, 0, "voff", "amp", 1e6);
  net.addResistor(vin, out, 1e3);
  net.addCapacitor(out, 0, 1e-12);
  const plan = net.compileHbPlan(1e6, 3, { linearSolver: "direct_sparse" });
  check(plan instanceof zym.ZymHbPlan, "compileHbPlan returns ZymHbPlan");
  const canonical = net.compileHarmonicBalancePlan(1e6, 3, {
    linearSolver: "direct_sparse",
  });
  check(
    canonical instanceof zym.ZymHarmonicBalancePlan,
    "compileHarmonicBalancePlan returns ZymHarmonicBalancePlan",
  );
  const probe = out - 1;
  for (const [name, object] of [
    ["ZymHbPlan", plan],
    ["ZymHarmonicBalancePlan", canonical],
  ]) {
    for (const method of [
      "solveSingle",
      "solveBatch",
      "solveBatchVjp",
      "reconstructWaveform",
      "thd",
    ]) {
      check(typeof object[method] === "function", `${name}.${method}`);
    }
    const x = object.solveSingle(Float64Array.from([0.0, 1.0]));
    check(x.length === object.solutionLen, `${name}.solutionLen`);
    check(Boolean(object.reconstructWaveform(x, probe).length), `${name}.reconstructWaveform`);
    check(Number.isFinite(object.thd(x, probe)), `${name}.thd`);
    const grads = new Float64Array(object.numParams);
    const dLoss = new Float64Array(object.spectrumLen);
    dLoss[1] = 1.0;
    object.solveBatchVjpInto(
      Float64Array.from([0.0, 1.0]),
      Uint32Array.from([probe]),
      dLoss,
      new Float64Array(object.spectrumLen),
      grads,
    );
    check(grads.every(Number.isFinite), `${name}.solveBatchVjpInto`);
    check(typeof object.solveSweep === "function", `${name}.solveSweep`);
    check(typeof object.sampleTimes === "function", `${name}.sampleTimes`);
    for (const legacy of ["compileHBPlan", "solveBatchVJPInto", "ZymHbplan"]) {
      check(
        typeof zym[legacy] === "undefined" && typeof object[legacy] === "undefined",
        `legacy ${legacy} absent`,
      );
    }
  }
  // The two names describe the same circuit: identical spectra.
  const a = plan.solveSingle(Float64Array.from([0.0, 1.0]));
  const b = canonical.solveSingle(Float64Array.from([0.0, 1.0]));
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  check(worst === 0, `ZymHbPlan == ZymHarmonicBalancePlan (${worst})`);
}

// `Expr::parallel` / `Expr.parallel` / `parallel` all agree.
const r1 = ctx.symbol("r1");
const r2 = ctx.symbol("r2");
const combined = r1.parallel(r2);
const freeParallel = zym.parallel([r1, r2]);
check(combined.equals(freeParallel), "ZymExpr.parallel matches zym.parallel");
const prog = zym.compile([combined], [r1, r2], []);
const par = prog.evalReal(new Float64Array([2, 3]), 1);
check(Math.abs(par[0] - 1.2) < 1e-12, `parallel(2,3) = 1.2 (${par[0]})`);
check(typeof r1.parallelWith === "undefined", "parallelWith removed");

// Netlist parity additions: sense an existing voltage-source branch.
const net = new zym.ZymNetlist(ctx);
const a = net.node("a");
const b = net.node("b");
const source = net.addVsrc(a, 0, ctx.integer(1));
const cccs = net.addCccs(b, 0, source, ctx.integer(2));
const ccvs = net.addCcvs(b, 0, source, ctx.integer(3));
check(Number.isInteger(cccs) && cccs > source, "addCccs");
check(Number.isInteger(ccvs) && ccvs > cccs, "addCcvs");

// `ZymNetlist.solveSymbolic` returns every MNA unknown.
const s = ctx.symbol("s");
const rnet = new zym.ZymNetlist(ctx);
const vin = rnet.node("vin");
const out = rnet.node("out");
rnet.addVsrc(vin, 0, ctx.integer(1));
rnet.addResistor(vin, out, ctx.integer(1000));
rnet.addCapacitor(out, 0, ctx.parse("1e-9"));
const unknowns = rnet.solveSymbolic(s);
check(Array.isArray(unknowns) && unknowns.length === rnet.numUnknowns, "solveSymbolic length");
const branchMode = rnet.solveSymbolic(s, "branch");
check(branchMode.length >= unknowns.length, "solveSymbolic branch mode");

// `ZymContext.solveParametric` returns one `[var, value]` list per branch.
const x = ctx.symbol("x");
const y = ctx.symbol("y");
const parametric = ctx.solveParametric([ctx.parse("x - 1"), ctx.parse("y - x - 2")], [x, y]);
check(Array.isArray(parametric) && parametric.length >= 1, "solveParametric branches");
check(parametric[0].length === 2, "solveParametric assignments");

// `ZymContext.compileBatch` shares one skeleton cache across outputs.
const f = ctx.parse("x^2 + 1");
const g = ctx.parse("x^3 - 1");
const programs = ctx.compileBatch([f, g], [x], []);
check(programs.length === 2, "compileBatch length");
check(programs[0] instanceof zym.ZymCompiledProgram, "compileBatch class");
const vals = programs[0].evalReal(new Float64Array([3]), 1);
check(Math.abs(vals[0] - 10) < 1e-12, `compileBatch evalReal (${vals[0]})`);

if (failures > 0) {
  console.error(`\n${failures}/${checks} checks failed`);
  process.exit(1);
}
console.log(`api_parity: ${checks}/${checks} checks passed`);
