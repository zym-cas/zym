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

// ---------------------------------------------------------------------------
// Batch W1: Relations, inequalities, 3-valued assumptions, diagnostics, parity
// ---------------------------------------------------------------------------
{
  const wctx = new zym.ZymContext();
  const [wx, wy] = wctx.symbols("x y");
  const rEq = wctx.eq(wx, 2);
  const rNe = wx.ne(wctx.integer(2));
  const rLt = wx.pow(wctx.integer(2)).lt(wctx.integer(4));
  const rLe = wctx.le(wx, 2);
  const rGt = zym.gt(wx, wctx.integer(1));
  const rGe = wx.pow(wctx.integer(2)).ge(wctx.integer(4));
  for (const [rel, op] of [
    [rEq, "eq"],
    [rNe, "ne"],
    [rLt, "lt"],
    [rLe, "le"],
    [rGt, "gt"],
    [rGe, "ge"],
  ]) {
    check(rel.isRelation() === true, `isRelation ${op}`);
    check(rel.relOp() === op, `relOp ${op}`);
  }
  check(wx.isRelation() === false && wx.relOp() === undefined, "non-relation relOp is undefined");
  {
    let threwLhs = false;
    try { wx.lhs(); } catch { threwLhs = true; }
    let threwIneq = false;
    try { wx.solveInequality(wx); } catch { threwIneq = true; }
    check(threwLhs && threwIneq, "non-relation lhs/solveInequality throws");
  }
  check(rEq.lhs().equals(wx) && rEq.rhs().equals(wctx.integer(2)), "lhs/rhs");
  check(wx.toString() === "x" && wy.toString() === "y", "operand handles preserved");

  // Inequality solving: x^2 < 4, (x - 1)/(x + 2) >= 0, solve() on Relation.
  const solLt = wctx.solveInequality(rLt, "x");
  check(solLt.opKind() === "Set" && solLt.toString().includes("-2") && solLt.toString().includes("2"), "x^2 < 4");
  check(solLt.toLatex().length > 0, "inequality toLatex");
  const solRat = zym.solveInequality(wctx.parse("(x - 1)/(x + 2) >= 0"), "x");
  check(solRat.toString().includes("-2") && solRat.toString().includes("1"), "(x-1)/(x+2) >= 0");
  const solEq = wctx.solve(wctx.parse("x^2 = 4"), "x").map(String).sort();
  check(JSON.stringify(solEq) === JSON.stringify(["-2", "2"]), "solve(x^2 = 4, 'x')");
  const solViaSolve = zym.solve(rLt, "x");
  check(solViaSolve.length === 1 && solViaSolve[0].equals(solLt), "solve(rel, 'x')");

  // All 13 predicates + 3-valued ask (true / false / undefined) + unassume + refine.
  const preds = [
    "real", "complex", "integer", "rational", "positive", "nonnegative",
    "negative", "nonpositive", "nonzero", "finite", "even", "odd", "zero",
  ];
  for (const p of preds) {
    wctx.clearAssumptions();
    check(wctx.ask(wx, p) === undefined, `ask unassumed ${p} is undefined`);
    wctx.assume(wx, p);
    check(wctx.ask(wx, p) === true, `ask ${p} is true`);
    const listed = wctx.listAssumptions();
    check(Array.isArray(listed.x) && listed.x.includes(p), `listAssumptions ${p}`);
    wctx.unassume("x", p);
    check(wctx.ask(wx, p) === undefined, `unassume ${p}`);
  }
  wctx.assume("x", "positive");
  check(wx.ask("negative") === false, "ask negative under positive is false");
  check(wx.ask("integer") === undefined, "ask integer under positive is undefined");
  {
    let threwContra = false;
    try { wctx.assume("x", "negative"); } catch { threwContra = true; }
    check(threwContra && wx.ask("positive") === true, "contradictory assumption throws without mutating");
  }
  const sqrtX2 = wctx.parse("sqrt(x^2)");
  check(wctx.refine(sqrtX2).toString() === "x", "refine(sqrt(x^2)) under x > 0");
  check(wctx.simplifyWithAssumptions(sqrtX2).toString() === "x", "simplifyWithAssumptions");
  wctx.unassume("x");
  wctx.assume("x", "negative");
  check(sqrtX2.refine().toString() === "-x", "refine(sqrt(x^2)) under x < 0");
  wctx.clearAssumptions();

  // parse / fromLatex relations + parseChecked / fromLatexChecked UTF-16 spans.
  const texRel = wctx.fromLatex("x \\le y");
  check(texRel.isRelation() && texRel.relOp() === "le", "fromLatex \\le");
  const okChecked = wctx.parseChecked("x + 1");
  check(okChecked.ok === true && okChecked.expr.equals(wctx.parse("x + 1")) && okChecked.error === undefined, "parseChecked ok");
  for (const bad of ["α + )", "𝑥 + )"]) {
    const res = wctx.parseChecked(bad);
    check(res.ok === false && res.expr === undefined && res.error !== undefined, `parseChecked err (${bad})`);
    check(bad.slice(res.error.start, res.error.end) === ")", `UTF-16 slice (${bad})`);
  }
  const texErr = zym.fromLatexChecked("\\frac{1}{");
  check(texErr.ok === false && texErr.error.message.length > 0, "fromLatexChecked err");

  // Structured constructors + introspection.
  const fxy = wctx.func("f", [wx, wy]);
  check(fxy.toString() === "f(x, y)" && fxy.opKind() === "Fun" && fxy.name() === "f", "func custom");
  check(fxy.args().length === 2 && fxy.freeSymbolNames().join(",") === "x,y", "args/freeSymbolNames");
  const pw = wctx.piecewise([[wx, wx.gt(wctx.integer(0))], [wctx.integer(1), true]]);
  check(pw.opKind() === "Piecewise" && pw.args().length === 4, "piecewise");
  check(wctx.constExpr("pi").opKind() === "Const" && wctx.constExpr("-oo").name() === "-oo", "constExpr");
  check(wctx.integer(0).isZero() === true && wx.nodeCount() === 1 && fxy.countOps() >= 1, "isZero/nodeCount/countOps");

  // ZymMatrix parity.
  const matA = new zym.ZymMatrix([[wx, 0], [0, wy]]);
  const matB = new zym.ZymMatrix([[wctx.integer(1), 2], [2, 4]]);
  const matDefault = new zym.ZymMatrix([[1, 2], [2, 4]]);
  {
    let threwDiffCtx = false;
    try { matA.rowJoin(matDefault); } catch { threwDiffCtx = true; }
    check(threwDiffCtx, "matrix cross-context rowJoin throws");
  }
  check(matB.rank() === 1 && matB.nullspace().length === 1, "matrix rank/nullspace");
  check(matA.transpose().equals(matA) && matA.trace().equals(wx.add(wy)), "matrix transpose/trace");
  check(matA.sub(matA).isZeroMatrix === true && matA.add(matA).get(0, 0).simplify().equals(wx.mul(wctx.integer(2))), "matrix add/sub");
  check(matA.mul(matA).get(1, 1).equals(wy.pow(wctx.integer(2))), "matrix mul");
  check(matA.scale(wctx.integer(3)).get(0, 0).equals(wx.mul(wctx.integer(3))), "matrix scale");
  check(matA.neg().get(0, 0).equals(wx.neg()), "matrix neg");
  check(matA.rowJoin(matB).shape[1] === 4 && matA.colJoin(matB).shape[0] === 4, "matrix rowJoin/colJoin");
  check(matA.freeSymbols().map(String).join(",") === "x,y", "matrix freeSymbols");

  // Circuit parity: solveSemiSymbolic + solveOmega.
  const snet = new zym.ZymNetlist(wctx);
  const svin = snet.node("vin");
  const sout = snet.node("out");
  snet.addVsrc(svin, 0, 1);
  snet.addResistor(svin, sout, 1000);
  snet.addCapacitor(sout, 0, 1e-6);
  const semi = snet.solveSemiSymbolic(sout, 0);
  check(Array.isArray(semi.numer) && Array.isArray(semi.denom) && typeof semi.report.primesUsed === "number", "solveSemiSymbolic");
  const acPlan = snet.compileAcPlan(sout, 0);
  const pt = acPlan.solveOmega(1e6);
  check(pt.length === 2 && Number.isFinite(pt[0]) && Number.isFinite(pt[1]), "solveOmega");

  // DAE parity (when dae feature is active).
  if (typeof zym.ZymDaeBuilder === "function") {
    const db = new zym.ZymDaeBuilder(wctx);
    const v = wctx.symbol("v");
    const r = wctx.symbol("R");
    const iv = db.addState(v, "differential");
    db.addParam(r);
    check(db.nStates === 1 && db.nParams === 1 && db.nRows === 1 && db.nControls === 0, "ZymDaeBuilder getters");
    db.addLinearM(iv, iv, 1.0);
    db.addResidual(iv, v.div(r));
    const dm = db.compile();
    check(typeof dm.instanceCount === "number" && dm.compileTimeSecs >= 0, "ZymDaeModel getters");
    const gp = new Float64Array(1);
    dm.freqVjp(new Float64Array([100]), new Float64Array([1e3]), new Float64Array([1, 0]), gp);
    check(Number.isFinite(gp[0]), "ZymDaeModel freqVjp");
  }
}

if (failures > 0) {
  console.error(`\n${failures}/${checks} checks failed`);
  process.exit(1);
}
console.log(`api_parity: ${checks}/${checks} checks passed`);
