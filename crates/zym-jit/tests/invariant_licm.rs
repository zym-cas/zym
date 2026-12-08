//! Regression tests for the Wasm micro-JIT LICM × physical-slot-reuse bug.
//!
//! [`zym_jit::FlatProgram`] reuses physical slots by sequential liveness, so
//! one slot can hold several loop-invariant values in a single programme. The
//! Wasm emitter used to hoist invariants into one local *per slot*, so a later
//! invariant overwrote an earlier one in the pre-loop prelude:
//! `1 + a*sin(b*x)` evaluated as `1 + a*sin(a*x)` (`-0.51360` instead of
//! `0.44117`), `1 + x*R*C` as `1 + x*1` (`3` instead of `1.002`). Hoisted
//! definitions are now keyed by an SSA invariant id, one local each.
//!
//! This file pins the analysis itself:
//!
//! * `analyze_invariants` gives every hoisted instruction a unique id and
//!   resolves every source — including the `FmaAcc` accumulator and fully
//!   invariant outputs — to the *defining* id, never to a later slot owner;
//! * a plan-driven reference evaluation performs exactly the prelude/loop split
//!   the Wasm emitter emits, and must agree with `interp`;
//! * the native backends (`interp`, `simd_eval`, AVX2/AVX-512 micro-JIT) agree
//!   on every exact repro case from the downstream audit.
//!
//! Numeric parity of the emitted Wasm bytes themselves is covered by
//! `crates/zym-wasm/tests/invariant_licm.mjs`, which instantiates and runs the
//! real kernels from all four bundles.

use zym_core::{Arena, ExprId, FunKind, RegionKind, SymbolId};
use zym_jit::simd_eval::{eval_multi_complex_aos_into, eval_multi_complex_soa_real_params_into};
use zym_jit::wasm_codegen::{
    analyze_invariants, emit_wasm_module, InvariantPlan, WasmEmitConfig, WasmKernelMode,
};
use zym_jit::{
    eval_complex_with_params, eval_multi_real_ptrs_into, Complex64, FlatProgram, Instr8, Opcode,
};

const B: RegionKind = RegionKind::Base;

// ----------------------------------------------------------------------
// Expression builders
// ----------------------------------------------------------------------

fn sym(arena: &Arena, name: &str) -> (SymbolId, ExprId) {
    let s = arena.symbol(name);
    (s, arena.intern_sym(B, s))
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(B, v)
}

fn add(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.add(B, xs)
}

fn mul(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.mul(B, xs)
}

fn sub(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    arena.sub(B, a, b)
}

fn neg(arena: &Arena, x: ExprId) -> ExprId {
    arena.neg(B, x)
}

/// `1/x` (lowers to `Recip`).
fn recip(arena: &Arena, x: ExprId) -> ExprId {
    arena.pow(B, x, int(arena, -1))
}

fn fun(arena: &Arena, kind: FunKind, x: ExprId) -> ExprId {
    arena.fun(B, kind, &[x])
}

// ----------------------------------------------------------------------
// The six audit repro cases
// ----------------------------------------------------------------------

/// `1 + a*sin(b*x)`: the literal `1` reuses `a`'s physical slot.
fn case_one_plus_a_sin_bx(arena: &Arena) -> FlatProgram {
    let (x_sym, _) = sym(arena, "x");
    let (a_sym, _) = sym(arena, "a");
    let (b_sym, b) = sym(arena, "b");
    let x = arena.intern_sym(B, x_sym);
    let a = arena.intern_sym(B, a_sym);
    let expr = add(
        arena,
        &[
            int(arena, 1),
            mul(arena, &[a, fun(arena, FunKind::Sin, mul(arena, &[b, x]))]),
        ],
    );
    zym_jit::compile_multi(arena, &[expr], &[x_sym], &[a_sym, b_sym]).expect("compile")
}

/// `1 + x*R*C`: the literal `1` reuses `R*C`'s physical slot.
fn case_one_plus_x_rc(arena: &Arena) -> FlatProgram {
    let (x_sym, x) = sym(arena, "x");
    let (r_sym, r) = sym(arena, "R");
    let (c_sym, c) = sym(arena, "C");
    let expr = add(arena, &[int(arena, 1), mul(arena, &[x, r, c])]);
    zym_jit::compile_multi(arena, &[expr], &[x_sym], &[r_sym, c_sym]).expect("compile")
}

/// `1 / (1 + s*R*C)`: the literal `1` reuses the invariant denominator's slot.
fn case_rc_divider(arena: &Arena) -> FlatProgram {
    let (s_sym, s) = sym(arena, "s");
    let (r_sym, r) = sym(arena, "R");
    let (c_sym, c) = sym(arena, "C");
    let den = add(arena, &[int(arena, 1), mul(arena, &[s, r, c])]);
    let expr = recip(arena, den);
    zym_jit::compile_multi(arena, &[expr], &[s_sym], &[r_sym, c_sym]).expect("compile")
}

/// `a*sin(w*x)`: `w` reused `a`'s slot, so the kernel ran `a*sin(a*x)`.
fn case_a_sin_wx(arena: &Arena) -> FlatProgram {
    let (x_sym, x) = sym(arena, "x");
    let (a_sym, a) = sym(arena, "a");
    let (w_sym, w) = sym(arena, "w");
    let expr = mul(arena, &[a, fun(arena, FunKind::Sin, mul(arena, &[w, x]))]);
    zym_jit::compile_multi(arena, &[expr], &[x_sym], &[a_sym, w_sym]).expect("compile")
}

/// `a*exp(-b*x)*w*cos(w*x) - a*b*exp(-b*x)*sin(w*x)` (damped-sine derivative).
fn case_damped_sine_derivative(arena: &Arena) -> FlatProgram {
    let (x_sym, x) = sym(arena, "x");
    let (a_sym, a) = sym(arena, "a");
    let (b_sym, b) = sym(arena, "b");
    let (w_sym, w) = sym(arena, "w");
    let decay = fun(arena, FunKind::Exp, neg(arena, mul(arena, &[b, x])));
    let df = sub(
        arena,
        mul(
            arena,
            &[a, decay, w, fun(arena, FunKind::Cos, mul(arena, &[w, x]))],
        ),
        mul(
            arena,
            &[a, b, decay, fun(arena, FunKind::Sin, mul(arena, &[w, x]))],
        ),
    );
    zym_jit::compile_multi(arena, &[df], &[x_sym], &[a_sym, b_sym, w_sym]).expect("compile")
}

/// A fully invariant output (`a*b + c`) plus a chained FMA sum that starts from
/// an invariant constant: `1 + x*R + x*C + x*R*C`.
fn case_invariant_chain(arena: &Arena) -> FlatProgram {
    let (x_sym, x) = sym(arena, "x");
    let (r_sym, r) = sym(arena, "R");
    let (c_sym, c) = sym(arena, "C");
    let inv_out = add(arena, &[mul(arena, &[r, c]), c]);
    let chain = add(
        arena,
        &[
            int(arena, 1),
            mul(arena, &[x, r]),
            mul(arena, &[x, c]),
            mul(arena, &[x, r, c]),
        ],
    );
    zym_jit::compile_multi(arena, &[inv_out, chain], &[x_sym], &[r_sym, c_sym]).expect("compile")
}

// ----------------------------------------------------------------------
// Plan assertions
// ----------------------------------------------------------------------

/// Which physical slots an opcode reads, as `(src0, src1, old dst)`.
///
/// Spelled out again here rather than shared with the emitter: the test must
/// not inherit a mistake from the code under test.
fn reads_of(op: Opcode) -> (bool, bool, bool) {
    match op {
        Opcode::LoadInput | Opcode::LoadConst | Opcode::LoadComplexConst | Opcode::LoadParam => {
            (false, false, false)
        }
        Opcode::Powi => (true, false, false),
        Opcode::FmaAcc => (true, true, true),
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::Powf
        | Opcode::Hypot2
        | Opcode::LogSumExp2 => (true, true, false),
        _ => (true, false, false),
    }
}

/// Checks the invariants the emitter relies on and returns how many hoisted
/// definitions reuse a physical slot that already holds a live invariant —
/// the exact pattern that used to clobber the prelude.
fn check_plans(prog: &FlatProgram, tag: &str) -> usize {
    let (plans, out_inv) = analyze_invariants(prog);
    assert_eq!(
        plans.len(),
        prog.instrs.len(),
        "{tag}: one plan per instruction"
    );
    assert_eq!(
        out_inv.len(),
        prog.output_slots.len(),
        "{tag}: one invariant id per output"
    );

    let n_inv = plans.iter().filter(|p| p.inv).count();
    // Every hoisted definition owns a unique, dense id and only `inv` plans
    // carry one.
    let mut seen = vec![false; n_inv];
    for (pc, plan) in plans.iter().enumerate() {
        assert_eq!(
            plan.inv,
            plan.inv_id.is_some(),
            "{tag}: pc {pc} `inv` and `inv_id` disagree"
        );
        if let Some(id) = plan.inv_id {
            let id = id as usize;
            assert!(id < n_inv, "{tag}: pc {pc} id {id} out of range");
            assert!(!seen[id], "{tag}: pc {pc} reuses invariant id {id}");
            seen[id] = true;
        }
        for src in [plan.s0, plan.s1, plan.acc].into_iter().flatten() {
            assert!(
                (src as usize) < n_inv,
                "{tag}: pc {pc} resolves to id {src} of {n_inv}"
            );
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "{tag}: invariant ids are not dense"
    );

    // Every source read resolves to the id of the invariant that still lives
    // in that slot, i.e. the last hoisted writer — never a later one.
    let mut slot_owner: Vec<Option<u32>> = vec![None; (prog.num_slots as usize).max(1)];
    let mut reused = 0usize;
    for (pc, ins) in prog.instrs.iter().enumerate() {
        let plan = plans[pc];
        let Some(op) = ins.op_kind() else {
            panic!("{tag}: pc {pc} has a corrupt opcode");
        };
        let (reads0, reads1, reads_acc) = reads_of(op);
        let expect = |reads: bool, slot: u16| -> Option<u32> {
            if reads {
                slot_owner.get(slot as usize).copied().flatten()
            } else {
                None
            }
        };
        assert_eq!(plan.s0, expect(reads0, ins.src0), "{tag}: pc {pc} src0");
        assert_eq!(plan.s1, expect(reads1, ins.src1), "{tag}: pc {pc} src1");
        assert_eq!(
            plan.acc,
            expect(reads_acc, ins.dst),
            "{tag}: pc {pc} accumulator"
        );
        if plan.inv && slot_owner[ins.dst as usize].is_some() {
            reused += 1;
        }
        slot_owner[ins.dst as usize] = plan.inv_id;
    }
    reused
}

// ----------------------------------------------------------------------
// Plan-driven reference evaluation (mirrors the emitter's scheduling)
// ----------------------------------------------------------------------

/// Evaluates one instruction the way the emitter does: invariant operands are
/// read from `inv[id]`, everything else from the physical slot array.
fn eval_with_plan(
    prog: &FlatProgram,
    ins: Instr8,
    plan: InvariantPlan,
    inv: &[f64],
    slots: &[f64],
    inputs: &[f64],
    params: &[f64],
) -> f64 {
    let s = |is_inv: Option<u32>, slot: u16| match is_inv {
        Some(id) => inv[id as usize],
        None => slots[slot as usize],
    };
    match ins.op_kind().expect("valid opcode") {
        Opcode::LoadInput => inputs[ins.src0 as usize],
        Opcode::LoadParam => params[ins.src0 as usize],
        Opcode::LoadConst => prog.consts[ins.src0 as usize],
        Opcode::Add => s(plan.s0, ins.src0) + s(plan.s1, ins.src1),
        Opcode::Sub => s(plan.s0, ins.src0) - s(plan.s1, ins.src1),
        Opcode::Mul => s(plan.s0, ins.src0) * s(plan.s1, ins.src1),
        Opcode::Div => s(plan.s0, ins.src0) / s(plan.s1, ins.src1),
        Opcode::FmaAcc => s(plan.s0, ins.src0).mul_add(s(plan.s1, ins.src1), s(plan.acc, ins.dst)),
        Opcode::Neg => -s(plan.s0, ins.src0),
        Opcode::Recip => 1.0 / s(plan.s0, ins.src0),
        Opcode::Square => {
            let v = s(plan.s0, ins.src0);
            v * v
        }
        Opcode::Powi => s(plan.s0, ins.src0).powi(ins.exponent() as i32),
        Opcode::Sin => s(plan.s0, ins.src0).sin(),
        Opcode::Cos => s(plan.s0, ins.src0).cos(),
        Opcode::Exp => s(plan.s0, ins.src0).exp(),
        Opcode::Log => s(plan.s0, ins.src0).ln(),
        Opcode::Sqrt => s(plan.s0, ins.src0).sqrt(),
        Opcode::Abs => s(plan.s0, ins.src0).abs(),
        other => panic!("plan reference does not implement {}", other.name()),
    }
}

/// Evaluates `prog` exactly the way the Wasm emitter schedules it: the whole
/// prelude once into `inv[id]`, then one pass of the variant instructions.
fn eval_via_plans(prog: &FlatProgram, inputs: &[f64], params: &[f64], out: &mut [f64]) {
    let (plans, out_inv) = analyze_invariants(prog);
    let n_inv = plans.iter().filter(|p| p.inv).count();
    let mut inv = vec![0.0f64; n_inv];
    let mut slots = vec![0.0f64; prog.num_slots as usize];
    for (pc, ins) in prog.instrs.iter().enumerate() {
        if let Some(id) = plans[pc].inv_id {
            let value = eval_with_plan(prog, *ins, plans[pc], &inv, &slots, inputs, params);
            inv[id as usize] = value;
        }
    }
    for (pc, ins) in prog.instrs.iter().enumerate() {
        if plans[pc].inv_id.is_none() {
            let value = eval_with_plan(prog, *ins, plans[pc], &inv, &slots, inputs, params);
            slots[ins.dst as usize] = value;
        }
    }
    for (k, &slot) in prog.output_slots.iter().enumerate() {
        out[k] = match out_inv[k] {
            Some(id) => inv[id as usize],
            None => slots[slot as usize],
        };
    }
}

// ----------------------------------------------------------------------
// Shared numeric helpers
// ----------------------------------------------------------------------

fn assert_close(got: f64, want: f64, what: &str) {
    if got == want {
        return;
    }
    if got.is_nan() && want.is_nan() {
        return;
    }
    let scale = got.abs().max(want.abs()).max(1.0);
    let rel = (got - want).abs() / scale;
    assert!(
        rel < 1e-12,
        "{what}: got {got:?}, want {want:?} (rel {rel:e})"
    );
}

fn sweep(n: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..n).map(|i| f(i as f64)).collect()
}

// ----------------------------------------------------------------------
// Backend checks
// ----------------------------------------------------------------------

/// `interp` + `simd_eval` + (on x86) AVX2/AVX-512 kernels and the plan
/// reference must agree on every point and with the closed form.
fn check_real_backends(
    prog: &FlatProgram,
    var: &[f64],
    params: &[f64],
    out_slot: usize,
    want: &[f64],
    tag: &str,
) {
    let n = var.len();
    let mut scratch = vec![0.0f64; prog.scratch_len()];
    let mut pin = vec![0.0f64; prog.n_inputs];
    let mut pout = vec![0.0f64; prog.n_outputs()];
    for p in 0..n {
        pin[0] = var[p];
        prog.eval_scalar_with_params(&pin, params, &mut pout, &mut scratch)
            .expect("interp");
        assert_close(pout[out_slot], want[p], &format!("{tag}: interp p={p}"));
    }

    // The prelude/loop split the Wasm emitter performs.
    let mut out = vec![0.0f64; prog.n_outputs()];
    for p in 0..n {
        eval_via_plans(prog, &[var[p]], params, &mut out);
        assert_close(
            out[out_slot],
            want[p],
            &format!("{tag}: plan-reference p={p}"),
        );
    }

    let mut simd: Vec<Vec<f64>> = (0..prog.n_outputs()).map(|_| vec![0.0f64; n]).collect();
    let simd_ptrs: Vec<*mut f64> = simd.iter_mut().map(|c| c.as_mut_ptr()).collect();
    eval_multi_real_ptrs_into(prog, &[var.as_ptr()], params, &simd_ptrs, n).expect("simd_eval");
    for p in 0..n {
        assert_close(
            simd[out_slot][p],
            want[p],
            &format!("{tag}: simd_eval p={p}"),
        );
    }

    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    {
        use zym_jit::{NativeIsa, NativeKernel, NativeMode};
        for (isa, name) in [(NativeIsa::Avx2, "avx2"), (NativeIsa::Avx512, "avx512")] {
            let Ok(Some(kernel)) = NativeKernel::compile_with_isa(prog, isa, NativeMode::Real)
            else {
                continue;
            };
            let lanes = kernel.lane_width();
            let blocks = n / lanes;
            if blocks == 0 {
                continue;
            }
            let mut native: Vec<Vec<f64>> =
                (0..prog.n_outputs()).map(|_| vec![0.0f64; n]).collect();
            let native_ptrs: Vec<*mut f64> = native.iter_mut().map(|c| c.as_mut_ptr()).collect();
            unsafe {
                kernel.run_real(&[var.as_ptr()], &native_ptrs, params.as_ptr(), blocks);
            }
            for p in 0..blocks * lanes {
                assert_close(
                    native[out_slot][p],
                    want[p],
                    &format!("{tag}: {name} p={p}"),
                );
            }
        }
    }
}

/// Complex SoA/AoS `interp` vs `simd_eval` vs (on x86) the native complex
/// kernel.
fn check_complex_backends(
    prog: &FlatProgram,
    var_re: &[f64],
    var_im: &[f64],
    params: &[f64],
    want_re: &[f64],
    want_im: &[f64],
    tag: &str,
) {
    let n = var_re.len();
    let mut scratch = vec![[0.0f64; 2]; prog.scratch_len()];
    let mut pout = vec![[0.0f64; 2]; prog.n_outputs()];
    let cparams: Vec<Complex64> = params.iter().map(|&v| [v, 0.0]).collect();
    for p in 0..n {
        let input: Complex64 = [var_re[p], var_im[p]];
        eval_complex_with_params(prog, &[input], &cparams, &mut pout, &mut scratch)
            .expect("complex interp");
        assert_close(pout[0][0], want_re[p], &format!("{tag}: interp re p={p}"));
        assert_close(pout[0][1], want_im[p], &format!("{tag}: interp im p={p}"));
    }

    let mut simd_re = vec![0.0f64; n];
    let mut simd_im = vec![0.0f64; n];
    eval_multi_complex_soa_real_params_into(
        prog,
        &[var_re],
        &[var_im],
        params,
        &mut [simd_re.as_mut_slice()],
        &mut [simd_im.as_mut_slice()],
    )
    .expect("complex SoA simd_eval");
    for p in 0..n {
        assert_close(simd_re[p], want_re[p], &format!("{tag}: soa re p={p}"));
        assert_close(simd_im[p], want_im[p], &format!("{tag}: soa im p={p}"));
    }

    let aos_in: Vec<[f64; 2]> = (0..n).map(|p| [var_re[p], var_im[p]]).collect();
    let mut aos_out = vec![[0.0f64; 2]; n];
    eval_multi_complex_aos_into(prog, &[&aos_in], params, &mut [aos_out.as_mut_slice()])
        .expect("complex AoS simd_eval");
    for (p, out) in aos_out.iter().enumerate() {
        assert_close(out[0], want_re[p], &format!("{tag}: aos re p={p}"));
        assert_close(out[1], want_im[p], &format!("{tag}: aos im p={p}"));
    }

    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    {
        use zym_jit::{NativeIsa, NativeKernel, NativeMode};
        for (isa, name) in [(NativeIsa::Avx2, "avx2"), (NativeIsa::Avx512, "avx512")] {
            let Ok(Some(kernel)) = NativeKernel::compile_with_isa(prog, isa, NativeMode::Complex)
            else {
                continue;
            };
            let lanes = kernel.lane_width();
            let blocks = n / lanes;
            if blocks == 0 {
                continue;
            }
            let mut native_re = vec![0.0f64; n];
            let mut native_im = vec![0.0f64; n];
            unsafe {
                kernel.run_complex(
                    &[var_re.as_ptr()],
                    &[var_im.as_ptr()],
                    &[native_re.as_mut_ptr()],
                    &[native_im.as_mut_ptr()],
                    params.as_ptr(),
                    blocks,
                    false,
                );
            }
            for p in 0..blocks * lanes {
                assert_close(native_re[p], want_re[p], &format!("{tag}: {name} re p={p}"));
                assert_close(native_im[p], want_im[p], &format!("{tag}: {name} im p={p}"));
            }
        }
    }
}

// ----------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------

/// `1 + a*sin(b*x)` at `a=2, b=3, x=2` must be `0.44117…` (the buggy kernel
/// produced `1 + a*sin(a*x)` = `-0.51360…`).
#[test]
fn one_plus_a_sin_bx() {
    let arena = Arena::new(8);
    let prog = case_one_plus_a_sin_bx(&arena);
    let reused = check_plans(&prog, "1 + a*sin(b*x)");
    assert!(
        reused > 0,
        "repro must reuse an invariant's physical slot for a later invariant"
    );
    let want = |x: f64| 1.0 + 2.0 * (3.0 * x).sin();
    assert_close(want(2.0), 0.441_169_003_602_148_3, "closed form");
    let xs = sweep(70, |i| -3.0 + 0.1 * i as f64);
    let want_v: Vec<f64> = xs.iter().copied().map(want).collect();
    check_real_backends(&prog, &xs, &[2.0, 3.0], 0, &want_v, "1 + a*sin(b*x)");
}

/// `1 + x*R*C` at `R=1000, C=1e-6, x=2` must be `1.002`, not `3`.
#[test]
fn one_plus_x_rc() {
    let arena = Arena::new(8);
    let prog = case_one_plus_x_rc(&arena);
    let reused = check_plans(&prog, "1 + x*R*C");
    assert!(reused > 0, "repro must reuse an invariant's physical slot");
    let want = |x: f64| 1.0 + x * 1e3 * 1e-6;
    assert_close(want(2.0), 1.002, "closed form");
    let xs = sweep(70, |i| -3.0 + 0.1 * i as f64);
    let want_v: Vec<f64> = xs.iter().copied().map(want).collect();
    check_real_backends(&prog, &xs, &[1e3, 1e-6], 0, &want_v, "1 + x*R*C");
}

/// `1 / (1 + s*R*C)` over `10 Hz .. 100 kHz`, complex SoA and AoS.
#[test]
fn rc_divider_complex() {
    let arena = Arena::new(8);
    let prog = case_rc_divider(&arena);
    let reused = check_plans(&prog, "1/(1 + s*R*C)");
    assert!(reused > 0, "repro must reuse an invariant's physical slot");
    let (r, c) = (1e3, 1e-6);
    let n = 80;
    let mut var_re = Vec::with_capacity(n);
    let mut var_im = Vec::with_capacity(n);
    let mut want_re = Vec::with_capacity(n);
    let mut want_im = Vec::with_capacity(n);
    for i in 0..n {
        let f = 10f64 * 10f64.powf(4.0 * i as f64 / (n - 1) as f64);
        let w = std::f64::consts::TAU * f;
        var_re.push(0.0);
        var_im.push(w);
        let x = w * r * c;
        let den = 1.0 + x * x;
        want_re.push(1.0 / den);
        want_im.push(-x / den);
    }
    check_complex_backends(
        &prog,
        &var_re,
        &var_im,
        &[r, c],
        &want_re,
        &want_im,
        "1/(1 + s*R*C)",
    );
    // The same instruction stream in real mode (`s` as a real input) exercises
    // the real kernels' prelude too.
    let want_real: Vec<f64> = var_im.iter().map(|w| 1.0 / (1.0 + w * r * c)).collect();
    check_real_backends(&prog, &var_im, &[r, c], 0, &want_real, "1/(1 + s*R*C) real");
}

/// `a*sin(w*x)` must be `2*sin(3*x)`, not `2*sin(2*x)`.
#[test]
fn a_sin_wx() {
    let arena = Arena::new(8);
    let prog = case_a_sin_wx(&arena);
    let reused = check_plans(&prog, "a*sin(w*x)");
    assert!(reused > 0, "repro must reuse an invariant's physical slot");
    let want = |x: f64| 2.0 * (3.0 * x).sin();
    let xs = sweep(70, |i| -3.0 + 0.1 * i as f64);
    let want_v: Vec<f64> = xs.iter().copied().map(want).collect();
    check_real_backends(&prog, &xs, &[2.0, 3.0], 0, &want_v, "a*sin(w*x)");
}

/// Damped-sine derivative: four params, shared `exp`/`sin` factors and negated
/// products.
#[test]
fn damped_sine_derivative() {
    let arena = Arena::new(8);
    let prog = case_damped_sine_derivative(&arena);
    check_plans(&prog, "damped sine");
    let (a, b, w) = (1.7, 0.35, 2.3);
    let want = move |x: f64| {
        let decay = (-b * x).exp();
        a * decay * w * (w * x).cos() - a * b * decay * (w * x).sin()
    };
    let xs = sweep(70, |i| -2.0 + 0.06 * i as f64);
    let want_v: Vec<f64> = xs.iter().copied().map(want).collect();
    check_real_backends(&prog, &xs, &[a, b, w], 0, &want_v, "damped sine derivative");
}

/// A fully invariant output (`a*b + c`) plus a chained FMA sum that starts from
/// an invariant constant.
#[test]
fn invariant_output_and_fma_chain() {
    let arena = Arena::new(8);
    let prog = case_invariant_chain(&arena);
    let reused = check_plans(&prog, "invariant chain");
    assert!(reused > 0, "repro must reuse an invariant's physical slot");
    let (plans, out_inv) = analyze_invariants(&prog);
    assert!(
        out_inv[0].is_some(),
        "a*b + c is loop invariant and must be read straight from the prelude"
    );
    assert!(
        out_inv[1].is_none(),
        "the FMA chain depends on x and must stay in the loop"
    );
    let fmas: Vec<usize> = prog
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| ins.op_kind() == Some(Opcode::FmaAcc))
        .map(|(pc, _)| pc)
        .collect();
    assert!(fmas.len() >= 2, "expected a chained FMA sum, got {fmas:?}");
    assert!(
        plans[fmas[0]].acc.is_some(),
        "the first FMA must accumulate onto the hoisted constant"
    );

    let want_chain = |x: f64| 1.0 + x * 1e3 + x * 1e-6 + x * 1e3 * 1e-6;
    let xs = sweep(70, |i| -3.0 + 0.1 * i as f64);
    let want_v: Vec<f64> = xs.iter().copied().map(want_chain).collect();
    check_real_backends(&prog, &xs, &[1e3, 1e-6], 1, &want_v, "chained FMA");
    // The first output is constant; the interpreter path proves it.
    let mut scratch = vec![0.0f64; prog.scratch_len()];
    let mut pout = vec![0.0f64; prog.n_outputs()];
    prog.eval_scalar_with_params(&[0.25], &[1e3, 1e-6], &mut pout, &mut scratch)
        .expect("interp");
    assert_close(pout[0], 1e3 * 1e-6 + 1e-6, "invariant output");
}

/// Every repro case must emit a module in every mode/SIMD combination: the
/// invariant ids (not the slots) choose the prelude locals, so a clobbering
/// programme stays emittable everywhere.
#[test]
fn emits_all_modes_for_every_repro() {
    let arena = Arena::new(8);
    let cases = [
        case_one_plus_a_sin_bx(&arena),
        case_one_plus_x_rc(&arena),
        case_rc_divider(&arena),
        case_a_sin_wx(&arena),
        case_damped_sine_derivative(&arena),
        case_invariant_chain(&arena),
    ];
    for (i, prog) in cases.iter().enumerate() {
        for mode in [
            WasmKernelMode::Real,
            WasmKernelMode::ComplexSoa,
            WasmKernelMode::ComplexAos,
        ] {
            for simd128 in [false, true] {
                let emitted =
                    emit_wasm_module(prog, WasmEmitConfig { mode, simd128 }).expect("emit");
                // The complex kernels only support the algebraic opcode set;
                // transcendental programmes fall back to the interpreter there.
                let algebraic = prog.instrs.iter().all(|ins| {
                    matches!(
                        ins.op_kind(),
                        Some(
                            Opcode::LoadInput
                                | Opcode::LoadConst
                                | Opcode::LoadComplexConst
                                | Opcode::LoadParam
                                | Opcode::Add
                                | Opcode::Sub
                                | Opcode::Mul
                                | Opcode::Div
                                | Opcode::FmaAcc
                                | Opcode::Neg
                                | Opcode::Recip
                                | Opcode::Square
                                | Opcode::Powi
                        )
                    )
                });
                let expect_some = mode == WasmKernelMode::Real || algebraic;
                assert_eq!(
                    emitted.is_some(),
                    expect_some,
                    "case {i} {mode:?} simd={simd128}: unexpected support gate"
                );
                let Some(emitted) = emitted else { continue };
                assert!(emitted.bytes.starts_with(b"\0asm\x01\0\0\0"));
                assert!(emitted.bytes.len() > 64, "case {i} {mode:?}: tiny module");
            }
        }
    }
}
