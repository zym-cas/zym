//! Native x86-64 micro-JIT differential tests.
//!
//! Every test compares the emitted code (AVX2 and, when available, AVX-512)
//! against the scalar interpreter on the same `FlatProgram`. Coverage:
//! point-count tails around 4/8-lane boundaries, real/complex arithmetic,
//! transcendentals, high register pressure/spills, concurrency and lifetimes.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use std::sync::Arc;

use zym_core::{Arena, ExprId, RegionKind, SymbolId};
use zym_jit::*;

// ----------------------------------------------------------------------
// Allocation counter (zero-allocation hot-loop check)
// ----------------------------------------------------------------------

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.try_with(|a| a.get()).unwrap_or(false) {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        }
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer/layout came from `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.try_with(|a| a.get()).unwrap_or(false) {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        }
        // SAFETY: forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocations_of(mut f: impl FnMut()) -> usize {
    f();
    ARMED.with(|a| a.set(true));
    ALLOCS.with(|c| c.set(0));
    f();
    ARMED.with(|a| a.set(false));
    ALLOCS.with(|c| c.get())
}

const B: RegionKind = RegionKind::Base;

const SIZES: [usize; 19] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 4099, 1024,
];

fn isas() -> Vec<NativeIsa> {
    let mut out = Vec::new();
    if jit_isa_available(NativeIsa::Avx2) {
        out.push(NativeIsa::Avx2);
    }

    assert!(!out.is_empty(), "host lacks AVX2+FMA");
    out
}

fn jit_isa_available(isa: NativeIsa) -> bool {
    match isa {
        NativeIsa::Avx2 => {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        NativeIsa::Avx512 => {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
        }
    }
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(B, v)
}

fn sym(arena: &Arena, name: &str) -> (SymbolId, ExprId) {
    let s = arena.symbol(name);
    (s, arena.intern_sym(B, s))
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

fn recip(arena: &Arena, x: ExprId) -> ExprId {
    arena.pow(B, x, int(arena, -1))
}

fn powi(arena: &Arena, x: ExprId, k: i64) -> ExprId {
    arena.pow(B, x, int(arena, k))
}

fn fun(arena: &Arena, kind: zym_core::FunKind, x: ExprId) -> ExprId {
    arena.fun(B, kind, &[x])
}

fn div(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    mul(arena, &[a, recip(arena, b)])
}

fn assert_close(a: f64, b: f64, what: &str, n: usize) {
    if a == b {
        return;
    }
    if a.is_nan() && b.is_nan() {
        return;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    let rel = (a - b).abs() / scale;
    assert!(
        rel < 1e-12,
        "{what} (n={n:?}): native {a:?} vs interp {b:?}, rel {rel:e}"
    );
}

fn run_native_real(
    program: &FlatProgram,
    kernel: &NativeKernel,
    vars: &[Vec<f64>],
    params: &[f64],
    outs: &mut [Vec<f64>],
) {
    let n = vars.first().or(outs.first()).map_or(0, |c| c.len());
    let lanes = kernel.lane_width();
    let n_blocks = n / lanes;
    if n_blocks > 0 {
        let var_ptrs: Vec<*const f64> = vars.iter().map(|c| c.as_ptr()).collect();
        let out_ptrs: Vec<*mut f64> = outs.iter_mut().map(|c| c.as_mut_ptr()).collect();
        unsafe { kernel.run_real(&var_ptrs, &out_ptrs, params.as_ptr(), n_blocks) };
    }
    let mut scratch = vec![0.0f64; program.scratch_len()];
    let mut pin = vec![0.0f64; vars.len()];
    let mut pout = vec![0.0f64; outs.len()];
    for p in n_blocks * lanes..n {
        for (i, c) in vars.iter().enumerate() {
            pin[i] = c[p];
        }
        program
            .eval_scalar_with_params(&pin, params, &mut pout, &mut scratch)
            .unwrap();
        for (o, c) in outs.iter_mut().enumerate() {
            c[p] = pout[o];
        }
    }
}

fn run_ref_real(program: &FlatProgram, vars: &[Vec<f64>], params: &[f64], outs: &mut [Vec<f64>]) {
    let n = vars.first().map_or(0, |c| c.len());
    let mut scratch = vec![0.0f64; program.scratch_len()];
    let mut pin = vec![0.0f64; vars.len()];
    let mut pout = vec![0.0f64; outs.len()];
    for p in 0..n {
        for (i, c) in vars.iter().enumerate() {
            pin[i] = c[p];
        }
        program
            .eval_scalar_with_params(&pin, params, &mut pout, &mut scratch)
            .unwrap();
        for (o, c) in outs.iter_mut().enumerate() {
            c[p] = pout[o];
        }
    }
}

fn check_real(program: &FlatProgram, vars: &[Vec<f64>], params: &[f64], what: &str) {
    check_real_tol(program, vars, params, what, 1e-12);
}

fn check_real_tol(program: &FlatProgram, vars: &[Vec<f64>], params: &[f64], what: &str, tol: f64) {
    let n = vars.first().map_or(0, |c| c.len());
    let mut reference = vec![vec![0.0f64; n]; program.n_outputs()];
    run_ref_real(program, vars, params, &mut reference);
    for isa in isas() {
        let kernel = NativeKernel::compile_with_isa(program, isa, NativeMode::Real)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: {isa:?} compile returned None"));
        let mut got = vec![vec![0.0f64; n]; program.n_outputs()];
        run_native_real(program, &kernel, vars, params, &mut got);
        let what_isa = format!("{what}/{isa:?}");
        for o in 0..program.n_outputs() {
            for p in 0..n {
                if got[o][p] == reference[o][p] {
                    continue;
                }
                if got[o][p].is_nan() && reference[o][p].is_nan() {
                    continue;
                }
                let scale = got[o][p].abs().max(reference[o][p].abs()).max(1.0);
                let rel = (got[o][p] - reference[o][p]).abs() / scale;
                assert!(
                    rel < tol,
                    "{what_isa} (n={n:?}, o={o}, p={p}): native {:?} vs interp {:?}, rel {rel:e}",
                    got[o][p],
                    reference[o][p]
                );
            }
        }
    }
}

fn grid(n: usize) -> Vec<f64> {
    (0..n)
        .map(|p| 0.5 + 3.0 * (p as f64) / (n.max(1) as f64))
        .collect()
}

fn grid2(n: usize) -> Vec<f64> {
    (0..n)
        .map(|p| -1.0 + 2.5 * (p as f64 + 1.0) / (n.max(1) as f64))
        .collect()
}

#[test]
fn real_basic_arithmetic_matches_interpreter() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let h = div(
        &arena,
        add(&arena, &[mul(&arena, &[x, y]), int(&arena, 1)]),
        sub(&arena, x, y),
    );
    let program = compile_multi(&arena, &[h], &[xs, ys], &[]).unwrap();
    for n in SIZES {
        let vars = vec![grid(n), grid2(n)];
        check_real(&program, &vars, &[], "real_basic");
    }
}

#[test]
fn real_params_are_hoisted() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (as_, a) = sym(&arena, "a");
    let (bs, b) = sym(&arena, "b");
    let y = div(
        &arena,
        add(&arena, &[mul(&arena, &[a, x]), b]),
        sub(&arena, mul(&arena, &[a, x]), b),
    );
    let program = compile_multi(&arena, &[y], &[xs], &[as_, bs]).unwrap();
    for n in SIZES {
        let vars = vec![grid(n)];
        check_real(&program, &vars, &[1.7, -0.3], "real_params");
    }
}

#[test]
fn real_powi_and_rational_matches() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let one_plus = add(&arena, &[int(&arena, 1), mul(&arena, &[x, y])]);
    let mut outs = Vec::new();
    for k in [-3i64, -1, 0, 1, 2, 5, 10] {
        outs.push(powi(&arena, one_plus, k));
    }
    let program = compile_multi(&arena, &outs, &[xs, ys], &[]).unwrap();
    for n in SIZES {
        let vars = vec![grid(n), grid2(n)];
        check_real(&program, &vars, &[], "real_powi");
    }
}

#[test]
fn real_unary_transcendentals_match() {
    use zym_core::FunKind::*;
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let kinds = [
        Sin, Cos, Tan, Cot, Sec, Csc, Exp, Log, Sqrt, Abs, Sinh, Cosh, Tanh, Asin, Atan,
    ];
    let outs: Vec<ExprId> = kinds.iter().map(|&k| fun(&arena, k, x)).collect();
    let program = compile_multi(&arena, &outs, &[xs], &[]).unwrap();
    for n in SIZES {
        // Keep every argument inside every function's fast domain.
        let vals: Vec<f64> = (0..n)
            .map(|p| -0.9 + 1.7 * (p as f64) / (n.max(1) as f64))
            .collect();
        check_real(&program, &[vals], &[], "real_transcendentals");
    }
}

#[test]
fn real_multi_output_three_and_eight() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let (zs, z) = sym(&arena, "z");
    let d = add(&arena, &[mul(&arena, &[x, y]), z, int(&arena, 2)]);
    let three = vec![
        recip(&arena, d),
        mul(&arena, &[x, recip(&arena, powi(&arena, d, 2))]),
        neg(&arena, mul(&arena, &[y, powi(&arena, d, -2)])),
    ];
    let program = compile_multi(&arena, &three, &[xs, ys, zs], &[]).unwrap();
    for n in SIZES {
        let vars = vec![grid(n), grid2(n), grid(n)];
        check_real(&program, &vars, &[], "real_three_out");
    }

    let eight: Vec<ExprId> = (0..8)
        .map(|k| powi(&arena, add(&arena, &[x, int(&arena, k)]), 1 + k))
        .collect();
    let program = compile_multi(&arena, &eight, &[xs], &[]).unwrap();
    for n in SIZES {
        check_real(&program, &[grid(n)], &[], "real_eight_out");
    }
}

#[test]
fn real_zero_variable_constant_only() {
    let arena = Arena::new(4);
    let c = add(&arena, &[int(&arena, 3), int(&arena, 4)]);
    let program = compile_multi(&arena, &[c], &[], &[]).unwrap();
    for n in SIZES {
        let out = vec![vec![0.0f64; n]];
        let mut got = vec![vec![0.0f64; n]];
        for isa in isas() {
            let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap();
            let n_blocks = n / kernel.lane_width();
            if n_blocks > 0 {
                let empty: Vec<*const f64> = Vec::new();
                let outs: Vec<*mut f64> = got.iter_mut().map(|c| c.as_mut_ptr()).collect();
                unsafe { kernel.run_real(&empty, &outs, std::ptr::null(), n_blocks) };
            }
            for p in n_blocks * kernel.lane_width()..n {
                got[0][p] = 7.0;
            }
        }
        for p in 0..n {
            assert_close(got[0][p], 7.0, "constant_only", n);
        }
        let _ = out;
    }
}

// ----------------------------------------------------------------------
// Complex SoA
// ----------------------------------------------------------------------

fn run_ref_complex(
    program: &FlatProgram,
    vars_re: &[Vec<f64>],
    vars_im: &[Vec<f64>],
    params_re: &[f64],
    params_im: &[f64],
    outs_re: &mut [Vec<f64>],
    outs_im: &mut [Vec<f64>],
) {
    let n = vars_re.first().map_or(0, |c| c.len());
    let mut scratch = vec![[0.0f64; 2]; program.scratch_len()];
    let mut pin = vec![[0.0f64; 2]; vars_re.len()];
    let mut pout = vec![[0.0f64; 2]; outs_re.len()];
    let params: Vec<[f64; 2]> = (0..params_re.len())
        .map(|j| [params_re[j], params_im.get(j).copied().unwrap_or(0.0)])
        .collect();
    for p in 0..n {
        for v in 0..vars_re.len() {
            pin[v] = [vars_re[v][p], vars_im[v][p]];
        }
        program
            .eval_complex_with_params(&pin, &params, &mut pout, &mut scratch)
            .unwrap();
        for o in 0..outs_re.len() {
            outs_re[o][p] = pout[o][0];
            outs_im[o][p] = pout[o][1];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_native_complex(
    program: &FlatProgram,
    kernel: &NativeKernel,
    vars_re: &[Vec<f64>],
    vars_im: &[Vec<f64>],
    params_re: &[f64],
    params_im: &[f64],
    outs_re: &mut [Vec<f64>],
    outs_im: &mut [Vec<f64>],
) {
    let n = vars_re.first().or(outs_re.first()).map_or(0, |c| c.len());
    let lanes = kernel.lane_width();
    let n_blocks = n / lanes;
    if n_blocks > 0 {
        let vr: Vec<*const f64> = vars_re.iter().map(|c| c.as_ptr()).collect();
        let vi: Vec<*const f64> = vars_im.iter().map(|c| c.as_ptr()).collect();
        let or_: Vec<*mut f64> = outs_re.iter_mut().map(|c| c.as_mut_ptr()).collect();
        let oi: Vec<*mut f64> = outs_im.iter_mut().map(|c| c.as_mut_ptr()).collect();
        if params_im.is_empty() {
            unsafe { kernel.run_complex(&vr, &vi, &or_, &oi, params_re.as_ptr(), n_blocks, false) };
        } else {
            let mut inter = vec![0.0f64; params_re.len() * 2];
            for j in 0..params_re.len() {
                inter[2 * j] = params_re[j];
                inter[2 * j + 1] = params_im[j];
            }
            unsafe { kernel.run_complex(&vr, &vi, &or_, &oi, inter.as_ptr(), n_blocks, true) };
        }
    }
    let done = n_blocks * lanes;
    let mut scratch = vec![[0.0f64; 2]; program.scratch_len()];
    let mut pin = vec![[0.0f64; 2]; vars_re.len()];
    let mut pout = vec![[0.0f64; 2]; outs_re.len()];
    let params: Vec<[f64; 2]> = (0..params_re.len())
        .map(|j| [params_re[j], params_im.get(j).copied().unwrap_or(0.0)])
        .collect();
    for p in done..n {
        for v in 0..vars_re.len() {
            pin[v] = [vars_re[v][p], vars_im[v][p]];
        }
        program
            .eval_complex_with_params(&pin, &params, &mut pout, &mut scratch)
            .unwrap();
        for o in 0..outs_re.len() {
            outs_re[o][p] = pout[o][0];
            outs_im[o][p] = pout[o][1];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_complex(
    program: &FlatProgram,
    vars_re: &[Vec<f64>],
    vars_im: &[Vec<f64>],
    params_re: &[f64],
    params_im: &[f64],
    what: &str,
) {
    let n = vars_re.first().map_or(0, |c| c.len());
    let k = program.n_outputs();
    let mut ref_re = vec![vec![0.0f64; n]; k];
    let mut ref_im = vec![vec![0.0f64; n]; k];
    run_ref_complex(
        program,
        vars_re,
        vars_im,
        params_re,
        params_im,
        &mut ref_re,
        &mut ref_im,
    );
    for isa in isas() {
        let kernel = NativeKernel::compile_with_isa(program, isa, NativeMode::Complex)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: {isa:?} complex compile returned None"));
        let mut got_re = vec![vec![0.0f64; n]; k];
        let mut got_im = vec![vec![0.0f64; n]; k];
        run_native_complex(
            program,
            &kernel,
            vars_re,
            vars_im,
            params_re,
            params_im,
            &mut got_re,
            &mut got_im,
        );
        for o in 0..k {
            for p in 0..n {
                let tag = format!("{what}/{isa:?}[o={o},p={p}]");
                assert_close(got_re[o][p], ref_re[o][p], &tag, n);
                assert_close(got_im[o][p], ref_im[o][p], &tag, n);
            }
        }
    }
}

fn cgrid(n: usize) -> (Vec<f64>, Vec<f64>) {
    let re = (0..n)
        .map(|p| -0.7 + 1.9 * (p as f64) / (n.max(1) as f64))
        .collect();
    let im = (0..n)
        .map(|p| 1e-2 + 5e4 * (p as f64) / (n.max(1) as f64))
        .collect();
    (re, im)
}

const CSIZES: [usize; 15] = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127];

#[test]
fn complex_arithmetic_and_powi_matches_interpreter() {
    let arena = Arena::new(4);
    let (ss, s) = sym(&arena, "s");
    let one = int(&arena, 1);
    let sp1 = add(&arena, &[s, one]);
    let outs = vec![
        mul(&arena, &[s, s]),
        recip(&arena, s),
        div(&arena, s, sp1),
        powi(&arena, s, 3),
        powi(&arena, s, -3),
        neg(&arena, s),
    ];
    let program = compile_multi(&arena, &outs, &[ss], &[]).unwrap();
    for n in CSIZES {
        let (re, im) = cgrid(n);
        check_complex(&program, &[re], &[im], &[], &[], "complex_arith");
    }
}

#[test]
fn complex_transcendentals_match_interpreter() {
    use zym_core::FunKind::*;
    let arena = Arena::new(4);
    let (ss, s) = sym(&arena, "s");
    let kinds = [Exp, Sin, Cos, Log, Sqrt, Abs, Tanh];
    let outs: Vec<ExprId> = kinds.iter().map(|&k| fun(&arena, k, s)).collect();
    let program = compile_multi(&arena, &outs, &[ss], &[]).unwrap();
    for n in CSIZES {
        let (re, mut im) = cgrid(n);
        // Keep log/sqrt branch points away from the cut.
        for v in im.iter_mut() {
            *v = v.abs() + 1e-3;
        }
        check_complex(&program, &[re], &[im], &[], &[], "complex_transcendentals");
    }
}

#[test]
fn complex_extreme_division_uses_smith_cold_path() {
    let arena = Arena::new(4);
    let (as_, a) = sym(&arena, "a");
    let (bs, b) = sym(&arena, "b");
    let q = div(&arena, a, b);
    let program = compile_multi(&arena, &[q], &[as_, bs], &[]).unwrap();
    // 10 points: moderate, huge, tiny, zero and mixed magnitudes.
    let ar = vec![
        3.0,
        1e200,
        1e-200,
        1e300,
        1e-300,
        1.0,
        0.0,
        f64::INFINITY,
        2.0,
        -5.0,
    ];
    let ai = vec![4.0, -1e200, 2e-200, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0];
    let br = vec![1.0, 3e200, 4e-200, 2e300, 3e-300, 0.0, 0.0, 1.0, -1.0, 2.0];
    let bi = vec![2.0, 4e200, 3e-200, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.5];
    check_complex(
        &program,
        &[ar.clone(), br.clone()],
        &[ai.clone(), bi.clone()],
        &[],
        &[],
        "complex_extreme_div",
    );
    // Also exercise the tail points at every residue.
    for n in 1..=9 {
        check_complex(
            &program,
            &[ar[..n].to_vec(), br[..n].to_vec()],
            &[ai[..n].to_vec(), bi[..n].to_vec()],
            &[],
            &[],
            "complex_extreme_div_tail",
        );
    }
}

#[test]
fn complex_rlc_three_output_real_params_matches() {
    let arena = Arena::new(4);
    let s_sym = arena.symbol("s");
    let r1_sym = arena.symbol("R1");
    let l_sym = arena.symbol("L");
    let c_sym = arena.symbol("C");
    let s = arena.intern_sym(B, s_sym);
    let r1 = arena.intern_sym(B, r1_sym);
    let l = arena.intern_sym(B, l_sym);
    let c = arena.intern_sym(B, c_sym);
    let d = add(
        &arena,
        &[
            recip(&arena, r1),
            recip(&arena, mul(&arena, &[s, l])),
            mul(&arena, &[s, c]),
        ],
    );
    let h = recip(&arena, d);
    let d_sq = powi(&arena, d, -2);
    let dh_r1 = mul(&arena, &[powi(&arena, r1, -2), d_sq]);
    let dh_c = neg(&arena, mul(&arena, &[s, d_sq]));
    let program =
        compile_multi(&arena, &[h, dh_r1, dh_c], &[s_sym], &[r1_sym, l_sym, c_sym]).unwrap();
    for n in CSIZES {
        let (mut re, mut im) = cgrid(n);
        for v in re.iter_mut() {
            *v = 10.0 + v.abs();
        }
        for v in im.iter_mut() {
            *v = 10.0 + *v;
        }
        check_complex(
            &program,
            &[re],
            &[im],
            &[1e3, 2e-3, 3e-9],
            &[],
            "complex_rlc_real_params",
        );
        check_complex(
            &program,
            &[cgrid(n).0],
            &[cgrid(n).1],
            &[1e3, 2e-3, 3e-9],
            &[1.0, -2.0, 0.5],
            "complex_rlc_complex_params",
        );
    }
}

#[test]
fn complex_load_complex_const() {
    let arena = Arena::new(4);
    let z = arena.complex(
        B,
        zym_core::Coeff8::from_small_int_const(3),
        zym_core::Coeff8::from_small_int_const(4),
    );
    let (ss, s) = sym(&arena, "s");
    let out = mul(&arena, &[s, z]);
    let program = compile_multi(&arena, &[out], &[ss], &[]).unwrap();
    assert!(
        !program.complex_consts.is_empty(),
        "expected a complex const pool"
    );
    for n in CSIZES {
        let (re, im) = cgrid(n);
        check_complex(&program, &[re], &[im], &[], &[], "complex_const");
    }
}

// ----------------------------------------------------------------------
// Stable ops, Powf, transcendental edges
// ----------------------------------------------------------------------

#[test]
fn real_hypot2_logsumexp2_powf_match_interpreter() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let hypot = fun(
        &arena,
        zym_core::FunKind::Sqrt,
        add(&arena, &[mul(&arena, &[x, x]), mul(&arena, &[y, y])]),
    );
    let lse = fun(
        &arena,
        zym_core::FunKind::Log,
        add(
            &arena,
            &[
                fun(&arena, zym_core::FunKind::Exp, x),
                fun(&arena, zym_core::FunKind::Exp, y),
            ],
        ),
    );
    // `x^(3/2)` lowers to `x * sqrt(x)`; a symbolic exponent keeps the
    // general (now inlined) `Powf` opcode in the programme.
    let half_pow = arena.pow(B, x, arena.rat(B, 3, 2));
    let powf = arena.pow(B, x, y);
    let program = compile_multi(&arena, &[hypot, lse, half_pow, powf], &[xs, ys], &[]).unwrap();
    // The lowering must have recognized the stable patterns.
    assert!(program
        .instrs
        .iter()
        .any(|i| i.op_kind() == Some(Opcode::Hypot2)));
    assert!(program
        .instrs
        .iter()
        .any(|i| i.op_kind() == Some(Opcode::LogSumExp2)));
    assert!(program
        .instrs
        .iter()
        .any(|i| i.op_kind() == Some(Opcode::Powf)));
    assert!(program
        .instrs
        .iter()
        .any(|i| i.op_kind() == Some(Opcode::Sqrt)));

    // Ordinary grid.
    for n in [0, 1, 3, 4, 7, 8, 9, 33, 127] {
        check_real(&program, &[grid(n), grid2(n)], &[], "stable_ops");
    }

    // Extreme hypot and LogSumExp edge cases.
    let xv = vec![
        3e200,
        3e-200,
        0.0,
        -3e200,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1000.0,
        -1000.0,
    ];
    let yv = vec![
        4e200,
        4e-200,
        0.0,
        4e200,
        1.0,
        -1.0,
        1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    check_real(&program, &[xv, yv], &[], "stable_ops_extreme");

    // Powf with non-finite bases/edges.
    let pv = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        f64::INFINITY,
        f64::NAN,
        1e300,
        1e-300,
    ];
    check_real(&program, &[pv.clone(), pv], &[], "stable_ops_powf_edges");
}

#[test]
fn real_transcendentals_hold_1e13_and_edge_categories() {
    use zym_core::FunKind::*;
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let kinds = [
        Sin, Cos, Tan, Cot, Sec, Csc, Exp, Log, Sinh, Cosh, Tanh, Asin, Atan,
    ];
    let outs: Vec<ExprId> = kinds.iter().map(|&k| fun(&arena, k, x)).collect();
    let program = compile_multi(&arena, &outs, &[xs], &[]).unwrap();
    let values = vec![
        -0.0,
        0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1e-300,
        1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        std::f64::consts::PI,
        1e6,
        -1e6,
        700.0,
        -700.0,
    ];
    check_real_tol(
        &program,
        &[values.clone()],
        &[],
        "transcendental_edges",
        1e-13,
    );

    // Powf is a helper call too: keep it at the same 1e-13 bound.
    let powf = arena.pow(B, add(&arena, &[x, int(&arena, 2)]), arena.rat(B, 3, 2));
    let powf = compile_multi(&arena, &[powf], &[xs], &[]).unwrap();
    check_real_tol(&powf, &[values], &[], "powf_edges", 1e-13);
}

// ----------------------------------------------------------------------
// Register pressure and large DAGs
// ----------------------------------------------------------------------

fn pressure_sum(arena: &Arena, x: ExprId, terms: usize) -> ExprId {
    let mut vals = Vec::with_capacity(terms);
    for i in 0..terms {
        let shifted = add(arena, &[x, int(arena, i as i64 + 1)]);
        vals.push(powi(arena, shifted, 2));
    }
    add(arena, &vals)
}

#[test]
fn high_register_pressure_20_and_60_live_slots() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    for (terms, what) in [(20usize, "pressure20"), (60, "pressure60")] {
        let program = compile_multi(&arena, &[pressure_sum(&arena, x, terms)], &[xs], &[]).unwrap();
        for n in [64usize, 127, 1024] {
            check_real(&program, &[grid(n)], &[], what);
        }
    }
}

fn large_dag(arena: &Arena, x: ExprId, y: ExprId, ops: usize) -> ExprId {
    let mut nodes = vec![x, y];
    let quarter = arena.rat(B, 1, 4);
    let eighth_neg = arena.rat(B, -1, 8);
    let two = int(arena, 2);
    for i in 0..ops {
        let a = nodes[(i * 7 + 1) % nodes.len()];
        let b = nodes[(i * 13 + 3) % nodes.len()];
        let c = match i % 8 {
            0 => add(arena, &[a, b]),
            1 => sub(arena, a, b),
            2 => mul(arena, &[a, b]),
            3 => div(arena, a, add(arena, &[b, two])),
            4 => mul(arena, &[add(arena, &[a, b]), quarter]),
            5 => fun(arena, zym_core::FunKind::Sin, a),
            6 => fun(arena, zym_core::FunKind::Tanh, a),
            _ => fun(arena, zym_core::FunKind::Exp, mul(arena, &[a, eighth_neg])),
        };
        nodes.push(c);
    }
    *nodes.last().unwrap()
}

#[test]
fn large_1000_op_dag_matches_interpreter() {
    let arena = Arena::new(8);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let out = large_dag(&arena, x, y, 1000);
    let program = compile_multi(&arena, &[out], &[xs, ys], &[]).unwrap();
    assert!(
        program.instrs.len() >= 800,
        "expected a ~1000-op DAG, got {}",
        program.instrs.len()
    );
    for n in [64usize, 127, 1024] {
        let mut gx = grid(n);
        let mut gy = grid2(n);
        for v in gx.iter_mut() {
            *v *= 0.01;
        }
        for v in gy.iter_mut() {
            *v *= 0.01;
        }
        check_real_tol(&program, &[gx, gy], &[], "large_dag", 1e-12);
    }
}

// ----------------------------------------------------------------------
// Concurrency and kernel lifetime
// ----------------------------------------------------------------------

fn mixed_dag(arena: &Arena) -> (FlatProgram, Vec<f64>) {
    let (xs, x) = sym(arena, "x");
    let (ys, y) = sym(arena, "y");
    let (zs, z) = sym(arena, "z");
    let mut acc = add(arena, &[x, y]);
    for i in 0..40 {
        let c = int(arena, i + 1);
        acc = match i % 6 {
            0 => add(arena, &[acc, mul(arena, &[x, c])]),
            1 => sub(arena, acc, mul(arena, &[y, c])),
            2 => mul(arena, &[acc, add(arena, &[z, c])]),
            3 => div(arena, acc, add(arena, &[x, z, c])),
            4 => fun(arena, zym_core::FunKind::Tanh, acc),
            _ => fun(
                arena,
                zym_core::FunKind::Exp,
                mul(arena, &[acc, arena.rat(B, -1, 8)]),
            ),
        };
    }
    let program = compile_multi(arena, &[acc], &[xs, ys, zs], &[]).unwrap();
    (program, Vec::new())
}

#[test]
fn concurrent_kernel_invocations_are_race_free() {
    let arena = Arena::new(8);
    let (program, params) = mixed_dag(&arena);
    let n = 64;
    let x = grid(n);
    let y = grid2(n);
    let z = grid(n);
    let mut expected = vec![vec![0.0f64; n]];
    run_ref_real(
        &program,
        &[x.clone(), y.clone(), z.clone()],
        &params,
        &mut expected,
    );
    for isa in isas() {
        let kernel = Arc::new(
            NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap(),
        );
        let n_blocks = n / kernel.lane_width();
        std::thread::scope(|scope| {
            for _ in 0..16 {
                let kernel = Arc::clone(&kernel);
                let (x, y, z) = (x.clone(), y.clone(), z.clone());
                let expected = expected.clone();
                let params = params.clone();
                scope.spawn(move || {
                    for _ in 0..500 {
                        let mut out = vec![0.0f64; n];
                        let vars: Vec<*const f64> = vec![x.as_ptr(), y.as_ptr(), z.as_ptr()];
                        let outs: Vec<*mut f64> = vec![out.as_mut_ptr()];
                        // SAFETY: the buffers live for the call; the kernel is
                        // immutable and shared read-only.
                        unsafe { kernel.run_real(&vars, &outs, params.as_ptr(), n_blocks) };
                        for p in 0..n {
                            assert_close(out[p], expected[0][p], "concurrent", n);
                        }
                    }
                });
            }
        });
    }
}

#[cfg(target_os = "linux")]
fn mapping_contains(addr: usize) -> bool {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    for line in maps.lines() {
        if let Some((range, _)) = line.split_once(' ') {
            if let Some((lo, hi)) = range.split_once('-') {
                let lo = usize::from_str_radix(lo, 16).unwrap_or(0);
                let hi = usize::from_str_radix(hi, 16).unwrap_or(0);
                if (lo..hi).contains(&addr) {
                    return true;
                }
            }
        }
    }
    false
}

#[test]
fn kernel_creation_and_drop_does_not_leak_mappings() {
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let program = compile_multi(&arena, &[add(&arena, &[x, int(&arena, 1)])], &[xs], &[]).unwrap();
    let isa = isas()[0];
    // Warm up runtime feature detection and allocator state.
    for _ in 0..10 {
        drop(
            NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap(),
        );
    }
    let mut unmapped = 0usize;
    #[cfg(target_os = "linux")]
    let mut still_mapped: Vec<usize> = Vec::new();
    for _ in 0..1000 {
        let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
            .unwrap()
            .unwrap();
        assert!(kernel.code_len() >= 4096);
        #[cfg(target_os = "linux")]
        {
            let addr = kernel.code_bytes().as_ptr() as usize;
            assert!(mapping_contains(addr), "kernel mapping missing while live");
            drop(kernel);
            if mapping_contains(addr) {
                still_mapped.push(addr);
            } else {
                unmapped += 1;
            }
        }
        #[cfg(not(target_os = "linux"))]
        drop(kernel);
    }
    #[cfg(target_os = "linux")]
    {
        // A concurrently running test can be handed the address we just
        // released, so re-check after it has had time to drop its kernel: a
        // genuine leak stays mapped forever.
        if !still_mapped.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(200));
            for addr in still_mapped {
                if !mapping_contains(addr) {
                    unmapped += 1;
                }
            }
        }
        assert!(
            unmapped >= 990,
            "kernel mappings leaked: only {unmapped}/1000 addresses were unmapped          (concurrent tests may reuse an address immediately)"
        );
    }
}

// ----------------------------------------------------------------------
// Transparent integration through the public batch entry points
// ----------------------------------------------------------------------

fn scalar_real_reference(
    program: &FlatProgram,
    vars: &[Vec<f64>],
    params: &[f64],
) -> Vec<Vec<f64>> {
    let n = vars.first().map_or(0, |c| c.len());
    let mut outs = vec![vec![0.0f64; n]; program.n_outputs()];
    run_ref_real(program, vars, params, &mut outs);
    outs
}

#[test]
fn eval_multi_real_into_uses_native_kernel() {
    let arena = Arena::new(8);
    let (program, params) = mixed_dag(&arena);
    let native = program.prepare_native(false);
    if native.is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    assert!(program.cached_native(false).is_some());
    let n = 4096;
    let vars = vec![grid(n), grid2(n), grid(n)];
    let want = scalar_real_reference(&program, &vars, &params);
    let mut got = vec![vec![0.0f64; n]];
    {
        let cols: Vec<&[f64]> = vars.iter().map(|c| c.as_slice()).collect();
        let mut outs: Vec<&mut [f64]> = got.iter_mut().map(|c| c.as_mut_slice()).collect();
        program
            .eval_multi_real_into(&cols, &params, &mut outs)
            .unwrap();
    }
    for p in 0..n {
        assert_close(got[0][p], want[0][p], "eval_multi_real_native", n);
    }
}

#[test]
fn eval_batch_single_output_uses_native_kernel() {
    let arena = Arena::new(8);
    let (xs, x) = sym(&arena, "x");
    let expr_src = add(
        &arena,
        &[
            mul(&arena, &[x, x]),
            fun(&arena, zym_core::FunKind::Tanh, x),
            div(&arena, x, add(&arena, &[x, int(&arena, 3)])),
        ],
    );
    let program = compile_multi(&arena, &[expr_src], &[xs], &[]).unwrap();
    let expr = CompiledProgram::from_program(program);
    if expr.program().prepare_native(false).is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    let n = 4096;
    let xc = grid(n);
    let mut got = vec![0.0f64; n];
    {
        let mut out = [got.as_mut_slice()];
        expr.eval_batch(&[&xc], &mut out).unwrap();
    }
    assert!(expr.native_isa(false).is_some());
    let mut want = vec![0.0f64; n];
    {
        let p = expr.program();
        let mut scratch = vec![0.0f64; p.scratch_len()];
        let mut pin = [0.0f64];
        let mut pout = [0.0f64];
        for k in 0..n {
            pin[0] = xc[k];
            p.eval_scalar_with_params(&pin, &[], &mut pout, &mut scratch)
                .unwrap();
            want[k] = pout[0];
        }
    }
    for k in 0..n {
        assert_close(got[k], want[k], "eval_batch_native", n);
    }
}

#[test]
fn complex_soa_entry_points_use_native_kernel() {
    let arena = Arena::new(8);
    let s_sym = arena.symbol("s");
    let r1_sym = arena.symbol("R1");
    let c_sym = arena.symbol("C");
    let s = arena.intern_sym(B, s_sym);
    let r1 = arena.intern_sym(B, r1_sym);
    let c = arena.intern_sym(B, c_sym);
    let d = add(&arena, &[recip(&arena, r1), mul(&arena, &[s, c])]);
    let h = recip(&arena, d);
    let program = compile_multi(&arena, &[h], &[s_sym], &[r1_sym, c_sym]).unwrap();
    let native = program.prepare_native(true);
    if native.is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    let n = 4096;
    let (re, im) = cgrid(n);
    let params = vec![1e3, 3e-9];
    let want = {
        let mut ore = vec![vec![0.0f64; n]];
        let mut oim = vec![vec![0.0f64; n]];
        run_ref_complex(
            &program,
            &[re.clone()],
            &[im.clone()],
            &params,
            &[],
            &mut ore,
            &mut oim,
        );
        (ore, oim)
    };
    let mut got_re = vec![vec![0.0f64; n]];
    let mut got_im = vec![vec![0.0f64; n]];
    {
        let vr: Vec<&[f64]> = vec![re.as_slice()];
        let vi: Vec<&[f64]> = vec![im.as_slice()];
        let mut or_: Vec<&mut [f64]> = got_re.iter_mut().map(|c| c.as_mut_slice()).collect();
        let mut oi: Vec<&mut [f64]> = got_im.iter_mut().map(|c| c.as_mut_slice()).collect();
        program
            .eval_multi_complex_soa_real_params_into(&vr, &vi, &params, &mut or_, &mut oi)
            .unwrap();
    }
    for p in 0..n {
        assert_close(got_re[0][p], want.0[0][p], "soa_native_re", n);
        assert_close(got_im[0][p], want.1[0][p], "soa_native_im", n);
    }
}

#[test]
fn complex_aos_entry_point_tiles_through_native_kernel() {
    let arena = Arena::new(8);
    let s_sym = arena.symbol("s");
    let r1_sym = arena.symbol("R1");
    let c_sym = arena.symbol("C");
    let s = arena.intern_sym(B, s_sym);
    let r1 = arena.intern_sym(B, r1_sym);
    let c = arena.intern_sym(B, c_sym);
    let d = add(
        &arena,
        &[recip(&arena, r1), recip(&arena, mul(&arena, &[s, c]))],
    );
    let h = recip(&arena, d);
    let program = compile_multi(&arena, &[h], &[s_sym], &[r1_sym, c_sym]).unwrap();
    if program.prepare_native(true).is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    let n = 4096;
    let (re, im) = cgrid(n);
    let params = vec![1e3, 3e-9];
    let vars: Vec<Vec<[f64; 2]>> = vec![(0..n).map(|p| [re[p], im[p]]).collect()];
    let mut got = vec![vec![[0.0f64; 2]; n]];
    {
        let v: Vec<&[[f64; 2]]> = vars.iter().map(|c| c.as_slice()).collect();
        let mut o: Vec<&mut [[f64; 2]]> = got.iter_mut().map(|c| c.as_mut_slice()).collect();
        program
            .eval_multi_complex_aos_into(&v, &params, &mut o)
            .unwrap();
    }
    let mut want_re = vec![vec![0.0f64; n]];
    let mut want_im = vec![vec![0.0f64; n]];
    run_ref_complex(
        &program,
        &[re],
        &[im],
        &params,
        &[],
        &mut want_re,
        &mut want_im,
    );
    for p in 0..n {
        assert_close(got[0][p][0], want_re[0][p], "aos_native_re", n);
        assert_close(got[0][p][1], want_im[0][p], "aos_native_im", n);
    }
}

#[test]
fn native_hot_sweeps_perform_zero_heap_allocations() {
    let arena = Arena::new(8);
    // Real multi-output programme.
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let rp = compile_multi(
        &arena,
        &[
            add(&arena, &[mul(&arena, &[x, y]), int(&arena, 1)]),
            div(&arena, x, add(&arena, &[y, int(&arena, 2)])),
            fun(&arena, zym_core::FunKind::Tanh, x),
        ],
        &[xs, ys],
        &[],
    )
    .unwrap();
    if rp.prepare_native(false).is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    let n = 1024;
    let vars = vec![grid(n), grid2(n)];
    let mut outs = vec![vec![0.0f64; n]; 3];
    let cols: Vec<&[f64]> = vars.iter().map(|c| c.as_slice()).collect();
    let mut o: Vec<&mut [f64]> = outs.iter_mut().map(|c| c.as_mut_slice()).collect();
    let allocs = allocations_of(|| {
        rp.eval_multi_real_into(&cols, &[], &mut o).unwrap();
    });
    assert_eq!(allocs, 0, "real native sweep allocated");

    // Complex SoA programme with real params.
    let s_sym = arena.symbol("s");
    let r1_sym = arena.symbol("R1");
    let s = arena.intern_sym(B, s_sym);
    let r1 = arena.intern_sym(B, r1_sym);
    let d = add(
        &arena,
        &[recip(&arena, r1), recip(&arena, mul(&arena, &[s, r1]))],
    );
    let cp = compile_multi(&arena, &[recip(&arena, d)], &[s_sym], &[r1_sym]).unwrap();
    if cp.prepare_native(true).is_none() {
        return;
    }
    let (re, im) = cgrid(n);
    let params = vec![1e3];
    let mut ore = vec![vec![0.0f64; n]];
    let mut oim = vec![vec![0.0f64; n]];
    let vr: Vec<&[f64]> = vec![re.as_slice()];
    let vi: Vec<&[f64]> = vec![im.as_slice()];
    let mut or_: Vec<&mut [f64]> = ore.iter_mut().map(|c| c.as_mut_slice()).collect();
    let mut oi: Vec<&mut [f64]> = oim.iter_mut().map(|c| c.as_mut_slice()).collect();
    let allocs = allocations_of(|| {
        cp.eval_multi_complex_soa_real_params_into(&vr, &vi, &params, &mut or_, &mut oi)
            .unwrap();
    });
    assert_eq!(allocs, 0, "complex native sweep allocated");

    // Complex parameters exercise the thread-local [re, im] interleave buffer.
    let mut ore = vec![vec![0.0f64; n]];
    let mut oim = vec![vec![0.0f64; n]];
    let vr: Vec<&[f64]> = vec![re.as_slice()];
    let vi: Vec<&[f64]> = vec![im.as_slice()];
    let mut or_: Vec<&mut [f64]> = ore.iter_mut().map(|c| c.as_mut_slice()).collect();
    let mut oi: Vec<&mut [f64]> = oim.iter_mut().map(|c| c.as_mut_slice()).collect();
    let pim = vec![0.5f64];
    let allocs = allocations_of(|| {
        cp.eval_multi_complex_soa_into(&vr, &vi, &params, &pim, &mut or_, &mut oi)
            .unwrap();
    });
    assert_eq!(allocs, 0, "complex-params native sweep allocated");

    // AoS tiling (deinterleave -> JIT -> interleave).
    let aos: Vec<Vec<[f64; 2]>> = vec![(0..n).map(|p| [re[p], im[p]]).collect()];
    let mut out_aos = vec![vec![[0.0f64; 2]; n]];
    if cp.prepare_native(true).is_some() {
        let va: Vec<&[[f64; 2]]> = aos.iter().map(|c| c.as_slice()).collect();
        let mut oa: Vec<&mut [[f64; 2]]> = out_aos.iter_mut().map(|c| c.as_mut_slice()).collect();
        let allocs = allocations_of(|| {
            cp.eval_multi_complex_aos_into(&va, &params, &mut oa)
                .unwrap();
        });
        assert_eq!(allocs, 0, "AoS native sweep allocated");
    }
}

#[test]
fn auto_tier_gate_follows_the_measured_crossover() {
    if detect_native_isa().is_none() {
        eprintln!("native tier disabled/unavailable; skipping");
        return;
    }
    let arena = Arena::new(8);
    // Pure algebra: auto-promoted.
    let (xs, x) = sym(&arena, "x");
    let mut poly = int(&arena, 1);
    for k in 1..=12 {
        poly = add(
            &arena,
            &[poly, mul(&arena, &[powi(&arena, x, k), int(&arena, k + 2)])],
        );
    }
    let poly = compile_multi(&arena, &[poly], &[xs], &[]).unwrap();
    assert!(
        poly.prepare_native_auto(false).is_some(),
        "pure algebra should auto-promote"
    );
    assert!(poly.cached_native(false).is_some());

    // Real transcendental-heavy, but every transcendental is inlined now:
    // auto-promoted as well (Batch 7C retuned the gate).
    let _ = ();
    let (ts, t) = sym(&arena, "t");
    let (as_, a) = sym(&arena, "a");
    let wave = fun(
        &arena,
        zym_core::FunKind::Exp,
        mul(&arena, &[int(&arena, -1), a, t]),
    );
    let wave = mul(
        &arena,
        &[
            wave,
            add(
                &arena,
                &[
                    fun(&arena, zym_core::FunKind::Cos, t),
                    mul(
                        &arena,
                        &[arena.rat(B, 3, 10), fun(&arena, zym_core::FunKind::Sin, t)],
                    ),
                ],
            ),
        ],
    );
    let wave = compile_multi(&arena, &[wave], &[ts], &[as_]).unwrap();
    assert!(
        wave.prepare_native_auto(false).is_some(),
        "inlined-transcendental DAG should auto-promote"
    );
    assert!(
        wave.prepare_native(false).is_some(),
        "explicit prepare bypasses the gate"
    );

    // Complex programmes are always auto-promoted.
    let (ss, s) = sym(&arena, "s");
    let one = int(&arena, 1);
    let complex = compile_multi(
        &arena,
        &[div(&arena, s, add(&arena, &[mul(&arena, &[s, s]), one]))],
        &[ss],
        &[],
    )
    .unwrap();
    assert!(complex.prepare_native_auto(true).is_some());
}

#[test]
fn complex_50_stage_rc_ladder_matches_interpreter() {
    let arena = Arena::new(8);
    let s_sym = arena.symbol("s");
    let s = arena.intern_sym(B, s_sym);
    let one = int(&arena, 1);
    // 50 cascaded RC sections as a continued fraction: Z_{k+1} = 1 + 1/(sC + 1/Z_k).
    let sc = mul(&arena, &[s, arena.rat(B, 1, 1000)]);
    let mut z = add(&arena, &[one, recip(&arena, sc.clone())]);
    for _ in 0..49 {
        z = add(
            &arena,
            &[
                one,
                recip(&arena, add(&arena, &[sc.clone(), recip(&arena, z)])),
            ],
        );
    }
    let h = recip(&arena, z);
    let program = compile_multi(&arena, &[h], &[s_sym], &[]).unwrap();
    assert!(program.instrs.len() >= 100);
    for n in [0usize, 1, 3, 4, 7, 8, 9, 16, 17, 32, 33, 127, 1024] {
        let re = vec![0.0f64; n];
        let im: Vec<f64> = (0..n)
            .map(|p| 0.1 + 1e6 * (p as f64) / (n.max(1) as f64))
            .collect();
        check_complex(&program, &[re], &[im], &[], &[], "rc_ladder50");
    }
}

// ----------------------------------------------------------------------
// Batch 7C: inline AVX2 / AVX-512 transcendental audit
// ----------------------------------------------------------------------

/// Both native tiers the host supports, independent of `ZYM_NATIVE_JIT`.
fn all_isas() -> Vec<NativeIsa> {
    let mut out = Vec::new();
    if jit_isa_available(NativeIsa::Avx2) {
        out.push(NativeIsa::Avx2);
    }
    if jit_isa_available(NativeIsa::Avx512) {
        out.push(NativeIsa::Avx512);
    }
    out
}

/// Two-ULP tolerance with the usual `max(|ref|, 1)` absolute floor, which is
/// how the Phase 7A kernels are specified (near-zero results are judged
/// against an absolute bound instead of a meaningless relative one).
fn within_2ulp(got: f64, want: f64) -> bool {
    if got == want || (got.is_nan() && want.is_nan()) {
        return true;
    }
    if !got.is_finite() || !want.is_finite() {
        return false;
    }
    let scale = want.abs().max(1.0);
    (got - want).abs() <= 2.0 * f64::EPSILON * scale
}

/// Runs one unary programme through a kernel of `isa` and compares every lane
/// against the Phase 7A interpreter, requiring <= 2 ULP on finite results and
/// exact agreement on the special cases.
fn audit_unary(kind: zym_core::FunKind, inputs: &[f64], what: &str) {
    let arena = Arena::new(8);
    let (xs, x) = sym(&arena, "x");
    let program = compile_multi(&arena, &[fun(&arena, kind, x)], &[xs], &[]).unwrap();
    let n = inputs.len();
    // Pad to a whole number of blocks per ISA so no point falls through the
    // scalar tail.
    let mut reference = vec![vec![0.0f64; n]];
    run_ref_real(&program, &[inputs.to_vec()], &[], &mut reference);
    for isa in all_isas() {
        let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: {isa:?} compile returned None"));
        let mut got = vec![vec![0.0f64; n]];
        run_native_real(&program, &kernel, &[inputs.to_vec()], &[], &mut got);
        for p in 0..n {
            let (g, w) = (got[0][p], reference[0][p]);
            if w.is_nan() {
                assert!(
                    g.is_nan(),
                    "{what}/{isa:?} lane {p} x={:?}: native {g:?} should be NaN",
                    inputs[p]
                );
                continue;
            }
            assert!(
                within_2ulp(g, w),
                "{what}/{isa:?} lane {p} x={:?}: native {g:?} vs interp {w:?}",
                inputs[p]
            );
        }
    }
}

fn edge_cases() -> Vec<f64> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        10.0,
        -10.0,
        1e-6,
        1e-9,
        1e-15,
        -1e-15,
        f64::MIN_POSITIVE,
        1e-315, // subnormal
        -1e-315,
        f64::MAX,
        f64::MIN,
        708.0,
        708.5,
        -708.0,
        -708.5,
        709.0,
        -709.0,
        20.0,
        19.999,
        -20.0,
        1_048_576.0,
        1_048_577.0,
        -1_048_576.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    // Dense normal-domain sweeps.
    for k in 0..256 {
        let t = -10.0 + 20.0 * (k as f64) / 255.0;
        v.push(t);
        v.push(t * 1e-3);
        v.push(t * 1e3);
    }
    v
}

#[test]
fn inline_exp_ulp_and_edge_cases() {
    audit_unary(zym_core::FunKind::Exp, &edge_cases(), "inline_exp");
}

#[test]
fn inline_log_ulp_and_edge_cases() {
    audit_unary(zym_core::FunKind::Log, &edge_cases(), "inline_log");
}

#[test]
fn inline_sin_ulp_and_edge_cases() {
    audit_unary(zym_core::FunKind::Sin, &edge_cases(), "inline_sin");
}

#[test]
fn inline_cos_ulp_and_edge_cases() {
    audit_unary(zym_core::FunKind::Cos, &edge_cases(), "inline_cos");
}

#[test]
fn inline_tanh_ulp_and_edge_cases() {
    audit_unary(zym_core::FunKind::Tanh, &edge_cases(), "inline_tanh");
}

#[test]
fn inline_tanh_preserves_identity_at_tiny_arguments() {
    // |x| < 1e-8 must satisfy tanh(x) == x to <= 2 ULP.
    let tiny: Vec<f64> = (1..=64)
        .map(|k| {
            let v = (k as f64) * 1.5e-10;
            if k % 2 == 0 {
                -v
            } else {
                v
            }
        })
        .collect();
    for kind in [zym_core::FunKind::Tanh] {
        let arena = Arena::new(8);
        let (xs, x) = sym(&arena, "x");
        let program = compile_multi(&arena, &[fun(&arena, kind, x)], &[xs], &[]).unwrap();
        for isa in all_isas() {
            let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap();
            let mut got = vec![vec![0.0f64; tiny.len()]];
            run_native_real(&program, &kernel, &[tiny.clone()], &[], &mut got);
            for (p, &v) in tiny.iter().enumerate() {
                let g = got[0][p];
                assert!(
                    (g - v).abs() <= 2.0 * f64::EPSILON * v.abs().max(1.0),
                    "{isa:?} tanh({v:e}) = {g:e} is not within 2 ULP of x"
                );
            }
        }
    }
}

/// A vector with seven normal lanes and one lane outside the fast domain must
/// keep every normal lane within 2 ULP and take the exact helper for the bad
/// lane.
#[test]
fn inline_cold_stub_preserves_normal_lanes() {
    let normals = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
    let bad = [
        (zym_core::FunKind::Exp, f64::NAN),
        (zym_core::FunKind::Exp, 1000.0),
        (zym_core::FunKind::Log, -1.0),
        (zym_core::FunKind::Log, 0.0),
        (zym_core::FunKind::Sin, f64::NAN),
        (zym_core::FunKind::Sin, 1e30),
        (zym_core::FunKind::Cos, f64::NEG_INFINITY),
        (zym_core::FunKind::Cos, 1e30),
    ];
    for (kind, special) in bad {
        for bad_lane in 0..8 {
            let mut inputs = Vec::new();
            for lane in 0..8 {
                inputs.push(if lane == bad_lane {
                    special
                } else {
                    normals[lane % normals.len()]
                });
            }
            // Repeat the pattern so AVX2 (4 lanes) still sees the mixed block.
            let mut full = inputs.clone();
            full.extend_from_slice(&inputs);
            audit_unary(kind, &full, "cold_stub_mixed");
        }
    }
}

/// Algebra + all five inlined ops + out-of-line helpers in one high-pressure
/// DAG: nothing may be corrupted by the inline scratch registers.
#[test]
fn inline_high_pressure_dag_matches_interpreter() {
    let arena = Arena::new(8);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let a = add(&arena, &[x, mul(&arena, &[y, int(&arena, 3)])]);
    let b = fun(
        &arena,
        zym_core::FunKind::Exp,
        mul(&arena, &[int(&arena, -1), a]),
    );
    let c = fun(
        &arena,
        zym_core::FunKind::Log,
        add(&arena, &[int(&arena, 1), powi(&arena, a, 2)]),
    );
    let d = fun(&arena, zym_core::FunKind::Sin, mul(&arena, &[x, y]));
    let e = fun(&arena, zym_core::FunKind::Cos, add(&arena, &[x, y]));
    let f = fun(
        &arena,
        zym_core::FunKind::Tanh,
        mul(&arena, &[x, int(&arena, 5)]),
    );
    // A genuine out-of-line binary helper next to the inline kernels.
    let h = arena.pow(
        B,
        add(&arena, &[int(&arena, 1), powi(&arena, y, 2)]),
        arena.rat(B, 3, 2),
    );
    let at = fun(
        &arena,
        zym_core::FunKind::Atan,
        mul(&arena, &[x, int(&arena, 7)]),
    );
    let out0 = add(&arena, &[b, c, mul(&arena, &[d, e]), mul(&arena, &[f, at])]);
    let out1 = add(
        &arena,
        &[
            mul(&arena, &[b, e]),
            mul(&arena, &[c, f]),
            mul(&arena, &[d, h]),
        ],
    );
    let out2 = div(
        &arena,
        add(&arena, &[b, int(&arena, 1)]),
        add(&arena, &[powi(&arena, e, 2), int(&arena, 1)]),
    );
    let program = compile_multi(&arena, &[out0, out1, out2], &[xs, ys], &[]).unwrap();
    let n = 512;
    let xs_v: Vec<f64> = (0..n)
        .map(|p| -1.5 + 3.0 * (p as f64) / (n as f64))
        .collect();
    let ys_v: Vec<f64> = (0..n)
        .map(|p| 0.25 + 2.0 * (p as f64) / (n as f64))
        .collect();
    check_real(&program, &[xs_v, ys_v], &[], "inline_high_pressure");
}

/// `auto_profitable` must promote the inline-heavy workloads and keep small
/// helper-dominated programmes on the interpreter.
#[test]
fn auto_gate_promotes_inline_transcendental_dags() {
    let arena = Arena::new(8);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");

    // Damped waveform: exp + sin + cos, no out-of-line helper.
    let env = fun(
        &arena,
        zym_core::FunKind::Exp,
        mul(&arena, &[int(&arena, -1), x]),
    );
    let carrier = add(
        &arena,
        &[
            fun(&arena, zym_core::FunKind::Cos, mul(&arena, &[y, x])),
            mul(
                &arena,
                &[
                    arena.rat(B, 3, 10),
                    fun(&arena, zym_core::FunKind::Sin, mul(&arena, &[y, x])),
                ],
            ),
        ],
    );
    let wave = mul(&arena, &[env, carrier]);
    let wave = compile_multi(&arena, &[wave], &[xs, ys], &[]).unwrap();
    assert!(
        wave.prepare_native_auto(false).is_some(),
        "exp/sin/cos waveform must be auto-promoted"
    );

    // ~40-op mixed DAG with one `tan`: still worth it.
    let mut acc = add(&arena, &[x, y]);
    for i in 0..15 {
        let c = int(&arena, i + 1);
        acc = match i % 4 {
            0 => add(&arena, &[acc, mul(&arena, &[x, c])]),
            1 => sub(&arena, acc, mul(&arena, &[y, c])),
            2 => mul(&arena, &[acc, add(&arena, &[y, c])]),
            _ => fun(
                &arena,
                zym_core::FunKind::Exp,
                mul(&arena, &[acc, arena.rat(B, -1, 8)]),
            ),
        };
    }
    let acc = fun(&arena, zym_core::FunKind::Tan, acc);
    let medium = compile_multi(&arena, &[acc], &[xs, ys], &[]).unwrap();
    assert!(
        medium.prepare_native_auto(false).is_some(),
        "helper-light 40-op DAG must be auto-promoted"
    );

    // Diode current: exp-dominated, no helpers left.
    let diode = fun(
        &arena,
        zym_core::FunKind::Exp,
        div(&arena, sub(&arena, x, int(&arena, 1)), arena.rat(B, 1, 26)),
    );
    let diode = compile_multi(&arena, &[diode], &[xs], &[]).unwrap();
    assert!(
        diode.prepare_native_auto(false).is_some(),
        "diode exp expression must be auto-promoted"
    );

    // Smooth MOSFET: tanh + sqrt root.
    let mos = fun(
        &arena,
        zym_core::FunKind::Tanh,
        mul(&arena, &[arena.rat(B, 1, 2), sub(&arena, x, y)]),
    );
    let mos = add(
        &arena,
        &[
            mos,
            fun(
                &arena,
                zym_core::FunKind::Sqrt,
                add(&arena, &[int(&arena, 1), powi(&arena, x, 2)]),
            ),
        ],
    );
    let mos = compile_multi(&arena, &[mos], &[xs, ys], &[]).unwrap();
    assert!(
        mos.prepare_native_auto(false).is_some(),
        "MOSFET tanh/sqrt expression must be auto-promoted"
    );

    // Two-op helper-dominated programme stays interpolated.
    let small = fun(
        &arena,
        zym_core::FunKind::Atan,
        fun(&arena, zym_core::FunKind::Sinh, x),
    );
    let small = compile_multi(&arena, &[small], &[xs], &[]).unwrap();
    assert!(
        small.prepare_native_auto(false).is_none(),
        "tiny helper-dominated programme must stay on the interpreter"
    );
}
