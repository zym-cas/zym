//! Tier-1 SoA batch evaluators.
//!
//! * `wide::f64x4` portable 4-lane kernel;
//! * runtime-dispatched AVX2 + FMA kernel on `x86_64` (`_mm256_fmadd_pd` for
//!   `FmaAcc`) that evaluates 32 points per instruction visit (four independent
//!   8-lane groups) so the per-opcode dispatch branch is amortized over 4x
//!   more work — this is what keeps long programs like the 525-instruction
//!   shared-pair DAG from being dominated by branch mispredictions;
//! * a persistent process-wide worker pool (width taken from Rayon, so
//!   `RAYON_NUM_THREADS` is honoured) that partitions `PAR_CHUNK = 4096`
//!   columns for `n_pts >= 8192`, with one thread-local scratch block per
//!   worker (zero allocations). Workers spin briefly between jobs because
//!   waking parked threads costs ~60 us each on WSL2, which would dominate a
//!   sub-millisecond batch.
//!
//! Inputs are column-major SoA: `inputs[var][point]`. Since Phase 7A the
//! transcendental ops run through [`crate::simd_math`] (AVX2+FMA and portable
//! `wide::f64x4` kernels with lane-wise cold fallbacks), so both native
//! kernels differ from scalar `libm` by a few ULP while `wasm32` keeps the
//! scalar fallbacks to bound the artifact size.
//!
//! ## Multi-output batches (Phase 6C.1)
//!
//! [`eval_multi_real_into`], [`eval_multi_complex_soa_into`] and
//! [`eval_multi_complex_aos_into`] evaluate every output of a fused
//! [`FlatProgram`] in one pass. Scalar `params` are broadcast per tile from a
//! caller-supplied slice, so a component-value sweep reuses one immutable
//! programme. Points are processed in [`L1_TILE_PTS`]-point tiles (64 points
//! exactly matches the 32-point AVX2 stride, so full tiles never take the
//! scalar tail) and large batches are split into cache-line-aligned chunks
//! ([`MULTI_CHUNK_PTS`], a multiple of 32) dispatched on `zym_core`'s
//! persistent spin pool.

use std::cell::RefCell;

use smallvec::SmallVec;
use wide::{f64x4, CmpEq};

use crate::interp::{hypot2_complex, hypot2_f64, logsumexp2_complex, logsumexp2_f64};
use crate::ir::{eval_unary_f64, powi_f64, FlatProgram, Instr8, Opcode};
use crate::JitError;

/// Column chunk size handed to one worker. Smaller chunks balance the
/// transcendental-heavy medium batch across all cores; 1024 won the p4.2
/// A/B (2048/3072/4096/8192/16384) for both 65k and 1M points.
pub const PAR_CHUNK: usize = 1024;
/// Minimum point count before the batch is parallelized.
pub const PARALLEL_MIN_PTS: usize = 8192;
/// Minimum point count for the Tier-1 SIMD path in the facade.
pub const SIMD_MIN_PTS: usize = 4;

/// Points evaluated per AVX2 instruction visit (four independent 8-lane
/// groups). The scratch stride matches so the scalar tail can reuse lane 0 of
/// every slot.
const AVX2_UNROLL: usize = 4;

/// One-shot batches at or above this size lazily compile a native kernel.
/// Sessions compile eagerly at creation (from 64 points), so tiny interactive
/// calls never pay the ~15-100 us `mmap`/emit cost.
pub const NATIVE_MIN_PTS: usize = 2048;

#[inline]
fn ensure_native(program: &FlatProgram, complex: bool, n_pts: usize) {
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    {
        if n_pts >= NATIVE_MIN_PTS {
            let _ = program.prepare_native_auto(complex);
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    )))]
    {
        let _ = (program, complex, n_pts);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
thread_local! {
    /// Reused interleaved `[re, im]` parameter buffer for the native kernel.
    static NATIVE_PARAMS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with a pointer to the native parameter layout: real scalars, or
/// interleaved `[re, im]` pairs when both planes are present.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
fn with_native_params<R>(params: ParamPlanes<'_>, f: impl FnOnce(*const f64, bool) -> R) -> R {
    let complex = params.im.len() == params.re.len();
    if complex {
        NATIVE_PARAMS.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            buf.reserve(params.re.len() * 2);
            for j in 0..params.re.len() {
                buf.push(params.re[j]);
                buf.push(params.im[j]);
            }
            f(buf.as_ptr(), true)
        })
    } else {
        f(params.re.as_ptr(), false)
    }
}

/// One 64-byte cache line of scratch. Keeping the block aligned means every
/// 32-byte AVX2 load/store of a point group stays inside one cache line.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct ScratchLine(
    // Read and written through the raw f64 view in `with_scratch`.
    #[allow(dead_code)] [f64; 8],
);

thread_local! {
    /// `num_slots * AVX2_UNROLL` cache lines per worker. The unrolled AVX2
    /// kernel uses stride 32 f64s, the 4-lane kernel stride 4, and scalar
    /// tails lane 0 of each slot.
    static SCRATCH: RefCell<Vec<ScratchLine>> = const { RefCell::new(Vec::new()) };
}

fn with_scratch<R>(slots: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let lines = slots.saturating_mul(AVX2_UNROLL);
        if buf.len() < lines {
            buf.resize(lines, ScratchLine([0.0; 8]));
        }
        let n = lines * 8;
        // SAFETY: `ScratchLine` is `repr(align(64))` over exactly eight f64s,
        // so the allocation is a contiguous, 64-byte-aligned f64 block.
        let scratch = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<f64>(), n) };
        f(scratch)
    })
}

fn validate_batch(
    program: &FlatProgram,
    inputs: &[&[f64]],
    outputs: &[&mut [f64]],
) -> Result<usize, JitError> {
    program.validate()?;
    if inputs.len() != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: inputs.len(),
        });
    }
    if outputs.len() != program.output_slots.len() {
        return Err(JitError::OutputMismatch {
            expected: program.output_slots.len(),
            got: outputs.len(),
        });
    }
    if !program.complex_consts.is_empty() {
        return Err(JitError::UnsupportedOp {
            op: "complex constant in the real SIMD evaluator",
        });
    }
    reject_params(program)?;
    let n_pts = inputs
        .iter()
        .map(|c| c.len())
        .chain(outputs.iter().map(|c| c.len()))
        .max()
        .unwrap_or(0);
    for (i, c) in inputs.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    for (i, c) in outputs.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    Ok(n_pts)
}

/// Inline capacity for the column-pointer tables. A programme with more
/// columns than this spills to the heap (correct, just not allocation-free).
pub const INLINE_COLS: usize = 16;

/// Output column pointers shared between the pool workers.
struct OutCols {
    ptrs: SmallVec<[*mut f64; INLINE_COLS]>,
}

/// Input column pointers shared between the pool workers.
struct VarPtrs {
    ptrs: SmallVec<[*const f64; INLINE_COLS]>,
}

impl OutCols {
    #[inline]
    fn as_slice(&self) -> &[*mut f64] {
        &self.ptrs
    }
}

impl VarPtrs {
    #[inline]
    fn as_slice(&self) -> &[*const f64] {
        &self.ptrs
    }
}

// SAFETY: the pointed-to columns are immutable for the whole call and every
// worker only reads disjoint point ranges of them.
unsafe impl Send for VarPtrs {}
unsafe impl Sync for VarPtrs {}

// SAFETY: every worker writes a disjoint point range of every column, and the
// ranges never overlap because `PAR_CHUNK` partitions `0..n_pts`.
unsafe impl Send for OutCols {}
unsafe impl Sync for OutCols {}

fn collect_cols(outputs: &mut [&mut [f64]]) -> OutCols {
    OutCols {
        ptrs: outputs.iter_mut().map(|o| o.as_mut_ptr()).collect(),
    }
}

/// Fails when a programme reads scalar `params` but the caller used an
/// evaluator that cannot supply them (they must use a `*_with_params` or
/// `eval_multi_*` entry point instead of silently reading garbage).
fn reject_params(program: &FlatProgram) -> Result<(), JitError> {
    if program.n_params == 0 {
        return Ok(());
    }
    Err(JitError::ParamMismatch {
        expected: program.n_params,
        got: 0,
    })
}

/// Evaluates a program over a SoA batch, choosing the 8-lane AVX2 kernel when
/// available and the portable 4-lane `wide` kernel otherwise.
pub fn eval_batch(
    program: &FlatProgram,
    inputs: &[&[f64]],
    outputs: &mut [&mut [f64]],
) -> Result<(), JitError> {
    let n_pts = validate_batch(program, inputs, outputs)?;
    if n_pts == 0 {
        return Ok(());
    }
    ensure_native(program, false, n_pts);
    let cols = collect_cols(outputs);
    let vars = VarPtrs {
        ptrs: inputs.iter().map(|c| c.as_ptr()).collect(),
    };
    if n_pts >= PARALLEL_MIN_PTS {
        // The persistent zym-core pool honours RAYON_NUM_THREADS and avoids
        // paying a parked-thread wake for every 4096-point chunk.
        let chunk = PAR_CHUNK;
        let n_chunks = n_pts.div_ceil(chunk);
        zym_core::for_each(n_chunks, |ci| {
            let start = ci * chunk;
            let end = (start + chunk).min(n_pts);
            with_scratch(program.scratch_len(), |scratch| {
                run_range(
                    program,
                    vars.as_slice(),
                    &[],
                    cols.as_slice(),
                    start,
                    end,
                    scratch,
                );
            });
        });
        return Ok(());
    }
    with_scratch(program.scratch_len(), |scratch| {
        run_range(
            program,
            vars.as_slice(),
            &[],
            cols.as_slice(),
            0,
            n_pts,
            scratch,
        );
    });
    Ok(())
}

/// Zero-allocation real multi-output evaluation with caller-owned pointer
/// tables (single-threaded).
///
/// Unlike [`eval_multi_real_into`], this entry point never builds an internal
/// pointer table (which can spill to the heap when a fused programme has more
/// than [`INLINE_COLS`] inputs or outputs). It is the hot path used by
/// compiled DC/Newton engines that evaluate a `W`-lane block hundreds of times.
///
/// `vars[v]` / `outs[k]` must point at `n_pts` contiguous `f64`s.
#[allow(clippy::too_many_arguments)]
pub fn eval_multi_real_ptrs_into(
    program: &FlatProgram,
    vars: &[*const f64],
    params: &[f64],
    outs: &[*mut f64],
    n_pts: usize,
) -> Result<(), JitError> {
    program.validate()?;
    if vars.len() != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: vars.len(),
        });
    }
    if params.len() != program.n_params {
        return Err(JitError::ParamMismatch {
            expected: program.n_params,
            got: params.len(),
        });
    }
    if outs.len() != program.output_slots.len() {
        return Err(JitError::OutputMismatch {
            expected: program.output_slots.len(),
            got: outs.len(),
        });
    }
    if !program.complex_consts.is_empty() {
        return Err(JitError::UnsupportedOp {
            op: "complex constant in the real multi-output evaluator",
        });
    }
    if n_pts == 0 {
        return Ok(());
    }
    ensure_native(program, false, n_pts);
    with_scratch(program.scratch_len(), |scratch| {
        run_range(program, vars, params, outs, 0, n_pts, scratch);
    });
    Ok(())
}

fn run_range(
    program: &FlatProgram,
    inputs: &[*const f64],
    params: &[f64],
    out: &[*mut f64],
    start: usize,
    end: usize,
    scratch: &mut [f64],
) {
    if end <= start {
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    {
        if let Some(kernel) = program.cached_native(false) {
            run_native_real(program, &kernel, inputs, params, out, start, end, scratch);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma_available() {
            // SAFETY: the feature check above guarantees the required CPU
            // features and `scratch` has room for stride-8 slots.
            unsafe { eval_range_avx2(program, inputs, params, out, start, end, scratch) };
            return;
        }
    }
    eval_range_wide4(program, inputs, params, out, start, end, scratch);
}

/// Native real-kernel chunk: full SIMD blocks through the JIT, the 0..lanes-1
/// tail points through the existing scalar SoA evaluator.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
fn run_native_real(
    program: &FlatProgram,
    kernel: &crate::x86_codegen::NativeKernel,
    inputs: &[*const f64],
    params: &[f64],
    out: &[*mut f64],
    start: usize,
    end: usize,
    scratch: &mut [f64],
) {
    let lanes = kernel.lane_width();
    let n_blocks = (end - start) / lanes;
    if n_blocks > 0 {
        if start == 0 {
            // Hot DC/Newton path: the caller's pointer tables already point
            // at point zero, so no offset copies or allocations are needed.
            // SAFETY: every block has `lanes` points inside the
            // caller-validated range, and each worker writes a disjoint chunk.
            unsafe { kernel.run_real(inputs, out, params.as_ptr(), n_blocks) };
        } else {
            let vars: SmallVec<[*const f64; INLINE_COLS]> =
                inputs.iter().map(|&c| unsafe { c.add(start) }).collect();
            let outs: SmallVec<[*mut f64; INLINE_COLS]> =
                out.iter().map(|&p| unsafe { p.add(start) }).collect();
            // SAFETY: every block has `lanes` points inside the
            // caller-validated range, and each worker writes a disjoint chunk.
            unsafe { kernel.run_real(&vars, &outs, params.as_ptr(), n_blocks) };
        }
    }
    let done = start + n_blocks * lanes;
    if end - done >= WIDE {
        eval_range_wide4(program, inputs, params, out, done, end, scratch);
    } else {
        for q in done..end {
            eval_point_soa(program, inputs, params, q, out, scratch, 1);
        }
    }
}

// ----------------------------------------------------------------------
// Portable 4-lane `wide` kernel
// ----------------------------------------------------------------------

const WIDE: usize = 4;

#[inline(always)]
fn load4(scratch: &[f64], slot: u16) -> f64x4 {
    let b = slot as usize * WIDE;
    f64x4::new([scratch[b], scratch[b + 1], scratch[b + 2], scratch[b + 3]])
}

#[inline(always)]
fn store4(scratch: &mut [f64], slot: u16, v: f64x4) {
    let b = slot as usize * WIDE;
    let a = v.to_array();
    scratch[b..b + 4].copy_from_slice(&a);
}

fn powi4(mut base: f64x4, k: i32) -> f64x4 {
    if k == 0 {
        return f64x4::splat(1.0);
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let mut acc = f64x4::splat(1.0);
    while e > 0 {
        if e & 1 == 1 {
            acc *= base;
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    if neg {
        f64x4::splat(1.0) / acc
    } else {
        acc
    }
}

fn unary4(op: Opcode, v: f64x4) -> f64x4 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::simd_math::wide4 as sm;
        match op {
            Opcode::Sin => return sm::sin(v),
            Opcode::Cos => return sm::cos(v),
            Opcode::Tan => return sm::tan(v),
            Opcode::Cot => return sm::cot(v),
            Opcode::Sec => return sm::sec(v),
            Opcode::Csc => return sm::csc(v),
            Opcode::Exp => return sm::exp(v),
            Opcode::Log => return sm::log(v),
            Opcode::Sinh => return sm::sinh(v),
            Opcode::Cosh => return sm::cosh(v),
            Opcode::Tanh => return sm::tanh(v),
            Opcode::Asin => return sm::asin(v),
            Opcode::Atan => return sm::atan(v),
            _ => {}
        }
    }
    let a = v.to_array();
    f64x4::new([
        eval_unary_f64(op, a[0]),
        eval_unary_f64(op, a[1]),
        eval_unary_f64(op, a[2]),
        eval_unary_f64(op, a[3]),
    ])
}

#[inline]
fn hypot2_wide4(a: f64x4, b: f64x4) -> f64x4 {
    let one = f64x4::splat(1.0);
    let zero = f64x4::splat(0.0);
    let nan_mask = a.is_nan() | b.is_nan();
    let ax = a.abs();
    let bx = b.abs();
    let hi = ax.max(bx);
    let lo = ax.min(bx);
    // Lift a zero denominator to one: `0 * sqrt(1 + 0)` is still zero while
    // avoiding the `0/0` NaN.
    // `f64x4::blend(mask, t, f)` selects `t` where the mask lane is set.
    let safe_hi = hi.cmp_eq(zero).blend(one, hi);
    let r = lo / safe_hi;
    let res = hi * (one + r * r).sqrt();
    // `inf/inf` would turn an all-infinite pair into NaN; the scalar kernel
    // returns `+inf` for every infinite input.
    let res = hi.is_finite().blend(res, f64x4::splat(f64::INFINITY));
    nan_mask.blend((a - a) + (b - b), res)
}

#[inline]
fn lse2_wide4(a: f64x4, b: f64x4) -> f64x4 {
    // Native build: vectorized `hi + log1p(exp(lo-hi))` with a lane-wise
    // scalar fallback for the non-finite Phase 6A.2 edge cases.
    #[cfg(not(target_arch = "wasm32"))]
    {
        return crate::simd_math::wide4::logsumexp2(a, b);
    }
    // Wasm keeps the scalar helper so the artifact does not grow.
    #[cfg(target_arch = "wasm32")]
    {
        let av = a.to_array();
        let bv = b.to_array();
        f64x4::new([
            crate::interp::logsumexp2_f64(av[0], bv[0]),
            crate::interp::logsumexp2_f64(av[1], bv[1]),
            crate::interp::logsumexp2_f64(av[2], bv[2]),
            crate::interp::logsumexp2_f64(av[3], bv[3]),
        ])
    }
}

/// `a^b`: vectorized on native, lane-wise libm on wasm.
fn powf_wide4(a: f64x4, b: f64x4) -> f64x4 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        return crate::simd_math::wide4::powf(a, b);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let av = a.to_array();
        let bv = b.to_array();
        f64x4::new([
            av[0].powf(bv[0]),
            av[1].powf(bv[1]),
            av[2].powf(bv[2]),
            av[3].powf(bv[3]),
        ])
    }
}

fn eval_range_wide4(
    program: &FlatProgram,
    inputs: &[*const f64],
    params: &[f64],
    out: &[*mut f64],
    start: usize,
    end: usize,
    scratch: &mut [f64],
) {
    let mut p = start;
    while p + WIDE <= end {
        for ins in &program.instrs {
            exec_wide4(program, ins, inputs, params, p, scratch);
        }
        for (o, &slot) in program.output_slots.iter().enumerate() {
            let a = load4(scratch, slot).to_array();
            // SAFETY: `p + WIDE <= end <= n_pts` and chunks are disjoint.
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), out[o].add(p), WIDE);
            }
        }
        p += WIDE;
    }
    if p < end {
        // Remaining 1..3 points: per-point scalar evaluation with stride 4.
        for q in p..end {
            eval_point_soa(program, inputs, params, q, out, scratch, WIDE);
        }
    }
}

fn exec_wide4(
    program: &FlatProgram,
    ins: &Instr8,
    inputs: &[*const f64],
    params: &[f64],
    p: usize,
    scratch: &mut [f64],
) {
    let dst = ins.dst;
    match ins.op_kind().expect("validated opcode") {
        Opcode::LoadInput => {
            // SAFETY: `p + 3 < n_pts` and every column is a caller-validated
            // f64 column of at least `n_pts` points.
            let col = inputs[ins.src0 as usize];
            let v = unsafe { std::slice::from_raw_parts(col.add(p), WIDE) };
            store4(scratch, dst, f64x4::new([v[0], v[1], v[2], v[3]]));
        }
        Opcode::LoadParam => {
            store4(scratch, dst, f64x4::splat(params[ins.src0 as usize]));
        }
        Opcode::LoadConst => {
            let v = program.consts[ins.src0 as usize];
            store4(scratch, dst, f64x4::splat(v));
        }
        Opcode::Add => {
            let v = load4(scratch, ins.src0) + load4(scratch, ins.src1);
            store4(scratch, dst, v);
        }
        Opcode::Sub => {
            let v = load4(scratch, ins.src0) - load4(scratch, ins.src1);
            store4(scratch, dst, v);
        }
        Opcode::Mul => {
            let v = load4(scratch, ins.src0) * load4(scratch, ins.src1);
            store4(scratch, dst, v);
        }
        Opcode::Div => {
            let v = load4(scratch, ins.src0) / load4(scratch, ins.src1);
            store4(scratch, dst, v);
        }
        Opcode::FmaAcc => {
            // `wide::f64x4::mul_add` lowers to scalar `f64::mul_add` on Wasm,
            // i.e. the exact software FMA. Use the plain multiply-add there;
            // native kernels keep the hardware FMA.
            #[cfg(target_arch = "wasm32")]
            let v = load4(scratch, ins.src0) * load4(scratch, ins.src1) + load4(scratch, dst);
            #[cfg(not(target_arch = "wasm32"))]
            let v = load4(scratch, ins.src0).mul_add(load4(scratch, ins.src1), load4(scratch, dst));
            store4(scratch, dst, v);
        }
        Opcode::Hypot2 => {
            let v = hypot2_wide4(load4(scratch, ins.src0), load4(scratch, ins.src1));
            store4(scratch, dst, v);
        }
        Opcode::LogSumExp2 => {
            let v = lse2_wide4(load4(scratch, ins.src0), load4(scratch, ins.src1));
            store4(scratch, dst, v);
        }
        Opcode::Powi => {
            let v = powi4(load4(scratch, ins.src0), ins.exponent() as i32);
            store4(scratch, dst, v);
        }
        Opcode::Powf => {
            store4(
                scratch,
                dst,
                powf_wide4(load4(scratch, ins.src0), load4(scratch, ins.src1)),
            );
        }
        op => {
            let v = unary4(op, load4(scratch, ins.src0));
            store4(scratch, dst, v);
        }
    }
}

/// Allocation-free per-point evaluation over SoA inputs. `stride` is the
/// scratch lane stride (4 or 8); lane 0 is the live value.
fn eval_point_soa(
    program: &FlatProgram,
    inputs: &[*const f64],
    params: &[f64],
    point: usize,
    out: &[*mut f64],
    scratch: &mut [f64],
    stride: usize,
) {
    for ins in &program.instrs {
        let dst = ins.dst as usize * stride;
        let s0 = ins.src0 as usize * stride;
        let s1 = ins.src1 as usize * stride;
        match ins.op_kind().expect("validated opcode") {
            // SAFETY: `point < n_pts` and every input column is long enough.
            Opcode::LoadInput => unsafe { scratch[dst] = *inputs[ins.src0 as usize].add(point) },
            Opcode::LoadParam => scratch[dst] = params[ins.src0 as usize],
            Opcode::LoadConst => scratch[dst] = program.consts[ins.src0 as usize],
            Opcode::Add => scratch[dst] = scratch[s0] + scratch[s1],
            Opcode::Sub => scratch[dst] = scratch[s0] - scratch[s1],
            Opcode::Mul => scratch[dst] = scratch[s0] * scratch[s1],
            Opcode::Div => scratch[dst] = scratch[s0] / scratch[s1],
            Opcode::FmaAcc => {
                scratch[dst] = crate::fma::fast_fma(scratch[s0], scratch[s1], scratch[dst]);
            }
            Opcode::Hypot2 => {
                scratch[dst] = hypot2_f64(scratch[s0], scratch[s1]);
            }
            Opcode::LogSumExp2 => {
                scratch[dst] = logsumexp2_f64(scratch[s0], scratch[s1]);
            }
            Opcode::Powi => {
                scratch[dst] = powi_f64(scratch[s0], ins.exponent() as i32);
            }
            Opcode::Powf => {
                scratch[dst] = scratch[s0].powf(scratch[s1]);
            }
            op => {
                scratch[dst] = eval_unary_f64(op, scratch[s0]);
            }
        }
    }
    for (o, &slot) in program.output_slots.iter().enumerate() {
        // SAFETY: `point < n_pts` and chunks are disjoint.
        unsafe {
            *out[o].add(point) = scratch[slot as usize * stride];
        }
    }
}

// ----------------------------------------------------------------------
// AVX2 + FMA 8-lane kernel
// ----------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_fma_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ld4(ptr: *const f64) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    (_mm256_loadu_pd(ptr), _mm256_loadu_pd(ptr.add(4)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn st4(ptr: *mut f64, lo: std::arch::x86_64::__m256d, hi: std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    _mm256_storeu_pd(ptr, lo);
    _mm256_storeu_pd(ptr.add(4), hi);
}

/// Slots are laid out as `AVX2_UNROLL` interleaved 8-lane point groups.
#[cfg(target_arch = "x86_64")]
const AVX2_LANES: usize = 8;
#[cfg(target_arch = "x86_64")]
const AVX2_STRIDE: usize = AVX2_LANES * AVX2_UNROLL;
#[cfg(target_arch = "x86_64")]
const OP_LOAD_INPUT: u8 = Opcode::LoadInput as u8;
#[cfg(target_arch = "x86_64")]
const OP_LOAD_CONST: u8 = Opcode::LoadConst as u8;
#[cfg(target_arch = "x86_64")]
const OP_LOAD_PARAM: u8 = Opcode::LoadParam as u8;
#[cfg(target_arch = "x86_64")]
const OP_ADD: u8 = Opcode::Add as u8;
#[cfg(target_arch = "x86_64")]
const OP_SUB: u8 = Opcode::Sub as u8;
#[cfg(target_arch = "x86_64")]
const OP_MUL: u8 = Opcode::Mul as u8;
#[cfg(target_arch = "x86_64")]
const OP_DIV: u8 = Opcode::Div as u8;
#[cfg(target_arch = "x86_64")]
const OP_FMA_ACC: u8 = Opcode::FmaAcc as u8;
#[cfg(target_arch = "x86_64")]
const OP_NEG: u8 = Opcode::Neg as u8;
#[cfg(target_arch = "x86_64")]
const OP_RECIP: u8 = Opcode::Recip as u8;
#[cfg(target_arch = "x86_64")]
const OP_SQUARE: u8 = Opcode::Square as u8;
#[cfg(target_arch = "x86_64")]
const OP_POWI: u8 = Opcode::Powi as u8;
#[cfg(target_arch = "x86_64")]
const OP_POWF: u8 = Opcode::Powf as u8;
#[cfg(target_arch = "x86_64")]
const OP_HYPOT2: u8 = Opcode::Hypot2 as u8;
#[cfg(target_arch = "x86_64")]
const OP_LOGSUMEXP2: u8 = Opcode::LogSumExp2 as u8;

/// Executes one instruction for `$groups` independent 8-lane point groups that
/// share the same scratch block. The group bound is a literal at every call
/// site, so the opcode-dispatch branch is paid once per group batch instead of
/// once per 8 points; on a 525-instruction DAG that is the difference between
/// ~50% branch-misprediction overhead and a small fixed cost.
#[cfg(target_arch = "x86_64")]
macro_rules! exec_avx2 {
    ($ins:expr, $groups:expr, $p0:expr, $base:expr, $in_base:expr, $consts:expr, $params:expr) => {{
        let ins = $ins;
        let p0: usize = $p0;
        let mut g: usize = 0;
        if ins.op == OP_MUL {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let (b0, b1) = ld4($base.add(ins.src1 as usize * AVX2_STRIDE + off));
                st4(dst, _mm256_mul_pd(a0, b0), _mm256_mul_pd(a1, b1));
                g += 1;
            }
        } else if ins.op == OP_ADD {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let (b0, b1) = ld4($base.add(ins.src1 as usize * AVX2_STRIDE + off));
                st4(dst, _mm256_add_pd(a0, b0), _mm256_add_pd(a1, b1));
                g += 1;
            }
        } else if ins.op == OP_FMA_ACC {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let (b0, b1) = ld4($base.add(ins.src1 as usize * AVX2_STRIDE + off));
                let (c0, c1) = ld4(dst);
                st4(
                    dst,
                    _mm256_fmadd_pd(a0, b0, c0),
                    _mm256_fmadd_pd(a1, b1, c1),
                );
                g += 1;
            }
        } else if ins.op == OP_SQUARE {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                st4(dst, _mm256_mul_pd(a0, a0), _mm256_mul_pd(a1, a1));
                g += 1;
            }
        } else if ins.op == OP_NEG {
            let sign = _mm256_set1_pd(-0.0);
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                st4(dst, _mm256_xor_pd(a0, sign), _mm256_xor_pd(a1, sign));
                g += 1;
            }
        } else if ins.op == OP_RECIP {
            let one = _mm256_set1_pd(1.0);
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                st4(dst, _mm256_div_pd(one, a0), _mm256_div_pd(one, a1));
                g += 1;
            }
        } else if ins.op == OP_HYPOT2 {
            let one = _mm256_set1_pd(1.0);
            let zero = _mm256_setzero_pd();
            let sign = _mm256_set1_pd(-0.0);
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let (b0, b1) = ld4($base.add(ins.src1 as usize * AVX2_STRIDE + off));
                let ax0 = _mm256_andnot_pd(sign, a0);
                let ax1 = _mm256_andnot_pd(sign, a1);
                let bx0 = _mm256_andnot_pd(sign, b0);
                let bx1 = _mm256_andnot_pd(sign, b1);
                let hi0 = _mm256_max_pd(ax0, bx0);
                let hi1 = _mm256_max_pd(ax1, bx1);
                let lo0 = _mm256_min_pd(ax0, bx0);
                let lo1 = _mm256_min_pd(ax1, bx1);
                let eq0 = _mm256_cmp_pd(hi0, zero, _CMP_EQ_OQ);
                let eq1 = _mm256_cmp_pd(hi1, zero, _CMP_EQ_OQ);
                let safe0 = _mm256_blendv_pd(hi0, one, eq0);
                let safe1 = _mm256_blendv_pd(hi1, one, eq1);
                let r0 = _mm256_div_pd(lo0, safe0);
                let r1 = _mm256_div_pd(lo1, safe1);
                // Plain mul+add (not an FMA) so the 8-lane kernel rounds
                // exactly like `hypot2_f64` / the `wide` kernel.
                let res0 = _mm256_mul_pd(
                    hi0,
                    _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(r0, r0), one)),
                );
                let res1 = _mm256_mul_pd(
                    hi1,
                    _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(r1, r1), one)),
                );
                // `inf/inf` would produce NaN for an all-infinite pair; the
                // scalar kernel returns `+inf` for every infinite input.
                let inf = _mm256_set1_pd(f64::INFINITY);
                let finite0 = _mm256_cmp_pd(hi0, inf, _CMP_LT_OQ);
                let finite1 = _mm256_cmp_pd(hi1, inf, _CMP_LT_OQ);
                let res0 = _mm256_blendv_pd(inf, res0, finite0);
                let res1 = _mm256_blendv_pd(inf, res1, finite1);
                let nan0 = _mm256_or_pd(
                    _mm256_cmp_pd(a0, a0, _CMP_UNORD_Q),
                    _mm256_cmp_pd(b0, b0, _CMP_UNORD_Q),
                );
                let nan1 = _mm256_or_pd(
                    _mm256_cmp_pd(a1, a1, _CMP_UNORD_Q),
                    _mm256_cmp_pd(b1, b1, _CMP_UNORD_Q),
                );
                let nanv0 = _mm256_add_pd(_mm256_sub_pd(a0, a0), _mm256_sub_pd(b0, b0));
                let nanv1 = _mm256_add_pd(_mm256_sub_pd(a1, a1), _mm256_sub_pd(b1, b1));
                st4(
                    dst,
                    _mm256_blendv_pd(res0, nanv0, nan0),
                    _mm256_blendv_pd(res1, nanv1, nan1),
                );
                g += 1;
            }
        } else if ins.op == OP_LOGSUMEXP2 {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let (b0, b1) = ld4($base.add(ins.src1 as usize * AVX2_STRIDE + off));
                let (lo, hi) = crate::simd_math::avx2::logsumexp2_8(a0, a1, b0, b1);
                st4(dst, lo, hi);
                g += 1;
            }
        } else if ins.op == OP_POWI {
            while g < $groups {
                let off = g * AVX2_LANES;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                let (a0, a1) = ld4($base.add(ins.src0 as usize * AVX2_STRIDE + off));
                let e = ins.exponent() as i32;
                st4(dst, powi_avx2(a0, e), powi_avx2(a1, e));
                g += 1;
            }
        } else {
            while g < $groups {
                let off = g * AVX2_LANES;
                let p = p0 + off;
                let dst = $base.add(ins.dst as usize * AVX2_STRIDE + off);
                match ins.op {
                    OP_LOAD_INPUT => {
                        let col = (*$in_base.add(ins.src0 as usize)).add(p);
                        let (lo, hi) = ld4(col);
                        st4(dst, lo, hi);
                    }
                    OP_LOAD_CONST => {
                        let v = _mm256_set1_pd(*$consts.add(ins.src0 as usize));
                        st4(dst, v, v);
                    }
                    OP_LOAD_PARAM => {
                        // Per-tile broadcast of a per-sweep scalar.
                        let v = _mm256_set1_pd(*$params.add(ins.src0 as usize));
                        st4(dst, v, v);
                    }
                    OP_SUB => {
                        // Slot indices are only valid here: `LoadInput` /
                        // `LoadConst` / `LoadParam` store indices into other
                        // arrays, and unary ops leave `src1` unspecified.
                        let a_ptr = $base.add(ins.src0 as usize * AVX2_STRIDE + off);
                        let b_ptr = $base.add(ins.src1 as usize * AVX2_STRIDE + off);
                        let (a0, a1) = ld4(a_ptr);
                        let (b0, b1) = ld4(b_ptr);
                        st4(dst, _mm256_sub_pd(a0, b0), _mm256_sub_pd(a1, b1));
                    }
                    OP_DIV => {
                        let a_ptr = $base.add(ins.src0 as usize * AVX2_STRIDE + off);
                        let b_ptr = $base.add(ins.src1 as usize * AVX2_STRIDE + off);
                        let (a0, a1) = ld4(a_ptr);
                        let (b0, b1) = ld4(b_ptr);
                        st4(dst, _mm256_div_pd(a0, b0), _mm256_div_pd(a1, b1));
                    }
                    OP_POWF => {
                        let a_ptr = $base.add(ins.src0 as usize * AVX2_STRIDE + off);
                        let b_ptr = $base.add(ins.src1 as usize * AVX2_STRIDE + off);
                        let (a0, a1) = ld4(a_ptr);
                        let (b0, b1) = ld4(b_ptr);
                        let (lo, hi) = crate::simd_math::avx2::powf_8(a0, a1, b0, b1);
                        st4(dst, lo, hi);
                    }
                    op => {
                        let a_ptr = $base.add(ins.src0 as usize * AVX2_STRIDE + off);
                        let (a0, a1) = ld4(a_ptr);
                        let kind = Opcode::from_u8(op).expect("validated opcode");
                        let pair = match kind {
                            Opcode::Sin => Some(crate::simd_math::avx2::sin_8(a0, a1)),
                            Opcode::Cos => Some(crate::simd_math::avx2::cos_8(a0, a1)),
                            Opcode::Tan => Some(crate::simd_math::avx2::tan_8(a0, a1)),
                            Opcode::Cot => Some(crate::simd_math::avx2::cot_8(a0, a1)),
                            Opcode::Sec => Some(crate::simd_math::avx2::sec_8(a0, a1)),
                            Opcode::Csc => Some(crate::simd_math::avx2::csc_8(a0, a1)),
                            Opcode::Exp => Some(crate::simd_math::avx2::exp_8(a0, a1)),
                            Opcode::Log => Some(crate::simd_math::avx2::log_8(a0, a1)),
                            Opcode::Sinh => Some(crate::simd_math::avx2::sinh_8(a0, a1)),
                            Opcode::Cosh => Some(crate::simd_math::avx2::cosh_8(a0, a1)),
                            Opcode::Tanh => Some(crate::simd_math::avx2::tanh_8(a0, a1)),
                            Opcode::Asin => Some(crate::simd_math::avx2::asin_8(a0, a1)),
                            Opcode::Atan => Some(crate::simd_math::avx2::atan_8(a0, a1)),
                            _ => None,
                        };
                        if let Some((lo, hi)) = pair {
                            st4(dst, lo, hi);
                            g += 1;
                            continue;
                        }
                        let mut av = [0.0f64; AVX2_LANES];
                        _mm256_storeu_pd(av.as_mut_ptr(), a0);
                        _mm256_storeu_pd(av.as_mut_ptr().add(4), a1);
                        for x in &mut av {
                            *x = eval_unary_f64(kind, *x);
                        }
                        let lo = _mm256_loadu_pd(av.as_ptr());
                        let hi = _mm256_loadu_pd(av.as_ptr().add(4));
                        st4(dst, lo, hi);
                    }
                }
                g += 1;
            }
        }
    }};
}

/// Thirty-two points per iteration: four independent 8-lane groups share one
/// pass over the instruction stream.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_range_avx2(
    program: &FlatProgram,
    inputs: &[*const f64],
    params: &[f64],
    out: &[*mut f64],
    start: usize,
    end: usize,
    scratch: &mut [f64],
) {
    use std::arch::x86_64::*;

    // The caller owns the input pointer table, so no per-call allocation or
    // copy is needed: `LoadInput` performs one indexed load from it.
    let in_base = inputs.as_ptr();
    let params_base = params.as_ptr();
    let base = scratch.as_mut_ptr();
    let instrs = program.instrs.as_ptr();
    let n_instrs = program.instrs.len();
    let consts = program.consts.as_ptr();
    // Compile-time invariant (checked by `FlatProgram::validate`): every
    // operand slot is below `num_slots`, so the kernel needs no bounds checks.
    // The load opcodes address their own tables (`inputs`, `params`,
    // `consts`) rather than scratch slots.
    debug_assert!(program.instrs.iter().all(|ins| {
        let dst_ok = (ins.dst as usize) < program.num_slots as usize;
        match ins.op_kind() {
            Some(Opcode::LoadInput) => dst_ok && (ins.src0 as usize) < program.n_inputs,
            Some(Opcode::LoadParam) => dst_ok && (ins.src0 as usize) < program.n_params,
            Some(Opcode::LoadConst) => dst_ok && (ins.src0 as usize) < program.consts.len(),
            Some(Opcode::LoadComplexConst) => {
                dst_ok && (ins.src0 as usize) < program.complex_consts.len()
            }
            Some(Opcode::Powi) => dst_ok && (ins.src0 as usize) < program.num_slots as usize,
            Some(_) => {
                dst_ok
                    && (ins.src0 as usize) < program.num_slots as usize
                    && (ins.src1 as usize) < program.num_slots as usize
            }
            None => false,
        }
    }));

    let mut p = start;
    while p + AVX2_STRIDE <= end {
        for k in 0..n_instrs {
            let ins = *instrs.add(k);
            exec_avx2!(ins, AVX2_UNROLL, p, base, in_base, consts, params_base);
        }
        for (o, &slot) in program.output_slots.iter().enumerate() {
            let mut g = 0;
            while g < AVX2_UNROLL {
                let (lo, hi) = ld4(base.add(slot as usize * AVX2_STRIDE + g * AVX2_LANES));
                st4(out[o].add(p + g * AVX2_LANES), lo, hi);
                g += 1;
            }
        }
        p += AVX2_STRIDE;
    }
    while p + AVX2_LANES <= end {
        for k in 0..n_instrs {
            let ins = *instrs.add(k);
            exec_avx2!(ins, 1, p, base, in_base, consts, params_base);
        }
        for (o, &slot) in program.output_slots.iter().enumerate() {
            let (lo, hi) = ld4(base.add(slot as usize * AVX2_STRIDE));
            st4(out[o].add(p), lo, hi);
        }
        p += AVX2_LANES;
    }
    if p < end {
        // Remaining 1..7 points: per-point scalar evaluation with the same
        // stride, reusing lane 0 of every slot.
        for q in p..end {
            eval_point_soa(program, inputs, params, q, out, scratch, AVX2_STRIDE);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn powi_avx2(mut base: std::arch::x86_64::__m256d, k: i32) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    if k == 0 {
        return _mm256_set1_pd(1.0);
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let mut acc = _mm256_set1_pd(1.0);
    while e > 0 {
        if e & 1 == 1 {
            acc = _mm256_mul_pd(acc, base);
        }
        e >>= 1;
        if e > 0 {
            base = _mm256_mul_pd(base, base);
        }
    }
    if neg {
        _mm256_div_pd(_mm256_set1_pd(1.0), acc)
    } else {
        acc
    }
}

// ----------------------------------------------------------------------
// Complex SoA (separate re/im planes) batch kernel
// ----------------------------------------------------------------------

/// Complex scratch lane stride per slot. Both the 4-lane and the 8-lane
/// complex kernels use the same slot layout, so the scalar tail can share the
/// block.
const CSTRIDE: usize = 8;

/// Minimum point count before the complex batch is parallelized.
pub const COMPLEX_PARALLEL_MIN_PTS: usize = 4096;

thread_local! {
    /// `2 * num_slots * 8` f64s per worker: one plane for the real parts and
    /// one for the imaginary parts.
    static COMPLEX_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn with_complex_scratch<R>(slots: usize, f: impl FnOnce(&mut [f64], &mut [f64]) -> R) -> R {
    COMPLEX_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        let plane = slots.saturating_mul(CSTRIDE);
        let need = plane.saturating_mul(2);
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let (re, im) = buf[..need].split_at_mut(plane);
        f(re, im)
    })
}

/// Complex scalar parameters as two real planes (`re[j]` / `im[j]`).
///
/// One value is read per `LoadParam` instruction and splatted over the whole
/// evaluation tile. Both planes must have `n_params` entries; sweep callers
/// with purely real component values pass an all-zero `im` plane.
#[derive(Clone, Copy)]
struct ParamPlanes<'a> {
    re: &'a [f64],
    im: &'a [f64],
}

impl<'a> ParamPlanes<'a> {
    /// Reinterprets a real parameter vector as `re + 0i`.
    #[inline]
    fn real(re: &'a [f64]) -> Self {
        Self { re, im: &[] }
    }

    /// Imaginary part of parameter `i` (zero when no plane was supplied).
    #[inline(always)]
    fn im_at(&self, i: usize) -> f64 {
        if self.im.len() == self.re.len() {
            self.im[i]
        } else {
            0.0
        }
    }
}

/// Output column pointers shared between the pool workers.
struct OutComplexCols {
    re: SmallVec<[*mut f64; INLINE_COLS]>,
    im: SmallVec<[*mut f64; INLINE_COLS]>,
}

// SAFETY: every worker writes a disjoint point range of every column, and the
// ranges never overlap because `PAR_CHUNK` partitions `0..n_pts`.
unsafe impl Send for OutComplexCols {}
unsafe impl Sync for OutComplexCols {}

fn collect_complex_cols(out_re: &mut [&mut [f64]], out_im: &mut [&mut [f64]]) -> OutComplexCols {
    OutComplexCols {
        re: out_re.iter_mut().map(|o| o.as_mut_ptr()).collect(),
        im: out_im.iter_mut().map(|o| o.as_mut_ptr()).collect(),
    }
}

fn validate_complex_batch(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    out_re: &[&mut [f64]],
    out_im: &[&mut [f64]],
) -> Result<usize, JitError> {
    program.validate()?;
    if in_re.len() != program.n_inputs || in_im.len() != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: in_re.len().max(in_im.len()),
        });
    }
    if out_re.len() != program.output_slots.len() || out_im.len() != program.output_slots.len() {
        return Err(JitError::OutputMismatch {
            expected: program.output_slots.len(),
            got: out_re.len().max(out_im.len()),
        });
    }
    reject_params(program)?;
    let n_pts = in_re
        .iter()
        .map(|c| c.len())
        .chain(in_im.iter().map(|c| c.len()))
        .chain(out_re.iter().map(|c| c.len()))
        .chain(out_im.iter().map(|c| c.len()))
        .max()
        .unwrap_or(0);
    for (i, c) in in_re.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    for (i, c) in in_im.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: program.n_inputs + i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    for (i, c) in out_re.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: 2 * program.n_inputs + i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    for (i, c) in out_im.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: 2 * program.n_inputs + out_re.len() + i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    Ok(n_pts)
}

/// Evaluates a program over complex SoA columns (`in_re[var][pt]` /
/// `in_im[var][pt]`), writing `out_re[out][pt]` / `out_im[out][pt]`.
///
/// Uses the AVX2+FMA 8-lane complex kernel when available, the portable
/// `wide::f64x4` kernel otherwise, and Rayon chunks of [`PAR_CHUNK`] points
/// for `n_pts >= 4096`.
pub fn eval_complex_batch_soa(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    out_re: &mut [&mut [f64]],
    out_im: &mut [&mut [f64]],
) -> Result<(), JitError> {
    let n_pts = validate_complex_batch(program, in_re, in_im, out_re, out_im)?;
    if n_pts == 0 {
        return Ok(());
    }
    ensure_native(program, true, n_pts);
    let cols = collect_complex_cols(out_re, out_im);
    let pp = ParamPlanes::real(&[]);
    let run_chunk = |start: usize, end: usize| {
        with_complex_scratch(program.scratch_len(), |sre, sim| {
            run_complex_range(program, in_re, in_im, pp, &cols, start, end, sre, sim);
        });
    };
    if n_pts >= COMPLEX_PARALLEL_MIN_PTS {
        let chunks = n_pts.div_ceil(PAR_CHUNK);
        // The persistent zym-core pool keeps its workers hot between sweeps;
        // a cold Rayon wake costs more than a sub-millisecond batch.
        zym_core::for_each(chunks, |ci| {
            let start = ci * PAR_CHUNK;
            let end = (start + PAR_CHUNK).min(n_pts);
            run_chunk(start, end);
        });
    } else {
        run_chunk(0, n_pts);
    }
    Ok(())
}

fn run_complex_range(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    out: &OutComplexCols,
    start: usize,
    end: usize,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    if end <= start {
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    {
        if let Some(kernel) = program.cached_native(true) {
            run_native_complex(
                program, &kernel, in_re, in_im, params, out, start, end, sre, sim,
            );
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_fma_available() {
            // SAFETY: the feature check above guarantees the required CPU
            // features and the planes have room for stride-8 slots.
            unsafe {
                eval_complex_range_avx2(program, in_re, in_im, params, out, start, end, sre, sim)
            };
            return;
        }
    }
    // See `wasm_simd2`: `wide::f64x4` lowers to scalar f64 on Wasm, so the
    // 2-lane `f64x2` kernel is the `+simd128` vector path.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm_simd2::eval_range_complex2(program, in_re, in_im, params, out, start, end, sre, sim);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    eval_complex_range_wide4(program, in_re, in_im, params, out, start, end, sre, sim);
}

/// Native complex-SoA chunk: full SIMD blocks through the JIT, the remaining
/// points through the scalar complex evaluator.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
#[allow(clippy::too_many_arguments)]
fn run_native_complex(
    program: &FlatProgram,
    kernel: &crate::x86_codegen::NativeKernel,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    out: &OutComplexCols,
    start: usize,
    end: usize,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    let lanes = kernel.lane_width();
    let n_blocks = (end - start) / lanes;
    if n_blocks > 0 {
        let vars_re: SmallVec<[*const f64; INLINE_COLS]> = in_re
            .iter()
            .map(|c| unsafe { c.as_ptr().add(start) })
            .collect();
        let vars_im: SmallVec<[*const f64; INLINE_COLS]> = in_im
            .iter()
            .map(|c| unsafe { c.as_ptr().add(start) })
            .collect();
        let outs_re: SmallVec<[*mut f64; INLINE_COLS]> =
            out.re.iter().map(|&p| unsafe { p.add(start) }).collect();
        let outs_im: SmallVec<[*mut f64; INLINE_COLS]> =
            out.im.iter().map(|&p| unsafe { p.add(start) }).collect();
        with_native_params(params, |params_ptr, complex| {
            // SAFETY: every block has `lanes` points inside the validated
            // range; each worker writes a disjoint chunk.
            unsafe {
                kernel.run_complex(
                    &vars_re, &vars_im, &outs_re, &outs_im, params_ptr, n_blocks, complex,
                )
            };
        });
    }
    let done = start + n_blocks * lanes;
    for q in done..end {
        eval_point_complex_soa(program, in_re, in_im, params, q, out, sre, sim);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn cmul4(ar: f64x4, ai: f64x4, br: f64x4, bi: f64x4) -> (f64x4, f64x4) {
    // re = ar*br - ai*bi, im = ar*bi + ai*br (FMA throughout).
    (ar.mul_add(br, -(ai * bi)), ar.mul_add(bi, ai * br))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn cdiv4(ar: f64x4, ai: f64x4, br: f64x4, bi: f64x4) -> (f64x4, f64x4) {
    let den = br.mul_add(br, bi * bi);
    let lanes = den.to_array();
    let inv = f64x4::splat(1.0) / den;
    let fast_re = br.mul_add(ar, ai * bi) * inv;
    let fast_im = br.mul_add(ai, -(ar * bi)) * inv;
    if lanes
        .iter()
        .all(|&d| d.is_finite() && d >= f64::MIN_POSITIVE)
    {
        return (fast_re, fast_im);
    }
    // Smith's scaling fallback per lane: an extreme lane must not perturb the
    // safe lanes of the same 4-point group (batch-length-dependent results).
    let av = (ar.to_array(), ai.to_array());
    let bv = (br.to_array(), bi.to_array());
    let mut re = fast_re.to_array();
    let mut im = fast_im.to_array();
    for i in 0..4 {
        if lanes[i].is_finite() && lanes[i] >= f64::MIN_POSITIVE {
            continue;
        }
        let z = cdiv_smith([av.0[i], av.1[i]], [bv.0[i], bv.1[i]]);
        re[i] = z[0];
        im[i] = z[1];
    }
    (f64x4::new(re), f64x4::new(im))
}

/// Smith's complex division, used as the overflow/underflow-safe fallback.
pub(crate) fn cdiv_smith(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    if b[0].abs() >= b[1].abs() {
        if b[0] == 0.0 && b[1] == 0.0 {
            // Mirror the scalar path's IEEE result (NaN/inf) instead of
            // silently masking a genuine singularity.
            let den = crate::fma::fast_fma(b[0], b[0], b[1] * b[1]);
            return [
                crate::fma::fast_fma(a[0], b[0], a[1] * b[1]) / den,
                crate::fma::fast_fma(a[1], b[0], -(a[0] * b[1])) / den,
            ];
        }
        let r = b[1] / b[0];
        let den = crate::fma::fast_fma(b[1], r, b[0]);
        [(a[0] + a[1] * r) / den, (a[1] - a[0] * r) / den]
    } else {
        let r = b[0] / b[1];
        let den = crate::fma::fast_fma(b[0], r, b[1]);
        [(a[0] * r + a[1]) / den, (a[1] * r - a[0]) / den]
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn cpowi4(mut bre: f64x4, mut bim: f64x4, k: i32) -> (f64x4, f64x4) {
    if k == 0 {
        return (f64x4::splat(1.0), f64x4::splat(0.0));
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let (mut acc_re, mut acc_im) = (f64x4::splat(1.0), f64x4::splat(0.0));
    while e > 0 {
        if e & 1 == 1 {
            let (r, i) = cmul4(acc_re, acc_im, bre, bim);
            acc_re = r;
            acc_im = i;
        }
        e >>= 1;
        if e > 0 {
            let (r, i) = cmul4(bre, bim, bre, bim);
            bre = r;
            bim = i;
        }
    }
    if neg {
        let den = acc_re.mul_add(acc_re, acc_im * acc_im);
        (acc_re / den, -(acc_im / den))
    } else {
        (acc_re, acc_im)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn unary_complex4(op: Opcode, re: f64x4, im: f64x4) -> (f64x4, f64x4) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::simd_math::wide4 as sm;
        match op {
            Opcode::Exp => return sm::complex_exp(re, im),
            Opcode::Sin => return sm::complex_sin(re, im),
            Opcode::Cos => return sm::complex_cos(re, im),
            _ => {}
        }
    }
    let rv = re.to_array();
    let iv = im.to_array();
    let mut out_re = [0.0f64; 4];
    let mut out_im = [0.0f64; 4];
    for i in 0..4 {
        let z = crate::interp::eval_unary_complex(op, [rv[i], iv[i]]);
        out_re[i] = z[0];
        out_im[i] = z[1];
    }
    (f64x4::new(out_re), f64x4::new(out_im))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn load_plane4(plane: &[f64], slot: u16) -> f64x4 {
    let b = slot as usize * CSTRIDE;
    f64x4::new([plane[b], plane[b + 1], plane[b + 2], plane[b + 3]])
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn store_plane4(plane: &mut [f64], slot: u16, v: f64x4) {
    let b = slot as usize * CSTRIDE;
    let a = v.to_array();
    plane[b..b + 4].copy_from_slice(&a);
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn eval_complex_range_wide4(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    out: &OutComplexCols,
    start: usize,
    end: usize,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    let mut p = start;
    while p + 4 <= end {
        for ins in &program.instrs {
            exec_complex_wide4(program, ins, in_re, in_im, params, p, sre, sim);
        }
        for (o, &slot) in program.output_slots.iter().enumerate() {
            let re = load_plane4(sre, slot).to_array();
            let im = load_plane4(sim, slot).to_array();
            // SAFETY: `p + 4 <= end <= n_pts` and chunks are disjoint.
            unsafe {
                std::ptr::copy_nonoverlapping(re.as_ptr(), out.re[o].add(p), 4);
                std::ptr::copy_nonoverlapping(im.as_ptr(), out.im[o].add(p), 4);
            }
        }
        p += 4;
    }
    if p < end {
        for q in p..end {
            eval_point_complex_soa(program, in_re, in_im, params, q, out, sre, sim);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn exec_complex_wide4(
    program: &FlatProgram,
    ins: &Instr8,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    p: usize,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    let dst = ins.dst;
    match ins.op_kind().expect("validated opcode") {
        Opcode::LoadInput => {
            let col = ins.src0 as usize;
            let (a, b) = (in_re[col], in_im[col]);
            store_plane4(sre, dst, f64x4::new([a[p], a[p + 1], a[p + 2], a[p + 3]]));
            store_plane4(sim, dst, f64x4::new([b[p], b[p + 1], b[p + 2], b[p + 3]]));
        }
        Opcode::LoadParam => {
            let j = ins.src0 as usize;
            store_plane4(sre, dst, f64x4::splat(params.re[j]));
            store_plane4(sim, dst, f64x4::splat(params.im_at(j)));
        }
        Opcode::LoadConst => {
            store_plane4(sre, dst, f64x4::splat(program.consts[ins.src0 as usize]));
            store_plane4(sim, dst, f64x4::splat(0.0));
        }
        Opcode::LoadComplexConst => {
            let connst = program.complex_consts[ins.src0 as usize];
            store_plane4(sre, dst, f64x4::splat(connst[0]));
            store_plane4(sim, dst, f64x4::splat(connst[1]));
        }
        Opcode::Add => {
            store_plane4(
                sre,
                dst,
                load_plane4(sre, ins.src0) + load_plane4(sre, ins.src1),
            );
            store_plane4(
                sim,
                dst,
                load_plane4(sim, ins.src0) + load_plane4(sim, ins.src1),
            );
        }
        Opcode::Sub => {
            store_plane4(
                sre,
                dst,
                load_plane4(sre, ins.src0) - load_plane4(sre, ins.src1),
            );
            store_plane4(
                sim,
                dst,
                load_plane4(sim, ins.src0) - load_plane4(sim, ins.src1),
            );
        }
        Opcode::Mul => {
            let (re, im) = cmul4(
                load_plane4(sre, ins.src0),
                load_plane4(sim, ins.src0),
                load_plane4(sre, ins.src1),
                load_plane4(sim, ins.src1),
            );
            store_plane4(sre, dst, re);
            store_plane4(sim, dst, im);
        }
        Opcode::Div => {
            let (re, im) = cdiv4(
                load_plane4(sre, ins.src0),
                load_plane4(sim, ins.src0),
                load_plane4(sre, ins.src1),
                load_plane4(sim, ins.src1),
            );
            store_plane4(sre, dst, re);
            store_plane4(sim, dst, im);
        }
        Opcode::Recip => {
            // Vectorized complex reciprocal `conj(z)/|z|^2`, matching the
            // scalar `crecip`. Parallel impedance nodes emit `Recip`, and
            // falling back to the scalar per-lane helper would erase the SIMD
            // advantage.
            let br = load_plane4(sre, ins.src0);
            let bi = load_plane4(sim, ins.src0);
            let den = br.mul_add(br, bi * bi);
            store_plane4(sre, dst, br / den);
            store_plane4(sim, dst, -(bi / den));
        }
        Opcode::Hypot2 | Opcode::LogSumExp2 => {
            let ar = load_plane4(sre, ins.src0).to_array();
            let ai = load_plane4(sim, ins.src0).to_array();
            let br = load_plane4(sre, ins.src1).to_array();
            let bi = load_plane4(sim, ins.src1).to_array();
            let mut re = [0.0f64; 4];
            let mut im = [0.0f64; 4];
            let fold: fn([f64; 2], [f64; 2]) -> [f64; 2] = if ins.op_kind() == Some(Opcode::Hypot2)
            {
                hypot2_complex
            } else {
                logsumexp2_complex
            };
            for i in 0..4 {
                let z = fold([ar[i], ai[i]], [br[i], bi[i]]);
                re[i] = z[0];
                im[i] = z[1];
            }
            store_plane4(sre, dst, f64x4::new(re));
            store_plane4(sim, dst, f64x4::new(im));
        }
        Opcode::FmaAcc => {
            let (ar, ai) = (load_plane4(sre, ins.src0), load_plane4(sim, ins.src0));
            let (br, bi) = (load_plane4(sre, ins.src1), load_plane4(sim, ins.src1));
            let mut dr = load_plane4(sre, dst);
            let mut di = load_plane4(sim, dst);
            dr = ar.mul_add(br, dr);
            dr = ai.mul_add(-bi, dr);
            di = ar.mul_add(bi, di);
            di = ai.mul_add(br, di);
            store_plane4(sre, dst, dr);
            store_plane4(sim, dst, di);
        }
        Opcode::Powi => {
            let (re, im) = cpowi4(
                load_plane4(sre, ins.src0),
                load_plane4(sim, ins.src0),
                ins.exponent() as i32,
            );
            store_plane4(sre, dst, re);
            store_plane4(sim, dst, im);
        }
        Opcode::Powf => {
            let ar = load_plane4(sre, ins.src0).to_array();
            let ai = load_plane4(sim, ins.src0).to_array();
            let br = load_plane4(sre, ins.src1).to_array();
            let bi = load_plane4(sim, ins.src1).to_array();
            let mut re = [0.0f64; 4];
            let mut im = [0.0f64; 4];
            for i in 0..4 {
                let z = crate::interp::cpowf([ar[i], ai[i]], [br[i], bi[i]]);
                re[i] = z[0];
                im[i] = z[1];
            }
            store_plane4(sre, dst, f64x4::new(re));
            store_plane4(sim, dst, f64x4::new(im));
        }
        op => {
            let (re, im) =
                unary_complex4(op, load_plane4(sre, ins.src0), load_plane4(sim, ins.src0));
            store_plane4(sre, dst, re);
            store_plane4(sim, dst, im);
        }
    }
}

/// Allocation-free per-point complex evaluation over SoA inputs, using lane 0
/// of every stride-8 slot.
fn eval_point_complex_soa(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    point: usize,
    out: &OutComplexCols,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    for ins in &program.instrs {
        let dst = ins.dst as usize * CSTRIDE;
        let s0 = ins.src0 as usize * CSTRIDE;
        let s1 = ins.src1 as usize * CSTRIDE;
        match ins.op_kind().expect("validated opcode") {
            Opcode::LoadInput => {
                sre[dst] = in_re[ins.src0 as usize][point];
                sim[dst] = in_im[ins.src0 as usize][point];
            }
            Opcode::LoadParam => {
                let j = ins.src0 as usize;
                sre[dst] = params.re[j];
                sim[dst] = params.im_at(j);
            }
            Opcode::LoadConst => {
                sre[dst] = program.consts[ins.src0 as usize];
                sim[dst] = 0.0;
            }
            Opcode::LoadComplexConst => {
                let connst = program.complex_consts[ins.src0 as usize];
                sre[dst] = connst[0];
                sim[dst] = connst[1];
            }
            Opcode::Add => {
                sre[dst] = sre[s0] + sre[s1];
                sim[dst] = sim[s0] + sim[s1];
            }
            Opcode::Sub => {
                sre[dst] = sre[s0] - sre[s1];
                sim[dst] = sim[s0] - sim[s1];
            }
            Opcode::Mul => {
                let z = crate::interp::cmul([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            Opcode::Div => {
                let z = crate::interp::cdiv([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            Opcode::Hypot2 => {
                let z = hypot2_complex([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            Opcode::LogSumExp2 => {
                let z = logsumexp2_complex([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            Opcode::FmaAcc => {
                let prod = crate::interp::cmul([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] += prod[0];
                sim[dst] += prod[1];
            }
            Opcode::Powi => {
                let z = crate::interp::cpowi([sre[s0], sim[s0]], ins.exponent() as i32);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            Opcode::Powf => {
                let z = crate::interp::cpowf([sre[s0], sim[s0]], [sre[s1], sim[s1]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
            op => {
                let z = crate::interp::eval_unary_complex(op, [sre[s0], sim[s0]]);
                sre[dst] = z[0];
                sim[dst] = z[1];
            }
        }
    }
    for (o, &slot) in program.output_slots.iter().enumerate() {
        let b = slot as usize * CSTRIDE;
        // SAFETY: `point < n_pts` and chunks are disjoint.
        unsafe {
            *out.re[o].add(point) = sre[b];
            *out.im[o].add(point) = sim[b];
        }
    }
}

// ----------------------------------------------------------------------
// AVX2 + FMA 8-lane complex kernel
// ----------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cmul8(
    ar: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    ai: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    br: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    bi: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
) -> (
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
) {
    use std::arch::x86_64::*;
    let re = (
        _mm256_fmsub_pd(ar.0, br.0, _mm256_mul_pd(ai.0, bi.0)),
        _mm256_fmsub_pd(ar.1, br.1, _mm256_mul_pd(ai.1, bi.1)),
    );
    let im = (
        _mm256_fmadd_pd(ar.0, bi.0, _mm256_mul_pd(ai.0, br.0)),
        _mm256_fmadd_pd(ar.1, bi.1, _mm256_mul_pd(ai.1, br.1)),
    );
    (re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cdiv8(
    ar: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    ai: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    br: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    bi: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
) -> (
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
) {
    use std::arch::x86_64::*;
    let den0 = _mm256_fmadd_pd(br.0, br.0, _mm256_mul_pd(bi.0, bi.0));
    let den1 = _mm256_fmadd_pd(br.1, br.1, _mm256_mul_pd(bi.1, bi.1));
    let mut dd = [0.0f64; 8];
    _mm256_storeu_pd(dd.as_mut_ptr(), den0);
    _mm256_storeu_pd(dd.as_mut_ptr().add(4), den1);
    let inv0 = _mm256_div_pd(_mm256_set1_pd(1.0), den0);
    let inv1 = _mm256_div_pd(_mm256_set1_pd(1.0), den1);
    let fast_re = (
        _mm256_mul_pd(_mm256_fmadd_pd(br.0, ar.0, _mm256_mul_pd(ai.0, bi.0)), inv0),
        _mm256_mul_pd(_mm256_fmadd_pd(br.1, ar.1, _mm256_mul_pd(ai.1, bi.1)), inv1),
    );
    let fast_im = (
        _mm256_mul_pd(_mm256_fmsub_pd(br.0, ai.0, _mm256_mul_pd(ar.0, bi.0)), inv0),
        _mm256_mul_pd(_mm256_fmsub_pd(br.1, ai.1, _mm256_mul_pd(ar.1, bi.1)), inv1),
    );
    if dd.iter().all(|&d| d.is_finite() && d >= f64::MIN_POSITIVE) {
        return (fast_re, fast_im);
    }
    // Smith's scaling fallback per lane: an extreme lane must not perturb the
    // safe lanes of the same 8-point group (batch-length-dependent results).
    let mut a = [0.0f64; 16];
    let mut b = [0.0f64; 16];
    _mm256_storeu_pd(a.as_mut_ptr(), ar.0);
    _mm256_storeu_pd(a.as_mut_ptr().add(4), ar.1);
    _mm256_storeu_pd(a.as_mut_ptr().add(8), ai.0);
    _mm256_storeu_pd(a.as_mut_ptr().add(12), ai.1);
    _mm256_storeu_pd(b.as_mut_ptr(), br.0);
    _mm256_storeu_pd(b.as_mut_ptr().add(4), br.1);
    _mm256_storeu_pd(b.as_mut_ptr().add(8), bi.0);
    _mm256_storeu_pd(b.as_mut_ptr().add(12), bi.1);
    let mut re = [0.0f64; 8];
    let mut im = [0.0f64; 8];
    _mm256_storeu_pd(re.as_mut_ptr(), fast_re.0);
    _mm256_storeu_pd(re.as_mut_ptr().add(4), fast_re.1);
    _mm256_storeu_pd(im.as_mut_ptr(), fast_im.0);
    _mm256_storeu_pd(im.as_mut_ptr().add(4), fast_im.1);
    for i in 0..8 {
        if dd[i].is_finite() && dd[i] >= f64::MIN_POSITIVE {
            continue;
        }
        let z = cdiv_smith([a[i], a[i + 8]], [b[i], b[i + 8]]);
        re[i] = z[0];
        im[i] = z[1];
    }
    (
        (
            _mm256_loadu_pd(re.as_ptr()),
            _mm256_loadu_pd(re.as_ptr().add(4)),
        ),
        (
            _mm256_loadu_pd(im.as_ptr()),
            _mm256_loadu_pd(im.as_ptr().add(4)),
        ),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cpowi8(
    mut bre: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    mut bim: (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    k: i32,
) -> (
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
    (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d),
) {
    use std::arch::x86_64::*;
    if k == 0 {
        let one = _mm256_set1_pd(1.0);
        let zero = _mm256_set1_pd(0.0);
        return ((one, one), (zero, zero));
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let one = _mm256_set1_pd(1.0);
    let zero = _mm256_set1_pd(0.0);
    let (mut acc_re, mut acc_im) = ((one, one), (zero, zero));
    while e > 0 {
        if e & 1 == 1 {
            let (re, im) = cmul8(acc_re, acc_im, bre, bim);
            acc_re = re;
            acc_im = im;
        }
        e >>= 1;
        if e > 0 {
            let (re, im) = cmul8(bre, bim, bre, bim);
            bre = re;
            bim = im;
        }
    }
    if neg {
        let den0 = _mm256_fmadd_pd(acc_re.0, acc_re.0, _mm256_mul_pd(acc_im.0, acc_im.0));
        let den1 = _mm256_fmadd_pd(acc_re.1, acc_re.1, _mm256_mul_pd(acc_im.1, acc_im.1));
        (
            (_mm256_div_pd(acc_re.0, den0), _mm256_div_pd(acc_re.1, den1)),
            {
                // Unary negation preserves the sign of `-0.0`.
                let sign = _mm256_set1_pd(-0.0);
                (
                    _mm256_div_pd(_mm256_xor_pd(acc_im.0, sign), den0),
                    _mm256_div_pd(_mm256_xor_pd(acc_im.1, sign), den1),
                )
            },
        )
    } else {
        (acc_re, acc_im)
    }
}

/// Eight points per iteration as two unrolled `__m256d` pairs for `re` and
/// `im`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_complex_range_avx2(
    program: &FlatProgram,
    in_re: &[&[f64]],
    in_im: &[&[f64]],
    params: ParamPlanes<'_>,
    out: &OutComplexCols,
    start: usize,
    end: usize,
    sre: &mut [f64],
    sim: &mut [f64],
) {
    use std::arch::x86_64::*;

    const LANES: usize = 8;
    let re_base = sre.as_mut_ptr();
    let im_base = sim.as_mut_ptr();
    let mut p = start;
    while p + LANES <= end {
        for ins in &program.instrs {
            let dst_off = ins.dst as usize * LANES;
            let dst_re = re_base.add(dst_off);
            let dst_im = im_base.add(dst_off);
            let a_off = ins.src0 as usize * LANES;
            let b_off = ins.src1 as usize * LANES;
            match ins.op_kind().expect("validated opcode") {
                Opcode::LoadInput => {
                    let col = ins.src0 as usize;
                    let r = in_re.get_unchecked(col).as_ptr().add(p);
                    let i = in_im.get_unchecked(col).as_ptr().add(p);
                    let (r0, r1) = ld4(r);
                    let (i0, i1) = ld4(i);
                    st4(dst_re, r0, r1);
                    st4(dst_im, i0, i1);
                }
                Opcode::LoadConst => {
                    let v = _mm256_set1_pd(*program.consts.get_unchecked(ins.src0 as usize));
                    let z = _mm256_set1_pd(0.0);
                    st4(dst_re, v, v);
                    st4(dst_im, z, z);
                }
                Opcode::LoadParam => {
                    let j = ins.src0 as usize;
                    let v = _mm256_set1_pd(*params.re.get_unchecked(j));
                    let z = _mm256_set1_pd(params.im_at(j));
                    st4(dst_re, v, v);
                    st4(dst_im, z, z);
                }
                Opcode::LoadComplexConst => {
                    let connst = program.complex_consts.get_unchecked(ins.src0 as usize);
                    let re = _mm256_set1_pd(connst[0]);
                    let im = _mm256_set1_pd(connst[1]);
                    st4(dst_re, re, re);
                    st4(dst_im, im, im);
                }
                Opcode::Add => {
                    let (ar0, ar1) = ld4(re_base.add(a_off));
                    let (ai0, ai1) = ld4(im_base.add(a_off));
                    let (br0, br1) = ld4(re_base.add(b_off));
                    let (bi0, bi1) = ld4(im_base.add(b_off));
                    st4(dst_re, _mm256_add_pd(ar0, br0), _mm256_add_pd(ar1, br1));
                    st4(dst_im, _mm256_add_pd(ai0, bi0), _mm256_add_pd(ai1, bi1));
                }
                Opcode::Sub => {
                    let (ar0, ar1) = ld4(re_base.add(a_off));
                    let (ai0, ai1) = ld4(im_base.add(a_off));
                    let (br0, br1) = ld4(re_base.add(b_off));
                    let (bi0, bi1) = ld4(im_base.add(b_off));
                    st4(dst_re, _mm256_sub_pd(ar0, br0), _mm256_sub_pd(ar1, br1));
                    st4(dst_im, _mm256_sub_pd(ai0, bi0), _mm256_sub_pd(ai1, bi1));
                }
                Opcode::Mul => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let br = ld4(re_base.add(b_off));
                    let bi = ld4(im_base.add(b_off));
                    let (re, im) = cmul8(ar, ai, br, bi);
                    st4(dst_re, re.0, re.1);
                    st4(dst_im, im.0, im.1);
                }
                Opcode::Div => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let br = ld4(re_base.add(b_off));
                    let bi = ld4(im_base.add(b_off));
                    let (re, im) = cdiv8(ar, ai, br, bi);
                    st4(dst_re, re.0, re.1);
                    st4(dst_im, im.0, im.1);
                }
                Opcode::Recip => {
                    let br = ld4(re_base.add(a_off));
                    let bi = ld4(im_base.add(a_off));
                    let den0 = _mm256_fmadd_pd(br.0, br.0, _mm256_mul_pd(bi.0, bi.0));
                    let den1 = _mm256_fmadd_pd(br.1, br.1, _mm256_mul_pd(bi.1, bi.1));
                    // Unary negation, not `0 - x`: `-0.0` must stay negative
                    // (`0.0 - 0.0 == +0.0`) to match the scalar kernel.
                    let sign = _mm256_set1_pd(-0.0);
                    let neg_bi = (_mm256_xor_pd(bi.0, sign), _mm256_xor_pd(bi.1, sign));
                    st4(dst_re, _mm256_div_pd(br.0, den0), _mm256_div_pd(br.1, den1));
                    st4(
                        dst_im,
                        _mm256_div_pd(neg_bi.0, den0),
                        _mm256_div_pd(neg_bi.1, den1),
                    );
                }
                Opcode::Hypot2 | Opcode::LogSumExp2 => {
                    let (ar0, ar1) = ld4(re_base.add(a_off));
                    let (ai0, ai1) = ld4(im_base.add(a_off));
                    let (br0, br1) = ld4(re_base.add(b_off));
                    let (bi0, bi1) = ld4(im_base.add(b_off));
                    let mut ar = [0.0f64; AVX2_LANES];
                    let mut ai = [0.0f64; AVX2_LANES];
                    let mut br = [0.0f64; AVX2_LANES];
                    let mut bi = [0.0f64; AVX2_LANES];
                    _mm256_storeu_pd(ar.as_mut_ptr(), ar0);
                    _mm256_storeu_pd(ar.as_mut_ptr().add(4), ar1);
                    _mm256_storeu_pd(ai.as_mut_ptr(), ai0);
                    _mm256_storeu_pd(ai.as_mut_ptr().add(4), ai1);
                    _mm256_storeu_pd(br.as_mut_ptr(), br0);
                    _mm256_storeu_pd(br.as_mut_ptr().add(4), br1);
                    _mm256_storeu_pd(bi.as_mut_ptr(), bi0);
                    _mm256_storeu_pd(bi.as_mut_ptr().add(4), bi1);
                    let fold: fn([f64; 2], [f64; 2]) -> [f64; 2] =
                        if ins.op_kind() == Some(Opcode::Hypot2) {
                            hypot2_complex
                        } else {
                            logsumexp2_complex
                        };
                    let mut re = [0.0f64; AVX2_LANES];
                    let mut im = [0.0f64; AVX2_LANES];
                    for i in 0..AVX2_LANES {
                        let z = fold([ar[i], ai[i]], [br[i], bi[i]]);
                        re[i] = z[0];
                        im[i] = z[1];
                    }
                    st4(
                        dst_re,
                        _mm256_loadu_pd(re.as_ptr()),
                        _mm256_loadu_pd(re.as_ptr().add(4)),
                    );
                    st4(
                        dst_im,
                        _mm256_loadu_pd(im.as_ptr()),
                        _mm256_loadu_pd(im.as_ptr().add(4)),
                    );
                }
                Opcode::FmaAcc => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let br = ld4(re_base.add(b_off));
                    let bi = ld4(im_base.add(b_off));
                    let (mut dr0, mut dr1) = ld4(dst_re);
                    let (mut di0, mut di1) = ld4(dst_im);
                    dr0 = _mm256_fmadd_pd(ar.0, br.0, dr0);
                    dr1 = _mm256_fmadd_pd(ar.1, br.1, dr1);
                    dr0 = _mm256_fnmadd_pd(ai.0, bi.0, dr0);
                    dr1 = _mm256_fnmadd_pd(ai.1, bi.1, dr1);
                    di0 = _mm256_fmadd_pd(ar.0, bi.0, di0);
                    di1 = _mm256_fmadd_pd(ar.1, bi.1, di1);
                    di0 = _mm256_fmadd_pd(ai.0, br.0, di0);
                    di1 = _mm256_fmadd_pd(ai.1, br.1, di1);
                    st4(dst_re, dr0, dr1);
                    st4(dst_im, di0, di1);
                }
                Opcode::Powi => {
                    let (re, im) = cpowi8(
                        ld4(re_base.add(a_off)),
                        ld4(im_base.add(a_off)),
                        ins.exponent() as i32,
                    );
                    st4(dst_re, re.0, re.1);
                    st4(dst_im, im.0, im.1);
                }
                Opcode::Powf => {
                    let (ar0, ar1) = ld4(re_base.add(a_off));
                    let (ai0, ai1) = ld4(im_base.add(a_off));
                    let (br0, br1) = ld4(re_base.add(b_off));
                    let (bi0, bi1) = ld4(im_base.add(b_off));
                    let mut av = [0.0f64; 16];
                    let mut bv = [0.0f64; 16];
                    _mm256_storeu_pd(av.as_mut_ptr(), ar0);
                    _mm256_storeu_pd(av.as_mut_ptr().add(4), ar1);
                    _mm256_storeu_pd(av.as_mut_ptr().add(8), ai0);
                    _mm256_storeu_pd(av.as_mut_ptr().add(12), ai1);
                    _mm256_storeu_pd(bv.as_mut_ptr(), br0);
                    _mm256_storeu_pd(bv.as_mut_ptr().add(4), br1);
                    _mm256_storeu_pd(bv.as_mut_ptr().add(8), bi0);
                    _mm256_storeu_pd(bv.as_mut_ptr().add(12), bi1);
                    let mut re = [0.0f64; LANES];
                    let mut im = [0.0f64; LANES];
                    for i in 0..LANES {
                        let z = crate::interp::cpowf([av[i], av[i + 8]], [bv[i], bv[i + 8]]);
                        re[i] = z[0];
                        im[i] = z[1];
                    }
                    st4(
                        dst_re,
                        _mm256_loadu_pd(re.as_ptr()),
                        _mm256_loadu_pd(re.as_ptr().add(4)),
                    );
                    st4(
                        dst_im,
                        _mm256_loadu_pd(im.as_ptr()),
                        _mm256_loadu_pd(im.as_ptr().add(4)),
                    );
                }
                Opcode::Exp => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let ((r0, r1), (i0, i1)) =
                        crate::simd_math::avx2::complex_exp_8(ar.0, ar.1, ai.0, ai.1);
                    st4(dst_re, r0, r1);
                    st4(dst_im, i0, i1);
                }
                Opcode::Sin => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let ((r0, r1), (i0, i1)) =
                        crate::simd_math::avx2::complex_sin_8(ar.0, ar.1, ai.0, ai.1);
                    st4(dst_re, r0, r1);
                    st4(dst_im, i0, i1);
                }
                Opcode::Cos => {
                    let ar = ld4(re_base.add(a_off));
                    let ai = ld4(im_base.add(a_off));
                    let ((r0, r1), (i0, i1)) =
                        crate::simd_math::avx2::complex_cos_8(ar.0, ar.1, ai.0, ai.1);
                    st4(dst_re, r0, r1);
                    st4(dst_im, i0, i1);
                }
                op => {
                    let (ar0, ar1) = ld4(re_base.add(a_off));
                    let (ai0, ai1) = ld4(im_base.add(a_off));
                    let mut av = [0.0f64; 16];
                    _mm256_storeu_pd(av.as_mut_ptr(), ar0);
                    _mm256_storeu_pd(av.as_mut_ptr().add(4), ar1);
                    _mm256_storeu_pd(av.as_mut_ptr().add(8), ai0);
                    _mm256_storeu_pd(av.as_mut_ptr().add(12), ai1);
                    let mut re = [0.0f64; LANES];
                    let mut im = [0.0f64; LANES];
                    for i in 0..LANES {
                        let z = crate::interp::eval_unary_complex(op, [av[i], av[i + 8]]);
                        re[i] = z[0];
                        im[i] = z[1];
                    }
                    st4(
                        dst_re,
                        _mm256_loadu_pd(re.as_ptr()),
                        _mm256_loadu_pd(re.as_ptr().add(4)),
                    );
                    st4(
                        dst_im,
                        _mm256_loadu_pd(im.as_ptr()),
                        _mm256_loadu_pd(im.as_ptr().add(4)),
                    );
                }
            }
        }
        for (o, &slot) in program.output_slots.iter().enumerate() {
            let (r0, r1) = ld4(re_base.add(slot as usize * LANES));
            let (i0, i1) = ld4(im_base.add(slot as usize * LANES));
            st4(out.re[o].add(p), r0, r1);
            st4(out.im[o].add(p), i0, i1);
        }
        p += LANES;
    }
    if p < end {
        // Remaining 1..7 points: per-point scalar evaluation with stride 8.
        for q in p..end {
            eval_point_complex_soa(program, in_re, in_im, params, q, out, sre, sim);
        }
    }
}

// ----------------------------------------------------------------------
// Multi-output batches: L1 tiling + persistent spin-pool dispatch
// ----------------------------------------------------------------------

/// Points per L1-resident tile.
///
/// 64 points is exactly two 32-point AVX2 strides for the real kernel and
/// eight 8-lane groups for the complex kernel, so a full tile never takes the
/// scalar tail path; inputs are read once and all `K` outputs are written
/// while the tile is still in L1.
pub const L1_TILE_PTS: usize = 64;

/// Nominal points per parallel chunk. A multiple of 32 (cache-line aligned)
/// and of [`L1_TILE_PTS`], so tile boundaries always coincide with chunk
/// boundaries and results never depend on the chunk split.
pub const MULTI_CHUNK_PTS: usize = 2048;

/// Work threshold (`n_pts * instrs`) below which multi-output batches stay on
/// the calling thread with zero dispatch overhead.
pub const MULTI_WORK_THRESHOLD: usize = 1 << 16;

thread_local! {
    /// Reused all-zero imaginary parameter plane for real-only sweeps.
    static ZERO_PARAMS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Configured pool width.
///
/// Delegates to the shared [`zym_core::configured_num_threads`] parser, which
/// honours `RAYON_NUM_THREADS` (the benchmark's 1-thread leg sets it) and
/// caches the result so the per-call cost is one atomic load.
#[cfg(not(target_arch = "wasm32"))]
fn worker_width() -> usize {
    zym_core::configured_num_threads()
}

/// Points per parallel chunk for a batch of `n` points, or `0` for "keep it
/// serial".
///
/// Large batches are split into [`MULTI_CHUNK_PTS`] chunks; when that would
/// leave a worker without a chunk the split shrinks to one range per worker.
/// Every chunk *boundary* is a multiple of [`L1_TILE_PTS`], so the tile grid
/// never moves and results are independent of the chunk split.
fn multi_chunk_pts(n: usize, n_instrs: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        // No threads on `wasm32-unknown-unknown`: one sequential pass.
        let _ = (n, n_instrs);
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let width = worker_width();
        if width <= 1 || n.saturating_mul(n_instrs.max(1)) < MULTI_WORK_THRESHOLD {
            return 0;
        }
        let even = n.div_ceil(width).max(1);
        let even = even.div_ceil(L1_TILE_PTS) * L1_TILE_PTS;
        MULTI_CHUNK_PTS.min(even).max(L1_TILE_PTS.min(n))
    }
}

/// Runs `f(start, end)` over the aligned chunk partition of `0..n`.
fn dispatch_multi(n: usize, chunk: usize, f: impl Fn(usize, usize) + Sync) {
    if chunk == 0 || chunk >= n {
        f(0, n);
        return;
    }
    let n_tasks = n.div_ceil(chunk);
    #[cfg(target_arch = "wasm32")]
    {
        for ci in 0..n_tasks {
            let start = ci * chunk;
            f(start, (start + chunk).min(n));
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // `zym_core::for_each` is the persistent spin pool: its workers stay
        // hot between sweeps, matching the p5d4 low-latency dispatch pattern
        // instead of paying a cold Rayon wake per chunk.
        zym_core::for_each(n_tasks, |ci| {
            let start = ci * chunk;
            f(start, (start + chunk).min(n));
        });
    }
}

/// Shared length check for the multi-output entry points: every column must
/// have the same number of points.
fn multi_n_pts(lens: impl Iterator<Item = usize>) -> Result<usize, JitError> {
    let mut n: Option<usize> = None;
    for (column, len) in lens.enumerate() {
        match n {
            None => n = Some(len),
            Some(expected) if len != expected => {
                return Err(JitError::ColumnLength {
                    column,
                    expected,
                    got: len,
                });
            }
            Some(_) => {}
        }
    }
    Ok(n.unwrap_or(0))
}

fn with_zero_im<R>(n: usize, f: impl FnOnce(&[f64]) -> R) -> R {
    ZERO_PARAMS.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < n {
            buf.resize(n, 0.0);
        }
        f(&buf[..n])
    })
}

fn check_multi_inputs(
    program: &FlatProgram,
    n_vars: usize,
    n_params: usize,
    n_outs: usize,
) -> Result<(), JitError> {
    program.validate()?;
    if n_vars != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: n_vars,
        });
    }
    if n_params != program.n_params {
        return Err(JitError::ParamMismatch {
            expected: program.n_params,
            got: n_params,
        });
    }
    let expected = program.output_slots.len();
    if n_outs != expected {
        return Err(JitError::OutputMismatch {
            expected,
            got: n_outs,
        });
    }
    Ok(())
}

/// Zero-allocation real multi-output batch evaluation.
///
/// `vars[v][p]` are the per-point columns, `params[j]` the per-sweep scalars
/// and `outs[k][p]` the `K` outputs of a fused programme. Everything runs in
/// [`L1_TILE_PTS`]-point tiles; batches above [`MULTI_WORK_THRESHOLD`]
/// instructions-points are spread over the persistent spin pool.
pub fn eval_multi_real_into(
    program: &FlatProgram,
    vars: &[&[f64]],
    params: &[f64],
    outs: &mut [&mut [f64]],
) -> Result<(), JitError> {
    if !program.complex_consts.is_empty() {
        return Err(JitError::UnsupportedOp {
            op: "complex constant in the real multi-output evaluator",
        });
    }
    check_multi_inputs(program, vars.len(), params.len(), outs.len())?;
    let n = multi_n_pts(
        vars.iter()
            .map(|c| c.len())
            .chain(outs.iter().map(|c| c.len())),
    )?;
    if n == 0 {
        return Ok(());
    }
    ensure_native(program, false, n);
    let cols = collect_cols(outs);
    let var_ptrs = VarPtrs {
        ptrs: vars.iter().map(|c| c.as_ptr()).collect(),
    };
    let chunk = multi_chunk_pts(n, program.instrs.len());
    dispatch_multi(n, chunk, |start, end| {
        with_scratch(program.scratch_len(), |scratch| {
            let mut s = start;
            while s < end {
                let e = (s + L1_TILE_PTS).min(end);
                run_range(
                    program,
                    var_ptrs.as_slice(),
                    params,
                    cols.as_slice(),
                    s,
                    e,
                    scratch,
                );
                s = e;
            }
        });
    });
    Ok(())
}

/// Zero-allocation complex SoA multi-output batch evaluation.
///
/// `vars_re[v][p]` / `vars_im[v][p]` are the per-point planes,
/// `params_re[j]` / `params_im[j]` the per-sweep scalars and
/// `outs_re[k][p]` / `outs_im[k][p]` the `K` outputs.
pub fn eval_multi_complex_soa_into(
    program: &FlatProgram,
    vars_re: &[&[f64]],
    vars_im: &[&[f64]],
    params_re: &[f64],
    params_im: &[f64],
    outs_re: &mut [&mut [f64]],
    outs_im: &mut [&mut [f64]],
) -> Result<(), JitError> {
    check_multi_inputs(program, vars_re.len(), params_re.len(), outs_re.len())?;
    if vars_im.len() != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: vars_im.len(),
        });
    }
    if params_im.len() != program.n_params {
        return Err(JitError::ParamMismatch {
            expected: program.n_params,
            got: params_im.len(),
        });
    }
    if outs_im.len() != program.output_slots.len() {
        return Err(JitError::OutputMismatch {
            expected: program.output_slots.len(),
            got: outs_im.len(),
        });
    }
    let n = multi_n_pts(
        vars_re
            .iter()
            .map(|c| c.len())
            .chain(vars_im.iter().map(|c| c.len()))
            .chain(outs_re.iter().map(|c| c.len()))
            .chain(outs_im.iter().map(|c| c.len())),
    )?;
    if n == 0 {
        return Ok(());
    }
    ensure_native(program, true, n);
    let cols = collect_complex_cols(outs_re, outs_im);
    let pp = ParamPlanes {
        re: params_re,
        im: params_im,
    };
    let chunk = multi_chunk_pts(n, program.instrs.len());
    dispatch_multi(n, chunk, |start, end| {
        with_complex_scratch(program.scratch_len(), |sre, sim| {
            let mut s = start;
            while s < end {
                let e = (s + L1_TILE_PTS).min(end);
                run_complex_range(program, vars_re, vars_im, pp, &cols, s, e, sre, sim);
                s = e;
            }
        });
    });
    Ok(())
}

/// Complex SoA multi-output batch with *real* per-sweep params.
///
/// The imaginary parameter plane is zero, which is the standard case for
/// physical R/L/C component sweeps.
pub fn eval_multi_complex_soa_real_params_into(
    program: &FlatProgram,
    vars_re: &[&[f64]],
    vars_im: &[&[f64]],
    params: &[f64],
    outs_re: &mut [&mut [f64]],
    outs_im: &mut [&mut [f64]],
) -> Result<(), JitError> {
    with_zero_im(program.n_params, |im| {
        eval_multi_complex_soa_into(program, vars_re, vars_im, params, im, outs_re, outs_im)
    })
}

/// One thread-local AoS -> SoA -> AoS conversion workspace.
///
/// Four column-major planes of [`L1_TILE_PTS`] points per column. The buffers
/// only grow when a programme needs more columns, so steady-state evaluation
/// performs no heap allocation at all.
struct AosScratch {
    in_re: Vec<f64>,
    in_im: Vec<f64>,
    out_re: Vec<f64>,
    out_im: Vec<f64>,
}

impl AosScratch {
    const fn new() -> Self {
        Self {
            in_re: Vec::new(),
            in_im: Vec::new(),
            out_re: Vec::new(),
            out_im: Vec::new(),
        }
    }

    /// Reserves `n_vars` input and `n_outs` output tile planes and returns the
    /// four disjoint tile-local scratch slices.
    fn planes(
        &mut self,
        n_vars: usize,
        n_outs: usize,
    ) -> (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
        let need_in = n_vars * L1_TILE_PTS;
        let need_out = n_outs * L1_TILE_PTS;
        if self.in_re.len() < need_in {
            self.in_re.resize(need_in, 0.0);
            self.in_im.resize(need_in, 0.0);
        }
        if self.out_re.len() < need_out {
            self.out_re.resize(need_out, 0.0);
            self.out_im.resize(need_out, 0.0);
        }
        (
            &mut self.in_re[..need_in],
            &mut self.in_im[..need_in],
            &mut self.out_re[..need_out],
            &mut self.out_im[..need_out],
        )
    }
}

thread_local! {
    static AOS_SCRATCH: RefCell<AosScratch> = const { RefCell::new(AosScratch::new()) };
}

/// AoS `complex128` column pointers for the multi-output adapter.
struct AosCols {
    vars: SmallVec<[*const [f64; 2]; INLINE_COLS]>,
    outs: SmallVec<[*mut [f64; 2]; INLINE_COLS]>,
}

// SAFETY: every worker writes a disjoint point range of every output column,
// and the ranges never overlap because the chunk partition covers `0..n`.
unsafe impl Send for AosCols {}
unsafe impl Sync for AosCols {}

/// Deinterleaves one chunk of AoS inputs into the tile planes, runs the same
/// complex SoA kernel the SoA entry point uses, and interleaves the results.
fn run_aos_range(
    program: &FlatProgram,
    cols: &AosCols,
    params: ParamPlanes<'_>,
    start: usize,
    end: usize,
) {
    let n_vars = program.n_inputs;
    let n_outs = program.output_slots.len();
    with_complex_scratch(program.scratch_len(), |sre, sim| {
        AOS_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let (in_re_buf, in_im_buf, out_re_buf, out_im_buf) = scratch.planes(n_vars, n_outs);
            let mut s = start;
            while s < end {
                let e = (s + L1_TILE_PTS).min(end);
                let len = e - s;
                // AoS -> SoA, tile local.
                for v in 0..n_vars {
                    let base = v * L1_TILE_PTS;
                    // SAFETY: every column holds `n_pts` entries (validated by
                    // the caller) and chunks are disjoint point ranges.
                    let src = unsafe { std::slice::from_raw_parts(cols.vars[v].add(s), len) };
                    let re = &mut in_re_buf[base..base + len];
                    let im = &mut in_im_buf[base..base + len];
                    for j in 0..len {
                        re[j] = src[j][0];
                        im[j] = src[j][1];
                    }
                }
                let mut in_re: SmallVec<[&[f64]; INLINE_COLS]> = SmallVec::with_capacity(n_vars);
                let mut in_im: SmallVec<[&[f64]; INLINE_COLS]> = SmallVec::with_capacity(n_vars);
                for v in 0..n_vars {
                    let base = v * L1_TILE_PTS;
                    in_re.push(&in_re_buf[base..base + len]);
                    in_im.push(&in_im_buf[base..base + len]);
                }
                let mut out_re: SmallVec<[*mut f64; INLINE_COLS]> = SmallVec::with_capacity(n_outs);
                let mut out_im: SmallVec<[*mut f64; INLINE_COLS]> = SmallVec::with_capacity(n_outs);
                for o in 0..n_outs {
                    let base = o * L1_TILE_PTS;
                    out_re.push(unsafe { out_re_buf.as_mut_ptr().add(base) });
                    out_im.push(unsafe { out_im_buf.as_mut_ptr().add(base) });
                }
                let out_cols = OutComplexCols {
                    re: out_re,
                    im: out_im,
                };
                // Tile-local indices keep the 8-lane group boundaries aligned
                // with the SoA path, so the two adapters agree bit for bit.
                run_complex_range(program, &in_re, &in_im, params, &out_cols, 0, len, sre, sim);
                // SoA -> AoS, tile local.
                for o in 0..n_outs {
                    let base = o * L1_TILE_PTS;
                    // SAFETY: as above; `s + len <= n_pts`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(cols.outs[o].add(s), len) };
                    for j in 0..len {
                        dst[j] = [out_re_buf[base + j], out_im_buf[base + j]];
                    }
                }
                s = e;
            }
        });
    });
}

/// Zero-allocation AoS `complex128` multi-output batch evaluation.
///
/// `vars[v][p]` and `outs[k][p]` are interleaved `[re, im]` pairs and
/// `params[j]` are real per-sweep scalars. Each 64-point tile is
/// deinterleaved into thread-local SoA scratch, evaluated by the standard
/// complex SoA kernel and interleaved back, with no full-array temporary.
pub fn eval_multi_complex_aos_into(
    program: &FlatProgram,
    vars: &[&[[f64; 2]]],
    params: &[f64],
    outs: &mut [&mut [[f64; 2]]],
) -> Result<(), JitError> {
    check_multi_inputs(program, vars.len(), params.len(), outs.len())?;
    let n = multi_n_pts(
        vars.iter()
            .map(|c| c.len())
            .chain(outs.iter().map(|c| c.len())),
    )?;
    if n == 0 {
        return Ok(());
    }
    ensure_native(program, true, n);
    let cols = AosCols {
        vars: vars.iter().map(|c| c.as_ptr()).collect(),
        outs: outs.iter_mut().map(|c| c.as_mut_ptr()).collect(),
    };
    let chunk = multi_chunk_pts(n, program.instrs.len());
    with_zero_im(program.n_params, |im| {
        let pp = ParamPlanes { re: params, im };
        dispatch_multi(n, chunk, |start, end| {
            run_aos_range(program, &cols, pp, start, end);
        });
    });
    Ok(())
}

// ----------------------------------------------------------------------
// Test/benchmark entry points
// ----------------------------------------------------------------------

/// Forces the portable 4-lane `wide::f64x4` kernel.
pub fn eval_batch_wide4(
    program: &FlatProgram,
    inputs: &[&[f64]],
    outputs: &mut [&mut [f64]],
) -> Result<(), JitError> {
    let n_pts = validate_batch(program, inputs, outputs)?;
    if n_pts == 0 {
        return Ok(());
    }
    let cols = collect_cols(outputs);
    let vars: SmallVec<[*const f64; INLINE_COLS]> = inputs.iter().map(|c| c.as_ptr()).collect();
    with_scratch(program.scratch_len(), |scratch| {
        eval_range_wide4(program, &vars, &[], &cols.ptrs, 0, n_pts, scratch);
    });
    Ok(())
}

/// Forces the 8-lane AVX2/FMA kernel (falls back to `wide` when unavailable).
pub fn eval_batch_8lane(
    program: &FlatProgram,
    inputs: &[&[f64]],
    outputs: &mut [&mut [f64]],
) -> Result<(), JitError> {
    #[cfg(target_arch = "x86_64")]
    if !avx2_fma_available() {
        return eval_batch_wide4(program, inputs, outputs);
    }
    let n_pts = validate_batch(program, inputs, outputs)?;
    if n_pts == 0 {
        return Ok(());
    }
    let cols = collect_cols(outputs);
    let vars: SmallVec<[*const f64; INLINE_COLS]> = inputs.iter().map(|c| c.as_ptr()).collect();
    with_scratch(program.scratch_len(), |scratch| {
        run_range(
            program,
            vars.as_slice(),
            &[],
            cols.as_slice(),
            0,
            n_pts,
            scratch,
        );
    });
    Ok(())
}

/// Name of the SIMD kernel the runtime dispatcher would select.
pub fn simd_kernel_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma_available() {
        return "avx2-fma-8lane";
    }
    "wide-f64x4"
}

// ----------------------------------------------------------------------
// F32 reference evaluator (mirrors the WGSL F32 profile on the CPU)
// ----------------------------------------------------------------------

fn powi_f32(mut base: f32, k: i32) -> f32 {
    if k == 0 {
        return 1.0;
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let mut acc = 1.0f32;
    while e > 0 {
        if e & 1 == 1 {
            acc *= base;
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    if neg {
        1.0 / acc
    } else {
        acc
    }
}

fn hypot2_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    let ax = a.abs();
    let bx = b.abs();
    let hi = ax.max(bx);
    let lo = ax.min(bx);
    if hi == 0.0 {
        0.0
    } else if !hi.is_finite() {
        hi
    } else {
        let r = lo / hi;
        hi * (1.0 + r * r).sqrt()
    }
}

fn logsumexp2_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    if !hi.is_finite() {
        return hi;
    }
    // Mirrors the WGSL helper (`log(1 + exp(lo - hi))`).
    hi + (1.0 + (lo - hi).exp()).ln()
}

fn eval_unary_f32(op: Opcode, x: f32) -> f32 {
    match op {
        Opcode::Neg => -x,
        Opcode::Recip => 1.0 / x,
        Opcode::Square => x * x,
        Opcode::Sin => x.sin(),
        Opcode::Cos => x.cos(),
        Opcode::Tan => x.tan(),
        Opcode::Cot => x.cos() / x.sin(),
        Opcode::Sec => 1.0 / x.cos(),
        Opcode::Csc => 1.0 / x.sin(),
        Opcode::Exp => x.exp(),
        Opcode::Log => x.ln(),
        Opcode::Sqrt => x.sqrt(),
        Opcode::Abs => x.abs(),
        Opcode::Sinh => x.sinh(),
        Opcode::Cosh => x.cosh(),
        Opcode::Tanh => x.tanh(),
        Opcode::Asin => x.asin(),
        Opcode::Atan => x.atan(),
        _ => f32::NAN,
    }
}

/// Scalar `f32` evaluation used to check the WGSL F32 profile without a GPU.
pub fn eval_batch_f32_reference(
    program: &FlatProgram,
    inputs: &[&[f32]],
    outputs: &mut [&mut [f32]],
) -> Result<(), JitError> {
    program.validate()?;
    // The F32 profile mirrors the WGSL shader, which only models params for
    // real `f64` programmes; a parameterised programme must use the f64
    // multi-output kernels instead of silently reading nothing.
    reject_params(program)?;
    if !program.complex_consts.is_empty() {
        return Err(JitError::UnsupportedOp {
            op: "complex constant in the real f32 evaluator",
        });
    }
    if inputs.len() != program.n_inputs {
        return Err(JitError::InputMismatch {
            expected: program.n_inputs,
            got: inputs.len(),
        });
    }
    if outputs.len() != program.output_slots.len() {
        return Err(JitError::OutputMismatch {
            expected: program.output_slots.len(),
            got: outputs.len(),
        });
    }
    let n_pts = inputs
        .iter()
        .map(|c| c.len())
        .chain(outputs.iter().map(|c| c.len()))
        .max()
        .unwrap_or(0);
    for (i, c) in inputs.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    for (i, c) in outputs.iter().enumerate() {
        if c.len() != n_pts {
            return Err(JitError::ColumnLength {
                column: i,
                expected: n_pts,
                got: c.len(),
            });
        }
    }
    let mut scratch = vec![0.0f32; program.scratch_len()];
    for p in 0..n_pts {
        for ins in &program.instrs {
            let dst = ins.dst as usize;
            let s0 = ins.src0 as usize;
            let s1 = ins.src1 as usize;
            match ins.op_kind().expect("validated opcode") {
                Opcode::LoadInput => scratch[dst] = inputs[s0][p],
                Opcode::LoadConst => scratch[dst] = program.consts[s0] as f32,
                Opcode::Add => scratch[dst] = scratch[s0] + scratch[s1],
                Opcode::Sub => scratch[dst] = scratch[s0] - scratch[s1],
                Opcode::Mul => scratch[dst] = scratch[s0] * scratch[s1],
                Opcode::Div => scratch[dst] = scratch[s0] / scratch[s1],
                Opcode::FmaAcc => {
                    scratch[dst] = scratch[s0].mul_add(scratch[s1], scratch[dst]);
                }
                Opcode::Hypot2 => {
                    scratch[dst] = hypot2_f32(scratch[s0], scratch[s1]);
                }
                Opcode::LogSumExp2 => {
                    scratch[dst] = logsumexp2_f32(scratch[s0], scratch[s1]);
                }
                Opcode::Powi => {
                    scratch[dst] = powi_f32(scratch[s0], ins.exponent() as i32);
                }
                Opcode::Powf => {
                    scratch[dst] = scratch[s0].powf(scratch[s1]);
                }
                op => scratch[dst] = eval_unary_f32(op, scratch[s0]),
            }
        }
        for (o, &slot) in outputs.iter_mut().zip(&program.output_slots) {
            o[p] = scratch[slot as usize];
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------
// `wasm32` + `simd128` two-lane `f64x2` complex kernel
// ----------------------------------------------------------------------

/// Two-lane `f64x2` complex fast path for `wasm32` with
/// `-C target-feature=+simd128`.
///
/// `wide::f64x4` has no `simd128` implementation, so the portable 4-lane
/// complex kernel lowers to four scalar `f64` operations per instruction visit
/// on Wasm. `simd128` registers hold exactly two `f64` lanes, and a complex
/// value already needs two planes (re/im), so this kernel evaluates two points
/// per visit with real vector arithmetic: the A/B in
/// `crates/zym-wasm/tests/node_suite.mjs` measures ~1.3-1.4x on a 100k-point
/// three-output Bode sweep, while the *real* 2-lane variant measured slower
/// than the 4-lane scalar kernel and is therefore not wired in.
///
/// The scratch layout is the existing `CSTRIDE = 8` complex stride; lanes 0/1
/// hold the two live points, so the scalar tail reuses
/// [`eval_point_complex_soa`] unchanged. Transcendental opcodes route through
/// the same per-lane helpers as the scalar kernel; `Mul`/`FmaAcc` use two
/// roundings instead of a fused multiply-add (Wasm SIMD has no FMA).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd2 {
    use super::*;
    use core::arch::wasm32::{
        f64x2_add, f64x2_div, f64x2_extract_lane, f64x2_mul, f64x2_neg, f64x2_replace_lane,
        f64x2_splat, f64x2_sub, v128, v128_load, v128_store,
    };

    /// Points evaluated per instruction visit.
    const PAIR: usize = 2;

    #[inline(always)]
    fn lane0(v: v128) -> f64 {
        f64x2_extract_lane::<0>(v)
    }

    #[inline(always)]
    fn lane1(v: v128) -> f64 {
        f64x2_extract_lane::<1>(v)
    }

    #[inline(always)]
    fn pair(a: f64, b: f64) -> v128 {
        f64x2_replace_lane::<1>(f64x2_splat(a), b)
    }

    #[inline(always)]
    fn splat(x: f64) -> v128 {
        f64x2_splat(x)
    }

    /// Loads lanes 0..2 of `slot` (stride-aware, unaligned).
    #[inline(always)]
    fn load2(plane: &[f64], slot: u16) -> v128 {
        let at = slot as usize * CSTRIDE;
        // SAFETY: `with_complex_scratch` sizes every slot to `CSTRIDE` lanes,
        // so `at + 1` is in bounds; `v128_load` is an unaligned load.
        unsafe { v128_load(plane.as_ptr().add(at).cast::<v128>()) }
    }

    /// Stores lanes 0..2 of `slot`.
    #[inline(always)]
    fn store2(plane: &mut [f64], slot: u16, v: v128) {
        let at = slot as usize * CSTRIDE;
        // SAFETY: as `load2`; `slot` is a validated destination.
        unsafe { v128_store(plane.as_mut_ptr().add(at).cast::<v128>(), v) }
    }

    fn cmul2(ar: v128, ai: v128, br: v128, bi: v128) -> (v128, v128) {
        (
            f64x2_sub(f64x2_mul(ar, br), f64x2_mul(ai, bi)),
            f64x2_add(f64x2_mul(ar, bi), f64x2_mul(ai, br)),
        )
    }

    fn cdiv2(ar: v128, ai: v128, br: v128, bi: v128) -> (v128, v128) {
        let den = f64x2_add(f64x2_mul(br, br), f64x2_mul(bi, bi));
        if [lane0(den), lane1(den)]
            .iter()
            .all(|&d| d.is_finite() && d >= f64::MIN_POSITIVE)
        {
            let inv = f64x2_div(splat(1.0), den);
            (
                f64x2_mul(f64x2_add(f64x2_mul(br, ar), f64x2_mul(ai, bi)), inv),
                f64x2_mul(f64x2_sub(f64x2_mul(br, ai), f64x2_mul(ar, bi)), inv),
            )
        } else {
            // Smith's overflow/underflow-safe fallback, per lane.
            let z0 = super::cdiv_smith([lane0(ar), lane0(ai)], [lane0(br), lane0(bi)]);
            let z1 = super::cdiv_smith([lane1(ar), lane1(ai)], [lane1(br), lane1(bi)]);
            (pair(z0[0], z1[0]), pair(z0[1], z1[1]))
        }
    }

    #[inline(always)]
    fn crecip2(br: v128, bi: v128) -> (v128, v128) {
        let den = f64x2_add(f64x2_mul(br, br), f64x2_mul(bi, bi));
        (f64x2_div(br, den), f64x2_div(f64x2_neg(bi), den))
    }

    fn cpowi2(mut bre: v128, mut bim: v128, k: i32) -> (v128, v128) {
        if k == 0 {
            return (splat(1.0), splat(0.0));
        }
        let neg = k < 0;
        let mut e = k.unsigned_abs();
        let (mut acc_re, mut acc_im) = (splat(1.0), splat(0.0));
        while e > 0 {
            if e & 1 == 1 {
                let (r, i) = cmul2(acc_re, acc_im, bre, bim);
                acc_re = r;
                acc_im = i;
            }
            e >>= 1;
            if e > 0 {
                let (r, i) = cmul2(bre, bim, bre, bim);
                bre = r;
                bim = i;
            }
        }
        if neg {
            crecip2(acc_re, acc_im)
        } else {
            (acc_re, acc_im)
        }
    }

    /// One complex instruction for points `p` and `p + 1`.
    fn exec_complex2(
        program: &FlatProgram,
        ins: &Instr8,
        in_re: &[&[f64]],
        in_im: &[&[f64]],
        params: ParamPlanes<'_>,
        p: usize,
        sre: &mut [f64],
        sim: &mut [f64],
    ) {
        let dst = ins.dst;
        let s0 = ins.src0;
        let s1 = ins.src1;
        let op = ins.op_kind().expect("validated opcode");
        match op {
            Opcode::LoadInput => {
                let col = s0 as usize;
                let (re, im) = (in_re[col], in_im[col]);
                store2(sre, dst, pair(re[p], re[p + 1]));
                store2(sim, dst, pair(im[p], im[p + 1]));
            }
            Opcode::LoadParam => {
                let j = s0 as usize;
                store2(sre, dst, splat(params.re[j]));
                store2(sim, dst, splat(params.im[j]));
            }
            Opcode::LoadConst => {
                store2(sre, dst, splat(program.consts[s0 as usize]));
                store2(sim, dst, splat(0.0));
            }
            Opcode::LoadComplexConst => {
                let c = program.complex_consts[s0 as usize];
                store2(sre, dst, splat(c[0]));
                store2(sim, dst, splat(c[1]));
            }
            Opcode::Add => {
                store2(sre, dst, f64x2_add(load2(sre, s0), load2(sre, s1)));
                store2(sim, dst, f64x2_add(load2(sim, s0), load2(sim, s1)));
            }
            Opcode::Sub => {
                store2(sre, dst, f64x2_sub(load2(sre, s0), load2(sre, s1)));
                store2(sim, dst, f64x2_sub(load2(sim, s0), load2(sim, s1)));
            }
            Opcode::Mul => {
                let (re, im) = cmul2(
                    load2(sre, s0),
                    load2(sim, s0),
                    load2(sre, s1),
                    load2(sim, s1),
                );
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            Opcode::Div => {
                let (re, im) = cdiv2(
                    load2(sre, s0),
                    load2(sim, s0),
                    load2(sre, s1),
                    load2(sim, s1),
                );
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            Opcode::Recip => {
                let (re, im) = crecip2(load2(sre, s0), load2(sim, s0));
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            Opcode::Neg => {
                store2(sre, dst, f64x2_neg(load2(sre, s0)));
                store2(sim, dst, f64x2_neg(load2(sim, s0)));
            }
            Opcode::Square => {
                let (ar, ai) = (load2(sre, s0), load2(sim, s0));
                let (re, im) = cmul2(ar, ai, ar, ai);
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            Opcode::FmaAcc => {
                let (ar, ai) = (load2(sre, s0), load2(sim, s0));
                let (br, bi) = (load2(sre, s1), load2(sim, s1));
                let dr = load2(sre, dst);
                let di = load2(sim, dst);
                let re = f64x2_add(f64x2_sub(f64x2_mul(ar, br), f64x2_mul(ai, bi)), dr);
                let im = f64x2_add(f64x2_add(f64x2_mul(ar, bi), f64x2_mul(ai, br)), di);
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            Opcode::Powi => {
                let (re, im) = cpowi2(load2(sre, s0), load2(sim, s0), ins.exponent() as i32);
                store2(sre, dst, re);
                store2(sim, dst, im);
            }
            _ => {
                // Per-lane scalar complex path for `Hypot2`, `LogSumExp2`,
                // `Powf` and transcendental unary opcodes.
                let ar = load2(sre, s0);
                let ai = load2(sim, s0);
                let br = load2(sre, s1);
                let bi = load2(sim, s1);
                let (z0, z1) = match op {
                    Opcode::Hypot2 => (
                        hypot2_complex([lane0(ar), lane0(ai)], [lane0(br), lane0(bi)]),
                        hypot2_complex([lane1(ar), lane1(ai)], [lane1(br), lane1(bi)]),
                    ),
                    Opcode::LogSumExp2 => (
                        logsumexp2_complex([lane0(ar), lane0(ai)], [lane0(br), lane0(bi)]),
                        logsumexp2_complex([lane1(ar), lane1(ai)], [lane1(br), lane1(bi)]),
                    ),
                    Opcode::Powf => (
                        crate::interp::cpowf([lane0(ar), lane0(ai)], [lane0(br), lane0(bi)]),
                        crate::interp::cpowf([lane1(ar), lane1(ai)], [lane1(br), lane1(bi)]),
                    ),
                    other => (
                        crate::interp::eval_unary_complex(other, [lane0(ar), lane0(ai)]),
                        crate::interp::eval_unary_complex(other, [lane1(ar), lane1(ai)]),
                    ),
                };
                store2(sre, dst, pair(z0[0], z1[0]));
                store2(sim, dst, pair(z0[1], z1[1]));
            }
        }
    }

    /// Complex tile range using the 2-lane kernel.
    pub(super) fn eval_range_complex2(
        program: &FlatProgram,
        in_re: &[&[f64]],
        in_im: &[&[f64]],
        params: ParamPlanes<'_>,
        out: &OutComplexCols,
        start: usize,
        end: usize,
        sre: &mut [f64],
        sim: &mut [f64],
    ) {
        let mut p = start;
        while p + PAIR <= end {
            for ins in &program.instrs {
                exec_complex2(program, ins, in_re, in_im, params, p, sre, sim);
            }
            for (o, &slot) in program.output_slots.iter().enumerate() {
                let re = load2(sre, slot);
                let im = load2(sim, slot);
                let a = [lane0(re), lane1(re)];
                let b = [lane0(im), lane1(im)];
                // SAFETY: `p + PAIR <= end <= n_pts` and chunks are disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(a.as_ptr(), out.re[o].add(p), PAIR);
                    std::ptr::copy_nonoverlapping(b.as_ptr(), out.im[o].add(p), PAIR);
                }
            }
            p += PAIR;
        }
        if p < end {
            for q in p..end {
                super::eval_point_complex_soa(program, in_re, in_im, params, q, out, sre, sim);
            }
        }
    }
}
