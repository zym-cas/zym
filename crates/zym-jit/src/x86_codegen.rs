//! Pure-Rust x86-64 code generator for the native micro-JIT.
//!
//! Two runtime-selected tiers share one backend:
//!
//! * [`NativeIsa::Avx2`] — VEX-encoded AVX2 + FMA over four `f64` lanes
//!   (`ymm4..ymm15` allocatable, `ymm0..ymm3` scratch);
//! * [`NativeIsa::Avx512`] — EVEX-encoded AVX-512F/DQ/VL over eight lanes
//!   (`zmm4..zmm31` allocatable, `zmm0..zmm3` scratch).
//!
//! The generator is intentionally small: a straight-line encoder, a static
//! frequency-based register allocator with 64-byte stack spills, the shared
//! [`crate::wasm_codegen::analyze_invariants`] hoisting pass, and one cold
//! branch for under/overflow-safe complex division. No external assembler or
//! JIT crate is involved.
//!
//! Unsupported shapes bail out to the interpreter (`Ok(None)`) instead of
//! failing: Fp30 programmes, > [`MAX_JIT_INSTRS`] instructions, unsupported
//! opcodes and frames larger than [`MAX_FRAME_BYTES`].

use std::sync::{Arc, OnceLock};

use crate::ir::{FlatProgram, Instr8, Opcode};
use crate::wasm_codegen::{analyze_invariants, InvariantPlan};
use crate::x86_exec::{
    detect_native_isa, native_isa_available, ExecBuf, JitCallArgs, JitEntryFn, JitHelperTable,
    NativeIsa,
};
use crate::x86_helpers::HELPERS;
use crate::JitError;

mod inline_math;

/// Hard cap on instructions handed to the native tier.
pub const MAX_JIT_INSTRS: usize = 65_536;
/// Hard cap on the emitted stack frame (spills + saves + scratch).
pub const MAX_FRAME_BYTES: usize = 1 << 20;

/// Sentinel for "no vvvv source": the VEX/EVEX field is encoded as 1111b.
const VNONE: u8 = 0xFF;
/// Six broadcast constants: one, zero, sign mask, abs mask, MIN_POSITIVE, inf.
const N_CONSTS: i32 = 6;
/// Helper scratch buffers: four inputs + four outputs (64 bytes each).
const N_HELPER_BUFS: i32 = 8;
/// Extra 64-byte slots used by the inline transcendentals (only reserved when
/// the programme actually contains one, so algebra/complex frames stay small).
const N_INLINE_SCRATCH: i32 = 4;

/// Real or complex SoA code generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeMode {
    Real,
    Complex,
}

/// A compiled native kernel with W^X executable code.
///
/// The kernel is immutable, `Send + Sync`, and can be shared by any number of
/// threads (each call supplies its own chunk pointers/params).
pub struct NativeKernel {
    exec: ExecBuf,
    isa: NativeIsa,
    mode: NativeMode,
    n_inputs: usize,
    n_outputs: usize,
    n_params: usize,
}

impl std::fmt::Debug for NativeKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeKernel")
            .field("isa", &self.isa)
            .field("mode", &self.mode)
            .field("n_inputs", &self.n_inputs)
            .field("n_outputs", &self.n_outputs)
            .field("n_params", &self.n_params)
            .field("code_len", &self.exec.len())
            .finish()
    }
}

impl NativeKernel {
    /// Emits `program` for `isa`/`mode`, or returns `Ok(None)` when the
    /// programme (or host) is not a candidate.
    pub fn compile_with_isa(
        program: &FlatProgram,
        isa: NativeIsa,
        mode: NativeMode,
    ) -> Result<Option<Self>, JitError> {
        if !native_isa_available(isa) {
            return Ok(None);
        }
        // Fp30-compiled programmes stay on the exact modular path.
        if !program.fp30_consts.is_empty() {
            return Ok(None);
        }
        if program.instrs.len() > MAX_JIT_INSTRS {
            return Ok(None);
        }
        if !program_supported(program, mode) {
            return Ok(None);
        }
        program.validate()?;
        let Some(code) = Builder::build(program, isa, mode)? else {
            return Ok(None);
        };
        let exec = ExecBuf::new(&code)?;
        Ok(Some(Self {
            exec,
            isa,
            mode,
            n_inputs: program.n_inputs,
            n_outputs: program.output_slots.len(),
            n_params: program.n_params,
        }))
    }

    /// Compiles with the runtime-selected ISA, or `Ok(None)` if the native
    /// tier is disabled/unavailable.
    pub fn compile(program: &FlatProgram, mode: NativeMode) -> Result<Option<Self>, JitError> {
        match detect_native_isa() {
            Some(isa) => Self::compile_with_isa(program, isa, mode),
            None => Ok(None),
        }
    }

    #[inline]
    pub fn isa(&self) -> NativeIsa {
        self.isa
    }

    #[inline]
    pub fn mode(&self) -> NativeMode {
        self.mode
    }

    #[inline]
    pub fn lane_width(&self) -> usize {
        self.isa.lane_width()
    }

    #[inline]
    pub fn lane_bytes(&self) -> usize {
        self.isa.lane_bytes()
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.exec.len()
    }

    /// Read-only view of the emitted code bytes (diagnostics/tests).
    pub fn code_bytes(&self) -> &[u8] {
        // SAFETY: the mapping is RX and immutable for `&self`.
        unsafe { std::slice::from_raw_parts(self.exec.as_ptr(), self.exec.len()) }
    }

    #[inline]
    fn entry(&self) -> JitEntryFn {
        // SAFETY: `ExecBuf` owns a page-aligned RX mapping containing exactly
        // the bytes produced by the code generator; the entry point is the
        // first byte of that mapping.
        unsafe { std::mem::transmute::<*const u8, JitEntryFn>(self.exec.as_ptr()) }
    }

    /// Runs `n_blocks` full SIMD blocks over pre-offset column pointers.
    ///
    /// # Safety
    /// Every pointer in `vars`/`outs` must be valid for
    /// `n_blocks * lane_width` readable/writable `f64`s, and `params` must
    /// match the compiled programme.
    pub unsafe fn run_real(
        &self,
        vars: &[*const f64],
        outs: &[*mut f64],
        params: *const f64,
        n_blocks: usize,
    ) {
        debug_assert_eq!(self.mode, NativeMode::Real);
        if n_blocks == 0 {
            return;
        }
        let args = JitCallArgs {
            vars: vars.as_ptr(),
            vars_im: std::ptr::null(),
            outs: outs.as_ptr(),
            outs_im: std::ptr::null_mut(),
            params,
            consts: std::ptr::null(),
            helpers: &HELPERS,
            n_blocks,
            params_complex: 0,
            math_consts: crate::jit_math::const_pool_ptr(),
        };
        (self.entry())(&args);
    }

    /// Runs `n_blocks` full SIMD blocks of complex SoA data.
    ///
    /// When `params_complex` is false, `params` points at `n_params` real
    /// scalars. When true it points at interleaved `[re, im]` pairs.
    ///
    /// # Safety
    /// As [`Self::run_real`], for both real and imaginary planes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_complex(
        &self,
        vars_re: &[*const f64],
        vars_im: &[*const f64],
        outs_re: &[*mut f64],
        outs_im: &[*mut f64],
        params: *const f64,
        n_blocks: usize,
        params_complex: bool,
    ) {
        debug_assert_eq!(self.mode, NativeMode::Complex);
        if n_blocks == 0 {
            return;
        }
        let args = JitCallArgs {
            vars: vars_re.as_ptr(),
            vars_im: vars_im.as_ptr(),
            outs: outs_re.as_ptr(),
            outs_im: outs_im.as_ptr(),
            params,
            consts: std::ptr::null(),
            helpers: &HELPERS,
            n_blocks,
            params_complex: params_complex as u32,
            math_consts: crate::jit_math::const_pool_ptr(),
        };
        (self.entry())(&args);
    }
}

fn program_supported(program: &FlatProgram, mode: NativeMode) -> bool {
    program.instrs.iter().all(|ins| {
        let Some(op) = ins.op_kind() else {
            return false;
        };
        match mode {
            NativeMode::Real => op != Opcode::LoadComplexConst,
            NativeMode::Complex => true,
        }
    })
}

// ----------------------------------------------------------------------
// Native kernel cache stored on `FlatProgram`
// ----------------------------------------------------------------------

/// Whether the auto tier should use the native kernel for `program`.
///
/// Complex SoA kernels win on every measured workload. In real mode `exp`,
/// `log`, `sin`, `cos`, `tanh` and the general `powf` are emitted inline (no
/// helper call, no live-register save/restore), so they are free for this
/// decision; the ops that still call out (`tan`, `atan`, ...) cost roughly ten
/// native instructions each because the helper needs operand staging, the
/// eight-lane half split and a live-register round trip.
///
/// `help * 16 <= instrs` keeps helper-free and helper-light DAGs native while
/// leaving small helper-dominated programmes on the interpreter. Explicit
/// [`crate::FlatProgram::prepare_native`] bypasses this gate for diagnostics.
pub(crate) fn auto_profitable(program: &FlatProgram, complex: bool) -> bool {
    if complex {
        return true;
    }
    let mut helpers = 0usize;
    let mut instrs = 0usize;
    for ins in &program.instrs {
        let Some(op) = ins.op_kind() else {
            return false;
        };
        instrs += 1;
        helpers += usize::from(matches!(
            op,
            Opcode::Tan
                | Opcode::Cot
                | Opcode::Sec
                | Opcode::Csc
                | Opcode::Sinh
                | Opcode::Cosh
                | Opcode::Asin
                | Opcode::Atan
                | Opcode::Hypot2
                | Opcode::LogSumExp2
        ));
    }
    helpers == 0 || helpers * 16 <= instrs
}

/// Lazily compiled real/complex kernels attached to a [`FlatProgram`].
///
/// Each `(mode, ISA)` pair has its own `OnceLock`, so benchmarks can force
/// AVX2 or AVX-512 on the same programme. `OnceLock` keeps the steady-state
/// check to one atomic load and no allocation; compilation happens once per
/// slot. The diagnostic toggles are process-local and never affect results.
pub struct NativeCache {
    real_avx2: OnceLock<Option<Arc<NativeKernel>>>,
    real_avx512: OnceLock<Option<Arc<NativeKernel>>>,
    complex_avx2: OnceLock<Option<Arc<NativeKernel>>>,
    complex_avx512: OnceLock<Option<Arc<NativeKernel>>>,
    /// `false` forces the interpreter for A/B timing.
    enabled: std::sync::atomic::AtomicBool,
    /// `0` = auto, `1` = AVX2, `2` = AVX-512.
    isa_override: std::sync::atomic::AtomicU8,
}

impl Default for NativeCache {
    fn default() -> Self {
        Self {
            real_avx2: OnceLock::new(),
            real_avx512: OnceLock::new(),
            complex_avx2: OnceLock::new(),
            complex_avx512: OnceLock::new(),
            enabled: std::sync::atomic::AtomicBool::new(true),
            isa_override: std::sync::atomic::AtomicU8::new(0),
        }
    }
}

impl std::fmt::Debug for NativeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeCache")
            .field("enabled", &self.enabled())
            .field("isa", &self.isa_override())
            .field("real_avx2", &self.real_avx2.get().is_some())
            .field("real_avx512", &self.real_avx512.get().is_some())
            .field("complex_avx2", &self.complex_avx2.get().is_some())
            .field("complex_avx512", &self.complex_avx512.get().is_some())
            .finish()
    }
}

impl NativeCache {
    #[inline]
    fn slot(&self, complex: bool, isa: NativeIsa) -> &OnceLock<Option<Arc<NativeKernel>>> {
        match (complex, isa) {
            (false, NativeIsa::Avx2) => &self.real_avx2,
            (false, NativeIsa::Avx512) => &self.real_avx512,
            (true, NativeIsa::Avx2) => &self.complex_avx2,
            (true, NativeIsa::Avx512) => &self.complex_avx512,
        }
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Enables/disables the native tier for this programme (diagnostics/A-B).
    #[inline]
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    pub fn isa_override(&self) -> Option<NativeIsa> {
        match self.isa_override.load(std::sync::atomic::Ordering::Relaxed) {
            1 => Some(NativeIsa::Avx2),
            2 => Some(NativeIsa::Avx512),
            _ => None,
        }
    }

    /// Forces an ISA (`None` = runtime auto-selection).
    #[inline]
    pub fn set_isa_override(&self, isa: Option<NativeIsa>) {
        let v = match isa {
            None => 0,
            Some(NativeIsa::Avx2) => 1,
            Some(NativeIsa::Avx512) => 2,
        };
        self.isa_override
            .store(v, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns the cached kernel without compiling.
    #[inline]
    pub fn cached(&self, complex: bool) -> Option<Arc<NativeKernel>> {
        if !self.enabled() {
            return None;
        }
        match self.isa_override() {
            Some(isa) => self.slot(complex, isa).get().cloned().flatten(),
            None => self
                .slot(complex, NativeIsa::Avx512)
                .get()
                .cloned()
                .flatten()
                .or_else(|| self.slot(complex, NativeIsa::Avx2).get().cloned().flatten()),
        }
    }

    /// Compiles (once) for the auto tier, applying the profitability gate.
    pub fn get_or_compile_auto(
        &self,
        program: &FlatProgram,
        complex: bool,
    ) -> Option<Arc<NativeKernel>> {
        if !self.enabled() || !auto_profitable(program, complex) {
            return None;
        }
        self.get_or_compile(program, complex)
    }

    /// Compiles (once) and returns the kernel, or `None` when unavailable.
    ///
    /// This always attempts compilation (subject to the ISA/env), bypassing
    /// [`auto_profitable`]; diagnostics and benchmarks use it to force tiers.
    pub fn get_or_compile(
        &self,
        program: &FlatProgram,
        complex: bool,
    ) -> Option<Arc<NativeKernel>> {
        if !self.enabled() {
            return None;
        }
        let isa = self.isa_override().or_else(detect_native_isa)?;
        self.slot(complex, isa)
            .get_or_init(|| {
                let mode = if complex {
                    NativeMode::Complex
                } else {
                    NativeMode::Real
                };
                match NativeKernel::compile_with_isa(program, isa, mode) {
                    Ok(Some(k)) => Some(Arc::new(k)),
                    Ok(None) | Err(_) => None,
                }
            })
            .clone()
    }
}

fn op_uses(op: Opcode) -> usize {
    match op {
        Opcode::LoadInput | Opcode::LoadConst | Opcode::LoadComplexConst | Opcode::LoadParam => 0,
        Opcode::Powi => 1,
        Opcode::Neg
        | Opcode::Recip
        | Opcode::Square
        | Opcode::Sin
        | Opcode::Cos
        | Opcode::Tan
        | Opcode::Cot
        | Opcode::Sec
        | Opcode::Csc
        | Opcode::Exp
        | Opcode::Log
        | Opcode::Sqrt
        | Opcode::Abs
        | Opcode::Sinh
        | Opcode::Cosh
        | Opcode::Tanh
        | Opcode::Asin
        | Opcode::Atan => 1,
        _ => 2,
    }
}

fn split_vars(mode: NativeMode, slot: u16, n_slots: usize) -> (usize, Option<usize>) {
    match mode {
        NativeMode::Real => (slot as usize, None),
        NativeMode::Complex => (slot as usize, Some(n_slots + slot as usize)),
    }
}

// ----------------------------------------------------------------------
// Encoder
// ----------------------------------------------------------------------

/// One operand location: an allocatable vector register or an `rsp`-relative
/// 64-byte-aligned stack slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Reg(u8),
    Stack(i32),
}

/// A deferred out-of-line slow path for an inline transcendental.
///
/// The emitted body only tests its guard mask and branches here when some lane
/// is outside the fast domain; the stub itself lives after the kernel's
/// epilogue, saves exactly the live registers, calls the exact Phase 7A helper
/// and jumps back with the result staged in scratch 0.
#[derive(Clone, Copy, Debug)]
struct ColdStub {
    /// Bound after the epilogue.
    label: usize,
    /// Continuation bound immediately after the guard branch.
    cont: usize,
    src: Loc,
    /// Second operand for an inlined binary opcode (`powf`); `None` for the
    /// unary transcendentals.
    src_b: Option<Loc>,
    helper_off: u32,
    save_mask: u32,
}

/// General-purpose register holding the math constant pool base (`rbx`,
/// callee-saved and saved/restored by the prologue/epilogue).
const RBX: u8 = 3;

/// `JitCallArgs.math_consts` offset (trailing field).
const ARGS_MATH_CONSTS: i32 = 72;

#[derive(Clone, Copy, Debug)]
enum Operand {
    Reg(u8),
    /// `[rsp + disp32]`
    MemRsp(i32),
    /// `[rax + r13]` (input/output planes)
    MemBaseIndex {
        base: u8,
        index: u8,
    },
    /// `[base + disp32]`
    MemBase(u8, i32),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[inline]
fn vfield(vvvv: u8) -> u8 {
    if vvvv == VNONE {
        0xF
    } else {
        (!vvvv) & 0xF
    }
}

#[inline]
fn vprime(vvvv: u8) -> u8 {
    if vvvv == VNONE || vvvv < 16 {
        1
    } else {
        0
    }
}

struct Builder<'a> {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
    prog: &'a FlatProgram,
    isa: NativeIsa,
    mode: NativeMode,
    lane: usize,
    lane_bytes: usize,
    slot_stride: i32,
    n_slots: usize,
    n_alloc: usize,
    comps: usize,
    plans: Vec<InvariantPlan>,
    value_locs: Vec<Loc>,
    src_def: Vec<[Option<u32>; 4]>,
    acc_def: Vec<[Option<u32>; 2]>,
    final_def: Vec<Option<u32>>,
    save_mask: Vec<u32>,
    save_base: i32,
    const_base: i32,
    helper_base: i32,
    frame: i32,
    cleanup: usize,
    stubs: Vec<ColdStub>,
}

impl<'a> Builder<'a> {
    fn build(
        prog: &'a FlatProgram,
        isa: NativeIsa,
        mode: NativeMode,
    ) -> Result<Option<Vec<u8>>, JitError> {
        let (plans, _) = analyze_invariants(prog);
        let lane = isa.lane_width();
        let lane_bytes = isa.lane_bytes();
        let n_slots = prog.num_slots as usize;
        let n_vars = match mode {
            NativeMode::Real => n_slots,
            NativeMode::Complex => 2 * n_slots,
        };
        let comps = match mode {
            NativeMode::Real => 1,
            NativeMode::Complex => 2,
        };
        let n_instrs = prog.instrs.len();
        let n_values = n_instrs * comps;
        let n_alloc = match isa {
            NativeIsa::Avx2 => 12,
            NativeIsa::Avx512 => 28,
        };
        let comp_var = |slot: u16, comp: usize| -> usize {
            let (r, i) = split_vars(mode, slot, n_slots);
            if comp == 0 {
                r
            } else {
                i.expect("complex imaginary component")
            }
        };

        // Execution order: all hoisted invariants run first (in programme
        // order), then the non-invariant loop body. Register intervals use
        // these positions, not raw instruction indices.
        let mut exec_pos = vec![0usize; n_instrs];
        let mut n_pre = 0usize;
        for (i, plan) in plans.iter().enumerate() {
            if plan.inv {
                exec_pos[i] = n_pre;
                n_pre += 1;
            }
        }
        let mut n_loop = 0usize;
        for (i, plan) in plans.iter().enumerate() {
            if !plan.inv {
                exec_pos[i] = n_pre + n_loop;
                n_loop += 1;
            }
        }
        let n_ops = n_pre + n_loop;

        // Forward pass: which definition reaches each source.
        let mut src_def = vec![[None::<u32>; 4]; n_instrs];
        let mut acc_def = vec![[None::<u32>; 2]; n_instrs];
        let mut last_def = vec![None::<u32>; n_vars];
        for i in 0..n_instrs {
            let ins = prog.instrs[i];
            let op = ins.op_kind().ok_or(JitError::Internal("bad opcode"))?;
            let uses = op_uses(op);
            for which in 0..uses {
                let slot = if which == 0 { ins.src0 } else { ins.src1 };
                for comp in 0..comps {
                    src_def[i][which * comps + comp] = last_def[comp_var(slot, comp)];
                }
            }
            if op == Opcode::FmaAcc {
                for comp in 0..comps {
                    acc_def[i][comp] = last_def[comp_var(ins.dst, comp)];
                }
            }
            let (dr, di) = split_vars(mode, ins.dst, n_slots);
            last_def[dr] = Some(i as u32);
            if let Some(v) = di {
                last_def[v] = Some(i as u32);
            }
        }
        let final_def = last_def;

        let value_id = |idx: u32, comp: usize| -> usize { idx as usize * comps + comp };
        let require = |d: Option<u32>| -> Result<u32, JitError> {
            d.ok_or(JitError::Internal("source read before definition"))
        };

        // Read frequency and loop-carried invariant flag.
        let mut use_count = vec![0u32; n_values];
        let mut loop_inv = vec![false; n_values];
        for i in 0..n_instrs {
            let ins = prog.instrs[i];
            let op = ins.op_kind().ok_or(JitError::Internal("bad opcode"))?;
            let uses = op_uses(op);
            for which in 0..uses {
                for comp in 0..comps {
                    let d = require(src_def[i][which * comps + comp])?;
                    let v = value_id(d, comp);
                    use_count[v] = use_count[v].saturating_add(1);
                    if !plans[i].inv && plans[d as usize].inv {
                        // A preheader definition consumed inside the loop must
                        // survive every iteration and every helper call.
                        loop_inv[v] = true;
                    }
                }
            }
            if op == Opcode::FmaAcc {
                for comp in 0..comps {
                    let d = require(acc_def[i][comp])?;
                    let v = value_id(d, comp);
                    use_count[v] = use_count[v].saturating_add(1);
                    if !plans[i].inv && plans[d as usize].inv {
                        loop_inv[v] = true;
                    }
                }
            }
        }
        for &o in &prog.output_slots {
            for comp in 0..comps {
                let d = require(final_def[comp_var(o, comp)])?;
                use_count[value_id(d, comp)] = use_count[value_id(d, comp)].saturating_add(1);
            }
        }

        // Live intervals in execution order.
        let mut start = vec![usize::MAX; n_values];
        let mut end = vec![0usize; n_values];
        for i in 0..n_instrs {
            for comp in 0..comps {
                let v = value_id(i as u32, comp);
                if use_count[v] > 0 {
                    start[v] = exec_pos[i];
                    end[v] = exec_pos[i];
                }
            }
        }
        for i in 0..n_instrs {
            let op = prog.instrs[i]
                .op_kind()
                .ok_or(JitError::Internal("bad opcode"))?;
            let uses = op_uses(op);
            for which in 0..uses {
                for comp in 0..comps {
                    let d = require(src_def[i][which * comps + comp])?;
                    let v = value_id(d, comp);
                    end[v] = end[v].max(exec_pos[i]);
                }
            }
            if op == Opcode::FmaAcc {
                for comp in 0..comps {
                    let d = require(acc_def[i][comp])?;
                    let v = value_id(d, comp);
                    end[v] = end[v].max(exec_pos[i]);
                }
            }
        }
        for &o in &prog.output_slots {
            for comp in 0..comps {
                let d = require(final_def[comp_var(o, comp)])?;
                let v = value_id(d, comp);
                end[v] = end[v].max(n_ops);
            }
        }
        for v in 0..n_values {
            if loop_inv[v] {
                // Must survive every helper call across back edges.
                end[v] = n_ops;
            }
        }

        // Linear scan with spilling to 64/32-byte stack slots.
        let mut order: Vec<usize> = (0..n_values)
            .filter(|&v| use_count[v] > 0 && start[v] != usize::MAX)
            .collect();
        order.sort_by_key(|&v| (start[v], v));
        let mut free: Vec<u8> = (4..4 + n_alloc as u8).rev().collect();
        let mut active: Vec<(usize, u8, usize)> = Vec::new();
        let mut value_locs = vec![Loc::Stack(0); n_values];
        let mut spilled = Vec::new();
        for v in order {
            // Keep a register busy through the instruction where its value
            // dies: a complex op writes its real half before reading the
            // imaginary half, so reusing a dying source register for the
            // destination at the same position is not alias-safe.
            active.retain(|&(e, r, _)| {
                if e < start[v] {
                    free.push(r);
                    false
                } else {
                    true
                }
            });
            if let Some(r) = free.pop() {
                value_locs[v] = Loc::Reg(r);
                active.push((end[v], r, v));
                continue;
            }
            let victim = active
                .iter()
                .enumerate()
                .max_by_key(|(_, &(e, _, _))| e)
                .map(|(idx, &(e, r, val))| (idx, e, r, val));
            match victim {
                Some((idx, e, r, val)) if e > end[v] => {
                    active.swap_remove(idx);
                    spilled.push(val);
                    value_locs[v] = Loc::Reg(r);
                    active.push((end[v], r, v));
                }
                _ => spilled.push(v),
            }
        }

        let slot = lane_bytes as i32;
        let const_base = 64i32;
        let spill_base = const_base + N_CONSTS * slot;
        let mut n_spills = 0usize;
        for &v in &spilled {
            value_locs[v] = Loc::Stack(spill_base + n_spills as i32 * slot);
            n_spills += 1;
        }
        let dummy = spill_base + n_spills as i32 * slot;
        for v in 0..n_values {
            if use_count[v] == 0 {
                value_locs[v] = Loc::Stack(dummy);
            }
        }
        let save_base = dummy + slot;
        let helper_base = (save_base + n_alloc as i32 * slot + 63) & !63;
        let uses_inline = mode == NativeMode::Real
            && prog.instrs.iter().any(|ins| {
                matches!(
                    ins.op_kind(),
                    Some(
                        Opcode::Exp
                            | Opcode::Log
                            | Opcode::Sin
                            | Opcode::Cos
                            | Opcode::Tanh
                            | Opcode::Powf
                    )
                )
            });
        let helper_slots = N_HELPER_BUFS + if uses_inline { N_INLINE_SCRATCH } else { 0 };
        let needed = helper_base + helper_slots * 64;
        let frame_usize = ((needed as usize) + 63) & !63;
        if frame_usize > MAX_FRAME_BYTES || frame_usize > i32::MAX as usize {
            return Ok(None);
        }
        let frame = frame_usize as i32;

        // Per-instruction save mask: register values whose interval strictly
        // covers the instruction's execution position.
        let mut starts = vec![0u32; n_ops + 1];
        let mut ends = vec![0u32; n_ops + 1];
        for v in 0..n_values {
            if use_count[v] == 0 {
                continue;
            }
            if let Loc::Reg(r) = value_locs[v] {
                let bit = 1u32 << (r - 4);
                starts[start[v]] |= bit;
                ends[end[v]] |= bit;
            }
        }
        let mut mask_at = vec![0u32; n_ops + 1];
        let mut mask = 0u32;
        for p in 0..=n_ops {
            mask &= !ends[p];
            mask_at[p] = mask;
            mask |= starts[p];
        }
        let save_mask: Vec<u32> = (0..n_instrs).map(|i| mask_at[exec_pos[i]]).collect();

        let mut b = Builder {
            code: Vec::with_capacity(n_instrs * 24 + 512),
            labels: Vec::new(),
            fixups: Vec::new(),
            prog,
            isa,
            mode,
            lane,
            lane_bytes,
            slot_stride: slot,
            n_slots,
            n_alloc,
            comps,
            plans,
            value_locs,
            src_def,
            acc_def,
            final_def,
            save_mask,
            save_base,
            const_base,
            helper_base,
            frame,
            cleanup: 0,
            stubs: Vec::new(),
        };
        b.emit_program();
        b.patch_labels();
        Ok(Some(b.code))
    }

    // ------------------------------------------------------------------
    // Labels
    // ------------------------------------------------------------------

    fn new_label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }

    fn bind(&mut self, label: usize) {
        self.labels[label] = Some(self.code.len());
    }

    fn jmp(&mut self, label: usize) {
        self.code.push(0xE9);
        let off = self.code.len();
        self.code.extend_from_slice(&[0; 4]);
        self.fixups.push((off, label));
    }

    fn jcc(&mut self, cc: u8, label: usize) {
        self.code.push(0x0F);
        self.code.push(0x80 | cc);
        let off = self.code.len();
        self.code.extend_from_slice(&[0; 4]);
        self.fixups.push((off, label));
    }

    fn patch_labels(&mut self) {
        for &(off, label) in &self.fixups {
            let target = self.labels[label].expect("bound label") as isize;
            let rel = target - (off as isize + 4);
            self.code[off..off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
    }

    // ------------------------------------------------------------------
    // Byte primitives
    // ------------------------------------------------------------------

    fn u8(&mut self, v: u8) {
        self.code.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    /// Emits ModRM/SIB/disp and reports
    /// `(reg_bit3, rm_or_index_bit3, rm_base_bit3)`.
    fn modrm(&mut self, reg: u8, rm: Operand) -> (bool, bool, bool) {
        match rm {
            Operand::Reg(r) => {
                self.u8(0xC0 | ((reg & 7) << 3) | (r & 7));
                (reg >= 8, false, r >= 8)
            }
            Operand::MemRsp(disp) => {
                self.u8(0x80 | ((reg & 7) << 3) | 4);
                self.u8(0x24);
                self.i32(disp);
                (reg >= 8, false, false)
            }
            Operand::MemBaseIndex { base, index } => {
                self.u8(((reg & 7) << 3) | 4);
                self.u8(((index & 7) << 3) | (base & 7));
                (reg >= 8, index >= 8, base >= 8)
            }
            Operand::MemBase(base, disp) => {
                self.u8(0x80 | ((reg & 7) << 3) | 4);
                self.u8(0x20 | (base & 7));
                self.i32(disp);
                (reg >= 8, false, base >= 8)
            }
        }
    }

    /// EVEX ModRM: rm may be a 32-register vector operand, so the two r/m
    /// extension bits are `B' = bit3` and `X' = bit4`.
    fn modrm_evex(&mut self, reg: u8, rm: Operand) -> (bool, bool, bool, bool) {
        // For vector registers the two extension bits are bit3 (R/B') and
        // bit4 (R'/X'); comparisons like `>= 8` are wrong for 16..31 because
        // those have bit3 clear.
        let (r3, r4) = ((reg >> 3) & 1 != 0, (reg >> 4) & 1 != 0);
        match rm {
            Operand::Reg(r) => {
                self.u8(0xC0 | ((reg & 7) << 3) | (r & 7));
                (r3, r4, (r >> 4) & 1 != 0, (r >> 3) & 1 != 0)
            }
            Operand::MemRsp(disp) => {
                self.u8(0x80 | ((reg & 7) << 3) | 4);
                self.u8(0x24);
                self.i32(disp);
                (r3, r4, false, false)
            }
            Operand::MemBaseIndex { base, index } => {
                self.u8(((reg & 7) << 3) | 4);
                self.u8(((index & 7) << 3) | (base & 7));
                (r3, r4, index >= 8, base >= 8)
            }
            Operand::MemBase(base, disp) => {
                self.u8(0x80 | ((reg & 7) << 3) | 4);
                self.u8(0x20 | (base & 7));
                self.i32(disp);
                (r3, r4, false, base >= 8)
            }
        }
    }

    fn vex(
        &mut self,
        map: u8,
        pp: u8,
        w: bool,
        l: bool,
        vvvv: u8,
        opcode: u8,
        reg: u8,
        rm: Operand,
    ) {
        let start = self.code.len();
        self.code.extend_from_slice(&[0xC4, 0, 0, opcode]);
        let (r, x, b) = self.modrm(reg, rm);
        self.code[start + 1] =
            ((!r as u8) << 7) | ((!x as u8) << 6) | ((!b as u8) << 5) | (map & 0x1F);
        self.code[start + 2] = ((w as u8) << 7) | (vfield(vvvv) << 3) | ((l as u8) << 2) | pp;
    }

    /// EVEX instruction (`l2`: 0 = 128, 1 = 256, 2 = 512).
    fn evex(
        &mut self,
        map: u8,
        pp: u8,
        w: bool,
        l2: u8,
        vvvv: u8,
        opcode: u8,
        reg: u8,
        rm: Operand,
        mask: u8,
    ) {
        let start = self.code.len();
        self.code.extend_from_slice(&[0x62, 0, 0, 0, opcode]);
        let (r3, r4, x, b) = self.modrm_evex(reg, rm);
        // EVEX P0: R(reg bit3) X'(rm bit4/index bit3) B'(rm bit3/base bit3)
        // R'(reg bit4), all inverted.
        self.code[start + 1] =
            ((!r3 as u8) << 7) | ((!x as u8) << 6) | ((!b as u8) << 5) | ((!r4 as u8) << 4) | map;
        self.code[start + 2] = ((w as u8) << 7) | (vfield(vvvv) << 3) | (1 << 2) | pp;
        self.code[start + 3] = (l2 << 5) | (vprime(vvvv) << 3) | (mask & 7);
    }

    // ------------------------------------------------------------------
    // Scalar integer helpers
    // ------------------------------------------------------------------

    fn mov_imm64(&mut self, reg: u8, imm: u64) {
        self.u8(0x48 | u8::from(reg >= 8));
        self.u8(0xB8 | (reg & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    fn mov_reg_reg(&mut self, dst: u8, src: u8) {
        self.u8(0x48 | (u8::from(src >= 8) << 2) | u8::from(dst >= 8));
        self.u8(0x89);
        self.u8(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn mov_reg_mem(&mut self, dst: u8, base: u8, disp: i32) {
        self.u8(0x48 | (u8::from(dst >= 8) << 2) | u8::from(base >= 8));
        self.u8(0x8B);
        self.u8(0x80 | ((dst & 7) << 3) | 4);
        self.u8(0x20 | (base & 7));
        self.i32(disp);
    }

    fn mov_mem_reg(&mut self, disp: i32, src: u8) {
        self.u8(0x48 | (u8::from(src >= 8) << 2));
        self.u8(0x89);
        self.u8(0x80 | ((src & 7) << 3) | 4);
        self.u8(0x24);
        self.i32(disp);
    }

    fn movq_xmm0_rax(&mut self) {
        self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]);
    }

    fn lea_rsp(&mut self, reg: u8, disp: i32) {
        self.u8(0x48 | (u8::from(reg >= 8) << 2));
        self.u8(0x8D);
        self.u8(0x80 | ((reg & 7) << 3) | 4);
        self.u8(0x24);
        self.i32(disp);
    }

    fn call_rax(&mut self) {
        self.code.extend_from_slice(&[0xFF, 0xD0]);
    }

    // ------------------------------------------------------------------
    // Vector helpers
    // ------------------------------------------------------------------

    fn vmov(&mut self, dst: u8, src: u8) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(1, 1, true, true, VNONE, 0x28, dst, Operand::Reg(src)),
            NativeIsa::Avx512 => self.evex(1, 1, true, 2, VNONE, 0x28, dst, Operand::Reg(src), 0),
        }
    }

    fn load_vec(&mut self, dst: u8, rm: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(1, 1, false, true, VNONE, 0x10, dst, rm),
            NativeIsa::Avx512 => self.evex(1, 1, true, 2, VNONE, 0x10, dst, rm, 0),
        }
    }

    fn store_vec(&mut self, rm: Operand, src: u8) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(1, 1, false, true, VNONE, 0x11, src, rm),
            NativeIsa::Avx512 => self.evex(1, 1, true, 2, VNONE, 0x11, src, rm, 0),
        }
    }

    fn bin_vec(&mut self, opcode: u8, dst: u8, a: u8, b: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(1, 1, true, true, a, opcode, dst, b),
            NativeIsa::Avx512 => self.evex(1, 1, true, 2, a, opcode, dst, b, 0),
        }
    }

    fn add(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x58, dst, a, b);
    }
    fn sub(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x5C, dst, a, b);
    }
    fn mul(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x59, dst, a, b);
    }
    fn div(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x5E, dst, a, b);
    }
    fn andp(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x54, dst, a, b);
    }
    fn xorp(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x57, dst, a, b);
    }

    fn sqrt(&mut self, dst: u8, src: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(1, 1, true, true, VNONE, 0x51, dst, src),
            NativeIsa::Avx512 => self.evex(1, 1, true, 2, VNONE, 0x51, dst, src, 0),
        }
    }

    fn fmadd231(&mut self, acc: u8, a: u8, b: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, true, true, a, 0xB8, acc, b),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, a, 0xB8, acc, b, 0),
        }
    }

    /// `dst = a * dst + b` (Horner step with a pool coefficient in `b`).
    fn fmadd213(&mut self, dst: u8, a: u8, b: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, true, true, a, 0xA8, dst, b),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, a, 0xA8, dst, b, 0),
        }
    }

    fn fmsub231(&mut self, acc: u8, a: u8, b: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, true, true, a, 0xBA, acc, b),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, a, 0xBA, acc, b, 0),
        }
    }

    fn fnmadd231(&mut self, acc: u8, a: u8, b: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, true, true, a, 0xBC, acc, b),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, a, 0xBC, acc, b, 0),
        }
    }

    fn broadcast_imm(&mut self, dst: u8, value: f64) {
        self.mov_imm64(0, value.to_bits());
        self.movq_xmm0_rax();
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, false, true, VNONE, 0x19, dst, Operand::Reg(0)),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, VNONE, 0x19, dst, Operand::Reg(0), 0),
        }
    }

    fn broadcast_mem(&mut self, dst: u8, rm: Operand) {
        match self.isa {
            NativeIsa::Avx2 => self.vex(2, 1, false, true, VNONE, 0x19, dst, rm),
            NativeIsa::Avx512 => self.evex(2, 1, true, 2, VNONE, 0x19, dst, rm, 0),
        }
    }

    fn vcmppd(&mut self, dst: u8, a: u8, b: Operand, imm: u8) {
        match self.isa {
            NativeIsa::Avx2 => {
                self.vex(1, 1, true, true, a, 0xC2, dst, b);
                self.u8(imm);
            }
            NativeIsa::Avx512 => {
                self.evex(1, 1, true, 2, a, 0xC2, dst, b, 0);
                self.u8(imm);
            }
        }
    }

    // ------------------------------------------------------------------
    // Location helpers
    // ------------------------------------------------------------------

    fn rm(&self, loc: Loc) -> Operand {
        match loc {
            Loc::Reg(r) => Operand::Reg(r),
            Loc::Stack(off) => Operand::MemRsp(off),
        }
    }

    fn to_reg(&mut self, loc: Loc, scratch: u8) -> u8 {
        match loc {
            Loc::Reg(r) => r,
            Loc::Stack(off) => {
                self.load_vec(scratch, Operand::MemRsp(off));
                scratch
            }
        }
    }

    fn write_dst(&mut self, dst: Loc, reg: u8) {
        match dst {
            Loc::Reg(r) => {
                if r != reg {
                    self.vmov(r, reg);
                }
            }
            Loc::Stack(off) => self.store_vec(Operand::MemRsp(off), reg),
        }
    }

    fn const_loc(&self, index: usize) -> i32 {
        self.const_base + index as i32 * self.slot_stride
    }

    fn load_const_vec(&mut self, dst: u8, index: usize) {
        self.load_vec(dst, Operand::MemRsp(self.const_loc(index)));
    }

    fn store_const_vec(&mut self, index: usize, src: u8) {
        self.store_vec(Operand::MemRsp(self.const_loc(index)), src);
    }

    fn helper_in(&self, n: i32) -> i32 {
        self.helper_base + n * 64
    }

    fn helper_out(&self, n: i32) -> i32 {
        self.helper_base + (4 + n) * 64
    }

    // ------------------------------------------------------------------
    // Program emission
    // ------------------------------------------------------------------

    fn emit_program(&mut self) {
        self.u8(0x55); // push rbp
        self.code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        self.code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xC0]); // and rsp, -64
        self.code.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, imm32
        self.i32(self.frame);

        self.mov_mem_reg(0, 12);
        self.mov_mem_reg(8, 13);
        self.mov_mem_reg(16, 14);
        self.mov_mem_reg(24, 15);
        self.mov_mem_reg(32, RBX); // caller's rbx (frame slot 32 is reserved/unused)
        self.mov_reg_reg(12, 7); // r12 = args
                                 // rbx = Phase 7A constant pool: one GPR for the whole kernel, so every
                                 // inline constant is a single `vbroadcastsd [rbx+disp]`.
        self.mov_reg_mem(RBX, 12, ARGS_MATH_CONSTS);

        self.emit_constants();

        self.mov_reg_mem(15, 12, 48); // helpers
        self.mov_reg_mem(14, 12, 56); // n_blocks
        self.code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
        self.code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x00]); // cmp r14, 0

        self.cleanup = self.new_label();
        self.jcc(4, self.cleanup); // je cleanup

        for (idx, ins) in self.prog.instrs.iter().enumerate() {
            if self.plans[idx].inv {
                self.emit_instr(*ins, idx);
            }
        }

        let loop_label = self.new_label();
        self.bind(loop_label);
        for (idx, ins) in self.prog.instrs.iter().enumerate() {
            if !self.plans[idx].inv {
                self.emit_instr(*ins, idx);
            }
        }
        // Every block writes its own outputs at the live `r13` offset.
        self.emit_output_stores();
        self.code.extend_from_slice(&[0x49, 0x81, 0xC5]); // add r13, lane_bytes
        self.i32(self.lane_bytes as i32);
        self.code.extend_from_slice(&[0x49, 0xFF, 0xCE]); // dec r14
        self.jcc(5, loop_label); // jne loop

        self.bind(self.cleanup);
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
        self.mov_reg_mem(12, 4, 0);
        self.mov_reg_mem(13, 4, 8);
        self.mov_reg_mem(14, 4, 16);
        self.mov_reg_mem(15, 4, 24);
        self.mov_reg_mem(RBX, 4, 32); // restore the caller's rbx
        self.code.extend_from_slice(&[0x48, 0x89, 0xEC, 0x5D, 0xC3]);

        // Cold slow paths live after the epilogue so the hot loop stays dense.
        let stubs = std::mem::take(&mut self.stubs);
        for stub in &stubs {
            self.emit_cold_stub(stub);
        }
        self.stubs = stubs;
    }

    fn emit_constants(&mut self) {
        let values = [
            1.0f64,
            0.0f64,
            f64::from_bits(0x8000_0000_0000_0000),
            f64::from_bits(0x7FFF_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE,
            f64::INFINITY,
        ];
        for (i, &value) in values.iter().enumerate() {
            self.broadcast_imm(0, value);
            self.store_const_vec(i, 0);
        }
    }

    fn emit_output_stores(&mut self) {
        let comps = if self.mode == NativeMode::Real { 1 } else { 2 };
        for (o, &slot) in self.prog.output_slots.iter().enumerate() {
            for comp in 0..comps {
                let loc = self.out_loc(slot, comp);
                let field = if comp == 0 { 16 } else { 24 };
                // rax = outs/outs_im[o] (the field holds the array base).
                self.mov_reg_mem(0, 12, field);
                self.mov_reg_mem(0, 0, o as i32 * 8);
                self.store_loc_to(loc, Operand::MemBaseIndex { base: 0, index: 13 });
            }
        }
    }

    fn store_loc_to(&mut self, loc: Loc, addr: Operand) {
        match loc {
            Loc::Reg(r) => self.store_vec(addr, r),
            Loc::Stack(off) => {
                self.load_vec(0, Operand::MemRsp(off));
                self.store_vec(addr, 0);
            }
        }
    }

    // ------------------------------------------------------------------
    // Value locations
    // ------------------------------------------------------------------

    fn loc_of_def(&self, def: u32, comp: usize) -> Loc {
        self.value_locs[def as usize * self.comps + comp]
    }

    fn dst_loc(&self, idx: usize, comp: usize) -> Loc {
        self.value_locs[idx * self.comps + comp]
    }

    fn src_loc(&self, idx: usize, which: usize, comp: usize) -> Loc {
        let def =
            self.src_def[idx][which * self.comps + comp].expect("source has a reaching definition");
        self.loc_of_def(def, comp)
    }

    fn fma_acc_loc(&self, idx: usize, comp: usize) -> Loc {
        let def = self.acc_def[idx][comp].expect("accumulator has a reaching definition");
        self.loc_of_def(def, comp)
    }

    fn out_loc(&self, slot: u16, comp: usize) -> Loc {
        let var = {
            let (r, i) = split_vars(self.mode, slot, self.n_slots);
            if comp == 0 {
                r
            } else {
                i.expect("complex imaginary component")
            }
        };
        let def = self.final_def[var].expect("output has a reaching definition");
        self.loc_of_def(def, comp)
    }

    // ------------------------------------------------------------------
    // Instruction dispatch
    // ------------------------------------------------------------------

    fn emit_instr(&mut self, ins: Instr8, idx: usize) {
        let Some(op) = ins.op_kind() else {
            return;
        };
        match self.mode {
            NativeMode::Real => self.emit_real(op, ins, idx),
            NativeMode::Complex => self.emit_complex(op, ins, idx),
        }
    }

    fn emit_real(&mut self, op: Opcode, ins: Instr8, idx: usize) {
        let dst = self.dst_loc(idx, 0);
        match op {
            Opcode::LoadInput => self.emit_load_input_plane(dst, ins.src0, 0),
            Opcode::LoadConst => {
                let value = self.prog.consts[ins.src0 as usize];
                self.broadcast_to(dst, value);
            }
            Opcode::LoadParam => self.emit_load_param(dst, ins.src0, 0),
            Opcode::Add => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin(BinOp::Add, dst, a, b);
            }
            Opcode::Sub => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin(BinOp::Sub, dst, a, b);
            }
            Opcode::Mul => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin(BinOp::Mul, dst, a, b);
            }
            Opcode::Div => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin(BinOp::Div, dst, a, b);
            }
            Opcode::FmaAcc => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                let acc = self.fma_acc_loc(idx, 0);
                self.emit_fma(acc, dst, a, b);
            }
            Opcode::Neg => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_masked_op(dst, a, 2, false);
            }
            Opcode::Abs => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_masked_op(dst, a, 3, true);
            }
            Opcode::Sqrt => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_sqrt(dst, a);
            }
            Opcode::Recip => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_recip(dst, a);
            }
            Opcode::Square => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_square(dst, a);
            }
            Opcode::Powi => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_powi(dst, a, ins.exponent());
            }
            Opcode::Powf => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_inline_powf(a, b, dst, idx);
            }
            Opcode::Hypot2 => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin_helper(off_hypot2(), a, b, dst, idx);
            }
            Opcode::LogSumExp2 => {
                let a = self.src_loc(idx, 0, 0);
                let b = self.src_loc(idx, 1, 0);
                self.emit_bin_helper(off_logsumexp2(), a, b, dst, idx);
            }
            Opcode::Sin | Opcode::Cos | Opcode::Exp | Opcode::Log | Opcode::Tanh => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_inline_unary(op, a, dst, idx);
            }
            Opcode::Tan
            | Opcode::Cot
            | Opcode::Sec
            | Opcode::Csc
            | Opcode::Sinh
            | Opcode::Cosh
            | Opcode::Asin
            | Opcode::Atan => {
                let a = self.src_loc(idx, 0, 0);
                self.emit_unary_helper(unary_helper_offset(op), a, dst, idx);
            }
            Opcode::LoadComplexConst => {}
        }
    }

    fn emit_complex(&mut self, op: Opcode, ins: Instr8, idx: usize) {
        let dst_re = self.dst_loc(idx, 0);
        let dst_im = self.dst_loc(idx, 1);
        match op {
            Opcode::LoadInput => {
                self.emit_load_input_plane(dst_re, ins.src0, 0);
                self.emit_load_input_plane(dst_im, ins.src0, 8);
            }
            Opcode::LoadConst => {
                let value = self.prog.consts[ins.src0 as usize];
                self.broadcast_to(dst_re, value);
                self.zero_to(dst_im);
            }
            Opcode::LoadComplexConst => {
                let c = self.prog.complex_consts[ins.src0 as usize];
                self.broadcast_to(dst_re, c[0]);
                self.broadcast_to(dst_im, c[1]);
            }
            Opcode::LoadParam => {
                self.emit_load_param(dst_re, ins.src0, 0);
                self.emit_load_param(dst_im, ins.src0, 1);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::FmaAcc => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                let b_re = self.src_loc(idx, 1, 0);
                let b_im = self.src_loc(idx, 1, 1);
                match op {
                    Opcode::Add => {
                        self.emit_bin(BinOp::Add, dst_re, a_re, b_re);
                        self.emit_bin(BinOp::Add, dst_im, a_im, b_im);
                    }
                    Opcode::Sub => {
                        self.emit_bin(BinOp::Sub, dst_re, a_re, b_re);
                        self.emit_bin(BinOp::Sub, dst_im, a_im, b_im);
                    }
                    Opcode::Mul => self.emit_complex_mul(dst_re, dst_im, a_re, a_im, b_re, b_im),
                    Opcode::Div => {
                        self.emit_complex_div(dst_re, dst_im, a_re, a_im, b_re, b_im, idx)
                    }
                    _ => {
                        let acc_re = self.fma_acc_loc(idx, 0);
                        let acc_im = self.fma_acc_loc(idx, 1);
                        self.emit_complex_fma(
                            acc_re, acc_im, dst_re, dst_im, a_re, a_im, b_re, b_im,
                        )
                    }
                }
            }
            Opcode::Neg => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                self.emit_masked_op(dst_re, a_re, 2, false);
                self.emit_masked_op(dst_im, a_im, 2, false);
            }
            Opcode::Recip => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                self.emit_complex_recip(dst_re, dst_im, a_re, a_im);
            }
            Opcode::Square => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                self.emit_complex_mul(dst_re, dst_im, a_re, a_im, a_re, a_im);
            }
            Opcode::Powi => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                self.emit_complex_powi(dst_re, dst_im, a_re, a_im, ins.exponent());
            }
            Opcode::Exp | Opcode::Sin | Opcode::Cos | Opcode::Log => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                let off = match op {
                    Opcode::Exp => off_complex_exp(),
                    Opcode::Sin => off_complex_sin(),
                    Opcode::Cos => off_complex_cos(),
                    _ => off_complex_log(),
                };
                self.emit_complex_pair_helper(off, a_re, a_im, dst_re, dst_im, idx);
            }
            Opcode::Powf | Opcode::Hypot2 | Opcode::LogSumExp2 => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                let b_re = self.src_loc(idx, 1, 0);
                let b_im = self.src_loc(idx, 1, 1);
                self.emit_complex_bin_helper(op, a_re, a_im, b_re, b_im, dst_re, dst_im, idx);
            }
            Opcode::Sqrt
            | Opcode::Abs
            | Opcode::Tan
            | Opcode::Cot
            | Opcode::Sec
            | Opcode::Csc
            | Opcode::Sinh
            | Opcode::Cosh
            | Opcode::Tanh
            | Opcode::Asin
            | Opcode::Atan => {
                let a_re = self.src_loc(idx, 0, 0);
                let a_im = self.src_loc(idx, 0, 1);
                self.emit_complex_unary_helper(op, a_re, a_im, dst_re, dst_im, idx);
            }
        }
    }

    // ------------------------------------------------------------------
    // Loads / stores
    // ------------------------------------------------------------------

    fn emit_load_input_plane(&mut self, dst: Loc, var: u16, plane_offset: i32) {
        // rax = vars/vars_im[var]: the JitCallArgs field is an array of plane
        // pointers, not the plane itself.
        self.mov_reg_mem(0, 12, plane_offset);
        self.mov_reg_mem(0, 0, var as i32 * 8);
        let addr = Operand::MemBaseIndex { base: 0, index: 13 };
        match dst {
            Loc::Reg(r) => self.load_vec(r, addr),
            Loc::Stack(off) => {
                self.load_vec(0, addr);
                self.store_vec(Operand::MemRsp(off), 0);
            }
        }
    }

    /// Loads a per-sweep parameter. In complex mode the real-parameter path
    /// broadcasts `params[j]` and zeroes the imaginary part; the complex path
    /// uses interleaved `[re, im]` pairs selected by `JitCallArgs`.
    fn emit_load_param(&mut self, dst: Loc, index: u16, plane: u8) {
        self.mov_reg_mem(0, 12, 32); // params pointer
        if self.mode == NativeMode::Real {
            self.broadcast_param(dst, (index as i32) * 8);
            return;
        }
        let real = self.new_label();
        let done = self.new_label();
        self.code
            .extend_from_slice(&[0x41, 0x83, 0x7C, 0x24, 0x40, 0x00]); // cmp dword [r12+64], 0
        self.jcc(4, real);
        self.broadcast_param(dst, (index as i32) * 16 + plane as i32 * 8);
        self.jmp(done);
        self.bind(real);
        if plane == 0 {
            self.broadcast_param(dst, (index as i32) * 8);
        } else {
            self.zero_to(dst);
        }
        self.bind(done);
    }

    fn broadcast_param(&mut self, dst: Loc, disp: i32) {
        match dst {
            Loc::Reg(r) => self.broadcast_mem(r, Operand::MemBase(0, disp)),
            Loc::Stack(off) => {
                self.broadcast_mem(0, Operand::MemBase(0, disp));
                self.store_vec(Operand::MemRsp(off), 0);
            }
        }
    }

    fn broadcast_to(&mut self, dst: Loc, value: f64) {
        match dst {
            Loc::Reg(r) => self.broadcast_imm(r, value),
            Loc::Stack(off) => {
                self.broadcast_imm(0, value);
                self.store_vec(Operand::MemRsp(off), 0);
            }
        }
    }

    fn zero_to(&mut self, dst: Loc) {
        match dst {
            Loc::Reg(r) => self.xorp(r, r, Operand::Reg(r)),
            Loc::Stack(off) => {
                self.xorp(0, 0, Operand::Reg(0));
                self.store_vec(Operand::MemRsp(off), 0);
            }
        }
    }

    // ------------------------------------------------------------------
    // Real arithmetic
    // ------------------------------------------------------------------

    fn emit_bin(&mut self, op: BinOp, dst: Loc, a: Loc, b: Loc) {
        let dst_reg = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        let commutative = matches!(op, BinOp::Add | BinOp::Mul);
        let (a_reg, b_rm) = match (a, b) {
            (Loc::Reg(ar), Loc::Reg(br)) => (ar, Operand::Reg(br)),
            (Loc::Reg(ar), Loc::Stack(off)) => (ar, Operand::MemRsp(off)),
            // Fold a spilled first operand into the instruction for
            // commutative ops (one fewer load uop per node).
            (Loc::Stack(off), Loc::Reg(br)) if commutative => (br, Operand::MemRsp(off)),
            (Loc::Stack(off), Loc::Reg(br)) => {
                self.load_vec(1, Operand::MemRsp(off));
                (1, Operand::Reg(br))
            }
            (Loc::Stack(oa), Loc::Stack(ob)) if commutative => {
                self.load_vec(1, Operand::MemRsp(oa));
                (1, Operand::MemRsp(ob))
            }
            (Loc::Stack(oa), Loc::Stack(ob)) => {
                self.load_vec(1, Operand::MemRsp(oa));
                (1, Operand::MemRsp(ob))
            }
        };
        match op {
            BinOp::Add => self.add(dst_reg, a_reg, b_rm),
            BinOp::Sub => self.sub(dst_reg, a_reg, b_rm),
            BinOp::Mul => self.mul(dst_reg, a_reg, b_rm),
            BinOp::Div => self.div(dst_reg, a_reg, b_rm),
        }
        if let Loc::Stack(off) = dst {
            self.store_vec(Operand::MemRsp(off), dst_reg);
        }
    }

    fn emit_fma(&mut self, acc: Loc, dst: Loc, a: Loc, b: Loc) {
        // The accumulator may be an invariant value that must survive every
        // block; only an in-place work destination may be written directly.
        if let (Loc::Reg(ar), Loc::Reg(dr)) = (acc, dst) {
            if ar == dr {
                let a_reg = self.to_reg(a, 0);
                let b_rm = self.rm(b);
                self.fmadd231(ar, a_reg, b_rm);
                return;
            }
        }
        let acc_reg = match acc {
            Loc::Reg(r) => {
                self.vmov(0, r);
                0
            }
            Loc::Stack(off) => {
                self.load_vec(0, Operand::MemRsp(off));
                0
            }
        };
        let a_reg = self.to_reg(a, 1);
        let b_rm = self.rm(b);
        self.fmadd231(acc_reg, a_reg, b_rm);
        self.write_dst(dst, acc_reg);
    }

    fn emit_masked_op(&mut self, dst: Loc, src: Loc, const_idx: usize, is_and: bool) {
        let dst_reg = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        let src_reg = self.to_reg(src, if dst_reg == 0 { 1 } else { 0 });
        let mask = Operand::MemRsp(self.const_loc(const_idx));
        if is_and {
            self.andp(dst_reg, src_reg, mask);
        } else {
            self.xorp(dst_reg, src_reg, mask);
        }
        if let Loc::Stack(off) = dst {
            self.store_vec(Operand::MemRsp(off), dst_reg);
        }
    }

    fn emit_sqrt(&mut self, dst: Loc, src: Loc) {
        let dst_reg = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        self.sqrt(dst_reg, self.rm(src));
        if let Loc::Stack(off) = dst {
            self.store_vec(Operand::MemRsp(off), dst_reg);
        }
    }

    fn emit_recip(&mut self, dst: Loc, src: Loc) {
        let dst_reg = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        let one = if dst_reg == 0 { 1 } else { 0 };
        self.load_const_vec(one, 0);
        let src_reg = self.to_reg(src, if dst_reg == 0 { 2 } else { 1 });
        self.div(dst_reg, one, Operand::Reg(src_reg));
        if let Loc::Stack(off) = dst {
            self.store_vec(Operand::MemRsp(off), dst_reg);
        }
    }

    fn emit_square(&mut self, dst: Loc, src: Loc) {
        let dst_reg = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        let src_reg = self.to_reg(src, if dst_reg == 0 { 1 } else { 0 });
        self.mul(dst_reg, src_reg, Operand::Reg(src_reg));
        if let Loc::Stack(off) = dst {
            self.store_vec(Operand::MemRsp(off), dst_reg);
        }
    }

    fn emit_powi(&mut self, dst: Loc, src: Loc, k: i16) {
        if k == 0 {
            self.broadcast_to(dst, 1.0);
            return;
        }
        if k == 1 {
            self.copy_loc(dst, src);
            return;
        }
        // acc = r0 or scratch 0, base = scratch 1.
        let acc = match dst {
            Loc::Reg(r) => r,
            Loc::Stack(_) => 0,
        };
        let base = 1u8;
        match src {
            Loc::Reg(r) => self.vmov(base, r),
            Loc::Stack(off) => self.load_vec(base, Operand::MemRsp(off)),
        }
        self.load_const_vec(acc, 0);
        let neg = k < 0;
        let mut e = k.unsigned_abs() as u32;
        while e > 0 {
            if e & 1 == 1 {
                self.mul(acc, acc, Operand::Reg(base));
            }
            e >>= 1;
            if e > 0 {
                self.mul(base, base, Operand::Reg(base));
            }
        }
        if neg {
            let one = if acc == 0 { 2 } else { 0 };
            self.load_const_vec(one, 0);
            self.div(acc, one, Operand::Reg(acc));
        }
        match dst {
            Loc::Reg(r) => {
                if r != acc {
                    self.vmov(r, acc);
                }
            }
            Loc::Stack(off) => self.store_vec(Operand::MemRsp(off), acc),
        }
    }

    fn copy_loc(&mut self, dst: Loc, src: Loc) {
        match (dst, src) {
            (Loc::Reg(d), Loc::Reg(s)) => {
                if d != s {
                    self.vmov(d, s);
                }
            }
            (Loc::Reg(d), Loc::Stack(off)) => self.load_vec(d, Operand::MemRsp(off)),
            (Loc::Stack(off), _) => {
                let r = self.to_reg(src, 0);
                self.store_vec(Operand::MemRsp(off), r);
            }
        }
    }

    // ------------------------------------------------------------------
    // Complex arithmetic
    // ------------------------------------------------------------------

    fn locs_alias(a: Loc, b: Loc) -> bool {
        match (a, b) {
            (Loc::Reg(x), Loc::Reg(y)) => x == y,
            (Loc::Stack(x), Loc::Stack(y)) => x == y,
            _ => false,
        }
    }

    fn any_alias(dst_re: Loc, dst_im: Loc, srcs: [Loc; 4]) -> bool {
        srcs.iter()
            .any(|&s| Self::locs_alias(dst_re, s) || Self::locs_alias(dst_im, s))
    }

    fn emit_complex_mul(
        &mut self,
        dst_re: Loc,
        dst_im: Loc,
        a_re: Loc,
        a_im: Loc,
        b_re: Loc,
        b_im: Loc,
    ) {
        let alias = Self::any_alias(dst_re, dst_im, [a_re, a_im, b_re, b_im]);
        if !alias {
            if let (Loc::Reg(dr), Loc::Reg(di)) = (dst_re, dst_im) {
                // re = fma(a_re, b_re, -(a_im*b_im))
                self.mul_into(dr, a_im, b_im, 2);
                let ar = self.to_reg(a_re, 3);
                let br = self.rm(b_re);
                self.fmsub231(dr, ar, br);
                // im = fma(a_re, b_im, a_im*b_re)
                self.mul_into(di, a_im, b_re, 2);
                let ar = self.to_reg(a_re, 3);
                let bi = self.rm(b_im);
                self.fmadd231(di, ar, bi);
                return;
            }
        }
        // Compute both components before writing either destination.
        self.mul_into(0, a_im, b_im, 2);
        let ar = self.to_reg(a_re, 3);
        let br = self.rm(b_re);
        self.fmsub231(0, ar, br);
        self.mul_into(1, a_im, b_re, 2);
        let ar = self.to_reg(a_re, 3);
        let bi = self.rm(b_im);
        self.fmadd231(1, ar, bi);
        self.write_dst(dst_re, 0);
        self.write_dst(dst_im, 1);
    }

    fn mul_into(&mut self, dst: u8, a: Loc, b: Loc, scratch: u8) {
        let scratch = if scratch == dst { 3 } else { scratch };
        match (a, b) {
            (Loc::Reg(ar), Loc::Reg(br)) => self.mul(dst, ar, Operand::Reg(br)),
            (Loc::Reg(ar), Loc::Stack(off)) => self.mul(dst, ar, Operand::MemRsp(off)),
            // Multiplication is commutative: keep the spilled source as the
            // instruction's memory operand instead of loading it first.
            (Loc::Stack(off), Loc::Reg(br)) => self.mul(dst, br, Operand::MemRsp(off)),
            (Loc::Stack(oa), Loc::Stack(ob)) => {
                self.load_vec(scratch, Operand::MemRsp(oa));
                self.mul(dst, scratch, Operand::MemRsp(ob));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_complex_fma(
        &mut self,
        acc_re: Loc,
        acc_im: Loc,
        dst_re: Loc,
        dst_im: Loc,
        a_re: Loc,
        a_im: Loc,
        b_re: Loc,
        b_im: Loc,
    ) {
        // Always accumulate in scratch so an in-place destination cannot
        // clobber a source that a later FMA still needs.
        match acc_re {
            Loc::Reg(r) => self.vmov(2, r),
            Loc::Stack(off) => self.load_vec(2, Operand::MemRsp(off)),
        }
        let ar = self.to_reg(a_re, 0);
        let br = self.rm(b_re);
        self.fmadd231(2, ar, br);
        let ai = self.to_reg(a_im, 0);
        let bi = self.rm(b_im);
        self.fnmadd231(2, ai, bi);

        match acc_im {
            Loc::Reg(r) => self.vmov(3, r),
            Loc::Stack(off) => self.load_vec(3, Operand::MemRsp(off)),
        }
        let ar = self.to_reg(a_re, 0);
        let bi = self.rm(b_im);
        self.fmadd231(3, ar, bi);
        let ai = self.to_reg(a_im, 0);
        let br = self.rm(b_re);
        self.fmadd231(3, ai, br);

        self.write_dst(dst_re, 2);
        self.write_dst(dst_im, 3);
    }

    fn emit_complex_recip(&mut self, dst_re: Loc, dst_im: Loc, a_re: Loc, a_im: Loc) {
        // den = fma(a_re, a_re, a_im*a_im)
        self.mul_into(0, a_im, a_im, 1);
        let ar = self.to_reg(a_re, 1);
        let ar_rm = self.rm(a_re);
        self.fmadd231(0, ar, ar_rm);
        let alias = Self::any_alias(dst_re, dst_im, [a_re, a_im, a_re, a_im]);
        if !alias {
            if let (Loc::Reg(dr), Loc::Reg(di)) = (dst_re, dst_im) {
                let ar = self.to_reg(a_re, 1);
                self.div(dr, ar, Operand::Reg(0));
                let ai = self.to_reg(a_im, 1);
                self.div(di, ai, Operand::Reg(0));
                let sign = Operand::MemRsp(self.const_loc(2));
                self.xorp(di, di, sign);
                return;
            }
        }
        let ar = self.to_reg(a_re, 2);
        self.div(1, ar, Operand::Reg(0));
        let ai = self.to_reg(a_im, 3);
        self.div(2, ai, Operand::Reg(0));
        let sign = Operand::MemRsp(self.const_loc(2));
        self.xorp(2, 2, sign);
        self.write_dst(dst_re, 1);
        self.write_dst(dst_im, 2);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_complex_div(
        &mut self,
        dst_re: Loc,
        dst_im: Loc,
        a_re: Loc,
        a_im: Loc,
        b_re: Loc,
        b_im: Loc,
        idx: usize,
    ) {
        // den = fma(b_re, b_re, b_im*b_im) in t0.
        self.mul_into(0, b_im, b_im, 3);
        let br = self.to_reg(b_re, 3);
        let br_rm = self.rm(b_re);
        self.fmadd231(0, br, br_rm);

        let cold = self.new_label();
        let join = self.new_label();
        match self.isa {
            NativeIsa::Avx2 => {
                let min = Operand::MemRsp(self.const_loc(4));
                let inf = Operand::MemRsp(self.const_loc(5));
                self.vcmppd(3, 0, min, 0x1D); // GE_OQ
                self.vcmppd(1, 0, inf, 0x11); // LT_OQ
                self.andp(3, 3, Operand::Reg(1));
                self.vex(1, 1, false, true, VNONE, 0x50, 0, Operand::Reg(3));
                self.code.extend_from_slice(&[0x83, 0xF8, 0x0F]); // cmp eax, 15
                self.jcc(5, cold);
            }
            NativeIsa::Avx512 => {
                let min = Operand::MemRsp(self.const_loc(4));
                let inf = Operand::MemRsp(self.const_loc(5));
                self.vcmppd(1, 0, min, 0x11); // k1 = den < min
                self.vcmppd(2, 0, inf, 0x15); // k2 = !(den < inf)
                self.vex(1, 0, false, true, 1, 0x45, 1, Operand::Reg(2)); // korw
                self.vex(1, 0, false, false, VNONE, 0x98, 1, Operand::Reg(1)); // kortestw
                self.jcc(5, cold);
            }
        }

        // Hot path: exact `cdiv4` rounding.
        self.mul_into(1, a_im, b_im, 3);
        let ar = self.to_reg(a_re, 3);
        let br = self.rm(b_re);
        self.fmadd231(1, ar, br);
        self.div(1, 1, Operand::Reg(0));
        self.mul_into(2, a_re, b_im, 3);
        let ai = self.to_reg(a_im, 3);
        let br = self.rm(b_re);
        self.fmsub231(2, ai, br);
        self.div(2, 2, Operand::Reg(0));
        self.jmp(join);

        self.bind(cold);
        let live = self.save_mask[idx];
        let in0 = self.stage_helper_operand(a_re, 0);
        let in1 = self.stage_helper_operand(a_im, 1);
        let in2 = self.stage_helper_operand(b_re, 2);
        let in3 = self.stage_helper_operand(b_im, 3);
        self.emit_save_live(live);
        self.lea_rsp(7, in0);
        self.lea_rsp(6, in1);
        self.lea_rsp(2, in2);
        self.lea_rsp(1, in3);
        self.lea_rsp(8, self.helper_out(0));
        self.lea_rsp(9, self.helper_out(1));
        self.mov_imm64(0, self.lane as u64);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x10]);
        self.code.extend_from_slice(&[0x48, 0x89, 0x04, 0x24]);
        self.mov_reg_mem(0, 15, off_cdiv() as i32);
        self.call_rax();
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x10]);
        self.emit_restore_live(live);
        self.load_vec(1, Operand::MemRsp(self.helper_out(0)));
        self.load_vec(2, Operand::MemRsp(self.helper_out(1)));

        self.bind(join);
        self.write_dst(dst_re, 1);
        self.write_dst(dst_im, 2);
    }

    fn emit_complex_powi(&mut self, dst_re: Loc, dst_im: Loc, a_re: Loc, a_im: Loc, k: i16) {
        if k == 0 {
            self.broadcast_to(dst_re, 1.0);
            self.zero_to(dst_im);
            return;
        }
        if k == 1 {
            self.copy_loc(dst_re, a_re);
            self.copy_loc(dst_im, a_im);
            return;
        }
        // B = base, A = accumulator, all in helper-area stack slots.
        let b_re = self.helper_out(0);
        let b_im = self.helper_out(1);
        let a_re_off = self.helper_out(2);
        let a_im_off = self.helper_out(3);
        self.store_loc_slot(a_re, b_re);
        self.store_loc_slot(a_im, b_im);
        self.store_const_slot(0, a_re_off);
        self.store_const_slot(1, a_im_off);
        let mut e = (k as i32).unsigned_abs();
        while e > 0 {
            if e & 1 == 1 {
                self.cmul_stack(a_re_off, a_im_off, b_re, b_im, a_re_off, a_im_off);
            }
            e >>= 1;
            if e > 0 {
                self.cmul_stack(b_re, b_im, b_re, b_im, b_re, b_im);
            }
        }
        if k < 0 {
            self.crecip_stack(a_re_off, a_im_off);
        }
        self.load_vec(0, Operand::MemRsp(a_re_off));
        self.load_vec(1, Operand::MemRsp(a_im_off));
        self.write_dst(dst_re, 0);
        self.write_dst(dst_im, 1);
    }

    fn store_loc_slot(&mut self, loc: Loc, slot: i32) {
        match loc {
            Loc::Reg(r) => self.store_vec(Operand::MemRsp(slot), r),
            Loc::Stack(off) => {
                self.load_vec(0, Operand::MemRsp(off));
                self.store_vec(Operand::MemRsp(slot), 0);
            }
        }
    }

    fn store_const_slot(&mut self, index: usize, slot: i32) {
        self.load_const_vec(0, index);
        self.store_vec(Operand::MemRsp(slot), 0);
    }

    fn cmul_stack(&mut self, xr: i32, xi: i32, yr: i32, yi: i32, out_r: i32, out_i: i32) {
        // Compute both components before storing: `out` may alias `x`/`y`
        // (in-place squaring), and the imaginary part needs the old real part.
        // re = xr*yr - round(xi*yi)
        self.load_vec(0, Operand::MemRsp(xi));
        self.load_vec(1, Operand::MemRsp(yi));
        self.mul(0, 0, Operand::Reg(1));
        self.load_vec(1, Operand::MemRsp(xr));
        self.fmsub231(0, 1, Operand::MemRsp(yr));
        // im = xr*yi + round(xi*yr)
        self.load_vec(2, Operand::MemRsp(xi));
        self.load_vec(3, Operand::MemRsp(yr));
        self.mul(2, 2, Operand::Reg(3));
        self.load_vec(3, Operand::MemRsp(xr));
        self.fmadd231(2, 3, Operand::MemRsp(yi));
        self.store_vec(Operand::MemRsp(out_r), 0);
        self.store_vec(Operand::MemRsp(out_i), 2);
    }

    fn crecip_stack(&mut self, re: i32, im: i32) {
        self.load_vec(0, Operand::MemRsp(im));
        self.mul(0, 0, Operand::Reg(0));
        self.load_vec(1, Operand::MemRsp(re));
        self.fmadd231(0, 1, Operand::Reg(1));
        self.load_vec(1, Operand::MemRsp(re));
        self.div(1, 1, Operand::Reg(0));
        self.store_vec(Operand::MemRsp(re), 1);
        self.load_vec(1, Operand::MemRsp(im));
        self.div(1, 1, Operand::Reg(0));
        let sign = Operand::MemRsp(self.const_loc(2));
        self.xorp(1, 1, sign);
        self.store_vec(Operand::MemRsp(im), 1);
    }

    // ------------------------------------------------------------------
    // External helper calls
    // ------------------------------------------------------------------

    fn stage_helper_operand(&mut self, loc: Loc, slot: usize) -> i32 {
        match loc {
            Loc::Stack(off) => off,
            Loc::Reg(r) => {
                let dst = self.helper_in(slot as i32);
                self.store_vec(Operand::MemRsp(dst), r);
                dst
            }
        }
    }

    fn emit_save_live(&mut self, mask: u32) {
        for bit in 0..self.n_alloc {
            if mask & (1u32 << bit) != 0 {
                let reg = 4 + bit as u8;
                let off = self.save_base + bit as i32 * self.slot_stride;
                self.store_vec(Operand::MemRsp(off), reg);
            }
        }
    }

    fn emit_restore_live(&mut self, mask: u32) {
        for bit in 0..self.n_alloc {
            if mask & (1u32 << bit) != 0 {
                let reg = 4 + bit as u8;
                let off = self.save_base + bit as i32 * self.slot_stride;
                self.load_vec(reg, Operand::MemRsp(off));
            }
        }
    }

    fn emit_unary_helper(&mut self, helper_off: u32, src: Loc, dst: Loc, idx: usize) {
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in_off = self.stage_helper_operand(src, 0);
        let live = self.save_mask[idx];
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.lea_rsp(7, in_off + hoff);
            self.lea_rsp(6, self.helper_out(0) + hoff);
            self.mov_reg_mem(0, 15, helper_off as i32);
            self.call_rax();
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.write_dst(dst, 0);
    }

    fn emit_bin_helper(&mut self, helper_off: u32, a: Loc, b: Loc, dst: Loc, idx: usize) {
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in0 = self.stage_helper_operand(a, 0);
        let in1 = self.stage_helper_operand(b, 1);
        let live = self.save_mask[idx];
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.lea_rsp(7, in0 + hoff);
            self.lea_rsp(6, in1 + hoff);
            self.lea_rsp(2, self.helper_out(0) + hoff);
            self.mov_reg_mem(0, 15, helper_off as i32);
            self.call_rax();
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.write_dst(dst, 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_complex_pair_helper(
        &mut self,
        helper_off: u32,
        re: Loc,
        im: Loc,
        dst_re: Loc,
        dst_im: Loc,
        idx: usize,
    ) {
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in_re = self.stage_helper_operand(re, 0);
        let in_im = self.stage_helper_operand(im, 1);
        let live = self.save_mask[idx];
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.lea_rsp(7, in_re + hoff);
            self.lea_rsp(6, in_im + hoff);
            self.lea_rsp(2, self.helper_out(0) + hoff);
            self.lea_rsp(1, self.helper_out(1) + hoff);
            self.mov_reg_mem(0, 15, helper_off as i32);
            self.call_rax();
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.load_vec(1, Operand::MemRsp(self.helper_out(1)));
        self.write_dst(dst_re, 0);
        self.write_dst(dst_im, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_complex_unary_helper(
        &mut self,
        op: Opcode,
        re: Loc,
        im: Loc,
        dst_re: Loc,
        dst_im: Loc,
        idx: usize,
    ) {
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in_re = self.stage_helper_operand(re, 0);
        let in_im = self.stage_helper_operand(im, 1);
        let live = self.save_mask[idx];
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.code.push(0xBF); // mov edi, imm32
            self.u32(op as u32);
            self.lea_rsp(6, in_re + hoff); // rsi
            self.lea_rsp(2, in_im + hoff); // rdx
            self.lea_rsp(1, self.helper_out(0) + hoff); // rcx
            self.lea_rsp(8, self.helper_out(1) + hoff); // r8
            self.mov_reg_mem(0, 15, off_complex_unary() as i32);
            self.call_rax();
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.load_vec(1, Operand::MemRsp(self.helper_out(1)));
        self.write_dst(dst_re, 0);
        self.write_dst(dst_im, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_complex_bin_helper(
        &mut self,
        op: Opcode,
        a_re: Loc,
        a_im: Loc,
        b_re: Loc,
        b_im: Loc,
        dst_re: Loc,
        dst_im: Loc,
        idx: usize,
    ) {
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in0 = self.stage_helper_operand(a_re, 0);
        let in1 = self.stage_helper_operand(a_im, 1);
        let in2 = self.stage_helper_operand(b_re, 2);
        let in3 = self.stage_helper_operand(b_im, 3);
        let live = self.save_mask[idx];
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.code.push(0xBF);
            self.u32(op as u32);
            self.lea_rsp(6, in0 + hoff);
            self.lea_rsp(2, in1 + hoff);
            self.lea_rsp(1, in2 + hoff);
            self.lea_rsp(8, in3 + hoff);
            self.lea_rsp(9, self.helper_out(0) + hoff);
            self.lea_rsp(10, self.helper_out(1) + hoff);
            self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x10]);
            self.code.extend_from_slice(&[0x4C, 0x89, 0x14, 0x24]);
            self.mov_reg_mem(0, 15, off_complex_binary() as i32);
            self.call_rax();
            self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x10]);
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.load_vec(1, Operand::MemRsp(self.helper_out(1)));
        self.write_dst(dst_re, 0);
        self.write_dst(dst_im, 1);
    }
}

fn unary_helper_offset(op: Opcode) -> u32 {
    use std::mem::offset_of;
    match op {
        Opcode::Sin => offset_of!(JitHelperTable, sin) as u32,
        Opcode::Cos => offset_of!(JitHelperTable, cos) as u32,
        Opcode::Tan => offset_of!(JitHelperTable, tan) as u32,
        Opcode::Cot => offset_of!(JitHelperTable, cot) as u32,
        Opcode::Sec => offset_of!(JitHelperTable, sec) as u32,
        Opcode::Csc => offset_of!(JitHelperTable, csc) as u32,
        Opcode::Exp => offset_of!(JitHelperTable, exp) as u32,
        Opcode::Log => offset_of!(JitHelperTable, log) as u32,
        Opcode::Sinh => offset_of!(JitHelperTable, sinh) as u32,
        Opcode::Cosh => offset_of!(JitHelperTable, cosh) as u32,
        Opcode::Tanh => offset_of!(JitHelperTable, tanh) as u32,
        Opcode::Asin => offset_of!(JitHelperTable, asin) as u32,
        Opcode::Atan => offset_of!(JitHelperTable, atan) as u32,
        _ => 0,
    }
}

fn off_powf() -> u32 {
    std::mem::offset_of!(JitHelperTable, powf) as u32
}
fn off_hypot2() -> u32 {
    std::mem::offset_of!(JitHelperTable, hypot2) as u32
}
fn off_logsumexp2() -> u32 {
    std::mem::offset_of!(JitHelperTable, logsumexp2) as u32
}
fn off_complex_exp() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_exp) as u32
}
fn off_complex_sin() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_sin) as u32
}
fn off_complex_cos() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_cos) as u32
}
fn off_complex_log() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_log) as u32
}
fn off_complex_unary() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_unary) as u32
}
fn off_complex_binary() -> u32 {
    std::mem::offset_of!(JitHelperTable, complex_binary) as u32
}
fn off_cdiv() -> u32 {
    std::mem::offset_of!(JitHelperTable, cdiv_cold) as u32
}
