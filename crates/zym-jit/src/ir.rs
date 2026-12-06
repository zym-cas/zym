//! Flat SSA intermediate representation: explicit-stack DAG lowering, global
//! CSE, common-pair elimination hooks, constant folding, and linear-scan
//! physical slot reuse.
//!
//! The lowering pipeline mirrors `docs/design.md` §6.2:
//!
//! ```text
//! ExprId DAG ──► explicit-stack post-order (CSE by construction)
//!            ──► constant folding + CPE operand lists
//!            ──► three-address SSA (FMA fusion, Powi lowering)
//!            ──► backward liveness + free-list slot assignment
//!            ──► FlatProgram { instrs: Vec<Instr8>, .. }
//! ```

use hashbrown::{HashMap, HashSet};

use zym_core::coeff::{reduce_i64_mod, FourierPrime};
use zym_core::primes::pow_mod_u64;
use zym_core::{Arena, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, SymbolId};

use crate::cpe::{CpePlan, Operand};
use crate::norm;
use crate::{JitError, MAX_SSA};

/// One 8-byte three-address instruction.
///
/// Physical slots (`dst`, `src0`, `src1`) index the evaluator scratch array,
/// not SSA ids; the program carries the SSA-to-slot map implicitly through
/// liveness analysis.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instr8 {
    /// [`Opcode`] discriminant.
    pub op: u8,
    /// Padding / auxiliary bit field (0 for every opcode today).
    pub aux: u8,
    /// Destination slot. For [`Opcode::FmaAcc`] this is also the accumulator.
    pub dst: u16,
    /// First source slot / input index / constant pool index.
    pub src0: u16,
    /// Second source slot. [`Opcode::Powi`] reinterprets this as `i16`.
    pub src1: u16,
}

const _: () = assert!(std::mem::size_of::<Instr8>() == 8);
const _: () = assert!(std::mem::align_of::<Instr8>() == 2);

impl Instr8 {
    #[inline(always)]
    pub const fn new(op: Opcode, dst: u16, src0: u16, src1: u16) -> Self {
        Self {
            op: op as u8,
            aux: 0,
            dst,
            src0,
            src1,
        }
    }

    #[inline(always)]
    pub const fn opcode(self) -> u8 {
        self.op
    }

    /// Decodes the opcode, returning `None` for corrupted programs.
    #[inline(always)]
    pub const fn op_kind(self) -> Option<Opcode> {
        Opcode::from_u8(self.op)
    }

    /// `Powi` exponent (`src1` reinterpreted as a small signed integer).
    #[inline(always)]
    pub const fn exponent(self) -> i16 {
        self.src1 as i16
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8; 8] {
        bytemuck::cast_ref(self)
    }
}

/// IR opcodes. The discriminant is stored in [`Instr8::op`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Opcode {
    LoadInput = 0,
    LoadConst = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    /// `dst = fma(src0, src1, dst)`: the old destination is the accumulator.
    FmaAcc = 6,
    Neg = 7,
    Recip = 8,
    Square = 9,
    /// `dst = src0 ^ (src1 as i16)`.
    Powi = 10,
    /// `dst = src0 ^ src1`.
    Powf = 11,
    Sin = 12,
    Cos = 13,
    Tan = 14,
    Cot = 15,
    Sec = 16,
    Csc = 17,
    Exp = 18,
    Log = 19,
    Sqrt = 20,
    Abs = 21,
    Sinh = 22,
    Cosh = 23,
    Tanh = 24,
    Asin = 25,
    Atan = 26,
    /// Load `[re, im]` from [`FlatProgram::complex_consts`]. The scalar
    /// evaluator rejects this instruction; the complex evaluator consumes it.
    LoadComplexConst = 27,
    /// Overflow/underflow-safe Euclidean norm `sqrt(a^2 + b^2)`.
    Hypot2 = 28,
    /// Overflow/underflow-safe `log(exp(a) + exp(b))`.
    LogSumExp2 = 29,
    /// Load scalar parameter `src0` from the per-sweep parameter slice.
    ///
    /// Parameters are broadcast to every point of an evaluation tile, so a
    /// component-value sweep reuses one immutable [`FlatProgram`] instead of
    /// recompiling. Programmes without parameters never contain this opcode,
    /// and existing evaluators keep working unchanged.
    LoadParam = 30,
}

impl Opcode {
    pub const ALL: [Opcode; 31] = [
        Self::LoadInput,
        Self::LoadConst,
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::FmaAcc,
        Self::Neg,
        Self::Recip,
        Self::Square,
        Self::Powi,
        Self::Powf,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Cot,
        Self::Sec,
        Self::Csc,
        Self::Exp,
        Self::Log,
        Self::Sqrt,
        Self::Abs,
        Self::Sinh,
        Self::Cosh,
        Self::Tanh,
        Self::Asin,
        Self::Atan,
        Self::LoadComplexConst,
        Self::Hypot2,
        Self::LogSumExp2,
        Self::LoadParam,
    ];

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if v <= Self::LoadParam as u8 {
            // SAFETY: the enum is `repr(u8)` and contiguous over 0..=30.
            Some(unsafe { std::mem::transmute::<u8, Opcode>(v) })
        } else {
            None
        }
    }

    /// Unary ops take exactly one source slot.
    #[inline(always)]
    pub const fn is_unary(self) -> bool {
        (self as u8) >= Self::Neg as u8 && (self as u8) <= Self::Atan as u8
    }

    /// Built-in transcendental / algebraic function opcodes.
    #[inline(always)]
    pub const fn is_function(self) -> bool {
        (self as u8) >= Self::Sin as u8 && (self as u8) <= Self::Atan as u8
    }

    #[inline(always)]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LoadInput => "load_input",
            Self::LoadConst => "load_const",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::FmaAcc => "fma",
            Self::Neg => "neg",
            Self::Recip => "recip",
            Self::Square => "square",
            Self::Powi => "powi",
            Self::Powf => "powf",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Cot => "cot",
            Self::Sec => "sec",
            Self::Csc => "csc",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::Asin => "asin",
            Self::Atan => "atan",
            Self::LoadComplexConst => "load_complex_const",
            Self::Hypot2 => "hypot2",
            Self::LogSumExp2 => "logsumexp2",
            Self::LoadParam => "load_param",
        }
    }

    /// Maps a built-in [`FunKind`] to its opcode.
    #[inline(always)]
    pub const fn from_fun(kind: FunKind) -> Self {
        match kind {
            FunKind::Sin => Self::Sin,
            FunKind::Cos => Self::Cos,
            FunKind::Tan => Self::Tan,
            FunKind::Cot => Self::Cot,
            FunKind::Sec => Self::Sec,
            FunKind::Csc => Self::Csc,
            FunKind::Exp => Self::Exp,
            FunKind::Log => Self::Log,
            FunKind::Sqrt => Self::Sqrt,
            FunKind::Abs => Self::Abs,
            FunKind::Sinh => Self::Sinh,
            FunKind::Cosh => Self::Cosh,
            FunKind::Tanh => Self::Tanh,
            FunKind::Asin => Self::Asin,
            FunKind::Atan => Self::Atan,
        }
    }
}

/// Compilation knobs; each flag is independently A/B-testable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    /// Promote repeated `(a, b)` operand pairs in n-ary `Add`/`Mul` nodes.
    pub enable_cpe: bool,
    /// Skip CPE when the program has fewer lowered SSA operations than this.
    /// The analysis costs more than the instructions it can remove for small
    /// programs; tests or specialized callers can force it with `0`.
    pub cpe_min_ops: usize,
    /// Fuse `Add(const, Mul(a, b))` chains into `FmaAcc`.
    pub enable_fma: bool,
    /// Reuse dead physical slots instead of one slot per SSA value.
    pub enable_slot_reuse: bool,
    /// When set, constants are also emitted in Montgomery `Fp30` form and the
    /// DAG is validated for field compatibility.
    pub fp30_prime: Option<FourierPrime>,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            enable_cpe: true,
            cpe_min_ops: crate::cpe::CPE_MIN_OPS,
            enable_fma: true,
            enable_slot_reuse: true,
            fp30_prime: None,
        }
    }
}

impl CompileConfig {
    pub const fn new() -> Self {
        Self {
            enable_cpe: true,
            cpe_min_ops: crate::cpe::CPE_MIN_OPS,
            enable_fma: true,
            enable_slot_reuse: true,
            fp30_prime: None,
        }
    }

    pub const fn scalar_only() -> Self {
        Self {
            enable_cpe: false,
            cpe_min_ops: 0,
            enable_fma: false,
            enable_slot_reuse: false,
            fp30_prime: None,
        }
    }

    pub const fn with_fp30(mut self, prime: FourierPrime) -> Self {
        self.fp30_prime = Some(prime);
        self
    }
}

/// Per-programme cache for the native x86-64 micro-kernels.
///
/// On non-x86 targets this is a zero-sized placeholder so `FlatProgram` keeps
/// the same shape everywhere.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
pub use crate::x86_codegen::NativeCache;
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
)))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeCache;

/// A compiled straight-line program in flat SSA form.
///
/// The program is fully immutable after lowering (`Send + Sync`), so one
/// instance can be evaluated concurrently from any number of threads, each
/// with a different parameter vector.
#[derive(Clone, Debug, Default)]
pub struct FlatProgram {
    pub instrs: Vec<Instr8>,
    pub consts: Vec<f64>,
    /// Complex constant pool addressed by [`Opcode::LoadComplexConst`].
    pub complex_consts: Vec<[f64; 2]>,
    /// Number of per-point vector inputs (`vars`, indexed by
    /// [`Opcode::LoadInput`]).
    pub n_inputs: usize,
    /// Number of per-sweep scalar inputs (`params`, indexed by
    /// [`Opcode::LoadParam`]); `0` for every programme compiled through
    /// [`Compiler::compile`](crate::Compiler::compile).
    pub n_params: usize,
    /// Physical scratch slot holding each requested output.
    pub output_slots: Vec<u16>,
    /// Number of physical scratch slots (the evaluator scratch length).
    pub num_slots: u16,
    /// Number of SSA operations (== `instrs.len()`; kept for tier decisions).
    pub node_count: usize,
    /// Whether every operation is meaningful modulo a prime.
    pub supports_fp30: bool,
    /// Montgomery-form constants parallel to [`FlatProgram::consts`]; populated
    /// only when the program was compiled with [`CompileConfig::fp30_prime`].
    pub fp30_consts: Vec<u32>,
    /// SSA ids of the outputs (used by the straight-line WGSL emitter).
    pub output_ssa: Vec<u32>,
    /// Lazily compiled native x86-64 kernels (Phase 7B). Cloning a programme
    /// shares the cache; mutating the cloned instruction stream afterwards is
    /// not supported (programmes are immutable by contract).
    #[doc(hidden)]
    pub native: std::sync::Arc<NativeCache>,
}

impl FlatProgram {
    /// Minimum scratch length accepted by the scalar evaluators.
    #[inline]
    pub fn scratch_len(&self) -> usize {
        self.num_slots as usize
    }

    /// Total distinct DAG values before slot reuse (SSA instruction count).
    #[inline]
    pub fn ssa_count(&self) -> usize {
        self.instrs.len()
    }

    /// Number of per-point vector inputs (`vars`).
    #[inline]
    pub fn n_vars(&self) -> usize {
        self.n_inputs
    }

    /// Number of per-sweep scalar inputs (`params`).
    #[inline]
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// Number of requested outputs.
    #[inline]
    pub fn n_outputs(&self) -> usize {
        self.output_slots.len()
    }

    /// Whether the programme reads at least one scalar parameter.
    #[inline]
    pub fn has_params(&self) -> bool {
        self.n_params > 0
    }

    /// Whether this program is a pure polynomial/rational DAG suitable for
    /// exact modular evaluation.
    #[inline]
    pub fn is_modular(&self) -> bool {
        self.supports_fp30
    }
}

#[derive(Clone, Copy, Debug)]
enum SsaNode {
    LoadInput { input: u16 },
    LoadParam { param: u16 },
    LoadConst { cidx: u16 },
    LoadComplexConst { cidx: u16 },
    Unary { op: Opcode, a: u32 },
    Binary { op: Opcode, a: u32, b: u32 },
    Powi { base: u32, exp: i16 },
    Fma { a: u32, b: u32, acc: u32 },
}

impl SsaNode {
    fn for_each_source(self, mut f: impl FnMut(u32)) {
        match self {
            SsaNode::LoadInput { .. }
            | SsaNode::LoadParam { .. }
            | SsaNode::LoadConst { .. }
            | SsaNode::LoadComplexConst { .. } => {}
            SsaNode::Unary { a, .. } => f(a),
            SsaNode::Binary { a, b, .. } => {
                f(a);
                f(b);
            }
            SsaNode::Powi { base, .. } => f(base),
            SsaNode::Fma { a, b, acc } => {
                f(a);
                f(b);
                f(acc);
            }
        }
    }
}

/// Compiles hash-consed DAGs into [`FlatProgram`]s.
#[derive(Clone, Debug, Default)]
pub struct Compiler {
    opts: CompileConfig,
}

impl Compiler {
    pub fn new(opts: CompileConfig) -> Self {
        Self { opts }
    }

    pub fn options(&self) -> CompileConfig {
        self.opts
    }

    /// Lowers `outputs` (a multi-output DAG slice) over `inputs`.
    pub fn compile(
        &self,
        arena: &Arena,
        inputs: &[ExprId],
        outputs: &[ExprId],
    ) -> Result<FlatProgram, JitError> {
        Lowering::new(arena, inputs, &[], outputs, self.opts)?.run()
    }

    /// Lowers `outputs` over a split `vars` / `params` input list.
    ///
    /// `vars` become per-point vector columns (`0..n_vars`) and `params` become
    /// per-sweep scalars (`0..n_params`, [`Opcode::LoadParam`]). All outputs
    /// are lowered in one topological pass, so subexpressions shared between
    /// them are emitted once.
    pub fn compile_multi(
        &self,
        arena: &Arena,
        outputs: &[ExprId],
        vars: &[SymbolId],
        params: &[SymbolId],
    ) -> Result<FlatProgram, JitError> {
        let vars = intern_symbols(arena, vars);
        let params = intern_symbols(arena, params);
        Lowering::new(arena, &vars, &params, outputs, self.opts)?.run()
    }

    /// Convenience wrapper that requests exact modular constant lowering.
    pub fn compile_fp30(
        &self,
        arena: &Arena,
        inputs: &[ExprId],
        outputs: &[ExprId],
        prime: FourierPrime,
    ) -> Result<FlatProgram, JitError> {
        let opts = CompileConfig {
            fp30_prime: Some(prime),
            ..self.opts
        };
        Lowering::new(arena, inputs, &[], outputs, opts)?.run()
    }
}

/// One-shot compile with explicit options.
pub fn compile(
    arena: &Arena,
    inputs: &[ExprId],
    outputs: &[ExprId],
    opts: CompileConfig,
) -> Result<FlatProgram, JitError> {
    Compiler::new(opts).compile(arena, inputs, outputs)
}

/// One-shot multi-output compile with `vars` / `params` separation.
///
/// Equivalent to `Compiler::new(CompileConfig::default()).compile_multi(..)`.
pub fn compile_multi(
    arena: &Arena,
    outputs: &[ExprId],
    vars: &[SymbolId],
    params: &[SymbolId],
) -> Result<FlatProgram, JitError> {
    Compiler::default().compile_multi(arena, outputs, vars, params)
}

/// Resolves `SymbolId`s to their hash-consed `Op::Sym` nodes.
fn intern_symbols(arena: &Arena, syms: &[SymbolId]) -> Vec<ExprId> {
    syms.iter()
        .map(|&s| arena.intern_sym(RegionKind::Base, s))
        .collect()
}

// ----------------------------------------------------------------------
// Exact constant conversion
// ----------------------------------------------------------------------

/// Converts a symbolic coefficient to the nearest `f64`.
pub fn coeff_to_f64(arena: &Arena, c: Coeff8) -> f64 {
    if let Some(v) = c.as_small_int() {
        return v as f64;
    }
    if let Some((n, d)) = c.as_small_rat() {
        return n as f64 / d as f64;
    }
    parse_ratio_f64(&c.to_string_value(arena.big_of_coeff(c))).unwrap_or(f64::NAN)
}

fn parse_ratio_f64(s: &str) -> Option<f64> {
    match s.split_once('/') {
        Some((num, den)) => {
            let n: f64 = num.parse().ok()?;
            let d: f64 = den.parse().ok()?;
            Some(n / d)
        }
        None => s.parse().ok(),
    }
}

/// Converts a symbolic coefficient to a residue modulo `p` exactly.
pub fn coeff_to_fp30(arena: &Arena, c: Coeff8, fp: &FourierPrime) -> Option<u32> {
    let p = fp.p as u64;
    if let Some(v) = c.as_small_int() {
        return Some(reduce_i64_mod(v, p) as u32);
    }
    if let Some((n, d)) = c.as_small_rat() {
        let num = reduce_i64_mod(n as i64, p);
        let den = (d as u64) % p;
        if den == 0 {
            return None;
        }
        return Some(((num as u128 * pow_mod_u64(den, p - 2, p) as u128) % p as u128) as u32);
    }
    parse_ratio_mod(&c.to_string_value(arena.big_of_coeff(c)), p)
}

fn parse_ratio_mod(s: &str, p: u64) -> Option<u32> {
    match s.split_once('/') {
        Some((num, den)) => {
            let n = decimal_mod(num, p)?;
            let d = decimal_mod(den, p)?;
            if d == 0 {
                return None;
            }
            Some(((n as u128 * pow_mod_u64(d, p - 2, p) as u128) % p as u128) as u32)
        }
        None => Some(decimal_mod(s, p)? as u32),
    }
}

/// Reduces an arbitrary-length decimal integer string modulo `p`.
fn decimal_mod(s: &str, p: u64) -> Option<u64> {
    let (neg, digits) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    if digits.is_empty() || digits.len() > 1_000_000 {
        return None;
    }
    let mut acc: u64 = 0;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = ((acc as u128 * 10 + (b - b'0') as u128) % p as u128) as u64;
    }
    Some(if neg && acc != 0 { p - acc } else { acc })
}

// ----------------------------------------------------------------------
// Lowering
// ----------------------------------------------------------------------

/// Exact `Rat(1, 2)` exponent (the `sqrt` power form).
#[inline]
fn is_half_pow(arena: &Arena, exp: ExprId) -> bool {
    arena.op(exp) == Op::Rat
        && matches!(
            arena.coeff_of(exp).and_then(|c| c.as_small_rat()),
            Some((1, 2))
        )
}

/// Fused stable-function pattern recognized at lowering time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StableOp {
    /// `sqrt(x_1^2 + ... + x_k^2)` -> balanced `Hypot2` tree.
    Hypot,
    /// `log(exp(x_1) + ... + exp(x_k))` -> balanced `LogSumExp2` tree.
    LogSumExp,
}

#[derive(Clone, Debug)]
struct StablePlan {
    op: StableOp,
    /// The `x_i` operands actually lowered into the balanced tree.
    operands: Vec<ExprId>,
}

/// How a leaf is bound at evaluation time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Binding {
    /// Per-point vector column (`LoadInput`).
    Var(u16),
    /// Per-sweep scalar (`LoadParam`).
    Param(u16),
}

struct Lowering<'a> {
    arena: &'a Arena,
    opts: CompileConfig,
    input_index: HashMap<ExprId, u16>,
    /// Parameter leaves (`0..n_params`), lowered to [`Opcode::LoadParam`].
    param_index: HashMap<ExprId, u16>,
    /// Symbol-identity fallback maps, so a symbol node interned in a different
    /// region still resolves to the requested binding.
    var_syms: HashMap<u32, u16>,
    param_syms: HashMap<u32, u16>,
    /// Materialized values (including folded constants).
    ssa: HashMap<ExprId, u32>,
    /// Compile-time constant values of folded nodes.
    folded: HashMap<ExprId, f64>,
    /// Emitted SSA values.
    nodes: Vec<SsaNode>,
    consts: Vec<f64>,
    complex_consts: Vec<[f64; 2]>,
    fp30_consts: Vec<u32>,
    /// Deduplicated constant pool lookup keyed by `(f64 bits, fp30 residue)`.
    /// The residue is `u32::MAX` for non-modular constants, so two exact
    /// rationals that round to the same `f64` never share a modular entry.
    const_lookup: HashMap<(u64, u32), u16>,
    /// CPE operand lists and promoted pair temporaries.
    cpe: CpePlan,
    /// SSA value of each promoted CPE temporary.
    temp_ssa: Vec<Option<u32>>,
    /// `Mul` nodes inlined into their parent `Add`.
    fused: HashSet<ExprId>,
    /// Stable-function fusion plans keyed by their root (`Sqrt` / `Log` /
    /// half power).
    stable: HashMap<ExprId, StablePlan>,
    /// Pattern-internal nodes skipped by the generic lowering loop.
    stable_consumed: HashSet<ExprId>,
    use_count: HashMap<ExprId, u32>,
    supports_fp30: bool,
    outputs: Vec<ExprId>,
    /// Value-independent structural keys, used to order commutative operands
    /// so that isomorphic expressions lower to the same instruction stream.
    shape_keys: HashMap<ExprId, u64>,
    /// Structural keys of caller-bound leaves (inputs and params).
    bound_keys: HashMap<ExprId, u64>,
    /// Structural keys of promoted CPE temporaries.
    temp_keys: Vec<u64>,
}

impl<'a> Lowering<'a> {
    fn new(
        arena: &'a Arena,
        vars: &[ExprId],
        params: &[ExprId],
        outputs: &[ExprId],
        opts: CompileConfig,
    ) -> Result<Self, JitError> {
        if vars.len() > u16::MAX as usize {
            return Err(JitError::TooLarge {
                what: "inputs",
                count: vars.len(),
            });
        }
        if params.len() > u16::MAX as usize {
            return Err(JitError::TooLarge {
                what: "params",
                count: params.len(),
            });
        }
        if outputs.is_empty() {
            return Err(JitError::NoOutputs);
        }
        let mut input_index = HashMap::with_capacity(vars.len());
        for (i, &id) in vars.iter().enumerate() {
            if input_index.insert(id, i as u16).is_some() {
                return Err(JitError::DuplicateInput(id));
            }
        }
        let mut param_index = HashMap::with_capacity(params.len());
        for (i, &id) in params.iter().enumerate() {
            if input_index.contains_key(&id) || param_index.insert(id, i as u16).is_some() {
                return Err(JitError::DuplicateInput(id));
            }
        }
        let mut var_syms = HashMap::with_capacity(vars.len());
        for (i, &id) in vars.iter().enumerate() {
            if arena.op(id) == Op::Sym {
                var_syms.entry(arena.node(id).payload).or_insert(i as u16);
            }
        }
        let mut param_syms = HashMap::with_capacity(params.len());
        for (i, &id) in params.iter().enumerate() {
            if arena.op(id) == Op::Sym {
                param_syms.entry(arena.node(id).payload).or_insert(i as u16);
            }
        }
        Ok(Self {
            arena,
            opts,
            input_index,
            param_index,
            var_syms,
            param_syms,
            ssa: HashMap::new(),
            folded: HashMap::new(),
            nodes: Vec::new(),
            consts: Vec::new(),
            complex_consts: Vec::new(),
            fp30_consts: Vec::new(),
            const_lookup: HashMap::new(),
            cpe: CpePlan::default(),
            temp_ssa: Vec::new(),
            fused: HashSet::new(),
            stable: HashMap::new(),
            stable_consumed: HashSet::new(),
            use_count: HashMap::new(),
            supports_fp30: true,
            outputs: outputs.to_vec(),
            shape_keys: HashMap::new(),
            bound_keys: HashMap::new(),
            temp_keys: Vec::new(),
        })
    }

    /// Resolves a leaf to its evaluation-time binding.
    ///
    /// The exact `ExprId` match is authoritative; the symbol-identity fallback
    /// keeps `compile_multi` working when the caller's DAG was interned in a
    /// region other than `RegionKind::Base`.
    fn binding_of(&self, id: ExprId) -> Option<Binding> {
        if let Some(&i) = self.input_index.get(&id) {
            return Some(Binding::Var(i));
        }
        if let Some(&i) = self.param_index.get(&id) {
            return Some(Binding::Param(i));
        }
        let node = self.arena.node(id);
        if node.op() == Op::Sym {
            if let Some(&i) = self.var_syms.get(&node.payload) {
                return Some(Binding::Var(i));
            }
            if let Some(&i) = self.param_syms.get(&node.payload) {
                return Some(Binding::Param(i));
            }
        }
        None
    }

    /// Whether `id` is an opaque leaf (provided by the caller, never lowered).
    fn is_bound_leaf(&self, id: ExprId) -> bool {
        self.binding_of(id).is_some()
    }

    /// Computes the value-independent ordering keys before lowering.
    fn prepare_order_keys(&mut self) {
        let mut bound = HashMap::with_capacity(self.input_index.len() + self.param_index.len());
        for (&id, &slot) in &self.input_index {
            bound.insert(id, norm::mix(0x11, slot as u64));
        }
        for (&id, &slot) in &self.param_index {
            bound.insert(id, norm::mix(0x12, slot as u64));
        }
        self.shape_keys = norm::compute_keys(self.arena, &bound, &self.outputs);
        self.bound_keys = bound;
    }

    /// Keys for promoted CPE temporaries, derived from their plan operands so
    /// the order does not depend on promotion order.
    fn compute_temp_keys(&mut self) {
        let mut temp_keys = Vec::with_capacity(self.cpe.temps.len());
        for temp in &self.cpe.temps {
            let left = norm::operand_key(temp.left, &self.shape_keys, &temp_keys);
            let right = norm::operand_key(temp.right, &self.shape_keys, &temp_keys);
            let (lo, hi) = if left <= right {
                (left, right)
            } else {
                (right, left)
            };
            temp_keys.push(norm::mix(temp.op as u64, norm::mix(lo, hi)));
        }
        self.temp_keys = temp_keys;
    }

    fn run(mut self) -> Result<FlatProgram, JitError> {
        self.prepare_order_keys();
        let order = self.topological_order()?;
        if order.len() > MAX_SSA {
            return Err(JitError::TooLarge {
                what: "SSA operations",
                count: order.len(),
            });
        }
        self.compute_use_counts(&order);
        self.mark_stable_ops(&order);
        self.mark_fused();
        self.cpe = crate::cpe::plan(
            self.arena,
            &order,
            &self.fused,
            // Below the break-even size the pair analysis costs more than the
            // instructions it can remove; skip it entirely.
            self.opts.enable_cpe && order.len() >= self.opts.cpe_min_ops,
            &self.folded,
        );
        self.compute_temp_keys();
        self.temp_ssa = vec![None; self.cpe.temps.len()];

        for &id in &order {
            if self.fused.contains(&id) || self.stable_consumed.contains(&id) {
                continue;
            }
            self.lower_node(id)?;
        }

        // Resolve outputs (an output may also be a direct input or constant).
        let mut output_ssa = Vec::with_capacity(self.outputs.len());
        for i in 0..self.outputs.len() {
            let id = self.outputs[i];
            let ssa = self.ssa_of(id)?;
            output_ssa.push(ssa);
        }

        self.finish(output_ssa)
    }

    /// Explicit-stack post-order traversal: every unique `ExprId` is emitted
    /// exactly once, which *is* global CSE because the arena is hash-consed.
    fn topological_order(&self) -> Result<Vec<ExprId>, JitError> {
        let mut visited: HashSet<ExprId> = HashSet::new();
        let mut order = Vec::new();
        // (node, expanded)
        let mut stack: Vec<(ExprId, bool)> = Vec::with_capacity(64);
        for &out in self.outputs.iter().rev() {
            stack.push((out, false));
        }
        while let Some((id, expanded)) = stack.pop() {
            if expanded {
                order.push(id);
                continue;
            }
            if !visited.insert(id) {
                continue;
            }
            stack.push((id, true));
            // Inputs are opaque values: their defining subtree is never
            // evaluated, so it must not enter the instruction stream.
            if self.is_bound_leaf(id) {
                continue;
            }
            let children = self.arena.children(id);
            if children.len() > zym_core::MAX_FLAT_ARITY {
                return Err(JitError::TooLarge {
                    what: "node arity",
                    count: children.len(),
                });
            }
            let order = norm::ordered_children(
                self.arena,
                self.arena.op(id),
                children,
                &self.bound_keys,
                &self.shape_keys,
            )
            .unwrap_or_else(|| (0..children.len()).collect());
            for &index in order.iter().rev() {
                let c = children[index];
                if !visited.contains(&c) {
                    stack.push((c, false));
                }
            }
        }
        Ok(order)
    }

    fn compute_use_counts(&mut self, order: &[ExprId]) {
        self.use_count.reserve(order.len());
        for &out in &self.outputs {
            *self.use_count.entry(out).or_insert(0) += 1;
        }
        for &id in order {
            for &c in self.arena.children(id) {
                *self.use_count.entry(c).or_insert(0) += 1;
            }
        }
    }

    /// Recognizes unit-coefficient stable-function patterns and marks the
    /// internal `Add` / `Pow` / `Exp` nodes so the generic loop skips them.
    ///
    /// Only `Pow(x, Int(2))` and `Fun(Exp, x)` children are accepted: a
    /// coefficient outside the power (`c * x^2`) or exponent (`exp(c*x)`)
    /// excludes the pattern, which keeps `SkeletonCache` constant-slot
    /// patching shape-safe (a patched sign can never turn into `Hypot2`).
    fn mark_stable_ops(&mut self, order: &[ExprId]) {
        if self.opts.fp30_prime.is_some() {
            // Stable ops are floating-point only; let the generic lowering
            // produce the existing Fp30 unsupported error.
            return;
        }
        for &root in order {
            if self.is_bound_leaf(root) || self.stable.contains_key(&root) {
                continue;
            }
            let Some((op, add, terms, operands)) = self.stable_candidate(root) else {
                continue;
            };
            // Every internal node must have exactly one consumer, otherwise
            // skipping it would leave another consumer without an SSA value.
            if self.is_bound_leaf(add)
                || terms.iter().any(|&t| self.is_bound_leaf(t))
                || self.use_count.get(&add).copied().unwrap_or(0) != 1
                || terms
                    .iter()
                    .any(|t| self.use_count.get(t).copied().unwrap_or(0) != 1)
            {
                continue;
            }
            self.stable_consumed.insert(add);
            self.stable_consumed.extend(terms);
            self.stable.insert(root, StablePlan { op, operands });
        }
    }

    fn stable_candidate(
        &self,
        root: ExprId,
    ) -> Option<(StableOp, ExprId, Vec<ExprId>, Vec<ExprId>)> {
        let arena = self.arena;
        let node = arena.node(root);
        match node.op() {
            Op::Fun => {
                let kind = arena.fun_kind(root)?;
                let children = arena.children(root);
                if children.len() != 1 {
                    return None;
                }
                match kind {
                    FunKind::Sqrt => self
                        .hypot_terms(children[0])
                        .map(|(add, terms, ops)| (StableOp::Hypot, add, terms, ops)),
                    FunKind::Log => self
                        .logsumexp_terms(children[0])
                        .map(|(add, terms, ops)| (StableOp::LogSumExp, add, terms, ops)),
                    _ => None,
                }
            }
            Op::Pow => {
                let children = arena.children(root);
                if children.len() != 2 || !is_half_pow(arena, children[1]) {
                    return None;
                }
                self.hypot_terms(children[0])
                    .map(|(add, terms, ops)| (StableOp::Hypot, add, terms, ops))
            }
            _ => None,
        }
    }

    /// `Add` whose children are exactly `Pow(x_i, Int(2))` (unit
    /// coefficient, exact integer exponent two).
    fn hypot_terms(&self, add: ExprId) -> Option<(ExprId, Vec<ExprId>, Vec<ExprId>)> {
        let arena = self.arena;
        if arena.op(add) != Op::Add {
            return None;
        }
        let terms = arena.children(add);
        if terms.len() < 2 {
            return None;
        }
        let mut term_ids = Vec::with_capacity(terms.len());
        let mut operands = Vec::with_capacity(terms.len());
        for &term in terms {
            if arena.op(term) != Op::Pow {
                return None;
            }
            let ch = arena.children(term);
            if ch.len() != 2 || arena.op(ch[1]) != Op::Int {
                return None;
            }
            let coeff = arena.coeff_of(ch[1])?;
            if coeff.to_i64(arena.big_of_coeff(coeff)) != Some(2) {
                return None;
            }
            term_ids.push(term);
            operands.push(ch[0]);
        }
        Some((add, term_ids, operands))
    }

    /// `Add` whose children are exactly `Fun(Exp, x_i)` (unit coefficient).
    fn logsumexp_terms(&self, add: ExprId) -> Option<(ExprId, Vec<ExprId>, Vec<ExprId>)> {
        let arena = self.arena;
        if arena.op(add) != Op::Add {
            return None;
        }
        let terms = arena.children(add);
        if terms.len() < 2 {
            return None;
        }
        let mut term_ids = Vec::with_capacity(terms.len());
        let mut operands = Vec::with_capacity(terms.len());
        for &term in terms {
            if arena.op(term) != Op::Fun || arena.fun_kind(term) != Some(FunKind::Exp) {
                return None;
            }
            let ch = arena.children(term);
            if ch.len() != 1 {
                return None;
            }
            term_ids.push(term);
            operands.push(ch[0]);
        }
        Some((add, term_ids, operands))
    }

    /// Lowers a recognized pattern as a balanced binary tree of `k - 1`
    /// two-input stable instructions.
    fn lower_stable(&mut self, root: ExprId, plan: StablePlan) -> Result<(), JitError> {
        let opcode = match plan.op {
            StableOp::Hypot => Opcode::Hypot2,
            StableOp::LogSumExp => Opcode::LogSumExp2,
        };
        let mut level: Vec<u32> = Vec::with_capacity(plan.operands.len());
        for &operand in &plan.operands {
            level.push(self.ssa_of(operand)?);
        }
        if level.is_empty() {
            return Err(JitError::Internal("empty stable pattern"));
        }
        while level.len() > 1 {
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            let mut i = 0;
            while i + 1 < level.len() {
                next.push(self.emit_binary(opcode, level[i], level[i + 1])?);
                i += 2;
            }
            if i < level.len() {
                next.push(level[i]);
            }
            level = next;
        }
        self.ssa.insert(root, level[0]);
        Ok(())
    }

    /// Marks `Mul` operands that are safe to inline into an `Add` as an
    /// `FmaAcc`: two direct factors and exactly one consumer.
    fn mark_fused(&mut self) {
        if !self.opts.enable_fma {
            return;
        }
        let add_nodes: Vec<ExprId> = self
            .use_count
            .keys()
            .copied()
            .filter(|&id| self.arena.op(id) == Op::Add)
            .collect();
        for add in add_nodes {
            for &c in self.arena.children(add) {
                if self.arena.op(c) == Op::Mul
                    && self.arena.children(c).len() == 2
                    && self.use_count.get(&c).copied().unwrap_or(0) == 1
                    && !self.is_const_expr(c)
                {
                    self.fused.insert(c);
                }
            }
        }
    }

    #[inline]
    fn is_const_expr(&self, id: ExprId) -> bool {
        self.folded.contains_key(&id)
            || self.arena.node(id).is_leaf() && self.arena.coeff_of(id).is_some()
    }

    fn const_value_of(&self, id: ExprId) -> Option<f64> {
        if let Some(&v) = self.folded.get(&id) {
            return Some(v);
        }
        self.arena.coeff_of(id).map(|c| coeff_to_f64(self.arena, c))
    }

    // ------------------------------------------------------------------
    // Emission
    // ------------------------------------------------------------------

    fn push_node(&mut self, node: SsaNode) -> Result<u32, JitError> {
        if self.nodes.len() >= u16::MAX as usize {
            return Err(JitError::TooLarge {
                what: "SSA operations",
                count: self.nodes.len() + 1,
            });
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        Ok(id)
    }

    fn emit_unary(&mut self, op: Opcode, a: u32) -> Result<u32, JitError> {
        self.push_node(SsaNode::Unary { op, a })
    }

    fn emit_binary(&mut self, op: Opcode, a: u32, b: u32) -> Result<u32, JitError> {
        self.push_node(SsaNode::Binary { op, a, b })
    }

    fn emit_powi(&mut self, base: u32, exp: i16) -> Result<u32, JitError> {
        self.push_node(SsaNode::Powi { base, exp })
    }

    fn emit_fma(&mut self, a: u32, b: u32, acc: u32) -> Result<u32, JitError> {
        self.push_node(SsaNode::Fma { a, b, acc })
    }

    /// Interns `value` in the constant pool (deduplicated by bit pattern and,
    /// when compiled modularly, by exact residue).
    fn const_index_keyed(&mut self, value: f64, fp30: Option<u32>) -> Result<u16, JitError> {
        let modular = self.opts.fp30_prime.is_some();
        if modular && fp30.is_none() {
            return Err(JitError::InexactConstant { value });
        }
        let key = (value.to_bits(), fp30.unwrap_or(u32::MAX));
        if let Some(&idx) = self.const_lookup.get(&key) {
            return Ok(idx);
        }
        if self.consts.len() >= u16::MAX as usize {
            return Err(JitError::TooLarge {
                what: "constants",
                count: self.consts.len() + 1,
            });
        }
        let idx = self.consts.len() as u16;
        self.consts.push(value);
        if modular {
            let prime = self.opts.fp30_prime.expect("modular compilation");
            // Store the Montgomery image so evaluators can use the constant
            // directly with `fourier_reduction`.
            self.fp30_consts
                .push(prime.frep(fp30.expect("checked above")));
        }
        self.const_lookup.insert(key, idx);
        Ok(idx)
    }

    fn const_index(&mut self, value: f64) -> Result<u16, JitError> {
        self.const_index_keyed(value, None)
    }

    /// Interns a complex constant in the side pool.
    fn complex_const_index(&mut self, re: f64, im: f64) -> Result<u16, JitError> {
        if let Some(i) = self
            .complex_consts
            .iter()
            .position(|c| c[0].to_bits() == re.to_bits() && c[1].to_bits() == im.to_bits())
        {
            return Ok(i as u16);
        }
        if self.complex_consts.len() >= u16::MAX as usize {
            return Err(JitError::TooLarge {
                what: "complex constants",
                count: self.complex_consts.len() + 1,
            });
        }
        let idx = self.complex_consts.len() as u16;
        self.complex_consts.push([re, im]);
        Ok(idx)
    }

    fn load_complex_const(&mut self, re: f64, im: f64) -> Result<u32, JitError> {
        let idx = self.complex_const_index(re, im)?;
        self.push_node(SsaNode::LoadComplexConst { cidx: idx })
    }

    /// Lowers an `Op::Ext` node.
    ///
    /// Only numeric extension leaves are evaluable: mathematical constants,
    /// `f64` leaves and explicit complex leaves. Everything else (relations,
    /// sets, inert calculus nodes, ...) reports [`JitError::UnsupportedOp`];
    /// no extension node is ever silently assigned a numeric value.
    fn lower_ext(&mut self, id: ExprId) -> Result<(), JitError> {
        let ext = self
            .arena
            .ext_of(id)
            .ok_or(JitError::Internal("missing extension record"))?;
        match ext.kind {
            ExtKind::Const => {
                let cid = ext.const_id().ok_or(JitError::UnsupportedOp {
                    op: "unknown constant id",
                })?;
                if cid == ConstId::I {
                    if self.opts.fp30_prime.is_some() {
                        return Err(JitError::UnsupportedOp {
                            op: "imaginary unit under Fp30",
                        });
                    }
                    let ssa = self.load_complex_const(0.0, 1.0)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::UnsupportedOp {
                        op: "irrational constant under Fp30",
                    });
                }
                let value = cid.to_f64();
                let ssa = self.load_const(value)?;
                if value.is_finite() {
                    self.folded.insert(id, value);
                }
                self.ssa.insert(id, ssa);
            }
            ExtKind::Float => {
                let value = f64::from_bits(ext.aux_u64());
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::InexactConstant { value });
                }
                let ssa = self.load_const(value)?;
                if value.is_finite() {
                    self.folded.insert(id, value);
                }
                self.ssa.insert(id, ssa);
            }
            ExtKind::BigFloat => {
                let value = self
                    .arena
                    .bigfloat_of(id)
                    .map(|bf| bf.to_f64())
                    .ok_or(JitError::Internal("missing bigfloat value"))?;
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::InexactConstant { value });
                }
                let ssa = self.load_const(value)?;
                if value.is_finite() {
                    self.folded.insert(id, value);
                }
                self.ssa.insert(id, ssa);
            }
            ExtKind::Complex => {
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::UnsupportedOp {
                        op: "complex value under Fp30",
                    });
                }
                let children = self.arena.children(id).to_vec();
                if children.len() != 2 {
                    return Err(JitError::UnsupportedArity {
                        op: "complex",
                        arity: children.len(),
                    });
                }
                let re = self.ssa_of(children[0])?;
                let im = self.ssa_of(children[1])?;
                let i = self.load_complex_const(0.0, 1.0)?;
                let imi = self.emit_binary(Opcode::Mul, im, i)?;
                let ssa = self.emit_binary(Opcode::Add, re, imi)?;
                self.ssa.insert(id, ssa);
            }
            ExtKind::Parallel => {
                // `z_1 || ... || z_k = 1 / (1/z_1 + ... + 1/z_k)`: `k` recips,
                // `k - 1` adds and one final recip, with no rational blowup.
                // The same flat SSA drives the scalar, SIMD, complex SoA and
                // WGSL backends (and Fp30, where `Recip` is a field inverse).
                let children = self.arena.children(id).to_vec();
                if children.is_empty() {
                    let ssa = if self.opts.fp30_prime.is_some() {
                        return Err(JitError::UnsupportedOp {
                            op: "parallel without branches under Fp30",
                        });
                    } else {
                        self.load_const(f64::INFINITY)?
                    };
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if children.len() == 1 {
                    let ssa = self.ssa_of(children[0])?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                let mut acc: Option<u32> = None;
                for &branch in &children {
                    let z = self.ssa_of(branch)?;
                    let y = self.emit_unary(Opcode::Recip, z)?;
                    acc = Some(match acc {
                        Some(a) => self.emit_binary(Opcode::Add, a, y)?,
                        None => y,
                    });
                }
                let ssa = self.emit_unary(Opcode::Recip, acc.expect("at least two branches"))?;
                self.ssa.insert(id, ssa);
            }
            _ => {
                return Err(JitError::UnsupportedOp {
                    op: ext.kind.name(),
                })
            }
        }
        Ok(())
    }

    /// Emits a fresh `LoadConst` for a symbolic constant expression. The SSA
    /// value is private (the pool entry is shared), so an `FmaAcc` may mutate
    /// it. A composite subtree folded by `try_fold` has no `Coeff8` leaf; its
    /// folded `f64` is materialized instead.
    fn load_const_expr(&mut self, id: ExprId) -> Result<u32, JitError> {
        if self.arena.coeff_of(id).is_none() {
            if let Some(&value) = self.folded.get(&id) {
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::NotLowered(id));
                }
                let idx = self.const_index(value)?;
                return self.push_node(SsaNode::LoadConst { cidx: idx });
            }
        }
        let c = self.arena.coeff_of(id).ok_or(JitError::NotLowered(id))?;
        let value = coeff_to_f64(self.arena, c);
        let fp30 = match self.opts.fp30_prime {
            Some(fp) => {
                Some(coeff_to_fp30(self.arena, c, &fp).ok_or(JitError::NonInvertibleConstant(id))?)
            }
            None => None,
        };
        let idx = self.const_index_keyed(value, fp30)?;
        self.push_node(SsaNode::LoadConst { cidx: idx })
    }

    /// Emits a `LoadConst` from an already-converted value.
    fn load_const(&mut self, value: f64) -> Result<u32, JitError> {
        let idx = self.const_index(value)?;
        self.push_node(SsaNode::LoadConst { cidx: idx })
    }

    fn load_input(&mut self, index: u16) -> Result<u32, JitError> {
        self.push_node(SsaNode::LoadInput { input: index })
    }

    /// Emits the per-tile scalar broadcast of parameter `index`.
    fn load_param(&mut self, index: u16) -> Result<u32, JitError> {
        self.push_node(SsaNode::LoadParam { param: index })
    }

    /// Materializes a bound leaf (`LoadInput` / `LoadParam`).
    fn materialize_leaf(&mut self, id: ExprId, binding: Binding) -> Result<u32, JitError> {
        let ssa = match binding {
            Binding::Var(i) => self.load_input(i)?,
            Binding::Param(i) => self.load_param(i)?,
        };
        self.ssa.insert(id, ssa);
        Ok(ssa)
    }

    /// Materializes an operand (DAG node or promoted CPE pair).
    fn operand_ssa(&mut self, operand: Operand) -> Result<u32, JitError> {
        match operand {
            Operand::Expr(id) => {
                // A `Mul` fused into its parent `Add` has no instruction of
                // its own; materialize it lazily when it is needed as a plain
                // value (e.g. when the accumulator is not owned yet).
                if self.fused.contains(&id) {
                    if let Some(&ssa) = self.ssa.get(&id) {
                        return Ok(ssa);
                    }
                    let ssa = self.emit_mul_operand(id)?;
                    self.ssa.insert(id, ssa);
                    return Ok(ssa);
                }
                self.ssa_of(id)
            }
            Operand::Temp(t) => self.materialize_temp(t as usize),
        }
    }

    fn materialize_temp(&mut self, t: usize) -> Result<u32, JitError> {
        if let Some(ssa) = self.temp_ssa[t] {
            return Ok(ssa);
        }
        let plan = self.cpe.temps[t].clone();
        let left = self.operand_ssa(plan.left)?;
        let right = self.operand_ssa(plan.right)?;
        let ssa = self.emit_binary(plan.op, left, right)?;
        self.temp_ssa[t] = Some(ssa);
        Ok(ssa)
    }

    fn ssa_of(&mut self, id: ExprId) -> Result<u32, JitError> {
        if let Some(&ssa) = self.ssa.get(&id) {
            return Ok(ssa);
        }
        // Inputs may be used directly without appearing in the traversal as
        // symbols (e.g. when an input *is* a composite node).
        if let Some(binding) = self.binding_of(id) {
            return self.materialize_leaf(id, binding);
        }
        if self.is_const_expr(id) {
            // `load_const_expr` keeps rationals exact under Fp30.
            let ssa = self.load_const_expr(id)?;
            self.ssa.insert(id, ssa);
            return Ok(ssa);
        }
        Err(JitError::NotLowered(id))
    }

    // ------------------------------------------------------------------
    // Node lowering
    // ------------------------------------------------------------------

    fn lower_node(&mut self, id: ExprId) -> Result<(), JitError> {
        // An input may be any subtree; it is supplied by the caller.
        if let Some(binding) = self.binding_of(id) {
            self.materialize_leaf(id, binding)?;
            return Ok(());
        }
        let arena = self.arena;
        match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat => {
                // Leaves emit no instruction here: every consumer either folds
                // the value or lazily materializes a private `LoadConst` via
                // `ssa_of` / `load_const_expr`. This avoids dead loads.
                let value = self
                    .arena
                    .coeff_of(id)
                    .map(|c| coeff_to_f64(self.arena, c))
                    .unwrap_or(0.0);
                self.folded.insert(id, value);
            }
            Op::Sym => {
                return Err(JitError::MissingInput(id));
            }
            Op::Add => self.lower_add(id)?,
            Op::Mul => self.lower_mul(id)?,
            Op::Pow => self.lower_pow(id)?,
            Op::Fun => self.lower_fun(id)?,
            Op::Ext => self.lower_ext(id)?,
        }
        Ok(())
    }

    fn operand_list(&self, id: ExprId) -> Vec<Operand> {
        let mut list = match self.cpe.lists.get(&id) {
            Some(list) => list.clone(),
            None => self
                .arena
                .children(id)
                .iter()
                .map(|&c| Operand::Expr(c))
                .collect(),
        };
        // Order commutative operands by structural shape, not by the literal
        // values that canonical `Add`/`Mul` storage sorts by. This keeps FMA
        // accumulator selection (and therefore rounding) identical for
        // expressions that differ only in patchable constants.
        if matches!(self.arena.op(id), Op::Add | Op::Mul) && list.len() > 1 {
            list.zym_stable_by_cached_key(|&operand| {
                norm::operand_key(operand, &self.shape_keys, &self.temp_keys)
            });
        }
        list
    }

    fn is_const_operand(&self, operand: Operand) -> bool {
        match operand {
            Operand::Expr(id) => self.is_const_expr(id),
            Operand::Temp(_) => false,
        }
    }

    fn is_fusable_mul(&self, operand: Operand) -> bool {
        match operand {
            Operand::Expr(id) => self.fused.contains(&id),
            Operand::Temp(_) => false,
        }
    }

    /// Emits a `Mul` operand explicitly (used when it cannot be an accumulator).
    fn emit_mul_operand(&mut self, id: ExprId) -> Result<u32, JitError> {
        let children = self.arena.children(id).to_vec();
        debug_assert_eq!(children.len(), 2);
        let a = self.ssa_of(children[0])?;
        let b = self.ssa_of(children[1])?;
        self.emit_binary(Opcode::Mul, a, b)
    }

    fn lower_add(&mut self, id: ExprId) -> Result<(), JitError> {
        // Constant-fold a fully constant node.
        if self.try_fold(id)? {
            return Ok(());
        }
        let mut ops = self.operand_list(id);
        if ops.is_empty() {
            let ssa = self.load_const(0.0)?;
            self.ssa.insert(id, ssa);
            return Ok(());
        }
        if ops.len() == 1 {
            let ssa = self.operand_ssa(ops[0])?;
            self.ssa.insert(id, ssa);
            return Ok(());
        }
        if !self.opts.enable_fma {
            let mut acc = self.operand_ssa(ops[0])?;
            for &op in &ops[1..] {
                let v = self.operand_ssa(op)?;
                acc = self.emit_binary(Opcode::Add, acc, v)?;
            }
            self.ssa.insert(id, acc);
            return Ok(());
        }

        // FMA chain: start from a constant operand when present so the first
        // product lands in the accumulator.
        let const_pos = ops.iter().position(|&o| self.is_const_operand(o));
        let mut acc: Option<u32> = None;
        let mut owned = false;
        if let Some(pos) = const_pos {
            if ops.len() >= 2 {
                let cid = match ops[pos] {
                    Operand::Expr(cid) => cid,
                    Operand::Temp(_) => unreachable!(),
                };
                // A fresh `LoadConst` SSA value: the FMA chain mutates it.
                acc = Some(self.load_const_expr(cid)?);
                owned = true;
                ops.remove(pos);
            }
        }
        if acc.is_none() {
            let first = ops.remove(0);
            if self.is_fusable_mul(first) && !ops.is_empty() {
                let mul_id = match first {
                    Operand::Expr(mid) => mid,
                    Operand::Temp(_) => unreachable!(),
                };
                acc = Some(self.emit_mul_operand(mul_id)?);
                self.ssa.insert(mul_id, acc.expect("fresh product"));
                owned = true;
            } else {
                acc = Some(self.operand_ssa(first)?);
                owned = false;
            }
        }
        let mut acc = acc.expect("accumulator");
        for op in ops {
            if owned && self.is_fusable_mul(op) {
                let mul_id = match op {
                    Operand::Expr(mid) => mid,
                    Operand::Temp(_) => unreachable!(),
                };
                let children = self.arena.children(mul_id).to_vec();
                let a = self.ssa_of(children[0])?;
                let b = self.ssa_of(children[1])?;
                acc = self.emit_fma(a, b, acc)?;
                owned = true;
            } else {
                let v = self.operand_ssa(op)?;
                acc = self.emit_binary(Opcode::Add, acc, v)?;
                owned = true;
            }
        }
        self.ssa.insert(id, acc);
        Ok(())
    }

    fn lower_mul(&mut self, id: ExprId) -> Result<(), JitError> {
        if self.try_fold(id)? {
            return Ok(());
        }
        let ops = self.operand_list(id);
        if ops.is_empty() {
            let ssa = self.load_const(1.0)?;
            self.ssa.insert(id, ssa);
            return Ok(());
        }
        // Split off constant factors. Canonicalization leaves at most one
        // coefficient leaf, but compile-time folding can turn further children
        // into constants; those are multiplied in `f64` (never under Fp30,
        // where folding is disabled).
        let mut factors: Vec<Operand> = Vec::with_capacity(ops.len());
        let mut coeff_id: Option<ExprId> = None;
        let mut coeff_value: f64 = 1.0;
        let mut coeff_count = 0usize;
        for op in ops {
            if self.is_const_operand(op) {
                match op {
                    Operand::Expr(cid) => {
                        coeff_value *= self.const_value_of(cid).expect("const operand");
                        coeff_id = Some(cid);
                        coeff_count += 1;
                    }
                    Operand::Temp(_) => unreachable!(),
                }
            } else {
                factors.push(op);
            }
        }
        // Use the exact residue when there is a single symbolic constant.
        let load_coeff = |this: &mut Self| -> Result<u32, JitError> {
            match (coeff_count, coeff_id) {
                (1, Some(cid)) => this.load_const_expr(cid),
                _ => this.load_const(coeff_value),
            }
        };
        if factors.is_empty() {
            let ssa = if coeff_count == 0 {
                self.load_const(1.0)?
            } else {
                load_coeff(self)?
            };
            self.ssa.insert(id, ssa);
            return Ok(());
        }
        if factors.len() == 1 {
            let f = self.operand_ssa(factors[0])?;
            let ssa = if coeff_count == 0 || coeff_value == 1.0 {
                f
            } else if coeff_value == -1.0 {
                self.emit_unary(Opcode::Neg, f)?
            } else {
                let cv = load_coeff(self)?;
                self.emit_binary(Opcode::Mul, cv, f)?
            };
            self.ssa.insert(id, ssa);
            return Ok(());
        }
        let mut acc = if coeff_count == 0 || coeff_value == 1.0 {
            self.operand_ssa(factors.remove(0))?
        } else {
            let cv = load_coeff(self)?;
            let v = self.operand_ssa(factors.remove(0))?;
            self.emit_binary(Opcode::Mul, cv, v)?
        };
        for op in factors {
            let v = self.operand_ssa(op)?;
            acc = self.emit_binary(Opcode::Mul, acc, v)?;
        }
        self.ssa.insert(id, acc);
        Ok(())
    }

    fn lower_pow(&mut self, id: ExprId) -> Result<(), JitError> {
        if self.try_fold(id)? {
            return Ok(());
        }
        let children = self.arena.children(id).to_vec();
        if children.len() != 2 {
            return Err(JitError::UnsupportedArity {
                op: "pow",
                arity: children.len(),
            });
        }
        if let Some(plan) = self.stable.get(&id).cloned() {
            return self.lower_stable(id, plan);
        }
        let base = children[0];
        let exp = children[1];
        let exp_coeff = self.arena.coeff_of(exp).filter(|_| self.is_const_expr(exp));
        if let Some(c) = exp_coeff {
            if let Some(k) = c.to_i64(self.arena.big_of_coeff(c)) {
                if k == 0 {
                    let ssa = self.load_const(1.0)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if k == 1 {
                    let ssa = self.ssa_of(base)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if k == -1 {
                    let b = self.ssa_of(base)?;
                    let ssa = self.emit_unary(Opcode::Recip, b)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if k == 2 {
                    let b = self.ssa_of(base)?;
                    let ssa = self.emit_unary(Opcode::Square, b)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if k >= i16::MIN as i64 && k <= i16::MAX as i64 {
                    let b = self.ssa_of(base)?;
                    let ssa = self.emit_powi(b, k as i16)?;
                    self.ssa.insert(id, ssa);
                    return Ok(());
                }
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::UnsupportedOp {
                        op: "powi exponent out of i16 range",
                    });
                }
                let b = self.ssa_of(base)?;
                let e = self.load_const(k as f64)?;
                let ssa = self.emit_binary(Opcode::Powf, b, e)?;
                self.ssa.insert(id, ssa);
                return Ok(());
            }
            // Half-integer exponents lower to one hardware `vsqrtpd` (plus a
            // reciprocal / product) instead of the general `powf` path.
            let value = coeff_to_f64(self.arena, c);
            if value == 0.5 || value == -0.5 || value == 1.5 || value == -1.5 {
                if self.opts.fp30_prime.is_some() {
                    return Err(JitError::UnsupportedOp {
                        op: "fractional exponent under Fp30",
                    });
                }
                let b = self.ssa_of(base)?;
                let root = self.emit_unary(Opcode::Sqrt, b)?;
                // `pow(-0.0, 0.5)` is `+0.0` while `sqrt(-0.0)` is `-0.0`;
                // adding `+0.0` fixes the signed zero without changing any
                // other value (and preserves infinities/NaN).
                let zero = self.load_const(0.0)?;
                let ssa = if value == 0.5 {
                    self.emit_binary(Opcode::Add, root, zero)?
                } else if value == -0.5 {
                    let r = self.emit_binary(Opcode::Add, root, zero)?;
                    self.emit_unary(Opcode::Recip, r)?
                } else {
                    let body = self.emit_binary(Opcode::Mul, b, root)?;
                    if value == 1.5 {
                        body
                    } else {
                        self.emit_unary(Opcode::Recip, body)?
                    }
                };
                self.ssa.insert(id, ssa);
                return Ok(());
            }
        }
        if self.opts.fp30_prime.is_some() {
            return Err(JitError::UnsupportedOp {
                op: "non-integer exponent under Fp30",
            });
        }
        let b = self.ssa_of(base)?;
        let e = self.ssa_of(exp)?;
        let ssa = self.emit_binary(Opcode::Powf, b, e)?;
        self.ssa.insert(id, ssa);
        Ok(())
    }

    fn lower_fun(&mut self, id: ExprId) -> Result<(), JitError> {
        if self.try_fold(id)? {
            return Ok(());
        }
        if let Some(plan) = self.stable.get(&id).cloned() {
            return self.lower_stable(id, plan);
        }
        let kind = self
            .arena
            .fun_kind(id)
            .ok_or(JitError::UnsupportedCustomFunction)?;
        if self.opts.fp30_prime.is_some() {
            self.supports_fp30 = false;
            return Err(JitError::UnsupportedOp {
                op: "transcendental function under Fp30",
            });
        }
        let children = self.arena.children(id).to_vec();
        if children.len() != 1 {
            return Err(JitError::UnsupportedArity {
                op: kind.name(),
                arity: children.len(),
            });
        }
        let a = self.ssa_of(children[0])?;
        let ssa = self.emit_unary(Opcode::from_fun(kind), a)?;
        self.ssa.insert(id, ssa);
        Ok(())
    }

    /// Attempts compile-time evaluation of an all-constant node.
    fn try_fold(&mut self, id: ExprId) -> Result<bool, JitError> {
        if self.opts.fp30_prime.is_some() {
            return Ok(false);
        }
        let children = self.arena.children(id);
        if children.is_empty() {
            return Ok(false);
        }
        let mut values: smallvec::SmallVec<[f64; 4]> = smallvec::SmallVec::new();
        for &c in children {
            match self.const_value_of(c) {
                Some(v) => values.push(v),
                None => return Ok(false),
            }
        }
        let value = match self.arena.op(id) {
            Op::Add => {
                if values.is_empty() {
                    0.0
                } else {
                    values.iter().copied().sum()
                }
            }
            Op::Mul => values.iter().copied().product(),
            Op::Pow => {
                if values.len() != 2 {
                    return Ok(false);
                }
                let b = values[0];
                let e = values[1];
                match self.arena.coeff_of(children[1]) {
                    Some(c) => match c.to_i64(self.arena.big_of_coeff(c)) {
                        Some(k) if k >= i32::MIN as i64 && k <= i32::MAX as i64 => {
                            powi_f64(b, k as i32)
                        }
                        _ => b.powf(e),
                    },
                    None => b.powf(e),
                }
            }
            Op::Fun => {
                if values.len() != 1 {
                    return Ok(false);
                }
                let x = values[0];
                match self.arena.fun_kind(id) {
                    Some(kind) => eval_unary_f64(Opcode::from_fun(kind), x),
                    None => return Err(JitError::UnsupportedCustomFunction),
                }
            }
            _ => return Ok(false),
        };
        if !value.is_finite() {
            return Ok(false);
        }
        let ssa = self.load_const(value)?;
        self.ssa.insert(id, ssa);
        self.folded.insert(id, value);
        Ok(true)
    }

    // ------------------------------------------------------------------
    // Liveness and slot assignment
    // ------------------------------------------------------------------

    fn finish(self, output_ssa: Vec<u32>) -> Result<FlatProgram, JitError> {
        let n = self.nodes.len();
        let mut last_use = vec![0usize; n];
        for (i, &node) in self.nodes.iter().enumerate() {
            node.for_each_source(|s| {
                let s = s as usize;
                if s < n && last_use[s] < i {
                    last_use[s] = i;
                }
            });
        }
        // Liveness invariant for multi-output programs: every output slot is
        // pinned through the end of the program, so the instruction stream
        // that computes output `j` can never overwrite the slot that still
        // holds output `i` (`i < j`). Without this pin a linear scan would
        // reuse a finished output's slot for a later temporary.
        for &out in &output_ssa {
            last_use[out as usize] = n;
        }

        let mut slot_of = vec![0u16; n];
        let mut free: Vec<u16> = Vec::new();
        let mut free_flag: Vec<bool> = Vec::new();
        let mut next_slot: u32 = 0;
        let reuse = self.opts.enable_slot_reuse;

        for i in 0..n {
            let node = self.nodes[i];
            if reuse {
                node.for_each_source(|s| {
                    let s = s as usize;
                    if last_use[s] == i {
                        // An instruction may read the same value twice
                        // (`fma(x, y, x)`); release its slot only once.
                        let slot = slot_of[s] as usize;
                        if slot >= free_flag.len() {
                            free_flag.resize(slot + 1, false);
                        }
                        if !free_flag[slot] {
                            free_flag[slot] = true;
                            free.push(slot as u16);
                        }
                    }
                });
            }
            let dst_slot = match node {
                SsaNode::Fma { acc, .. } => {
                    let acc_slot = slot_of[acc as usize];
                    // The accumulator's only consumer is this instruction, so
                    // the in-place update is safe.
                    if last_use[acc as usize] != i {
                        return Err(JitError::Internal("fused accumulator is still live"));
                    }
                    // Remove it from the free list so no other value steals it.
                    if let Some(pos) = free.iter().position(|&s| s == acc_slot) {
                        free.swap_remove(pos);
                        free_flag[acc_slot as usize] = false;
                    }
                    acc_slot
                }
                _ => {
                    if reuse {
                        match free.pop() {
                            Some(s) => {
                                free_flag[s as usize] = false;
                                s
                            }
                            None => {
                                let s = next_slot;
                                next_slot += 1;
                                if next_slot > u16::MAX as u32 {
                                    return Err(JitError::TooLarge {
                                        what: "physical slots",
                                        count: next_slot as usize,
                                    });
                                }
                                s as u16
                            }
                        }
                    } else {
                        let s = next_slot;
                        next_slot += 1;
                        if next_slot > u16::MAX as u32 {
                            return Err(JitError::TooLarge {
                                what: "physical slots",
                                count: next_slot as usize,
                            });
                        }
                        s as u16
                    }
                }
            };
            slot_of[i] = dst_slot;
        }

        let num_slots = next_slot as u16;
        // Red line: slot reuse can never need more physical slots than there
        // are SSA values (in-place FMA only shrinks the count further).
        debug_assert!(
            num_slots as usize <= n,
            "slot reuse produced more slots than SSA values"
        );
        let mut instrs = Vec::with_capacity(n);
        for (i, &node) in self.nodes.iter().enumerate() {
            let dst = slot_of[i];
            let instr = match node {
                SsaNode::LoadInput { input } => Instr8::new(Opcode::LoadInput, dst, input, 0),
                SsaNode::LoadParam { param } => Instr8::new(Opcode::LoadParam, dst, param, 0),
                SsaNode::LoadConst { cidx } => Instr8::new(Opcode::LoadConst, dst, cidx, 0),
                SsaNode::LoadComplexConst { cidx } => {
                    Instr8::new(Opcode::LoadComplexConst, dst, cidx, 0)
                }
                SsaNode::Unary { op, a } => Instr8::new(op, dst, slot_of[a as usize], 0),
                SsaNode::Binary { op, a, b } => {
                    Instr8::new(op, dst, slot_of[a as usize], slot_of[b as usize])
                }
                SsaNode::Powi { base, exp } => {
                    Instr8::new(Opcode::Powi, dst, slot_of[base as usize], exp as u16)
                }
                SsaNode::Fma { a, b, acc } => {
                    debug_assert_eq!(slot_of[acc as usize], dst);
                    Instr8::new(
                        Opcode::FmaAcc,
                        dst,
                        slot_of[a as usize],
                        slot_of[b as usize],
                    )
                }
            };
            instrs.push(instr);
        }

        let output_slots = output_ssa
            .iter()
            .map(|&s| slot_of[s as usize])
            .collect::<Vec<_>>();
        // One slot per distinct output value, and one output value per slot:
        // the end-of-program pin above makes an alias impossible.
        debug_assert!({
            let mut slot_by_ssa: HashMap<u32, u16> = HashMap::new();
            let mut ssa_by_slot: HashMap<u16, u32> = HashMap::new();
            let mut ok = true;
            for (&ssa, &slot) in output_ssa.iter().zip(&output_slots) {
                ok &= *slot_by_ssa.entry(ssa).or_insert(slot) == slot;
                ok &= *ssa_by_slot.entry(slot).or_insert(ssa) == ssa;
            }
            ok
        });

        Ok(FlatProgram {
            node_count: instrs.len(),
            instrs,
            consts: self.consts,
            complex_consts: self.complex_consts,
            n_inputs: self.input_index.len(),
            n_params: self.param_index.len(),
            output_slots,
            num_slots,
            supports_fp30: self.supports_fp30,
            fp30_consts: self.fp30_consts,
            output_ssa,
            native: std::sync::Arc::new(NativeCache::default()),
        })
    }
}

/// `x^k` for a signed 32-bit exponent with exact `f64` multiplications.
pub(crate) fn powi_f64(mut base: f64, k: i32) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let neg = k < 0;
    let mut e = k.unsigned_abs();
    let mut acc = 1.0;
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

/// Scalar `f64` implementation of every unary IR opcode.
pub(crate) fn eval_unary_f64(op: Opcode, x: f64) -> f64 {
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
        // Binary/load opcodes are not valid unary operations.
        _ => f64::NAN,
    }
}

use zym_core::sort::ZymSort;
