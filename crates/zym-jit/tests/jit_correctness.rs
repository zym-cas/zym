//! flat SSA IR, CSE/CPE, slot reuse, SIMD tiers,
//! WGSL emission (naga-validated), exact Fp30 evaluation and MNA Bode sweeps.

use std::collections::HashSet;

use zym_core::coeff::fp30::FourierPrime;
use zym_core::primes::pow_mod_u64;
use zym_core::{Arena, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind};
use zym_jit::*;

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64) / (u32::MAX as f64)
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

fn sym(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(RegionKind::Base, v)
}

fn add(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    arena.add(RegionKind::Base, &[a, b])
}

fn add3(arena: &Arena, a: ExprId, b: ExprId, c: ExprId) -> ExprId {
    arena.add(RegionKind::Base, &[a, b, c])
}

fn mul(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    arena.mul(RegionKind::Base, &[a, b])
}

fn mul3(arena: &Arena, a: ExprId, b: ExprId, c: ExprId) -> ExprId {
    arena.mul(RegionKind::Base, &[a, b, c])
}

fn fun(arena: &Arena, k: FunKind, x: ExprId) -> ExprId {
    arena.fun(RegionKind::Base, k, &[x])
}

fn powi(arena: &Arena, b: ExprId, k: i64) -> ExprId {
    let e = int(arena, k);
    arena.pow(RegionKind::Base, b, e)
}

fn assert_close(a: f64, b: f64, rel: f64, what: &str) {
    if a == b {
        return;
    }
    assert!(
        !a.is_nan() && !b.is_nan(),
        "{what}: NaN result ({a} vs {b})"
    );
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!(
        (a - b).abs() <= rel * scale,
        "{what}: {a} vs {b} (rel err {})",
        (a - b).abs() / scale
    );
}

fn unique_composites(arena: &Arena, roots: &[ExprId], inputs: &[ExprId]) -> usize {
    let mut seen: HashSet<ExprId> = HashSet::new();
    let mut stack: Vec<ExprId> = roots.to_vec();
    let mut count = 0;
    let input_set: HashSet<ExprId> = inputs.iter().copied().collect();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if input_set.contains(&id) {
            continue;
        }
        let children = arena.children(id);
        if !children.is_empty() {
            count += 1;
            stack.extend_from_slice(children);
        }
    }
    count
}

/// Independent recursive `f64` reference over the arena DAG.
fn eval_dag(arena: &Arena, id: ExprId, env: &[(ExprId, f64)]) -> f64 {
    if let Some(&(_, v)) = env.iter().find(|(e, _)| *e == id) {
        return v;
    }
    match arena.op(id) {
        Op::Zero => 0.0,
        Op::Int | Op::Rat => coeff_to_f64(arena, arena.coeff_of(id).unwrap()),
        Op::Sym => panic!("unbound symbol"),
        Op::Add => arena
            .children(id)
            .iter()
            .map(|&c| eval_dag(arena, c, env))
            .sum(),
        Op::Mul => arena
            .children(id)
            .iter()
            .map(|&c| eval_dag(arena, c, env))
            .product(),
        Op::Pow => {
            let ch = arena.children(id);
            eval_dag(arena, ch[0], env).powf(eval_dag(arena, ch[1], env))
        }
        Op::Fun => {
            let x = eval_dag(arena, arena.children(id)[0], env);
            match arena.fun_kind(id).unwrap() {
                FunKind::Sin => x.sin(),
                FunKind::Cos => x.cos(),
                FunKind::Tan => x.tan(),
                FunKind::Cot => x.cos() / x.sin(),
                FunKind::Sec => 1.0 / x.cos(),
                FunKind::Csc => 1.0 / x.sin(),
                FunKind::Exp => x.exp(),
                FunKind::Log => x.ln(),
                FunKind::Sqrt => x.sqrt(),
                FunKind::Abs => x.abs(),
                FunKind::Sinh => x.sinh(),
                FunKind::Cosh => x.cosh(),
                FunKind::Tanh => x.tanh(),
                FunKind::Asin => x.asin(),
                FunKind::Atan => x.atan(),
            }
        }
        Op::Ext => {
            let ext = arena.ext_of(id).expect("extension record");
            match ext.kind {
                ExtKind::Const => ConstId::from_u16(ext.sub).unwrap().to_f64(),
                ExtKind::Float => f64::from_bits(ext.aux_u64()),
                _ => panic!("non-numeric extension node"),
            }
        }
    }
}

// ----------------------------------------------------------------------
// 1. Static layout
// ----------------------------------------------------------------------

#[test]
fn instr8_is_exactly_eight_bytes() {
    assert_eq!(std::mem::size_of::<Instr8>(), 8);
    assert_eq!(std::mem::align_of::<Instr8>(), 2);
    let ins = Instr8::new(Opcode::FmaAcc, 3, 1, 2);
    assert_eq!(
        *ins.as_bytes(),
        [Opcode::FmaAcc as u8, 0, 3, 0, 1, 0, 2, 0],
        "repr(C) byte layout"
    );
    assert_eq!(ins.op_kind(), Some(Opcode::FmaAcc));
    let p = Instr8::new(Opcode::Powi, 0, 0, (-3i16) as u16);
    assert_eq!(p.exponent(), -3);
    let pod: &[Instr8] = bytemuck::cast_slice(&[0u8; 16]);
    assert_eq!(pod.len(), 2, "Instr8 is Pod");
}

// ----------------------------------------------------------------------
// 2. CSE and liveness slot reuse
// ----------------------------------------------------------------------

#[test]
fn cse_and_liveness_slot_reuse() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let mut t = fun(&arena, FunKind::Sin, x);
    for _ in 0..40 {
        t = fun(&arena, FunKind::Cos, t);
    }
    let sq = mul(&arena, t, t); // canonicalizes to Pow(t, 2) -> Square
    let s2 = fun(&arena, FunKind::Sin, t);
    let o1 = add(&arena, sq, t);
    let o2 = add(&arena, sq, s2);
    let outputs = [o1, o2];
    let inputs = [x];

    let program = compile(&arena, &inputs, &outputs, CompileConfig::default()).unwrap();
    let expected = unique_composites(&arena, &outputs, &inputs) + 1; // + LoadInput
    assert_eq!(
        program.instrs.len(),
        expected,
        "one instruction per unique DAG op (global CSE)"
    );
    assert_eq!(
        program.instrs.len(),
        expected,
        "shared subexpressions are emitted exactly once"
    );
    assert!(
        (program.num_slots as usize) < program.ssa_count(),
        "slot reuse must shrink the scratch: {} slots vs {} SSA values",
        program.num_slots,
        program.ssa_count()
    );
    assert!(
        program.num_slots as usize * 4 <= program.ssa_count(),
        "deep shared DAGs should reuse slots aggressively ({} vs {})",
        program.num_slots,
        program.ssa_count()
    );

    let compiled = CompiledProgram::from_program(program);
    for &xv in &[-0.9, -0.2, 0.0, 0.35, 1.1] {
        let mut out = [0.0; 2];
        compiled.eval_point(&[xv], &mut out).unwrap();
        let env = [(x, xv)];
        let r1 = eval_dag(&arena, o1, &env);
        let r2 = eval_dag(&arena, o2, &env);
        assert_close(out[0], r1, 1e-12, "CSE output 0");
        assert_close(out[1], r2, 1e-12, "CSE output 1");
    }
}

// ----------------------------------------------------------------------
// 3. CPE reduction
// ----------------------------------------------------------------------

#[test]
fn cpe_reduces_instruction_count() {
    let arena = Arena::new(4);
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let d = sym(&arena, "d");
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let z = sym(&arena, "z");
    let w = sym(&arena, "w");

    let o = [
        add3(&arena, a, b, c),
        add3(&arena, a, b, d),
        mul3(&arena, x, y, z),
        mul3(&arena, x, y, w),
    ];
    let inputs = [a, b, c, d, x, y, z, w];

    let no_cpe = compile(
        &arena,
        &inputs,
        &o,
        CompileConfig {
            enable_cpe: false,
            ..CompileConfig::default()
        },
    )
    .unwrap();
    let with_cpe = compile(
        &arena,
        &inputs,
        &o,
        CompileConfig {
            enable_cpe: true,
            // This tiny fixture is below the automatic CPE size gate.
            cpe_min_ops: 0,
            ..CompileConfig::default()
        },
    )
    .unwrap();

    assert!(
        with_cpe.instrs.len() < no_cpe.instrs.len(),
        "CPE must strictly reduce instructions ({} vs {})",
        with_cpe.instrs.len(),
        no_cpe.instrs.len()
    );

    let p0 = CompiledProgram::from_program(no_cpe);
    let p1 = CompiledProgram::from_program(with_cpe);
    let values = [0.4, -0.7, 1.1, 0.25, -1.3, 0.8, -0.45, 0.95];
    let mut out0 = [0.0; 4];
    let mut out1 = [0.0; 4];
    p0.eval_point(&values, &mut out0).unwrap();
    p1.eval_point(&values, &mut out1).unwrap();
    for i in 0..4 {
        assert_close(out1[i], out0[i], 1e-13, "CPE output equality");
    }

    let env: Vec<(ExprId, f64)> = inputs.iter().copied().zip(values).collect();
    for (i, &root) in o.iter().enumerate() {
        assert_close(
            out1[i],
            eval_dag(&arena, root, &env),
            1e-13,
            "CPE reference",
        );
    }
}

// ----------------------------------------------------------------------
// 4. Cross-tier equivalence
// ----------------------------------------------------------------------

const ALL_FUNS: [FunKind; 15] = [
    FunKind::Sin,
    FunKind::Cos,
    FunKind::Tan,
    FunKind::Cot,
    FunKind::Sec,
    FunKind::Csc,
    FunKind::Exp,
    FunKind::Log,
    FunKind::Sqrt,
    FunKind::Abs,
    FunKind::Sinh,
    FunKind::Cosh,
    FunKind::Tanh,
    FunKind::Asin,
    FunKind::Atan,
];

/// Builds a bounded, domain-safe random expression using every supported op.
///
/// Products and powers take `sin(..)` of one operand so the tree cannot
/// overflow; this keeps the cross-tier comparison meaningful for every random
/// draw instead of skipping non-finite points.
fn random_expr(arena: &Arena, inputs: &[ExprId], depth: usize, rng: &mut Rng) -> ExprId {
    if depth == 0 {
        if rng.pick(5) == 0 {
            int(arena, (rng.pick(7) as i64) - 3)
        } else {
            inputs[rng.pick(inputs.len())]
        }
    } else {
        let a = random_expr(arena, inputs, depth - 1, rng);
        match rng.pick(7) {
            0 => {
                let b = random_expr(arena, inputs, depth - 1, rng);
                add(arena, a, b)
            }
            1 => {
                let b = random_expr(arena, inputs, depth - 1, rng);
                mul(arena, fun(arena, FunKind::Sin, a), b)
            }
            2 => powi(arena, fun(arena, FunKind::Sin, a), 2 + rng.pick(4) as i64),
            3 => {
                // Bounded division: a / (1 + b^2).
                let b = random_expr(arena, inputs, depth - 1, rng);
                let sq = powi(arena, fun(arena, FunKind::Sin, b), 2);
                let den = add(arena, int(arena, 1), sq);
                mul(arena, a, powi(arena, den, -1))
            }
            4 => {
                let kind = ALL_FUNS[rng.pick(ALL_FUNS.len())];
                let safe = match kind {
                    FunKind::Log => add(arena, int(arena, 1), powi(arena, a, 2)),
                    FunKind::Sqrt => add(arena, int(arena, 1), powi(arena, a, 2)),
                    FunKind::Asin => fun(arena, FunKind::Sin, a),
                    FunKind::Exp => fun(arena, FunKind::Sin, a),
                    FunKind::Sinh | FunKind::Cosh => fun(arena, FunKind::Sin, a),
                    FunKind::Cot => add(arena, a, int(arena, 2)),
                    FunKind::Sec => fun(arena, FunKind::Cos, a),
                    FunKind::Csc => fun(arena, FunKind::Cos, a),
                    FunKind::Tan => fun(arena, FunKind::Sin, a),
                    _ => a,
                };
                fun(arena, kind, safe)
            }
            _ => {
                let b = random_expr(arena, inputs, depth - 1, rng);
                add(arena, a, mul(arena, int(arena, -1), b))
            }
        }
    }
}

#[test]
fn cross_tier_equivalence() {
    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..4).map(|i| sym(&arena, &format!("x{i}"))).collect();
    let mut rng = Rng::new(0x5eed);
    let expr = random_expr(&arena, &inputs, 5, &mut rng);
    let program = compile(&arena, &inputs, &[expr], CompileConfig::default()).unwrap();

    // A transcendental-free twin for the exact Fp30 tier.
    let fp = zym_core::coeff::fp30::PRIME_469762049;
    let mod_expr = random_modular_expr(&arena, &inputs, 4, &mut Rng::new(0x4242));
    let mod_program = compile(
        &arena,
        &inputs,
        &[mod_expr],
        CompileConfig::default().with_fp30(fp),
    )
    .unwrap();
    let mut mod_scratch = vec![0u32; mod_program.scratch_len()];
    let mut mod_out = [0u32; 1];

    for &n_pts in &[1usize, 7, 13, 257, 4099] {
        let mut r = Rng::new(0x1234 + n_pts as u64);
        let cols: Vec<Vec<f64>> = (0..inputs.len())
            .map(|_| (0..n_pts).map(|_| 0.2 + 0.7 * r.next_f64()).collect())
            .collect();

        // Tier 0 scalar reference.
        let mut scalar = vec![0.0f64; n_pts];
        let mut scratch = vec![0.0f64; program.scratch_len()];
        let mut point_in = vec![0.0f64; inputs.len()];
        let mut point_out = [0.0f64; 1];
        for p in 0..n_pts {
            for (i, c) in cols.iter().enumerate() {
                point_in[i] = c[p];
            }
            eval_scalar(&program, &point_in, &mut point_out, &mut scratch).unwrap();
            scalar[p] = point_out[0];
        }

        // wide::f64x4
        let mut wide = vec![0.0f64; n_pts];
        {
            let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
            let mut outcols: Vec<&mut [f64]> = vec![wide.as_mut_slice()];
            eval_batch_wide4(&program, &incols, &mut outcols).unwrap();
        }

        // AVX2/FMA 8-lane (falls back to wide on other CPUs)
        let mut lane8 = vec![0.0f64; n_pts];
        {
            let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
            let mut outcols: Vec<&mut [f64]> = vec![lane8.as_mut_slice()];
            eval_batch_8lane(&program, &incols, &mut outcols).unwrap();
        }

        // WGSL F32 semantics (CPU mirror; exact GPU run when a device exists).
        let f32cols: Vec<Vec<f32>> = cols
            .iter()
            .map(|c| c.iter().map(|&v| v as f32).collect())
            .collect();
        let mut f32out = vec![0.0f32; n_pts];
        {
            let incols: Vec<&[f32]> = f32cols.iter().map(|c| c.as_slice()).collect();
            let mut outcols: Vec<&mut [f32]> = vec![f32out.as_mut_slice()];
            eval_batch_f32_reference(&program, &incols, &mut outcols).unwrap();
        }

        for p in 0..n_pts {
            assert_close(wide[p], scalar[p], 1e-12, "wide4 vs scalar");
            assert_close(lane8[p], scalar[p], 1e-12, "avx2 vs scalar");
            assert_close(f32out[p] as f64, scalar[p], 1e-5, "f32 vs scalar");
        }

        // Exact Fp30 tier: bit-identical to the independent modular reference,
        // including n_pts values that are not multiples of 8.
        let p_mod = fp.p as u64;
        let mut mr = Rng::new(0x7777 + n_pts as u64);
        for _ in 0..n_pts {
            let vals: Vec<u32> = (0..inputs.len())
                .map(|_| (mr.next_u32() % fp.p) as u32)
                .collect();
            eval_fp30(&mod_program, &vals, &mut mod_out, &mut mod_scratch, &fp).unwrap();
            let env: Vec<(ExprId, u64)> = inputs
                .iter()
                .copied()
                .zip(vals.iter().map(|&v| v as u64))
                .collect();
            let expect = eval_mod_dag(&arena, mod_expr, &env, &fp, p_mod);
            assert_eq!(mod_out[0] as u64, expect, "fp30 bit-exact at n_pts={n_pts}");
        }
    }
}

// ----------------------------------------------------------------------
// 5. Exact Fp30 evaluation
// ----------------------------------------------------------------------

fn random_modular_expr(arena: &Arena, inputs: &[ExprId], depth: usize, rng: &mut Rng) -> ExprId {
    if depth == 0 {
        if rng.pick(4) == 0 {
            int(arena, rng.pick(9) as i64 - 4)
        } else {
            inputs[rng.pick(inputs.len())]
        }
    } else {
        let a = random_modular_expr(arena, inputs, depth - 1, rng);
        match rng.pick(4) {
            0 => {
                let b = random_modular_expr(arena, inputs, depth - 1, rng);
                add(arena, a, b)
            }
            1 => {
                let b = random_modular_expr(arena, inputs, depth - 1, rng);
                mul(arena, a, b)
            }
            2 => powi(arena, a, 2 + rng.pick(5) as i64),
            _ => {
                let b = random_modular_expr(arena, inputs, depth - 1, rng);
                add(arena, a, mul(arena, int(arena, -1), b))
            }
        }
    }
}

/// Independent exact modular evaluator over the arena DAG (normal residues).
fn eval_mod_dag(
    arena: &Arena,
    id: ExprId,
    env: &[(ExprId, u64)],
    fp: &FourierPrime,
    p: u64,
) -> u64 {
    if let Some(&(_, v)) = env.iter().find(|(e, _)| *e == id) {
        return v;
    }
    match arena.op(id) {
        Op::Zero => 0,
        Op::Int | Op::Rat => coeff_to_fp30(arena, arena.coeff_of(id).unwrap(), fp).unwrap() as u64,
        Op::Sym => panic!("unbound symbol"),
        Op::Add => arena
            .children(id)
            .iter()
            .map(|&c| eval_mod_dag(arena, c, env, fp, p))
            .fold(0u64, |acc, v| (acc + v) % p),
        Op::Mul => arena
            .children(id)
            .iter()
            .map(|&c| eval_mod_dag(arena, c, env, fp, p))
            .fold(1u64, |acc, v| (acc * v) % p),
        Op::Pow => {
            let ch = arena.children(id);
            let base = eval_mod_dag(arena, ch[0], env, fp, p);
            let e = match arena.coeff_of(ch[1]) {
                Some(c) => c.to_i64(arena.big_of_coeff(c)).unwrap(),
                None => panic!("non-constant exponent"),
            };
            if e < 0 {
                let inv = pow_mod_u64(base, p - 2, p);
                pow_mod_u64(inv, e.unsigned_abs(), p)
            } else {
                pow_mod_u64(base, e as u64, p)
            }
        }
        Op::Fun => panic!("function in modular DAG"),
        Op::Ext => panic!("extension node in modular DAG"),
    }
}

#[test]
fn fp30_evaluation_is_bit_exact() {
    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..3).map(|i| sym(&arena, &format!("m{i}"))).collect();
    let fp = zym_core::coeff::fp30::PRIME_469762049;
    let mut rng = Rng::new(0xf00d);
    let expr = random_modular_expr(&arena, &inputs, 5, &mut rng);
    let opts = CompileConfig::default().with_fp30(fp);
    let program = compile(&arena, &inputs, &[expr], opts).unwrap();
    assert!(program.supports_fp30);
    assert_eq!(program.fp30_consts.len(), program.consts.len());

    let n_pts = 257usize;
    let p = fp.p as u64;
    let mut r = Rng::new(0xbeef);
    let mut scratch = vec![0u32; program.scratch_len()];
    for _ in 0..n_pts {
        let vals: Vec<u32> = (0..inputs.len())
            .map(|_| (r.next_u32() % fp.p) as u32)
            .collect();
        let mut out = [0u32; 1];
        eval_fp30(&program, &vals, &mut out, &mut scratch, &fp).unwrap();
        let env: Vec<(ExprId, u64)> = inputs
            .iter()
            .copied()
            .zip(vals.iter().map(|&v| v as u64))
            .collect();
        let expect = eval_mod_dag(&arena, expr, &env, &fp, p);
        assert_eq!(out[0] as u64, expect, "Montgomery evaluator must be exact");
    }
}

#[test]
fn fp30_recip_and_negative_powers() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let fp = zym_core::coeff::fp30::PRIME_754974721;
    // 1/(1 + x^2) + 3/x^3 - 2
    let den = add(&arena, int(&arena, 1), powi(&arena, x, 2));
    let recip = powi(&arena, den, -1);
    let neg_pow = mul(&arena, int(&arena, 3), powi(&arena, x, -3));
    let expr = add(&arena, recip, add(&arena, neg_pow, int(&arena, -2)));
    let program = compile(
        &arena,
        &[x],
        &[expr],
        CompileConfig::default().with_fp30(fp),
    )
    .unwrap();
    let mut scratch = vec![0u32; program.scratch_len()];
    for xv in [1u64, 2, 3, 5, 17, 100, 1000, 12345] {
        let mut out = [0u32; 1];
        eval_fp30(&program, &[xv as u32], &mut out, &mut scratch, &fp).unwrap();
        let env = [(x, xv)];
        let expect = eval_mod_dag(&arena, expr, &env, &fp, fp.p as u64);
        assert_eq!(out[0] as u64, expect, "recip/negative power at x={xv}");
    }
}

// ----------------------------------------------------------------------
// 6. WGSL emission and naga validation
// ----------------------------------------------------------------------

fn validate_wgsl(src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed: {e:?}\n---\n{src}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed: {e:?}\n---\n{src}"));
}

#[test]
fn wgsl_profiles_validate_with_naga() {
    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..3).map(|i| sym(&arena, &format!("w{i}"))).collect();
    let mut rng = Rng::new(0xabcd);
    let expr = random_expr(&arena, &inputs, 4, &mut rng);
    let program = compile(&arena, &inputs, &[expr], CompileConfig::default()).unwrap();

    let f32_src = emit_wgsl(&program, WgslProfile::F32).unwrap();
    assert!(f32_src.contains("@workgroup_size(256)"));
    assert!(f32_src.contains("array<f32>"));
    assert!(f32_src.contains("inputs["));
    validate_wgsl(&f32_src);

    let f64_src = emit_wgsl(&program, WgslProfile::F64).unwrap();
    assert!(f64_src.contains("array<f64>"));
    assert!(f64_src.contains("lf"));
    validate_wgsl(&f64_src);

    // Fp30 needs a modular program.
    let fp = zym_core::coeff::fp30::PRIME_998244353;
    let mod_expr = random_modular_expr(&arena, &inputs, 4, &mut rng);
    let mod_program = compile(
        &arena,
        &inputs,
        &[mod_expr],
        CompileConfig::default().with_fp30(fp),
    )
    .unwrap();
    let fp_src = emit_wgsl(&mod_program, WgslProfile::Fp30(fp)).unwrap();
    assert!(fp_src.starts_with("// 30-bit Fourier-prime arithmetic"));
    assert!(fp_src.contains("fourier_reduction"));
    assert!(fp_src.contains("add_mod"));
    assert!(fp_src.contains("inv_frep"));
    validate_wgsl(&fp_src);

    // Transcendental programs must be rejected for Fp30.
    assert!(emit_wgsl(&program, WgslProfile::Fp30(fp)).is_err());
}

#[cfg(feature = "gpu")]
#[test]
fn fp30_shader_prefix_matches_zym_gpu() {
    assert_eq!(
        zym_jit::FP30_ARITH_WGSL,
        zym_gpu::FP30_ARITH_WGSL,
        "vendored FP30 arithmetic must stay byte-identical to zym-gpu"
    );
}

// ----------------------------------------------------------------------
// 7. MNA transfer function Bode sweep
// ----------------------------------------------------------------------

#[cfg(feature = "linalg")]
fn rc_ladder(n: usize) -> zym_linalg::MnaSystem {
    use zym_linalg::SPoly;
    let big = zym_core::BigArena::new();
    let mut entries = Vec::new();
    for i in 0..n {
        let mut diag = SPoly::s();
        diag = diag.add(&SPoly::constant(1), &big);
        if i > 0 {
            diag = diag.add(&SPoly::constant(1), &big);
        }
        entries.push((i, i, diag));
        if i + 1 < n {
            entries.push((i, i + 1, SPoly::constant(-1)));
            entries.push((i + 1, i, SPoly::constant(-1)));
        }
    }
    let mut j = vec![SPoly::zero(); n];
    j[0] = SPoly::constant(1);
    zym_linalg::MnaSystem::from_entries(n, entries, j, &big)
}

#[cfg(feature = "linalg")]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[cfg(feature = "linalg")]
fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    [
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    ]
}

#[cfg(feature = "linalg")]
fn eval_mpoly_complex(p: &zym_poly::mpoly::MPoly, z: [f64; 2], arena: &Arena) -> [f64; 2] {
    let mut acc = [0.0, 0.0];
    for i in 0..p.len() {
        let exps = p.ctx.unpack_vec(p.exps_of(i));
        let c = coeff_to_f64(arena, p.coeff_of(i));
        let mut zp = [1.0, 0.0];
        for _ in 0..exps[0] {
            zp = cmul(zp, z);
        }
        acc[0] += c * zp[0];
        acc[1] += c * zp[1];
    }
    acc
}

#[cfg(feature = "linalg")]
#[test]
fn mna_rc_ladder_bode_sweep() {
    use zym_linalg::solve_transfer_function;

    let arena = Arena::new(64);
    let sys = rc_ladder(10);
    let tf = solve_transfer_function(&sys, 9, &arena).expect("10-stage RC ladder");
    let compiled = compile_mna_transfer(&tf, &arena, CompileConfig::default()).unwrap();

    // Horner's scheme: d arithmetic steps per polynomial. A monic leading
    // coefficient folds `1 * s -> s`, so that single step becomes a plain
    // `Add` (one instruction) instead of a constant load plus `FmaAcc`.
    let fma_count = compiled
        .program
        .instrs
        .iter()
        .filter(|i| i.op_kind() == Some(Opcode::FmaAcc))
        .count() as u64;
    let add_count = compiled
        .program
        .instrs
        .iter()
        .filter(|i| i.op_kind() == Some(Opcode::Add))
        .count() as u64;
    let degrees = compiled.num_degree + compiled.den_degree;
    assert_eq!(
        fma_count + add_count,
        degrees,
        "Horner uses exactly one arithmetic instruction per degree step"
    );
    assert!(
        fma_count + 1 >= degrees,
        "all but at most one Horner step fuse into FmaAcc (got {fma_count} of {degrees})"
    );

    // DC: H(0) = 1 + 0j.
    let dc = compiled.eval_complex([0.0, 0.0]).unwrap();
    assert_close(dc[0], 1.0, 1e-12, "DC gain real");
    assert_close(dc[1], 0.0, 1e-12, "DC gain imag");

    let freqs = [0.0, 1.0, 10.0, 100.0, 1.0e3, 1.0e4, 1.0e5, 1.0e6];
    for &f in &freqs {
        let z = [0.0, std::f64::consts::TAU * f];
        let got = compiled.eval_complex(z).unwrap();
        let num = eval_mpoly_complex(&tf.num, z, &arena);
        let den = eval_mpoly_complex(&tf.den, z, &arena);
        let want = cdiv(num, den);
        assert_close(got[0], want[0], 1e-9, "H.re");
        assert_close(got[1], want[1], 1e-9, "H.im");
    }

    // One-call Bode sweep.
    let sweep = eval_bode_sweep(&tf, &arena, &freqs).unwrap();
    assert_eq!(sweep.len(), freqs.len());
    for (i, &f) in freqs.iter().enumerate() {
        let direct = compiled
            .eval_complex([0.0, std::f64::consts::TAU * f])
            .unwrap();
        assert_close(sweep[i][0], direct[0], 1e-12, "sweep re");
        assert_close(sweep[i][1], direct[1], 1e-12, "sweep im");
    }
}

#[test]
fn horner_uses_one_fma_per_degree() {
    use zym_poly::ctx::{MPolyCtx, Ordering};
    use zym_poly::mpoly::MPoly;

    let arena = Arena::new(8);
    let ctx = MPolyCtx::new(1, Ordering::DegRevLex);
    // num = 5s^3 + 7s^2 + 3s + 2, den = 11s^2 + 13s + 17 (non-monic).
    let mut num = MPoly::new(ctx.clone());
    for (deg, c) in [(3u64, 5i64), (2, 7), (1, 3), (0, 2)] {
        num.push_term(&ctx.pack(&[deg]), zym_core::Coeff8::from_small_int_const(c));
    }
    num.normalize(&arena);
    let mut den = MPoly::new(ctx.clone());
    for (deg, c) in [(2u64, 11i64), (1, 13), (0, 17)] {
        den.push_term(&ctx.pack(&[deg]), zym_core::Coeff8::from_small_int_const(c));
    }
    den.normalize(&arena);

    let compiled = compile_rational_poly(&num, &den, &arena, CompileConfig::default()).unwrap();
    let fma = compiled
        .program
        .instrs
        .iter()
        .filter(|i| i.op_kind() == Some(Opcode::FmaAcc))
        .count() as u64;
    assert_eq!(
        fma,
        3 + 2,
        "degree-d chains use exactly d FmaAcc instructions"
    );
    assert_eq!(compiled.num_degree, 3);
    assert_eq!(compiled.den_degree, 2);

    for &s in &[-2.0f64, -0.5, 0.0, 0.25, 1.75] {
        let got = compiled.eval_real(s).unwrap();
        let want =
            (5.0 * s.powi(3) + 7.0 * s.powi(2) + 3.0 * s + 2.0) / (11.0 * s * s + 13.0 * s + 17.0);
        assert_close(got, want, 1e-13, "Horner rational evaluation");
    }
}

// ----------------------------------------------------------------------
// 8. Facade, complex evaluator, and CPU/GPU tier selection
// ----------------------------------------------------------------------
#[test]
fn complex_evaluator_matches_real_for_real_inputs() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let expr = add(
        &arena,
        powi(&arena, fun(&arena, FunKind::Sin, x), 3),
        add(&arena, int(&arena, 2), x),
    );
    let program = compile(&arena, &[x], &[expr], CompileConfig::default()).unwrap();
    let mut rs = vec![0.0f64; program.scratch_len()];
    let mut cs = vec![[0.0f64; 2]; program.scratch_len()];
    let mut rout = [0.0f64; 1];
    let mut cout = [[0.0f64; 2]; 1];
    for &v in &[-1.2, -0.1, 0.0, 0.6, 1.9] {
        eval_scalar(&program, &[v], &mut rout, &mut rs).unwrap();
        eval_complex(&program, &[[v, 0.0]], &mut cout, &mut cs).unwrap();
        assert_close(cout[0][0], rout[0], 1e-13, "complex real part");
        assert_close(cout[0][1], 0.0, 1e-13, "complex imag part");
    }
}

#[test]
fn compiled_expr_tier_selection_and_batch() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let small = add(&arena, powi(&arena, x, 2), int(&arena, 1));
    let compiled =
        CompiledProgram::compile(&arena, &[x], &[small], CompileConfig::default()).unwrap();
    assert_eq!(compiled.tier_for(1), 0);
    assert_eq!(compiled.tier_for(16), 0);
    assert_eq!(compiled.tier_for(17), 1);

    // Tiny batch via the facade (Tier 0) vs direct scalar.
    let xs: Vec<f64> = (0..13).map(|i| i as f64 * 0.1 - 0.5).collect();
    let mut out = vec![0.0f64; xs.len()];
    {
        let incols: Vec<&[f64]> = vec![xs.as_slice()];
        let mut outcols: Vec<&mut [f64]> = vec![out.as_mut_slice()];
        compiled.eval_batch(&incols, &mut outcols).unwrap();
    }
    for (i, &v) in xs.iter().enumerate() {
        assert_close(out[i], v * v + 1.0, 1e-14, "facade tier 0");
    }

    // Large batch via the facade (Tier 1/Rayon).
    let n = 8193usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) * 1e-4 - 0.4).collect();
    let mut out = vec![0.0f64; n];
    {
        let incols: Vec<&[f64]> = vec![xs.as_slice()];
        let mut outcols: Vec<&mut [f64]> = vec![out.as_mut_slice()];
        compiled.eval_batch(&incols, &mut outcols).unwrap();
    }
    for (i, &v) in xs.iter().enumerate() {
        assert_close(out[i], v * v + 1.0, 1e-13, "facade tier 1");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_tier_matches_cpu_when_hardware_is_present() {
    use zym_gpu::GpuContext;

    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..3).map(|i| sym(&arena, &format!("g{i}"))).collect();
    let mut rng = Rng::new(0x7777);
    let expr = random_expr(&arena, &inputs, 4, &mut rng);
    let program = compile(&arena, &inputs, &[expr], CompileConfig::default()).unwrap();

    let ctx = GpuContext::new();
    if !ctx.is_hardware() {
        eprintln!("no hardware GPU adapter; CPU fallback covered by other tiers");
        return;
    }
    let gpu = CompiledGpuEval::new(&ctx, &program, WgslProfile::F32).unwrap();
    let n = 4096usize;
    let mut r = Rng::new(0x9999);
    let cols: Vec<Vec<f64>> = (0..inputs.len())
        .map(|_| (0..n).map(|_| 0.2 + 0.7 * r.next_f64()).collect())
        .collect();
    let mut cpu = vec![0.0f64; n];
    {
        let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut outcols: Vec<&mut [f64]> = vec![cpu.as_mut_slice()];
        eval_batch_8lane(&program, &incols, &mut outcols).unwrap();
    }
    let mut got = vec![0.0f64; n];
    {
        let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut outcols: Vec<&mut [f64]> = vec![got.as_mut_slice()];
        gpu.eval_f64(&ctx, &incols, &mut outcols).unwrap();
    }
    for i in 0..n {
        assert_close(got[i], cpu[i], 1e-5, "GPU F32 vs CPU");
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_fp30_shader_is_bit_exact_on_hardware() {
    use zym_gpu::GpuContext;

    let ctx = GpuContext::new();
    if !ctx.is_hardware() {
        eprintln!("no hardware GPU adapter; Fp30 exactness covered by the CPU test");
        return;
    }

    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..3).map(|i| sym(&arena, &format!("h{i}"))).collect();
    let fp = zym_core::coeff::fp30::PRIME_469762049;
    let mod_expr = random_modular_expr(&arena, &inputs, 4, &mut Rng::new(0x5151));
    // A second output with an exact field division: (h0 + h1 + 3) / 7.
    let div_expr = mul(
        &arena,
        add3(&arena, inputs[0], inputs[1], int(&arena, 3)),
        powi(&arena, int(&arena, 7), -1),
    );
    let program = compile(
        &arena,
        &inputs,
        &[mod_expr, div_expr],
        CompileConfig::default().with_fp30(fp),
    )
    .unwrap();

    let gpu = CompiledGpuEval::new(&ctx, &program, WgslProfile::Fp30(fp)).unwrap();
    let n = 4096usize;
    let mut r = Rng::new(0xcafe);
    let mut flat_in = vec![0u32; inputs.len() * n];
    for v in 0..inputs.len() {
        for p in 0..n {
            flat_in[v * n + p] = r.next_u32() % fp.p;
        }
    }
    let mut flat_out = vec![0u32; 2 * n];
    gpu.eval_fp30(&ctx, &flat_in, &mut flat_out, n).unwrap();

    let p = fp.p as u64;
    let mut scratch = vec![0u32; program.scratch_len()];
    let mut point_in = vec![0u32; inputs.len()];
    let mut point_out = [0u32; 2];
    for q in 0..n {
        for v in 0..inputs.len() {
            point_in[v] = flat_in[v * n + q];
        }
        eval_fp30(&program, &point_in, &mut point_out, &mut scratch, &fp).unwrap();
        let env: Vec<(ExprId, u64)> = inputs
            .iter()
            .copied()
            .zip(point_in.iter().map(|&v| v as u64))
            .collect();
        let expect = eval_mod_dag(&arena, mod_expr, &env, &fp, p);
        assert_eq!(
            flat_out[q] as u64, expect,
            "GPU Fp30 must match the exact modular reference at point {q}"
        );
        let expect_div = eval_mod_dag(&arena, div_expr, &env, &fp, p);
        assert_eq!(
            flat_out[n + q] as u64,
            expect_div,
            "GPU Fp30 recip/division must be exact at point {q}"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_f64_shader_matches_cpu_when_supported() {
    use zym_gpu::GpuContext;

    let ctx = GpuContext::new();
    let Some(device) = ctx.device() else {
        return;
    };
    if !ctx.is_hardware() || !device.features().contains(wgpu::Features::SHADER_F64) {
        eprintln!("adapter does not expose SHADER_F64; F64 profile validated via naga only");
        return;
    }
    // Mesa's AMD ACO backend crashes (SIGSEGV) on 64-bit `fsin`/`div` while
    // selecting NIR instructions; the naga/CPU tests above still validate the
    // F64 shader text. Keep the hardware path for drivers that support it.
    if let Some(adapter) = ctx.adapter.as_ref() {
        let name = adapter.name.to_ascii_lowercase();
        if adapter.backend.eq_ignore_ascii_case("vulkan")
            && (name.contains("amd") || name.contains("radeon") || name.contains("gfx"))
        {
            eprintln!(
                "AMD Vulkan/Mesa ACO lacks f64 transcendental support; F64 profile validated via naga only"
            );
            return;
        }
    }

    let arena = Arena::new(4);
    let inputs: Vec<ExprId> = (0..2).map(|i| sym(&arena, &format!("d{i}"))).collect();
    let mut rng = Rng::new(0x3333);
    let expr = random_expr(&arena, &inputs, 4, &mut rng);
    let program = compile(&arena, &inputs, &[expr], CompileConfig::default()).unwrap();
    // Some drivers (dzn/WSL D3D12) advertise SHADER_F64 but fail to allocate
    // the pipeline. The evaluator must report that as a clean error; the naga
    // test above still covers the shader text.
    let gpu = match CompiledGpuEval::new(&ctx, &program, WgslProfile::F64) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("F64 pipeline unavailable on this adapter: {e}");
            return;
        }
    };

    let n = 4096usize;
    let mut r = Rng::new(0x4444);
    let cols: Vec<Vec<f64>> = (0..inputs.len())
        .map(|_| (0..n).map(|_| 0.2 + 0.7 * r.next_f64()).collect())
        .collect();
    let mut cpu = vec![0.0f64; n];
    {
        let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut outcols: Vec<&mut [f64]> = vec![cpu.as_mut_slice()];
        eval_batch_8lane(&program, &incols, &mut outcols).unwrap();
    }
    let mut got = vec![0.0f64; n];
    {
        let incols: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut outcols: Vec<&mut [f64]> = vec![got.as_mut_slice()];
        gpu.eval_f64(&ctx, &incols, &mut outcols).unwrap();
    }
    for i in 0..n {
        assert_close(got[i], cpu[i], 1e-12, "GPU F64 vs CPU");
    }
}

// ----------------------------------------------------------------------
// Vectorized complex SoA batch evaluator
// ----------------------------------------------------------------------

/// Builds a DAG that exercises every complex kernel opcode class: add/sub/mul,
/// FmaAcc, div, Powi, Powf and transcendentals.
fn complex_batch_expr(arena: &Arena, x: ExprId, y: ExprId) -> ExprId {
    let xy = mul(arena, x, y);
    let sinx = fun(arena, FunKind::Sin, x);
    let cosy = fun(arena, FunKind::Cos, mul(arena, y, int(arena, 2)));
    let denom = add(arena, cosy, int(arena, 3));
    let inv_denom = arena.pow(RegionKind::Base, denom, int(arena, -1));
    let frac = mul(arena, sinx, inv_denom);
    let ex = fun(arena, FunKind::Exp, mul(arena, x, int(arena, 1)));
    let ly = fun(
        arena,
        FunKind::Log,
        add(arena, mul(arena, y, y), int(arena, 3)),
    );
    let sq = fun(
        arena,
        FunKind::Sqrt,
        add(arena, mul(arena, x, x), int(arena, 1)),
    );
    let powf = arena.pow(
        RegionKind::Base,
        add(arena, x, int(arena, 2)),
        arena.rat(RegionKind::Base, 3, 2),
    );
    let tanh = fun(arena, FunKind::Tanh, mul(arena, x, y));
    let atan = fun(arena, FunKind::Atan, mul(arena, x, y));
    let acc = add3(arena, xy, frac, mul(arena, ex, ly));
    let acc = add(arena, acc, mul(arena, sq, powf));
    let acc = add(arena, acc, mul3(arena, tanh, atan, powi(arena, x, -2)));
    add(
        arena,
        acc,
        mul(
            arena,
            fun(arena, FunKind::Sinh, x),
            fun(arena, FunKind::Cosh, y),
        ),
    )
}

fn complex_scalar_reference(
    program: &FlatProgram,
    in_re: &[Vec<f64>],
    in_im: &[Vec<f64>],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = in_re[0].len();
    let mut scratch = vec![[0.0f64; 2]; program.scratch_len()];
    let mut out = vec![[0.0f64; 2]; program.output_slots.len()];
    let mut outs_re = vec![vec![0.0f64; n]; program.output_slots.len()];
    let mut outs_im = vec![vec![0.0f64; n]; program.output_slots.len()];
    let mut point_in = vec![[0.0f64; 2]; in_re.len()];
    for p in 0..n {
        for (i, z) in point_in.iter_mut().enumerate() {
            *z = [in_re[i][p], in_im[i][p]];
        }
        eval_complex(program, &point_in, &mut out, &mut scratch).unwrap();
        for (o, z) in out.iter().enumerate() {
            outs_re[o][p] = z[0];
            outs_im[o][p] = z[1];
        }
    }
    (outs_re, outs_im)
}

#[test]
fn complex_batch_soa_matches_scalar_all_lengths() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let f = complex_batch_expr(&arena, x, y);
    let g = add(
        &arena,
        mul(&arena, x, int(&arena, 7)),
        fun(&arena, FunKind::Cos, y),
    );
    let program = compile(&arena, &[x, y], &[f, g], CompileConfig::default()).unwrap();

    for &n in &[1usize, 7, 13, 4099] {
        let mut in_re = vec![Vec::with_capacity(n), Vec::with_capacity(n)];
        let mut in_im = vec![Vec::with_capacity(n), Vec::with_capacity(n)];
        for i in 0..n {
            let t = i as f64 / n as f64;
            in_re[0].push(0.01 + 0.9 * t);
            in_im[0].push(-0.4 + 0.8 * t);
            in_re[1].push(0.05 + 0.6 * t);
            in_im[1].push(0.2 + 1.1 * t);
        }

        let (want_re, want_im) = complex_scalar_reference(&program, &in_re, &in_im);

        let mut got_re = vec![vec![0.0f64; n]; 2];
        let mut got_im = vec![vec![0.0f64; n]; 2];
        {
            let re_cols: Vec<&[f64]> = in_re.iter().map(|c| c.as_slice()).collect();
            let im_cols: Vec<&[f64]> = in_im.iter().map(|c| c.as_slice()).collect();
            let mut out_re: Vec<&mut [f64]> = got_re.iter_mut().map(|c| c.as_mut_slice()).collect();
            let mut out_im: Vec<&mut [f64]> = got_im.iter_mut().map(|c| c.as_mut_slice()).collect();
            program
                .eval_complex_batch_soa(&re_cols, &im_cols, &mut out_re, &mut out_im)
                .unwrap();
        }

        for o in 0..2 {
            for p in 0..n {
                assert_close(got_re[o][p], want_re[o][p], 1e-12, "complex batch re");
                assert_close(got_im[o][p], want_im[o][p], 1e-12, "complex batch im");
            }
        }
    }
}

#[test]
fn complex_batch_soa_validates_shapes() {
    let arena = Arena::new(2);
    let x = sym(&arena, "x");
    let program = compile(
        &arena,
        &[x],
        &[add(&arena, x, int(&arena, 1))],
        CompileConfig::default(),
    )
    .unwrap();
    let re = [1.0, 2.0, 3.0];
    let im = [0.5, 0.5, 0.5];
    let mut out_re = [0.0f64; 3];
    let mut out_im = [0.0f64; 3];

    let mut out_re_cols: Vec<&mut [f64]> = vec![&mut out_re[..]];
    let mut out_im_cols: Vec<&mut [f64]> = vec![&mut out_im[..]];
    assert!(matches!(
        program.eval_complex_batch_soa(&[&re, &re], &[&im], &mut out_re_cols, &mut out_im_cols),
        Err(JitError::InputMismatch {
            expected: 1,
            got: 2
        })
    ));

    // Column length mismatch.
    let short = [1.0f64];
    let mut out_re_cols: Vec<&mut [f64]> = vec![&mut out_re[..]];
    let mut out_im_cols: Vec<&mut [f64]> = vec![&mut out_im[..]];
    assert!(matches!(
        program.eval_complex_batch_soa(&[&re], &[&short], &mut out_re_cols, &mut out_im_cols),
        Err(JitError::ColumnLength { .. })
    ));
    let mut out_re_cols: Vec<&mut [f64]> = vec![&mut out_re[..2]];
    let mut out_im_cols: Vec<&mut [f64]> = vec![&mut out_im[..2]];
    assert!(matches!(
        program.eval_complex_batch_soa(&[&re], &[&im], &mut out_re_cols, &mut out_im_cols),
        Err(JitError::ColumnLength { .. })
    ));
}

#[test]
fn bode_sweep_matches_pointwise_scalar() {
    use zym_linalg::{solve_transfer_function, MnaSystem, SPoly};

    let arena = Arena::new(16);
    let n = 6usize;
    let big = zym_core::BigArena::new();
    let mut entries = Vec::new();
    for i in 0..n {
        let mut diag = SPoly::s();
        diag = diag.add(&SPoly::constant(1), &big);
        if i > 0 {
            diag = diag.add(&SPoly::constant(1), &big);
        }
        entries.push((i, i, diag));
        if i + 1 < n {
            entries.push((i, i + 1, SPoly::constant(-1)));
            entries.push((i + 1, i, SPoly::constant(-1)));
        }
    }
    let mut j = vec![SPoly::zero(); n];
    j[0] = SPoly::constant(1);
    let sys = MnaSystem::from_entries(n, entries, j, &big);
    let tf = solve_transfer_function(&sys, n - 1, &arena).unwrap();

    let freqs: Vec<f64> = (0..123)
        .map(|i| 10f64.powf(-2.0 + 5.0 * i as f64 / 122.0))
        .collect();
    let sweep = eval_bode_sweep(&tf, &arena, &freqs).unwrap();

    let compiled = compile_mna_transfer(&tf, &arena, CompileConfig::default()).unwrap();
    let mut scratch = vec![[0.0f64; 2]; compiled.program.scratch_len()];
    let mut out = [[0.0f64; 2]; 2];
    for (i, &f) in freqs.iter().enumerate() {
        let z = [0.0, std::f64::consts::TAU * f];
        eval_complex(&compiled.program, &[z], &mut out, &mut scratch).unwrap();
        let mag = out[1][0].mul_add(out[1][0], out[1][1] * out[1][1]);
        let want = [
            out[0][0].mul_add(out[1][0], out[0][1] * out[1][1]) / mag,
            out[0][1].mul_add(out[1][0], -(out[0][0] * out[1][1])) / mag,
        ];
        assert_close(sweep[i][0], want[0], 1e-12, "bode sweep re");
        assert_close(sweep[i][1], want[1], 1e-12, "bode sweep im");
    }
}

// ----------------------------------------------------------------------
// Audit batch 3: P1-4 — zero-input constant programmes in batch evaluators.
// ----------------------------------------------------------------------

#[test]
fn zero_input_constant_program_writes_all_batch_outputs() {
    let arena = Arena::new(8);
    let seven = arena.int(RegionKind::Base, 7);
    let prog = CompiledProgram::compile(&arena, &[], &[seven], CompileConfig::default())
        .expect("constant-only compile");

    // Tier 0 (scalar) for <= 16 points.
    let mut scalar = vec![-999.0; 4];
    prog.eval_batch(&[], &mut [scalar.as_mut_slice()])
        .expect("scalar batch");
    assert_eq!(scalar, [7.0; 4]);

    // Tier 1 (SIMD) for larger batches.
    let mut simd = vec![-999.0; 64];
    prog.eval_batch(&[], &mut [simd.as_mut_slice()])
        .expect("simd batch");
    assert_eq!(simd, [7.0; 64]);

    // The F32 WGSL reference evaluator must agree.
    let mut f32_out = vec![-999.0f32; 4];
    eval_batch_f32_reference(prog.program(), &[], &mut [f32_out.as_mut_slice()])
        .expect("f32 reference batch");
    assert_eq!(f32_out, [7.0f32; 4]);

    #[cfg(feature = "gpu")]
    {
        let ctx = zym_gpu::GpuContext::cpu();
        for n in [4usize, 64] {
            let mut out = vec![-999.0; n];
            prog.eval_batch_with_tier(&ctx, None, EvalTier::Cpu, &[], &mut [out.as_mut_slice()])
                .expect("tiered CPU batch");
            assert_eq!(out, vec![7.0; n]);
        }
    }
}

// ----------------------------------------------------------------------
// Audit batch 3: GPU static hardening (WGSL device mode, dispatch grid).
// ----------------------------------------------------------------------

#[test]
fn wgsl_device_mode_uses_constants_buffer_and_validates() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    // 7.25 is unique enough to prove it is not inlined in device mode.
    let c = arena.float(RegionKind::Base, 7.25);
    let expr = arena.add(
        RegionKind::Base,
        &[
            arena.mul(RegionKind::Base, &[c, x]),
            arena.float(RegionKind::Base, 3.5),
        ],
    );
    let program = compile(&arena, &[x], &[expr], CompileConfig::default()).unwrap();

    let plain = emit_wgsl(&program, WgslProfile::F32).unwrap();
    assert!(plain.contains("7.25"), "plain F32 inlines constants");
    assert!(
        !plain.contains("binding(4)"),
        "standalone F32 layout must stay at bindings 0..=2"
    );
    validate_wgsl(&plain);

    let device = emit_wgsl_device(&program, WgslProfile::F32).unwrap();
    assert!(
        device.contains("@group(0) @binding(4) var<storage, read> const_vals: array<f32>;"),
        "device mode must read constants from a buffer:\n{device}"
    );
    assert!(
        device.contains("const_vals["),
        "LoadConst must index the buffer"
    );
    assert!(
        !device.contains("7.25"),
        "device mode must not inline constant literals"
    );
    assert!(
        device.contains("gid.y * (65535u * 256u)"),
        "2-D dispatches must flatten gid.y into the point id"
    );
    validate_wgsl(&device);

    let device64 = emit_wgsl_device(&program, WgslProfile::F64).unwrap();
    assert!(device64.contains("const_vals: array<f64>"));
    validate_wgsl(&device64);
}

#[test]
fn wgsl_fp30_records_zero_divisors_in_status_buffer() {
    use zym_core::coeff::fp30::PRIME_998244353;

    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let one = int(&arena, 1);
    // `x^-1` lowers to Recip; `(x+1)^-2` lowers to a negative Powi.
    let recip = arena.pow(RegionKind::Base, x, int(&arena, -1));
    let powi = arena.pow(
        RegionKind::Base,
        arena.add(RegionKind::Base, &[x, one]),
        int(&arena, -2),
    );
    let program = compile(
        &arena,
        &[x],
        &[recip, powi],
        CompileConfig::default().with_fp30(PRIME_998244353),
    )
    .unwrap();

    let device = emit_wgsl_device(&program, WgslProfile::Fp30(PRIME_998244353)).unwrap();
    assert!(
        device
            .contains("@group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;"),
        "Fp30 device shader needs the status buffer:\n{device}"
    );
    assert!(
        device.contains("atomicStore(&status[0], 1u)"),
        "zero divisors must set the status flag"
    );
    assert!(
        device.contains("if (s0 == 0u)"),
        "Recip must check its operand"
    );
    validate_wgsl(&device);

    let plain = emit_wgsl(&program, WgslProfile::Fp30(PRIME_998244353)).unwrap();
    assert!(plain.contains("binding(4) var<storage, read_write> status"));
    validate_wgsl(&plain);

    // A hand-built programme exercises the `Div` check too (the DAG lowering
    // never emits `Div`, but the opcode is part of the IR).
    let manual = FlatProgram {
        instrs: vec![
            Instr8::new(Opcode::LoadInput, 0, 0, 0),
            Instr8::new(Opcode::LoadConst, 1, 0, 0),
            Instr8::new(Opcode::Div, 2, 0, 1),
        ],
        consts: vec![1.0],
        complex_consts: Vec::new(),
        n_inputs: 1,
        n_params: 0,
        output_slots: vec![2],
        num_slots: 3,
        node_count: 3,
        supports_fp30: true,
        fp30_consts: vec![fp30_one(PRIME_998244353)],
        output_ssa: vec![2],
        native: Default::default(),
    };
    let div_src = emit_wgsl_device(&manual, WgslProfile::Fp30(PRIME_998244353)).unwrap();
    assert!(
        div_src.contains("if (s1 == 0u)"),
        "Div must check its divisor:\n{div_src}"
    );
    validate_wgsl(&div_src);
}

fn fp30_one(fp: zym_core::coeff::fp30::FourierPrime) -> u32 {
    // Montgomery form of 1 is r mod p.
    (fp.r as u64 % fp.p as u64) as u32
}

#[test]
fn dispatch_grid_covers_every_point_within_limits() {
    for n in [1usize, 255, 256, 257, 65_536, 16_776_960, 16_776_961] {
        let (x, y) = dispatch_grid(n).expect("grid");
        assert!(x >= 1 && y >= 1);
        assert!(x <= GPU_MAX_DISPATCH && y <= GPU_MAX_DISPATCH);
        let covered = x as u64 * y as u64 * GPU_WORKGROUP_SIZE;
        assert!(
            covered >= n as u64,
            "grid {x}x{y} covers {covered} < {n} points"
        );
        // No full row beyond the first may be entirely redundant (the shader
        // flattens `gid.y`, so every dispatched workgroup maps to a distinct
        // point range).
        if n > 16_776_960 {
            assert!(y > 1, "2-D dispatch required for {n} points");
        }
    }
    // `65535 * 256` points fit in one axis; one more point spills to y.
    assert_eq!(dispatch_grid(16_776_960), Some((65_535, 1)));
    assert_eq!(dispatch_grid(16_776_961), Some((65_535, 2)));
    // More than 65535 * 65535 workgroups cannot be dispatched.
    assert_eq!(dispatch_grid(usize::MAX), None);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_fp30_zero_divisor_matches_cpu_error() {
    use zym_core::coeff::fp30::PRIME_469762049;
    use zym_gpu::GpuContext;

    let ctx = GpuContext::new();
    if !ctx.is_hardware() {
        eprintln!("no hardware GPU adapter; CPU DivisionByZero covered elsewhere");
        return;
    }

    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let recip = arena.pow(RegionKind::Base, x, int(&arena, -1));
    let powi = arena.pow(RegionKind::Base, x, int(&arena, -2));
    let program = compile(
        &arena,
        &[x],
        &[recip, powi],
        CompileConfig::default().with_fp30(PRIME_469762049),
    )
    .unwrap();
    let gpu = CompiledGpuEval::new(&ctx, &program, WgslProfile::Fp30(PRIME_469762049)).unwrap();

    // n_pts above the GPU crossover so the shader actually runs.
    let n = 4096usize;
    let flat_in = vec![0u32; n];
    let mut flat_out = vec![0u32; 2 * n];
    let err = gpu
        .eval_fp30(&ctx, &flat_in, &mut flat_out, n)
        .expect_err("zero divisor must be reported");
    assert!(
        matches!(err, JitError::DivisionByZero),
        "expected DivisionByZero, got {err:?}"
    );
}
