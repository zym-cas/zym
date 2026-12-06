//! Native inline `Powf` and half-integer `Sqrt` lowering.
//!
//! The AVX2 / AVX-512 kernels evaluate `a^b` as `exp(b * log a)` for lanes with
//! a normal positive base and a finite in-range product; every other lane goes
//! through the exact Phase 7A `powf` helper, so the results must be
//! bit-identical to `f64::powf` there.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use zym_core::{Arena, ExprId, RegionKind, SymbolId};
use zym_jit::{compile_multi, FlatProgram, NativeIsa, NativeKernel, NativeMode, Opcode};

const B: RegionKind = RegionKind::Base;

fn isa_available(isa: NativeIsa) -> bool {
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

fn isas() -> Vec<NativeIsa> {
    let mut out = Vec::new();
    if isa_available(NativeIsa::Avx2) {
        out.push(NativeIsa::Avx2);
    }
    if isa_available(NativeIsa::Avx512) {
        out.push(NativeIsa::Avx512);
    }
    assert!(!out.is_empty(), "host lacks AVX2+FMA");
    out
}

/// Deterministic xorshift64* PRNG (the crate has no external dependencies).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        // [0, 1) with 53 random mantissa bits.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn sym(arena: &Arena, name: &str) -> (SymbolId, ExprId) {
    let s = arena.symbol(name);
    (s, arena.intern_sym(B, s))
}

fn run_native(
    program: &FlatProgram,
    kernel: &NativeKernel,
    vars: &[Vec<f64>],
    outs: &mut [Vec<f64>],
) {
    let n = vars.first().map_or(0, |c| c.len());
    let lanes = kernel.lane_width();
    let n_blocks = n / lanes;
    if n_blocks > 0 {
        let var_ptrs: Vec<*const f64> = vars.iter().map(|c| c.as_ptr()).collect();
        let out_ptrs: Vec<*mut f64> = outs.iter_mut().map(|c| c.as_mut_ptr()).collect();
        unsafe { kernel.run_real(&var_ptrs, &out_ptrs, std::ptr::null(), n_blocks) };
    }
    // Lanes past the last full block use the scalar interpreter.
    let mut scratch = vec![0.0f64; program.scratch_len()];
    let mut pin = vec![0.0f64; vars.len()];
    let mut pout = vec![0.0f64; outs.len()];
    for p in n_blocks * lanes..n {
        for (i, c) in vars.iter().enumerate() {
            pin[i] = c[p];
        }
        program
            .eval_scalar_with_params(&pin, &[], &mut pout, &mut scratch)
            .unwrap();
        for (o, c) in outs.iter_mut().enumerate() {
            c[p] = pout[o];
        }
    }
}

fn eval_pow(isa: NativeIsa, a: &[f64], b: &[f64]) -> Vec<f64> {
    let arena = Arena::new(4);
    let (as_, av) = sym(&arena, "a");
    let (bs, bv) = sym(&arena, "b");
    let p = arena.pow(B, av, bv);
    let program = compile_multi(&arena, &[p], &[as_, bs], &[]).unwrap();
    assert_eq!(program.n_outputs(), 1);
    let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
        .unwrap()
        .unwrap_or_else(|| panic!("{isa:?} compile returned None"));
    let mut outs = vec![vec![0.0f64; a.len()]];
    run_native(&program, &kernel, &[a.to_vec(), b.to_vec()], &mut outs);
    outs.swap_remove(0)
}

fn same_float(got: f64, want: f64) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

/// A lane is on the inline fast path when the base is normal and positive, the
/// exponent is finite, and the product fits the inline `exp` domain.
fn fast_lane(a: f64, b: f64) -> bool {
    if !(a.is_finite() && a > 0.0 && a >= f64::MIN_POSITIVE) || !b.is_finite() {
        return false;
    }
    let prod = b * a.ln();
    prod.is_finite() && prod.abs() < 708.0
}

#[test]
fn pow_matches_libm_on_positive_domain() {
    let mut rng = Rng(0x5EED_1234_ABCD_9876);
    // 10,000 pairs: the junction-capacitance domain plus moderate exponents.
    let mut a = Vec::with_capacity(10_000);
    let mut b = Vec::with_capacity(10_000);
    for k in 0..10_000usize {
        let (base, exp) = match k % 4 {
            0 => (rng.range(0.1, 100.0), rng.range(-2.0, 2.0)),
            1 => (rng.range(0.5, 4.0), rng.range(-6.0, 6.0)),
            2 => (rng.range(1e-3, 1e3), rng.range(-1.0, 1.0)),
            _ => (rng.range(0.8, 1.25), rng.range(-30.0, 30.0)),
        };
        a.push(base);
        b.push(exp);
    }
    for isa in isas() {
        let got = eval_pow(isa, &a, &b);
        let mut worst = 0.0f64;
        for k in 0..a.len() {
            let want = a[k].powf(b[k]);
            assert!(fast_lane(a[k], b[k]), "pair {k} should be fast");
            let rel = if want == 0.0 {
                got[k].abs()
            } else {
                (got[k] - want).abs() / want.abs()
            };
            worst = worst.max(rel);
            assert!(
                rel < 1e-13,
                "{isa:?} pair {k}: {}^{} -> {:?} vs {:?}, rel {rel:e}",
                a[k],
                b[k],
                got[k],
                want
            );
        }
        println!("{isa:?}: 10k positive-domain pairs, worst rel {worst:e}");
    }
}

#[test]
fn pow_edge_lanes_fall_back_exactly() {
    // (base, exponent) pairs that must take the exact helper: zero / negative
    // bases, NaN / inf bases and exponents, huge products, subnormals.
    let a = vec![
        0.0,
        -2.0,
        -2.0,
        -2.0,
        2.0,
        1e300,
        1e-308,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        5.0,
        5.0,
        -1.0,
        0.0,
    ];
    let b = vec![
        0.0,
        3.0,
        0.5,
        0.0,
        2.0,
        2.0,
        0.5,
        2.0,
        -1.0,
        2.0,
        f64::NAN,
        f64::INFINITY,
        0.5,
        -1.0,
    ];
    let want: Vec<f64> = a.iter().zip(&b).map(|(&x, &y)| x.powf(y)).collect();
    for isa in isas() {
        let got = eval_pow(isa, &a, &b);
        for k in 0..a.len() {
            if fast_lane(a[k], b[k]) {
                let rel = (got[k] - want[k]).abs() / want[k].abs().max(1e-300);
                assert!(
                    rel < 1e-13,
                    "{isa:?} lane {k} ({}^{}): {:?} vs {:?}",
                    a[k],
                    b[k],
                    got[k],
                    want[k]
                );
            } else {
                assert!(
                    same_float(got[k], want[k]),
                    "{isa:?} cold lane {k} ({}^{}): got {:?} ({:x}) vs {:?} ({:x})",
                    a[k],
                    b[k],
                    got[k],
                    got[k].to_bits(),
                    want[k],
                    want[k].to_bits()
                );
            }
        }
    }
}

#[test]
fn pow_mixed_batch_matches_libm_after_cold_fallback() {
    // Positive fast lanes interleaved with exceptional ones: the cold stub
    // recomputes the whole vector, so every lane must match libm under the
    // fast-lane tolerance and the exceptional lanes bit-for-bit.
    let a = vec![
        2.0,
        0.0,
        3.0,
        -2.0,
        0.5,
        1e300,
        4.0,
        f64::NAN,
        0.25,
        1e-308,
        7.0,
        -1.0,
    ];
    let b = vec![3.0, 0.0, -2.0, 3.0, 0.5, 2.0, -0.5, 2.0, 0.0, 0.5, 1.5, 0.5];
    let want: Vec<f64> = a.iter().zip(&b).map(|(&x, &y)| x.powf(y)).collect();
    for isa in isas() {
        let got = eval_pow(isa, &a, &b);
        for k in 0..a.len() {
            if fast_lane(a[k], b[k]) {
                let rel = (got[k] - want[k]).abs() / want[k].abs().max(1e-300);
                assert!(
                    rel < 1e-13,
                    "{isa:?} lane {k} ({}^{}): {:?} vs {:?}",
                    a[k],
                    b[k],
                    got[k],
                    want[k]
                );
            } else {
                assert!(
                    same_float(got[k], want[k]),
                    "{isa:?} lane {k} ({}^{}): got {:?} vs {:?}",
                    a[k],
                    b[k],
                    got[k],
                    want[k]
                );
            }
        }
    }
}

#[test]
fn half_integer_powers_lower_to_sqrt() {
    for (exponent, name) in [
        (0.5, "x^(1/2)"),
        (-0.5, "x^(-1/2)"),
        (1.5, "x^(3/2)"),
        (-1.5, "x^(-3/2)"),
    ] {
        let arena = Arena::new(4);
        let (xs, x) = sym(&arena, "x");
        // Exact rational exponent expression (1/2, -1/2, 3/2, -3/2).
        let exp = match exponent {
            0.5 => arena.rat(B, 1, 2),
            -0.5 => arena.rat(B, -1, 2),
            1.5 => arena.rat(B, 3, 2),
            _ => arena.rat(B, -3, 2),
        };
        let p = arena.pow(B, x, exp);
        let program = compile_multi(&arena, &[p], &[xs], &[]).unwrap();
        let ops: Vec<&'static str> = program
            .instrs
            .iter()
            .filter_map(|i| i.op_kind().map(|o| o.name()))
            .collect();
        assert!(
            !program
                .instrs
                .iter()
                .any(|i| i.op_kind() == Some(Opcode::Powf)),
            "{name}: still emits Powf ({ops:?})"
        );
        assert!(
            program
                .instrs
                .iter()
                .any(|i| i.op_kind() == Some(Opcode::Sqrt)),
            "{name}: no Sqrt in {ops:?}"
        );
        let n = 13usize;
        let mut values: Vec<f64> = (0..9).map(|k| 0.25 + 0.5 * k as f64).collect();
        // Signed zero, +inf and NaN must keep `powf` semantics. (A negative
        // *infinite* base is the one corner where `powf`'s C-standard result
        // differs from `sqrt`; it cannot arise from a finite iteration.)
        values.extend_from_slice(&[0.0, -0.0, f64::INFINITY, f64::NAN]);
        let want: Vec<f64> = values.iter().map(|&v| v.powf(exponent)).collect();
        for isa in isas() {
            let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap();
            let mut outs = vec![vec![0.0f64; n]];
            run_native(&program, &kernel, &[values.clone()], &mut outs);
            for k in 0..n {
                let got = outs[0][k];
                let expected = want[k];
                if expected.is_nan() {
                    assert!(got.is_nan(), "{name}/{isa:?} lane {k}: {got:?} vs NaN");
                    continue;
                }
                if expected == 0.0 {
                    assert_eq!(
                        got.to_bits(),
                        expected.to_bits(),
                        "{name}/{isa:?} lane {k}: signed zero"
                    );
                    continue;
                }
                if got == expected {
                    continue;
                }
                let rel = (got - expected).abs() / expected.abs();
                assert!(
                    rel < 1e-15,
                    "{name}/{isa:?} lane {k}: {got:?} vs {expected:?}"
                );
            }
        }
    }
}

#[test]
fn constant_non_half_exponent_uses_inline_powf() {
    // `x^2.5` is not an integer or a half-integer, so it lowers to `Powf`
    // with a constant exponent (a constant-pool load, not a variable).
    for exponent in [2.5f64, -2.5, 0.333, 1.0 / 3.0] {
        let arena = Arena::new(4);
        let (xs, x) = sym(&arena, "x");
        let exp = arena.intern_ext(
            B,
            zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, exponent.to_bits()),
            &[],
        );
        let p = arena.pow(B, x, exp);
        let program = compile_multi(&arena, &[p], &[xs], &[]).unwrap();
        assert!(
            program
                .instrs
                .iter()
                .any(|i| i.op_kind() == Some(Opcode::Powf)),
            "{exponent}: expected Powf"
        );
        let values = vec![0.25, 0.5, 1.0, 2.0, 4.0, 9.0, 0.0, f64::NAN];
        let want: Vec<f64> = values.iter().map(|&v| v.powf(exponent)).collect();
        for isa in isas() {
            let kernel = NativeKernel::compile_with_isa(&program, isa, NativeMode::Real)
                .unwrap()
                .unwrap();
            let mut outs = vec![vec![0.0f64; values.len()]];
            run_native(&program, &kernel, &[values.clone()], &mut outs);
            for k in 0..values.len() {
                let (got, expected) = (outs[0][k], want[k]);
                if expected.is_nan() {
                    assert!(got.is_nan(), "{exponent}/{isa:?} lane {k}");
                    continue;
                }
                if expected == 0.0 {
                    assert_eq!(got.to_bits(), expected.to_bits(), "{exponent}/{isa:?} zero");
                    continue;
                }
                if got == expected {
                    continue;
                }
                let rel = (got - expected).abs() / expected.abs();
                assert!(
                    rel < 1e-13,
                    "{exponent}/{isa:?} lane {k}: {got} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn inline_pow_is_auto_profitable_for_native_tier() {
    // A pow-heavy DAG must no longer be rejected by the auto profitability
    // gate (Powf is inlined for both real ISAs).
    let arena = Arena::new(4);
    let (xs, x) = sym(&arena, "x");
    let (ys, y) = sym(&arena, "y");
    let e = arena.rat(B, 3, 2);
    let mut acc = arena.pow(B, x, y);
    for _ in 0..8 {
        acc = arena.add(B, &[acc, arena.pow(B, x, e)]);
    }
    let program = compile_multi(&arena, &[acc], &[xs, ys], &[]).unwrap();
    if isa_available(NativeIsa::Avx2) {
        assert!(
            program.prepare_native_auto(false).is_some(),
            "auto tier rejected an inlined pow DAG"
        );
    }
}
