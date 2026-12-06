//! Inline AVX2 / AVX-512 fast paths for the five hottest real transcendentals.
//!
//! `exp`, `log`, `sin`, `cos` and `tanh` are emitted straight into the kernel
//! instead of staging operands and calling the Phase 7A helpers, so a
//! transcendental-heavy DAG pays no call, no live-register save/restore and no
//! eight-lane half split on the fast path.
//!
//! Layout rules shared by every kernel here:
//!
//! * `zmm0/ymm0` (`v0`) receives the result;
//! * `v1` holds a private copy of the input (the source register may still be
//!   live for a later use, so it is never written);
//! * `v2`, `v3` are the remaining scratch registers;
//! * constants come from the [`crate::jit_math`] pool addressed through `rbx`;
//! * the polynomial coefficients and reduction constants are exactly the
//!   Phase 7A (`crate::simd_math`) ones;
//! * lanes outside the fast domain branch to a deferred [`super::ColdStub`]
//!   after the epilogue, which calls the exact helper for the whole vector and
//!   rejoins with the result in `v0`.
//!
//! Scratch slots beyond the helper buffers (`helper_base + 8*64 ..`) hold the
//! few values that do not fit in four registers (the input of `sincos`, the
//! sine/cosine halves across the quadrant blend).

use super::*;
use crate::jit_math as jm;

impl<'a> Builder<'a> {
    // ------------------------------------------------------------------
    // Encoder additions
    // ------------------------------------------------------------------

    fn orp(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x56, dst, a, b);
    }

    fn andnp(&mut self, dst: u8, a: u8, b: Operand) {
        self.bin_vec(0x55, dst, a, b);
    }

    /// In-place `dst <<= imm` (VPSLLQ).
    fn shl_q(&mut self, reg: u8, imm: u8) {
        match self.isa {
            NativeIsa::Avx2 => {
                self.vex(1, 1, false, true, reg, 0x73, 6, Operand::Reg(reg));
                self.u8(imm);
            }
            NativeIsa::Avx512 => {
                self.evex(1, 1, true, 2, reg, 0x73, 6, Operand::Reg(reg), 0);
                self.u8(imm);
            }
        }
    }

    /// In-place `dst >>= imm` (VPSRLQ).
    fn shr_q(&mut self, reg: u8, imm: u8) {
        match self.isa {
            NativeIsa::Avx2 => {
                self.vex(1, 1, false, true, reg, 0x73, 2, Operand::Reg(reg));
                self.u8(imm);
            }
            NativeIsa::Avx512 => {
                self.evex(1, 1, true, 2, reg, 0x73, 2, Operand::Reg(reg), 0);
                self.u8(imm);
            }
        }
    }

    /// Broadcasts pool constant at byte offset `off`.
    fn bc(&mut self, dst: u8, off: i32) {
        self.broadcast_mem(dst, Operand::MemBase(RBX, off));
    }

    /// One Horner step `acc = acc * x + coeff`.
    ///
    /// Pool slots replicate their value across all eight lanes, so the plain
    /// vector-width memory operand is already the broadcast both ISAs need.
    fn horner_step(&mut self, acc: u8, x: u8, _tmp: u8, off: i32) {
        self.fmadd213(acc, x, Operand::MemBase(RBX, off));
    }

    /// Lane-mask scratch: `ymm2`/`ymm3` on AVX2, `k1`/`k2` on AVX-512.
    ///
    /// Callers pick the slot whose AVX2 register they are willing to clobber.
    fn mask_reg(&self, slot: u8) -> u8 {
        match self.isa {
            NativeIsa::Avx2 => 2 + slot,
            NativeIsa::Avx512 => 1 + slot,
        }
    }

    /// `jne label` when any lane of the comparison mask is set.
    fn jump_if_any_lane(&mut self, mask: u8, label: usize) {
        match self.isa {
            NativeIsa::Avx2 => {
                // vmovmskpd eax, ymm ; test eax, eax ; jne
                self.vex(1, 1, false, true, VNONE, 0x50, 0, Operand::Reg(mask));
            }
            NativeIsa::Avx512 => {
                // kmovw eax, k ; test eax, eax ; jne
                self.vex(1, 0, false, false, VNONE, 0x93, 0, Operand::Reg(mask));
            }
        }
        self.code.extend_from_slice(&[0x85, 0xC0]);
        self.jcc(5, label);
    }

    /// `<mask dst> |= <mask b>` for a lane-comparison mask.
    fn mask_or(&mut self, dst: u8, b: u8) {
        match self.isa {
            NativeIsa::Avx2 => self.orp(dst, dst, Operand::Reg(b)),
            NativeIsa::Avx512 => {
                // 8-lane masks use the byte-width form (L=1, W=0); the
                // word/quad forms (L=0) are the ones the CPU rejects.
                self.vex(1, 0, false, true, dst, 0x45, dst, Operand::Reg(b));
            }
        }
    }

    /// Per-lane all-ones/zero mask for the *sign bit* of a 64-bit lane.
    ///
    /// A `vcmppd` against zero cannot see the bit: the mask value
    /// `0x8000_0000_0000_0000` is `-0.0`, which compares equal to `0.0`. The
    /// signed integer compare `0 > x` does see it.
    fn mask_from_sign_bit(&mut self, dst_mask: u8, src: u8, zero_reg: u8) {
        match self.isa {
            NativeIsa::Avx2 => {
                self.vex(
                    2,
                    1,
                    true,
                    true,
                    zero_reg,
                    0x37,
                    dst_mask,
                    Operand::Reg(src),
                );
            }
            NativeIsa::Avx512 => {
                self.evex(
                    2,
                    1,
                    true,
                    2,
                    zero_reg,
                    0x37,
                    dst_mask,
                    Operand::Reg(src),
                    0,
                );
            }
        }
    }

    /// Materializes a comparison mask as a full-width vector mask.
    ///
    /// AVX2 comparisons already produce one; AVX-512 widens the `k` register
    /// with `vpmovm2q`.
    fn mask_to_vec(&mut self, mask: u8, dst: u8) {
        match self.isa {
            NativeIsa::Avx2 => {
                if dst != mask {
                    self.vmov(dst, mask);
                }
            }
            NativeIsa::Avx512 => {
                self.evex(2, 2, true, 2, VNONE, 0x38, dst, Operand::Reg(mask), 0);
            }
        }
    }

    /// 64-byte inline scratch slot (beyond the helper input/output buffers).
    fn scratch(n: i32) -> i32 {
        (8 + n) * 64
    }

    fn slot_store(&mut self, n: i32, reg: u8) {
        let off = self.helper_base + Self::scratch(n);
        self.store_vec(Operand::MemRsp(off), reg);
    }

    fn slot_load(&mut self, n: i32, reg: u8) {
        let off = self.helper_base + Self::scratch(n);
        self.load_vec(reg, Operand::MemRsp(off));
    }

    /// Copies `src` into scratch register `dst` (never writing the source).
    fn copy_to_scratch(&mut self, src: Loc, dst: u8) {
        match src {
            Loc::Reg(r) => self.vmov(dst, r),
            Loc::Stack(off) => self.load_vec(dst, Operand::MemRsp(off)),
        }
    }

    // ------------------------------------------------------------------
    // Dispatch
    // ------------------------------------------------------------------

    /// Emits an inlined real unary transcendental with a cold slow path for
    /// lanes outside the fast domain (`tanh` needs none: it saturates and
    /// propagates NaN arithmetically).
    pub(super) fn emit_inline_unary(&mut self, op: Opcode, src: Loc, dst: Loc, idx: usize) {
        const V0: u8 = 0;
        const V1: u8 = 1;
        self.copy_to_scratch(src, V1);
        let cold = self.new_label();
        match op {
            Opcode::Exp => self.inline_exp(cold, V1),
            Opcode::Log => self.inline_log(cold, V1),
            Opcode::Sin => self.inline_sincos(cold, V1, false),
            Opcode::Cos => self.inline_sincos(cold, V1, true),
            Opcode::Tanh => {
                self.inline_tanh(V1);
                self.write_dst(dst, V0);
                return;
            }
            _ => unreachable!("only inlined transcendentals reach this emitter"),
        }
        let cont = self.new_label();
        self.bind(cont);
        self.write_dst(dst, V0);
        self.stubs.push(ColdStub {
            label: cold,
            cont,
            src,
            src_b: None,
            helper_off: unary_helper_offset(op),
            save_mask: self.save_mask[idx],
        });
    }

    /// Inlined general real `a^b` on the positive-base domain.
    ///
    /// The fast path is `exp(b * log(a))` using the same inline `log` / `exp`
    /// emitters as the unary opcodes (no call, no register spill). Both
    /// emitters' guards are redirected to the same cold stub, which calls the
    /// exact Phase 7A `powf` helper for the whole vector whenever any lane has
    /// a non-normal / non-positive base, a non-finite exponent, or a product
    /// outside the safe `exp` range. That keeps `(-2)^3`, `0^0`, `(-1)^0.5`,
    /// subnormal bases and overflow bit-identical to `f64::powf`.
    pub(super) fn emit_inline_powf(&mut self, a: Loc, b: Loc, dst: Loc, idx: usize) {
        const V0: u8 = 0;
        const V1: u8 = 1;
        self.copy_to_scratch(a, V1);
        let cold = self.new_label();
        // ln(a): its guard (normal, positive, finite) covers the base.
        self.inline_log(cold, V1);
        // prod = b * ln(a); exp's guard covers |prod| >= 708 and NaN/inf.
        self.copy_to_scratch(b, V1);
        self.mul(V1, V1, Operand::Reg(V0));
        self.inline_exp(cold, V1);
        let cont = self.new_label();
        self.bind(cont);
        self.write_dst(dst, V0);
        self.stubs.push(ColdStub {
            label: cold,
            cont,
            src: a,
            src_b: Some(b),
            helper_off: off_powf(),
            save_mask: self.save_mask[idx],
        });
    }

    /// Emits the deferred slow path for one inlined instruction.
    pub(super) fn emit_cold_stub(&mut self, stub: &ColdStub) {
        self.bind(stub.label);
        let halves = if self.lane == 8 { 2 } else { 1 };
        let in_off = self.stage_helper_operand(stub.src, 0);
        let in_b = stub.src_b.map(|b| self.stage_helper_operand(b, 1));
        let live = stub.save_mask;
        self.emit_save_live(live);
        for h in 0..halves {
            let hoff = (h * 32) as i32;
            self.lea_rsp(7, in_off + hoff);
            match in_b {
                // Binary ABI: rdi = in0, rsi = in1, rdx = out.
                Some(in1) => {
                    self.lea_rsp(6, in1 + hoff);
                    self.lea_rsp(2, self.helper_out(0) + hoff);
                }
                // Unary ABI: rdi = in, rsi = out.
                None => self.lea_rsp(6, self.helper_out(0) + hoff),
            }
            self.mov_reg_mem(0, 15, stub.helper_off as i32);
            self.call_rax();
        }
        self.emit_restore_live(live);
        self.load_vec(0, Operand::MemRsp(self.helper_out(0)));
        self.jmp(stub.cont);
    }

    // ------------------------------------------------------------------
    // exp
    // ------------------------------------------------------------------

    /// `e^x` for `|x| <= 708`, else the exact helper.
    ///
    /// `q = round(x*log2(e))`, `r = x - q*ln2_hi - q*ln2_lo` (FMA, both
    /// products exact), degree-14 Phase 7A polynomial, then `2^q` built from
    /// the IEEE exponent field.
    fn inline_exp(&mut self, cold: usize, v1: u8) {
        const V0: u8 = 0;
        const V2: u8 = 2;
        const V3: u8 = 3;
        // Guard: any lane with |x| > 708 (or NaN) takes the exact helper.
        self.andp(V2, v1, Operand::MemBase(RBX, jm::C_ABS_MASK));
        let m = self.mask_reg(0);
        self.vcmppd(m, V2, Operand::MemBase(RBX, jm::C_EXP_BOUND), 0x16);
        self.jump_if_any_lane(m, cold);

        // q = round(x * log2e) through the 2^52 magic constant.
        self.bc(V3, jm::C_MAGIC);
        self.fmadd231(V3, v1, Operand::MemBase(RBX, jm::C_LOG2E));
        self.sub(V3, V3, Operand::MemBase(RBX, jm::C_MAGIC));
        // r = x - q*ln2_hi - q*ln2_lo.
        self.vmov(V2, v1);
        self.fnmadd231(V2, V3, Operand::MemBase(RBX, jm::C_LN2_HI));
        self.fnmadd231(V2, V3, Operand::MemBase(RBX, jm::C_LN2_LO));
        // p(r), Horner with pool coefficients.
        self.bc(V0, jm::array_elem(jm::C_EXP_C, 14));
        for k in (0..14).rev() {
            self.horner_step(V0, V2, v1, jm::array_elem(jm::C_EXP_C, k));
        }
        // 2^q = ((q + 1023 + 2^52) mantissa) << 52.
        self.add(V3, V3, Operand::MemBase(RBX, jm::C_EXP_POW2_BIAS));
        self.andp(V3, V3, Operand::MemBase(RBX, jm::C_EXP_MANT_MASK));
        self.shl_q(V3, 52);
        self.mul(V0, V0, Operand::Reg(V3));
    }

    // ------------------------------------------------------------------
    // log
    // ------------------------------------------------------------------

    /// `ln(x)` for normal positive `x`, else the exact helper.
    ///
    /// `m in [sqrt(1/2), sqrt(2))`, `u = (m-1)/(m+1)` with one FMA residual
    /// correction, the Phase 7A degree-8 minimax series and `k*ln2` with the
    /// hi/lo split.
    fn inline_log(&mut self, cold: usize, v1: u8) {
        const V0: u8 = 0;
        const V2: u8 = 2;
        const V3: u8 = 3;
        // Guard: `!(x >= MIN_POSITIVE && x < inf)` -- negatives, zero,
        // subnormals, infinities and NaN all take the exact helper.
        let m0 = self.mask_reg(0);
        let m1 = self.mask_reg(1);
        self.vcmppd(m0, v1, Operand::MemBase(RBX, jm::C_MIN_NORMAL), 0x11);
        self.vcmppd(m1, v1, Operand::MemBase(RBX, jm::C_INF), 0x15);
        self.mask_or(m0, m1);
        self.jump_if_any_lane(m0, cold);

        // kf = unbiased exponent, staged: the register is reused below.
        self.vmov(V2, v1);
        self.shr_q(V2, 52);
        self.andp(V2, V2, Operand::MemBase(RBX, jm::C_EXP_FIELD_MASK));
        self.orp(V2, V2, Operand::MemBase(RBX, jm::C_EXP_GEN_BITS));
        self.sub(V2, V2, Operand::MemBase(RBX, jm::C_MAGIC52));
        self.sub(
            V2,
            V2,
            Operand::MemBase(RBX, jm::C_ONE_THOUSAND_TWENTY_THREE),
        );
        self.slot_store(0, V2);
        // m = (bits & mantissa) | 1.0
        self.andp(v1, v1, Operand::MemBase(RBX, jm::C_EXP_MANT_MASK));
        self.orp(v1, v1, Operand::MemBase(RBX, jm::C_EXP_ONE_BITS));
        // Fold m into [sqrt(1/2), sqrt(2)): m > sqrt2 -> m/2, kf += 1.
        self.vmov(V2, v1);
        self.vcmppd(V3, V2, Operand::MemBase(RBX, jm::C_SQRT2), 0x1E);
        // AVX-512 comparisons land in a `k` register; widen before the bitwise
        // select (a no-op on AVX2, where the mask is already a vector).
        self.mask_to_vec(V3, V3);
        self.mul(V0, V2, Operand::MemBase(RBX, jm::C_HALF));
        self.andp(V0, V0, Operand::Reg(V3));
        self.andnp(V2, V3, Operand::Reg(V2));
        self.orp(v1, V0, Operand::Reg(V2));
        self.andp(V3, V3, Operand::MemBase(RBX, jm::C_ONE));
        self.slot_load(0, V0);
        self.add(V0, V0, Operand::Reg(V3));
        // u = (m-1)/(m+1) with one FMA residual correction.
        self.sub(V2, v1, Operand::MemBase(RBX, jm::C_ONE));
        self.add(V3, v1, Operand::MemBase(RBX, jm::C_ONE));
        self.div(v1, V2, Operand::Reg(V3));
        self.fnmadd231(V2, v1, Operand::Reg(V3));
        self.div(V2, V2, Operand::Reg(V3));
        self.add(v1, v1, Operand::Reg(V2));
        // s = u^2, p = series(s).
        self.mul(V2, v1, Operand::Reg(v1));
        self.bc(V3, jm::array_elem(jm::C_LOG_C, 8));
        for k in (0..8).rev() {
            self.horner_step(V3, V2, V0, jm::array_elem(jm::C_LOG_C, k));
        }
        // log(m) = 2u + 2u*t  (the product is with 2u, not with t alone).
        self.mul(V3, V3, Operand::Reg(V2));
        self.add(V2, v1, Operand::Reg(v1));
        self.fmadd231(V2, V2, Operand::Reg(V3));
        // + kf*ln2 (hi/lo split).
        self.fmadd231(V2, V0, Operand::MemBase(RBX, jm::C_LN2_LO));
        self.fmadd231(V2, V0, Operand::MemBase(RBX, jm::C_LN2_HI));
        self.seq(V0, V2);
    }

    // ------------------------------------------------------------------
    // sin / cos
    // ------------------------------------------------------------------

    /// `sin(x)` / `cos(x)` for `|x| <= 2^20`, else the exact helper.
    ///
    /// `q = round(x*2/pi)` carries the quadrant in the low bits of its biased
    /// integer form: bit 0 swaps `sin`/`cos` and bit 1 flips the sign (bit 1 of
    /// `q+1` for `cos`). Both polynomials use the Phase 7A coefficients; the
    /// reduction tail is dropped in favour of a four-piece exact product split.
    fn inline_sincos(&mut self, cold: usize, v1: u8, want_cos: bool) {
        const V0: u8 = 0;
        const V2: u8 = 2;
        const V3: u8 = 3;
        // Guard: |x| > 2^20 or NaN.
        self.andp(V2, v1, Operand::MemBase(RBX, jm::C_ABS_MASK));
        let m = self.mask_reg(0);
        self.vcmppd(m, V2, Operand::MemBase(RBX, jm::C_SIN_BOUND), 0x16);
        self.jump_if_any_lane(m, cold);

        // q (biased by 2^52, so its integer bits carry the quadrant) and the
        // four-piece Cody-Waite reduction.
        self.bc(V2, jm::C_MAGIC);
        self.fmadd231(V2, v1, Operand::MemBase(RBX, jm::C_FRAC_2_PI));
        self.sub(V0, V2, Operand::MemBase(RBX, jm::C_MAGIC));
        self.vmov(V3, v1);
        for off in [jm::C_PIO2_1, jm::C_PIO2_2, jm::C_PIO2_3, jm::C_PIO2_4] {
            self.fnmadd231(V3, V0, Operand::MemBase(RBX, off));
        }
        // t = r^2 in V0; x is only needed for sin's signed-zero fix.
        self.mul(V0, V3, Operand::Reg(V3));
        self.slot_store(0, v1);
        // sin(r) = r + r*(t*P_sin(t)).
        self.bc(v1, jm::array_elem(jm::C_SIN_C, 7));
        for k in (0..7).rev() {
            self.horner_step(v1, V0, V2, jm::array_elem(jm::C_SIN_C, k));
        }
        self.mul(v1, v1, Operand::Reg(V0));
        self.fmadd231(V3, V3, Operand::Reg(v1));
        // cos(r) = (1 - t/2) + t^2*Q_cos(t) -- the polynomial's variable is t.
        self.mul(v1, V0, Operand::Reg(V0));
        self.slot_store(1, V3);
        self.bc(V3, jm::C_ONE);
        self.fmadd231(V3, V0, Operand::MemBase(RBX, jm::C_NEG_HALF));
        self.slot_store(2, V3);
        self.bc(V3, jm::array_elem(jm::C_COS_C, 7));
        for k in (0..7).rev() {
            self.horner_step(V3, V0, V2, jm::array_elem(jm::C_COS_C, k));
        }
        self.mul(V3, V3, Operand::Reg(v1));
        self.slot_load(2, V0);
        self.add(V0, V0, Operand::Reg(V3));
        // sin_r was staged while the cosine polynomial used the registers.
        self.slot_load(1, V3);
        // Quadrant. `v1` holds the bit-1 sign mask, `V2` the bit-0 sign mask
        // (a real sign bit, converted to an all-ones blend mask below). The
        // two's-complement bits 0/1 of `q` match Phase 7A's parity/floor
        // derivation for negative `q` as well.
        self.vmov(v1, V2);
        self.shl_q(v1, 62);
        // bit 0 lands in bit 62 after the 62-bit shift; keep only the sign bit.
        self.andp(v1, v1, Operand::MemBase(RBX, jm::C_SIGN_MASK));
        self.shl_q(V2, 63);
        // sin(x) uses sin_r with the bit-1 sign; cos(x) uses the very same
        // sin_r with signs bit1^bit0, so stage both variants.
        self.xorp(V3, V3, Operand::Reg(v1));
        self.xorp(V0, V0, Operand::Reg(v1));
        self.slot_store(1, V3);
        self.slot_store(2, V0);
        self.xorp(V3, V3, Operand::Reg(V2));
        self.slot_store(3, V3);
        // Blend mask: all-ones where q was odd (bit 0 of q).
        let m0 = self.mask_reg(0);
        self.bc(V3, jm::C_ZERO);
        self.mask_from_sign_bit(m0, V2, V3);
        self.mask_to_vec(m0, V2);
        // sin = odd ? cos_f : sin_f.
        self.slot_load(1, V3);
        self.andnp(V3, V2, Operand::Reg(V3));
        self.andp(V0, V0, Operand::Reg(V2));
        self.orp(V0, V0, Operand::Reg(V3));
        if !want_cos {
            // sin(+-0) = +-0: OR the input sign back into an exact zero.
            self.slot_load(0, v1);
            self.andp(v1, v1, Operand::MemBase(RBX, jm::C_SIGN_MASK));
            let eq = self.mask_reg(0);
            self.vcmppd(eq, V0, Operand::MemBase(RBX, jm::C_ZERO), 0x00);
            self.mask_to_vec(eq, V3);
            self.andp(v1, v1, Operand::Reg(V3));
            self.orp(V0, V0, Operand::Reg(v1));
            return;
        }
        // cos = odd ? sin_c : cos_f.
        self.slot_load(3, V3);
        self.slot_load(2, v1);
        self.andp(V3, V3, Operand::Reg(V2));
        self.andnp(v1, V2, Operand::Reg(v1));
        self.orp(v1, v1, Operand::Reg(V3));
        self.seq(V0, v1);
    }

    // ------------------------------------------------------------------
    // tanh
    // ------------------------------------------------------------------

    /// `tanh(x)`; saturates at `|x| >= 20` and keeps `tanh(x) == x` for tiny
    /// `x` through the Phase 7A `expm1` series.
    fn inline_tanh(&mut self, v1: u8) {
        const V0: u8 = 0;
        const V2: u8 = 2;
        const V3: u8 = 3;
        self.andp(V2, v1, Operand::MemBase(RBX, jm::C_ABS_MASK));
        // Small path: expm1(2|x|) from the degree-16 series, so the ratio has
        // no cancellation near zero. The Horner variable is `2|x|` itself
        // (Phase 7A's `EXPM1_C` is a polynomial in x, not in x^2).
        self.add(V3, V2, Operand::Reg(V2));
        self.mul(V0, V3, Operand::Reg(V3));
        self.bc(V2, jm::array_elem(jm::C_EXPM1_C, 16));
        for k in (0..16).rev() {
            self.horner_step(V2, V3, v1, jm::array_elem(jm::C_EXPM1_C, k));
        }
        self.mul(V0, V0, Operand::Reg(V2));
        self.add(V0, V0, Operand::Reg(V3));
        self.add(V2, V0, Operand::MemBase(RBX, jm::C_TWO));
        self.div(V0, V0, Operand::Reg(V2));
        self.slot_store(0, V0);
        // Large path: (e^{2|x|} - 1) / (e^{2|x|} + 1); the argument is bounded
        // by the saturation clamp, and lanes that saturate discard this value.
        self.bc(V0, jm::C_MAGIC);
        self.fmadd231(V0, V3, Operand::MemBase(RBX, jm::C_LOG2E));
        self.sub(V0, V0, Operand::MemBase(RBX, jm::C_MAGIC));
        self.fnmadd231(V3, V0, Operand::MemBase(RBX, jm::C_LN2_HI));
        self.fnmadd231(V3, V0, Operand::MemBase(RBX, jm::C_LN2_LO));
        self.add(V0, V0, Operand::MemBase(RBX, jm::C_EXP_POW2_BIAS));
        self.andp(V0, V0, Operand::MemBase(RBX, jm::C_EXP_MANT_MASK));
        self.shl_q(V0, 52);
        self.bc(V2, jm::array_elem(jm::C_EXP_C, 14));
        for k in (0..14).rev() {
            self.horner_step(V2, V3, v1, jm::array_elem(jm::C_EXP_C, k));
        }
        self.mul(V2, V2, Operand::Reg(V0));
        self.sub(V0, V2, Operand::MemBase(RBX, jm::C_ONE));
        self.add(V2, V2, Operand::MemBase(RBX, jm::C_ONE));
        self.div(V2, V0, Operand::Reg(V2));
        // Blend the two branches on |x| < 0.25.
        self.slot_load(0, V0);
        self.andp(V3, v1, Operand::MemBase(RBX, jm::C_ABS_MASK));
        let small = self.mask_reg(1);
        self.vcmppd(small, V3, Operand::MemBase(RBX, jm::C_TANH_SMALL), 0x11);
        self.mask_to_vec(small, V3);
        self.andp(V0, V0, Operand::Reg(V3));
        self.andnp(V2, V3, Operand::Reg(V2));
        self.orp(V0, V0, Operand::Reg(V2));
        // copysign, then saturate at |x| >= 20.
        self.andp(V0, V0, Operand::MemBase(RBX, jm::C_ABS_MASK));
        self.andp(V2, v1, Operand::MemBase(RBX, jm::C_SIGN_MASK));
        self.orp(V0, V0, Operand::Reg(V2));
        self.andp(V3, v1, Operand::MemBase(RBX, jm::C_ABS_MASK));
        let sat = self.mask_reg(1);
        self.vcmppd(sat, V3, Operand::MemBase(RBX, jm::C_TANH_SAT), 0x1D);
        self.mask_to_vec(sat, V3);
        self.andp(v1, v1, Operand::MemBase(RBX, jm::C_SIGN_MASK));
        self.orp(V2, v1, Operand::MemBase(RBX, jm::C_ONE));
        self.andp(V2, V2, Operand::Reg(V3));
        self.andnp(V3, V3, Operand::Reg(V0));
        self.orp(V0, V2, Operand::Reg(V3));
    }

    /// `dst = src` through scratch 0 (the shared "result" register).
    fn seq(&mut self, dst: u8, src: u8) {
        if dst != src {
            self.vmov(dst, src);
        }
    }
}
