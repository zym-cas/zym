//! Four-terminal `C-infinity` smooth EKV MOSFET compact model.
//!
//! [`NonlinearNetlist::add_ekv_mos`] lowers one EKV device into the same
//! primitives every other Zym nonlinear device uses — a symbolic
//! [`NonlinearCurrent`](crate::NonlinearCurrent), three charge-conserving
//! [`NonlinearCharge`](crate::NonlinearCharge) branches referenced to the bulk,
//! SPICE overlap capacitors, reverse-biased bulk junctions and one
//! [`NoiseSourceSpec`](crate::NoiseSourceSpec) — so the exact analytical
//! Jacobian, AVX-512/AVX2 JIT kernels, every transient integrator, harmonic
//! balance and all five adjoint paths work without a special case.
//!
//! # Current law
//!
//! Ports are `[(g, b), (s, b), (d, b)]`, so every channel quantity is a
//! function of bulk-referenced voltages and the four-terminal device is exactly
//! symmetric under `D <-> S` with `V_ds -> -V_ds`.
//!
//! ```text
//! s   = +1 (NMOS) / -1 (PMOS)
//! V_T = VTO + DVT
//! b   = KP * W / L * (1 + DBETA)
//! V_P = (s V_gb - V_T) / n                                   (GAMMA = 0)
//! V_P = V_G' - PHI - GAMMA (sqrt(V_G'+ + (GAMMA/2)^2) - GAMMA/2)   (GAMMA > 0)
//! V_G' = s V_gb - V_T + PHI + GAMMA sqrt(PHI)
//! n_eff = 1 + GAMMA / (2 sqrt((V_P + PHI + sqrt((V_P+PHI)^2 + 1e-6))/2))
//! I_S = 2 n_eff b U_T^2
//! i_f = softplus((V_P - s V_sb) / (2 U_T))^2
//! i_r = softplus((V_P - s V_db) / (2 U_T))^2
//! I_D = s I_S (i_f - i_r) (1 + LAMBDA (sqrt(V_ds^2 + 1e-8) - 1e-4))
//! ```
//!
//! [`exact_softplus`] is the overflow-free identity
//! `ln(1 + e^u) = u_+ + ln(e^-u_+ + e^u_-)` with `u_+ = (u + sqrt(u^2+1))/2`
//! and `u_- = (u - sqrt(u^2+1))/2`. Both exponents are strictly negative for
//! every finite `u`, the identity is exact (no knee bias in weak, moderate or
//! strong inversion), and it is built from one `sqrt`, one `exp`, one `log` and
//! one `add`, which the JIT lowers to shared AVX-512/AVX2 kernels.
//!
//! # Charge model
//!
//! With `x_f = sqrt(1/4 + i_f)`, `x_r = sqrt(1/4 + i_r)` and `S_x = x_f + x_r`
//! the normalized Ward-Dutton charges are
//!
//! ```text
//! q_I = 2/3 (x_f^2 + x_f x_r + x_r^2)/S_x - 1/2
//! q_D = 2/15 (2 x_f^3 + 4 x_f^2 x_r + 6 x_f x_r^2 + 3 x_r^3)/S_x^2 - 1/4
//! q_S = 2/15 (3 x_f^3 + 6 x_f^2 x_r + 4 x_f x_r^2 + 2 x_r^3)/S_x^2 - 1/4
//! ```
//!
//! with `q_D + q_S = q_I`. The three terminal branches are all referenced to
//! the bulk (`Q_G` from gate to bulk, `Q_D` from drain to bulk, `Q_S` from
//! source to bulk), so `Q_G + Q_D + Q_S + Q_B == 0` holds *structurally* — the
//! bulk node receives the exact negative sum — and the model is
//! charge-conserving to machine precision for every integrator.
//!
//! # Noise
//!
//! One source carries both terms:
//!
//! ```text
//! S_id,th  = 4 k T (I_S / U_T) q_I   (-> 2 q I_D weak inversion,
//!                                     -> 8/3 n k T g_m saturation,
//!                                     -> 4 k T g_ds0 at V_ds = 0)
//! S_id,1/f = KF |I_D|^AF / (COX W L f^EF)
//! ```

use zym_core::{ExprId, FunKind};

use crate::dc_nonlinear::NonlinearNetlist;
use crate::netlist::{ElemValue, NodeId};
use crate::CircuitError;

/// SPICE `LEVEL` value that selects the EKV model (`LEVEL=EKV` is the alias).
pub const EKV_LEVEL: f64 = 44.0;

/// Default slope factor `n` of the simplified (no body effect) EKV form.
pub const EKV_DEFAULT_N: f64 = 1.3;

/// Thermal voltage `k T_0 / q` at [`DEFAULT_TEMP_K`](crate::noise::DEFAULT_TEMP_K)
/// (`0.025864917 V` at `300.15 K`).
pub const EKV_DEFAULT_UT: f64 =
    crate::noise::BOLTZMANN * crate::noise::DEFAULT_TEMP_K / crate::noise::ELEMENTARY_CHARGE;

/// Default body-effect potential `PHI` in volts.
pub const EKV_DEFAULT_PHI: f64 = 0.7;

/// Default oxide thickness in metres (`COX = EPS_OX / TOX`).
pub const EKV_DEFAULT_TOX: f64 = 1e-7;

/// Oxide permittivity `3.9 * epsilon_0` in `F/m`, matching ngspice-47.
pub const EPS_OX: f64 = 3.9 * 8.854_214_871e-12;

/// Smoothing constant `d^2` of [`exact_softplus`].
pub const SOFTPLUS_D: f64 = 1.0;

/// Knee of the even `C-infinity` `|V_ds|` used by channel-length modulation.
const VDS_KNEE_SQ: f64 = 1e-8;

/// Smoothing constant of the body-effect pinch-off square roots (`V^2`).
const PINCH_EPS_SQ: f64 = 1e-6;

/// Upper bound on the body-effect derived slope factor.
///
/// `n_eff` diverges like `1/sqrt(V_P + PHI)` deep in accumulation; the cap
/// keeps the compiled expression finite there without touching the physical
/// range (`n_eff < 2` for every valid bias).
const N_EFF_MAX: f64 = 20.0;

// ---- smooth short-channel extension defaults ------------------------------
//
// These are the *bypass* values: with all five at their default the compiled
// expression graph is bit-identical to the pre-C12d model.

/// `DIBL` default (`V/V`).
pub const EKV_DIBL_DEFAULT: f64 = 0.0;
/// `THETA` default (`1/V`).
pub const EKV_THETA_DEFAULT: f64 = 0.0;
/// `LAMBDA_CLM` default (dimensionless).
pub const EKV_LAMBDA_CLM_DEFAULT: f64 = 0.0;
/// `V_CLM` default (`V`).
pub const EKV_V_CLM_DEFAULT: f64 = 0.5;
/// `NTNOI` default (dimensionless).
pub const EKV_NTNOI_DEFAULT: f64 = 1.0;
/// Smoothing constant `d^2` of the symbolic `V_CLM` guard (`V^2`).
const V_CLM_EPS_SQ: f64 = 1e-6;

// ---- EKV 2.6/3.0 core short-channel defaults -----------------------------
//
// The *bypass* values: with all four at their default the compiled expression
// graph is bit-identical to the C12d model.

/// Baseline subthreshold slope `n0` (dimensionless).
pub const EKV_N0_DEFAULT: f64 = 1.0;
/// Critical lateral field `U_crit` (`V/m`); `0` disables velocity saturation.
pub const EKV_UCRIT_DEFAULT: f64 = 0.0;
/// DC electrical channel-length reduction `dL` (m); `0` disables it.
pub const EKV_DL_DEFAULT: f64 = 0.0;
/// Intrinsic-capacitance channel-length reduction `dL_C` (m); `0` disables it.
pub const EKV_DLC_DEFAULT: f64 = 0.0;

/// Relative smoothing of the normalized charge difference (`1e-5 (q_f + q_r)`).
const VS_EPS_Q_REL: f64 = 1e-5;
/// Absolute floor of that smoothing, so deep weak inversion stays finite.
const VS_EPS_Q_FLOOR: f64 = 1e-30;
/// `d^2` of the smooth channel-length reduction (`m^2`).
const DL_EPS_SQ: f64 = 1e-18;
/// Floor added to a reduced channel length (m), so a divisor never vanishes.
const L_EFF_FLOOR: f64 = 1e-9;

/// Network polarity of a MOSFET.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MosPolarity {
    /// `s = +1`; `V_gs`, `V_ds`, `V_bs` are the natural quantities.
    Nmos,
    /// `s = -1`; the model uses `V_sg`, `V_sd`, `V_bg` and a positive `|V_T0|`.
    Pmos,
}

impl MosPolarity {
    /// Polarity sign `s` (`+1` NMOS, `-1` PMOS).
    pub fn sign(self) -> f64 {
        match self {
            Self::Nmos => 1.0,
            Self::Pmos => -1.0,
        }
    }

    /// Whether this is a PMOS device.
    pub fn is_pmos(self) -> bool {
        matches!(self, Self::Pmos)
    }

    /// `nmos` / `pmos`, the SPICE model kind.
    pub fn name(self) -> &'static str {
        match self {
            Self::Nmos => "nmos",
            Self::Pmos => "pmos",
        }
    }
}

/// Compact-model family a [`MosDeviceRecord`] belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MosKind {
    /// Four-terminal EKV (`LEVEL=44` / `LEVEL=EKV`).
    Ekv,
    /// Three-terminal smooth level-1 companion
    /// ([`NonlinearNetlist::add_mosfet_smooth`]).
    Level1,
}

impl MosKind {
    /// Lower-case name used by the bindings.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ekv => "ekv",
            Self::Level1 => "level1",
        }
    }
}

/// Operating region reported by [`MosOpPoint::region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MosRegion {
    /// Forward inversion coefficient below `1e-8`: the channel is off.
    Cutoff,
    /// `i_f < 0.1`.
    WeakInversion,
    /// `0.1 <= i_f < 10`.
    ModerateInversion,
    /// `i_f >= 10` with `V_ds` above the saturation voltage.
    StrongInversionSat,
    /// `i_f >= 10` with `V_ds` below the saturation voltage.
    StrongInversionTriode,
}

impl MosRegion {
    /// Inversion coefficient at which weak inversion ends.
    pub const WEAK_MAX: f64 = 0.1;
    /// Inversion coefficient at which strong inversion begins.
    pub const STRONG_MIN: f64 = 10.0;
    /// Lowest inversion coefficient that still counts as conduction.
    pub const CUTOFF_MAX: f64 = 1e-8;

    /// `cutoff` / `weak` / `moderate` / `strong_sat` / `strong_triode`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cutoff => "cutoff",
            Self::WeakInversion => "weak",
            Self::ModerateInversion => "moderate",
            Self::StrongInversionSat => "strong_sat",
            Self::StrongInversionTriode => "strong_triode",
        }
    }

    /// The Rust variant name, used by the Python / Wasm bindings.
    pub fn variant_name(self) -> &'static str {
        match self {
            Self::Cutoff => "Cutoff",
            Self::WeakInversion => "WeakInversion",
            Self::ModerateInversion => "ModerateInversion",
            Self::StrongInversionSat => "StrongInversionSat",
            Self::StrongInversionTriode => "StrongInversionTriode",
        }
    }

    /// Classifies an EKV device from its forward inversion coefficient and the
    /// polarity-normalized drain-source voltage.
    pub fn classify_ekv(inversion_coeff: f64, vds_dev: f64, vdsat: f64) -> Self {
        if !(inversion_coeff > Self::CUTOFF_MAX) {
            return Self::Cutoff;
        }
        if inversion_coeff < Self::WEAK_MAX {
            return Self::WeakInversion;
        }
        if inversion_coeff < Self::STRONG_MIN {
            return Self::ModerateInversion;
        }
        if vds_dev < vdsat {
            Self::StrongInversionTriode
        } else {
            Self::StrongInversionSat
        }
    }

    /// Classifies a level-1 device from its smoothed overdrive and `V_ds`.
    pub fn classify_level1(overdrive: f64, vds_dev: f64) -> Self {
        if !(overdrive > 1e-12) {
            return Self::Cutoff;
        }
        if vds_dev < overdrive {
            Self::StrongInversionTriode
        } else {
            Self::StrongInversionSat
        }
    }
}

/// Every EKV model parameter as an interned [`ExprId`].
///
/// Each field is an expression in the owning netlist's arena, so geometry,
/// process, PVT and Pelgrom mismatch parameters can all be symbolic and take
/// part in the compiled Jacobian and in every adjoint.
#[derive(Clone, Debug)]
pub struct EkvMosParams {
    pub polarity: MosPolarity,
    /// Channel width (m).
    pub w: ExprId,
    /// Channel length (m).
    pub l: ExprId,
    /// `mu C_ox` (`A/V^2`).
    pub kp: ExprId,
    /// Threshold magnitude `|V_T0|` (V).
    pub vto: ExprId,
    /// Slope factor `n > 1` (simplified form only).
    pub n: ExprId,
    /// Channel-length modulation (`1/V`).
    pub lambda: ExprId,
    /// Thermal voltage `k T / q` (V).
    pub ut: ExprId,
    /// Body-effect factor `gamma` (`sqrt(V)`); the constant `0` selects the
    /// fast simplified form.
    pub gamma: ExprId,
    /// Body-effect potential `phi` (V).
    pub phi: ExprId,
    /// Threshold mismatch offset `Delta V_T` (V).
    pub dvt: ExprId,
    /// Relative beta mismatch `Delta beta / beta`.
    pub dbeta: ExprId,
    /// Oxide capacitance per area (`F/m^2`); `0` disables the charge model.
    pub cox: ExprId,
    /// Gate-source overlap capacitance per width (`F/m`).
    pub cgso: ExprId,
    /// Gate-drain overlap capacitance per width (`F/m`).
    pub cgdo: ExprId,
    /// Gate-bulk overlap capacitance per length (`F/m`).
    pub cgbo: ExprId,
    /// Zero-bias drain-bulk junction capacitance (F).
    pub cbd: ExprId,
    /// Zero-bias source-bulk junction capacitance (F).
    pub cbs: ExprId,
    /// Bulk junction potential (V).
    pub pb: ExprId,
    /// Bulk junction grading coefficient.
    pub mj: ExprId,
    /// Bulk junction forward-bias knee fraction.
    pub fc: ExprId,
    /// Flicker noise coefficient.
    pub kf: ExprId,
    /// Flicker noise current exponent.
    pub af: ExprId,
    /// Flicker noise frequency exponent.
    pub ef: f64,

    // ---- optional smooth short-channel extensions -----------------------
    //
    // Every one of these is compile-time bypassed at its default, so a card
    // without short-channel data emits the exact pre-C12d expression graph.
    /// Drain-induced barrier lowering (`V/V`, default `0`). Lowers the
    /// threshold by `DIBL * |V_ds|` inside the pinch-off voltage only; the
    /// linear depletion term of `Q_G` keeps the static threshold so weak
    /// inversion `C_gd` stays exactly zero.
    pub dibl: ExprId,
    /// Symmetric vertical-field mobility degradation / velocity saturation
    /// (`1/V`, default `0`). `f_mob = 1 / (1 + THETA * n_eff * U_T *
    /// (sp(V_f) + sp(V_r)))`, which is strictly positive and exactly
    /// `D <-> S` symmetric.
    pub theta: ExprId,
    /// Concave logarithmic channel-length modulation amplitude
    /// (dimensionless, default `0`). Adds
    /// `LAMBDA_CLM * ln(1 + |V_ds| / sqrt(V_CLM^2 + 1e-6))` on top of the
    /// linear `LAMBDA` term, giving a strictly positive `g_ds` that flattens
    /// with drain bias the way `PCLM` does.
    pub lambda_clm: ExprId,
    /// Curvature knee for [`Self::lambda_clm`] (`V`, default `0.5`). Only
    /// consulted when `LAMBDA_CLM != 0`; a positive numeric constant is used
    /// directly, anything else is guarded as `sqrt(V_CLM^2 + 1e-6)`.
    pub v_clm: ExprId,
    /// Short-channel thermal-noise excess multiplier (dimensionless,
    /// default `1`). Scales `S_id,th = NTNOI * 4 k T (I_S / U_T) q_I`; the
    /// default reproduces the textbook shot / `8/3 n k T g_m` / `4 k T g_ds0`
    /// limits bit-for-bit.
    pub ntnoi: ExprId,

    // ---- EKV 2.6/3.0 core short-channel physics -------------------------
    //
    // All four are compile-time bypassed at their default, so a card without
    // core short-channel data emits the exact C12d expression graph.
    /// Baseline subthreshold slope (dimensionless, default `1`). Replaces the
    /// hardcoded `1` of `n_eff = 1 + gamma / (2 sqrt(V_P + PHI))`, decoupling
    /// the weak-inversion slope from the body-effect factor. Ignored by the
    /// `gamma == 0` simplified form, which keeps using `n`.
    pub n0: ExprId,
    /// Critical lateral field (`V/m`, default `0` = disabled). Selects the
    /// charge-based EKV 3.0 velocity-saturation current
    /// `i_vs = dq (q_f + q_r + 1) lscale / (lscale + 2 U_T u_abs)` with
    /// `u_abs` the smooth `|dq|`, `lscale = sqrt(U_crit^2 + 1) L_eff` and
    /// `lambda_c = 2 U_T / lscale`. The charge clamp is the single-level
    /// rational `rho_q = lscale / (lscale + 2 U_T u_abs)` (Batch C12f-fix
    /// removed the nested radical that made its Hessian explode), and the same
    /// `u_sat` gates channel-length modulation above the velocity-saturated
    /// `V_dsat`.
    pub ucrit: ExprId,
    /// DC electrical channel-length reduction (m, default `0` = disabled):
    /// `L_eff = smooth_pos(L - dL, 1e-18) + 1e-9`, used by `beta` and the
    /// velocity-saturation `lambda_c`.
    pub dl: ExprId,
    /// Intrinsic-capacitance channel-length reduction (m, default `0` =
    /// disabled): `L_eff,C` replaces `L` in `C_ox W L` (Ward-Dutton charges and
    /// the flicker normalizer). Extrinsic `CGSO * W` / `CGDO * W` never see it.
    pub dlc: ExprId,
}

impl EkvMosParams {
    /// Default parameter set for `w` / `l`, with a disabled charge model.
    ///
    /// The caller must have already interned the expressions in the target
    /// arena (e.g. with [`NonlinearNetlist::ekv_params`]).
    pub fn new(polarity: MosPolarity, w: ExprId, l: ExprId) -> Self {
        let zero = ExprId::ZERO;
        Self {
            polarity,
            w,
            l,
            kp: zero,
            vto: zero,
            n: ExprId::ONE,
            lambda: zero,
            ut: zero,
            gamma: zero,
            phi: zero,
            dvt: zero,
            dbeta: zero,
            cox: zero,
            cgso: zero,
            cgdo: zero,
            cgbo: zero,
            cbd: zero,
            cbs: zero,
            pb: zero,
            mj: zero,
            fc: zero,
            kf: zero,
            af: ExprId::ONE,
            ef: 1.0,
            // Short-channel extensions off. `v_clm` is irrelevant while
            // `lambda_clm == 0`; the value-level default (0.5 V) lives in
            // `EkvMosValues::new`, which has no arena requirement.
            dibl: zero,
            theta: zero,
            lambda_clm: zero,
            v_clm: ExprId::ONE,
            ntnoi: ExprId::ONE,
            n0: ExprId::ONE,
            ucrit: zero,
            dl: zero,
            dlc: zero,
        }
    }
}

/// Value-level EKV parameter set: numbers, per-corner symbols or arbitrary
/// expressions.
///
/// This is the binding-facing counterpart of [`EkvMosParams`]: every field is
/// an [`ElemValue`], and [`NonlinearNetlist::ekv_params`] interns the whole set
/// into arena expressions once.
#[derive(Clone, Debug)]
pub struct EkvMosValues {
    pub polarity: MosPolarity,
    pub w: ElemValue,
    pub l: ElemValue,
    pub kp: ElemValue,
    pub vto: ElemValue,
    pub n: ElemValue,
    pub lambda: ElemValue,
    pub ut: ElemValue,
    pub gamma: ElemValue,
    pub phi: ElemValue,
    pub dvt: ElemValue,
    pub dbeta: ElemValue,
    pub cox: ElemValue,
    pub cgso: ElemValue,
    pub cgdo: ElemValue,
    pub cgbo: ElemValue,
    pub cbd: ElemValue,
    pub cbs: ElemValue,
    pub pb: ElemValue,
    pub mj: ElemValue,
    pub fc: ElemValue,
    pub kf: ElemValue,
    pub af: ElemValue,
    pub ef: f64,
    /// Drain-induced barrier lowering (`V/V`, default `0`).
    pub dibl: ElemValue,
    /// Symmetric mobility degradation / velocity saturation (`1/V`, default `0`).
    pub theta: ElemValue,
    /// Concave logarithmic channel-length modulation amplitude (default `0`).
    pub lambda_clm: ElemValue,
    /// CLM curvature knee (`V`, default `0.5`).
    pub v_clm: ElemValue,
    /// Short-channel thermal-noise excess multiplier (default `1`).
    pub ntnoi: ElemValue,

    // ---- EKV 2.6/3.0 core short-channel physics -------------------------
    /// Baseline subthreshold slope (default `1`).
    pub n0: ElemValue,
    /// Critical lateral field (`V/m`, default `0` = off).
    pub ucrit: ElemValue,
    /// DC channel-length reduction (m, default `0` = off).
    pub dl: ElemValue,
    /// Intrinsic-capacitance channel-length reduction (m, default `0` = off).
    pub dlc: ElemValue,
}

impl Default for EkvMosValues {
    fn default() -> Self {
        Self::new()
    }
}

impl EkvMosValues {
    /// NMOS defaults: `W = L = 1 um`, `KP = 1e-4 A/V^2`, `|V_T0| = 0.5 V`,
    /// `n = 1.3`, `PHI = 0.7 V`, `U_T` at `300.15 K`, no capacitances and no
    /// flicker noise.
    pub fn new() -> Self {
        Self {
            polarity: MosPolarity::Nmos,
            w: ElemValue::Numeric(1e-6),
            l: ElemValue::Numeric(1e-6),
            kp: ElemValue::Numeric(1e-4),
            vto: ElemValue::Numeric(0.5),
            n: ElemValue::Numeric(EKV_DEFAULT_N),
            lambda: ElemValue::Numeric(0.0),
            ut: ElemValue::Numeric(EKV_DEFAULT_UT),
            gamma: ElemValue::Numeric(0.0),
            phi: ElemValue::Numeric(EKV_DEFAULT_PHI),
            dvt: ElemValue::Numeric(0.0),
            dbeta: ElemValue::Numeric(0.0),
            cox: ElemValue::Numeric(0.0),
            cgso: ElemValue::Numeric(0.0),
            cgdo: ElemValue::Numeric(0.0),
            cgbo: ElemValue::Numeric(0.0),
            cbd: ElemValue::Numeric(0.0),
            cbs: ElemValue::Numeric(0.0),
            pb: ElemValue::Numeric(0.8),
            mj: ElemValue::Numeric(0.5),
            fc: ElemValue::Numeric(0.5),
            kf: ElemValue::Numeric(0.0),
            af: ElemValue::Numeric(1.0),
            ef: 1.0,
            dibl: ElemValue::Numeric(EKV_DIBL_DEFAULT),
            theta: ElemValue::Numeric(EKV_THETA_DEFAULT),
            lambda_clm: ElemValue::Numeric(EKV_LAMBDA_CLM_DEFAULT),
            v_clm: ElemValue::Numeric(EKV_V_CLM_DEFAULT),
            ntnoi: ElemValue::Numeric(EKV_NTNOI_DEFAULT),
            n0: ElemValue::Numeric(EKV_N0_DEFAULT),
            ucrit: ElemValue::Numeric(EKV_UCRIT_DEFAULT),
            dl: ElemValue::Numeric(EKV_DL_DEFAULT),
            dlc: ElemValue::Numeric(EKV_DLC_DEFAULT),
        }
    }

    /// Defaults with an explicit geometry, transconductance factor and
    /// threshold.
    pub fn with_geometry(w: f64, l: f64, kp: f64, vto: f64) -> Self {
        let mut values = Self::new();
        values.w = ElemValue::Numeric(w);
        values.l = ElemValue::Numeric(l);
        values.kp = ElemValue::Numeric(kp);
        values.vto = ElemValue::Numeric(vto);
        values
    }
}

/// One registered MOSFET: enough metadata for the compiled operating-point
/// extractor to recover exact `g_m`, `g_ds`, `g_mb`, `g_m/I_D` and the
/// small-signal capacitances without re-deriving the model by hand.
#[derive(Clone, Debug)]
pub struct MosDeviceRecord {
    /// Instance name (`M1`, `m3`, ...).
    pub name: String,
    pub kind: MosKind,
    pub polarity: MosPolarity,
    /// Drain / gate / source / bulk nodes.
    pub d: NodeId,
    pub g: NodeId,
    pub s: NodeId,
    pub b: NodeId,
    /// Index of the channel-current entry in [`NonlinearNetlist::devices`].
    pub device: usize,
    /// Every charge entry that belongs to the device.
    pub charges: Vec<usize>,
    /// Gate / drain / source branch charge entries (intrinsic model).
    pub gate_charge: Option<usize>,
    pub drain_charge: Option<usize>,
    pub source_charge: Option<usize>,
    /// Whether the intrinsic channel charges exist (oxide capacitance known).
    pub channel_charge: bool,
    /// `i_f` at the operating point (`None` for level-1).
    pub inversion: Option<ExprId>,
    /// Polarity-normalized saturation voltage at the operating point.
    pub vdsat: Option<ExprId>,
    /// Smoothed gate overdrive (`None` for EKV, which uses `i_f`).
    pub overdrive: Option<ExprId>,
    /// `CGSO * W`, `CGDO * W`, `CGBO * L` (already scaled).
    pub cgso_w: ExprId,
    pub cgdo_w: ExprId,
    pub cgbo_l: ExprId,
    /// Channel width / length expressions.
    pub w: ExprId,
    pub l: ExprId,
}

impl MosDeviceRecord {
    /// Terminal conductances `(gm, gds, gmb)` from the model's own port
    /// partials.
    ///
    /// The EKV ports are `[(g, b), (s, b), (d, b)]`, so the gate and drain
    /// partials are directly `d[0]` / `d[2]` and the body term is the
    /// bulk-referenced sum `-(d[0] + d[1] + d[2])`. Reporting the *intrinsic*
    /// partials (rather than the assembled node column) keeps `g_mb = (n_eff -
    /// 1) g_m` exact even when a terminal is shorted to the bulk — the classic
    /// "source tied to bulk" bias, where the node column would lose the
    /// body term to the `cp == cn` cancellation.
    pub fn terminal_conductances(&self, d: &[f64]) -> (f64, f64, f64) {
        match self.kind {
            MosKind::Ekv => {
                let (dg, ds, dd) = (d[0], d[1], d[2]);
                (dg, dd, -(dg + ds + dd))
            }
            MosKind::Level1 => (d[0], d[1], 0.0),
        }
    }

    /// Terminal capacitances `(cgs, cgd, cgb, cds, cdg, cdd)` from the
    /// gate/drain charge port partials, with the same intrinsic
    /// (bulk-referenced) convention.
    ///
    /// The EKV charges carry the ports `[(g, b), (s, b), (d, b)]`, so
    /// `qg[j] = dQ_G/dport_j` and `qd[j] = dQ_D/dport_j`:
    ///
    /// ```text
    /// cgs = -dQ_G/dV_S = -qg[1]          cgd = -dQ_G/dV_D = -qg[2]
    /// cgb = -dQ_G/dV_B = qg[0]+qg[1]+qg[2]
    /// cds = -dQ_D/dV_S = -qd[1]          cdg = -dQ_D/dV_G = -qd[0]
    /// cdd = -dQ_D/dV_D = -qd[2]
    /// ```
    pub fn terminal_capacitances(&self, qg: &[f64], qd: &[f64]) -> [f64; 6] {
        match self.kind {
            MosKind::Ekv => [
                -qg[1],
                -qg[2],
                qg[0] + qg[1] + qg[2],
                -qd[1],
                -qd[0],
                -qd[2],
            ],
            MosKind::Level1 => [0.0; 6],
        }
    }

    /// Number of compiled per-device operating-point outputs:
    /// `[i_f, v_dsat, overdrive, CGSO*W, CGDO*W, CGBO*L]`.
    pub const OP_OUTPUTS: usize = 6;
    /// Index of `i_f` inside [`Self::OP_OUTPUTS`].
    pub const OP_INVERSION: usize = 0;
    /// Index of `V_dsat`.
    pub const OP_VDSAT: usize = 1;
    /// Index of the level-1 overdrive.
    pub const OP_OVERDRIVE: usize = 2;
    /// Index of `CGSO * W`.
    pub const OP_CGSO: usize = 3;
    /// Index of `CGDO * W`.
    pub const OP_CGDO: usize = 4;
    /// Index of `CGBO * L`.
    pub const OP_CGBO: usize = 5;
}

/// Exact small-signal operating point of one MOSFET.
///
/// Every quantity is produced by Zym's compiled analytical derivatives at the
/// converged DC operating point — no hand-written device equations. Currents
/// follow the SPICE sign convention (`I_D < 0` for a PMOS in normal
/// operation). The three conductances are the raw terminal derivatives
/// `d I_D / d V_G`, `d I_D / d V_D` and `d I_D / d V_B`: because the whole
/// channel current flips sign with the polarity, they are already
/// polarity-normalized and positive in normal operation for NMOS and PMOS
/// alike, with the exact EKV relation `g_mb = (n_eff - 1) g_m`.
#[derive(Clone, Debug)]
pub struct MosOpPoint {
    pub name: String,
    pub kind: MosKind,
    pub polarity: MosPolarity,
    /// Signed drain current (A), positive for an NMOS.
    pub id: f64,
    /// `V_GS`, `V_DS` and `V_SB` in the device's own polarity frame.
    pub vgs: f64,
    pub vds: f64,
    pub vsb: f64,
    /// `d I_D / d V_G` (S).
    pub gm: f64,
    /// `d I_D / d V_D` (S).
    pub gds: f64,
    /// `1 / g_ds` (`ohm`, infinite at zero output conductance).
    pub ro: f64,
    /// `d I_D / d V_B` (S), positive for both polarities.
    pub gmb: f64,
    /// `g_m / |I_D|` (`1/V`).
    pub gm_over_id: f64,
    /// `-d Q_G / d V_S` including `CGSO * W` (F).
    pub cgs: f64,
    /// `-d Q_G / d V_D` including `CGDO * W` (F).
    pub cgd: f64,
    /// `-d Q_G / d V_B` including `CGBO * L` (F).
    pub cgb: f64,
    /// `-d Q_D / d V_S`, the Ward-Dutton drain/source transcapacitance (F).
    pub cds: f64,
    /// `-d Q_D / d V_G`, the drain/gate transcapacitance (F).
    ///
    /// Together with [`Self::cds`] and [`Self::cdd`] this completes the drain
    /// row of the Ward-Dutton capacitance matrix (the bulk entry follows from
    /// charge conservation, `cdb = -(cdg + cds + cdd)`), so the hybrid-pi
    /// small-signal model built from the dictionary reproduces the compiled
    /// AC linearization exactly at every frequency.
    pub cdg: f64,
    /// `-d Q_D / d V_D`, the drain self-capacitance (F).
    pub cdd: f64,
    /// Forward inversion coefficient `i_f` (`None` for level-1 devices).
    pub inversion_coeff: Option<f64>,
    /// Operating region.
    pub region: MosRegion,
    /// Polarity-normalized saturation voltage (V).
    pub vdsat: f64,
}

impl Default for MosOpPoint {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: MosKind::Ekv,
            polarity: MosPolarity::Nmos,
            id: 0.0,
            vgs: 0.0,
            vds: 0.0,
            vsb: 0.0,
            gm: 0.0,
            gds: 0.0,
            ro: f64::INFINITY,
            gmb: 0.0,
            gm_over_id: 0.0,
            cgs: 0.0,
            cgd: 0.0,
            cgb: 0.0,
            cds: 0.0,
            cdg: 0.0,
            cdd: 0.0,
            inversion_coeff: None,
            region: MosRegion::Cutoff,
            vdsat: 0.0,
        }
    }
}

impl MosOpPoint {
    /// Suffix order of the flat dictionary export.
    pub const FLAT_FIELDS: [&'static str; 15] = [
        "id",
        "vgs",
        "vds",
        "vsb",
        "gm",
        "gds",
        "ro",
        "gmb",
        "gm_over_id",
        "cgs",
        "cgd",
        "cgb",
        "cds",
        "cdg",
        "cdd",
    ];

    /// Flat values in [`Self::FLAT_FIELDS`] order.
    pub fn flat_values(&self) -> [f64; 15] {
        [
            self.id,
            self.vgs,
            self.vds,
            self.vsb,
            self.gm,
            self.gds,
            self.ro,
            self.gmb,
            self.gm_over_id,
            self.cgs,
            self.cgd,
            self.cgb,
            self.cds,
            self.cdg,
            self.cdd,
        ]
    }

    /// Writes the flat 13-value row used by
    /// [`NonlinearDcPlan::mos_op_flat`](crate::NonlinearDcPlan::mos_op_flat).
    pub fn write_flat(&self, out: &mut [f64]) {
        for (slot, value) in out.iter_mut().zip(self.flat_values()) {
            *slot = value;
        }
    }

    /// `"M1_gm"`-style key for this point and field index.
    pub fn flat_key(&self, field: usize) -> String {
        format!("{}_{}", self.name, Self::FLAT_FIELDS[field])
    }
}

// ----------------------------------------------------------------------
// C-infinity helpers
// ----------------------------------------------------------------------

/// Overflow-free exact `softplus(u) = ln(1 + e^u)`.
///
/// Uses the algebraic identity
///
/// ```text
/// r = sqrt(u^2 + 1),  u_+ = (u + r)/2 > 0,  u_- = (u - r)/2 < 0
/// softplus(u) = u_+ + ln(e^-u_+ + e^u_-)
/// ```
///
/// which is exact for every finite `u` (because `u_+ + u_- = u`, the right
/// side is `ln(e^u_+ (e^-u_+ + e^u_-)) = ln(1 + e^u)`) while both exponents
/// stay strictly negative: `exp(-u_+) <= 1` and `exp(u_-) <= 1`, so the
/// argument of the logarithm always lies in `[1, 2]`. The value therefore
/// never overflows, never underflows to a zero logarithm and never loses the
/// `1 +` term, and its symbolic derivative is `sigmoid(u) = e^u/(1+e^u)`.
pub fn exact_softplus(arena: &zym_core::Arena, u: ExprId) -> ExprId {
    use zym_core::RegionKind;
    let k = RegionKind::Base;
    let one = arena.int(k, 1);
    let half = num(arena, 0.5);
    let r = arena.intern_fun(
        k,
        FunKind::Sqrt,
        &[arena.add(k, &[arena.mul(k, &[u, u]), one])],
    );
    let u_plus = arena.mul(k, &[half, arena.add(k, &[u, r])]);
    let u_minus = arena.mul(k, &[half, arena.sub(k, u, r)]);
    let neg_u_plus = arena.mul(k, &[num(arena, -1.0), u_plus]);
    let a = arena.intern_fun(k, FunKind::Exp, &[neg_u_plus]);
    let b = arena.intern_fun(k, FunKind::Exp, &[u_minus]);
    let sum = arena.add(k, &[a, b]);
    arena.add(k, &[u_plus, arena.intern_fun(k, FunKind::Log, &[sum])])
}

/// `f64` reference implementation of [`exact_softplus`].
pub fn softplus_f64(u: f64) -> f64 {
    if !u.is_finite() {
        return if u > 0.0 { u } else { 0.0 };
    }
    let r = (u * u + SOFTPLUS_D).sqrt();
    let u_plus = 0.5 * (u + r);
    let u_minus = 0.5 * (u - r);
    u_plus + ((-u_plus).exp() + u_minus.exp()).ln()
}

/// Interns one finite `f64` as an exact rational when possible and as a float
/// literal otherwise.
fn num(arena: &zym_core::Arena, value: f64) -> ExprId {
    use zym_core::{ExtKind, ExtNode, RegionKind};
    if value == 0.0 {
        return ExprId::ZERO;
    }
    if value == 1.0 {
        return ExprId::ONE;
    }
    if let Some((n, d)) = crate::netlist::rationalize_f64(value) {
        if d != 0 && n.abs() <= i64::MAX as i128 && d <= i64::MAX as i128 {
            let approx = n as f64 / d as f64;
            if (approx - value).abs() <= value.abs().max(1e-300) * 1e-15 {
                return arena.rat(RegionKind::Base, n as i64, d as i64);
            }
        }
    }
    arena.intern_ext(
        RegionKind::Base,
        ExtNode::with_aux_u64(ExtKind::Float, 0, value.to_bits()),
        &[],
    )
}

// ----------------------------------------------------------------------
// Netlist integration
// ----------------------------------------------------------------------

impl NonlinearNetlist {
    /// Interns a value-level [`EkvMosValues`] into [`EkvMosParams`].
    pub fn ekv_params(&mut self, values: &EkvMosValues) -> Result<EkvMosParams, CircuitError> {
        macro_rules! intern {
            ($field:ident) => {
                self.expr_from_value(values.$field.clone())?
            };
        }
        Ok(EkvMosParams {
            polarity: values.polarity,
            w: intern!(w),
            l: intern!(l),
            kp: intern!(kp),
            vto: intern!(vto),
            n: intern!(n),
            lambda: intern!(lambda),
            ut: intern!(ut),
            gamma: intern!(gamma),
            phi: intern!(phi),
            dvt: intern!(dvt),
            dbeta: intern!(dbeta),
            cox: intern!(cox),
            cgso: intern!(cgso),
            cgdo: intern!(cgdo),
            cgbo: intern!(cgbo),
            cbd: intern!(cbd),
            cbs: intern!(cbs),
            pb: intern!(pb),
            mj: intern!(mj),
            fc: intern!(fc),
            kf: intern!(kf),
            af: intern!(af),
            ef: values.ef,
            dibl: intern!(dibl),
            theta: intern!(theta),
            lambda_clm: intern!(lambda_clm),
            v_clm: intern!(v_clm),
            ntnoi: intern!(ntnoi),
            n0: intern!(n0),
            ucrit: intern!(ucrit),
            dl: intern!(dl),
            dlc: intern!(dlc),
        })
    }

    /// Interns and adds one EKV MOSFET in a single call.
    #[allow(clippy::too_many_arguments)]
    pub fn add_ekv_mos_values(
        &mut self,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        b: NodeId,
        values: &EkvMosValues,
    ) -> Result<usize, CircuitError> {
        let params = self.ekv_params(values)?;
        let device = self.add_ekv_mos(d, g, s, b, &params)?;
        // Retain the value-level card so the device-template collector can
        // build an equation signature and per-slot bindings later.
        self.ekv_values.push((device, values.clone()));
        Ok(device)
    }

    /// Registered MOSFETs in insertion order.
    pub fn mos_devices(&self) -> &[MosDeviceRecord] {
        &self.mos_devices
    }

    /// Names the most recently added MOSFET record of `device`.
    pub fn set_mos_name(&mut self, device: usize, name: &str) {
        if let Some(record) = self.mos_devices.iter_mut().find(|r| r.device == device) {
            record.name = name.to_string();
        }
    }

    /// Registers the metadata record of one MOSFET.
    pub(crate) fn push_mos_record(&mut self, record: MosDeviceRecord) {
        self.mos_devices.push(record);
    }

    /// Adds a four-terminal EKV MOSFET.
    ///
    /// The channel current is pushed from `d` to `s`; the three intrinsic
    /// charges, the overlap capacitors, the reverse-biased bulk junctions and
    /// the unified thermal/flicker noise source are attached in the same call.
    /// Returns the index of the channel-current entry.
    #[allow(clippy::too_many_arguments)]
    pub fn add_ekv_mos(
        &mut self,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        b: NodeId,
        params: &EkvMosParams,
    ) -> Result<usize, CircuitError> {
        let p = params;
        let sgn = self.const_id(p.polarity.sign());
        let zero = ExprId::ZERO;
        let one = ExprId::ONE;
        let two_ut = self.mul(self.const_id(2.0), p.ut);

        // ---- geometry, process and mismatch -----------------------------
        // Electrical channel lengths. `DL`/`DLC` are compile-time bypassed:
        // at their default the model uses `L` directly, so the expression
        // graph is bit-identical to C12d.
        let l_eff = if self.const_expr(p.dl) == Some(0.0) {
            p.l
        } else {
            self.add(
                self.smooth_pos_expr(self.sub(p.l, p.dl), DL_EPS_SQ),
                self.const_id(L_EFF_FLOOR),
            )
        };
        let l_eff_c = if self.const_expr(p.dlc) == Some(0.0) {
            p.l
        } else {
            self.add(
                self.smooth_pos_expr(self.sub(p.l, p.dlc), DL_EPS_SQ),
                self.const_id(L_EFF_FLOOR),
            )
        };
        let wl = self.div(p.w, l_eff);
        let beta = self.mul(self.mul(p.kp, wl), self.add(one, p.dbeta));
        let vt0 = self.add(p.vto, p.dvt);
        // Intrinsic gate capacitance uses the *capacitance* length; the
        // extrinsic overlaps below stay `CGSO * W` / `CGDO * W`.
        let cox_total = self.mul(self.mul(p.cox, p.w), l_eff_c);

        // ---- pinch-off voltage and effective slope factor -----------------
        // `gamma == 0` is a compile-time decision: the fast simplified form
        // uses the explicit slope factor `n`, the body-effect form derives
        // `n_eff` from `gamma` and `phi`. Both are exact within their regime.
        let gamma_is_zero = self.const_expr(p.gamma) == Some(0.0);
        let vgb = self.port_expr(0);
        let vsb = self.port_expr(1);
        let vdb = self.port_expr(2);
        let svgb = self.sub(self.mul(sgn, vgb), vt0);
        let vds = self.sub(vdb, vsb);
        // `sqrt(V_ds^2 + d^2) - d >= 0`: strictly even in `V_ds`, zero with
        // zero derivative at `V_ds = 0`. Shared by DIBL, both CLM terms and
        // (unchanged) the linear CLM knee, so hoisting it costs nothing.
        let vds_abs = self.sub(
            self.smooth_abs_expr(vds, VDS_KNEE_SQ),
            self.const_id(VDS_KNEE_SQ.sqrt()),
        );
        // `VT,eff = VT,stat - DIBL * |V_ds|`. Only the pinch-off sees it; the
        // linear depletion term of `Q_G` keeps `svgb` (the static threshold),
        // which is what keeps weak-inversion `C_gd` exactly zero while
        // `q_I / q_D / q_S` inherit the DIBL response and `Q_G + Q_D + Q_S +
        // Q_B == 0` still holds structurally.
        //
        // Sign: `VT,eff = VT,stat - DIBL * |V_ds|` lowers the threshold as the
        // drain rises, so `sgn*V_gb - VT,eff = svgb + DIBL * |V_ds|`. Getting
        // this backwards makes sub-threshold current *fall* with drain bias and
        // drives `g_ds` negative — the `g_ds > 0` invariant test catches it.
        let svgb_pinch = if self.const_expr(p.dibl) == Some(0.0) {
            svgb
        } else {
            self.add(svgb, self.mul(p.dibl, vds_abs))
        };
        let (vpinch, n_eff) = if gamma_is_zero {
            (self.div(svgb_pinch, p.n), p.n)
        } else {
            let phi_pos = self.smooth_abs_expr(p.phi, 0.0);
            let vg_prime = self.add(
                svgb_pinch,
                self.add(p.phi, self.mul(p.gamma, self.sqrt_expr(phi_pos))),
            );
            let vg_pos = self.smooth_pos_expr(vg_prime, PINCH_EPS_SQ);
            let half_gamma = self.mul(self.const_id(0.5), p.gamma);
            let half_gamma_sq = self.mul(half_gamma, half_gamma);
            let body = self.mul(
                p.gamma,
                self.sub(self.sqrt_expr(self.add(vg_pos, half_gamma_sq)), half_gamma),
            );
            let vp = self.sub(self.sub(vg_prime, p.phi), body);
            let vp_phi = self.add(vp, p.phi);
            // `sqrt(max(V_P + PHI, 0))`. `smooth_pos_expr(x, eps^2)` already *is*
            // `0.5 * (x + sqrt(x^2 + eps^2))`, i.e. the smooth positive part, so
            // writing `0.5 * (x + smooth_pos(x))` applies the formula twice: for
            // `V_P + PHI < 0` it evaluates to `0.5 * x`, which is negative, and
            // the square root goes imaginary. `V_P + PHI` is negative for any
            // device biased below threshold, i.e. in every switching transient,
            // so that mix-up turns the whole waveform into NaN.
            let denom = self.sqrt_expr(self.smooth_pos_expr(vp_phi, PINCH_EPS_SQ));
            // `n_eff = n0 + gamma / (2 sqrt(V_P + PHI))`. `n0` defaults to the
            // literal one, so the pre-C12f expression graph is unchanged.
            let n0 = if self.const_expr(p.n0) == Some(1.0) {
                one
            } else {
                p.n0
            };
            let raw = self.add(n0, self.div(self.mul(self.const_id(0.5), p.gamma), denom));
            (vp, self.smooth_min(raw, self.const_id(N_EFF_MAX), 1e-3))
        };

        // ---- currents -----------------------------------------------------
        let ut_sq = self.mul(p.ut, p.ut);
        let ispec = self.mul(self.mul(self.const_id(2.0), n_eff), self.mul(beta, ut_sq));
        let vf = self.div(self.sub(vpinch, self.mul(sgn, vsb)), two_ut);
        let vr = self.div(self.sub(vpinch, self.mul(sgn, vdb)), two_ut);
        let spf = exact_softplus(self.arena(), vf);
        let spr = exact_softplus(self.arena(), vr);
        let ifwd = self.mul(spf, spf);
        let irev = self.mul(spr, spr);

        // ---- EKV 2.6/3.0 velocity saturation (charge based) ---------------
        //
        // `q_f = sqrt(i_f + 1/4) - 1/2` and `q_r` likewise are the normalized
        // inversion charges at the source and drain; `x_f`/`x_r` are their
        // `q + 1/2` forms, reused by the Ward-Dutton charges below.
        let quarter = self.const_id(0.25);
        let half = self.const_id(0.5);
        let xf = self.sqrt_expr(self.add(quarter, ifwd));
        let xr = self.sqrt_expr(self.add(quarter, irev));
        let has_ucrit = self.const_expr(p.ucrit) != Some(0.0);
        // Returns `(i_ds, x_f, x_r, v_dsat, v_clm_input)`.
        let (i_ds, xf_c, xr_c, vdsat, vds_clm) = if has_ucrit {
            let qf = self.sub(xf, half);
            let qr = self.sub(xr, half);
            // Scale-invariant smooth charge difference: exactly zero at
            // `V_ds = 0` (sqrt(e^2) - e == 0 in IEEE) and C-infinity in deep
            // weak inversion, where `q ~ 1e-12`.
            let dq = self.sub(qf, qr);
            let eps_q = self.add(
                self.mul(self.const_id(VS_EPS_Q_REL), self.add(qf, qr)),
                self.const_id(VS_EPS_Q_FLOOR),
            );
            let u_abs = self.sub(
                self.sqrt_expr(self.add(self.mul(dq, dq), self.mul(eps_q, eps_q))),
                eps_q,
            );
            let q_max = self.mul(half, self.add(self.add(qf, qr), u_abs));
            // `U_crit,safe = sqrt(U_crit^2 + 1)`: a positive numeric constant
            // folds to a literal, anything else is guarded symbolically.
            let u_safe = match self.const_expr(p.ucrit) {
                Some(c) if c > 0.0 => self.const_id((c * c + 1.0).sqrt()),
                _ => self.sqrt_expr(self.add(self.mul(p.ucrit, p.ucrit), one)),
            };
            // `lambda_c = 2 U_T / lscale` with `lscale = U_crit,safe L_eff`.
            // Everything below touches it only through the *linear* denominator
            // `den = lscale + 2 U_T u_abs`:
            //
            //   i_vs  = dq (2 q_max + 1 - u_abs) lscale / den
            //   1 - rho_q = 2 U_T u_abs / den
            //
            // i.e. the EKV 3.0 velocity-saturation current with the charge
            // clamp *flattened*: `rho_q = lscale / den` is a smooth excess with
            // no radical of its own. The whole block therefore contains exactly
            // one `sqrt` -- the `u_abs` the charge difference already needs --
            // instead of a radical inside a radical. That is what keeps
            // `ucrit`'s symbolic Hessian small enough to compile a 13-variable
            // op-amp in seconds (Batch C12f-fix: 13 s -> < 1 s per device).
            let lscale = self.mul(u_safe, l_eff);
            let den = self.add(lscale, self.mul(two_ut, u_abs));
            // `2 q_max + 1 - u_abs` is *exactly* `q_f + q_r + 1` (because
            // `2 q_max = q_f + q_r + u_abs`), so the numerator never needs
            // `q_max` and `u_abs` only survives in the denominator (and in
            // `u_sat` below). Fewer distinct large subexpressions in the
            // numerator is what keeps the second-order Hessian small.
            //
            // At `V_ds = 0` (`dq = u_abs = 0`) the current is exactly zero and
            // its derivative is the un-degraded linear conductance; in forward
            // saturation (`q_r -> 0`, `dq = u_abs = q_max = q_f`) it reduces to
            // `q_f / (1 + lambda_c q_f)`, the EKV 3.0 limit. Numerator and
            // denominator both rise as `V_ds` rises, so `g_ds > 0` everywhere
            // and the reverse branch is an exact mirror.
            let i_num = self.mul(self.mul(dq, self.add(self.add(qf, qr), one)), lscale);
            let i_vs = self.div(i_num, den);
            // Velocity-saturated Ward-Dutton charges: `rho_q` is the smooth
            // saturation excess, `1` at `V_ds = 0` (so the charges reduce to
            // `q_f`/`q_r`) and towards `0` in hard saturation, where the
            // drain-side inversion charge collapses. The terminal charges are
            // still built from one consistent `(x_f, x_r)` pair, so
            // `Q_G + Q_D + Q_S + Q_B == 0` holds structurally rather than by
            // cancellation.
            let one_minus_rho = self.div(self.mul(two_ut, u_abs), den);
            let qf_eff = self.add(
                qf,
                self.mul(self.mul(half, self.sub(u_abs, dq)), one_minus_rho),
            );
            let qr_eff = self.add(
                qr,
                self.mul(self.mul(half, self.add(u_abs, dq)), one_minus_rho),
            );
            // Velocity-saturated pinch-off: `2 U_T u_sat + 4 U_T` with
            // `u_sat = q_max / (1 + lambda_c (1 + q_max))`, one division and no
            // radical.
            let num_s = self.mul(q_max, lscale);
            let den_s = self.add(lscale, self.mul(two_ut, self.add(one, q_max)));
            let u_sat = self.div(num_s, den_s);
            let vdsat = self.add(
                self.mul(two_ut, u_sat),
                self.mul(self.const_id(2.0), two_ut),
            );
            // Channel-length modulation is evaluated on the *excess* over
            // `V_dsat` only. `v_clm_in(0) == 0` identically (the two smooth
            // positive parts cancel) and it stays ~0 through the linear region,
            // so the CLM term no longer has to trade linear-region accuracy
            // against the saturation slope.
            let eps_sq = self.mul(two_ut, two_ut);
            let above = self.smooth_pos_sq(self.sub(vds_abs, vdsat), eps_sq);
            let below = self.smooth_pos_sq(self.mul(self.const_id(-1.0), vdsat), eps_sq);
            let v_clm_in = self.sub(above, below);
            (
                i_vs,
                self.add(qf_eff, half),
                self.add(qr_eff, half),
                vdsat,
                v_clm_in,
            )
        } else {
            let vdsat = self.mul(
                self.mul(two_ut, n_eff),
                self.sqrt_expr(self.add(ifwd, quarter)),
            );
            (self.sub(ifwd, irev), xf, xr, vdsat, vds_abs)
        };

        // Linear CLM. `lambda == 0` collapses to the constant `1`, exactly as
        // before C12d.
        let mut clm = self.add(one, self.mul(p.lambda, vds_clm));
        // Concave logarithmic CLM on top: `LAMBDA_CLM * ln(1 + |V_ds| / V_CLM)`.
        // Strictly increasing in `|V_ds|` with a vanishing slope, so it adds a
        // strictly positive `g_ds` that flattens with drain bias like `PCLM`.
        if self.const_expr(p.lambda_clm) != Some(0.0) {
            // `V_CLM_safe`: a positive numeric constant is used directly, as
            // specified; anything else is guarded so the denominator never
            // reaches zero.
            let numeric = self.const_expr(p.v_clm);
            let ratio = match numeric {
                Some(c) if c > 0.0 => self.div(vds_clm, p.v_clm),
                other => {
                    let (safe, safe_sq) = match other {
                        Some(c) => (
                            self.const_id((c * c + V_CLM_EPS_SQ).sqrt()),
                            self.const_id(c * c + V_CLM_EPS_SQ),
                        ),
                        None => (
                            self.sqrt_expr(
                                self.add(self.mul(p.v_clm, p.v_clm), self.const_id(V_CLM_EPS_SQ)),
                            ),
                            self.add(self.mul(p.v_clm, p.v_clm), self.const_id(V_CLM_EPS_SQ)),
                        ),
                    };
                    // `|V_ds| / V_CLM_safe` rationalised as
                    // `|V_ds| * V_CLM_safe / (V_CLM^2 + eps)`. The identity is
                    // exact (the denominator *is* `V_CLM_safe^2`). Canonicity no
                    // longer needs it -- Batch C12e fixed the `mul` splice that
                    // rejected a `pow(Mul(..))` factor, and
                    // `c12d_lambda_clm_vclm_shape_and_direct_division` pins the
                    // direct form as canonical -- but keeping the square root
                    // multiplicative leaves one fewer reciprocal in every second
                    // derivative that the coupled-AC and noise Hessians build.
                    self.div(self.mul(vds_clm, safe), safe_sq)
                }
            };
            let arg = self.add(one, ratio);
            clm = self.add(clm, self.mul(p.lambda_clm, self.fun(FunKind::Log, arg)));
        }
        // Symmetric mobility degradation / velocity saturation. Reuses the
        // softplus values already computed for the forward and reverse
        // inversion levels, so no extra `exp` / `ln` is emitted at all.
        //
        // `V_mob = n_eff U_T (sp(V_f) + sp(V_r))` is even in `V_ds`, so
        // `f_mob` is exactly `D <-> S` symmetric; it tends to `1` in weak
        // inversion and reduces to `1 / (1 + THETA (V_gs - V_T))` in strong
        // inversion. Because `V_mob` *decreases* as `V_ds` grows, `f_mob`
        // increases, which is a strictly positive `g_ds` contribution.
        let mut current = self.mul(self.mul(self.mul(sgn, ispec), i_ds), clm);
        if self.const_expr(p.theta) != Some(0.0) {
            let v_mob = self.mul(self.mul(n_eff, p.ut), self.add(spf, spr));
            let f_mob = self.div(one, self.add(one, self.mul(p.theta, v_mob)));
            current = self.mul(current, f_mob);
        }
        let ports = [(g, b), (s, b), (d, b)];
        let device = self.add_nonlinear_current(d, s, &ports, current);

        // ---- normalized inversion charge (shared with the noise law) ------
        // Uses the velocity-saturated `x_f`/`x_r` when `UCRIT > 0`, so the
        // normalized charge, the Ward-Dutton polynomials and the thermal-noise
        // law all see the same charge distribution.
        let sx = self.add(xf_c, xr_c);
        let xf2 = self.mul(xf_c, xf_c);
        let xr2 = self.mul(xr_c, xr_c);
        let xfxr = self.mul(xf_c, xr_c);
        let q_i = self.sub(
            self.mul(
                self.const_id(2.0 / 3.0),
                self.div(self.add(self.add(xf2, xfxr), xr2), sx),
            ),
            self.const_id(0.5),
        );

        // ---- Ward-Dutton charges -----------------------------------------
        let mut charges = Vec::new();
        let (mut gate_charge, mut drain_charge, mut source_charge) = (None, None, None);
        let has_charge = self.const_expr(p.cox) != Some(0.0);
        if has_charge {
            let sx2 = self.mul(sx, sx);
            let xf3 = self.mul(xf2, xf_c);
            let xr3 = self.mul(xr2, xr_c);
            let xf2xr = self.mul(xf2, xr_c);
            let xfxr2 = self.mul(xfxr, xr_c);
            let num_d = self.add(
                self.add(
                    self.add(
                        self.mul(self.const_id(2.0), xf3),
                        self.mul(self.const_id(4.0), xf2xr),
                    ),
                    self.mul(self.const_id(6.0), xfxr2),
                ),
                self.mul(self.const_id(3.0), xr3),
            );
            let num_s = self.add(
                self.add(
                    self.add(
                        self.mul(self.const_id(3.0), xf3),
                        self.mul(self.const_id(6.0), xf2xr),
                    ),
                    self.mul(self.const_id(4.0), xfxr2),
                ),
                self.mul(self.const_id(2.0), xr3),
            );
            let scale = self.const_id(2.0 / 15.0);
            let q_d = self.sub(self.mul(scale, self.div(num_d, sx2)), quarter);
            let q_s = self.sub(self.mul(scale, self.div(num_s, sx2)), quarter);
            let q0 = self.mul(self.mul(two_ut, n_eff), cox_total);
            let inv_n = self.div(one, n_eff);
            let n_minus_1 = self.sub(n_eff, one);
            let q_g = self.mul(
                sgn,
                self.add(
                    self.mul(self.mul(cox_total, self.div(n_minus_1, n_eff)), svgb),
                    self.mul(inv_n, self.mul(q0, q_i)),
                ),
            );
            let neg_s = self.mul(sgn, self.const_id(-1.0));
            let q_d = self.mul(neg_s, self.mul(q0, q_d));
            let q_s = self.mul(neg_s, self.mul(q0, q_s));
            gate_charge = Some(self.add_nonlinear_charge(g, b, &ports, q_g));
            drain_charge = Some(self.add_nonlinear_charge(d, b, &ports, q_d));
            source_charge = Some(self.add_nonlinear_charge(s, b, &ports, q_s));
            charges.extend([
                gate_charge.expect("gate charge"),
                drain_charge.expect("drain charge"),
                source_charge.expect("source charge"),
            ]);
        }

        // ---- extrinsic overlap and bulk junction capacitances -------------
        let (mut cgso_w, mut cgdo_w, mut cgbo_l) = (zero, zero, zero);
        if self.const_expr(p.cgso) != Some(0.0) {
            cgso_w = self.mul(p.cgso, p.w);
            self.add_capacitor(g, s, cgso_w);
        }
        if self.const_expr(p.cgdo) != Some(0.0) {
            cgdo_w = self.mul(p.cgdo, p.w);
            self.add_capacitor(g, d, cgdo_w);
        }
        if self.const_expr(p.cgbo) != Some(0.0) {
            cgbo_l = self.mul(p.cgbo, p.l);
            self.add_capacitor(g, b, cgbo_l);
        }
        // Reverse-biased junctions: bulk -> drain / source for an NMOS
        // (p-body anode), drain / source -> bulk for a PMOS.
        let ((cbd_p, cbd_n), (cbs_p, cbs_n)) = if p.polarity.is_pmos() {
            ((d, b), (s, b))
        } else {
            ((b, d), (b, s))
        };
        if self.const_expr(p.cbd) != Some(0.0) {
            let index = self.add_junction_cap(cbd_p, cbd_n, p.cbd, p.pb, p.mj, p.fc)?;
            charges.push(index);
        }
        if self.const_expr(p.cbs) != Some(0.0) {
            let index = self.add_junction_cap(cbs_p, cbs_n, p.cbs, p.pb, p.mj, p.fc)?;
            charges.push(index);
        }

        // ---- unified all-region noise -------------------------------------
        // `S_th = 4 k T (I_S / U_T) q_I` reproduces shot noise in weak
        // inversion, `8/3 n k T g_m` in strong-inversion saturation and
        // `4 k T g_ds0` at V_ds = 0 with one smooth expression.
        let kt = crate::noise::BOLTZMANN * crate::noise::default_temp_k();
        let thermal = self.mul(
            self.mul(self.const_id(4.0 * kt), self.div(ispec, p.ut)),
            q_i,
        );
        // Short-channel thermal-noise excess. `NTNOI == 1` keeps the exact
        // textbook expression graph (and therefore the exact shot /
        // `8/3 n k T g_m` / `4 k T g_ds0` limits).
        let thermal = if self.const_expr(p.ntnoi) == Some(EKV_NTNOI_DEFAULT) {
            thermal
        } else {
            self.mul(p.ntnoi, thermal)
        };
        let flicker = if self.const_expr(p.kf) != Some(0.0) {
            let abs_id = self.smooth_abs_expr(current, 1e-30);
            // `COX W L` is the EKV/SPICE flicker normalizer; with the charge
            // model disabled there is no oxide data, so the raw coefficient is
            // used unchanged.
            let denom = if has_charge { cox_total } else { one };
            self.div(self.mul(p.kf, self.pow(abs_id, p.af)), denom)
        } else {
            zero
        };
        let noise_name = format!("m{device}");
        let noise_index = self.add_noise_source(d, s, &ports, thermal, flicker, p.ef, &noise_name);
        // Tag the source with its device so the template engine can serve its
        // PSD partials from one shape body instead of one tree per device.
        if let Some(spec) = self.noise_sources_mut().get_mut(noise_index) {
            spec.device = Some(device);
        }

        // ---- operating-point metadata -------------------------------------
        // `vdsat` carries the velocity-saturated pinch-off when `UCRIT > 0`.
        self.push_mos_record(MosDeviceRecord {
            name: format!("m{device}"),
            kind: MosKind::Ekv,
            polarity: p.polarity,
            d,
            g,
            s,
            b,
            device,
            charges,
            gate_charge,
            drain_charge,
            source_charge,
            channel_charge: gate_charge.is_some(),
            inversion: Some(ifwd),
            vdsat: Some(vdsat),
            overdrive: None,
            cgso_w,
            cgdo_w,
            cgbo_l,
            w: p.w,
            l: p.l,
        });
        Ok(device)
    }
}

// ----------------------------------------------------------------------
// Equation-signature templates (Batch C12h)
// ----------------------------------------------------------------------

impl NonlinearNetlist {
    /// Builds one EKV device whose every model/geometry/mismatch parameter is a
    /// *placeholder symbol*, so the resulting AST depends only on the equation
    /// shape and not on any card value.
    ///
    /// The device is added to `self` (a scratch netlist owned by the template
    /// compiler) with terminals `(d, g, s, b)` supplied by the caller. Slot `k`
    /// of [`crate::device_template::ekv_slot`] is interned as the symbol
    /// `__zym_tpl_s<k>`; the resulting `current` expression and charge list are
    /// returned so the caller can move them into the real netlist's arena.
    /// The intrinsic channel charges `(gate, drain, source)` of the template
    /// device, in the order `MosDeviceRecord` registers them.
    ///
    /// `NoisePlan` contracts the *charge* transcapacitance of every intrinsic
    /// terminal, so all three must be differentiated — only differentiating the
    /// gate charge silently drops two thirds of the charge-Hessian term.
    pub(crate) fn intrinsic_charges_of(&self) -> Vec<(usize, ExprId)> {
        let Some(record) = self.mos_devices.last() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for idx in [
            record.gate_charge,
            record.drain_charge,
            record.source_charge,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(charge) = self.charges().get(idx) {
                out.push((idx, charge.charge));
            }
        }
        out
    }

    pub(crate) fn add_ekv_mos_template(
        &mut self,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        b: NodeId,
        polarity: MosPolarity,
        features: u32,
    ) -> Result<EkvTemplateBody, CircuitError> {
        use crate::device_template::{ekv_slot as S, feature, slot_symbol};
        let sym = |k: usize| ElemValue::Sym(slot_symbol(self.arena(), k));
        let zero = ElemValue::Numeric(0.0);
        let one = ElemValue::Numeric(1.0);

        // Feature-bypass decisions come from the KEY, never from a card value:
        // every instance sharing this template has the same bypass shape, so
        // the default AST (and therefore the C12d/C12f fast paths) still holds.
        let has = |f: u32| features & f != 0;
        let mut values = EkvMosValues::new();
        values.polarity = polarity;
        values.w = sym(S::W);
        values.l = sym(S::L);
        values.kp = sym(S::KP);
        values.vto = sym(S::VTO);
        values.n = sym(S::N);
        values.lambda = sym(S::LAMBDA);
        values.ut = sym(S::UT);
        values.gamma = if has(feature::HAS_BODY) {
            sym(S::GAMMA)
        } else {
            zero.clone()
        };
        values.phi = sym(S::PHI);
        values.dvt = sym(S::DVT);
        values.dbeta = sym(S::DBETA);
        values.cox = if has(feature::HAS_CHARGE) {
            sym(S::COX)
        } else {
            zero.clone()
        };
        values.cgso = sym(S::CGSO);
        values.cgdo = sym(S::CGDO);
        values.cgbo = sym(S::CGBO);
        values.cbd = sym(S::CBD);
        values.cbs = sym(S::CBS);
        values.pb = sym(S::PB);
        values.mj = sym(S::MJ);
        values.fc = sym(S::FC);
        values.kf = if has(feature::HAS_FLICKER) {
            sym(S::KF)
        } else {
            zero.clone()
        };
        values.af = sym(S::AF);
        values.ef = 1.0;
        values.dibl = if has(feature::HAS_DIBL) {
            sym(S::DIBL)
        } else {
            zero.clone()
        };
        values.theta = if has(feature::HAS_THETA) {
            sym(S::THETA)
        } else {
            zero.clone()
        };
        values.lambda_clm = if has(feature::HAS_CLM) {
            sym(S::LAMBDA_CLM)
        } else {
            zero.clone()
        };
        values.v_clm = sym(S::V_CLM);
        values.ntnoi = if has(feature::HAS_NTNOI) {
            sym(S::NTNOI)
        } else {
            one.clone()
        };
        values.n0 = if has(feature::HAS_N0) {
            sym(S::N0)
        } else {
            one
        };
        values.ucrit = if has(feature::HAS_UCRIT) {
            sym(S::UCRIT)
        } else {
            zero.clone()
        };
        values.dl = if has(feature::HAS_DL) {
            sym(S::DL)
        } else {
            zero.clone()
        };
        values.dlc = if has(feature::HAS_DLC) {
            sym(S::DLC)
        } else {
            zero
        };

        let device = self.add_ekv_mos_values(d, g, s, b, &values)?;
        let current = self.devices()[device].current;
        let _ = device;
        Ok(EkvTemplateBody { current })
    }
}

/// One templated EKV device, as built inside the scratch netlist.
pub(crate) struct EkvTemplateBody {
    /// The slot-parameterized channel-current expression.
    pub current: ExprId,
}
