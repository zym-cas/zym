//! Equation-signature device templating.
//!
//! # Why this module exists
//!
//! Every differentiable plan in this crate (`NonlinearDcPlan`,
//! `CoupledDcAcAdjointPlan`, `NoisePlan`, `NonlinearTransientPlan`,
//! `HarmonicBalancePlan`) fuses the *whole* circuit into one
//! [`zym_jit::FlatProgram`]. That works because the arena interns identical
//! subtrees, but a device's expression tree is only identical when every one of
//! its ~34 parameter slots is *literally the same expression*. Two MOSFETs that
//! differ in a single numeric card entry (`VTO = 0.35` vs `0.36`) therefore
//! produce two disjoint trees, and the fused programme carries both.
//!
//! The cost is linear in devices for the forward programme (about 490 SSA ops
//! per EKV device) but the coupled DC→AC plan also compiles every *second*
//! derivative: `d²I/dV_j dV_l` and `d²I/dV_j dp` for **every global parameter**
//! `p`. Those partials are large (a single `d²I/dV dV` entry is several hundred
//! SSA ops), so the fused programme overflows `zym_jit`'s 16-bit SSA space at
//! roughly 16 devices — independent of how many parameters exist, and
//! independent of whether the cards are identical. Measured on this tree:
//!
//! ```text
//! n=  8 distinct cards, 1 param   -> OK
//! n= 16 distinct cards, 1 param   -> 65536 SSA ops (overflow)
//! n= 32 distinct cards, 1 param   -> 65536 SSA ops (overflow)
//! ```
//!
//! # What templating changes
//!
//! A [`DeviceTemplate`] describes one device family as a function of *local
//! input slots* — port voltages plus every model, geometry and mismatch value
//! ([:`N_SLOTS`] of them). The expression is built **once**, using one
//! placeholder symbol per slot, so its AST is shared by every instance that has
//! the same equation *shape* (its [`DeviceTemplateKey`]). Each instance then
//! differs only in its [`ParamBinding`]s — a constant, a global parameter, or
//! an affine map of one — which are resolved into a small SoA buffer at
//! evaluation time instead of being baked into the AST.
//!
//! Because the number of distinct templates is bounded by the *equation
//! shapes* actually present (in practice one or two per device family, no
//! matter how many flavors a chip mixes), the compiled programme size becomes
//! independent of transistor count, and the expensive second-order partials are
//! computed once per shape rather than once per instance.
//!
//! The chain rule for a parameter shared by many instances is
//! `dI/dp = Σ_i (dI_i/dslot) · (dslot/dp)`, and `ParamBinding` supplies exactly
//! the `dslot/dp` factor: `Const` contributes nothing, `Global` contributes
//! `1`, and `Affine { scale, .. }` contributes `scale`. That is what removes
//! the `O(N_dev × M_param)` blowup while keeping per-instance mismatch
//! parameters (`dvt_1 .. dvt_N`) exact.

use std::collections::HashMap;

use zym_core::{Arena, ExprId, SymbolId};

use crate::netlist::ElemValue;

// ---------------------------------------------------------------------------
// Local slot layout
// ---------------------------------------------------------------------------

/// Local parameter slots of an EKV MOSFET template.
///
/// The order is part of the compiled layout, so it must stay stable. Every
/// entry is a *numeric input*: the template AST reads it through a placeholder
/// symbol and never sees a card value.
pub mod ekv_slot {
    /// `W` (m).
    pub const W: usize = 0;
    /// `L` (m).
    pub const L: usize = 1;
    /// `KP` (`A/V^2`).
    pub const KP: usize = 2;
    /// `|V_T0|` (V).
    pub const VTO: usize = 3;
    /// `N` (slope factor).
    pub const N: usize = 4;
    /// `LAMBDA` (`1/V`).
    pub const LAMBDA: usize = 5;
    /// `U_T` (V).
    pub const UT: usize = 6;
    /// `GAMMA` (`sqrt(V)`).
    pub const GAMMA: usize = 7;
    /// `PHI` (V).
    pub const PHI: usize = 8;
    /// `DVT` (V), the Pelgrom threshold offset.
    pub const DVT: usize = 9;
    /// `DBETA` (relative).
    pub const DBETA: usize = 10;
    /// `C_OX` (`F/m^2`).
    pub const COX: usize = 11;
    /// `CGSO` (`F/m`).
    pub const CGSO: usize = 12;
    /// `CGDO` (`F/m`).
    pub const CGDO: usize = 13;
    /// `CGBO` (`F/m`).
    pub const CGBO: usize = 14;
    /// `CBD` (F).
    pub const CBD: usize = 15;
    /// `CBS` (F).
    pub const CBS: usize = 16;
    /// `PB` (V).
    pub const PB: usize = 17;
    /// `MJ`.
    pub const MJ: usize = 18;
    /// `FC`.
    pub const FC: usize = 19;
    /// `KF`.
    pub const KF: usize = 20;
    /// `AF`.
    pub const AF: usize = 21;
    /// `DIBL` (`V/V`).
    pub const DIBL: usize = 22;
    /// `THETA` (`1/V`).
    pub const THETA: usize = 23;
    /// `LAMBDA_CLM`.
    pub const LAMBDA_CLM: usize = 24;
    /// `V_CLM` (V).
    pub const V_CLM: usize = 25;
    /// `NTNOI`.
    pub const NTNOI: usize = 26;
    /// `N0`.
    pub const N0: usize = 27;
    /// `UCRIT` (`V/m`).
    pub const UCRIT: usize = 28;
    /// `DL` (m).
    pub const DL: usize = 29;
    /// `DLC` (m).
    pub const DLC: usize = 30;
    /// `EF` (flicker exponent; noise-only, but part of the shape).
    pub const EF: usize = 31;
    /// `SIGN` (`+1` NMOS, `-1` PMOS), so one template serves both polarities.
    pub const SIGN: usize = 32;

    /// Number of local slots.
    pub const COUNT: usize = 33;

    /// Human-readable slot names, indexed by slot.
    pub const NAMES: [&str; COUNT] = [
        "W",
        "L",
        "KP",
        "VTO",
        "N",
        "LAMBDA",
        "UT",
        "GAMMA",
        "PHI",
        "DVT",
        "DBETA",
        "COX",
        "CGSO",
        "CGDO",
        "CGBO",
        "CBD",
        "CBS",
        "PB",
        "MJ",
        "FC",
        "KF",
        "AF",
        "DIBL",
        "THETA",
        "LAMBDA_CLM",
        "V_CLM",
        "NTNOI",
        "N0",
        "UCRIT",
        "DL",
        "DLC",
        "EF",
        "SIGN",
    ];
}

/// Local slots of the level-1 MOSFET template.
pub mod level1_slot {
    /// `BETA` (`A/V^2`).
    pub const BETA: usize = 0;
    /// `V_TH` (V).
    pub const VTH: usize = 1;
    /// `LAMBDA` (`1/V`).
    pub const LAMBDA: usize = 2;
    /// `V_SMOOTH` (V).
    pub const V_SMOOTH: usize = 3;
    /// `SIGN` (`+1` / `-1`).
    pub const SIGN: usize = 4;

    /// Number of local slots.
    pub const COUNT: usize = 5;

    /// Human-readable slot names.
    pub const NAMES: [&str; COUNT] = ["BETA", "VTH", "LAMBDA", "V_SMOOTH", "SIGN"];
}

// ---------------------------------------------------------------------------
// Feature mask
// ---------------------------------------------------------------------------

/// Structural features that change the equation *shape*.
///
/// These are the only things that can split one device family into two
/// templates. Everything else — card values, geometry, polarity, mismatch —
/// is a local slot and never affects the key.
pub mod feature {
    /// `COX > 0`: the Ward–Dutton channel charge exists.
    pub const HAS_CHARGE: u32 = 1 << 0;
    /// `GAMMA != 0`: the full body-effect (bulk-charge) EKV form.
    pub const HAS_BODY: u32 = 1 << 1;
    /// `DIBL != 0`.
    pub const HAS_DIBL: u32 = 1 << 2;
    /// `THETA != 0`.
    pub const HAS_THETA: u32 = 1 << 3;
    /// `LAMBDA_CLM != 0`.
    pub const HAS_CLM: u32 = 1 << 4;
    /// `UCRIT` finite (velocity-saturated pinch-off).
    pub const HAS_UCRIT: u32 = 1 << 5;
    /// `DL != 0`.
    pub const HAS_DL: u32 = 1 << 6;
    /// `DLC != 0`.
    pub const HAS_DLC: u32 = 1 << 7;
    /// `KF != 0`: flicker noise exists.
    pub const HAS_FLICKER: u32 = 1 << 8;
    /// `NTNOI != 1`.
    pub const HAS_NTNOI: u32 = 1 << 9;
    /// `N0 != 1`.
    pub const HAS_N0: u32 = 1 << 10;
    /// The device carries at least one non-`Const` local binding.
    pub const IS_PARAMETRIC: u32 = 1 << 11;
}

// ---------------------------------------------------------------------------
// Per-instance parameter binding
// ---------------------------------------------------------------------------

/// How one local slot of one instance resolves at evaluation time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamBinding {
    /// A fixed numeric value from the model card or geometry.
    Const(f64),
    /// The global netlist parameter `p[param]`.
    Global(u32),
    /// `scale * p[param] + offset`.
    Affine { param: u32, scale: f64, offset: f64 },
}

impl ParamBinding {
    /// Resolves the binding against a corner's parameter vector.
    #[inline(always)]
    pub fn resolve(&self, params: &[f64]) -> f64 {
        match *self {
            ParamBinding::Const(c) => c,
            ParamBinding::Global(p) => params[p as usize],
            ParamBinding::Affine {
                param,
                scale,
                offset,
            } => scale * params[param as usize] + offset,
        }
    }

    /// `d(slot)/d(p)`, or `None` when the slot is constant.
    #[inline(always)]
    pub fn param_derivative(&self) -> Option<(u32, f64)> {
        match *self {
            ParamBinding::Const(_) => None,
            ParamBinding::Global(p) => Some((p, 1.0)),
            ParamBinding::Affine { param, scale, .. } => Some((param, scale)),
        }
    }

    /// Whether the slot is a compile-time constant.
    #[inline(always)]
    pub fn is_const(&self) -> bool {
        matches!(self, ParamBinding::Const(_))
    }
}

/// Recognises the affine forms `c`, `p`, `a*p`, `p/a`, `p + c`, `c - p`.
///
/// Returns `None` for anything else, which makes the caller fall back to the
/// existing inline per-device expression path so arbitrary user expressions
/// keep their exact current behaviour.
pub fn extract_affine_binding(
    arena: &Arena,
    expr: ExprId,
    param_lookup: &HashMap<u32, usize>,
) -> Option<ParamBinding> {
    if expr == ExprId::ZERO {
        return Some(ParamBinding::Const(0.0));
    }
    match try_affine(arena, expr, param_lookup) {
        Some(Some(b)) => Some(b),
        Some(None) => None,
        None => zym_jit::eval_f64(arena, expr)
            .ok()
            .filter(|v| v.is_finite())
            .map(ParamBinding::Const),
    }
}

/// `Some(Some(binding))` for an affine form, `Some(None)` for a symbolic but
/// non-affine expression, `None` when the shape is not one this walker handles.
fn try_affine(
    arena: &Arena,
    expr: ExprId,
    param_lookup: &HashMap<u32, usize>,
) -> Option<Option<ParamBinding>> {
    use zym_core::Op;
    let node = arena.node(expr);
    match node.op() {
        Op::Sym => param_lookup
            .get(&node.payload)
            .map(|&idx| Some(ParamBinding::Global(idx as u32))),
        _ => {
            if let Ok(v) = zym_jit::eval_f64(arena, expr) {
                if v.is_finite() {
                    return Some(Some(ParamBinding::Const(v)));
                }
            }
            let kids = arena.children_of(expr);
            if kids.len() != 2 {
                return None;
            }
            // p * a  /  a * p   (a numeric on either side)
            let lhs_const = zym_jit::eval_f64(arena, kids[0])
                .ok()
                .filter(|v| v.is_finite());
            let rhs_const = zym_jit::eval_f64(arena, kids[1])
                .ok()
                .filter(|v| v.is_finite());
            // Subtraction is not an opcode here: the canonical arena expresses
            // `a - b` as a scaled addition, so `Mul` and `Add` cover every
            // affine shape (`a*p`, `p*a`, `p + c`) once numeric factors and
            // numeric terms are folded.
            match node.op() {
                Op::Mul | Op::Add => {
                    let is_mul = node.op() == Op::Mul;
                    for (const_kid, inner_kid) in [(lhs_const, 1usize), (rhs_const, 0usize)] {
                        let Some(a) = const_kid else { continue };
                        let Some(Some(b)) = try_affine(arena, kids[inner_kid], param_lookup) else {
                            return Some(None);
                        };
                        return Some(Some(if is_mul {
                            scale_shift(b, a, 0.0)
                        } else {
                            scale_shift(b, 1.0, a)
                        }));
                    }
                    Some(None)
                }
                _ => Some(None),
            }
        }
    }
}

/// `b` composed with `x -> scale*x + offset`.
#[inline]
fn scale_shift(b: ParamBinding, scale: f64, offset: f64) -> ParamBinding {
    match b {
        ParamBinding::Const(c) => ParamBinding::Const(scale * c + offset),
        ParamBinding::Global(p) => {
            if offset == 0.0 && scale == 1.0 {
                ParamBinding::Global(p)
            } else if offset == 0.0 {
                ParamBinding::Affine {
                    param: p,
                    scale,
                    offset: 0.0,
                }
            } else {
                ParamBinding::Affine {
                    param: p,
                    scale,
                    offset,
                }
            }
        }
        ParamBinding::Affine {
            param,
            scale: s,
            offset: o,
        } => ParamBinding::Affine {
            param,
            scale: scale * s,
            offset: scale * o + offset,
        },
    }
}

// ---------------------------------------------------------------------------
// Equation signature
// ---------------------------------------------------------------------------

/// Which device family a template models.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum TemplateDeviceKind {
    /// Four-terminal EKV MOSFET.
    EkvMos = 0,
    /// Three-terminal level-1 (square-law) MOSFET.
    Level1Mos = 1,
}

/// Equation signature of one device template.
///
/// Two instances share a template exactly when their keys compare equal, i.e.
/// when they have the same device family, the same structural feature set, the
/// same set of mathematically active local slots, and the same polarity. Card
/// values, geometry and mismatch offsets are **not** part of the key — they are
/// local slots — which is what lets `LVT`, `SVT`, `HVT`, native and IO flavors
/// share one compiled template.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceTemplateKey {
    /// Device family.
    pub kind: TemplateDeviceKind,
    /// `+1` NMOS, `-1` PMOS.
    pub polarity: i8,
    /// Bit set of [`feature`] flags.
    pub feature_mask: u32,
    /// Bit `k` set when local slot `k` has a non-`Const` binding somewhere.
    pub active_slot_mask: u64,
    /// Bit `k` set when local noise/charge slot `k` participates.
    pub active_noise_mask: u64,
}

impl DeviceTemplateKey {
    /// Builds a key from a feature mask and per-instance slot bindings.
    pub fn new(
        kind: TemplateDeviceKind,
        polarity: i8,
        feature_mask: u32,
        slots: &[ParamBinding],
    ) -> Self {
        let mut active_slot_mask = 0u64;
        for (i, b) in slots.iter().enumerate() {
            if !b.is_const() && i < 64 {
                active_slot_mask |= 1u64 << i;
            }
        }
        let mut mask = feature_mask;
        if active_slot_mask != 0 {
            mask |= feature::IS_PARAMETRIC;
        }
        Self {
            kind,
            polarity,
            feature_mask: mask,
            active_slot_mask,
            active_noise_mask: active_slot_mask,
        }
    }
}

// ---------------------------------------------------------------------------
// ElemValue -> ParamBinding
// ---------------------------------------------------------------------------

/// Converts one [`ElemValue`] slot to a binding.
///
/// Returns `None` when the value is a *symbolic expression* that cannot be
/// reduced to an affine map of a single global parameter; the caller then falls
/// back to the inline path so the exact existing behaviour is preserved.
pub fn binding_of(
    arena: &Arena,
    value: &ElemValue,
    param_lookup: &HashMap<u32, usize>,
) -> Option<ParamBinding> {
    match value {
        ElemValue::Numeric(v) => Some(ParamBinding::Const(*v)),
        ElemValue::Rational(n, d) => Some(ParamBinding::Const(*n as f64 / *d as f64)),
        ElemValue::Sym(s) => param_lookup
            .get(&s.0)
            .map(|&idx| ParamBinding::Global(idx as u32)),
        ElemValue::Expr(id) => extract_affine_binding(arena, *id, param_lookup),
    }
}

// ---------------------------------------------------------------------------
// Placeholder symbols
// ---------------------------------------------------------------------------

/// Interned placeholder symbol names used inside a template AST.
///
/// They are ordinary symbols in a **private** arena, so a template AST can
/// never collide with a netlist symbol.
pub fn slot_symbol_name(slot: usize) -> String {
    format!("__zym_tpl_s{slot}")
}

/// Interns the placeholder symbol for `slot` in `arena`.
pub fn slot_symbol(arena: &Arena, slot: usize) -> SymbolId {
    arena.symbol(&slot_symbol_name(slot))
}

/// Collects the placeholder symbols `0..n` for a template's input layout.
pub fn slot_symbols(arena: &Arena, n: usize) -> Vec<SymbolId> {
    (0..n).map(|i| slot_symbol(arena, i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use zym_core::{Arena, RegionKind};

    #[test]
    fn affine_recognises_forms() {
        let arena = Arena::new(4);
        let mut lookup = HashMap::new();
        let p = arena.symbol("w_ref");
        lookup.insert(p.0, 0usize);
        let two = arena.int(RegionKind::Base, 2);
        let a = arena.mul(
            RegionKind::Base,
            &[two, arena.intern_sym(RegionKind::Base, p)],
        );
        match extract_affine_binding(&arena, a, &lookup) {
            Some(ParamBinding::Affine {
                param,
                scale,
                offset,
            }) => {
                assert_eq!(param, 0);
                assert_eq!(scale, 2.0);
                assert_eq!(offset, 0.0);
            }
            other => panic!("expected affine, got {other:?}"),
        }
    }

    #[test]
    fn const_slots_do_not_split_templates() {
        let slots_a = vec![ParamBinding::Const(1.0); ekv_slot::COUNT];
        let mut slots_b = vec![ParamBinding::Const(2.0); ekv_slot::COUNT];
        slots_b[ekv_slot::VTO] = ParamBinding::Const(0.99);
        let ka = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, 0, &slots_a);
        let kb = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, 0, &slots_b);
        assert_eq!(ka, kb, "card values must not change the signature");
    }

    #[test]
    fn parametric_slots_split_templates() {
        let slots_a = vec![ParamBinding::Const(1.0); ekv_slot::COUNT];
        let mut slots_b = slots_a.clone();
        slots_b[ekv_slot::DVT] = ParamBinding::Global(7);
        let ka = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, 0, &slots_a);
        let kb = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, 0, &slots_b);
        assert_ne!(ka, kb, "a parametric slot must change the signature");
    }
}

// ---------------------------------------------------------------------------
// Template compilation
// ---------------------------------------------------------------------------

use crate::netlist::NodeId;

/// How one netlist device participates in a template.
#[derive(Clone, Copy, Debug)]
pub struct DeviceInstance {
    /// Index into [`crate::dc_nonlinear::NonlinearNetlist::devices`].
    pub device: usize,
    /// Index into [`crate::dc_nonlinear::NonlinearNetlist::charges`].
    pub charges: &'static [()],
}

/// One concrete instance of a template: which template, and the binding of
/// every local slot.
#[derive(Clone, Debug)]
pub struct TemplateInstance {
    /// The device's index in the netlist's non-linear device list.
    pub device: usize,
    /// Bindings for `template.n_slots` local slots, in slot order.
    pub slots: Vec<ParamBinding>,
    /// Template id (index into [`DeviceTemplateSet::templates`]).
    pub template: u32,
    /// Terminals `(d, g, s, b)` in netlist-arena node ids.
    pub nodes: [NodeId; 4],
}

impl TemplateInstance {
    /// Resolves every slot against a corner's parameter vector into `out`.
    #[inline]
    pub fn resolve_into(&self, params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.slots.len());
        for (dst, binding) in out.iter_mut().zip(&self.slots) {
            *dst = binding.resolve(params);
        }
    }
}

/// A compiled device template: a slot-parameterized expression plus the
/// metadata needed to scatter its results.
#[derive(Clone)]
pub struct CompiledDeviceTemplate {
    /// Signature this template serves.
    pub key: DeviceTemplateKey,
    /// Number of local slots (== the template programme's input count minus
    /// the port count).
    pub n_slots: usize,
    /// Number of device ports.
    pub n_ports: usize,
    /// Local slot indices that any instance binds non-constantly, ascending.
    ///
    /// Only these need `dI/dslot` (and hence `d²I/dV dslot`) partials, which is
    /// what keeps the second-order programme small even when 500 devices each
    /// carry their own mismatch parameter.
    pub active_slots: Vec<u32>,
}

impl std::fmt::Debug for CompiledDeviceTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledDeviceTemplate")
            .field("key", &self.key)
            .field("n_slots", &self.n_slots)
            .field("n_ports", &self.n_ports)
            .field("active_slots", &self.active_slots.len())
            .finish()
    }
}

/// All templates discovered in one netlist, plus the instance list.
#[derive(Clone, Default)]
pub struct DeviceTemplateSet {
    /// Unique templates, in first-seen order.
    pub templates: Vec<CompiledDeviceTemplate>,
    /// Every templated instance, in device order.
    pub instances: Vec<TemplateInstance>,
    /// `true` when templating was applied; `false` when the set is empty (the
    /// caller then keeps the inline path).
    pub active: bool,
}

impl std::fmt::Debug for DeviceTemplateSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceTemplateSet")
            .field("templates", &self.templates.len())
            .field("instances", &self.instances.len())
            .field("active", &self.active)
            .finish()
    }
}

impl DeviceTemplateSet {
    /// Number of distinct equation shapes.
    #[inline]
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Instances bound to template `t`.
    #[inline]
    pub fn instances_of(&self, t: u32) -> impl Iterator<Item = &TemplateInstance> {
        let t = t as usize;
        self.instances
            .iter()
            .filter(move |i| i.template as usize == t)
    }
}

/// Groups instances by key and assigns template ids in first-seen order.
///
/// `keys` is `(key, device_index, slots, nodes)` in device order; the returned
/// set has one [`CompiledDeviceTemplate`] per distinct key.
pub fn assemble_template_set(
    keyed: Vec<(
        DeviceTemplateKey,
        usize,
        Vec<ParamBinding>,
        [NodeId; 4],
        usize,
    )>,
    n_ports: usize,
) -> DeviceTemplateSet {
    let mut templates: Vec<CompiledDeviceTemplate> = Vec::new();
    let mut index: HashMap<DeviceTemplateKey, u32> = HashMap::new();
    let mut instances = Vec::with_capacity(keyed.len());
    for (key, device, slots, nodes, n_ports_i) in keyed {
        let id = match index.get(&key) {
            Some(&id) => id,
            None => {
                let id = templates.len() as u32;
                let mut active_slots = Vec::new();
                for s in 0..slots.len() {
                    if key.active_slot_mask & (1u64 << s) != 0 {
                        active_slots.push(s as u32);
                    }
                }
                templates.push(CompiledDeviceTemplate {
                    key,
                    n_slots: slots.len(),
                    n_ports: n_ports_i,
                    active_slots,
                });
                index.insert(key, id);
                id
            }
        };
        instances.push(TemplateInstance {
            device,
            slots,
            template: id,
            nodes,
        });
    }
    let active = !templates.is_empty();
    let _ = n_ports;
    DeviceTemplateSet {
        templates,
        instances,
        active,
    }
}

// ---------------------------------------------------------------------------
// Building a template set from a netlist
// ---------------------------------------------------------------------------

use crate::dc_nonlinear::NonlinearNetlist;

/// Feature mask implied by one device's card values.
///
/// A *card value* decides whether a feature is structurally present, so it is
/// legitimately part of the equation signature — but it is derived from the
/// value, never from the model name, which is why LVT/SVT/HVT/IO flavors that
/// share a bypass shape collapse onto one template.
pub fn ekv_feature_mask(values: &crate::ekv::EkvMosValues) -> u32 {
    use crate::netlist::ElemValue;
    fn num(v: &ElemValue) -> Option<f64> {
        match v {
            ElemValue::Numeric(x) => Some(*x),
            ElemValue::Rational(n, d) if *d != 0 => Some(*n as f64 / *d as f64),
            _ => None,
        }
    }
    // `differs(v, baseline)` is true when the slot is *not* at the baseline
    // that makes the corresponding term a compile-time bypass. A symbolic value
    // counts as "differs": it may be non-default at some corner, so the term
    // must be present.
    let differs = |v: &ElemValue, baseline: f64| match num(v) {
        Some(x) => x != baseline,
        None => true,
    };
    let mut mask = 0u32;
    if differs(&values.cox, 0.0) {
        mask |= feature::HAS_CHARGE;
    }
    if differs(&values.gamma, 0.0) {
        mask |= feature::HAS_BODY;
    }
    if differs(&values.dibl, 0.0) {
        mask |= feature::HAS_DIBL;
    }
    if differs(&values.theta, 0.0) {
        mask |= feature::HAS_THETA;
    }
    if differs(&values.lambda_clm, 0.0) {
        mask |= feature::HAS_CLM;
    }
    if differs(&values.ucrit, 0.0) {
        mask |= feature::HAS_UCRIT;
    }
    if differs(&values.dl, 0.0) {
        mask |= feature::HAS_DL;
    }
    if differs(&values.dlc, 0.0) {
        mask |= feature::HAS_DLC;
    }
    if differs(&values.kf, 0.0) {
        mask |= feature::HAS_FLICKER;
    }
    if differs(&values.ntnoi, 1.0) {
        mask |= feature::HAS_NTNOI;
    }
    if differs(&values.n0, 1.0) {
        mask |= feature::HAS_N0;
    }
    mask
}

/// Builds the binding of every EKV local slot for one instance.
///
/// Returns `None` when any slot is a non-affine symbolic expression, so the
/// caller can fall back to the inline path and keep exact behaviour.
pub fn ekv_bindings(
    arena: &Arena,
    values: &crate::ekv::EkvMosValues,
    param_lookup: &HashMap<u32, usize>,
) -> Option<Vec<ParamBinding>> {
    use crate::device_template::ekv_slot as S;
    let mut slots = vec![ParamBinding::Const(0.0); S::COUNT];
    let mut put = |slot: usize, v: &crate::netlist::ElemValue| -> Option<()> {
        slots[slot] = binding_of(arena, v, param_lookup)?;
        Some(())
    };
    put(S::W, &values.w)?;
    put(S::L, &values.l)?;
    put(S::KP, &values.kp)?;
    put(S::VTO, &values.vto)?;
    put(S::N, &values.n)?;
    put(S::LAMBDA, &values.lambda)?;
    put(S::UT, &values.ut)?;
    put(S::GAMMA, &values.gamma)?;
    put(S::PHI, &values.phi)?;
    put(S::DVT, &values.dvt)?;
    put(S::DBETA, &values.dbeta)?;
    put(S::COX, &values.cox)?;
    put(S::CGSO, &values.cgso)?;
    put(S::CGDO, &values.cgdo)?;
    put(S::CGBO, &values.cgbo)?;
    put(S::CBD, &values.cbd)?;
    put(S::CBS, &values.cbs)?;
    put(S::PB, &values.pb)?;
    put(S::MJ, &values.mj)?;
    put(S::FC, &values.fc)?;
    put(S::KF, &values.kf)?;
    put(S::AF, &values.af)?;
    put(S::DIBL, &values.dibl)?;
    put(S::THETA, &values.theta)?;
    put(S::LAMBDA_CLM, &values.lambda_clm)?;
    put(S::V_CLM, &values.v_clm)?;
    put(S::NTNOI, &values.ntnoi)?;
    put(S::N0, &values.n0)?;
    put(S::UCRIT, &values.ucrit)?;
    put(S::DL, &values.dl)?;
    put(S::DLC, &values.dlc)?;
    slots[S::EF] = ParamBinding::Const(values.ef);
    slots[S::SIGN] = ParamBinding::Const(values.polarity.sign());
    Some(slots)
}

/// Collects every EKV device of `netlist` into a [`DeviceTemplateSet`].
///
/// Devices whose slots are all affine (which covers every constant card, every
/// bare parameter and every `a*p + b` geometry ratio) become template
/// instances. Anything else is left on the inline path.
pub fn collect_ekv_templates(netlist: &NonlinearNetlist) -> DeviceTemplateSet {
    let arena = netlist.arena();
    let lookup: HashMap<u32, usize> = netlist
        .param_symbols()
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0, i))
        .collect();
    let mut keyed = Vec::new();
    for record in netlist.mos_devices() {
        if record.kind != crate::ekv::MosKind::Ekv {
            continue;
        }
        let Some(values) = netlist.ekv_values_of(record.device) else {
            continue;
        };
        let Some(slots) = ekv_bindings(arena, &values, &lookup) else {
            continue;
        };
        let features = ekv_feature_mask(&values);
        let polarity = match values.polarity {
            crate::ekv::MosPolarity::Nmos => 1i8,
            crate::ekv::MosPolarity::Pmos => -1i8,
        };
        let key = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, polarity, features, &slots);
        keyed.push((
            key,
            record.device,
            slots,
            [record.d, record.g, record.s, record.b],
            3usize,
        ));
    }
    if keyed.is_empty() {
        return DeviceTemplateSet::default();
    }
    assemble_template_set(keyed, 3)
}

// ---------------------------------------------------------------------------
// Slot substitution: turning one shared template AST into per-instance ASTs
// ---------------------------------------------------------------------------

/// Number of placeholder symbols a template AST of `n_slots` slots uses.
///
/// Occurrences of `__zym_tpl_s0 .. __zym_tpl_s{n-1}` are exactly the points
/// where a per-instance binding is substituted.
pub fn slot_symbol_ids(arena: &Arena, n_slots: usize) -> Vec<SymbolId> {
    (0..n_slots).map(|i| slot_symbol(arena, i)).collect()
}

/// Returns `true` when `expr` reads any template placeholder symbol.
pub fn uses_any_slot(arena: &Arena, expr: ExprId, slots: &[SymbolId]) -> bool {
    let mut stack = vec![expr];
    let mut seen: HashMap<ExprId, ()> = HashMap::new();
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        let node = arena.node(id);
        if node.op() == zym_core::Op::Sym && slots.iter().any(|s| s.0 == node.payload) {
            return true;
        }
        if !node.is_leaf() {
            stack.extend_from_slice(arena.children_of(id));
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Arena-shared template instantiation
// ---------------------------------------------------------------------------

/// Returns the `n_slots` placeholder symbols **in the netlist arena**, creating
/// them on first use.
///
/// These are ordinary arena symbols; a template's body therefore lives in the
/// same arena as the netlist and its sub-trees are interned exactly once, no
/// matter how many instances reference them.
pub fn ensure_slot_symbols(arena: &Arena, n_slots: usize) -> Vec<SymbolId> {
    (0..n_slots)
        .map(|i| arena.symbol(&slot_symbol_name(i)))
        .collect()
}

/// Specialises a slot-symbolic expression for one instance.
///
/// `replace` holds `(slot_symbol, per-instance expression)` pairs for every
/// slot that is not already the right value. Because the arena interns
/// identical sub-trees, the expensive *model* body is shared by every instance:
/// only the leaves that differ are rebuilt.
pub fn specialise(arena: &Arena, body: ExprId, replace: &[(SymbolId, ExprId)]) -> ExprId {
    if replace.is_empty() {
        return body;
    }
    zym_rules::subs(arena, body, replace)
}

// ---------------------------------------------------------------------------
// Templated second-derivative body
// ---------------------------------------------------------------------------

/// One per-instance input of a templated second-derivative programme.
///
/// The programme's inputs are `(instance port voltage, instance active slot)`
/// pairs, so a single compiled body serves every instance that shares the
/// template — which is the whole point: the model's Hessian tree appears once.
#[derive(Clone, Copy, Debug)]
pub enum TemplateInput {
    /// `v_j` of instance `inst` (a port voltage, itself a node difference).
    Port { inst: u32, port: u32 },
    /// Local slot `slot` of instance `inst`, resolved from its binding.
    Slot { inst: u32, slot: u32 },
}

/// One output entry of a templated programme, tagged with its owner.
#[derive(Clone, Copy, Debug)]
pub enum TemplateOutput {
    /// `d²I/(dv_j dv_l)` for instance `inst` (`l >= j`).
    StateCurrent { inst: u32, j: u32, l: u32 },
    /// `d²Q/(dv_j dv_l)` for the instance's charge.
    StateCharge { inst: u32, j: u32, l: u32 },
    /// `d²I/(dv_j dslot)` for instance `inst` and local slot `slot`.
    MixedCurrentSlot { inst: u32, j: u32, slot: u32 },
    /// `d²Q/(dv_j dslot)` for the instance's charge.
    MixedChargeSlot { inst: u32, j: u32, slot: u32 },
}

/// A template-compiled second-derivative programme plus its entry table.
#[derive(Clone)]
pub struct TemplatedHessProgram {
    /// Unique slot-symbolic bodies, one per template.
    pub bodies: Vec<TemplateBody>,
    /// Every programme output, in output-slot order.
    pub outputs: Vec<TemplateOutput>,
    /// Flat port list per instance, mirroring `HessProgram::device_ports`.
    pub instance_ports: Vec<[[NodeId; 2]; 4]>,
}

/// One slot-symbolic Hessian body: the differentiated model, parameterised by
/// port voltages and local slots.
#[derive(Clone)]
pub struct TemplateBody {
    /// Signature served by this body.
    pub key: DeviceTemplateKey,
    /// Number of ports (3 for a MOSFET: gb, sb, db).
    pub n_ports: usize,
    /// Number of local slots.
    pub n_slots: usize,
    /// `d²I/(dv_j dv_l)` expressions, `l >= j`, row-major upper triangle.
    pub state_current: Vec<(u32, u32, ExprId)>,
    /// `d²Q/(dv_j dv_l)` expressions for the intrinsic channel charge.
    pub state_charge: Vec<(u32, u32, ExprId)>,
    /// `d²I/(dv_j dslot)` for `slot` in `active_slots`.
    pub mixed_current: Vec<(u32, u32, ExprId)>,
    /// `d²Q/(dv_j dslot)` for `slot` in `active_slots`.
    pub mixed_charge: Vec<(u32, u32, ExprId)>,
    /// The slot-symbolic channel current `I_d` itself, kept so callers can
    /// validate the derivatives against finite differences.
    pub current: ExprId,
    /// `dI/dv_j` for each port `j` (upper-triangle `state_current` is derived
    /// from these, but the first-order terms are also used directly).
    pub first_current: Vec<(u32, ExprId)>,
    /// Slot-symbolic intrinsic charge values `Q_q`, one per entry of
    /// `charge_indices`, in that order.
    pub charge_values: Vec<ExprId>,
    /// `dI/dslot_k` for each active slot: the first-order mixed sensitivity the
    /// DC adjoint needs to build `dI/dp = sum_k (dI/dslot_k)(dslot_k/dp)`.
    pub first_slot: Vec<(u32, ExprId)>,
    /// `(charge_slot, j, dQ/dv_j)` for every intrinsic charge, in
    /// `charge_indices` order. This is the first-order charge programme
    /// `NonlinearDcPlan` fuses today — one row per `(device, charge, port)` —
    /// which is `O(#devices)` and overflows past ~120 devices.
    pub first_charge: Vec<(u32, u32, ExprId)>,
    /// `(charge_slot, slot_k, dQ/dslot_k)` for every intrinsic charge and
    /// active slot, in `charge_indices` order.
    pub first_charge_slot: Vec<(u32, u32, ExprId)>,
    /// Slot-symbolic noise sources `(white, flicker)` of this shape.
    ///
    /// `NoisePlan` differentiates each source PSD wrt every parameter, which is
    /// `O(#devices x #params)` and overflows past ~150 devices. Keeping the
    /// expressions slot-symbolic lets one body per shape serve them all.
    pub noise_sources: Vec<(ExprId, ExprId)>,
    /// Charge-entry indices the `state_charge` / `mixed_charge` rows belong to,
    /// in row order (one group per intrinsic charge).
    pub charge_indices: Vec<usize>,
    /// The netlist whose arena owns every expression above.
    ///
    /// Kept alive with the body: `Arena::copy_expr_from` preserves `SymbolId`s,
    /// which are arena-local, so the body must never be moved to another arena.
    pub owner: std::sync::Arc<crate::dc_nonlinear::NonlinearNetlist>,
}

/// Builds one slot-symbolic Hessian body.
///
/// The model expression is differentiated **once** per distinct equation shape,
/// and only for `active_slots`. That is the whole architectural point: with
/// templating, the second-derivative tree appears once per *shape* (one or two
/// per circuit) instead of once per *device*, so programme size stops growing
/// with transistor count.
///
/// The returned expressions are interned in `arena` (the netlist's own arena)
/// and reference only `__zym_tpl_s<k>` placeholder symbols, so they are shared
/// by every instance of the shape.
pub fn build_template_body(
    netlist: &crate::dc_nonlinear::NonlinearNetlist,
    values: &crate::ekv::EkvMosValues,
    feature_mask: u32,
    active_slots: &[u32],
) -> Result<TemplateBody, crate::CircuitError> {
    let _ = netlist;
    build_body_owned(values, feature_mask, active_slots).map(|(b, _)| b)
}

/// Builds a slot-symbolic body in its **own** scratch netlist.
///
/// The body never crosses arenas: the scratch netlist owns the `Arena` that the
/// expressions were interned in, and it is returned alongside so the caller can
/// keep both alive. This is the only arrangement that is correct regardless of
/// how the two arenas happen to number their symbols.
pub fn build_body_owned(
    values: &crate::ekv::EkvMosValues,
    feature_mask: u32,
    active_slots: &[u32],
) -> Result<
    (
        TemplateBody,
        std::sync::Arc<crate::dc_nonlinear::NonlinearNetlist>,
    ),
    crate::CircuitError,
> {
    use crate::ekv::MosPolarity;
    use zym_rules::{diff, simplify_fast};

    let mut scratch = crate::dc_nonlinear::NonlinearNetlist::new();
    let d = scratch.node("d");
    let g = scratch.node("g");
    let s = scratch.node("s");
    let b = scratch.node("b");
    let polarity = if matches!(values.polarity, MosPolarity::Pmos) {
        MosPolarity::Pmos
    } else {
        MosPolarity::Nmos
    };
    let built = scratch.add_ekv_mos_template(d, g, s, b, polarity, feature_mask)?;
    let n_ports = 3usize;
    let n_slots = ekv_slot::COUNT;
    let body_current = built.current;
    let arena = scratch.arena();

    let port_syms: Vec<SymbolId> = (0..n_ports).map(|j| scratch.port_symbol(j)).collect();
    let slot_syms: Vec<SymbolId> = (0..n_slots).map(|k| slot_symbol(arena, k)).collect();

    let mut state_current: Vec<(u32, u32, ExprId)> = Vec::new();
    let mut mixed_current: Vec<(u32, u32, ExprId)> = Vec::new();
    let mut first_current: Vec<(u32, ExprId)> = Vec::new();
    let mut first_slot: Vec<(u32, ExprId)> = Vec::new();
    for &slot in active_slots {
        let d = simplify_fast(arena, diff(arena, body_current, slot_syms[slot as usize]));
        if d != ExprId::ZERO {
            first_slot.push((slot, d));
        }
    }
    for j in 0..n_ports {
        let gj = simplify_fast(arena, diff(arena, body_current, port_syms[j]));
        if gj == ExprId::ZERO {
            continue;
        }
        first_current.push((j as u32, gj));
        for l in j..n_ports {
            let h = simplify_fast(arena, diff(arena, gj, port_syms[l]));
            if h != ExprId::ZERO {
                state_current.push((j as u32, l as u32, h));
            }
        }
        for &slot in active_slots {
            let m = simplify_fast(arena, diff(arena, gj, slot_syms[slot as usize]));
            if m != ExprId::ZERO {
                mixed_current.push((j as u32, slot, m));
            }
        }
    }

    // ---- intrinsic channel charge Hessian -------------------------------
    // `NoisePlan` contracts the *charge* transcapacitance too, so the templated
    // body carries `d²Q/(dv_j dv_l)` for **all three** intrinsic charges: the
    // reverse pass weights each of them separately, and differentiating only the
    // gate charge silently drops two thirds of that term.
    let intrinsic = scratch.intrinsic_charges_of();
    let mut charge_rows: Vec<(u32, u32, ExprId)> = Vec::new();
    let mut charge_mixed_rows: Vec<(u32, u32, ExprId)> = Vec::new();
    for (_, qexpr) in &intrinsic {
        for j in 0..n_ports {
            let gj = simplify_fast(arena, diff(arena, *qexpr, port_syms[j]));
            if gj == ExprId::ZERO {
                continue;
            }
            for l in j..n_ports {
                let h = simplify_fast(arena, diff(arena, gj, port_syms[l]));
                if h != ExprId::ZERO {
                    charge_rows.push((j as u32, l as u32, h));
                }
            }
            for &slot in active_slots {
                let m = simplify_fast(arena, diff(arena, gj, slot_syms[slot as usize]));
                if m != ExprId::ZERO {
                    charge_mixed_rows.push((j as u32, slot, m));
                }
            }
        }
    }
    let state_charge = charge_rows;
    let mixed_charge = charge_mixed_rows;
    // First-order `dQ/dv_j` and `dQ/dslot_k` rows, in the same (charge, port)
    // / (charge, slot) order.
    let mut first_charge: Vec<(u32, u32, ExprId)> = Vec::new();
    let mut first_charge_slot: Vec<(u32, u32, ExprId)> = Vec::new();
    for (ci, (_, qexpr)) in intrinsic.iter().enumerate() {
        for j in 0..n_ports {
            let d = simplify_fast(arena, diff(arena, *qexpr, port_syms[j]));
            if d != ExprId::ZERO {
                first_charge.push((ci as u32, j as u32, d));
            }
        }
        for &slot in active_slots {
            let d = simplify_fast(arena, diff(arena, *qexpr, slot_syms[slot as usize]));
            if d != ExprId::ZERO {
                first_charge_slot.push((ci as u32, slot, d));
            }
        }
    }
    let charge_indices: Vec<usize> = intrinsic.iter().map(|(i, _)| *i).collect();
    let charge_value_exprs: Vec<ExprId> = intrinsic.iter().map(|(_, e)| *e).collect();

    let noise_sources: Vec<(ExprId, ExprId)> = scratch
        .noise_sources()
        .iter()
        .map(|n| (n.white, n.flicker))
        .collect();
    let owned = std::sync::Arc::new(scratch);
    Ok((
        TemplateBody {
            key: DeviceTemplateKey::new(
                TemplateDeviceKind::EkvMos,
                if matches!(values.polarity, MosPolarity::Pmos) {
                    -1
                } else {
                    1
                },
                feature_mask,
                &vec![ParamBinding::Const(0.0); n_slots],
            ),
            n_ports,
            n_slots,
            state_current,
            state_charge,
            mixed_current,
            mixed_charge,
            charge_indices,
            current: body_current,
            first_current,
            first_slot,
            charge_values: charge_value_exprs,
            first_charge,
            first_charge_slot,
            noise_sources,
            owner: std::sync::Arc::clone(&owned),
        },
        owned,
    ))
}

/// Builds the complete templated second-derivative programme for a netlist.
///
/// One [`TemplateBody`] is produced per distinct equation shape, and every
/// instance records only `(template, bindings)` plus its node ids. The resulting
/// expression count is therefore `O(#shapes)`, not `O(#devices)`.
///
/// Returns `None` when the netlist has no templatable devices (the caller then
/// keeps the inline path unchanged).
pub fn build_templated_hessian(
    netlist: &NonlinearNetlist,
    set: &DeviceTemplateSet,
    _arena: &Arena,
) -> Option<TemplatedHessProgram> {
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        // Any instance of this template supplies a representative card; the
        // card values themselves never enter the body.
        let Some(inst) = set.instances.iter().find(|i| {
            i.template as usize == bodies.len().min(set.templates.len() - 1)
                && i.template == (bodies.len() as u32)
        }) else {
            continue;
        };
        let Some(values) = netlist.ekv_values_of(inst.device) else {
            return None;
        };
        // The body owns its arena, so `netlist` here is only the card source.
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    // Instance -> flat port list, mirroring `HessProgram::device_ports`.
    let mut instance_ports: Vec<[[NodeId; 2]; 4]> = Vec::with_capacity(set.instances.len());
    let mut outputs: Vec<TemplateOutput> = Vec::new();
    for (idx, inst) in set.instances.iter().enumerate() {
        let [d, g, s, b] = inst.nodes;
        // EKV ports are `[(g, b), (s, b), (d, b)]`.
        instance_ports.push([[g, b], [s, b], [d, b], [d, s]]);
        let body = &bodies[inst.template as usize];
        for (j, l, _) in &body.state_current {
            outputs.push(TemplateOutput::StateCurrent {
                inst: idx as u32,
                j: *j,
                l: *l,
            });
        }
        for (j, slot, _) in &body.mixed_current {
            outputs.push(TemplateOutput::MixedCurrentSlot {
                inst: idx as u32,
                j: *j,
                slot: *slot,
            });
        }
    }
    Some(TemplatedHessProgram {
        bodies,
        outputs,
        instance_ports,
    })
}

// ---------------------------------------------------------------------------
// One shared programme per shape
// ---------------------------------------------------------------------------

/// A compiled programme that evaluates one template body's second derivatives
/// for a *pack* of instances in one SIMD pass.
///
/// Inputs are `(v_gb, v_sb, v_db, slot_active...)` per lane and per instance;
/// outputs are `(d²I/dv_j dv_l ..., d²I/dv_j dslot ...)` per lane. Because the
/// programme encodes the *equation*, not any instance, every instance of the
/// shape shares it — that is what keeps the compiled size independent of
/// transistor count.
#[derive(Clone)]
pub struct SharedHessKernel {
    /// The shape this kernel serves.
    pub key: DeviceTemplateKey,
    /// Inputs per lane, in this order: ports then active slots.
    pub inputs_per_lane: usize,
    /// Outputs per lane, in `TemplateBody` order.
    pub outputs_per_lane: usize,
}

/// Flattened per-instance evaluation inputs for one body.
///
/// Slot values are resolved once per corner; port voltages are gathered from
/// the DC solution per instance. Both live in preallocated SoA buffers so the
/// hot loop performs no allocation.
#[derive(Clone, Copy, Debug)]
pub struct LaneInputs<'a> {
    /// `[instance][lane]` port voltages.
    pub ports: &'a [f64],
    /// `[active_slot][lane]` resolved slot values.
    pub slots: &'a [f64],
}

/// Number of `f64` values written per instance per body evaluation.
#[inline]
pub fn outputs_per_instance(t: &TemplateBody) -> usize {
    t.state_current.len() + t.state_charge.len() + t.mixed_current.len() + t.mixed_charge.len()
}

// ---------------------------------------------------------------------------
// Templated first-order charge programme
// ---------------------------------------------------------------------------

/// Builds the per-shape charge programmes that replace the `O(#devices)`
/// inline `dQ/dv_j` rows for EKV intrinsic charges.
///
/// `n_outs` is the plan's dense `dQ/dv` output count and `owner[out]` names the
/// `(charge, port)` each slot belongs to; slots the template cannot serve stay
/// with the caller's inline programme. Returns `None` when the netlist is not
/// templatable, in which case the caller compiles everything inline.
pub(crate) fn build_templated_charge(
    netlist: &NonlinearNetlist,
    n_outs: usize,
    owner: &[(u32, u32)],
) -> Option<crate::dc_nonlinear::TemplatedCharge> {
    use crate::dc_nonlinear::TemplatedChargeRow;

    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let Some(inst) = set.instances.iter().find(|i| {
            i.template as usize == bodies.len().min(set.templates.len() - 1)
                && i.template == bodies.len() as u32
        }) else {
            return None;
        };
        let Some(values) = netlist.ekv_values_of(inst.device) else {
            return None;
        };
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let mut programs = Vec::with_capacity(bodies.len());
    let mut rows: Vec<TemplatedChargeRow> = Vec::new();
    let mut value_programs: Vec<crate::adjoint::AdjointProgram> = Vec::with_capacity(bodies.len());
    let mut value_rows: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];

    for (shape, body) in bodies.iter().enumerate() {
        let arena = body.owner.arena();
        let exprs: Vec<ExprId> = body.first_charge.iter().map(|(_, _, e)| *e).collect();
        if exprs.is_empty() {
            programs.push(crate::adjoint::AdjointProgram::empty());
            value_programs.push(crate::adjoint::AdjointProgram::empty());
            continue;
        }
        let mut inputs: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }
        let program =
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?;
        let value_program = if body.charge_values.is_empty() {
            crate::adjoint::AdjointProgram::empty()
        } else {
            crate::adjoint::AdjointProgram::compile(arena, &[], &body.charge_values, &inputs, false)
                .ok()?
        };
        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);
            // The body's charge order is its own scratch netlist's
            // `(gate, drain, source)`; map each body charge onto the real
            // netlist's charge index for the same terminal.
            let real: Vec<usize> = netlist
                .mos_devices()
                .iter()
                .find(|r| r.device == dev)
                .map(|r| {
                    [r.gate_charge, r.drain_charge, r.source_charge]
                        .into_iter()
                        .flatten()
                        .collect()
                })
                .unwrap_or_default();
            if real.is_empty() {
                continue;
            }
            // `first_charge` is grouped per charge, `n_ports` rows each.
            let per_charge = body.first_charge.len() / real.len();
            for (ri, (ci, j, _)) in body.first_charge.iter().enumerate() {
                let Ok(group) = usize::try_from(*ci) else {
                    continue;
                };
                let Some(&charge) = real.get(group) else {
                    continue;
                };
                debug_assert_eq!(ri / per_charge.max(1), group);
                // Find the plan slot that serves exactly this
                // `(charge, port)`. Slots served by no template row stay
                // inline, so a partial map is a correct map.
                let Some(out) = owner
                    .iter()
                    .position(|&(c, p)| c as usize == charge && p == *j)
                else {
                    continue;
                };
                if out >= n_outs {
                    continue;
                }
                rows.push(TemplatedChargeRow {
                    local: ri as u32,
                    shape: shape as u32,
                    inst: dev as u32,
                    out: out as u32,
                });
            }
            // Charge *values*: one dense slot per real netlist charge.
            for (local, &charge) in real.iter().enumerate() {
                value_rows.push((shape as u32, local as u32, dev as u32, charge as u32));
            }
        }
        programs.push(program);
        value_programs.push(value_program);
    }
    Some(crate::dc_nonlinear::TemplatedCharge {
        programs,
        rows,
        shape_instances,
        ports,
        slots,
        value_programs,
        value_rows,
    })
}

// ---------------------------------------------------------------------------
// Templated noise-PSD partials
// ---------------------------------------------------------------------------

/// Builds the per-shape noise-PSD partial programmes (Batch C12h).
///
/// `source_of_device[dev]` is the plan's noise-source index for device `dev`.
/// Only EKV channel sources are templated; every other contributor (resistors,
/// level-1 MOSFETs, BJTs, user sources) stays on the inline programme, so the
/// two paths cover disjoint outputs and can be evaluated independently.
///
/// Returns `None` when nothing is templatable.
pub(crate) fn build_templated_noise_partials(
    netlist: &NonlinearNetlist,
    source_of_device: &[Option<u32>],
) -> Option<crate::noise::TemplatedNoisePartials> {
    use crate::noise::{NoisePartialTarget, TemplatedNoiseRow};

    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let inst = set
            .instances
            .iter()
            .find(|i| i.template == bodies.len() as u32)?;
        let values = netlist.ekv_values_of(inst.device)?;
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let param_lookup: HashMap<u32, u32> = netlist
        .param_symbols()
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0, i as u32))
        .collect();
    let mut programs = Vec::with_capacity(bodies.len());
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut rows: Vec<TemplatedNoiseRow> = Vec::new();

    /// One output row of a shape programme: which PSD, and what it
    /// differentiates against.
    #[derive(Clone, Copy)]
    enum Row {
        Port { kind: u8, j: u8 },
        Slot { kind: u8, slot: u32 },
    }

    for (shape, body) in bodies.iter().enumerate() {
        let Some(&(white, flicker)) = body.noise_sources.first() else {
            programs.push(crate::adjoint::AdjointProgram::empty());
            continue;
        };
        let arena = body.owner.arena();
        let port_syms: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        let active_slots: &[u32] = &set.templates[shape].active_slots;

        // Output order: white d/dv_j, white d/dslot, flicker d/dv_j,
        // flicker d/dslot. Every instance of the shape shares it.
        let mut exprs: Vec<ExprId> = Vec::new();
        let mut layout: Vec<Row> = Vec::new();
        for (kind, expr) in [(0u8, white), (1u8, flicker)] {
            if expr == ExprId::ZERO {
                continue;
            }
            for (j, sym) in port_syms.iter().enumerate() {
                let d = zym_rules::simplify_fast(arena, zym_rules::diff(arena, expr, *sym));
                if d == ExprId::ZERO {
                    continue;
                }
                exprs.push(d);
                layout.push(Row::Port { kind, j: j as u8 });
            }
            for &slot in active_slots {
                let sym = arena.symbol(&slot_symbol_name(slot as usize));
                let d = zym_rules::simplify_fast(arena, zym_rules::diff(arena, expr, sym));
                if d == ExprId::ZERO {
                    continue;
                }
                exprs.push(d);
                layout.push(Row::Slot { kind, slot });
            }
        }
        if exprs.is_empty() {
            programs.push(crate::adjoint::AdjointProgram::empty());
            continue;
        }
        let mut inputs: Vec<SymbolId> = port_syms.clone();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }
        let program =
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?;
        programs.push(program);

        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let Some(Some(source)) = source_of_device.get(dev) else {
                continue;
            };
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);
            for (local, row) in layout.iter().enumerate() {
                let (kind, target) = match *row {
                    Row::Port { kind, j } => (kind, NoisePartialTarget::Port { j }),
                    Row::Slot { kind, slot } => {
                        // The slot index resolves to `(param, scale)` through
                        // THIS instance's binding: `Global` maps 1, `Affine`
                        // maps its `scale`, and `Const` contributes nothing.
                        let binding = inst
                            .slots
                            .get(slot as usize)
                            .copied()
                            .unwrap_or(ParamBinding::Const(0.0));
                        let Some((netlist_param, scale)) = binding.param_derivative() else {
                            continue;
                        };
                        // `ParamBinding` indexes the *netlist's* parameter table,
                        // while `g_direct` is indexed by the plan's layout (the
                        // same table plus any parameter discovered while laying
                        // out the fused inputs). Translate through the symbol so
                        // a shifted table cannot credit the wrong slot.
                        let Some(&psym) = netlist.param_symbols().get(netlist_param as usize)
                        else {
                            continue;
                        };
                        let Some(&param) = param_lookup.get(&psym.0) else {
                            continue;
                        };
                        (kind, NoisePartialTarget::Param { param, scale })
                    }
                };
                rows.push(TemplatedNoiseRow {
                    shape: shape as u32,
                    local: local as u32,
                    out: rows.len() as u32,
                    inst: dev as u32,
                    source: *source,
                    kind,
                    target,
                });
            }
        }
    }

    if rows.is_empty() {
        return None;
    }
    let n_outs = rows.len();
    Some(crate::noise::TemplatedNoisePartials {
        programs,
        shape_instances,
        ports,
        slots,
        rows,
        n_outs,
    })
}

/// Per-shape forward noise-PSD value programmes (`[white, flicker]` per shape).
///
/// Mirrors [`TemplatedNoisePartials`] so 50–120 FET EKV circuits never hit the
/// `u16` SSA cap during cyclostationary HB-PNOISE or PPV phase-noise evaluation.
#[derive(Clone)]
pub(crate) struct TemplatedNoiseValues {
    /// One programme per shape outputting `[white]` (len 1) or `[white, flicker]` (len 2).
    pub programs: Vec<crate::adjoint::AdjointProgram>,
    /// Whether shape's programme outputs flicker at slot 1.
    pub has_flicker: Vec<bool>,
    /// `[shape]` device indices, ascending.
    pub shape_instances: Vec<Vec<u32>>,
    /// `[device]` port node pairs `[(g,b),(s,b),(d,b)]`.
    pub ports: Vec<[[NodeId; 2]; 3]>,
    /// `[device]` card bindings in `ekv_slot` order.
    pub slots: Vec<Vec<ParamBinding>>,
    /// `[device]` noise-source index (`None` for non-templated devices).
    pub device_source: Vec<Option<u32>>,
}

/// Builds per-shape forward noise value programmes `(white, flicker)` for EKV devices.
pub(crate) fn build_templated_noise_values(
    netlist: &NonlinearNetlist,
    source_of_device: &[Option<u32>],
) -> Option<TemplatedNoiseValues> {
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let inst = set
            .instances
            .iter()
            .find(|i| i.template == bodies.len() as u32)?;
        let values = netlist.ekv_values_of(inst.device)?;
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let mut programs = Vec::with_capacity(bodies.len());
    let mut has_flicker = Vec::with_capacity(bodies.len());
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut device_source: Vec<Option<u32>> = vec![None; n_devs];
    let mut any = false;

    for (shape, body) in bodies.iter().enumerate() {
        let Some(&(white, flicker)) = body.noise_sources.first() else {
            programs.push(crate::adjoint::AdjointProgram::empty());
            has_flicker.push(false);
            continue;
        };
        let arena = body.owner.arena();
        let mut inputs: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }
        let has_fl = flicker != ExprId::ZERO;
        let exprs: Vec<ExprId> = if has_fl {
            vec![white, flicker]
        } else {
            vec![white]
        };
        let program =
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?;
        programs.push(program);
        has_flicker.push(has_fl);

        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let Some(Some(source)) = source_of_device.get(dev) else {
                continue;
            };
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);
            device_source[dev] = Some(*source);
            any = true;
        }
    }

    if !any {
        return None;
    }
    Some(TemplatedNoiseValues {
        programs,
        has_flicker,
        shape_instances,
        ports,
        slots,
        device_source,
    })
}

// ---------------------------------------------------------------------------
// Templated forward (residual + Jacobian) programme
// ---------------------------------------------------------------------------

/// Per-shape forward programme: `I_d` then `dI/dv_j`, both slot-symbolic.
///
/// This is the programme a DC Newton step evaluates on every iteration, so it
/// is the one that must not grow with transistor count. Lanes carry instances of
/// one equation shape, exactly like the Hessian and PSD programmes.
#[derive(Clone)]
pub(crate) struct TemplatedForward {
    /// One programme per shape.
    pub programs: Vec<crate::adjoint::AdjointProgram>,
    /// `[shape]` instance (device) indices, ascending.
    pub shape_instances: Vec<Vec<u32>>,
    /// `[device]` node pairs `[(g,b),(s,b),(d,b)]`.
    pub ports: Vec<[[NodeId; 2]; 3]>,
    /// `[device]` card bindings in `ekv_slot` order.
    pub slots: Vec<Vec<ParamBinding>>,
    /// `(shape, local, inst, out)`: which dense fused-output slot a shape row
    /// fills. Dense slots not listed here keep their inline expression.
    pub rows: Vec<(u32, u32, u32, u32)>,
    /// CSR offsets `[shape][inst_pos..inst_pos+1]` into `inst_rows[shape]`,
    /// avoiding `O(N^2)` linear scans over `rows` in the sampled HB loop.
    pub inst_row_off: Vec<Vec<u32>>,
    /// `(local, dense_out)` pairs grouped by `(shape, inst_pos)`.
    pub inst_rows: Vec<Vec<(u32, u32)>>,
}

/// Builds the per-shape forward programmes and their dense output map.
///
/// `owner[o]` is `(device, Some(port))` for a `dI/dv` row and
/// `(device, None)` for the channel current. It must be **exactly as long as the
/// caller's dense output list**, with `u32::MAX` for rows the template can never
/// serve (charge values, waveform sources); those stay inline. Returns `None`
/// when nothing is templatable.
pub(crate) fn build_templated_forward(
    netlist: &NonlinearNetlist,
    owner: &[(u32, Option<u32>)],
) -> Option<TemplatedForward> {
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let inst = set
            .instances
            .iter()
            .find(|i| i.template == bodies.len() as u32)?;
        let values = netlist.ekv_values_of(inst.device)?;
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let mut programs = Vec::with_capacity(bodies.len());
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut rows: Vec<(u32, u32, u32, u32)> = Vec::new();

    let mut inst_row_off: Vec<Vec<u32>> = Vec::with_capacity(bodies.len());
    let mut inst_rows: Vec<Vec<(u32, u32)>> = Vec::with_capacity(bodies.len());

    // Dense slot of `(device, port)`; `None` means "not in the programme".
    // `u32::MAX` rows are unowned and skipped.
    let find = |dev: u32, port: Option<u32>| -> Option<u32> {
        owner
            .iter()
            .position(|&(d, p)| d != u32::MAX && d == dev && p == port)
            .map(|i| i as u32)
    };

    for (shape, body) in bodies.iter().enumerate() {
        let arena = body.owner.arena();
        // Output order: the channel current, then `dI/dv_j` in port order.
        let mut exprs: Vec<ExprId> = vec![body.current];
        let mut local_owner: Vec<Option<u32>> = vec![None];
        for &(j, expr) in &body.first_current {
            exprs.push(expr);
            local_owner.push(Some(j));
        }
        let mut inputs: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }
        let program =
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?;
        programs.push(program);

        let mut s_off = vec![0u32];
        let mut s_rows: Vec<(u32, u32)> = Vec::new();
        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);
            // `local_owner` covers the 3 EKV ports (gb, sb, db). A device with a
            // fourth port (the transient layout's `(d, s)`) has that row served
            // by the inline programme, so it is simply absent from `rows` — the
            // caller's `covered` mask leaves it inline, which is correct.
            for (local, port) in local_owner.iter().enumerate() {
                let Some(out) = find(dev as u32, *port) else {
                    continue;
                };
                rows.push((shape as u32, local as u32, dev as u32, out));
                s_rows.push((local as u32, out));
            }
            s_off.push(s_rows.len() as u32);
        }
        inst_row_off.push(s_off);
        inst_rows.push(s_rows);
    }
    if std::env::var("ZYM_TFW").is_ok() {
        eprintln!(
            "[TFW3] rows={} shapes={} first_current(shape0)={}",
            rows.len(),
            programs.len(),
            bodies[0].first_current.len()
        );
    }
    if rows.is_empty() {
        return None;
    }
    Some(TemplatedForward {
        programs,
        shape_instances,
        ports,
        slots,
        rows,
        inst_row_off,
        inst_rows,
    })
}

// ---------------------------------------------------------------------------
// Templated device parameter partials (`dI/dp`)
// ---------------------------------------------------------------------------

/// Per-shape `dI/dp` programmes for the DC adjoint.
///
/// `adjoint::device_partials` emits one `dI/dp` tree per `(device, parameter)`,
/// which is `O(#devices x #params)` — 200 devices with 200 parameters produces
/// 40,000 large trees and overflows the 16-bit SSA space long before that. With
/// one body per shape the differentiated tree appears `#shapes` times and each
/// lane's chain-rule factor comes from its own [`ParamBinding`].
#[derive(Clone)]
pub(crate) struct TemplatedPartials {
    /// One programme per shape: `dI/dslot_k` for each active slot.
    pub programs: Vec<crate::adjoint::AdjointProgram>,
    /// `[shape]` instance (device) indices, ascending.
    pub shape_instances: Vec<Vec<u32>>,
    /// `[device]` node pairs `[(g,b),(s,b),(d,b)]`.
    pub ports: Vec<[[NodeId; 2]; 3]>,
    /// `[device]` card bindings in `ekv_slot` order.
    pub slots: Vec<Vec<ParamBinding>>,
    /// `(shape, local, slot, inst)`: which body row belongs to which instance.
    pub rows: Vec<(u32, u32, u32, u32)>,
}

/// Builds the per-shape `dI/dslot` programmes.
pub(crate) fn build_templated_partials(netlist: &NonlinearNetlist) -> Option<TemplatedPartials> {
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let inst = set
            .instances
            .iter()
            .find(|i| i.template == bodies.len() as u32)?;
        let values = netlist.ekv_values_of(inst.device)?;
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let mut programs = Vec::with_capacity(bodies.len());
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut rows: Vec<(u32, u32, u32, u32)> = Vec::new();

    for (shape, body) in bodies.iter().enumerate() {
        if body.first_slot.is_empty() {
            programs.push(crate::adjoint::AdjointProgram::empty());
            continue;
        }
        let arena = body.owner.arena();
        let exprs: Vec<ExprId> = body.first_slot.iter().map(|(_, e)| *e).collect();
        let mut inputs: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }
        let program =
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?;
        programs.push(program);
        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);
            for (local, (slot, _)) in body.first_slot.iter().enumerate() {
                rows.push((shape as u32, local as u32, *slot, dev as u32));
            }
        }
    }
    if rows.is_empty() {
        return None;
    }
    Some(TemplatedPartials {
        programs,
        shape_instances,
        ports,
        slots,
        rows,
    })
}

/// Devices whose fused `I_d` and `dI/dv_j` rows the templated forward programme
/// will supply, so `NonlinearDcPlan::compile` can skip building the inline
/// trees for them.
///
/// The decision must match [`build_templated_forward`] exactly: a device marked
/// here but not served there would evaluate to zero. Both derive from the same
/// key set (`collect_ekv_templates`), and a shape is only skipped when every
/// one of its instances is templatable.
pub(crate) fn templated_forward_devices(netlist: &NonlinearNetlist) -> Vec<bool> {
    let mut flags = vec![false; netlist.devices().len()];
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return flags;
    }
    for inst in &set.instances {
        // A device is only safe to skip when its card is still available to
        // rebuild the body; `ekv_values_of` is the same gate the builder uses.
        if netlist.ekv_values_of(inst.device).is_none() {
            continue;
        }
        // The body differentiates wrt the **EKV** ports (`gb`, `sb`, `db`). A
        // caller whose fused layout has a fourth device port (the transient and
        // HB `(d, s)` row) can only skip the rows the body actually produces, so
        // the inline expression for the extra port must stay live. Because the
        // placeholder is a single `ExprId::ZERO` per device row, a device is
        // skipped only when *every* of its ports is covered.
        let n_ports = netlist.devices()[inst.device].ports.len();
        if n_ports > 3 {
            continue;
        }
        if let Some(slot) = flags.get_mut(inst.device) {
            *slot = true;
        }
    }
    flags
}

// ---------------------------------------------------------------------------
// Runtime evaluator for the transient / HB templated forward rows
// ---------------------------------------------------------------------------

/// Scratch for [`eval_forward_rows`].
pub(crate) struct ForwardEvalScratch {
    vars: Vec<f64>,
    outs: Vec<f64>,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
}

impl ForwardEvalScratch {
    pub(crate) const fn new() -> Self {
        Self {
            vars: Vec::new(),
            outs: Vec::new(),
            var_ptrs: Vec::new(),
            out_ptrs: Vec::new(),
        }
    }
}

/// Evaluates a [`TemplatedForward`] into `out`, one lane per instance.
///
/// `node_unknown` maps a node id to its index in `x` (`u32::MAX` for ground);
/// `out` is the caller's dense `[row][lane]` block, so the shape bodies write
/// exactly the rows `forward.rows` names and the caller's inline programme
/// fills the rest.
pub(crate) fn eval_forward_rows(
    forward: &TemplatedForward,
    node_unknown: &[u32],
    x: &[f64],
    params: &[f64],
    n_params: usize,
    w: usize,
    scratch: &mut ForwardEvalScratch,
    out: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    // Two independent lane axes:
    //   * `w` is the caller's **corner** lane stride. `x` is `[input][lane]`
    //     (col-major) and `params` is `[lane][param]`; `out` is `[row][lane]`.
    //   * `inst_w` is the shape programme's SIMD width, whose lanes pack
    //     *instances*. It has nothing to do with the corner axis.
    let kernel = crate::dc_simd::RealKernel::Scalar;
    let inst_w = kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * inst_w {
        scratch.vars.resize(n_in * inst_w, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        let p = unsafe { scratch.vars.as_ptr().add(i * inst_w) };
        scratch.var_ptrs.push(p);
    }
    for (shape, program) in forward.programs.iter().enumerate() {
        let n_out = program.output_count();
        if n_out == 0 {
            continue;
        }
        let insts = &forward.shape_instances[shape];
        if insts.is_empty() {
            continue;
        }
        if scratch.outs.len() < n_out * inst_w {
            scratch.outs.resize(n_out * inst_w, 0.0);
        }
        scratch.out_ptrs.clear();
        for k in 0..n_out {
            let p = unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) };
            scratch.out_ptrs.push(p);
        }
        // One programme run per corner: the instance packing fills `inst_w`
        // instances at a time, but the port voltages differ per corner.
        for case in 0..w {
            for lane0 in (0..insts.len()).step_by(inst_w) {
                for lane in 0..inst_w {
                    let inst = *insts
                        .get(lane0 + lane)
                        .unwrap_or_else(|| insts.last().unwrap());
                    let ports = forward.ports[inst as usize];
                    let at = |node: NodeId| -> f64 {
                        match node_unknown.get(node.0 as usize) {
                            Some(&col) if col != u32::MAX => {
                                let src = col as usize * w + case;
                                x.get(src).copied().unwrap_or(0.0)
                            }
                            _ => 0.0,
                        }
                    };
                    scratch.vars[lane] = at(ports[0][0]) - at(ports[0][1]);
                    scratch.vars[inst_w + lane] = at(ports[1][0]) - at(ports[1][1]);
                    scratch.vars[2 * inst_w + lane] = at(ports[2][0]) - at(ports[2][1]);
                    let bindings = &forward.slots[inst as usize];
                    let row = case * n_params;
                    for k in 0..COUNT {
                        scratch.vars[(3 + k) * inst_w + lane] = match bindings.get(k) {
                            Some(b) => b.resolve(&params[row..row + n_params]),
                            None => 0.0,
                        };
                    }
                }
                program.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, inst_w)?;
                let s_off = &forward.inst_row_off[shape];
                let s_rows = &forward.inst_rows[shape];
                for l in 0..inst_w {
                    let pos = lane0 + l;
                    if pos >= insts.len() {
                        break;
                    }
                    let lo = s_off[pos] as usize;
                    let hi = s_off[pos + 1] as usize;
                    for &(local, dense) in &s_rows[lo..hi] {
                        let src = local as usize * inst_w + l;
                        let dst = dense as usize * w + case;
                        if src < scratch.outs.len() && dst < out.len() {
                            out[dst] = scratch.outs[src];
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Evaluates a [`TemplatedForward`] over a **sampled** time-domain block.
///
/// Harmonic balance holds `vt` as `[node row][sample][lane]`, so the "case"
/// axis here is the time sample and there is no per-corner gather. Otherwise
/// identical to [`eval_forward_rows`]: the shape programmes pack *instances*
/// into their SIMD lanes, so the sample index is only ever a scalar subscript.
///
/// `node_row` maps a node id to its row in `vt` (`u32::MAX` for ground).
pub(crate) fn eval_forward_rows_sampled(
    forward: &TemplatedForward,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    scratch: &mut ForwardEvalScratch,
    out: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let kernel = crate::dc_simd::RealKernel::Scalar;
    let inst_w = kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * inst_w {
        scratch.vars.resize(n_in * inst_w, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        let p = unsafe { scratch.vars.as_ptr().add(i * inst_w) };
        scratch.var_ptrs.push(p);
    }
    for (shape, program) in forward.programs.iter().enumerate() {
        let n_out = program.output_count();
        if n_out == 0 {
            continue;
        }
        let insts = &forward.shape_instances[shape];
        if insts.is_empty() {
            continue;
        }
        if scratch.outs.len() < n_out * inst_w {
            scratch.outs.resize(n_out * inst_w, 0.0);
        }
        scratch.out_ptrs.clear();
        for k in 0..n_out {
            let p = unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) };
            scratch.out_ptrs.push(p);
        }
        for q in 0..m {
            for lane0 in (0..insts.len()).step_by(inst_w) {
                for l in 0..inst_w {
                    let inst = *insts
                        .get(lane0 + l)
                        .unwrap_or_else(|| insts.last().unwrap());
                    let ports = forward.ports[inst as usize];
                    let at = |node: NodeId| -> f64 {
                        match node_row.get(node.0 as usize) {
                            Some(&row) if row != u32::MAX => {
                                let src = (row as usize * m + q) * w + lane;
                                vt.get(src).copied().unwrap_or(0.0)
                            }
                            _ => 0.0,
                        }
                    };
                    scratch.vars[l] = at(ports[0][0]) - at(ports[0][1]);
                    scratch.vars[inst_w + l] = at(ports[1][0]) - at(ports[1][1]);
                    scratch.vars[2 * inst_w + l] = at(ports[2][0]) - at(ports[2][1]);
                    let bindings = &forward.slots[inst as usize];
                    let row = lane * n_params;
                    for k in 0..COUNT {
                        scratch.vars[(3 + k) * inst_w + l] = match bindings.get(k) {
                            Some(b) => b.resolve(&params[row..row + n_params]),
                            None => 0.0,
                        };
                    }
                }
                program.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, inst_w)?;
                let s_off = &forward.inst_row_off[shape];
                let s_rows = &forward.inst_rows[shape];
                for l in 0..inst_w {
                    let pos = lane0 + l;
                    if pos >= insts.len() {
                        break;
                    }
                    let lo = s_off[pos] as usize;
                    let hi = s_off[pos + 1] as usize;
                    for &(local, dense) in &s_rows[lo..hi] {
                        let src = local as usize * inst_w + l;
                        let dst = (dense as usize * m + q) * w + lane;
                        if src < scratch.outs.len() && dst < out.len() {
                            out[dst] = scratch.outs[src];
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Metadata for one templated EKV extrinsic bulk junction (`CBD` / `CBS`).
#[derive(Clone, Debug)]
struct HbJunctionMeta {
    charge_idx: usize,
    ports: [NodeId; 2],
    /// `[cjo, vj, m, fc]` bindings.
    bindings: [ParamBinding; 4],
}

/// Runtime instance descriptor for one templated EKV bulk junction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HbJunctionInst {
    pub ports: [NodeId; 2],
    pub bindings: [ParamBinding; 4],
    pub val_out: u32,
    pub deriv_out: u32,
}

fn clamp_junction_bindings(
    cjo: ParamBinding,
    vj: ParamBinding,
    m: ParamBinding,
    fc: ParamBinding,
) -> [ParamBinding; 4] {
    let vj = match vj {
        ParamBinding::Const(v) => ParamBinding::Const(v.clamp(1e-12, f64::MAX)),
        other => other,
    };
    let fc = match fc {
        ParamBinding::Const(v) => ParamBinding::Const(v.clamp(0.0, 0.95)),
        other => other,
    };
    [cjo, vj, m, fc]
}

fn collect_ekv_junctions(netlist: &NonlinearNetlist, skip_devices: &[bool]) -> Vec<HbJunctionMeta> {
    let mut out = Vec::new();
    if !crate::dc_ac_adjoint::template_instancing_enabled() {
        return out;
    }
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return out;
    }
    let mut inst_by_dev: HashMap<usize, &TemplateInstance> =
        HashMap::with_capacity(set.instances.len());
    for inst in &set.instances {
        inst_by_dev.insert(inst.device, inst);
    }
    let charges = netlist.charges();
    for record in netlist.mos_devices() {
        if record.kind != crate::ekv::MosKind::Ekv {
            continue;
        }
        if !skip_devices.get(record.device).copied().unwrap_or(false) {
            continue;
        }
        let Some(inst) = inst_by_dev.get(&record.device) else {
            continue;
        };
        let mj = inst.slots[ekv_slot::MJ];
        if matches!(mj, ParamBinding::Const(v) if (v - 1.0).abs() <= 1e-6) {
            continue;
        }
        let cbd_cjo = inst.slots[ekv_slot::CBD];
        let cbs_cjo = inst.slots[ekv_slot::CBS];
        let pb = inst.slots[ekv_slot::PB];
        let fc = inst.slots[ekv_slot::FC];
        let cbd_port = if record.polarity.is_pmos() {
            (record.d, record.b)
        } else {
            (record.b, record.d)
        };
        let cbs_port = if record.polarity.is_pmos() {
            (record.s, record.b)
        } else {
            (record.b, record.s)
        };
        let mut used_cbd = false;
        for &qi in &record.charges {
            if Some(qi) == record.gate_charge
                || Some(qi) == record.drain_charge
                || Some(qi) == record.source_charge
            {
                continue;
            }
            let Some(chg) = charges.get(qi) else {
                continue;
            };
            if chg.ports.len() != 1 {
                continue;
            }
            let p0 = chg.ports[0];
            if chg.out_p != p0.0 || chg.out_n != p0.1 {
                continue;
            }
            let cjo = if cbd_port == cbs_port {
                if !used_cbd && !matches!(cbd_cjo, ParamBinding::Const(v) if v == 0.0) {
                    used_cbd = true;
                    cbd_cjo
                } else {
                    cbs_cjo
                }
            } else if p0 == cbd_port && !used_cbd {
                used_cbd = true;
                cbd_cjo
            } else if p0 == cbs_port {
                cbs_cjo
            } else {
                continue;
            };
            out.push(HbJunctionMeta {
                charge_idx: qi,
                ports: [p0.0, p0.1],
                bindings: clamp_junction_bindings(cjo, pb, mj, fc),
            });
        }
    }
    out
}

fn build_junction_template_programs() -> Option<(
    crate::adjoint::AdjointProgram,
    crate::adjoint::AdjointProgram,
)> {
    use zym_rules::{diff, simplify_fast};
    let mut jnet = NonlinearNetlist::new();
    let p = jnet.node("p");
    let n = jnet.node("n");
    let cjo_s = jnet.param("cjo");
    let vj_s = jnet.param("vj");
    let m_s = jnet.param("m");
    let fc_s = jnet.param("fc");
    let qi = jnet
        .add_junction_cap(
            p,
            n,
            ElemValue::Sym(cjo_s),
            ElemValue::Sym(vj_s),
            ElemValue::Sym(m_s),
            ElemValue::Sym(fc_s),
        )
        .ok()?;
    let q_expr = jnet.charges()[qi].charge;
    let arena = jnet.arena();
    let port0 = jnet.port_symbol(0);
    let dq_dvd = simplify_fast(arena, diff(arena, q_expr, port0));
    let dq_dcjo = simplify_fast(arena, diff(arena, q_expr, cjo_s));
    let dq_dvj = simplify_fast(arena, diff(arena, q_expr, vj_s));
    let dq_dm = simplify_fast(arena, diff(arena, q_expr, m_s));
    let dq_dfc = simplify_fast(arena, diff(arena, q_expr, fc_s));
    let inputs = [port0, cjo_s, vj_s, m_s, fc_s];
    let fwd =
        crate::adjoint::AdjointProgram::compile(arena, &[], &[q_expr, dq_dvd], &inputs, false)
            .ok()?;
    let part = crate::adjoint::AdjointProgram::compile(
        arena,
        &[],
        &[dq_dcjo, dq_dvj, dq_dm, dq_dfc],
        &inputs,
        false,
    )
    .ok()?;
    Some((fwd, part))
}

/// Intrinsic EKV charges (`gate`, `drain`, `source`) and extrinsic bulk
/// junction charges (`CBD`, `CBS`) that can be routed through
/// [`HbTemplatedCharge`], leaving non-EKV charges inline.
pub(crate) fn templated_charge_flags(
    netlist: &NonlinearNetlist,
    skip_devices: &[bool],
) -> Vec<bool> {
    let mut flags = vec![false; netlist.charges().len()];
    if !crate::dc_ac_adjoint::template_instancing_enabled() {
        return flags;
    }
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return flags;
    }
    for record in netlist.mos_devices() {
        if record.kind != crate::ekv::MosKind::Ekv {
            continue;
        }
        if !skip_devices.get(record.device).copied().unwrap_or(false) {
            continue;
        }
        if netlist.ekv_values_of(record.device).is_none() {
            continue;
        }
        for idx in [
            record.gate_charge,
            record.drain_charge,
            record.source_charge,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(charge) = netlist.charges().get(idx) {
                if charge.ports.len() <= 3 {
                    flags[idx] = true;
                }
            }
        }
    }
    for j in collect_ekv_junctions(netlist, skip_devices) {
        flags[j.charge_idx] = true;
    }
    flags
}

/// Sampled Harmonic Balance charge-half programme (`Q_g/Q_d/Q_s`,
/// `Q_bd/Q_bs`, and `dQ/dv_j`) grouped per `(shape, instance)` for
/// `O(M * N_dev)` zero-alloc evaluation.
#[derive(Clone)]
pub(crate) struct HbTemplatedCharge {
    pub inner: Option<crate::dc_nonlinear::TemplatedCharge>,
    /// `[shape][inst_pos..inst_pos+1]` offsets into `val_entries[shape]`.
    pub val_off: Vec<Vec<u32>>,
    /// `(local_value_out, global_tout_row)`.
    pub val_entries: Vec<Vec<(u32, u32)>>,
    /// `[shape][inst_pos..inst_pos+1]` offsets into `deriv_entries[shape]`.
    pub deriv_off: Vec<Vec<u32>>,
    /// `(local_deriv_out, global_tout_row)`.
    pub deriv_entries: Vec<Vec<(u32, u32)>>,
    /// 1-shape template for EKV extrinsic bulk junctions (`[Q, dQ/dvd]`).
    pub junction_fwd: Option<crate::adjoint::AdjointProgram>,
    pub junction_instances: Vec<HbJunctionInst>,
}

/// Builds [`HbTemplatedCharge`] for HB's charge half.
///
/// `charge_owner[o]` is `(charge_idx, port_idx)` for each `dQ/dv` row inside
/// `nl_charge_prog`, or `(u32::MAX, u32::MAX)` for `Q` value rows; `charge_offset`
/// is `nl_charge_offset`; `charge_value_outs[q]` is the global `tout` row of
/// `Q_q`.
pub(crate) fn build_hb_templated_charge(
    netlist: &NonlinearNetlist,
    skip_devices: &[bool],
    charge_owner: &[(u32, u32)],
    charge_offset: usize,
    charge_value_outs: &[u32],
) -> Option<HbTemplatedCharge> {
    let inner = build_templated_charge(netlist, charge_owner.len(), charge_owner);
    let mut val_off = Vec::new();
    let mut val_entries = Vec::new();
    let mut deriv_off = Vec::new();
    let mut deriv_entries = Vec::new();

    if let Some(ref inner_ref) = inner {
        let n_shapes = inner_ref.programs.len();
        val_off.reserve(n_shapes);
        val_entries.reserve(n_shapes);
        deriv_off.reserve(n_shapes);
        deriv_entries.reserve(n_shapes);
        for shape in 0..n_shapes {
            let insts = &inner_ref.shape_instances[shape];
            let mut vo = vec![0u32];
            let mut ve: Vec<(u32, u32)> = Vec::new();
            let mut doff = vec![0u32];
            let mut de: Vec<(u32, u32)> = Vec::new();
            for &inst in insts {
                for &(rs, local, ri, charge) in &inner_ref.value_rows {
                    if rs == shape as u32 && ri == inst {
                        if let Some(&global_row) = charge_value_outs.get(charge as usize) {
                            ve.push((local, global_row));
                        }
                    }
                }
                vo.push(ve.len() as u32);
                for row in &inner_ref.rows {
                    if row.shape == shape as u32 && row.inst == inst {
                        de.push((row.local, charge_offset as u32 + row.out));
                    }
                }
                doff.push(de.len() as u32);
            }
            val_off.push(vo);
            val_entries.push(ve);
            deriv_off.push(doff);
            deriv_entries.push(de);
        }
    }

    let j_metas = collect_ekv_junctions(netlist, skip_devices);
    let mut junction_instances = Vec::with_capacity(j_metas.len());
    let junction_fwd = if !j_metas.is_empty() {
        let (fwd, _) = build_junction_template_programs()?;
        for meta in j_metas {
            let val_out = charge_value_outs[meta.charge_idx];
            let local_deriv = charge_owner
                .iter()
                .position(|&(c, p)| c == meta.charge_idx as u32 && p == 0)?;
            junction_instances.push(HbJunctionInst {
                ports: meta.ports,
                bindings: meta.bindings,
                val_out,
                deriv_out: charge_offset as u32 + local_deriv as u32,
            });
        }
        Some(fwd)
    } else {
        None
    };

    let has_intrinsic =
        !val_entries.iter().all(|v| v.is_empty()) || !deriv_entries.iter().all(|v| v.is_empty());
    if !has_intrinsic && junction_instances.is_empty() {
        return None;
    }

    Some(HbTemplatedCharge {
        inner: if has_intrinsic { inner } else { None },
        val_off,
        val_entries,
        deriv_off,
        deriv_entries,
        junction_fwd,
        junction_instances,
    })
}

/// Evaluates [`HbTemplatedCharge`] over `m` HB time samples for one corner `lane`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hb_charge_rows_sampled(
    tpl: &HbTemplatedCharge,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    scratch: &mut ForwardEvalScratch,
    out: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let kernel = crate::dc_simd::RealKernel::Scalar;
    let inst_w = kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * inst_w {
        scratch.vars.resize(n_in * inst_w, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        let p = unsafe { scratch.vars.as_ptr().add(i * inst_w) };
        scratch.var_ptrs.push(p);
    }

    if let Some(inner) = &tpl.inner {
        for shape in 0..inner.programs.len() {
            let deriv_prog = &inner.programs[shape];
            let val_prog = &inner.value_programs[shape];
            let n_deriv_out = deriv_prog.output_count();
            let n_val_out = val_prog.output_count();
            if n_deriv_out == 0 && n_val_out == 0 {
                continue;
            }
            let insts = &inner.shape_instances[shape];
            if insts.is_empty() {
                continue;
            }
            let need_outs = n_deriv_out.max(n_val_out);
            if scratch.outs.len() < need_outs * inst_w {
                scratch.outs.resize(need_outs * inst_w, 0.0);
            }
            let vo = &tpl.val_off[shape];
            let ve = &tpl.val_entries[shape];
            let doff = &tpl.deriv_off[shape];
            let de = &tpl.deriv_entries[shape];

            for q in 0..m {
                for lane0 in (0..insts.len()).step_by(inst_w) {
                    for l in 0..inst_w {
                        let inst = *insts
                            .get(lane0 + l)
                            .unwrap_or_else(|| insts.last().unwrap());
                        let ports = inner.ports[inst as usize];
                        let at = |node: NodeId| -> f64 {
                            match node_row.get(node.0 as usize) {
                                Some(&row) if row != u32::MAX => {
                                    let src = (row as usize * m + q) * w + lane;
                                    vt.get(src).copied().unwrap_or(0.0)
                                }
                                _ => 0.0,
                            }
                        };
                        scratch.vars[l] = at(ports[0][0]) - at(ports[0][1]);
                        scratch.vars[inst_w + l] = at(ports[1][0]) - at(ports[1][1]);
                        scratch.vars[2 * inst_w + l] = at(ports[2][0]) - at(ports[2][1]);
                        let bindings = &inner.slots[inst as usize];
                        let row = lane * n_params;
                        for k in 0..COUNT {
                            scratch.vars[(3 + k) * inst_w + l] = match bindings.get(k) {
                                Some(b) => b.resolve(&params[row..row + n_params]),
                                None => 0.0,
                            };
                        }
                    }
                    if n_val_out > 0 {
                        scratch.out_ptrs.clear();
                        for k in 0..n_val_out {
                            scratch
                                .out_ptrs
                                .push(unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) });
                        }
                        val_prog.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, inst_w)?;
                        for l in 0..inst_w {
                            let pos = lane0 + l;
                            if pos >= insts.len() {
                                break;
                            }
                            let lo = vo[pos] as usize;
                            let hi = vo[pos + 1] as usize;
                            for &(local, global_row) in &ve[lo..hi] {
                                let src = local as usize * inst_w + l;
                                let dst = (global_row as usize * m + q) * w + lane;
                                if src < scratch.outs.len() && dst < out.len() {
                                    out[dst] = scratch.outs[src];
                                }
                            }
                        }
                    }
                    if n_deriv_out > 0 {
                        scratch.out_ptrs.clear();
                        for k in 0..n_deriv_out {
                            scratch
                                .out_ptrs
                                .push(unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) });
                        }
                        deriv_prog.run_real(
                            kernel,
                            &scratch.var_ptrs,
                            &scratch.out_ptrs,
                            inst_w,
                        )?;
                        for l in 0..inst_w {
                            let pos = lane0 + l;
                            if pos >= insts.len() {
                                break;
                            }
                            let lo = doff[pos] as usize;
                            let hi = doff[pos + 1] as usize;
                            for &(local, global_row) in &de[lo..hi] {
                                let src = local as usize * inst_w + l;
                                let dst = (global_row as usize * m + q) * w + lane;
                                if src < scratch.outs.len() && dst < out.len() {
                                    out[dst] = scratch.outs[src];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(jfwd) = &tpl.junction_fwd {
        let j_in = 5usize;
        if scratch.vars.len() < j_in {
            scratch.vars.resize(j_in, 0.0);
        }
        if scratch.outs.len() < 2 {
            scratch.outs.resize(2, 0.0);
        }
        scratch.var_ptrs.clear();
        for i in 0..j_in {
            scratch
                .var_ptrs
                .push(unsafe { scratch.vars.as_ptr().add(i) });
        }
        scratch.out_ptrs.clear();
        for i in 0..2 {
            scratch
                .out_ptrs
                .push(unsafe { scratch.outs.as_mut_ptr().add(i) });
        }
        let prow = &params[lane * n_params..(lane + 1) * n_params];
        for j in &tpl.junction_instances {
            for k in 0..4 {
                scratch.vars[1 + k] = j.bindings[k].resolve(prow);
            }
            for q in 0..m {
                let at = |node: NodeId| -> f64 {
                    match node_row.get(node.0 as usize) {
                        Some(&row) if row != u32::MAX => {
                            let src = (row as usize * m + q) * w + lane;
                            vt.get(src).copied().unwrap_or(0.0)
                        }
                        _ => 0.0,
                    }
                };
                scratch.vars[0] = at(j.ports[0]) - at(j.ports[1]);
                jfwd.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, 1)?;
                out[(j.val_out as usize * m + q) * w + lane] = scratch.outs[0];
                out[(j.deriv_out as usize * m + q) * w + lane] = scratch.outs[1];
            }
        }
    }
    Ok(())
}

/// Templated HB parameter partials (`dI/dp`, intrinsic `dQ/dp`, and
/// extrinsic bulk junction `dQ/dp`) grouped per `(shape, instance)` so 120-FET
/// HB adjoints stay `O(#shapes)` in SSA ops and zero-allocation at runtime.
#[derive(Clone)]
pub(crate) struct TemplatedHbPartials {
    pub cur_programs: Vec<crate::adjoint::AdjointProgram>,
    pub chg_programs: Vec<crate::adjoint::AdjointProgram>,
    pub shape_instances: Vec<Vec<u32>>,
    pub ports: Vec<[[NodeId; 2]; 3]>,
    pub slots: Vec<Vec<ParamBinding>>,
    /// `[shape][inst_pos..inst_pos+1]` offsets into `cur_entries[shape]`.
    pub cur_off: Vec<Vec<u32>>,
    /// `(local_out, param_idx, scale, spec_idx)`.
    pub cur_entries: Vec<Vec<(u32, u32, f64, u32)>>,
    /// `[shape][inst_pos..inst_pos+1]` offsets into `chg_entries[shape]`.
    pub chg_off: Vec<Vec<u32>>,
    /// `(local_out, param_idx, scale, spec_idx)`.
    pub chg_entries: Vec<Vec<(u32, u32, f64, u32)>>,
    pub junction_prog: Option<crate::adjoint::AdjointProgram>,
    /// `(ports, bindings, spec_idx, [(local_out, param, scale)])`.
    pub junction_rows: Vec<(HbJunctionInst, u32, Vec<(u32, u32, f64)>)>,
    /// Source-index mask (`0..n_devs + n_charges`) covered by this plan.
    pub covered_sources: Vec<bool>,
}

/// Builds [`TemplatedHbPartials`] for templated EKV devices, intrinsic charges,
/// and extrinsic bulk junction charges.
pub(crate) fn build_templated_hb_partials(
    netlist: &NonlinearNetlist,
    skip_devices: &[bool],
    skip_charges: &[bool],
) -> Option<TemplatedHbPartials> {
    if !crate::dc_ac_adjoint::template_instancing_enabled() {
        return None;
    }
    let set = collect_ekv_templates(netlist);
    if !set.active {
        return None;
    }
    let mut bodies: Vec<TemplateBody> = Vec::with_capacity(set.templates.len());
    for t in &set.templates {
        let inst = set
            .instances
            .iter()
            .find(|i| i.template == bodies.len() as u32)?;
        let values = netlist.ekv_values_of(inst.device)?;
        let body =
            build_template_body(netlist, &values, t.key.feature_mask, &t.active_slots).ok()?;
        bodies.push(body);
    }
    if bodies.len() != set.templates.len() {
        return None;
    }

    let n_devs = netlist.devices().len();
    let n_charges = netlist.charges().len();
    let mut covered_sources = vec![false; n_devs + n_charges];
    let mut cur_programs = Vec::with_capacity(bodies.len());
    let mut chg_programs = Vec::with_capacity(bodies.len());
    let mut shape_instances: Vec<Vec<u32>> = vec![Vec::new(); bodies.len()];
    let mut ports: Vec<[[NodeId; 2]; 3]> = vec![[[NodeId(0); 2]; 3]; n_devs];
    let mut slots: Vec<Vec<ParamBinding>> = vec![Vec::new(); n_devs];
    let mut cur_off = Vec::with_capacity(bodies.len());
    let mut cur_entries = Vec::with_capacity(bodies.len());
    let mut chg_off = Vec::with_capacity(bodies.len());
    let mut chg_entries = Vec::with_capacity(bodies.len());

    for (shape, body) in bodies.iter().enumerate() {
        let arena = body.owner.arena();
        let mut inputs: Vec<SymbolId> = (0..3)
            .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
            .collect();
        for k in 0..ekv_slot::COUNT {
            inputs.push(arena.symbol(&slot_symbol_name(k)));
        }

        let cur_prog = if body.first_slot.is_empty() {
            crate::adjoint::AdjointProgram::empty()
        } else {
            let exprs: Vec<ExprId> = body.first_slot.iter().map(|(_, e)| *e).collect();
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?
        };
        let chg_prog = if body.first_charge_slot.is_empty() {
            crate::adjoint::AdjointProgram::empty()
        } else {
            let exprs: Vec<ExprId> = body.first_charge_slot.iter().map(|(_, _, e)| *e).collect();
            crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, &inputs, false).ok()?
        };
        cur_programs.push(cur_prog);
        chg_programs.push(chg_prog);

        let mut co = vec![0u32];
        let mut ce: Vec<(u32, u32, f64, u32)> = Vec::new();
        let mut qo = vec![0u32];
        let mut qe: Vec<(u32, u32, f64, u32)> = Vec::new();

        for inst in set
            .instances
            .iter()
            .filter(|i| i.template as usize == shape)
        {
            let dev = inst.device;
            let [d, g, s, b] = inst.nodes;
            ports[dev] = [[g, b], [s, b], [d, b]];
            slots[dev] = inst.slots.clone();
            shape_instances[shape].push(dev as u32);

            if skip_devices.get(dev).copied().unwrap_or(false) {
                covered_sources[dev] = true;
                for (local, &(slot, _)) in body.first_slot.iter().enumerate() {
                    if let Some((param, scale)) = inst.slots[slot as usize].param_derivative() {
                        ce.push((local as u32, param, scale, dev as u32));
                    }
                }
            }
            co.push(ce.len() as u32);

            let real: Vec<usize> = netlist
                .mos_devices()
                .iter()
                .find(|r| r.device == dev)
                .map(|r| {
                    [r.gate_charge, r.drain_charge, r.source_charge]
                        .into_iter()
                        .flatten()
                        .collect()
                })
                .unwrap_or_default();
            for &chg in &real {
                if skip_charges.get(chg).copied().unwrap_or(false) {
                    covered_sources[n_devs + chg] = true;
                }
            }
            if !real.is_empty() {
                for (local, &(ci, slot, _)) in body.first_charge_slot.iter().enumerate() {
                    let Some(&chg) = real.get(ci as usize) else {
                        continue;
                    };
                    if !skip_charges.get(chg).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some((param, scale)) = inst.slots[slot as usize].param_derivative() {
                        qe.push((local as u32, param, scale, (n_devs + chg) as u32));
                    }
                }
            }
            qo.push(qe.len() as u32);
        }
        cur_off.push(co);
        cur_entries.push(ce);
        chg_off.push(qo);
        chg_entries.push(qe);
    }

    let j_metas = collect_ekv_junctions(netlist, skip_devices);
    let mut junction_rows = Vec::new();
    let junction_prog = if !j_metas.is_empty() {
        let (_, jpart) = build_junction_template_programs()?;
        for meta in j_metas {
            if !skip_charges.get(meta.charge_idx).copied().unwrap_or(false) {
                continue;
            }
            covered_sources[n_devs + meta.charge_idx] = true;
            let mut prows = Vec::new();
            for (local, b) in meta.bindings.iter().enumerate() {
                if let Some((param, scale)) = b.param_derivative() {
                    prows.push((local as u32, param, scale));
                }
            }
            if !prows.is_empty() {
                junction_rows.push((
                    HbJunctionInst {
                        ports: meta.ports,
                        bindings: meta.bindings,
                        val_out: 0,
                        deriv_out: 0,
                    },
                    (n_devs + meta.charge_idx) as u32,
                    prows,
                ));
            }
        }
        if junction_rows.is_empty() {
            None
        } else {
            Some(jpart)
        }
    } else {
        None
    };

    if !covered_sources.iter().any(|&b| b) {
        return None;
    }

    Some(TemplatedHbPartials {
        cur_programs,
        chg_programs,
        shape_instances,
        ports,
        slots,
        cur_off,
        cur_entries,
        chg_off,
        chg_entries,
        junction_prog,
        junction_rows,
        covered_sources,
    })
}

/// Evaluates [`TemplatedHbPartials`] over `m` HB time samples for one corner `lane`,
/// accumulating `-w_nl * dR/dp` into `grad`. Zero heap allocations after warm-up.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hb_partials_sampled_into(
    tpl: &TemplatedHbPartials,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    w_nl: &[f64],
    scratch: &mut ForwardEvalScratch,
    grad: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let kernel = crate::dc_simd::RealKernel::Scalar;
    let inst_w = kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * inst_w {
        scratch.vars.resize(n_in * inst_w, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        scratch
            .var_ptrs
            .push(unsafe { scratch.vars.as_ptr().add(i * inst_w) });
    }

    for shape in 0..tpl.cur_programs.len() {
        let cur_prog = &tpl.cur_programs[shape];
        let chg_prog = &tpl.chg_programs[shape];
        let n_cur_out = cur_prog.output_count();
        let n_chg_out = chg_prog.output_count();
        let ce = &tpl.cur_entries[shape];
        let qe = &tpl.chg_entries[shape];
        let run_cur = n_cur_out > 0 && !ce.is_empty();
        let run_chg = n_chg_out > 0 && !qe.is_empty();
        if !run_cur && !run_chg {
            continue;
        }
        let insts = &tpl.shape_instances[shape];
        if insts.is_empty() {
            continue;
        }
        let need_outs = n_cur_out.max(n_chg_out);
        if scratch.outs.len() < need_outs * inst_w {
            scratch.outs.resize(need_outs * inst_w, 0.0);
        }
        let co = &tpl.cur_off[shape];
        let qo = &tpl.chg_off[shape];

        for q in 0..m {
            for lane0 in (0..insts.len()).step_by(inst_w) {
                for l in 0..inst_w {
                    let inst = *insts
                        .get(lane0 + l)
                        .unwrap_or_else(|| insts.last().unwrap());
                    let ports = tpl.ports[inst as usize];
                    let at = |node: NodeId| -> f64 {
                        match node_row.get(node.0 as usize) {
                            Some(&row) if row != u32::MAX => {
                                let src = (row as usize * m + q) * w + lane;
                                vt.get(src).copied().unwrap_or(0.0)
                            }
                            _ => 0.0,
                        }
                    };
                    scratch.vars[l] = at(ports[0][0]) - at(ports[0][1]);
                    scratch.vars[inst_w + l] = at(ports[1][0]) - at(ports[1][1]);
                    scratch.vars[2 * inst_w + l] = at(ports[2][0]) - at(ports[2][1]);
                    let bindings = &tpl.slots[inst as usize];
                    let row = lane * n_params;
                    for k in 0..COUNT {
                        scratch.vars[(3 + k) * inst_w + l] = match bindings.get(k) {
                            Some(b) => b.resolve(&params[row..row + n_params]),
                            None => 0.0,
                        };
                    }
                }
                if run_cur {
                    scratch.out_ptrs.clear();
                    for k in 0..n_cur_out {
                        scratch
                            .out_ptrs
                            .push(unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) });
                    }
                    cur_prog.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, inst_w)?;
                    for l in 0..inst_w {
                        let pos = lane0 + l;
                        if pos >= insts.len() {
                            break;
                        }
                        let lo = co[pos] as usize;
                        let hi = co[pos + 1] as usize;
                        for &(local, param, scale, spec) in &ce[lo..hi] {
                            let val = scratch.outs[local as usize * inst_w + l];
                            let wt = w_nl[(spec as usize * m + q) * w + lane];
                            grad[param as usize * w + lane] -= wt * val * scale;
                        }
                    }
                }
                if run_chg {
                    scratch.out_ptrs.clear();
                    for k in 0..n_chg_out {
                        scratch
                            .out_ptrs
                            .push(unsafe { scratch.outs.as_mut_ptr().add(k * inst_w) });
                    }
                    chg_prog.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, inst_w)?;
                    for l in 0..inst_w {
                        let pos = lane0 + l;
                        if pos >= insts.len() {
                            break;
                        }
                        let lo = qo[pos] as usize;
                        let hi = qo[pos + 1] as usize;
                        for &(local, param, scale, spec) in &qe[lo..hi] {
                            let val = scratch.outs[local as usize * inst_w + l];
                            let wt = w_nl[(spec as usize * m + q) * w + lane];
                            grad[param as usize * w + lane] -= wt * val * scale;
                        }
                    }
                }
            }
        }
    }

    if let Some(jprog) = &tpl.junction_prog {
        let j_in = 5usize;
        if scratch.vars.len() < j_in {
            scratch.vars.resize(j_in, 0.0);
        }
        if scratch.outs.len() < 4 {
            scratch.outs.resize(4, 0.0);
        }
        scratch.var_ptrs.clear();
        for i in 0..j_in {
            scratch
                .var_ptrs
                .push(unsafe { scratch.vars.as_ptr().add(i) });
        }
        scratch.out_ptrs.clear();
        for i in 0..4 {
            scratch
                .out_ptrs
                .push(unsafe { scratch.outs.as_mut_ptr().add(i) });
        }
        let prow = &params[lane * n_params..(lane + 1) * n_params];
        for (j, spec, prows) in &tpl.junction_rows {
            for k in 0..4 {
                scratch.vars[1 + k] = j.bindings[k].resolve(prow);
            }
            for q in 0..m {
                let at = |node: NodeId| -> f64 {
                    match node_row.get(node.0 as usize) {
                        Some(&row) if row != u32::MAX => {
                            let src = (row as usize * m + q) * w + lane;
                            vt.get(src).copied().unwrap_or(0.0)
                        }
                        _ => 0.0,
                    }
                };
                scratch.vars[0] = at(j.ports[0]) - at(j.ports[1]);
                jprog.run_real(kernel, &scratch.var_ptrs, &scratch.out_ptrs, 1)?;
                let wt = w_nl[(*spec as usize * m + q) * w + lane];
                for &(local, param, scale) in prows {
                    let val = scratch.outs[local as usize];
                    grad[param as usize * w + lane] -= wt * val * scale;
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn sample_at_node(
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    q: usize,
    node: NodeId,
) -> f64 {
    match node_row.get(node.0 as usize) {
        Some(&row) if row != u32::MAX => {
            let src = (row as usize * m + q) * w + lane;
            vt.get(src).copied().unwrap_or(0.0)
        }
        _ => 0.0,
    }
}

/// Sample-vectorized [`TemplatedForward`] evaluator over `m` torus samples for one corner `lane`.
///
/// Batches `sw = sample_kernel.width()` time samples per JIT call so single-corner
/// two-tone HB fills native AVX-512 / AVX2 lanes without padded corner waste.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_forward_rows_sampled_simd(
    forward: &TemplatedForward,
    sample_kernel: crate::dc_simd::RealKernel,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    scratch: &mut ForwardEvalScratch,
    out: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let sw = sample_kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * sw {
        scratch.vars.resize(n_in * sw, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        scratch
            .var_ptrs
            .push(unsafe { scratch.vars.as_ptr().add(i * sw) });
    }
    let prow = &params[lane * n_params..(lane + 1) * n_params];

    for (shape, program) in forward.programs.iter().enumerate() {
        let n_out = program.output_count();
        if n_out == 0 {
            continue;
        }
        let insts = &forward.shape_instances[shape];
        if insts.is_empty() {
            continue;
        }
        if scratch.outs.len() < n_out * sw {
            scratch.outs.resize(n_out * sw, 0.0);
        }
        scratch.out_ptrs.clear();
        for k in 0..n_out {
            scratch
                .out_ptrs
                .push(unsafe { scratch.outs.as_mut_ptr().add(k * sw) });
        }
        let s_off = &forward.inst_row_off[shape];
        let s_rows = &forward.inst_rows[shape];

        for (pos, &inst) in insts.iter().enumerate() {
            let lo = s_off[pos] as usize;
            let hi = s_off[pos + 1] as usize;
            if lo == hi {
                continue;
            }
            let bindings = &forward.slots[inst as usize];
            for k in 0..COUNT {
                let v = match bindings.get(k) {
                    Some(b) => b.resolve(prow),
                    None => 0.0,
                };
                let dst = (3 + k) * sw;
                scratch.vars[dst..dst + sw].fill(v);
            }
            let ports = forward.ports[inst as usize];
            for q0 in (0..m).step_by(sw) {
                let valid = (m - q0).min(sw);
                for l in 0..sw {
                    let q = q0 + l.min(valid - 1);
                    scratch.vars[l] = sample_at_node(node_row, vt, m, w, lane, q, ports[0][0])
                        - sample_at_node(node_row, vt, m, w, lane, q, ports[0][1]);
                    scratch.vars[sw + l] = sample_at_node(node_row, vt, m, w, lane, q, ports[1][0])
                        - sample_at_node(node_row, vt, m, w, lane, q, ports[1][1]);
                    scratch.vars[2 * sw + l] =
                        sample_at_node(node_row, vt, m, w, lane, q, ports[2][0])
                            - sample_at_node(node_row, vt, m, w, lane, q, ports[2][1]);
                }
                program.run_real(sample_kernel, &scratch.var_ptrs, &scratch.out_ptrs, sw)?;
                for &(local, dense) in &s_rows[lo..hi] {
                    let src_base = local as usize * sw;
                    for l in 0..valid {
                        let dst = (dense as usize * m + (q0 + l)) * w + lane;
                        if src_base + l < scratch.outs.len() && dst < out.len() {
                            out[dst] = scratch.outs[src_base + l];
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Sample-vectorized [`HbTemplatedCharge`] evaluator over `m` torus samples for one corner `lane`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hb_charge_rows_sampled_simd(
    tpl: &HbTemplatedCharge,
    sample_kernel: crate::dc_simd::RealKernel,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    scratch: &mut ForwardEvalScratch,
    out: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let sw = sample_kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * sw {
        scratch.vars.resize(n_in * sw, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        scratch
            .var_ptrs
            .push(unsafe { scratch.vars.as_ptr().add(i * sw) });
    }
    let prow = &params[lane * n_params..(lane + 1) * n_params];

    if let Some(inner) = &tpl.inner {
        for shape in 0..inner.programs.len() {
            let deriv_prog = &inner.programs[shape];
            let val_prog = &inner.value_programs[shape];
            let n_deriv_out = deriv_prog.output_count();
            let n_val_out = val_prog.output_count();
            if n_deriv_out == 0 && n_val_out == 0 {
                continue;
            }
            let insts = &inner.shape_instances[shape];
            if insts.is_empty() {
                continue;
            }
            let need_outs = n_deriv_out.max(n_val_out);
            if scratch.outs.len() < need_outs * sw {
                scratch.outs.resize(need_outs * sw, 0.0);
            }
            let vo = &tpl.val_off[shape];
            let ve = &tpl.val_entries[shape];
            let doff = &tpl.deriv_off[shape];
            let de = &tpl.deriv_entries[shape];

            for (pos, &inst) in insts.iter().enumerate() {
                let vlo = vo[pos] as usize;
                let vhi = vo[pos + 1] as usize;
                let dlo = doff[pos] as usize;
                let dhi = doff[pos + 1] as usize;
                if vlo == vhi && dlo == dhi {
                    continue;
                }
                let bindings = &inner.slots[inst as usize];
                for k in 0..COUNT {
                    let v = match bindings.get(k) {
                        Some(b) => b.resolve(prow),
                        None => 0.0,
                    };
                    let dst = (3 + k) * sw;
                    scratch.vars[dst..dst + sw].fill(v);
                }
                let ports = inner.ports[inst as usize];
                for q0 in (0..m).step_by(sw) {
                    let valid = (m - q0).min(sw);
                    for l in 0..sw {
                        let q = q0 + l.min(valid - 1);
                        scratch.vars[l] = sample_at_node(node_row, vt, m, w, lane, q, ports[0][0])
                            - sample_at_node(node_row, vt, m, w, lane, q, ports[0][1]);
                        scratch.vars[sw + l] =
                            sample_at_node(node_row, vt, m, w, lane, q, ports[1][0])
                                - sample_at_node(node_row, vt, m, w, lane, q, ports[1][1]);
                        scratch.vars[2 * sw + l] =
                            sample_at_node(node_row, vt, m, w, lane, q, ports[2][0])
                                - sample_at_node(node_row, vt, m, w, lane, q, ports[2][1]);
                    }
                    if n_val_out > 0 && vlo < vhi {
                        scratch.out_ptrs.clear();
                        for k in 0..n_val_out {
                            scratch
                                .out_ptrs
                                .push(unsafe { scratch.outs.as_mut_ptr().add(k * sw) });
                        }
                        val_prog.run_real(
                            sample_kernel,
                            &scratch.var_ptrs,
                            &scratch.out_ptrs,
                            sw,
                        )?;
                        for &(local, global_row) in &ve[vlo..vhi] {
                            let src_base = local as usize * sw;
                            for l in 0..valid {
                                let dst = (global_row as usize * m + (q0 + l)) * w + lane;
                                if src_base + l < scratch.outs.len() && dst < out.len() {
                                    out[dst] = scratch.outs[src_base + l];
                                }
                            }
                        }
                    }
                    if n_deriv_out > 0 && dlo < dhi {
                        scratch.out_ptrs.clear();
                        for k in 0..n_deriv_out {
                            scratch
                                .out_ptrs
                                .push(unsafe { scratch.outs.as_mut_ptr().add(k * sw) });
                        }
                        deriv_prog.run_real(
                            sample_kernel,
                            &scratch.var_ptrs,
                            &scratch.out_ptrs,
                            sw,
                        )?;
                        for &(local, global_row) in &de[dlo..dhi] {
                            let src_base = local as usize * sw;
                            for l in 0..valid {
                                let dst = (global_row as usize * m + (q0 + l)) * w + lane;
                                if src_base + l < scratch.outs.len() && dst < out.len() {
                                    out[dst] = scratch.outs[src_base + l];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(jfwd) = &tpl.junction_fwd {
        let j_in = 5usize;
        if scratch.vars.len() < j_in * sw {
            scratch.vars.resize(j_in * sw, 0.0);
        }
        if scratch.outs.len() < 2 * sw {
            scratch.outs.resize(2 * sw, 0.0);
        }
        scratch.var_ptrs.clear();
        for i in 0..j_in {
            scratch
                .var_ptrs
                .push(unsafe { scratch.vars.as_ptr().add(i * sw) });
        }
        scratch.out_ptrs.clear();
        for i in 0..2 {
            scratch
                .out_ptrs
                .push(unsafe { scratch.outs.as_mut_ptr().add(i * sw) });
        }
        for j in &tpl.junction_instances {
            for k in 0..4 {
                let v = j.bindings[k].resolve(prow);
                let dst = (1 + k) * sw;
                scratch.vars[dst..dst + sw].fill(v);
            }
            for q0 in (0..m).step_by(sw) {
                let valid = (m - q0).min(sw);
                for l in 0..sw {
                    let q = q0 + l.min(valid - 1);
                    scratch.vars[l] = sample_at_node(node_row, vt, m, w, lane, q, j.ports[0])
                        - sample_at_node(node_row, vt, m, w, lane, q, j.ports[1]);
                }
                jfwd.run_real(sample_kernel, &scratch.var_ptrs, &scratch.out_ptrs, sw)?;
                for l in 0..valid {
                    let q = q0 + l;
                    out[(j.val_out as usize * m + q) * w + lane] = scratch.outs[l];
                    out[(j.deriv_out as usize * m + q) * w + lane] = scratch.outs[sw + l];
                }
            }
        }
    }
    Ok(())
}

/// Sample-vectorized [`TemplatedHbPartials`] evaluator over `m` torus samples for one corner `lane`,
/// accumulating `-w_nl * dR/dp` into `grad`. Zero heap allocations after warm-up.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hb_partials_sampled_simd_into(
    tpl: &TemplatedHbPartials,
    sample_kernel: crate::dc_simd::RealKernel,
    node_row: &[u32],
    vt: &[f64],
    m: usize,
    w: usize,
    lane: usize,
    params: &[f64],
    n_params: usize,
    w_nl: &[f64],
    scratch: &mut ForwardEvalScratch,
    grad: &mut [f64],
) -> Result<(), crate::CircuitError> {
    use ekv_slot::COUNT;
    let sw = sample_kernel.width().max(1);
    let n_in = 3 + COUNT;
    if scratch.vars.len() < n_in * sw {
        scratch.vars.resize(n_in * sw, 0.0);
    }
    scratch.var_ptrs.clear();
    for i in 0..n_in {
        scratch
            .var_ptrs
            .push(unsafe { scratch.vars.as_ptr().add(i * sw) });
    }
    let prow = &params[lane * n_params..(lane + 1) * n_params];

    for shape in 0..tpl.cur_programs.len() {
        let cur_prog = &tpl.cur_programs[shape];
        let chg_prog = &tpl.chg_programs[shape];
        let n_cur_out = cur_prog.output_count();
        let n_chg_out = chg_prog.output_count();
        let ce = &tpl.cur_entries[shape];
        let qe = &tpl.chg_entries[shape];
        let run_cur = n_cur_out > 0 && !ce.is_empty();
        let run_chg = n_chg_out > 0 && !qe.is_empty();
        if !run_cur && !run_chg {
            continue;
        }
        let insts = &tpl.shape_instances[shape];
        if insts.is_empty() {
            continue;
        }
        let need_outs = n_cur_out.max(n_chg_out);
        if scratch.outs.len() < need_outs * sw {
            scratch.outs.resize(need_outs * sw, 0.0);
        }
        let co = &tpl.cur_off[shape];
        let qo = &tpl.chg_off[shape];

        for (pos, &inst) in insts.iter().enumerate() {
            let clo = co[pos] as usize;
            let chi = co[pos + 1] as usize;
            let qlo = qo[pos] as usize;
            let qhi = qo[pos + 1] as usize;
            if (!run_cur || clo == chi) && (!run_chg || qlo == qhi) {
                continue;
            }
            let bindings = &tpl.slots[inst as usize];
            for k in 0..COUNT {
                let v = match bindings.get(k) {
                    Some(b) => b.resolve(prow),
                    None => 0.0,
                };
                let dst = (3 + k) * sw;
                scratch.vars[dst..dst + sw].fill(v);
            }
            let ports = tpl.ports[inst as usize];
            for q0 in (0..m).step_by(sw) {
                let valid = (m - q0).min(sw);
                for l in 0..sw {
                    let q = q0 + l.min(valid - 1);
                    scratch.vars[l] = sample_at_node(node_row, vt, m, w, lane, q, ports[0][0])
                        - sample_at_node(node_row, vt, m, w, lane, q, ports[0][1]);
                    scratch.vars[sw + l] = sample_at_node(node_row, vt, m, w, lane, q, ports[1][0])
                        - sample_at_node(node_row, vt, m, w, lane, q, ports[1][1]);
                    scratch.vars[2 * sw + l] =
                        sample_at_node(node_row, vt, m, w, lane, q, ports[2][0])
                            - sample_at_node(node_row, vt, m, w, lane, q, ports[2][1]);
                }
                if run_cur && clo < chi {
                    scratch.out_ptrs.clear();
                    for k in 0..n_cur_out {
                        scratch
                            .out_ptrs
                            .push(unsafe { scratch.outs.as_mut_ptr().add(k * sw) });
                    }
                    cur_prog.run_real(sample_kernel, &scratch.var_ptrs, &scratch.out_ptrs, sw)?;
                    for &(local, param, scale, spec) in &ce[clo..chi] {
                        let src_base = local as usize * sw;
                        let mut acc = 0.0;
                        for l in 0..valid {
                            let val = scratch.outs[src_base + l];
                            let wt = w_nl[(spec as usize * m + (q0 + l)) * w + lane];
                            acc += wt * val * scale;
                        }
                        grad[param as usize * w + lane] -= acc;
                    }
                }
                if run_chg && qlo < qhi {
                    scratch.out_ptrs.clear();
                    for k in 0..n_chg_out {
                        scratch
                            .out_ptrs
                            .push(unsafe { scratch.outs.as_mut_ptr().add(k * sw) });
                    }
                    chg_prog.run_real(sample_kernel, &scratch.var_ptrs, &scratch.out_ptrs, sw)?;
                    for &(local, param, scale, spec) in &qe[qlo..qhi] {
                        let src_base = local as usize * sw;
                        let mut acc = 0.0;
                        for l in 0..valid {
                            let val = scratch.outs[src_base + l];
                            let wt = w_nl[(spec as usize * m + (q0 + l)) * w + lane];
                            acc += wt * val * scale;
                        }
                        grad[param as usize * w + lane] -= acc;
                    }
                }
            }
        }
    }

    if let Some(jprog) = &tpl.junction_prog {
        let j_in = 5usize;
        if scratch.vars.len() < j_in * sw {
            scratch.vars.resize(j_in * sw, 0.0);
        }
        if scratch.outs.len() < 4 * sw {
            scratch.outs.resize(4 * sw, 0.0);
        }
        scratch.var_ptrs.clear();
        for i in 0..j_in {
            scratch
                .var_ptrs
                .push(unsafe { scratch.vars.as_ptr().add(i * sw) });
        }
        scratch.out_ptrs.clear();
        for i in 0..4 {
            scratch
                .out_ptrs
                .push(unsafe { scratch.outs.as_mut_ptr().add(i * sw) });
        }
        for (j, spec, prows) in &tpl.junction_rows {
            if prows.is_empty() {
                continue;
            }
            for k in 0..4 {
                let v = j.bindings[k].resolve(prow);
                let dst = (1 + k) * sw;
                scratch.vars[dst..dst + sw].fill(v);
            }
            for q0 in (0..m).step_by(sw) {
                let valid = (m - q0).min(sw);
                for l in 0..sw {
                    let q = q0 + l.min(valid - 1);
                    scratch.vars[l] = sample_at_node(node_row, vt, m, w, lane, q, j.ports[0])
                        - sample_at_node(node_row, vt, m, w, lane, q, j.ports[1]);
                }
                jprog.run_real(sample_kernel, &scratch.var_ptrs, &scratch.out_ptrs, sw)?;
                for &(local, param, scale) in prows {
                    let src_base = local as usize * sw;
                    let mut acc = 0.0;
                    for l in 0..valid {
                        let val = scratch.outs[src_base + l];
                        let wt = w_nl[(*spec as usize * m + (q0 + l)) * w + lane];
                        acc += wt * val * scale;
                    }
                    grad[param as usize * w + lane] -= acc;
                }
            }
        }
    }
    Ok(())
}
