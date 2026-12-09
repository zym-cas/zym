//! Direct MNA stamping: symbolic (`SymMatrix`), semi-symbolic (`SPoly`) and
//! numeric AC coefficient tables.
//!
//! The semi-symbolic and AC paths never create Arena nodes: every matrix entry
//! is built as an exact `SPoly` / `f64` coefficient from the element list.

use std::collections::BTreeMap;

use malachite_base::num::arithmetic::traits::Gcd;
use malachite_nz::integer::Integer;
use zym_core::{Arena, BigArena, Coeff8, ExprId, RegionKind, SymbolId};
use zym_linalg::{MnaSystem, SPoly, SymMatrix};

use crate::netlist::{ElemValue, Element, Netlist, NodeId, GND};
use crate::CircuitError;

/// How the symbolic tier stamps a resistor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ResistorStamp {
    /// Native conductance stamp `1/R` (fewer unknowns).
    #[default]
    Conductance,
    /// Auxiliary branch `V_p - V_n - R*I = 0` (no `1/R` fractions, one extra
    /// unknown per resistor). Used for the 7/16-stage ladder A/B benchmark.
    Branch,
}

fn node_known(node: NodeId) -> bool {
    node != GND
}

fn add(matrix: &mut SymMatrix, arena: &Arena, r: usize, c: usize, value: ExprId) {
    if value == ExprId::ZERO {
        return;
    }
    let current = matrix.get(r, c);
    matrix.set(r, c, arena.add(RegionKind::Base, &[current, value]));
}

fn add_node_pair(matrix: &mut SymMatrix, arena: &Arena, p: NodeId, n: NodeId, value: ExprId) {
    if value == ExprId::ZERO {
        return;
    }
    if node_known(p) {
        let i = p.0 as usize - 1;
        add(matrix, arena, i, i, value);
    }
    if node_known(n) {
        let i = n.0 as usize - 1;
        add(matrix, arena, i, i, value);
    }
    if node_known(p) && node_known(n) {
        let (i, j) = (p.0 as usize - 1, n.0 as usize - 1);
        let neg = arena.neg(RegionKind::Base, value);
        add(matrix, arena, i, j, neg);
        add(matrix, arena, j, i, neg);
    }
}

/// Converts an element value to a symbolic expression.
fn value_expr(arena: &Arena, value: ElemValue) -> Result<ExprId, CircuitError> {
    let kind = RegionKind::Base;
    match value {
        ElemValue::Expr(e) => Ok(e),
        ElemValue::Sym(s) => Ok(arena.intern_sym(kind, s)),
        ElemValue::Rational(n, d) => Ok(arena.rat(kind, n, d)),
        ElemValue::Numeric(v) => {
            let (n, d) =
                crate::netlist::rationalize_f64(v).ok_or(CircuitError::NonRationalValue)?;
            if n < i64::MIN as i128
                || n > i64::MAX as i128
                || d > i64::MAX as i128
                || d < i64::MIN as i128
            {
                return Err(CircuitError::NonRationalValue);
            }
            Ok(arena.rat(kind, n as i64, d as i64))
        }
    }
}

fn inverse(arena: &Arena, value: ExprId) -> ExprId {
    let minus_one = arena.int(RegionKind::Base, -1);
    arena.pow(RegionKind::Base, value, minus_one)
}

/// Stamps the netlist into an exact symbolic MNA system.
pub fn stamp_symbolic(
    arena: &Arena,
    netlist: &Netlist,
    freq: SymbolId,
    resistor_mode: ResistorStamp,
) -> Result<(SymMatrix, Vec<ExprId>), CircuitError> {
    let base_unknowns = netlist.unknowns();
    let resistor_branches = if resistor_mode == ResistorStamp::Branch {
        netlist
            .elements()
            .iter()
            .filter(|e| matches!(e, Element::Resistor { .. }))
            .count()
    } else {
        0
    };
    let n = base_unknowns + resistor_branches;
    if n == 0 {
        return Err(CircuitError::Empty);
    }
    let mut matrix = SymMatrix::zeros(arena, n, n);
    let mut rhs = vec![ExprId::ZERO; n];
    let s = arena.intern_sym(RegionKind::Base, freq);
    let one = ExprId::ONE;
    let mut extra_branch = base_unknowns;

    for element in netlist.elements() {
        match element {
            Element::Resistor { p, n: q, val } => {
                let r = value_expr(arena, *val)?;
                if resistor_mode == ResistorStamp::Conductance {
                    let g = inverse(arena, r);
                    add_node_pair(&mut matrix, arena, *p, *q, g);
                } else {
                    let (p, q) = (*p, *q);
                    let b = extra_branch;
                    extra_branch += 1;
                    if node_known(p) {
                        add(&mut matrix, arena, b, p.0 as usize - 1, one);
                        add(&mut matrix, arena, p.0 as usize - 1, b, one);
                    }
                    if node_known(q) {
                        add(
                            &mut matrix,
                            arena,
                            b,
                            q.0 as usize - 1,
                            arena.neg(RegionKind::Base, one),
                        );
                        add(
                            &mut matrix,
                            arena,
                            q.0 as usize - 1,
                            b,
                            arena.neg(RegionKind::Base, one),
                        );
                    }
                    add(&mut matrix, arena, b, b, arena.neg(RegionKind::Base, r));
                }
            }
            Element::Conductance { p, n, val } => {
                let g = value_expr(arena, *val)?;
                add_node_pair(&mut matrix, arena, *p, *n, g);
            }
            Element::Capacitor { p, n, val } => {
                let c = value_expr(arena, *val)?;
                let y = arena.mul(RegionKind::Base, &[s, c]);
                add_node_pair(&mut matrix, arena, *p, *n, y);
            }
            Element::Inductor { p, n, val, branch } => {
                let l = value_expr(arena, *val)?;
                let b = netlist.branch_unknown(*branch);
                if node_known(*p) {
                    add(&mut matrix, arena, b, p.0 as usize - 1, one);
                    add(&mut matrix, arena, p.0 as usize - 1, b, one);
                }
                if node_known(*n) {
                    add(
                        &mut matrix,
                        arena,
                        b,
                        n.0 as usize - 1,
                        arena.neg(RegionKind::Base, one),
                    );
                    add(
                        &mut matrix,
                        arena,
                        n.0 as usize - 1,
                        b,
                        arena.neg(RegionKind::Base, one),
                    );
                }
                let sl = arena.mul(RegionKind::Base, &[s, l]);
                add(&mut matrix, arena, b, b, arena.neg(RegionKind::Base, sl));
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
            } => {
                let gm = value_expr(arena, *val)?;
                let neg = arena.neg(RegionKind::Base, gm);
                if node_known(*out_p) {
                    let r = out_p.0 as usize - 1;
                    if node_known(*ctrl_p) {
                        add(&mut matrix, arena, r, ctrl_p.0 as usize - 1, gm);
                    }
                    if node_known(*ctrl_n) {
                        add(&mut matrix, arena, r, ctrl_n.0 as usize - 1, neg);
                    }
                }
                if node_known(*out_n) {
                    let r = out_n.0 as usize - 1;
                    if node_known(*ctrl_p) {
                        add(&mut matrix, arena, r, ctrl_p.0 as usize - 1, neg);
                    }
                    if node_known(*ctrl_n) {
                        add(&mut matrix, arena, r, ctrl_n.0 as usize - 1, gm);
                    }
                }
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
                branch,
            } => {
                let gain = value_expr(arena, *val)?;
                let b = netlist.branch_unknown(*branch);
                let neg_gain = arena.neg(RegionKind::Base, gain);
                if node_known(*out_p) {
                    add(&mut matrix, arena, b, out_p.0 as usize - 1, one);
                    add(&mut matrix, arena, out_p.0 as usize - 1, b, one);
                }
                if node_known(*out_n) {
                    add(
                        &mut matrix,
                        arena,
                        b,
                        out_n.0 as usize - 1,
                        arena.neg(RegionKind::Base, one),
                    );
                    add(
                        &mut matrix,
                        arena,
                        out_n.0 as usize - 1,
                        b,
                        arena.neg(RegionKind::Base, one),
                    );
                }
                if node_known(*ctrl_p) {
                    add(&mut matrix, arena, b, ctrl_p.0 as usize - 1, neg_gain);
                }
                if node_known(*ctrl_n) {
                    add(&mut matrix, arena, b, ctrl_n.0 as usize - 1, gain);
                }
            }
            Element::Cccs {
                out_p,
                out_n,
                sense,
                val,
            } => {
                let gain = value_expr(arena, *val)?;
                let col = netlist.branch_unknown(*sense);
                let neg = arena.neg(RegionKind::Base, gain);
                if node_known(*out_p) {
                    add(&mut matrix, arena, out_p.0 as usize - 1, col, gain);
                }
                if node_known(*out_n) {
                    add(&mut matrix, arena, out_n.0 as usize - 1, col, neg);
                }
            }
            Element::Ccvs {
                out_p,
                out_n,
                sense,
                val,
                branch,
            } => {
                let rm = value_expr(arena, *val)?;
                let b = netlist.branch_unknown(*branch);
                let col = netlist.branch_unknown(*sense);
                if node_known(*out_p) {
                    add(&mut matrix, arena, b, out_p.0 as usize - 1, one);
                    add(&mut matrix, arena, out_p.0 as usize - 1, b, one);
                }
                if node_known(*out_n) {
                    add(
                        &mut matrix,
                        arena,
                        b,
                        out_n.0 as usize - 1,
                        arena.neg(RegionKind::Base, one),
                    );
                    add(
                        &mut matrix,
                        arena,
                        out_n.0 as usize - 1,
                        b,
                        arena.neg(RegionKind::Base, one),
                    );
                }
                add(&mut matrix, arena, b, col, arena.neg(RegionKind::Base, rm));
            }
            Element::IdealOpAmp {
                in_p,
                in_n,
                out,
                branch,
            } => {
                let b = netlist.branch_unknown(*branch);
                if node_known(*in_p) {
                    add(&mut matrix, arena, b, in_p.0 as usize - 1, one);
                }
                if node_known(*in_n) {
                    add(
                        &mut matrix,
                        arena,
                        b,
                        in_n.0 as usize - 1,
                        arena.neg(RegionKind::Base, one),
                    );
                }
                if node_known(*out) {
                    add(&mut matrix, arena, out.0 as usize - 1, b, one);
                }
            }
            Element::Vsrc { p, n, val, branch } => {
                let v = value_expr(arena, *val)?;
                let b = netlist.branch_unknown(*branch);
                if node_known(*p) {
                    add(&mut matrix, arena, b, p.0 as usize - 1, one);
                    add(&mut matrix, arena, p.0 as usize - 1, b, one);
                }
                if node_known(*n) {
                    add(
                        &mut matrix,
                        arena,
                        b,
                        n.0 as usize - 1,
                        arena.neg(RegionKind::Base, one),
                    );
                    add(
                        &mut matrix,
                        arena,
                        n.0 as usize - 1,
                        b,
                        arena.neg(RegionKind::Base, one),
                    );
                }
                rhs[b] = arena.add(RegionKind::Base, &[rhs[b], v]);
            }
            Element::Isrc { p, n, val } => {
                let i = value_expr(arena, *val)?;
                // SPICE: positive current flows N+ -> N- inside the source.
                if node_known(*p) {
                    let neg = arena.neg(RegionKind::Base, i);
                    rhs[p.0 as usize - 1] =
                        arena.add(RegionKind::Base, &[rhs[p.0 as usize - 1], neg]);
                }
                if node_known(*n) {
                    rhs[n.0 as usize - 1] =
                        arena.add(RegionKind::Base, &[rhs[n.0 as usize - 1], i]);
                }
            }
        }
    }
    // Mutual inductances: `M = k * sqrt(L_a * L_b)` stamped at both
    // off-diagonal branch positions with the same sign as the self term
    // `-s*L` (branch equation `V_p - V_n - s*L*I_L - s*M*I_other = 0`).
    for record in netlist.mutual_inductances() {
        let la = value_expr(arena, netlist.elements()[record.ind_a].value())?;
        let lb = value_expr(arena, netlist.elements()[record.ind_b].value())?;
        let k = value_expr(arena, record.coupling)?;
        let product = arena.mul(RegionKind::Base, &[la, lb]);
        // Algebraic `(L_a L_b)^(1/2)` rather than a `sqrt` function node: the
        // symbolic RREF canonicalises rational powers as monomial exponents.
        let half = arena.rat(RegionKind::Base, 1, 2);
        let root = arena.pow(RegionKind::Base, product, half);
        let m = arena.mul(RegionKind::Base, &[k, root]);
        let sm = arena.mul(RegionKind::Base, &[s, m]);
        let neg = arena.neg(RegionKind::Base, sm);
        let branch_a = netlist.inductor_branch(record.ind_a).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let branch_b = netlist.inductor_branch(record.ind_b).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let ba = netlist.branch_unknown(branch_a);
        let bb = netlist.branch_unknown(branch_b);
        add(&mut matrix, arena, ba, bb, neg);
        add(&mut matrix, arena, bb, ba, neg);
    }
    Ok((matrix, rhs))
}

fn exact_coeff(value: ElemValue, big: &BigArena) -> Result<Coeff8, CircuitError> {
    let (n, d) = value.exact_ratio().ok_or(CircuitError::SymbolicValue)?;
    Coeff8::from_rat_i128(n, d, big).ok_or(CircuitError::NonRationalValue)
}

/// Scales an `SPoly` by an integer, producing an integer-coefficient result.
fn scale_integer(poly: &SPoly, factor: &Integer, big: &BigArena) -> SPoly {
    let mut out = SPoly {
        terms: Vec::with_capacity(poly.terms.len()),
    };
    for &(degree, coeff) in &poly.terms {
        let value = coeff.to_bigval(big);
        let scaled = value.num * (factor.clone() / Integer::from(value.den.clone()));
        out.terms
            .push((degree, zym_linalg::integer_to_coeff8(scaled, big)));
    }
    out
}

struct SpolyAcc<'a> {
    big: &'a BigArena,
    entries: BTreeMap<(usize, usize), SPoly>,
}

impl<'a> SpolyAcc<'a> {
    fn terms(sign: i64, a0: Coeff8, a1: Coeff8, big: &BigArena) -> Vec<(u32, Coeff8)> {
        let s = Coeff8::from_small_int_const(sign);
        let mut out = Vec::with_capacity(2);
        let c0 = a0.mul(s, big);
        let c1 = a1.mul(s, big);
        if !c0.is_zero(big) {
            out.push((0, c0));
        }
        if !c1.is_zero(big) {
            out.push((1, c1));
        }
        out
    }

    fn add(&mut self, r: usize, c: usize, terms: Vec<(u32, Coeff8)>) {
        if terms.is_empty() {
            return;
        }
        let poly = SPoly::from_terms(terms, self.big);
        if poly.terms.is_empty() {
            return;
        }
        self.entries
            .entry((r, c))
            .and_modify(|e| *e = e.add(&poly, self.big))
            .or_insert(poly);
    }

    fn add_const(&mut self, r: usize, c: usize, c0: Coeff8) {
        if c0.is_zero(self.big) {
            return;
        }
        self.add(r, c, vec![(0, c0)]);
    }

    fn add_pair(&mut self, p: NodeId, n: NodeId, a0: Coeff8, a1: Coeff8) {
        let pos = Self::terms(1, a0, a1, self.big);
        if node_known(p) {
            self.add(p.0 as usize - 1, p.0 as usize - 1, pos.clone());
        }
        if node_known(n) {
            self.add(n.0 as usize - 1, n.0 as usize - 1, pos);
        }
        if node_known(p) && node_known(n) {
            let neg = Self::terms(-1, a0, a1, self.big);
            let (i, j) = (p.0 as usize - 1, n.0 as usize - 1);
            self.add(i, j, neg.clone());
            self.add(j, i, neg);
        }
    }
}

/// Stamps the netlist into an exact `SPoly` MNA system.
///
/// Every matrix entry is `a0 + a1*s` with exact rational coefficients; no
/// arena node is created.
pub fn stamp_spoly(netlist: &Netlist, big: &BigArena) -> Result<MnaSystem, CircuitError> {
    let n = netlist.unknowns();
    let mut acc = SpolyAcc {
        big,
        entries: BTreeMap::new(),
    };
    let mut rhs = vec![SPoly::zero(); n];
    let one = Coeff8::ONE;
    let zero = Coeff8::ZERO;

    for element in netlist.elements() {
        match element {
            Element::Resistor { p, n: q, val } => {
                let r = exact_coeff(*val, big)?;
                let g = Coeff8::ONE
                    .div(r, big)
                    .ok_or(CircuitError::NonRationalValue)?;
                acc.add_pair(*p, *q, g, zero);
            }
            Element::Conductance { p, n: q, val } => {
                let g = exact_coeff(*val, big)?;
                acc.add_pair(*p, *q, g, zero);
            }
            Element::Capacitor { p, n: q, val } => {
                let c = exact_coeff(*val, big)?;
                acc.add_pair(*p, *q, zero, c);
            }
            Element::Inductor {
                p,
                n: q,
                val,
                branch,
            } => {
                let l = exact_coeff(*val, big)?;
                let b = netlist.branch_unknown(*branch);
                if node_known(*p) {
                    acc.add_const(b, p.0 as usize - 1, one);
                    acc.add_const(p.0 as usize - 1, b, one);
                }
                if node_known(*q) {
                    acc.add_const(b, q.0 as usize - 1, one.neg(big));
                    acc.add_const(q.0 as usize - 1, b, one.neg(big));
                }
                if !l.is_zero(big) {
                    acc.add(b, b, vec![(1, l.neg(big))]);
                }
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
            } => {
                let gm = exact_coeff(*val, big)?;
                let neg = gm.neg(big);
                let mut stamp = |r: NodeId, c: NodeId, v: Coeff8| {
                    if node_known(r) && node_known(c) {
                        acc.add_const(r.0 as usize - 1, c.0 as usize - 1, v);
                    }
                };
                stamp(*out_p, *ctrl_p, gm);
                stamp(*out_p, *ctrl_n, neg);
                stamp(*out_n, *ctrl_p, neg);
                stamp(*out_n, *ctrl_n, gm);
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
                branch,
            } => {
                let gain = exact_coeff(*val, big)?;
                let b = netlist.branch_unknown(*branch);
                if node_known(*out_p) {
                    acc.add_const(b, out_p.0 as usize - 1, one);
                    acc.add_const(out_p.0 as usize - 1, b, one);
                }
                if node_known(*out_n) {
                    acc.add_const(b, out_n.0 as usize - 1, one.neg(big));
                    acc.add_const(out_n.0 as usize - 1, b, one.neg(big));
                }
                if node_known(*ctrl_p) {
                    acc.add_const(b, ctrl_p.0 as usize - 1, gain.neg(big));
                }
                if node_known(*ctrl_n) {
                    acc.add_const(b, ctrl_n.0 as usize - 1, gain);
                }
            }
            Element::Cccs {
                out_p,
                out_n,
                sense,
                val,
            } => {
                let gain = exact_coeff(*val, big)?;
                let col = netlist.branch_unknown(*sense);
                if node_known(*out_p) {
                    acc.add_const(out_p.0 as usize - 1, col, gain);
                }
                if node_known(*out_n) {
                    acc.add_const(out_n.0 as usize - 1, col, gain.neg(big));
                }
            }
            Element::Ccvs {
                out_p,
                out_n,
                sense,
                val,
                branch,
            } => {
                let rm = exact_coeff(*val, big)?;
                let b = netlist.branch_unknown(*branch);
                let col = netlist.branch_unknown(*sense);
                if node_known(*out_p) {
                    acc.add_const(b, out_p.0 as usize - 1, one);
                    acc.add_const(out_p.0 as usize - 1, b, one);
                }
                if node_known(*out_n) {
                    acc.add_const(b, out_n.0 as usize - 1, one.neg(big));
                    acc.add_const(out_n.0 as usize - 1, b, one.neg(big));
                }
                acc.add_const(b, col, rm.neg(big));
            }
            Element::IdealOpAmp {
                in_p,
                in_n,
                out,
                branch,
            } => {
                let b = netlist.branch_unknown(*branch);
                if node_known(*in_p) {
                    acc.add_const(b, in_p.0 as usize - 1, one);
                }
                if node_known(*in_n) {
                    acc.add_const(b, in_n.0 as usize - 1, one.neg(big));
                }
                if node_known(*out) {
                    acc.add_const(out.0 as usize - 1, b, one);
                }
            }
            Element::Vsrc {
                p,
                n: q,
                val,
                branch,
            } => {
                let v = exact_coeff(*val, big)?;
                let b = netlist.branch_unknown(*branch);
                if node_known(*p) {
                    acc.add_const(b, p.0 as usize - 1, one);
                    acc.add_const(p.0 as usize - 1, b, one);
                }
                if node_known(*q) {
                    acc.add_const(b, q.0 as usize - 1, one.neg(big));
                    acc.add_const(q.0 as usize - 1, b, one.neg(big));
                }
                if !v.is_zero(big) {
                    rhs[b] = rhs[b].add(&SPoly::from_terms(vec![(0, v)], big), big);
                }
            }
            Element::Isrc { p, n: q, val } => {
                let i = exact_coeff(*val, big)?;
                if !i.is_zero(big) {
                    if node_known(*p) {
                        rhs[p.0 as usize - 1] = rhs[p.0 as usize - 1]
                            .add(&SPoly::from_terms(vec![(0, i.neg(big))], big), big);
                    }
                    if node_known(*q) {
                        rhs[q.0 as usize - 1] =
                            rhs[q.0 as usize - 1].add(&SPoly::from_terms(vec![(0, i)], big), big);
                    }
                }
            }
        }
    }
    // Mutual inductances. `M = k*sqrt(L_a*L_b)` is generally irrational, so
    // the exact semi-symbolic tier rationalizes it once (the same bounded
    // 1e-9-denominator contract every numeric element value already uses).
    for record in netlist.mutual_inductances() {
        let la = netlist.elements()[record.ind_a]
            .value()
            .to_f64()
            .ok_or(CircuitError::NonRationalValue)?;
        let lb = netlist.elements()[record.ind_b]
            .value()
            .to_f64()
            .ok_or(CircuitError::NonRationalValue)?;
        let k = record
            .coupling
            .to_f64()
            .ok_or(CircuitError::NonRationalValue)?;
        if !(la.is_finite() && lb.is_finite() && k.is_finite()) {
            return Err(CircuitError::NonRationalValue);
        }
        let m = k * (la * lb).sqrt();
        let (num, den) =
            crate::netlist::rationalize_f64(m).ok_or(CircuitError::NonRationalValue)?;
        if num.abs() > i64::MAX as i128 || den > i64::MAX as i128 {
            return Err(CircuitError::NonRationalValue);
        }
        let coeff = Coeff8::from_rat_i128(num, den, big).ok_or(CircuitError::NonRationalValue)?;
        let branch_a = netlist.inductor_branch(record.ind_a).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let branch_b = netlist.inductor_branch(record.ind_b).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let ba = netlist.branch_unknown(branch_a);
        let bb = netlist.branch_unknown(branch_b);
        // Same sign convention as the self `-s*L` branch diagonal.
        let neg = coeff.neg(big);
        acc.add(ba, bb, vec![(1, neg.clone())]);
        acc.add(bb, ba, vec![(1, neg)]);
    }
    // The modular pipeline evaluates integer polynomials only. Clear each
    // row's rational denominators by scaling the row and its rhs by the row
    // LCM; this is an invertible row operation, so the solution is unchanged.
    let mut entries = acc.entries;
    for row in 0..n {
        let mut lcm = Integer::from(1u32);
        let keys: Vec<(usize, usize)> = entries
            .range((row, 0)..=(row, usize::MAX))
            .map(|(key, _)| *key)
            .collect();
        for &key in &keys {
            if let Some(poly) = entries.get(&key) {
                for &(_, coeff) in &poly.terms {
                    let value = coeff.to_bigval(big);
                    if value.den != 1 {
                        let den = Integer::from(value.den.clone());
                        let g = lcm.clone().gcd(den.clone());
                        lcm = (&lcm / Integer::from(g)) * den;
                    }
                }
            }
        }
        for &(_, coeff) in &rhs[row].terms {
            let value = coeff.to_bigval(big);
            if value.den != 1 {
                let den = Integer::from(value.den.clone());
                let g = lcm.clone().gcd(den.clone());
                lcm = (&lcm / Integer::from(g)) * den;
            }
        }
        if lcm == 1 {
            continue;
        }
        for key in keys {
            let Some(poly) = entries.get(&key) else {
                continue;
            };
            let scaled = scale_integer(poly, &lcm, big);
            entries.insert(key, scaled);
        }
        rhs[row] = scale_integer(&rhs[row], &lcm, big);
    }
    let triplets: Vec<(usize, usize, SPoly)> = entries
        .into_iter()
        .filter(|(_, p)| !p.is_zero(big))
        .map(|((r, c), p)| (r, c, p))
        .collect();
    Ok(MnaSystem::from_entries(n, triplets, rhs, big))
}
