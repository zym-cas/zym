//! Cyclostationary Periodic Noise (HB-PNOISE) engine and $O(1)$ coupled
//! HB $\rightarrow$ HB-PNOISE total-derivative adjoint.
//!
//! Shares the cyclostationary time-domain device-noise evaluator
//! ([`CyclostationaryNoiseModel`]) with [`hb_auto_pnoise`](crate::hb_auto_pnoise)
//! and builds directly on C13's [`HbPacPlan`] and D2's zero-allocation complex
//! sparse LU:
//!
//! 1. **1 complex PXF transpose solve per frequency**:
//!    $J_{\text{PAC}}(\omega_{\text{out}})^T \mu = e_{\text{out}, k_{\text{out}}}$;
//! 2. **$O(M \log M)$ Parseval folding** over active noise sources (white
//!    thermal/shot + modulated $1/f^{E_f}$ flicker, routing EKV MOSFETs through
//!    [`TemplatedNoiseValues`] and [`TemplatedNoisePartials`] so 50–120 FET
//!    circuits never overflow SSA);
//! 3. **Free reciprocal conversion gain + IEEE/Spectre SSB/DSB Noise Figure**;
//! 4. **Coupled HB $\rightarrow$ HB-PNOISE VJP**: 1 forward complex triangular
//!    solve $J_{\text{PAC}} w = \hat{g}$ per frequency, $O(M \log M)$ contraction,
//!    1 pass of 2nd-order mixed + noise partials, and 1 HB transpose solve.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::f64::consts::TAU;

use zym_core::{ExprId, RegionKind, SimdMode, SymbolId};
use zym_rules::{diff, free_symbols, simplify_fast, subs};

use crate::dc_ac_adjoint::template_instancing_enabled;
use crate::dc_nonlinear::NonlinearNetlist;
use crate::dc_simd::RealKernel;
use crate::device_template::{
    build_templated_noise_partials, build_templated_noise_values, ekv_slot, TemplatedNoiseValues,
};
use crate::hb::HbConfig;
use crate::hb_pac::{HbPacConfig, HbPacPlan, PacWorker};
use crate::netlist::{ElemValue, Element, NodeId};
use crate::noise::{TemplatedNoisePartials, BOLTZMANN, DEFAULT_TEMP_K};
use crate::{CircuitError, HbLinearSolver};

/// Smooth floor $\epsilon_{\text{fl}}^2$ added inside $m_e(t_m) = \sqrt{S_e^{\text{fl}}(t_m) + \epsilon_{\text{fl}}^2}$
/// so $\partial m_e / \partial v$ and $\partial m_e / \partial p$ stay finite at zero crossings.
pub(crate) const FLICKER_EPS_SQ: f64 = 1e-80;

#[derive(Clone, Copy, Debug)]
pub(crate) enum CycloInput {
    Node(u32),
    Param(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CycloPartial {
    pub source: u32,
    /// `0` = white, `1` = flicker.
    pub kind: u8,
    pub input: u32,
    pub out: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct CycloSource {
    pub p_unk: Option<u32>,
    pub n_unk: Option<u32>,
    pub device: Option<usize>,
    pub ef: f64,
    pub flicker_zero: bool,
    pub name: String,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TplPartRow {
    pub local: u32,
    pub source: u32,
    pub kind: u8,
    pub p_unk: Option<u32>,
    pub n_unk: Option<u32>,
    pub param: u32,
    pub scale: f64,
    pub is_port: bool,
}

/// Shared time-domain cyclostationary device noise evaluator (`S_white`, `S_fl`,
/// `m_fl`) and zero-allocation partial pullback onto node waveforms and params.
#[derive(Clone)]
pub(crate) struct CyclostationaryNoiseModel {
    pub sources: Vec<CycloSource>,
    pub inputs: Vec<CycloInput>,
    /// Union of every node unknown referenced by any inline or templated noise source.
    pub active_nodes: Vec<u32>,
    pub val_prog: Option<zym_jit::FlatProgram>,
    pub part_prog: Option<zym_jit::FlatProgram>,
    pub partials: Vec<CycloPartial>,
    pub templated_values: Option<TemplatedNoiseValues>,
    pub templated_partials: Option<TemplatedNoisePartials>,
    pub templated_devices: Vec<bool>,
    /// `(node_id.0) -> MNA unknown index`.
    pub node_to_unk: Vec<Option<u32>>,
    /// Pre-indexed CSR of templated partial rows grouped by `[shape][inst_pos]` -> `tpl_part_rows`.
    pub tpl_part_off: Vec<Vec<u32>>,
    pub tpl_part_rows: Vec<TplPartRow>,
}

#[derive(Default)]
pub(crate) struct CycloNoiseScratch {
    pub inline_vars: Vec<f64>,
    pub inline_outs: Vec<f64>,
    pub inline_scratch: Vec<f64>,
    pub inline_parts: Vec<f64>,
    pub inline_part_scratch: Vec<f64>,
    pub tpl_vars: Vec<f64>,
    pub tpl_outs: Vec<f64>,
    pub tpl_var_ptrs: Vec<*const f64>,
    pub tpl_out_ptrs: Vec<*mut f64>,
    pub s_white: Vec<f64>,
    pub s_fl: Vec<f64>,
    pub m_fl: Vec<f64>,
    pub w_white: Vec<f64>,
    pub w_m_fl: Vec<f64>,
}

impl CycloNoiseScratch {
    pub fn ensure(&mut self, model: &CyclostationaryNoiseModel, m: usize) {
        let n_src = model.sources.len().max(1);
        let n_in = model.inputs.len().max(1);
        let n_val_out = model.sources.len() * 2;
        if self.inline_vars.len() < n_in {
            self.inline_vars.resize(n_in, 0.0);
        }
        if self.inline_outs.len() < n_val_out.max(1) {
            self.inline_outs.resize(n_val_out.max(1), 0.0);
        }
        let n_val_scr = model.val_prog.as_ref().map_or(0, |p| p.scratch_len());
        if self.inline_scratch.len() < n_val_scr {
            self.inline_scratch.resize(n_val_scr, 0.0);
        }
        let n_part_out = model.part_prog.as_ref().map_or(0, |p| p.n_outputs()).max(1);
        if self.inline_parts.len() < n_part_out {
            self.inline_parts.resize(n_part_out, 0.0);
        }
        let n_part_scr = model.part_prog.as_ref().map_or(0, |p| p.scratch_len());
        if self.inline_part_scratch.len() < n_part_scr {
            self.inline_part_scratch.resize(n_part_scr, 0.0);
        }
        if model.templated_values.is_some() || model.templated_partials.is_some() {
            let tpl_in = 3 + ekv_slot::COUNT;
            if self.tpl_vars.len() < tpl_in {
                self.tpl_vars.resize(tpl_in, 0.0);
            }
            let max_tpl_out = model
                .templated_partials
                .as_ref()
                .map_or(0, |t| {
                    t.programs
                        .iter()
                        .map(|p| p.output_count())
                        .max()
                        .unwrap_or(0)
                })
                .max(2);
            if self.tpl_outs.len() < max_tpl_out {
                self.tpl_outs.resize(max_tpl_out, 0.0);
            }
        }
        let sm_len = n_src * m;
        if self.s_white.len() < sm_len {
            self.s_white.resize(sm_len, 0.0);
            self.s_fl.resize(sm_len, 0.0);
            self.m_fl.resize(sm_len, 0.0);
            self.w_white.resize(sm_len, 0.0);
            self.w_m_fl.resize(sm_len, 0.0);
        }
    }
}

fn value_expr_noise(arena: &zym_core::Arena, value: ElemValue) -> ExprId {
    match value {
        ElemValue::Expr(e) => e,
        ElemValue::Sym(s) => arena.intern_sym(RegionKind::Base, s),
        ElemValue::Rational(n, d) => arena.rat(RegionKind::Base, n, d),
        ElemValue::Numeric(v) => constant_expr_noise(arena, v),
    }
}

fn constant_expr_noise(arena: &zym_core::Arena, value: f64) -> ExprId {
    if let Some((n, d)) = crate::netlist::rationalize_f64(value) {
        let approx = n as f64 / d as f64;
        if n.abs() <= i64::MAX as i128
            && d <= i64::MAX as i128
            && (approx - value).abs() <= value.abs().max(1e-300) * 1e-15
        {
            return arena.rat(RegionKind::Base, n as i64, d as i64);
        }
    }
    arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, value.to_bits()),
        &[],
    )
}

impl CyclostationaryNoiseModel {
    pub fn compile(netlist: &NonlinearNetlist, temp_k: f64) -> Result<Self, CircuitError> {
        let arena = netlist.arena();
        let kt = BOLTZMANN * temp_k;
        let noiseless: HashSet<usize> = netlist.noiseless_elements().iter().copied().collect();

        let mut sources: Vec<CycloSource> = Vec::new();
        let mut raw_outputs: Vec<ExprId> = Vec::new();

        for (index, element) in netlist.net().elements().iter().enumerate() {
            let Element::Resistor { p, n, val } = *element else {
                continue;
            };
            if noiseless.contains(&index) {
                continue;
            }
            let white = match val {
                ElemValue::Numeric(r) if r.is_finite() && r > 0.0 => {
                    constant_expr_noise(arena, 4.0 * kt / r)
                }
                ElemValue::Rational(num, den) if num > 0 && den > 0 => {
                    constant_expr_noise(arena, 4.0 * kt * den as f64 / num as f64)
                }
                _ => {
                    let r = value_expr_noise(arena, val);
                    let inv = arena.pow(RegionKind::Base, r, arena.int(RegionKind::Base, -1));
                    arena.mul(
                        RegionKind::Base,
                        &[constant_expr_noise(arena, 4.0 * kt), inv],
                    )
                }
            };
            raw_outputs.push(white);
            raw_outputs.push(ExprId::ZERO);
            sources.push(CycloSource {
                p_unk: netlist.net().node_unknown(p).map(|u| u as u32),
                n_unk: netlist.net().node_unknown(n).map(|u| u as u32),
                device: None,
                ef: 1.0,
                flicker_zero: true,
                name: format!("r{index}"),
            });
        }

        for spec in netlist.noise_sources() {
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(spec.ports.len());
            for (j, &(cp, cn)) in spec.ports.iter().enumerate() {
                let expr = if cp == cn {
                    ExprId::ZERO
                } else {
                    netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
                };
                pairs.push((netlist.port_symbol(j), expr));
            }
            let white = simplify_fast(arena, subs(arena, spec.white, &pairs));
            let flicker = simplify_fast(arena, subs(arena, spec.flicker, &pairs));
            raw_outputs.push(white);
            raw_outputs.push(flicker);
            sources.push(CycloSource {
                p_unk: netlist.net().node_unknown(spec.out_p).map(|u| u as u32),
                n_unk: netlist.net().node_unknown(spec.out_n).map(|u| u as u32),
                device: spec.device,
                ef: spec.ef,
                flicker_zero: flicker == ExprId::ZERO,
                name: spec.name.clone(),
            });
        }

        let mut source_of_device: Vec<Option<u32>> = vec![None; netlist.devices().len()];
        for (idx, src) in sources.iter().enumerate() {
            if let Some(dev) = src.device {
                if let Some(slot) = source_of_device.get_mut(dev) {
                    *slot = Some(idx as u32);
                }
            }
        }

        let (templated_values, templated_partials) =
            if template_instancing_enabled() && !source_of_device.is_empty() {
                (
                    build_templated_noise_values(netlist, &source_of_device),
                    build_templated_noise_partials(netlist, &source_of_device),
                )
            } else {
                (None, None)
            };

        let mut templated_devices = vec![false; netlist.devices().len()];
        if let Some(tv) = &templated_values {
            for (dev, slot) in tv.device_source.iter().enumerate() {
                if slot.is_some() {
                    templated_devices[dev] = true;
                }
            }
        }

        // Only compile inline value/partial programmes for sources NOT served by templates.
        let mut inline_outputs: Vec<ExprId> = Vec::with_capacity(raw_outputs.len());
        let mut active_node_set: BTreeSet<u32> = BTreeSet::new();
        for (s, src) in sources.iter().enumerate() {
            let is_tpl = templated_values.is_some()
                && src.device.and_then(|d| templated_devices.get(d).copied()) == Some(true);
            if is_tpl {
                inline_outputs.push(ExprId::ZERO);
                inline_outputs.push(ExprId::ZERO);
            } else {
                inline_outputs.push(raw_outputs[s * 2]);
                inline_outputs.push(raw_outputs[s * 2 + 1]);
            }
        }

        let mut input_symbols: Vec<SymbolId> = Vec::new();
        let mut inputs: Vec<CycloInput> = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let param_index: HashMap<u32, u32> = netlist
            .param_symbols()
            .iter()
            .enumerate()
            .map(|(i, s)| (s.0, i as u32))
            .collect();

        for &out in &inline_outputs {
            for sym in free_symbols(arena, out) {
                if !seen.insert(sym.0) {
                    continue;
                }
                let name = arena.symbols.name(sym);
                if let Some(node) = name
                    .strip_prefix("__zym_dc_v")
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    if let Some(u) = netlist.net().node_unknown(NodeId(node)) {
                        let u = u as u32;
                        input_symbols.push(sym);
                        inputs.push(CycloInput::Node(u));
                        active_node_set.insert(u);
                    }
                    continue;
                }
                let index = param_index.get(&sym.0).copied().ok_or_else(|| {
                    CircuitError::Shape(format!(
                        "noise source references unregistered parameter '{name}'"
                    ))
                })?;
                input_symbols.push(sym);
                inputs.push(CycloInput::Param(index));
            }
        }

        if let Some(tv) = &templated_values {
            for (dev, &is_tpl) in templated_devices.iter().enumerate() {
                if !is_tpl {
                    continue;
                }
                for pair in tv.ports[dev] {
                    for node in pair {
                        if let Some(u) = netlist.net().node_unknown(node) {
                            active_node_set.insert(u as u32);
                        }
                    }
                }
            }
        }

        let active_nodes: Vec<u32> = active_node_set.into_iter().collect();

        let val_prog = if inline_outputs.iter().all(|&e| e == ExprId::ZERO) {
            None
        } else {
            let p = zym_jit::compile_multi(arena, &inline_outputs, &input_symbols, &[])
                .map_err(CircuitError::Jit)?;
            if p.n_inputs != inputs.len() || p.n_outputs() != inline_outputs.len() {
                return Err(CircuitError::Shape(
                    "cyclostationary noise programme input/output mismatch".into(),
                ));
            }
            Some(p)
        };

        let mut sym_input: HashMap<u32, u32> = HashMap::new();
        for (i, sym) in input_symbols.iter().enumerate() {
            sym_input.insert(sym.0, i as u32);
        }
        let mut partial_outputs: Vec<ExprId> = Vec::new();
        let mut partials: Vec<CycloPartial> = Vec::new();
        for (s, _) in sources.iter().enumerate() {
            for (kind, expr) in [
                (0u8, inline_outputs[s * 2]),
                (1u8, inline_outputs[s * 2 + 1]),
            ] {
                if expr == ExprId::ZERO {
                    continue;
                }
                for sym in free_symbols(arena, expr) {
                    let raw = diff(arena, expr, sym);
                    if raw == ExprId::ZERO {
                        continue;
                    }
                    let deriv = simplify_fast(arena, raw);
                    if deriv == ExprId::ZERO {
                        continue;
                    }
                    let Some(&input) = sym_input.get(&sym.0) else {
                        continue;
                    };
                    partials.push(CycloPartial {
                        source: s as u32,
                        kind,
                        input,
                        out: partial_outputs.len() as u32,
                    });
                    partial_outputs.push(deriv);
                }
            }
        }

        let part_prog = if partial_outputs.is_empty() {
            None
        } else {
            let p = zym_jit::compile_multi(arena, &partial_outputs, &input_symbols, &[])
                .map_err(CircuitError::Jit)?;
            if p.n_inputs != inputs.len() || p.n_outputs() != partial_outputs.len() {
                return Err(CircuitError::Shape(
                    "cyclostationary noise partial programme mismatch".into(),
                ));
            }
            Some(p)
        };

        // Pre-index templated partial rows by `(shape, inst)` for O(#devs) hot loops.
        let mut tpl_part_off = Vec::new();
        let mut tpl_part_rows = Vec::new();
        if let Some(tp) = &templated_partials {
            tpl_part_off.resize(tp.shape_instances.len(), Vec::new());
            let mut per_inst: Vec<Vec<TplPartRow>> = vec![Vec::new(); netlist.devices().len()];
            for r in &tp.rows {
                let (p_unk, n_unk, param, scale, is_port) = match r.target {
                    crate::noise::NoisePartialTarget::Port { j } => {
                        let [cp, cn] = tp.ports[r.inst as usize][j as usize];
                        (
                            netlist.net().node_unknown(cp).map(|u| u as u32),
                            netlist.net().node_unknown(cn).map(|u| u as u32),
                            0,
                            0.0,
                            true,
                        )
                    }
                    crate::noise::NoisePartialTarget::Param { param, scale } => {
                        (None, None, param, scale, false)
                    }
                };
                per_inst[r.inst as usize].push(TplPartRow {
                    local: r.local,
                    source: r.source,
                    kind: r.kind,
                    p_unk,
                    n_unk,
                    param,
                    scale,
                    is_port,
                });
            }
            for (shape, insts) in tp.shape_instances.iter().enumerate() {
                let mut off = Vec::with_capacity(insts.len() + 1);
                for &inst in insts {
                    off.push(tpl_part_rows.len() as u32);
                    tpl_part_rows.extend_from_slice(&per_inst[inst as usize]);
                }
                off.push(tpl_part_rows.len() as u32);
                tpl_part_off[shape] = off;
            }
        }

        let n_nodes_max = (netlist.net().nodes() as usize).saturating_add(1);
        let mut node_to_unk = vec![None; n_nodes_max];
        for i in 0..n_nodes_max {
            node_to_unk[i] = netlist
                .net()
                .node_unknown(NodeId(i as u32))
                .map(|u| u as u32);
        }

        Ok(Self {
            sources,
            inputs,
            active_nodes,
            val_prog,
            part_prog,
            partials,
            templated_values,
            templated_partials,
            templated_devices,
            node_to_unk,
            tpl_part_off,
            tpl_part_rows,
        })
    }

    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    pub fn source_names(&self) -> Vec<&str> {
        self.sources.iter().map(|s| s.name.as_str()).collect()
    }

    /// Evaluates `s_white[e * m + q]`, `s_fl[e * m + q]`, and smoothed `m_fl[e * m + q]`
    /// along the converged trajectory stored in `x_time_full[q * n + u]`. Zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_time_values_into(
        &self,
        params: &[f64],
        x_time_full: &[f64],
        n: usize,
        m: usize,
        scratch: &mut CycloNoiseScratch,
    ) -> Result<(), CircuitError> {
        scratch.ensure(self, m);
        let n_src = self.sources.len();
        if n_src == 0 {
            return Ok(());
        }
        scratch.s_white[..n_src * m].fill(0.0);
        scratch.s_fl[..n_src * m].fill(0.0);
        scratch.m_fl[..n_src * m].fill(0.0);

        // (a) Non-templated sources via inline JIT programme.
        if let Some(prog) = &self.val_prog {
            let n_in = self.inputs.len();
            let n_out = prog.n_outputs();
            for q in 0..m {
                let row_v = &x_time_full[q * n..(q + 1) * n];
                for (ii, inp) in self.inputs.iter().enumerate() {
                    scratch.inline_vars[ii] = match *inp {
                        CycloInput::Node(u) => row_v[u as usize],
                        CycloInput::Param(p) => params[p as usize],
                    };
                }
                zym_jit::interp::eval_scalar(
                    prog,
                    &scratch.inline_vars[..n_in],
                    &mut scratch.inline_outs[..n_out],
                    &mut scratch.inline_scratch,
                )
                .map_err(CircuitError::Jit)?;
                for (s, src) in self.sources.iter().enumerate() {
                    let is_tpl = self.templated_values.is_some()
                        && src
                            .device
                            .and_then(|d| self.templated_devices.get(d).copied())
                            == Some(true);
                    if !is_tpl {
                        scratch.s_white[s * m + q] = scratch.inline_outs[2 * s].max(0.0);
                        scratch.s_fl[s * m + q] = scratch.inline_outs[2 * s + 1].max(0.0);
                    }
                }
            }
        }

        // (b) Templated EKV channel noise values.
        if let Some(tv) = &self.templated_values {
            let n_in = 3 + ekv_slot::COUNT;
            scratch.tpl_var_ptrs.clear();
            for i in 0..n_in {
                scratch
                    .tpl_var_ptrs
                    .push(unsafe { scratch.tpl_vars.as_ptr().add(i) });
            }
            for (shape, prog) in tv.programs.iter().enumerate() {
                let n_out = prog.output_count();
                if n_out == 0 {
                    continue;
                }
                let insts = &tv.shape_instances[shape];
                if insts.is_empty() {
                    continue;
                }
                scratch.tpl_out_ptrs.clear();
                for o in 0..n_out {
                    scratch
                        .tpl_out_ptrs
                        .push(unsafe { scratch.tpl_outs.as_mut_ptr().add(o) });
                }
                let has_fl = tv.has_flicker[shape];
                for &inst_u32 in insts {
                    let dev = inst_u32 as usize;
                    let src_idx = tv.device_source[dev].expect("templated device source") as usize;
                    let ports = tv.ports[dev];
                    let bindings = &tv.slots[dev];
                    for k in 0..ekv_slot::COUNT {
                        scratch.tpl_vars[3 + k] = match bindings.get(k) {
                            Some(b) => b.resolve(params),
                            None => 0.0,
                        };
                    }
                    let unk_of = |node: NodeId| -> Option<usize> {
                        self.node_to_unk
                            .get(node.0 as usize)
                            .and_then(|&o| o.map(|u| u as usize))
                    };
                    let u_p0 = unk_of(ports[0][0]);
                    let u_n0 = unk_of(ports[0][1]);
                    let u_p1 = unk_of(ports[1][0]);
                    let u_n1 = unk_of(ports[1][1]);
                    let u_p2 = unk_of(ports[2][0]);
                    let u_n2 = unk_of(ports[2][1]);
                    for q in 0..m {
                        let row_v = &x_time_full[q * n..(q + 1) * n];
                        let diff_v = |a: Option<usize>, b: Option<usize>| -> f64 {
                            let va = a.map_or(0.0, |u| row_v[u]);
                            let vb = b.map_or(0.0, |u| row_v[u]);
                            va - vb
                        };
                        scratch.tpl_vars[0] = diff_v(u_p0, u_n0);
                        scratch.tpl_vars[1] = diff_v(u_p1, u_n1);
                        scratch.tpl_vars[2] = diff_v(u_p2, u_n2);
                        prog.run_real(
                            RealKernel::Scalar,
                            &scratch.tpl_var_ptrs,
                            &scratch.tpl_out_ptrs,
                            1,
                        )?;
                        scratch.s_white[src_idx * m + q] = scratch.tpl_outs[0].max(0.0);
                        if has_fl {
                            scratch.s_fl[src_idx * m + q] = scratch.tpl_outs[1].max(0.0);
                        }
                    }
                }
            }
        }

        // Smooth flicker envelope `m_fl = sqrt(S_fl + FLICKER_EPS_SQ)`.
        for (s, src) in self.sources.iter().enumerate() {
            if src.flicker_zero {
                continue;
            }
            let base = s * m;
            for q in 0..m {
                let sfl = scratch.s_fl[base + q].max(0.0);
                scratch.m_fl[base + q] = (sfl + FLICKER_EPS_SQ).sqrt();
            }
        }
        Ok(())
    }

    /// Evaluates noise-source partials along `x_time_full[q * n + u]` and pulls
    /// `w_white[e * m + q]` & `w_m_fl[e * m + q]` back into `v_bar_full[u * m + q]`
    /// and `out_grads[p]`. Zero allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_time_partials_pullback_into(
        &self,
        params: &[f64],
        x_time_full: &[f64],
        n: usize,
        m: usize,
        scratch: &mut CycloNoiseScratch,
        v_bar_full: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        let n_src = self.sources.len();
        if n_src == 0 {
            return Ok(());
        }

        // (a) Non-templated source partials.
        if let Some(pprog) = &self.part_prog {
            let n_in = self.inputs.len();
            let n_pout = pprog.n_outputs();
            for q in 0..m {
                let row_v = &x_time_full[q * n..(q + 1) * n];
                for (ii, inp) in self.inputs.iter().enumerate() {
                    scratch.inline_vars[ii] = match *inp {
                        CycloInput::Node(u) => row_v[u as usize],
                        CycloInput::Param(p) => params[p as usize],
                    };
                }
                zym_jit::interp::eval_scalar(
                    pprog,
                    &scratch.inline_vars[..n_in],
                    &mut scratch.inline_parts[..n_pout],
                    &mut scratch.inline_part_scratch,
                )
                .map_err(CircuitError::Jit)?;

                for part in &self.partials {
                    let s = part.source as usize;
                    let idx = s * m + q;
                    let wt = if part.kind == 0 {
                        if scratch.s_white[idx] <= 0.0 {
                            0.0
                        } else {
                            scratch.w_white[idx]
                        }
                    } else if self.sources[s].flicker_zero {
                        0.0
                    } else {
                        let mf = scratch.m_fl[idx];
                        if mf > 0.0 && scratch.s_fl[idx] >= 0.0 {
                            scratch.w_m_fl[idx] / (2.0 * mf)
                        } else {
                            0.0
                        }
                    };
                    if wt == 0.0 {
                        continue;
                    }
                    let val = scratch.inline_parts[part.out as usize] * wt;
                    match self.inputs[part.input as usize] {
                        CycloInput::Node(u) => v_bar_full[u as usize * m + q] += val,
                        CycloInput::Param(p) => out_grads[p as usize] += val,
                    }
                }
            }
        }

        // (b) Templated EKV channel noise partials.
        if let Some(tp) = &self.templated_partials {
            let n_in = 3 + ekv_slot::COUNT;
            scratch.tpl_var_ptrs.clear();
            for i in 0..n_in {
                scratch
                    .tpl_var_ptrs
                    .push(unsafe { scratch.tpl_vars.as_ptr().add(i) });
            }
            for (shape, prog) in tp.programs.iter().enumerate() {
                let n_out = prog.output_count();
                if n_out == 0 {
                    continue;
                }
                let insts = &tp.shape_instances[shape];
                if insts.is_empty() {
                    continue;
                }
                let offs = &self.tpl_part_off[shape];
                scratch.tpl_out_ptrs.clear();
                for o in 0..n_out {
                    scratch
                        .tpl_out_ptrs
                        .push(unsafe { scratch.tpl_outs.as_mut_ptr().add(o) });
                }
                for (pos, &inst_u32) in insts.iter().enumerate() {
                    let lo = offs[pos] as usize;
                    let hi = offs[pos + 1] as usize;
                    if lo == hi {
                        continue;
                    }
                    let rows = &self.tpl_part_rows[lo..hi];
                    let dev = inst_u32 as usize;
                    let ports = tp.ports[dev];
                    let bindings = &tp.slots[dev];
                    for k in 0..ekv_slot::COUNT {
                        scratch.tpl_vars[3 + k] = match bindings.get(k) {
                            Some(b) => b.resolve(params),
                            None => 0.0,
                        };
                    }
                    let unk_of = |node: NodeId| -> Option<usize> {
                        self.node_to_unk
                            .get(node.0 as usize)
                            .and_then(|&o| o.map(|u| u as usize))
                    };
                    let u_p0 = unk_of(ports[0][0]);
                    let u_n0 = unk_of(ports[0][1]);
                    let u_p1 = unk_of(ports[1][0]);
                    let u_n1 = unk_of(ports[1][1]);
                    let u_p2 = unk_of(ports[2][0]);
                    let u_n2 = unk_of(ports[2][1]);
                    for q in 0..m {
                        let row_v = &x_time_full[q * n..(q + 1) * n];
                        let diff_v = |a: Option<usize>, b: Option<usize>| -> f64 {
                            let va = a.map_or(0.0, |u| row_v[u]);
                            let vb = b.map_or(0.0, |u| row_v[u]);
                            va - vb
                        };
                        scratch.tpl_vars[0] = diff_v(u_p0, u_n0);
                        scratch.tpl_vars[1] = diff_v(u_p1, u_n1);
                        scratch.tpl_vars[2] = diff_v(u_p2, u_n2);
                        prog.run_real(
                            RealKernel::Scalar,
                            &scratch.tpl_var_ptrs,
                            &scratch.tpl_out_ptrs,
                            1,
                        )?;
                        for r in rows {
                            let s = r.source as usize;
                            let idx = s * m + q;
                            let wt = if r.kind == 0 {
                                if scratch.s_white[idx] <= 0.0 {
                                    0.0
                                } else {
                                    scratch.w_white[idx]
                                }
                            } else if self.sources[s].flicker_zero {
                                0.0
                            } else {
                                let mf = scratch.m_fl[idx];
                                if mf > 0.0 && scratch.s_fl[idx] >= 0.0 {
                                    scratch.w_m_fl[idx] / (2.0 * mf)
                                } else {
                                    0.0
                                }
                            };
                            if wt == 0.0 {
                                continue;
                            }
                            let val = scratch.tpl_outs[r.local as usize] * wt;
                            if r.is_port {
                                if let Some(u) = r.p_unk {
                                    v_bar_full[u as usize * m + q] += val;
                                }
                                if let Some(u) = r.n_unk {
                                    v_bar_full[u as usize * m + q] -= val;
                                }
                            } else {
                                out_grads[r.param as usize] += val * r.scale;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------
// Driven HB-PNOISE plan
// ----------------------------------------------------------------------

#[derive(Clone)]
struct RsEvaluator {
    fixed: f64,
    param: Option<u32>,
    pair: Option<(u32, u32)>,
    prog: Option<crate::adjoint::AdjointProgram>,
    deriv_params: Vec<u32>,
}

impl RsEvaluator {
    fn from_netlist(
        netlist: &NonlinearNetlist,
        r_source: Option<f64>,
        r_elem: Option<usize>,
    ) -> Result<Option<Self>, CircuitError> {
        if let Some(elem_idx) = r_elem {
            let elem = netlist.net().element(elem_idx).ok_or_else(|| {
                CircuitError::Shape(format!("r_source element index {elem_idx} out of range"))
            })?;
            let Element::Resistor { val, .. } = *elem else {
                return Err(CircuitError::Shape(format!(
                    "r_source element {elem_idx} is not a resistor"
                )));
            };
            return match val {
                ElemValue::Numeric(v) => Ok(Some(Self {
                    fixed: v,
                    param: None,
                    pair: None,
                    prog: None,
                    deriv_params: Vec::new(),
                })),
                ElemValue::Rational(num, den) => Ok(Some(Self {
                    fixed: num as f64 / den as f64,
                    param: None,
                    pair: None,
                    prog: None,
                    deriv_params: Vec::new(),
                })),
                ElemValue::Sym(sym) => {
                    let p = netlist
                        .param_symbols()
                        .iter()
                        .position(|s| s.0 == sym.0)
                        .ok_or(CircuitError::NonNumericValue)? as u32;
                    Ok(Some(Self {
                        fixed: 0.0,
                        param: Some(p),
                        pair: None,
                        prog: None,
                        deriv_params: Vec::new(),
                    }))
                }
                ElemValue::Expr(e) => {
                    let arena = netlist.arena();
                    let syms = netlist.param_symbols();
                    let mut exprs = vec![e];
                    let mut deriv_params = Vec::new();
                    for (pi, &s) in syms.iter().enumerate() {
                        let d = simplify_fast(arena, diff(arena, e, s));
                        if d != ExprId::ZERO {
                            exprs.push(d);
                            deriv_params.push(pi as u32);
                        }
                    }
                    let prog =
                        crate::adjoint::AdjointProgram::compile(arena, &[], &exprs, syms, false)?;
                    Ok(Some(Self {
                        fixed: 0.0,
                        param: None,
                        pair: None,
                        prog: Some(prog),
                        deriv_params,
                    }))
                }
            };
        }
        Ok(r_source.map(|v| Self {
            fixed: v,
            param: None,
            pair: None,
            prog: None,
            deriv_params: Vec::new(),
        }))
    }

    fn eval(&self, params: &[f64]) -> Result<f64, CircuitError> {
        if let Some(p) = self.param {
            return Ok(params[p as usize]);
        }
        if let Some((a, b)) = self.pair {
            return Ok(params[a as usize] * params[b as usize]);
        }
        if let Some(prog) = &self.prog {
            let n_p = params.len();
            let n_out = prog.output_count();
            let mut outs = vec![0.0; n_out];
            let var_ptrs: Vec<*const f64> = (0..n_p)
                .map(|i| unsafe { params.as_ptr().add(i) })
                .collect();
            let out_ptrs: Vec<*mut f64> = (0..n_out)
                .map(|i| unsafe { outs.as_mut_ptr().add(i) })
                .collect();
            prog.run_real(RealKernel::Scalar, &var_ptrs, &out_ptrs, 1)?;
            return Ok(outs[0]);
        }
        Ok(self.fixed)
    }

    fn eval_and_accum_grad(
        &self,
        params: &[f64],
        rs_cot: f64,
        out_grads: &mut [f64],
    ) -> Result<f64, CircuitError> {
        if let Some(p) = self.param {
            if rs_cot != 0.0 {
                out_grads[p as usize] += rs_cot;
            }
            return Ok(params[p as usize]);
        }
        if let Some((a, b)) = self.pair {
            if rs_cot != 0.0 {
                out_grads[a as usize] += rs_cot * params[b as usize];
                out_grads[b as usize] += rs_cot * params[a as usize];
            }
            return Ok(params[a as usize] * params[b as usize]);
        }
        if let Some(prog) = &self.prog {
            let n_p = params.len();
            let n_out = prog.output_count();
            let mut outs = vec![0.0; n_out];
            let var_ptrs: Vec<*const f64> = (0..n_p)
                .map(|i| unsafe { params.as_ptr().add(i) })
                .collect();
            let out_ptrs: Vec<*mut f64> = (0..n_out)
                .map(|i| unsafe { outs.as_mut_ptr().add(i) })
                .collect();
            prog.run_real(RealKernel::Scalar, &var_ptrs, &out_ptrs, 1)?;
            if rs_cot != 0.0 {
                for (i, &p) in self.deriv_params.iter().enumerate() {
                    out_grads[p as usize] += rs_cot * outs[1 + i];
                }
            }
            return Ok(outs[0]);
        }
        Ok(self.fixed)
    }
}

/// Configuration for [`HbPnoisePlan`].
///
/// Follows the IEEE / Spectre Noise Figure convention where `out_psd`
/// includes the thermal noise of the input source resistance `R_s`, so
/// $F = S_{v,\text{out}} / (|H_{\text{sig}}|^2 \cdot 4 k_B T R_s) \ge 1$ and
/// $\text{NF} = 10\log_{10}(F) \ge 0\text{ dB}$.
#[derive(Clone, Debug)]
pub struct HbPnoiseConfig {
    pub hb: HbConfig,
    pub out_p: NodeId,
    pub out_n: NodeId,
    /// Output sideband $k_{\text{out}} \in [-H, H]$ (default `0`, output at `f_out`).
    pub output_sideband: isize,
    /// Optional small-signal input excitation (`Vsrc`/`Isrc`) for conversion gain and NF.
    pub input_source: Option<usize>,
    /// Signal input sideband $l_{\text{in}} \in [-H, H]$ (default `0`).
    pub input_sideband: isize,
    /// Optional image sideband $l_{\text{img}} \in [-H, H]$ for DSB Noise Figure.
    pub image_sideband: Option<isize>,
    /// Source resistance $R_s$ ($\Omega$) for Noise Figure ($4 k_B T R_s$).
    pub r_source: Option<f64>,
    /// Optional resistor element index giving symbolic/numeric $R_s(p)$ for NF gradients.
    pub r_source_element: Option<usize>,
    /// Noise temperature in Kelvin (default `300.15 K`).
    pub temp_k: f64,
    /// Floor frequency in Hz clamping $|f_{\text{out}} + n f_0|$ for flicker noise (`1e-3`).
    pub f_floor: f64,
}

impl HbPnoiseConfig {
    pub fn new(f0: f64, harmonics: usize, out_p: NodeId, out_n: NodeId) -> Self {
        Self {
            hb: HbConfig::new(f0, harmonics),
            out_p,
            out_n,
            output_sideband: 0,
            input_source: None,
            input_sideband: 0,
            image_sideband: None,
            r_source: None,
            r_source_element: None,
            temp_k: DEFAULT_TEMP_K,
            f_floor: 1.0e-3,
        }
    }

    pub fn with_hb_config(mut self, hb: HbConfig) -> Self {
        self.hb = hb;
        self
    }

    pub fn with_linear_solver(mut self, solver: HbLinearSolver) -> Self {
        self.hb.linear_solver = solver;
        self
    }

    pub fn with_simd(mut self, simd: SimdMode) -> Self {
        self.hb.simd = simd;
        self
    }

    pub fn with_output_sideband(mut self, sb: isize) -> Self {
        self.output_sideband = sb;
        self
    }

    pub fn with_input_port(
        mut self,
        input_source: usize,
        input_sideband: isize,
        r_source: f64,
    ) -> Self {
        self.input_source = Some(input_source);
        self.input_sideband = input_sideband;
        self.r_source = Some(r_source);
        self
    }

    pub fn with_image_sideband(mut self, sb: isize) -> Self {
        self.image_sideband = Some(sb);
        self
    }

    pub fn with_r_source_element(mut self, element_index: usize) -> Self {
        self.r_source_element = Some(element_index);
        self
    }

    pub fn with_temp_k(mut self, temp_k: f64) -> Self {
        self.temp_k = temp_k;
        self
    }

    pub fn with_f_floor(mut self, f_floor: f64) -> Self {
        self.f_floor = f_floor;
        self
    }
}

/// Full result returned by [`HbPnoisePlan::solve_single`].
#[derive(Clone, Debug)]
pub struct HbPnoiseResult {
    pub freqs_hz: Vec<f64>,
    pub out_psd: Vec<f64>,
    pub out_rms: f64,
    pub nf_ssb_db: Vec<f64>,
    pub nf_dsb_db: Vec<f64>,
    pub gain_re: Vec<f64>,
    pub gain_im: Vec<f64>,
    pub device_psd: Vec<f64>,
    pub device_names: Vec<String>,
}

/// Per-thread scratch for [`HbPnoisePlan`].
#[derive(Default)]
struct HbPnoiseWorker {
    pac_wk: PacWorker,
    noise_scratch: CycloNoiseScratch,
    mu_rhs: Vec<[f64; 2]>,
    w_rhs: Vec<[f64; 2]>,
    mu_diff: Vec<[f64; 2]>,
    mu_time: Vec<[f64; 2]>,
    h_fl: Vec<[f64; 2]>,
    psi_time: Vec<[f64; 2]>,
    q_time: Vec<[f64; 2]>,
    fft_buf: Vec<[f64; 2]>,
    v_bar_full: Vec<f64>,
    trap_weights: Vec<f64>,
    out_psd_tmp: Vec<f64>,
    h2_sig_tmp: Vec<f64>,
    h2_img_tmp: Vec<f64>,
    nf_ssb_tmp: Vec<f64>,
    nf_dsb_tmp: Vec<f64>,
}

impl HbPnoiseWorker {
    fn ensure(
        &mut self,
        model: &CyclostationaryNoiseModel,
        n: usize,
        k: usize,
        m: usize,
        n_pac: usize,
        n_freq: usize,
    ) {
        self.noise_scratch.ensure(model, m);
        let n_src = model.sources.len().max(1);
        if self.mu_rhs.len() < n_pac {
            self.mu_rhs.resize(n_pac, [0.0, 0.0]);
            self.w_rhs.resize(n_pac, [0.0, 0.0]);
        }
        if self.mu_diff.len() < k {
            self.mu_diff.resize(k, [0.0, 0.0]);
            self.h_fl.resize(k, [0.0, 0.0]);
        }
        if self.mu_time.len() < n_src * m {
            self.mu_time.resize(n_src * m, [0.0, 0.0]);
        }
        if self.psi_time.len() < m {
            self.psi_time.resize(m, [0.0, 0.0]);
            self.q_time.resize(m, [0.0, 0.0]);
            self.fft_buf.resize(m, [0.0, 0.0]);
        }
        if self.v_bar_full.len() < n * m {
            self.v_bar_full.resize(n * m, 0.0);
        }
        if self.trap_weights.len() < n_freq {
            self.trap_weights.resize(n_freq, 0.0);
            self.out_psd_tmp.resize(n_freq, 0.0);
            self.h2_sig_tmp.resize(n_freq, 0.0);
            self.h2_img_tmp.resize(n_freq, 0.0);
            self.nf_ssb_tmp.resize(n_freq, 0.0);
            self.nf_dsb_tmp.resize(n_freq, 0.0);
        }
    }
}

thread_local! {
    static HB_PNOISE_WORKER: RefCell<HbPnoiseWorker> = RefCell::new(HbPnoiseWorker::default());
}

/// Compiled driven cyclostationary HB-PNOISE engine with $O(1)$ coupled HB $\rightarrow$ PNOISE VJP.
#[derive(Clone)]
pub struct HbPnoisePlan {
    pac: HbPacPlan,
    noise: CyclostationaryNoiseModel,
    cfg: HbPnoiseConfig,
    out_p_unk: Option<u32>,
    out_n_unk: Option<u32>,
    temp_k: f64,
    rs_eval: Option<RsEvaluator>,
    has_image: bool,
    sb_out: usize,
    sb_in: usize,
    sb_img: usize,
}

impl HbPnoisePlan {
    /// Compiles a cyclostationary HB-PNOISE plan for `netlist` and [`HbPnoiseConfig`].
    pub fn compile(
        netlist: &NonlinearNetlist,
        config: &HbPnoiseConfig,
    ) -> Result<Self, CircuitError> {
        let h = config.hb.harmonics;
        if h == 0 {
            return Err(CircuitError::Shape(
                "HB-PNOISE needs at least one harmonic".into(),
            ));
        }
        let check_sb = |label: &str, sb: isize| -> Result<usize, CircuitError> {
            if sb < -(h as isize) || sb > h as isize {
                return Err(CircuitError::Shape(format!(
                    "HB-PNOISE {label} sideband {sb} outside [-{h}, +{h}]"
                )));
            }
            Ok((sb + h as isize) as usize)
        };
        let sb_out = check_sb("output", config.output_sideband)?;
        let sb_in = check_sb("input", config.input_sideband)?;
        let (has_image, sb_img) = match config.image_sideband {
            Some(img) => (true, check_sb("image", img)?),
            None => (false, sb_in),
        };

        let out_p_unk = netlist.net().node_unknown(config.out_p).map(|u| u as u32);
        let out_n_unk = netlist.net().node_unknown(config.out_n).map(|u| u as u32);
        if out_p_unk.is_none() && out_n_unk.is_none() {
            return Err(CircuitError::Shape(
                "HB-PNOISE output probe nodes are both GND".into(),
            ));
        }
        let probe = out_p_unk.or(out_n_unk).unwrap() as usize;
        let pac_cfg = HbPacConfig {
            hb: config.hb.clone(),
            input_source: config.input_source,
            input_sideband: config.input_sideband,
            probes: vec![probe],
        };
        let pac = HbPacPlan::compile(netlist, &pac_cfg)?;
        let temp_k = if config.temp_k.is_finite() && config.temp_k > 0.0 {
            config.temp_k
        } else {
            DEFAULT_TEMP_K
        };
        let noise = CyclostationaryNoiseModel::compile(netlist, temp_k)?;
        let rs_eval = RsEvaluator::from_netlist(netlist, config.r_source, config.r_source_element)?;

        Ok(Self {
            pac,
            noise,
            cfg: config.clone(),
            out_p_unk,
            out_n_unk,
            temp_k,
            rs_eval,
            has_image,
            sb_out,
            sb_in,
            sb_img,
        })
    }

    #[inline]
    pub fn unknowns(&self) -> usize {
        self.pac.unknowns()
    }

    #[inline]
    pub fn num_harmonics(&self) -> usize {
        self.pac.num_harmonics()
    }

    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.pac.spectrum_len()
    }

    #[inline]
    pub fn num_samples(&self) -> usize {
        self.pac.num_samples()
    }

    #[inline]
    pub fn fundamental(&self) -> f64 {
        self.pac.fundamental()
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.pac.param_count()
    }

    pub fn param_names(&self) -> &[String] {
        self.pac.param_names()
    }

    #[inline]
    pub fn input_source(&self) -> Option<usize> {
        self.cfg.input_source
    }

    #[inline]
    pub fn num_noise_sources(&self) -> usize {
        self.noise.num_sources()
    }

    pub fn device_names(&self) -> Vec<&str> {
        self.noise.source_names()
    }

    /// Runs the forward HB-PNOISE sweep into preallocated caller slices (zero heap
    /// allocations after warm-up). Returns band-integrated output RMS voltage `sqrt(int S_out df)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pnoise_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        out_psd: &mut [f64],
        out_nf_ssb_db: &mut [f64],
        out_nf_dsb_db: &mut [f64],
        out_gain_re: &mut [f64],
        out_gain_im: &mut [f64],
        mut out_device_psd: Option<&mut [f64]>,
    ) -> Result<f64, CircuitError> {
        let n_params = self.pac.param_count();
        if params.len() != n_params {
            return Err(CircuitError::Shape(format!(
                "expected {n_params} parameter values, got {}",
                params.len()
            )));
        }
        let n_freq = freqs_hz.len();
        let n_src = self.noise.sources.len();
        if out_psd.len() < n_freq {
            return Err(CircuitError::Shape("out_psd buffer too short".into()));
        }
        if !out_nf_ssb_db.is_empty() && out_nf_ssb_db.len() < n_freq {
            return Err(CircuitError::Shape("out_nf_ssb_db buffer too short".into()));
        }
        if !out_nf_dsb_db.is_empty() && out_nf_dsb_db.len() < n_freq {
            return Err(CircuitError::Shape("out_nf_dsb_db buffer too short".into()));
        }
        if !out_gain_re.is_empty() && (out_gain_re.len() < n_freq || out_gain_im.len() < n_freq) {
            return Err(CircuitError::Shape("out_gain buffers too short".into()));
        }
        if let Some(ref dp) = out_device_psd {
            if dp.len() < n_freq * n_src {
                return Err(CircuitError::Shape(
                    "out_device_psd buffer too short".into(),
                ));
            }
        }
        if n_freq == 0 {
            return Ok(0.0);
        }

        let rs_val = match &self.rs_eval {
            Some(ev) => Some(ev.eval(params)?),
            None => None,
        };
        let four_kt_rs = rs_val.map(|r| 4.0 * BOLTZMANN * self.temp_k * r);

        let (n, k, m, h) = (
            self.unknowns(),
            self.spectrum_len(),
            self.num_samples(),
            self.num_harmonics(),
        );
        let n_pac = n * k;
        let inv_m = 1.0 / m as f64;
        let f0 = self.fundamental();
        let f_floor = self.cfg.f_floor.max(1e-12);

        HB_PNOISE_WORKER.with(|cell| -> Result<f64, CircuitError> {
            let mut wk_guard = cell.borrow_mut();
            let wk = &mut *wk_guard;
            self.pac.ensure_worker_for_self(&mut wk.pac_wk);
            wk.ensure(&self.noise, n, k, m, n_pac, n_freq);

            self.pac.solve_hb_and_prepare(params, &mut wk.pac_wk)?;
            synthesize_active_nodes_time(
                self.pac.hb_plan().fft_scalar(),
                &wk.pac_wk.x_star[..n_pac],
                &self.noise.active_nodes,
                n,
                k,
                m,
                &mut wk.pac_wk.x_time_full,
            );
            self.noise.eval_time_values_into(
                params,
                &wk.pac_wk.x_time_full,
                n,
                m,
                &mut wk.noise_scratch,
            )?;

            wk.mu_rhs[..n_pac].fill([0.0, 0.0]);
            if let Some(u) = self.out_p_unk {
                wk.mu_rhs[u as usize * k + self.sb_out][0] += 1.0;
            }
            if let Some(u) = self.out_n_unk {
                wk.mu_rhs[u as usize * k + self.sb_out][0] -= 1.0;
            }

            let cfft = self.pac.cfft();
            let b_in = self.pac.b_in();

            for (fi, &f_out) in freqs_hz.iter().enumerate() {
                let omega_out = TAU * f_out;
                self.pac
                    .stamp_and_factor_at_omega(omega_out, &mut wk.pac_wk)?;
                self.pac.solve_transpose_rhs_into(
                    omega_out,
                    &wk.mu_rhs[..n_pac],
                    &mut wk.pac_wk,
                )?;

                let mu = &wk.pac_wk.adj_sol[..n_pac];
                let mut h_sig = [0.0, 0.0];
                for &(u, sgn) in b_in {
                    let v = mu[u as usize * k + self.sb_in];
                    h_sig[0] += sgn * v[0];
                    h_sig[1] += sgn * v[1];
                }
                let mut h_img = [0.0, 0.0];
                if self.has_image {
                    for &(u, sgn) in b_in {
                        let v = mu[u as usize * k + self.sb_img];
                        h_img[0] += sgn * v[0];
                        h_img[1] += sgn * v[1];
                    }
                }
                if !out_gain_re.is_empty() {
                    out_gain_re[fi] = h_sig[0];
                    out_gain_im[fi] = h_sig[1];
                }

                let mut total_psd = 0.0f64;
                for (e, src) in self.noise.sources.iter().enumerate() {
                    let sbase = e * m;
                    let buf = &mut wk.fft_buf[..m];
                    buf.fill([0.0, 0.0]);
                    for s in 0..k {
                        let ks = s as isize - h as isize;
                        let bin = if ks >= 0 {
                            ks as usize
                        } else {
                            m - (-ks) as usize
                        };
                        let mut dmu = [0.0, 0.0];
                        if let Some(pu) = src.p_unk {
                            let v = mu[pu as usize * k + s];
                            dmu[0] += v[0];
                            dmu[1] += v[1];
                        }
                        if let Some(nu) = src.n_unk {
                            let v = mu[nu as usize * k + s];
                            dmu[0] -= v[0];
                            dmu[1] -= v[1];
                        }
                        buf[bin] = dmu;
                    }
                    cfft.transform_unscaled(buf, false);

                    let mut dev_psd = 0.0f64;
                    let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
                    for q in 0..m {
                        let mod2 = buf[q][0] * buf[q][0] + buf[q][1] * buf[q][1];
                        dev_psd += mod2 * sw[q];
                    }
                    dev_psd *= inv_m;

                    if !src.flicker_zero {
                        let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                        let qbuf = &mut wk.q_time[..m];
                        for q in 0..m {
                            qbuf[q] = [buf[q][0] * mfl[q], buf[q][1] * mfl[q]];
                        }
                        cfft.transform_unscaled(qbuf, true);
                        let inv_m2 = inv_m * inv_m;
                        for s in 0..k {
                            let ns = s as isize - h as isize;
                            let bin = if ns >= 0 {
                                ns as usize
                            } else {
                                m - (-ns) as usize
                            };
                            let f_eff = (f_out + ns as f64 * f0).abs().max(f_floor);
                            let h2 = (qbuf[bin][0] * qbuf[bin][0] + qbuf[bin][1] * qbuf[bin][1])
                                * inv_m2;
                            dev_psd += h2 / f_eff.powf(src.ef);
                        }
                    }

                    total_psd += dev_psd;
                    if let Some(ref mut dp) = out_device_psd {
                        dp[fi * n_src + e] = dev_psd;
                    }
                }
                out_psd[fi] = total_psd;

                if let Some(ref_noise) = four_kt_rs {
                    let h2_s = h_sig[0] * h_sig[0] + h_sig[1] * h_sig[1];
                    if !out_nf_ssb_db.is_empty() {
                        let f_ssb = if h2_s > 0.0 && ref_noise > 0.0 {
                            total_psd / (h2_s * ref_noise)
                        } else {
                            f64::NAN
                        };
                        out_nf_ssb_db[fi] = 10.0 * f_ssb.max(1e-300).log10();
                    }
                    if !out_nf_dsb_db.is_empty() {
                        let h2_i = if self.has_image {
                            h_img[0] * h_img[0] + h_img[1] * h_img[1]
                        } else {
                            0.0
                        };
                        let h2_tot = h2_s + h2_i;
                        let f_dsb = if h2_tot > 0.0 && ref_noise > 0.0 {
                            total_psd / (h2_tot * ref_noise)
                        } else {
                            f64::NAN
                        };
                        out_nf_dsb_db[fi] = 10.0 * f_dsb.max(1e-300).log10();
                    }
                }
            }

            fill_trap_weights(freqs_hz, &mut wk.trap_weights[..n_freq]);
            let mut var = 0.0f64;
            for fi in 0..n_freq {
                var += wk.trap_weights[fi] * out_psd[fi];
            }
            Ok(var.max(0.0).sqrt())
        })
    }

    /// Allocating convenience wrapper returning [`HbPnoiseResult`].
    pub fn solve_single(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
    ) -> Result<HbPnoiseResult, CircuitError> {
        let nf = freqs_hz.len();
        let n_src = self.noise.sources.len();
        let mut out_psd = vec![0.0; nf];
        let mut nf_ssb_db = vec![0.0; nf];
        let mut nf_dsb_db = vec![0.0; nf];
        let mut gain_re = vec![0.0; nf];
        let mut gain_im = vec![0.0; nf];
        let mut device_psd = vec![0.0; nf * n_src];
        let out_rms = self.solve_pnoise_into(
            params,
            freqs_hz,
            &mut out_psd,
            &mut nf_ssb_db,
            &mut nf_dsb_db,
            &mut gain_re,
            &mut gain_im,
            Some(&mut device_psd),
        )?;
        Ok(HbPnoiseResult {
            freqs_hz: freqs_hz.to_vec(),
            out_psd,
            out_rms,
            nf_ssb_db,
            nf_dsb_db,
            gain_re,
            gain_im,
            device_psd,
            device_names: self
                .device_names()
                .into_iter()
                .map(str::to_string)
                .collect(),
        })
    }

    /// Coupled HB $\rightarrow$ HB-PNOISE exact $O(1)$ total-derivative VJP.
    ///
    /// Accepts upstream cotangents on `out_psd` (required, length `n_freq`), plus
    /// optional cotangents on `out_rms`, `nf_ssb_db`, and `nf_dsb_db`.
    /// Captures ALL sensitivities: direct noise-source modulation, PXF conversion matrix
    /// shifts, linear/reactive elements, and LO HB operating-point shifts.
    /// Zero heap allocations after warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pnoise_vjp_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        psd_cot: &[f64],
        rms_cot: f64,
        nf_ssb_db_cot: Option<&[f64]>,
        nf_dsb_db_cot: Option<&[f64]>,
        out_psd: &mut [f64],
        out_nf_ssb_db: &mut [f64],
        out_nf_dsb_db: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<f64, CircuitError> {
        let n_params = self.pac.param_count();
        if params.len() != n_params {
            return Err(CircuitError::Shape("parameter length mismatch".into()));
        }
        let n_freq = freqs_hz.len();
        if psd_cot.len() < n_freq || out_psd.len() < n_freq {
            return Err(CircuitError::Shape(
                "out_psd / psd_cot buffer too short".into(),
            ));
        }
        if let Some(c) = nf_ssb_db_cot {
            if c.len() < n_freq {
                return Err(CircuitError::Shape("nf_ssb_db_cot too short".into()));
            }
        }
        if let Some(c) = nf_dsb_db_cot {
            if c.len() < n_freq {
                return Err(CircuitError::Shape("nf_dsb_db_cot too short".into()));
            }
        }
        if !out_nf_ssb_db.is_empty() && out_nf_ssb_db.len() < n_freq {
            return Err(CircuitError::Shape("out_nf_ssb_db buffer too short".into()));
        }
        if !out_nf_dsb_db.is_empty() && out_nf_dsb_db.len() < n_freq {
            return Err(CircuitError::Shape("out_nf_dsb_db buffer too short".into()));
        }
        if out_grads.len() < n_params {
            return Err(CircuitError::Shape("out_grads buffer too short".into()));
        }
        out_grads[..n_params].fill(0.0);
        if n_freq == 0 {
            return Ok(0.0);
        }

        let (n, k, m, h) = (
            self.unknowns(),
            self.spectrum_len(),
            self.num_samples(),
            self.num_harmonics(),
        );
        let n_pac = n * k;
        let inv_m = 1.0 / m as f64;
        let inv_m2 = inv_m * inv_m;
        let f0 = self.fundamental();
        let f_floor = self.cfg.f_floor.max(1e-12);
        let inv_ln10_10 = 10.0 / std::f64::consts::LN_10;

        HB_PNOISE_WORKER.with(|cell| -> Result<f64, CircuitError> {
            let mut wk_guard = cell.borrow_mut();
            let wk = &mut *wk_guard;
            self.pac.ensure_worker_for_self(&mut wk.pac_wk);
            wk.ensure(&self.noise, n, k, m, n_pac, n_freq);

            self.pac.solve_hb_and_prepare(params, &mut wk.pac_wk)?;
            synthesize_active_nodes_time(
                self.pac.hb_plan().fft_scalar(),
                &wk.pac_wk.x_star[..n_pac],
                &self.noise.active_nodes,
                n,
                k,
                m,
                &mut wk.pac_wk.x_time_full,
            );
            self.noise.eval_time_values_into(
                params,
                &wk.pac_wk.x_time_full,
                n,
                m,
                &mut wk.noise_scratch,
            )?;

            let n_src = self.noise.sources.len();
            wk.pac_wk.w_g[..self.pac.n_dev_ports() * m].fill(0.0);
            wk.pac_wk.w_c[..self.pac.n_chg_ports() * m].fill(0.0);
            wk.noise_scratch.w_white[..n_src.max(1) * m].fill(0.0);
            wk.noise_scratch.w_m_fl[..n_src.max(1) * m].fill(0.0);
            wk.v_bar_full[..n * m].fill(0.0);

            wk.mu_rhs[..n_pac].fill([0.0, 0.0]);
            if let Some(u) = self.out_p_unk {
                wk.mu_rhs[u as usize * k + self.sb_out][0] += 1.0;
            }
            if let Some(u) = self.out_n_unk {
                wk.mu_rhs[u as usize * k + self.sb_out][0] -= 1.0;
            }

            let rs_val = match &self.rs_eval {
                Some(ev) => Some(ev.eval(params)?),
                None => None,
            };
            let four_kt_rs = rs_val.map(|r| 4.0 * BOLTZMANN * self.temp_k * r);

            let cfft = self.pac.cfft();
            let b_in = self.pac.b_in();

            // Pre-pass only when `rms_cot != 0`: we need total `out_rms` before knowing `d(rms)/dS_k`.
            // When `rms_cot == 0`, everything finishes in a single frequency pass.
            let need_rms_prepass = rms_cot != 0.0;
            let mut rms_val = 0.0f64;
            if need_rms_prepass {
                for (fi, &f_out) in freqs_hz.iter().enumerate() {
                    let omega_out = TAU * f_out;
                    self.pac
                        .stamp_and_factor_at_omega(omega_out, &mut wk.pac_wk)?;
                    self.pac.solve_transpose_rhs_into(
                        omega_out,
                        &wk.mu_rhs[..n_pac],
                        &mut wk.pac_wk,
                    )?;
                    let mu = &wk.pac_wk.adj_sol[..n_pac];
                    let mut total_psd = 0.0f64;
                    for (e, src) in self.noise.sources.iter().enumerate() {
                        let sbase = e * m;
                        let buf = &mut wk.fft_buf[..m];
                        buf.fill([0.0, 0.0]);
                        for s in 0..k {
                            let ks = s as isize - h as isize;
                            let bin = if ks >= 0 {
                                ks as usize
                            } else {
                                m - (-ks) as usize
                            };
                            let mut dmu = [0.0, 0.0];
                            if let Some(pu) = src.p_unk {
                                let v = mu[pu as usize * k + s];
                                dmu[0] += v[0];
                                dmu[1] += v[1];
                            }
                            if let Some(nu) = src.n_unk {
                                let v = mu[nu as usize * k + s];
                                dmu[0] -= v[0];
                                dmu[1] -= v[1];
                            }
                            buf[bin] = dmu;
                        }
                        cfft.transform_unscaled(buf, false);
                        let mut dev_psd = 0.0f64;
                        let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
                        for q in 0..m {
                            dev_psd += (buf[q][0] * buf[q][0] + buf[q][1] * buf[q][1]) * sw[q];
                        }
                        dev_psd *= inv_m;
                        if !src.flicker_zero {
                            let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                            let qbuf = &mut wk.q_time[..m];
                            for q in 0..m {
                                qbuf[q] = [buf[q][0] * mfl[q], buf[q][1] * mfl[q]];
                            }
                            cfft.transform_unscaled(qbuf, true);
                            for s in 0..k {
                                let ns = s as isize - h as isize;
                                let bin = if ns >= 0 {
                                    ns as usize
                                } else {
                                    m - (-ns) as usize
                                };
                                let f_eff = (f_out + ns as f64 * f0).abs().max(f_floor);
                                let h2 = (qbuf[bin][0] * qbuf[bin][0]
                                    + qbuf[bin][1] * qbuf[bin][1])
                                    * inv_m2;
                                dev_psd += h2 / f_eff.powf(src.ef);
                            }
                        }
                        total_psd += dev_psd;
                    }
                    out_psd[fi] = total_psd;
                }
                fill_trap_weights(freqs_hz, &mut wk.trap_weights[..n_freq]);
                let mut var = 0.0f64;
                for fi in 0..n_freq {
                    var += wk.trap_weights[fi] * out_psd[fi];
                }
                rms_val = var.max(0.0).sqrt();
            }

            let mut rs_cot_total = 0.0f64;
            let mut var_final = 0.0f64;
            if !need_rms_prepass {
                fill_trap_weights(freqs_hz, &mut wk.trap_weights[..n_freq]);
            }

            for (fi, &f_out) in freqs_hz.iter().enumerate() {
                let omega_out = TAU * f_out;
                self.pac
                    .stamp_and_factor_at_omega(omega_out, &mut wk.pac_wk)?;
                self.pac.solve_transpose_rhs_into(
                    omega_out,
                    &wk.mu_rhs[..n_pac],
                    &mut wk.pac_wk,
                )?;
                let mu = &wk.pac_wk.adj_sol[..n_pac];

                let mut h_sig = [0.0, 0.0];
                for &(u, sgn) in b_in {
                    let v = mu[u as usize * k + self.sb_in];
                    h_sig[0] += sgn * v[0];
                    h_sig[1] += sgn * v[1];
                }
                let mut h_img = [0.0, 0.0];
                if self.has_image {
                    for &(u, sgn) in b_in {
                        let v = mu[u as usize * k + self.sb_img];
                        h_img[0] += sgn * v[0];
                        h_img[1] += sgn * v[1];
                    }
                }

                let mut total_psd = 0.0f64;
                for (e, src) in self.noise.sources.iter().enumerate() {
                    let sbase = e * m;
                    let buf = &mut wk.fft_buf[..m];
                    buf.fill([0.0, 0.0]);
                    for s in 0..k {
                        let ks = s as isize - h as isize;
                        let bin = if ks >= 0 {
                            ks as usize
                        } else {
                            m - (-ks) as usize
                        };
                        let mut dmu = [0.0, 0.0];
                        if let Some(pu) = src.p_unk {
                            let v = mu[pu as usize * k + s];
                            dmu[0] += v[0];
                            dmu[1] += v[1];
                        }
                        if let Some(nu) = src.n_unk {
                            let v = mu[nu as usize * k + s];
                            dmu[0] -= v[0];
                            dmu[1] -= v[1];
                        }
                        buf[bin] = dmu;
                    }
                    cfft.transform_unscaled(buf, false);
                    wk.mu_time[sbase..sbase + m].copy_from_slice(buf);

                    let mut dev_psd = 0.0f64;
                    let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
                    for q in 0..m {
                        dev_psd += (buf[q][0] * buf[q][0] + buf[q][1] * buf[q][1]) * sw[q];
                    }
                    dev_psd *= inv_m;

                    if !src.flicker_zero {
                        let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                        let qbuf = &mut wk.q_time[..m];
                        for q in 0..m {
                            qbuf[q] = [buf[q][0] * mfl[q], buf[q][1] * mfl[q]];
                        }
                        cfft.transform_unscaled(qbuf, true);
                        for s in 0..k {
                            let ns = s as isize - h as isize;
                            let bin = if ns >= 0 {
                                ns as usize
                            } else {
                                m - (-ns) as usize
                            };
                            let f_eff = (f_out + ns as f64 * f0).abs().max(f_floor);
                            let h_n = [qbuf[bin][0] * inv_m, qbuf[bin][1] * inv_m];
                            let h2 = h_n[0] * h_n[0] + h_n[1] * h_n[1];
                            dev_psd += h2 / f_eff.powf(src.ef);
                        }
                    }
                    total_psd += dev_psd;
                }
                out_psd[fi] = total_psd;
                var_final += wk.trap_weights[fi] * total_psd;

                // Combine PSD + RMS + SSB/DSB NF cotangents into `(alpha_psd, alpha_h2_sig, alpha_h2_img, rs_cot)`.
                let mut alpha_psd = psd_cot[fi];
                if need_rms_prepass && rms_val > 0.0 {
                    alpha_psd += rms_cot * wk.trap_weights[fi] / (2.0 * rms_val);
                }
                let mut alpha_h2_sig = 0.0f64;
                let mut alpha_h2_img = 0.0f64;

                if let (Some(ref_noise), Some(rs)) = (four_kt_rs, rs_val) {
                    let h2_s = h_sig[0] * h_sig[0] + h_sig[1] * h_sig[1];
                    let f_ssb = if h2_s > 0.0 && ref_noise > 0.0 {
                        total_psd / (h2_s * ref_noise)
                    } else {
                        f64::NAN
                    };
                    if !out_nf_ssb_db.is_empty() {
                        out_nf_ssb_db[fi] = 10.0 * f_ssb.max(1e-300).log10();
                    }
                    if let Some(c_ssb) = nf_ssb_db_cot.map(|c| c[fi]).filter(|&v| v != 0.0) {
                        if h2_s > 0.0 && ref_noise > 0.0 && total_psd > 0.0 {
                            let f_cot = c_ssb * inv_ln10_10 / f_ssb;
                            alpha_psd += f_cot / (h2_s * ref_noise);
                            alpha_h2_sig -= f_cot * f_ssb / h2_s;
                            rs_cot_total -= f_cot * f_ssb / rs;
                        }
                    }

                    let h2_i = if self.has_image {
                        h_img[0] * h_img[0] + h_img[1] * h_img[1]
                    } else {
                        0.0
                    };
                    let h2_tot = h2_s + h2_i;
                    let f_dsb = if h2_tot > 0.0 && ref_noise > 0.0 {
                        total_psd / (h2_tot * ref_noise)
                    } else {
                        f64::NAN
                    };
                    if !out_nf_dsb_db.is_empty() {
                        out_nf_dsb_db[fi] = 10.0 * f_dsb.max(1e-300).log10();
                    }
                    if let Some(c_dsb) = nf_dsb_db_cot.map(|c| c[fi]).filter(|&v| v != 0.0) {
                        if h2_tot > 0.0 && ref_noise > 0.0 && total_psd > 0.0 {
                            let f_cot = c_dsb * inv_ln10_10 / f_dsb;
                            alpha_psd += f_cot / (h2_tot * ref_noise);
                            alpha_h2_sig -= f_cot * f_dsb / h2_tot;
                            if self.has_image {
                                alpha_h2_img -= f_cot * f_dsb / h2_tot;
                            }
                            rs_cot_total -= f_cot * f_dsb / rs;
                        }
                    }
                }

                if alpha_psd == 0.0 && alpha_h2_sig == 0.0 && alpha_h2_img == 0.0 {
                    continue;
                }

                // Assemble unconjugated RHS `g_hat = bar_mu_r - j bar_mu_i` for `J_PAC w = g_hat`.
                wk.w_rhs[..n_pac].fill([0.0, 0.0]);
                if alpha_psd != 0.0 {
                    let two_a_inv_m = 2.0 * alpha_psd * inv_m;
                    let a_inv_m = alpha_psd * inv_m;
                    for (e, src) in self.noise.sources.iter().enumerate() {
                        let sbase = e * m;
                        let mu_t = &wk.mu_time[sbase..sbase + m];
                        let sw = &wk.noise_scratch.s_white[sbase..sbase + m];
                        for q in 0..m {
                            let mut_r = mu_t[q][0];
                            let mut_i = mu_t[q][1];
                            let mod2 = mut_r * mut_r + mut_i * mut_i;
                            wk.noise_scratch.w_white[sbase + q] += a_inv_m * mod2;
                            // `q_e(t_m) = (2 alpha / M) conj(mu_t) S_white(t_m)`
                            wk.q_time[q] =
                                [two_a_inv_m * mut_r * sw[q], -two_a_inv_m * mut_i * sw[q]];
                        }

                        if !src.flicker_zero {
                            let mfl = &wk.noise_scratch.m_fl[sbase..sbase + m];
                            let hbuf = &mut wk.psi_time[..m];
                            for q in 0..m {
                                hbuf[q] = [mu_t[q][0] * mfl[q], mu_t[q][1] * mfl[q]];
                            }
                            cfft.transform_unscaled(hbuf, true);

                            let fbuf = &mut wk.fft_buf[..m];
                            fbuf.fill([0.0, 0.0]);
                            for s in 0..k {
                                let ns = s as isize - h as isize;
                                let bin = if ns >= 0 {
                                    ns as usize
                                } else {
                                    m - (-ns) as usize
                                };
                                let f_eff = (f_out + ns as f64 * f0).abs().max(f_floor);
                                let c_en = f_eff.powf(-src.ef);
                                let h_conj = [hbuf[bin][0] * inv_m, -hbuf[bin][1] * inv_m];
                                fbuf[bin] = [
                                    two_a_inv_m * c_en * h_conj[0],
                                    two_a_inv_m * c_en * h_conj[1],
                                ];
                            }
                            cfft.transform_unscaled(fbuf, true);
                            // `fbuf[q] == psi_e(t_m)`
                            for q in 0..m {
                                let psi = fbuf[q];
                                let mt = mu_t[q];
                                wk.noise_scratch.w_m_fl[sbase + q] +=
                                    psi[0] * mt[0] - psi[1] * mt[1];
                                wk.q_time[q][0] += psi[0] * mfl[q];
                                wk.q_time[q][1] += psi[1] * mfl[q];
                            }
                        }

                        cfft.transform_unscaled(&mut wk.q_time[..m], false);
                        for s in 0..k {
                            let ks = s as isize - h as isize;
                            let bin = if ks >= 0 {
                                ks as usize
                            } else {
                                m - (-ks) as usize
                            };
                            let gk = wk.q_time[bin];
                            if let Some(pu) = src.p_unk {
                                let idx = pu as usize * k + s;
                                wk.w_rhs[idx][0] += gk[0];
                                wk.w_rhs[idx][1] += gk[1];
                            }
                            if let Some(nu) = src.n_unk {
                                let idx = nu as usize * k + s;
                                wk.w_rhs[idx][0] -= gk[0];
                                wk.w_rhs[idx][1] -= gk[1];
                            }
                        }
                    }
                }

                if alpha_h2_sig != 0.0 {
                    for &(u, sgn) in b_in {
                        let idx = u as usize * k + self.sb_in;
                        wk.w_rhs[idx][0] += 2.0 * alpha_h2_sig * sgn * h_sig[0];
                        wk.w_rhs[idx][1] -= 2.0 * alpha_h2_sig * sgn * h_sig[1];
                    }
                }
                if self.has_image && alpha_h2_img != 0.0 {
                    for &(u, sgn) in b_in {
                        let idx = u as usize * k + self.sb_img;
                        wk.w_rhs[idx][0] += 2.0 * alpha_h2_img * sgn * h_img[0];
                        wk.w_rhs[idx][1] -= 2.0 * alpha_h2_img * sgn * h_img[1];
                    }
                }

                self.pac
                    .solve_forward_rhs_into(omega_out, &wk.w_rhs[..n_pac], &mut wk.pac_wk)?;
                self.pac
                    .contract_mu_w_at_omega(params, omega_out, &mut wk.pac_wk, out_grads);
            }

            if let Some(ev) = &self.rs_eval {
                if n_params > 0 && rs_cot_total != 0.0 {
                    ev.eval_and_accum_grad(params, rs_cot_total, out_grads)?;
                }
            }

            if n_params > 0 {
                let n_nl_nodes = self.pac.hb_plan().nl_nodes().len();
                wk.pac_wk.v_bar_time[..n_nl_nodes * m].fill(0.0);
                self.pac
                    .eval_hess_accumulate_into(params, &mut wk.pac_wk, out_grads)?;

                synthesize_active_nodes_time(
                    self.pac.hb_plan().fft_scalar(),
                    &wk.pac_wk.x_star[..n_pac],
                    &self.noise.active_nodes,
                    n,
                    k,
                    m,
                    &mut wk.pac_wk.x_time_full,
                );
                self.noise.eval_time_partials_pullback_into(
                    params,
                    &wk.pac_wk.x_time_full,
                    n,
                    m,
                    &mut wk.noise_scratch,
                    &mut wk.v_bar_full[..n * m],
                    out_grads,
                )?;

                self.pac.pullback_vbar_with_extra_to_hb_into(
                    params,
                    &mut wk.pac_wk,
                    &self.noise.active_nodes,
                    &wk.v_bar_full[..n * m],
                    out_grads,
                )?;
            }

            Ok(var_final.max(0.0).sqrt())
        })
    }

    /// Band-integrated RMS noise + $O(1)$ VJP in one call (zero heap allocations after warm-up).
    pub fn solve_integrated_pnoise_vjp_into(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        out_psd: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<f64, CircuitError> {
        let nf = freqs_hz.len();
        thread_local! {
            static ZERO_COTS: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
        }
        ZERO_COTS.with(|zcell| {
            let mut z = zcell.borrow_mut();
            if z.len() < nf {
                z.resize(nf, 0.0);
            }
            self.solve_pnoise_vjp_into(
                params,
                freqs_hz,
                &z[..nf],
                1.0,
                None,
                None,
                out_psd,
                &mut [],
                &mut [],
                out_grads,
            )
        })
    }
}

/// Synthesizes `x_time_full[q * n + u]` for every `u` in `active_nodes` from `x_star`.
pub(crate) fn synthesize_active_nodes_time(
    fft: &crate::RealFftPlan,
    x_star: &[f64],
    active_nodes: &[u32],
    n: usize,
    k: usize,
    m: usize,
    x_time_full: &mut [f64],
) {
    thread_local! {
        static TMP_TIME: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    }
    TMP_TIME.with(|cell| {
        let mut tbuf = cell.borrow_mut();
        if tbuf.len() < m {
            tbuf.resize(m, 0.0);
        }
        for &u in active_nodes {
            let u = u as usize;
            fft.idft_to_time(&x_star[u * k..(u + 1) * k], &mut tbuf[..m]);
            for q in 0..m {
                x_time_full[q * n + u] = tbuf[q];
            }
        }
    });
}

#[inline]
pub(crate) fn fill_trap_weights(freqs: &[f64], weights: &mut [f64]) {
    let n = freqs.len();
    if n == 0 {
        return;
    }
    weights[..n].fill(0.0);
    if n < 2 {
        return;
    }
    weights[0] = 0.5 * (freqs[1] - freqs[0]);
    weights[n - 1] = 0.5 * (freqs[n - 1] - freqs[n - 2]);
    for i in 1..n - 1 {
        weights[i] = 0.5 * (freqs[i + 1] - freqs[i - 1]);
    }
}
