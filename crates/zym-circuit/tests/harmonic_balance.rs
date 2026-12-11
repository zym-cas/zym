//! Compiled lockstep Harmonic Balance correctness.
//!
//! Every operator in the engine (analysis, synthesis, the Toeplitz + Hankel
//! conversion matrix, the exact Jacobian and its transpose) is the discrete
//! matrix implemented by `hb_fft`, so the checks below are independent
//! cross-validations against the rest of the crate:
//!
//! * a *linear* circuit must reproduce `SparseAcPlan` harmonic for harmonic
//!   (`c_k = Re V`, `s_k = -Im V`) to the AC solver's own tolerance;
//! * a *nonlinear* circuit must reproduce the transient engine once it has
//!   settled into its periodic steady state (diode rectifier, varactor tank,
//!   CMOS common-source amplifier);
//! * the direct and matrix-free solvers, and every SIMD backend, must agree
//!   on the same spectrum over lockstep corner counts that exercise partial
//!   blocks and the cold RF-drive rescue;
//! * the frequency-domain adjoint must match central finite differences.

use std::f64::consts::TAU;

use zym_circuit::spice::{parse_spice, SpiceAnalysis, SpiceError, SpiceParseConfig};
use zym_circuit::{
    AcPlanConfig, HarmonicBalancePlan, HbConfig, HbLinearSolver, NodeId, NonlinearNetlist,
    SimdMode, SparseAcPlan, Waveform, GND,
};

const VT: f64 = 0.025_852;
const F0: f64 = 1.0e6;

const MODES: [SimdMode; 3] = [SimdMode::Off, SimdMode::Avx2, SimdMode::Avx512];
const SOLVERS: [HbLinearSolver; 2] = [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres];

fn available(mode: SimdMode) -> bool {
    mode == SimdMode::Off || mode.is_available()
}

fn plan(
    net: &NonlinearNetlist,
    f0: f64,
    harmonics: usize,
    solver: HbLinearSolver,
    mode: SimdMode,
) -> HarmonicBalancePlan {
    let config = HbConfig::new(f0, harmonics)
        .with_linear_solver(solver)
        .with_simd(mode);
    HarmonicBalancePlan::compile(net, &config).expect("harmonic balance plan")
}

/// Linear plan without the `gmin` diagonals, so the AC parity sees the same
/// matrix as `SparseAcPlan`.
fn linear_plan(
    net: &NonlinearNetlist,
    solver: HbLinearSolver,
    mode: SimdMode,
) -> HarmonicBalancePlan {
    let mut config = HbConfig::new(F0, 6)
        .with_linear_solver(solver)
        .with_simd(mode);
    config.gmin = 0.0;
    HarmonicBalancePlan::compile(net, &config).expect("harmonic balance plan")
}

/// `spectrum[probe * k + j]` of one row-major solution.
fn at(spectrum: &[f64], k: usize, probe: usize, j: usize) -> f64 {
    spectrum[probe * k + j]
}

// ----------------------------------------------------------------------
// Linear circuits reproduce the AC solver
// ----------------------------------------------------------------------

/// Series R + shunt C low-pass driven by a unit sine at `frequency`.
fn lowpass(frequency: f64) -> (NonlinearNetlist, NodeId, NodeId) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc_sine(vin, GND, 0.0, 1.0, frequency, 0.0, 0.0, 0.0);
    net.add_resistor(vin, out, 1.0e3);
    net.add_capacitor(out, GND, 100e-12);
    (net, vin, out)
}

/// Three-node RC ladder driven by two independent tones: a unit voltage
/// sine at the fundamental on the input and a 1 mA current sine at the third
/// harmonic injected into the middle node.
fn rc_ladder() -> (NonlinearNetlist, Vec<NodeId>, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let a = net.node("a");
    let b = net.node("b");
    let c = net.node("c");
    let vsrc = net.add_vsrc_sine(vin, GND, 0.0, 1.0, F0, 0.0, 0.0, 0.0);
    let isrc = net.add_isrc_waveform(
        b,
        GND,
        Waveform::Sine {
            v_offset: 0.0,
            v_amp: 1.0e-3,
            freq_hz: 3.0 * F0,
            t_delay: 0.0,
            damping: 0.0,
            phase_deg: 0.0,
        },
    );
    net.add_resistor(vin, a, 2.2e3);
    net.add_resistor(a, b, 4.7e3);
    net.add_resistor(b, c, 1.0e3);
    net.add_capacitor(a, GND, 33e-12);
    net.add_capacitor(b, c, 47e-12);
    net.add_capacitor(c, GND, 220e-12);
    (net, vec![vin, a, b, c], vsrc, isrc)
}

/// Source-side R, a series inductor (branch unknown) and a shunt C.
fn rlc() -> (NonlinearNetlist, Vec<NodeId>) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc_sine(vin, GND, 0.0, 1.0, F0, 0.0, 0.0, 0.0);
    net.add_resistor(vin, GND, 50.0);
    net.add_inductor(vin, out, 1.0e-6);
    net.add_capacitor(out, GND, 1.0e-9);
    (net, vec![vin, out])
}

#[test]
fn linear_spectra_match_sparse_ac_harmonic_for_harmonic() {
    let harmonics = 6usize;
    for &(frequency, drive_harmonic) in &[(F0, 1usize), (3.0 * F0, 3usize), (6.0 * F0, 6usize)] {
        let (net, vin, out) = lowpass(frequency);
        let probes = [vin.0 as usize - 1, out.0 as usize - 1];
        let ac = SparseAcPlan::compile(net.net(), AcPlanConfig::new(out, GND)).expect("ac plan");
        let [h_re, h_im] = ac.solve_omega(TAU * frequency).expect("ac solve");
        for solver in SOLVERS {
            for mode in MODES {
                if !available(mode) {
                    continue;
                }
                let plan = linear_plan(&net, solver, mode);
                let spectrum = plan.solve_single(&[]).expect("hb solve");
                let residual = plan.residual_inf_norm(&spectrum, &[]).expect("residual");
                assert!(
                    residual < 1e-13,
                    "{solver:?} {mode:?} residual {residual:e}"
                );
                let k = plan.spectrum_len();
                for probe in probes {
                    for harmonic in 1..=harmonics {
                        // Phasor `V = c - j s` of `A sin(w t)` is `-j A`; the
                        // source node itself carries the unit sine.
                        let (c, s) = (
                            at(&spectrum, k, probe, 2 * harmonic - 1),
                            at(&spectrum, k, probe, 2 * harmonic),
                        );
                        let (want_re, want_im) = if harmonic != drive_harmonic {
                            (0.0, 0.0)
                        } else if probe == probes[0] {
                            (0.0, 1.0)
                        } else {
                            (h_im, h_re)
                        };
                        let scale = 1.0 + want_re.abs() + want_im.abs();
                        assert!(
                            (c - want_re).abs() < 1e-13 * scale
                                && (s - want_im).abs() < 1e-13 * scale,
                            "{solver:?} {mode:?}: probe {probe} harmonic {harmonic}: \
                             got {c:e} {s:e}, want {want_re:e} {want_im:e}"
                        );
                    }
                    assert!(at(&spectrum, k, probe, 0).abs() < 1e-14);
                }
            }
        }
    }
}

#[test]
fn linear_multi_node_spectra_match_sparse_ac_on_both_kernels() {
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            // RC ladder: every node against the superposition of both tones.
            {
                let (net, nodes, vsrc, isrc) = rc_ladder();
                let plan = linear_plan(&net, solver, mode);
                let spectrum = plan.solve_single(&[]).expect("hb solve");
                let residual = plan.residual_inf_norm(&spectrum, &[]).expect("residual");
                assert!(
                    residual < 1e-13,
                    "{solver:?} {mode:?} residual {residual:e}"
                );
                let k = plan.spectrum_len();
                for (index, &node) in nodes.iter().enumerate().skip(1) {
                    for (harmonic, excitation, amplitude) in
                        [(1usize, vsrc, 1.0), (3, isrc, 1.0e-3)]
                    {
                        let options = AcPlanConfig {
                            excitation: Some(excitation),
                            ..AcPlanConfig::new(node, GND)
                        };
                        let ac = SparseAcPlan::compile(net.net(), options).expect("ac plan");
                        let [h_re, h_im] = ac
                            .solve_omega(TAU * harmonic as f64 * F0)
                            .expect("ac solve");
                        let probe = node.0 as usize - 1;
                        let (c, s) = (
                            at(&spectrum, k, probe, 2 * harmonic - 1),
                            at(&spectrum, k, probe, 2 * harmonic),
                        );
                        // `H * (-j A) = A (h_im - j h_re)`.
                        let (want_c, want_s) = (amplitude * h_im, amplitude * h_re);
                        let scale = 1.0 + (h_re * h_re + h_im * h_im).sqrt() * amplitude;
                        assert!(
                            (c - want_c).abs() < 1e-12 * scale
                                && (s - want_s).abs() < 1e-12 * scale,
                            "ladder {solver:?} {mode:?} node {index} harmonic {harmonic}: \
                             got {c:e} {s:e}, want {want_c:e} {want_s:e}"
                        );
                    }
                    // Every other harmonic is exactly zero.
                    for j in 0..k {
                        if matches!(j, 0 | 1 | 2 | 5 | 6) {
                            continue;
                        }
                        assert!(
                            at(&spectrum, k, node.0 as usize - 1, j).abs() < 1e-13,
                            "ladder {solver:?} {mode:?} node {index} coefficient {j} is not zero"
                        );
                    }
                }
            }
            // RLC: the inductor branch unknown rides in the same spectrum.
            {
                let (net, nodes) = rlc();
                let plan = linear_plan(&net, solver, mode);
                let spectrum = plan.solve_single(&[]).expect("hb solve");
                let residual = plan.residual_inf_norm(&spectrum, &[]).expect("residual");
                assert!(
                    residual < 1e-13,
                    "{solver:?} {mode:?} residual {residual:e}"
                );
                let k = plan.spectrum_len();
                let ac = SparseAcPlan::compile(net.net(), AcPlanConfig::new(nodes[1], GND))
                    .expect("ac plan");
                let [h_re, h_im] = ac.solve_omega(TAU * F0).expect("ac solve");
                let probe = nodes[1].0 as usize - 1;
                let (c, s) = (at(&spectrum, k, probe, 1), at(&spectrum, k, probe, 2));
                let scale = 1.0 + (h_re * h_re + h_im * h_im).sqrt();
                assert!(
                    (c - h_im).abs() < 1e-12 * scale && (s - h_re).abs() < 1e-12 * scale,
                    "rlc {solver:?} {mode:?}: got {c:e} {s:e}, want {h_im:e} {h_re:e}"
                );
            }
        }
    }
}

// ----------------------------------------------------------------------
// Nonlinear circuits reproduce the transient periodic steady state
// ----------------------------------------------------------------------

/// Harmonics `0..=h` of `probe` over the last of `periods` simulated periods,
/// as `[harmonic][c, s]` from a plain DFT of the fixed-step transient trace.
fn transient_harmonics(
    net: &NonlinearNetlist,
    probe: usize,
    f0: f64,
    h: usize,
    periods: usize,
    steps_per_period: usize,
) -> Vec<[f64; 2]> {
    let config = zym_circuit::TransientConfig {
        method: zym_circuit::TransientMethod::Trapezoidal,
        ..Default::default()
    };
    let plan = zym_circuit::NonlinearTransientPlan::compile(net, config).expect("transient plan");
    let n_steps = periods * steps_per_period;
    let (values, stats) = plan
        .solve_fixed_step(
            &[],
            1,
            None,
            periods as f64 / f0,
            n_steps,
            &[probe],
            SimdMode::Off,
        )
        .expect("transient solve");
    assert_eq!(stats.failed, 0, "{stats:?}");
    let s = steps_per_period;
    let mut out = vec![[0.0f64; 2]; h + 1];
    for k in 0..=h {
        let (mut c, mut sn) = (0.0, 0.0);
        for n in 0..s {
            let x = values[(n_steps - s + n) * 1];
            let angle = TAU * k as f64 * n as f64 / s as f64;
            c += x * angle.cos();
            sn += x * angle.sin();
        }
        let scale = if k == 0 { 1.0 } else { 2.0 } / s as f64;
        out[k] = [c * scale, sn * scale];
    }
    out
}

/// Compares an HB spectrum against the transient periodic steady state.
///
/// `tolerance` is relative to the transient DC + fundamental amplitude and
/// covers the transient truncation error, the HB harmonic truncation and the
/// `1e-12` `gmin` of both engines.
fn cross_validate(
    name: &str,
    net: &NonlinearNetlist,
    probe: usize,
    f0: f64,
    h: usize,
    periods: usize,
    steps_per_period: usize,
    tolerance: f64,
) {
    let truth = transient_harmonics(net, probe, f0, h, periods, steps_per_period);
    let amplitude: f64 = truth[..=1]
        .iter()
        .map(|c| (c[0] * c[0] + c[1] * c[1]).sqrt())
        .sum();
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            let plan = plan(net, f0, h, solver, mode);
            let spectrum = plan.solve_single(&[]).expect("hb solve");
            let residual = plan.residual_inf_norm(&spectrum, &[]).expect("residual");
            assert!(
                residual < 1e-11,
                "{name} {solver:?} {mode:?} residual {residual:e}"
            );
            let k = plan.spectrum_len();
            for (harmonic, &[want_c, want_s]) in truth.iter().enumerate() {
                let (c, s) = if harmonic == 0 {
                    (at(&spectrum, k, probe, 0), 0.0)
                } else {
                    (
                        at(&spectrum, k, probe, 2 * harmonic - 1),
                        at(&spectrum, k, probe, 2 * harmonic),
                    )
                };
                let error = ((c - want_c).powi(2) + (s - want_s).powi(2)).sqrt();
                assert!(
                    error < tolerance * amplitude,
                    "{name} {solver:?} {mode:?} harmonic {harmonic}: \
                     hb {c:e} {s:e}, transient {want_c:e} {want_s:e}, error {error:e}"
                );
            }
            // The synthesised waveform is the same periodic steady state.
            let mut wave = vec![0.0; plan.num_samples()];
            plan.reconstruct_waveform_into(&spectrum, probe, &mut wave);
            let error = wave
                .iter()
                .enumerate()
                .map(|(n, &v)| {
                    let angle = TAU * n as f64 / wave.len() as f64;
                    let want: f64 = truth
                        .iter()
                        .enumerate()
                        .map(|(harmonic, &[c, s])| {
                            c * (harmonic as f64 * angle).cos()
                                + s * (harmonic as f64 * angle).sin()
                        })
                        .sum();
                    (v - want).abs()
                })
                .fold(0.0f64, f64::max);
            assert!(
                error < tolerance * amplitude,
                "{name} {solver:?} {mode:?} wave {error:e}"
            );
        }
    }
}

/// Diode half-wave rectifier: series R, diode with junction + diffusion
/// charge, shunt C.
fn rectifier() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc_sine(vin, GND, 0.0, 0.6, F0, 0.0, 0.0, 0.0);
    net.add_resistor(vin, out, 1.0e3);
    net.add_capacitor(out, GND, 47e-12);
    net.add_diode_with_cap(out, GND, 1e-14, 2.0 * VT, 2e-12, 0.7, 0.35, 0.5, 0.5e-9)
        .expect("diode");
    (net, out.0 as usize - 1)
}

/// Varactor tank: series R into an inductor parallel to a voltage-dependent
/// junction capacitor (the depletion charge is the only nonlinearity), tuned
/// near the second harmonic so the capacitance modulation shows in the
/// output spectrum.
fn varactor_tank() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc_sine(vin, GND, 1.5, 0.8, F0, 0.0, 0.0, 0.0);
    net.add_resistor(vin, out, 40.0);
    net.add_inductor(out, GND, 10e-6);
    net.add_junction_cap(out, GND, 12e-12, 0.6, 0.4, 0.5)
        .expect("junction cap");
    (net, out.0 as usize - 1)
}

/// CMOS common-source amplifier (smooth NMOS + PMOS current source load).
fn cmos_amplifier() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc(vdd, GND, 5.0);
    net.add_vsrc_sine(vin, GND, 2.0, 0.05, F0, 0.0, 0.0, 0.0);
    net.add_pmos_smooth(vdd, GND, out, 2.0e-3, -0.7, 0.02, 0.05)
        .expect("pmos");
    net.add_mosfet_smooth(out, vin, GND, 4.0e-3, 0.7, 0.02, 0.05)
        .expect("nmos");
    net.add_capacitor(out, GND, 1.5e-12);
    (net, out.0 as usize - 1)
}

#[test]
fn nonlinear_spectra_match_the_transient_periodic_steady_state() {
    // Trapezoidal with 512 steps per period: the integrator error on the
    // first harmonics is O((2 pi / 512)^2), and the truncated harmonics above
    // H fold into the low ones at second order. The measured agreement is
    // ~2e-6; the budget leaves room for the scalar and aarch64 kernels.
    cross_validate(
        "rectifier",
        &rectifier().0,
        rectifier().1,
        F0,
        9,
        60,
        512,
        1e-5,
    );
    cross_validate(
        "varactor",
        &varactor_tank().0,
        varactor_tank().1,
        F0,
        9,
        120,
        1024,
        1e-5,
    );
    cross_validate(
        "cmos",
        &cmos_amplifier().0,
        cmos_amplifier().1,
        F0,
        7,
        80,
        512,
        1e-5,
    );
}

// ----------------------------------------------------------------------
// Parametric RF chain used by the parity / sweep / adjoint checks
// ----------------------------------------------------------------------

/// Sine-driven diode detector AC-coupled to a biased common-source NMOS
/// stage, with every device parameter promoted to a corner parameter.
///
/// Returns the netlist, the output unknown and the parameter names in corner
/// order: `vrf, voff, r, c, is, nvt, cjo, vj, m, tt, beta_n, vth_n, rl, cl`.
fn parametric_chain() -> (NonlinearNetlist, usize, Vec<String>) {
    use zym_core::{ExprId, RegionKind};
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let a = net.node("a");
    let b = net.node("b");
    let out = net.node("out");
    let p = |net: &mut NonlinearNetlist, name: &str| -> ExprId {
        let sym = net.param(name);
        net.arena().intern_sym(RegionKind::Base, sym)
    };
    let vrf = p(&mut net, "vrf");
    let voff = p(&mut net, "voff");
    net.add_vsrc_sine_expr(vin, GND, voff, vrf, F0);
    let r = net.param("r");
    let c = net.param("c");
    net.add_resistor(vin, a, r);
    let is = p(&mut net, "is");
    let nvt = p(&mut net, "nvt");
    let cjo = p(&mut net, "cjo");
    let vj = p(&mut net, "vj");
    let m = p(&mut net, "m");
    let tt = p(&mut net, "tt");
    net.add_diode_with_cap(a, GND, is, nvt, cjo, vj, m, 0.5, tt)
        .expect("diode");
    net.add_capacitor(a, b, c);
    // Gate bias (1.2 V through 1 MΩ) keeps the stage in its gain region.
    let vref = net.node("vref");
    net.add_vsrc(vref, GND, 1.2);
    net.add_resistor(b, vref, 1.0e6);
    let beta_n = p(&mut net, "beta_n");
    let vth_n = p(&mut net, "vth_n");
    net.add_mosfet_smooth(out, b, GND, beta_n, vth_n, 0.02, 0.05)
        .expect("nmos");
    let rl = net.param("rl");
    let vdd = net.node("vdd");
    net.add_vsrc(vdd, GND, 5.0);
    net.add_resistor(out, vdd, rl);
    let cl = net.param("cl");
    net.add_capacitor(out, GND, cl);
    (
        net,
        out.0 as usize - 1,
        vec![
            "vrf", "voff", "r", "c", "is", "nvt", "cjo", "vj", "m", "tt", "beta_n", "vth_n", "rl",
            "cl",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
    )
}

const BASE: [f64; 14] = [
    0.3,      // vrf
    0.05,     // voff
    1.0e3,    // r
    470e-12,  // c
    1.0e-14,  // is
    2.0 * VT, // nvt
    2.0e-12,  // cjo
    0.7,      // vj
    0.35,     // m
    0.5e-9,   // tt
    4.0e-3,   // beta_n
    0.7,      // vth_n
    2.0e3,    // rl
    1.0e-12,  // cl
];

/// Hard clipper: series R, steep diode with a large diffusion charge, shunt
/// C, driven by a symbolic-amplitude sine.
fn clipper(nvt: f64, tt: f64) -> (NonlinearNetlist, usize) {
    use zym_core::{ExprId, RegionKind};
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let sym = |net: &mut NonlinearNetlist, name: &str| -> ExprId {
        let sym = net.param(name);
        net.arena().intern_sym(RegionKind::Base, sym)
    };
    let vrf = sym(&mut net, "vrf");
    net.add_vsrc_sine_expr(vin, GND, ExprId::ZERO, vrf, F0);
    net.add_resistor(vin, out, 50.0);
    net.add_diode_with_cap(out, GND, 1.0e-12, nvt, 1.0e-12, 0.7, 0.35, 0.5, tt)
        .expect("diode");
    net.add_capacitor(out, GND, 1.0e-9);
    (net, out.0 as usize - 1)
}

const CLIPPER_AMPS: [f64; 17] = [
    0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 0.75, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0, 17.0, 19.0,
];

/// Largest absolute difference between two row-major spectra.
fn spectrum_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn solvers_and_simd_backends_agree_over_lockstep_corner_counts() {
    let (net, probe) = clipper(2.0 * VT, 0.5e-9);
    let h = 7;
    // Reference: every corner on its own, scalar, direct.
    let reference: Vec<Vec<f64>> = CLIPPER_AMPS
        .iter()
        .map(|&amp| {
            let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, SimdMode::Off);
            let (x, r) = plan.solve_batch(&[amp], 1).expect("reference solve");
            assert_eq!(r.converged, 1);
            x
        })
        .collect();
    let k = 2 * h + 1;
    assert_eq!(reference[0].len(), 3 * k);
    let _ = probe;
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            let plan = plan(&net, F0, h, solver, mode);
            for &count in &[1usize, 3, 4, 7, 8, 9, 17] {
                let (x, r) = plan
                    .solve_batch(&CLIPPER_AMPS[..count], count)
                    .expect("batch solve");
                assert_eq!(r.converged, count, "{solver:?} {mode:?} x{count}: {r:?}");
                assert_eq!(r.blocks, count.div_ceil(plan.lanes()));
                let row = plan.solution_len();
                for lane in 0..count {
                    let gap = spectrum_gap(&x[lane * row..(lane + 1) * row], &reference[lane]);
                    assert!(
                        gap < 1e-10,
                        "{solver:?} {mode:?} x{count}: corner {lane} differs by {gap:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn damped_newton_converges_hard_drives() {
    // The direction-preserving damping walks the junction overdrive down along
    // the exact Newton direction, so every drive `0.5 .. 20 V` converges inside
    // the lockstep budget. C9 needed the cold scalar rescue for 2 V, 3 V and
    // 12 V; the damped lockstep now solves them directly, with no cold restart.
    let (net, probe) = clipper(VT, 0.5e-9);
    let h = 7;
    let amps = &CLIPPER_AMPS[..8];
    let reference: Vec<Vec<f64>> = amps
        .iter()
        .map(|&amp| {
            let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, SimdMode::Off);
            let (x, r) = plan.solve_batch(&[amp], 1).expect("reference solve");
            assert_eq!(r.converged, 1, "{r:?}");
            x
        })
        .collect();
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            let plan = plan(&net, F0, h, solver, mode);
            let (x, r) = plan.solve_batch(amps, amps.len()).expect("batch solve");
            assert_eq!(r.converged, amps.len(), "{solver:?} {mode:?}: {r:?}");
            assert!(
                r.fallback_cases <= 3,
                "{solver:?} {mode:?}: the damped Newton handed too many corners over: {r:?}"
            );
            let row = plan.solution_len();
            for lane in 0..amps.len() {
                let gap = spectrum_gap(&x[lane * row..(lane + 1) * row], &reference[lane]);
                assert!(
                    gap < 1e-10,
                    "{solver:?} {mode:?}: corner {lane} differs by {gap:e}"
                );
            }
            let _ = probe;
        }
    }
}

#[test]
fn batched_continuation_rescues_a_starved_lockstep() {
    // Starving the lockstep budget (`max_iters` below what the drive needs)
    // forces every hard corner into the rescue, which is exactly the path the
    // 1,000-corner clipper used to take for 535 of its corners. On the vector
    // backends that is the batched `W`-wide RF source-stepping walk; on the
    // scalar backend it is the original scalar ladder. Both must land on the
    // same spectrum as the cold reference solve.
    let (net, _probe) = clipper(VT, 0.5e-9);
    let h = 7;
    let amps = &CLIPPER_AMPS[..8];
    let reference: Vec<Vec<f64>> = amps
        .iter()
        .map(|&amp| {
            let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, SimdMode::Off);
            let (x, _) = plan.solve_batch(&[amp], 1).expect("reference solve");
            x
        })
        .collect();
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            let lanes = plan(&net, F0, h, solver, mode).lanes();
            let mut config = HbConfig::new(F0, h)
                .with_linear_solver(solver)
                .with_simd(mode);
            // The batched continuation runs its own stage budget
            // (`STAGE_ITERS`), so three fast-path iterations are enough to
            // starve it; the scalar ladder shares `max_iters`, so it gets a
            // little more room per stage.
            config.max_iters = if lanes > 1 { 3 } else { 8 };
            let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
            let cases = amps.len();
            let (x, r) = plan.solve_batch(amps, cases).expect("batch solve");
            assert_eq!(r.converged, cases, "{solver:?} {mode:?}: {r:?}");
            let row = plan.solution_len();
            for lane in 0..cases {
                let gap = spectrum_gap(&x[lane * row..(lane + 1) * row], &reference[lane]);
                assert!(
                    gap < 1e-10,
                    "{solver:?} {mode:?}: rescued corner {lane} differs by {gap:e}"
                );
                if amps[lane] >= 2.0 {
                    assert!(
                        r.iterations[lane] > config.max_iters,
                        "{solver:?} {mode:?}: corner {lane} converged without the rescue: {r:?}"
                    );
                }
            }
            // A disabled rescue reports the starved corners as failures.
            let mut bare_config = config.clone();
            bare_config.enable_continuation = false;
            let bare = HarmonicBalancePlan::compile(&net, &bare_config).expect("plan");
            let (_, bare) = bare.solve_batch(amps, cases).expect("batch solve");
            assert!(
                bare.failed >= 1 && bare.fallback_cases == 0,
                "{solver:?} {mode:?}: {bare:?}"
            );
        }
    }
}

// ----------------------------------------------------------------------
// 1,000-corner RF clipper: convergence and adjoint parity
// ----------------------------------------------------------------------

/// The bench clipper: series `R`, a diode with the full depletion + diffusion
/// charge, a shunt `C` and a symbolic-amplitude sine with a symbolic offset.
/// All ten device parameters are corner parameters.
fn parametric_clipper() -> (NonlinearNetlist, usize, Vec<String>) {
    use zym_core::{ExprId, RegionKind};
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let sym = |net: &mut NonlinearNetlist, name: &str| -> ExprId {
        let sym = net.param(name);
        net.arena().intern_sym(RegionKind::Base, sym)
    };
    let voff = sym(&mut net, "voff");
    let amp = sym(&mut net, "amp");
    net.add_vsrc_sine_expr(vin, GND, voff, amp, F0);
    let r = net.param("r");
    net.add_resistor(vin, out, r);
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    let tt = net.param("tt");
    net.add_diode_with_cap(out, GND, is, nvt, cjo, vj, m, 0.5, tt)
        .expect("diode");
    let c = net.param("c");
    net.add_capacitor(out, GND, c);
    let names = net.param_names().to_vec();
    (net, out.0 as usize - 1, names)
}

/// `cases` corner rows ramping `Pin = amp = 0.5 .. 8 V` with the bench's
/// saturation-current / transit-time / junction-capacitance wobble.
fn pin_corners(plan: &HarmonicBalancePlan, cases: usize) -> Vec<f64> {
    let names = plan.param_names().to_vec();
    let mut out = Vec::with_capacity(cases * names.len());
    for case in 0..cases {
        let t = case as f64 / cases as f64;
        let wobble = 1.0 + 0.2 * ((case * 37) % 17) as f64 / 17.0 - 0.1;
        for name in &names {
            out.push(match name.as_str() {
                "amp" => 0.5 + 7.5 * t,
                "voff" => -0.1 + 0.2 * t,
                "r" => 50.0,
                "is" => 1.0e-12 * wobble,
                "nvt" => 2.0 * VT,
                "cjo" => 1.0e-12 * wobble,
                "vj" => 0.7,
                "m" => 0.35,
                "tt" => 0.5e-9 * wobble,
                "c" => 1.0e-9,
                other => panic!("unexpected clipper parameter '{other}'"),
            });
        }
    }
    out
}

#[test]
fn thousand_corner_clipper_converges_on_every_backend() {
    let (net, probe, names) = parametric_clipper();
    let h = 15;
    let cases = 1000usize;
    let reference = plan(&net, F0, h, HbLinearSolver::DirectSparse, SimdMode::Off);
    assert_eq!(reference.param_count(), names.len());
    let corners = pin_corners(&reference, cases);
    let pin = names.iter().position(|n| n == "amp").expect("amp");
    let n_params = names.len();
    let row = reference.solution_len();
    // The hardest corner is the top of the `Pin` ramp (0.5 .. 8 V), and an
    // explicit 8 V row is solved on every backend below.
    let hardest = cases - 1;
    assert!(
        (corners[hardest * n_params + pin] - (0.5 + 7.5 * (cases - 1) as f64 / cases as f64)).abs()
            < 1e-12
    );
    let hardest_params = corners[hardest * n_params..(hardest + 1) * n_params].to_vec();
    let mut worst = 0.0f64;
    let mut scalar: Vec<f64> = Vec::new();
    for mode in [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ] {
        if !available(mode) {
            continue;
        }
        let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, mode);
        let (x, r) = plan.solve_batch(&corners, cases).expect("batch solve");
        assert_eq!(r.converged, cases, "{mode:?}: {r:?}");
        assert_eq!(r.failed, 0, "{mode:?}: {r:?}");
        for corner in 0..cases {
            let params = &corners[corner * n_params..(corner + 1) * n_params];
            let residual = plan
                .residual_inf_norm(&x[corner * row..(corner + 1) * row], params)
                .expect("residual");
            assert!(
                residual < 1e-11,
                "{mode:?}: corner {corner} (Pin {:.3} V) residual {residual:e}",
                params[pin]
            );
            worst = worst.max(residual);
        }
        let residual = plan
            .residual_inf_norm(&x[hardest * row..(hardest + 1) * row], &hardest_params)
            .expect("residual");
        assert!(
            residual < 1e-11,
            "{mode:?}: Pin = 8 V residual {residual:e}"
        );
        if scalar.is_empty() {
            scalar = x;
        } else {
            let gap = spectrum_gap(&scalar, &x);
            assert!(gap < 1e-10, "{mode:?}: spectra differ by {gap:e}");
        }
        let _ = probe;
    }
    // The hardest drive on its own, on every backend: `Pin = 8 V` exactly.
    let mut hardest_row = pin_corners(&reference, 1);
    hardest_row[pin] = 8.0;
    let mut reference_spectrum: Vec<f64> = Vec::new();
    for mode in [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ] {
        if !available(mode) {
            continue;
        }
        let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, mode);
        let (x, r) = plan.solve_batch(&hardest_row, 1).expect("Pin = 8 V solve");
        assert_eq!(r.converged, 1, "{mode:?}: {r:?}");
        let residual = plan.residual_inf_norm(&x, &hardest_row).expect("residual");
        assert!(
            residual < 1e-11,
            "{mode:?}: Pin = 8 V residual {residual:e}"
        );
        if reference_spectrum.is_empty() {
            reference_spectrum = x;
        } else {
            let gap = spectrum_gap(&reference_spectrum, &x);
            assert!(gap < 1e-10, "{mode:?}: Pin = 8 V spectra differ by {gap:e}");
        }
    }
    println!("1,000-corner clipper: worst ||R||_inf {worst:e}");
}

/// `dL/dp` of a cotangent on the output fundamental, per corner, against a
/// five-point finite difference of the same functional over the whole batch.
#[test]
fn thousand_corner_clipper_adjoint_matches_finite_differences() {
    let (net, probe, names) = parametric_clipper();
    let h = 15;
    let cases = 1000usize;
    let mut config = HbConfig::new(F0, h)
        .with_linear_solver(HbLinearSolver::DirectSparse)
        .with_simd(SimdMode::Auto);
    // The finite difference needs spectra accurate to well below the stencil's
    // truncation error.
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    config.rel_tol_v = 1e-12;
    let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    let (n_params, k, row) = (plan.param_count(), plan.spectrum_len(), plan.solution_len());
    let corners = pin_corners(&plan, cases);
    let probe_k = probe * k;
    // A smooth functional of the output fundamental: a per-corner cotangent on
    // `(c_1, s_1)`.
    let mut d_loss = vec![0.0f64; cases * k];
    for case in 0..cases {
        d_loss[case * k + 1] = ((case * 7 + 1) % 5) as f64 / 2.0 - 1.0;
        d_loss[case * k + 2] = ((case * 3 + 2) % 7) as f64 / 3.0 - 1.0;
    }
    let mut probes = vec![0.0f64; cases * k];
    let mut grads = vec![0.0f64; cases * n_params];
    let r = plan
        .solve_batch_vjp_into(&corners, &[probe], &d_loss, &mut probes, &mut grads)
        .expect("vjp");
    assert_eq!(r.converged, cases, "{r:?}");

    // A 0.3 % relative step keeps the five-point stencil's truncation well
    // below the adjoint's own noise floor for every parameter, including the
    // tiny `is` / `cjo` factors that enter the exponential.
    let relative = 3.0e-3;
    let mut worst = 0.0f64;
    for q in 0..n_params {
        let delta = |case: usize| -> f64 {
            let value = corners[case * n_params + q];
            if value == 0.0 {
                relative
            } else {
                value.abs() * relative
            }
        };
        // Functional of the four stencil points, per corner.
        let mut points = vec![vec![0.0f64; cases]; 4];
        for (index, scale) in [(-2.0f64, 0usize), (-1.0, 1), (1.0, 2), (2.0, 3)] {
            let _ = scale;
            let mut perturbed = corners.clone();
            for case in 0..cases {
                perturbed[case * n_params + q] += index * delta(case);
            }
            let (x, result) = plan.solve_batch(&perturbed, cases).expect("fd solve");
            assert_eq!(result.converged, cases, "{} {q}: {result:?}", names[q]);
            for case in 0..cases {
                let spectrum = &x[case * row + probe_k..case * row + probe_k + k];
                points[scale][case] = (0..k).map(|j| d_loss[case * k + j] * spectrum[j]).sum();
            }
        }
        for case in 0..cases {
            let (f_m2, f_m1, f_p1, f_p2) = (
                points[0][case],
                points[1][case],
                points[2][case],
                points[3][case],
            );
            // Five-point stencil (`O(h^4)`).
            let fd = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * delta(case));
            let adj = grads[case * n_params + q];
            // Relative to the corner's own gradient scale: the parameters whose
            // sensitivity is a millionth of the largest one are limited by the
            // stencil's noise, not by the adjoint.
            let scale = (0..n_params)
                .map(|p| grads[case * n_params + p].abs())
                .fold(0.0f64, f64::max);
            let error = (adj - fd).abs() / scale.max(1e-300);
            worst = worst.max(error);
            assert!(
                error < 1e-8,
                "corner {case} parameter {}: adjoint {adj:e} vs fd {fd:e} \
                 (relative to the corner gradient scale {scale:e}: {error:e})",
                names[q]
            );
        }
    }
    println!("1,000-corner clipper: worst adjoint vs 5-point FD relative error {worst:e}");
}

// ----------------------------------------------------------------------
// Exact frequency-domain adjoint
// ----------------------------------------------------------------------

/// Relative step of the solution-level finite differences.
const FD_STEP: f64 = 1.0e-2;

/// `d(probe spectrum) / d(param)` by Richardson-extrapolated central
/// differences (`O(h^4)`). A 1 % relative step keeps the difference of the
/// two solves well above the ~1e-16 solver noise even for the parameters with
/// the largest sensitivities. Parameters at zero are perturbed absolutely.
fn fd_sensitivities(plan: &HarmonicBalancePlan, base: &[f64], probe: usize) -> Vec<Vec<f64>> {
    let (n_params, k) = (plan.param_count(), plan.spectrum_len());
    let step = FD_STEP;
    // `(spectrum, perturbation)` for `p + delta`.
    let at = |q: usize, sign: f64, relative: f64| -> (Vec<f64>, f64) {
        let value = base[q];
        let delta = if value == 0.0 {
            sign * step
        } else {
            value * (sign * relative).exp_m1()
        };
        let mut corner = base.to_vec();
        corner[q] = value + delta;
        (plan.solve_single(&corner).expect("fd solve"), delta)
    };
    let mut out = vec![vec![0.0; k]; n_params];
    for q in 0..n_params {
        let (coarse_p, cp) = at(q, 1.0, step);
        let (coarse_m, cm) = at(q, -1.0, step);
        let (fine_p, fp) = at(q, 1.0, step / 2.0);
        let (fine_m, fm) = at(q, -1.0, step / 2.0);
        for j in 0..k {
            let coarse = (coarse_p[probe * k + j] - coarse_m[probe * k + j]) / (cp - cm);
            let fine = (fine_p[probe * k + j] - fine_m[probe * k + j]) / (fp - fm);
            out[q][j] = (4.0 * fine - coarse) / 3.0;
        }
    }
    out
}

#[test]
fn adjoint_sensitivities_match_finite_differences() {
    let (net, probe, names) = parametric_chain();
    let mut config = HbConfig::new(F0, 9)
        .with_linear_solver(HbLinearSolver::DirectSparse)
        .with_simd(SimdMode::Off);
    // Tight tolerances make the solved spectra accurate to ~1e-14, which is
    // what the Richardson-extrapolated finite differences need.
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    config.rel_tol_v = 1e-12;
    let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    assert_eq!(plan.param_names(), names.as_slice());
    let (n_params, k) = (plan.param_count(), plan.spectrum_len());
    assert_eq!(n_params, BASE.len());
    let mut probes = vec![0.0; k];
    let mut sens = vec![0.0; k * n_params];
    let r = plan
        .solve_batch_sensitivities_into(&BASE, &[probe], &mut probes, &mut sens)
        .expect("sensitivities");
    assert_eq!(r.converged, 1, "{r:?}");
    let (x, _) = plan.solve_batch(&BASE, 1).expect("solve");
    assert!(spectrum_gap(&probes, &x[probe * k..(probe + 1) * k]) < 1e-14);
    let truth = fd_sensitivities(&plan, &BASE, probe);
    let (mut worst, mut bounded) = (0.0f64, 0usize);
    for q in 0..n_params {
        let scale = truth[q].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        assert!(scale > 1e-6, "parameter {} has no sensitivity", names[q]);
        for j in 0..k {
            let adj = sens[j * n_params + q];
            let error = (adj - truth[q][j]).abs() / scale;
            // Roundoff floor of the difference of two solves: ~1e-16 of the
            // spectrum over the induced change `scale * p * step` (the
            // Richardson extrapolation amplifies it about tenfold).
            let floor = 1e-14 / (scale * BASE[q].abs() * FD_STEP);
            if floor > 1e-6 {
                bounded += 1;
            } else {
                worst = worst.max(error);
            }
            assert!(
                error < 1e-5 + floor,
                "{} harmonic coefficient {j}: adjoint {adj:e}, fd {:e}, rel {error:e} \
                 (floor {floor:e})",
                names[q],
                truth[q][j]
            );
        }
    }
    println!(
        "adjoint vs finite differences: worst relative error {worst:e} \
         ({bounded} entries roundoff-bound)"
    );
    // The VJP is the same Jacobian contracted with a cotangent.
    let weights: Vec<f64> = (0..k)
        .map(|j| ((j * 7 + 3) % 11) as f64 / 3.0 - 1.5)
        .collect();
    let mut vjp_probes = vec![0.0; k];
    let mut grads = vec![0.0; n_params];
    let r = plan
        .solve_batch_vjp_into(&BASE, &[probe], &weights, &mut vjp_probes, &mut grads)
        .expect("vjp");
    assert_eq!(r.converged, 1, "{r:?}");
    for q in 0..n_params {
        let want: f64 = weights
            .iter()
            .enumerate()
            .map(|(j, &w)| w * sens[j * n_params + q])
            .sum();
        let error =
            (grads[q] - want).abs() / truth[q].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        assert!(error < 1e-9, "{}: vjp {} want {want}", names[q], grads[q]);
    }
    // Gmres reaches the same gradient through transpose GMRES.
    let mut config = HbConfig::new(F0, 9)
        .with_linear_solver(HbLinearSolver::Gmres)
        .with_simd(SimdMode::Off);
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    config.rel_tol_v = 1e-12;
    config.gmres_tol = 1e-12;
    let plan_gmres = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    let mut grads_gmres = vec![0.0; n_params];
    let mut probes_gmres = vec![0.0; k];
    let r = plan_gmres
        .solve_batch_vjp_into(
            &BASE,
            &[probe],
            &weights,
            &mut probes_gmres,
            &mut grads_gmres,
        )
        .expect("vjp");
    assert_eq!(r.converged, 1, "{r:?}");
    let top = grads.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let gap = grads
        .iter()
        .zip(grads_gmres.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        gap < 1e-8 * top,
        "transpose GMRES gradient differs by {gap:e} (top {top:e})"
    );
}

/// Varactor-tuned parallel tank: the one adjoint circuit whose parameter list
/// contains an **inductor** (plus `L`, `C`, `R`, the varactor's `Is`, `nVt`,
/// `Cjo`, `Vj`, `M` and the bias / drive).
fn varactor_rf_tank() -> (NonlinearNetlist, usize, Vec<String>) {
    use zym_core::{ExprId, RegionKind};
    let mut net = NonlinearNetlist::new();
    let tank = net.node("tank");
    let bias = net.node("vbias");
    let p_bias = net.param("vbias");
    let p_iamp = net.param("iamp");
    net.add_vsrc(bias, GND, p_bias);
    let i_amp = net.arena().intern_sym(RegionKind::Base, p_iamp);
    // 10 MHz: `L = 100 uH` and ~25 pF resonate; `R_p = 6.28 kOhm` is Q = 10.
    net.add_isrc_sine_expr(GND, tank, ExprId::ZERO, i_amp, 1.0e7);
    let l = net.param("l");
    let rp = net.param("rp");
    let cf = net.param("cf");
    net.add_inductor(tank, GND, l);
    net.add_resistor(tank, GND, rp);
    net.add_capacitor(tank, GND, cf);
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    net.add_diode_with_cap(tank, bias, is, nvt, cjo, vj, m, 0.5, 0.0)
        .expect("varactor");
    (
        net,
        tank.0 as usize - 1,
        [
            "vbias", "iamp", "l", "rp", "cf", "is", "nvt", "cjo", "vj", "m",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
    )
}

const TANK_BASE: [f64; 10] = [
    5.0,      // vbias
    1.0e-3,   // iamp
    100.0e-6, // l
    6.28e3,   // rp
    20.0e-12, // cf
    1.0e-15,  // is
    2.0 * VT, // nvt
    51.0e-12, // cjo
    0.7,      // vj
    0.45,     // m
];

#[test]
fn tank_adjoint_matches_finite_differences_including_the_inductor() {
    let (net, probe, names) = varactor_rf_tank();
    let mut config = HbConfig::new(1.0e7, 9)
        .with_linear_solver(HbLinearSolver::DirectSparse)
        .with_simd(SimdMode::Off);
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    config.rel_tol_v = 1e-12;
    let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    assert_eq!(plan.param_names(), names.as_slice());
    let (n_params, k) = (plan.param_count(), plan.spectrum_len());
    assert_eq!(n_params, TANK_BASE.len());

    // Adjoint of |V1| with respect to every parameter.
    let x = plan.solve_single(&TANK_BASE).expect("solve");
    let (magnitude, _) = plan.harmonic_mag_phase(&x, probe, 1);
    assert!(magnitude > 0.1, "tank does not ring: |V1| = {magnitude}");
    let mut cotangent = vec![0.0; k];
    cotangent[1] = x[probe * k + 1] / magnitude;
    cotangent[2] = x[probe * k + 2] / magnitude;
    let mut probes = vec![0.0; k];
    let mut grads = vec![0.0; n_params];
    let result = plan
        .solve_batch_vjp_into(&TANK_BASE, &[probe], &cotangent, &mut probes, &mut grads)
        .expect("vjp");
    assert_eq!(result.failed, 0, "{result:?}");
    assert!((spectrum_gap(&probes, &x[probe * k..(probe + 1) * k])).abs() < 1e-14);

    // Richardson-extrapolated central differences of the same functional.
    let at = |q: usize, sign: f64, relative: f64| -> (f64, f64) {
        let value = TANK_BASE[q];
        let delta = if value == 0.0 {
            sign * relative
        } else {
            value * (sign * relative).exp_m1()
        };
        let mut corner = TANK_BASE;
        corner[q] = value + delta;
        let spectrum = plan.solve_single(&corner).expect("fd solve");
        (plan.harmonic_mag_phase(&spectrum, probe, 1).0, delta)
    };
    let step = 1.0e-3;
    let mut worst = 0.0f64;
    let mut measured = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    for q in 0..n_params {
        let (cp, cp_d) = at(q, 1.0, step);
        let (cm, cm_d) = at(q, -1.0, step);
        let (fp, fp_d) = at(q, 1.0, step / 2.0);
        let (fm, fm_d) = at(q, -1.0, step / 2.0);
        let coarse = (cp - cm) / (cp_d - cm_d);
        let fine = (fp - fm) / (fp_d - fm_d);
        let truth = (4.0 * fine - coarse) / 3.0;
        // A reverse-biased varactor's `Is` shifts |V1| by ~1e-15 V, below the
        // solve noise; the sensitivity list is otherwise fully covered.
        if truth.abs() < 1e-8 * magnitude {
            skipped.push(names[q].clone());
            continue;
        }
        measured += 1;
        let error = (grads[q] - truth).abs() / truth.abs();
        worst = worst.max(error);
        assert!(
            error < 1e-4,
            "d|V1|/d({}): adjoint {:e} vs fd {truth:e} (rel {error:e})",
            names[q],
            grads[q]
        );
    }
    // `L`, the varactor's `Cjo` / `Vj` / `M`, the bias and the drive all have
    // measurable sensitivities.
    assert!(
        measured >= 8,
        "only {measured} parameters measured: {skipped:?}"
    );
    assert!(!skipped.contains(&"l".to_string()), "inductor unmeasured");
    println!(
        "tank adjoint vs finite differences: worst relative error {worst:e}          ({measured} parameters; skipped {skipped:?})"
    );
}

fn chain_corners(amplitudes: &[f64]) -> Vec<f64> {
    amplitudes
        .iter()
        .flat_map(|&amp| {
            let mut row = BASE.to_vec();
            row[0] = amp;
            row
        })
        .collect()
}

#[test]
fn adjoint_batches_are_lane_invariant_and_simd_consistent() {
    let (net, probe, _) = parametric_chain();
    let amplitudes = [0.2f64, 0.3, 0.45, 0.6, 0.8];
    let corners = chain_corners(&amplitudes);
    let n_corners = amplitudes.len();
    let n_params = BASE.len();
    let scalar = plan(&net, F0, 5, HbLinearSolver::DirectSparse, SimdMode::Off);
    let k = scalar.spectrum_len();
    // Reference: sensitivities of every corner solved on its own.
    let reference: Vec<Vec<f64>> = (0..n_corners)
        .map(|lane| {
            let mut probes = vec![0.0; k];
            let mut sens = vec![0.0; k * n_params];
            let r = scalar
                .solve_batch_sensitivities_into(
                    &corners[lane * n_params..(lane + 1) * n_params],
                    &[probe],
                    &mut probes,
                    &mut sens,
                )
                .expect("reference sensitivities");
            assert_eq!(r.converged, 1, "{r:?}");
            sens
        })
        .collect();
    // One cotangent per corner.
    let d_loss: Vec<f64> = (0..n_corners * k)
        .map(|i| ((i * 5 + 1) % 7) as f64 / 2.0 - 1.5)
        .collect();
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            let mut config = HbConfig::new(F0, 5)
                .with_linear_solver(solver)
                .with_simd(mode);
            // Transpose GMRES must resolve the adjoint system itself, not
            // only to the forward forcing tolerance.
            config.gmres_tol = 1e-13;
            let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
            let (mut probes, mut sens) = (
                vec![0.0; n_corners * k],
                vec![0.0; n_corners * k * n_params],
            );
            let r = plan
                .solve_batch_sensitivities_into(&corners, &[probe], &mut probes, &mut sens)
                .expect("sensitivities");
            assert_eq!(r.converged, n_corners, "{solver:?} {mode:?}: {r:?}");
            assert_eq!(r.blocks, n_corners.div_ceil(plan.lanes()));
            let (mut vjp_probes, mut grads) =
                (vec![0.0; n_corners * k], vec![0.0; n_corners * n_params]);
            // The corner count is inferred from the buffers.
            let vjp = plan
                .solve_batch_vjp_into(&corners, &[probe], &d_loss, &mut vjp_probes, &mut grads)
                .expect("vjp");
            assert_eq!(vjp.cases, n_corners);
            assert_eq!(vjp.converged, n_corners, "{solver:?} {mode:?}: {vjp:?}");
            for lane in 0..n_corners {
                let row = &sens[lane * k * n_params..(lane + 1) * k * n_params];
                let scale = reference[lane]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                for (a, b) in row.iter().zip(&reference[lane]) {
                    assert!(
                        (a - b).abs() < 1e-8 * scale,
                        "{solver:?} {mode:?}: corner {lane} sensitivity {} vs {b}",
                        a
                    );
                }
                // VJP = cotangent . Jacobian, from the batch's own Jacobian.
                let want: Vec<f64> = (0..n_params)
                    .map(|q| {
                        (0..k)
                            .map(|j| d_loss[lane * k + j] * row[j * n_params + q])
                            .sum()
                    })
                    .collect();
                let got = &grads[lane * n_params..(lane + 1) * n_params];
                for (a, b) in got.iter().zip(&want) {
                    assert!(
                        (a - b).abs() < 1e-9 * scale,
                        "{solver:?} {mode:?}: corner {lane} vjp {a} vs {b}"
                    );
                }
            }
        }
    }
}

// ----------------------------------------------------------------------
// Warm-started RF sweep
// ----------------------------------------------------------------------

#[test]
fn sweep_matches_the_batch_solve_and_saves_newton_iterations() {
    let (net, probe, names) = parametric_chain();
    let index = names.iter().position(|name| name == "vrf").expect("vrf");
    let sweep_values: Vec<f64> = (0..40).map(|i| 0.05 + 0.03 * i as f64).collect();
    // Tight tolerances: a warm-started Newton stops at the same spectrum as a
    // cold one to ~1e-13.
    let mut config = HbConfig::new(F0, 7).with_linear_solver(HbLinearSolver::DirectSparse);
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    let reference = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    let mut corners = Vec::new();
    for &value in &sweep_values {
        let mut row = BASE.to_vec();
        row[index] = value;
        corners.extend_from_slice(&row);
    }
    let (batch, batch_result) = reference
        .solve_batch(&corners, sweep_values.len())
        .expect("batch");
    assert_eq!(
        batch_result.converged,
        sweep_values.len(),
        "{batch_result:?}"
    );
    for solver in SOLVERS {
        for mode in MODES {
            if !available(mode) {
                continue;
            }
            config.linear_solver = solver;
            config.simd = mode;
            let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
            let (swept, result) = plan
                .solve_sweep(index, &sweep_values, &BASE)
                .expect("sweep");
            assert_eq!(
                result.converged,
                sweep_values.len(),
                "{solver:?} {mode:?}: {result:?}"
            );
            assert_eq!(result.cases, sweep_values.len());
            assert_eq!(result.converged_mask.len(), sweep_values.len());
            let gap = spectrum_gap(&batch, &swept);
            assert!(gap < 1e-10, "{solver:?} {mode:?}: sweep differs by {gap:e}");
            // The zero-allocation entry point is bit-identical.
            let mut inplace = vec![0.0; swept.len()];
            let reused = plan
                .solve_sweep_into(index, &sweep_values, &BASE, &mut inplace)
                .expect("sweep");
            assert_eq!(reused.converged, sweep_values.len());
            assert_eq!(spectrum_gap(&swept, &inplace), 0.0);
            let _ = probe;
        }
    }
}

/// The adjoint sensitivities satisfy the linearised residual identity
///
/// ```text
/// J(X*) dX/dp + dR/dp = 0
/// ```
///
/// with both terms evaluated by central differences of the exact residual.
///
/// This is the oracle for the tiny-valued parameters (`is`, `tt`): their
/// solution-level differences move the spectrum by less than the ~1e-16 solve
/// noise, whereas the residual itself is evaluated to ~1e-19. The identity is
/// measured in the infinity norm of the whole residual vector, because a
/// single row can be a large cancellation (the detector node at the
/// fundamental balances ~1e-3 A terms to ~1e-19). Both parameters enter `R`
/// linearly, so the spread between two step sizes is pure difference noise and
/// bounds the gap; the other parameters (tiny or strongly curved response in
/// `R`) are covered by the solution-level check above.
#[test]
fn adjoint_sensitivities_satisfy_the_linearised_residual_identity() {
    let (net, _, names) = parametric_chain();
    let mut config = HbConfig::new(F0, 7)
        .with_linear_solver(HbLinearSolver::DirectSparse)
        .with_simd(SimdMode::Off);
    config.abs_tol_i = 1e-14;
    config.abs_tol_v = 1e-13;
    config.rel_tol_v = 1e-12;
    let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    let (n_params, n_hb) = (plan.param_count(), plan.solution_len());
    // The whole spectrum is probed: `S_q` is the full `dX/dp_q`.
    let probes: Vec<usize> = (0..plan.unknowns()).collect();
    assert_eq!(probes.len() * plan.spectrum_len(), n_hb);
    let (x, r) = plan.solve_batch(&BASE, 1).expect("solve");
    assert_eq!(r.converged, 1, "{r:?}");
    let mut probed = vec![0.0; n_hb];
    let mut sens = vec![0.0; n_hb * n_params];
    plan.solve_batch_sensitivities_into(&BASE, &probes, &mut probed, &mut sens)
        .expect("sensitivities");
    assert!(spectrum_gap(&probed, &x) < 1e-14);
    let residual = |spectrum: &[f64], params: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n_hb];
        plan.residual_into(spectrum, params, &mut out)
            .expect("residual");
        out
    };
    let x_max = x.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let mut worst = 0.0f64;
    for (q, &value) in BASE
        .iter()
        .enumerate()
        .filter(|(q, _)| matches!(names[*q].as_str(), "is" | "tt"))
    {
        let s_q: Vec<f64> = (0..n_hb).map(|c| sens[c * n_params + q]).collect();
        let s_max = s_q.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        assert!(s_max > 0.0, "{} has no sensitivity", names[q]);
        // `J S_q`: move the whole spectrum along the sensitivity direction.
        let dx = 1e-6 * (1.0 + x_max) / s_max;
        let shifted = |sign: f64| -> Vec<f64> {
            let spectrum: Vec<f64> = x
                .iter()
                .zip(&s_q)
                .map(|(&v, &s)| v + sign * dx * s)
                .collect();
            residual(&spectrum, &BASE)
        };
        let (plus, minus) = (shifted(1.0), shifted(-1.0));
        // `dR/dp` at the fixed spectrum for three relative steps; the two
        // finest are Richardson-extrapolated (`O(h^4)`). The 1 % finest step
        // keeps every row of the difference above the ~1e-19 residual noise.
        let at = |relative: f64| -> Vec<f64> {
            let mut corner = BASE.to_vec();
            corner[q] = value * (1.0 + relative);
            residual(&x, &corner)
        };
        let steps = [4.0e-2, 2.0e-2, 1.0e-2];
        let mut derivatives: Vec<Vec<f64>> = Vec::with_capacity(3);
        for &h in &steps {
            let (a, b) = (at(h), at(-h));
            derivatives.push(
                (0..n_hb)
                    .map(|i| (a[i] - b[i]) / (2.0 * h * value))
                    .collect(),
            );
        }
        let (mut gap, mut scale, mut noise) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n_hb {
            let j_s = (plus[i] - minus[i]) / (2.0 * dx);
            let r_p = (4.0 * derivatives[2][i] - derivatives[1][i]) / 3.0;
            gap = gap.max((j_s + r_p).abs());
            scale = scale.max(j_s.abs()).max(r_p.abs());
            noise = noise.max((derivatives[0][i] - derivatives[1][i]).abs());
        }
        let relative = gap / scale;
        worst = worst.max(relative);
        assert!(
            gap < 1e-7 * scale + 10.0 * noise,
            "{}: |J S + dR/dp| = {gap:e} (scale {scale:e}, noise {noise:e})",
            names[q]
        );
    }
    println!("linearised residual identity (is, tt): worst relative gap {worst:e}");
}

// ----------------------------------------------------------------------
// RF metrics, waveform reconstruction, shape errors, failure reporting
// ----------------------------------------------------------------------

#[test]
fn rf_metrics_and_waveform_reconstruction_are_consistent() {
    let (net, probe) = clipper(2.0 * VT, 0.5e-9);
    let (h, m) = (9usize, 64usize);
    let plan = plan(&net, F0, h, HbLinearSolver::DirectSparse, SimdMode::Off);
    assert_eq!(plan.spectrum_len(), 2 * h + 1);
    assert_eq!(plan.num_samples(), m);
    assert_eq!(plan.num_harmonics(), h);
    assert_eq!(plan.fundamental(), F0);
    assert_eq!(plan.solution_len(), plan.unknowns() * plan.spectrum_len());
    assert_eq!(plan.values_per_corner(), plan.solution_len());
    assert!((plan.time_step() - 1.0 / (m as f64 * F0)).abs() < 1e-30);
    let (x, _) = plan.solve_batch(&[2.0], 1).expect("solve");
    let k = plan.spectrum_len();
    let row = &x[probe * k..(probe + 1) * k];
    // Magnitude / phase against the packed coefficients.
    let (mag_0, phase_0) = plan.harmonic_mag_phase(&x, probe, 0);
    assert_eq!(mag_0, row[0].abs());
    assert_eq!(phase_0, 0.0);
    for harmonic in 1..=h {
        let (c, s) = (row[2 * harmonic - 1], row[2 * harmonic]);
        let (mag, phase) = plan.harmonic_mag_phase(&x, probe, harmonic);
        assert!((mag - c.hypot(s)).abs() < 1e-15 * mag);
        assert!((phase - (-s).atan2(c)).abs() < 1e-15);
        let (free_mag, free_phase) = zym_circuit::harmonic_mag_phase(&x, k, probe, harmonic);
        assert_eq!(free_mag, mag);
        assert_eq!(free_phase, phase);
    }
    // dBm across 50 ohm.
    let (mag_1, _) = plan.harmonic_mag_phase(&x, probe, 1);
    let dbm = 10.0 * (mag_1 * mag_1 / 100.0 / 1e-3).log10();
    assert!((plan.harmonic_dbm(&x, probe, 1, 50.0) - dbm).abs() < 1e-12);
    assert!((zym_circuit::harmonic_dbm(&x, k, probe, 1, 50.0) - dbm).abs() < 1e-12);
    // THD against the harmonic magnitudes.
    let power: f64 = (2..=h)
        .map(|harmonic| plan.harmonic_mag_phase(&x, probe, harmonic).0.powi(2))
        .sum();
    assert!((plan.thd(&x, probe) - power.sqrt() / mag_1).abs() < 1e-15);
    assert_eq!(plan.thd(&x, probe), zym_circuit::thd(&x, k, probe));
    assert!(plan.thd(&x, probe) > 0.01, "a clipper must distort");
    // Waveform reconstruction on the sample grid.
    let mut times = vec![0.0; m];
    plan.sample_times_into(&mut times);
    let mut wave = vec![0.0; m];
    plan.reconstruct_waveform_into(&x, probe, &mut wave);
    for n in 0..m {
        let want: f64 = (1..=h)
            .map(|harmonic| {
                let angle = TAU * harmonic as f64 * n as f64 / m as f64;
                row[2 * harmonic - 1] * angle.cos() + row[2 * harmonic] * angle.sin()
            })
            .sum::<f64>()
            + row[0];
        assert!((wave[n] - want).abs() < 1e-14, "sample {n}");
        assert!(
            (times[n] - n as f64 / (m as f64 * F0)).abs() <= 1e-15 * times[n],
            "sample {n}: {} vs {}",
            times[n],
            n as f64 / (m as f64 * F0)
        );
    }
}

#[test]
fn shape_errors_are_reported_instead_of_panicking() {
    let (net, probe, names) = parametric_chain();
    let direct = plan(&net, F0, 5, HbLinearSolver::DirectSparse, SimdMode::Off);
    let (n_params, row) = (direct.param_count(), direct.solution_len());
    let k = direct.spectrum_len();
    // Corner buffer not a whole number of rows.
    assert!(direct.solve_batch(&BASE[..n_params - 1], 1).is_err());
    assert!(direct.solve_batch(&BASE, 2).is_err());
    // Too short output / status buffers.
    let mut short = vec![0.0; row - 1];
    assert!(direct.solve_batch_into(&BASE, 1, &mut short).is_err());
    let mut out = vec![0.0; row];
    let (mut iterations, mut residuals, mut converged) =
        (vec![0usize; 1], vec![0.0; 1], vec![false; 0]);
    assert!(direct
        .solve_batch_into_with_status(
            &BASE,
            1,
            &mut out,
            &mut iterations,
            &mut residuals,
            &mut converged,
        )
        .is_err());
    // Probe outside the MNA unknowns.
    let (mut probes, mut grads) = (vec![0.0; k], vec![0.0; n_params]);
    let d_loss = vec![0.0; k];
    assert!(direct
        .solve_batch_vjp_into(
            &BASE,
            &[direct.unknowns()],
            &d_loss,
            &mut probes,
            &mut grads
        )
        .is_err());
    // Cotangent / gradient buffers too short.
    assert!(direct
        .solve_batch_vjp_into(&BASE, &[probe], &d_loss[..3], &mut probes, &mut grads)
        .is_err());
    assert!(direct
        .solve_batch_vjp_into(&BASE, &[probe], &d_loss, &mut probes, &mut grads[..2])
        .is_err());
    let mut sens = vec![0.0; k * n_params - 1];
    assert!(direct
        .solve_batch_sensitivities_into(&BASE, &[probe], &mut probes, &mut sens)
        .is_err());
    // Sweep parameter out of range / wrong base length.
    let mut swept = vec![0.0; row];
    assert!(direct
        .solve_sweep_into(n_params, &[0.1, 0.2], &BASE, &mut swept)
        .is_err());
    assert!(direct
        .solve_sweep_into(0, &[0.1, 0.2], &BASE[..n_params - 1], &mut swept)
        .is_err());
    assert!(direct
        .solve_sweep_into(0, &[0.1, 0.2], &BASE, &mut swept)
        .is_err());
    // Single-corner parameter mismatch.
    assert!(direct.solve_single(&BASE[..n_params - 1]).is_err());
    // Invalid configurations.
    let bad = [
        HbConfig::new(0.0, 5),
        HbConfig::new(-1.0, 5),
        HbConfig::new(F0, 0),
        HbConfig {
            max_iters: 0,
            ..HbConfig::new(F0, 5)
        },
        HbConfig {
            gmres_tol: 0.0,
            ..HbConfig::new(F0, 5)
        },
        HbConfig {
            gmin: -1.0,
            ..HbConfig::new(F0, 5)
        },
        HbConfig {
            n_samples: Some(100),
            ..HbConfig::new(F0, 5)
        },
    ];
    for config in &bad {
        assert!(
            HarmonicBalancePlan::compile(&net, config).is_err(),
            "{config:?}"
        );
    }
    // Netlist helpers and accessors.
    assert_eq!(direct.param_names(), names.as_slice());
    assert_eq!(direct.param_name(0), Some("vrf"));
    assert!(direct.param_symbol(0).is_some());
    assert_eq!(direct.param_symbols().len(), n_params);
    assert_eq!(direct.config().harmonics, 5);
    assert_eq!(direct.linear_solver(), HbLinearSolver::DirectSparse);
    assert!(!direct.is_matrix_free());
    assert!(direct.sparse_plan().is_some());
    assert!(direct.preconditioner_plan().is_none());
    assert!(direct.slots() > 0);
    // The fused programme is split at the charge boundary, so the two halves'
    // outputs sum to the dense row count.
    assert_eq!(
        direct.program().n_outputs() + direct.charge_program().n_outputs(),
        direct.output_count()
    );
    assert!(direct.device_count() >= 1);
    assert_eq!(direct.waveform_count(), 1);
    assert!(direct.nonlinear_block_count() >= 1);
    assert!(direct.nonlinear_unknowns() >= 1);
    let gmres = plan(&net, F0, 5, HbLinearSolver::Gmres, SimdMode::Off);
    assert!(gmres.is_matrix_free());
    assert!(gmres.sparse_plan().is_none());
    assert!(gmres.preconditioner_plan().is_some());
    let helper = net.compile_hb_plan(F0, 5).expect("compile_hb_plan");
    assert_eq!(helper.unknowns(), direct.unknowns());
    assert_eq!(helper.fundamental(), F0);
    assert_eq!(helper.num_harmonics(), 5);
    assert!(helper.lanes() >= 1);
    assert!(net
        .compile_hb_plan_with_config(&HbConfig::new(F0, 3))
        .is_ok());
}

#[test]
fn a_failed_corner_is_reported_not_hidden() {
    // Six iterations and no rescue: the small drive converges, the hard one
    // cannot.
    let (net, probe) = clipper(VT, 0.5e-9);
    let mut config = HbConfig::new(F0, 7)
        .with_linear_solver(HbLinearSolver::DirectSparse)
        .with_simd(SimdMode::Off);
    config.max_iters = 6;
    config.enable_continuation = false;
    let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
    let amps = [0.5f64, 20.0];
    let (x, r) = plan.solve_batch(&amps, 2).expect("solve");
    assert_eq!(r.cases, 2);
    assert_eq!(r.converged, 1);
    assert_eq!(r.failed, 1);
    assert!(!r.all_converged());
    assert_eq!(r.converged_mask, vec![true, false]);
    assert_eq!(r.fallback_cases, 0);
    assert!(r.residuals[1] > 1.0, "{r:?}");
    assert!(x[..plan.solution_len()].iter().all(|v| v.is_finite()));
    // The adjoint refuses to differentiate the failed corner.
    let k = plan.spectrum_len();
    let (mut probes, mut grads) = (vec![0.0; 2 * k], vec![0.0; 2]);
    let mut d_loss = vec![0.0; 2 * k];
    d_loss[2] = 1.0;
    d_loss[k + 2] = 1.0;
    let adjoint = plan
        .solve_batch_vjp_into(&amps, &[probe], &d_loss, &mut probes, &mut grads)
        .expect("vjp");
    assert_eq!(adjoint.failed, 1, "{adjoint:?}");
    assert!(probes[k..].iter().all(|v| v.is_nan()));
    assert!(grads[1].is_nan());
    assert!(grads[0].is_finite());
}

// ----------------------------------------------------------------------
// SPICE `.hb` decks
// ----------------------------------------------------------------------

/// `k*T/q` at the SPICE parser default temperature (300.15 K).
const SPICE_VT: f64 = 0.025_864_917_007_157_463;

/// Expected `nharm` of the suffix cases in `spice_hb_directive_errors_carry_their_line`.
fn parsed_final_harmonics(text: &str) -> usize {
    text.split_whitespace().nth(2).unwrap().parse().unwrap()
}

const HB_DECK: &str = "\
* D1N4148 clipper at 1 MHz with a live sine amplitude / offset
.param amp=2 voff=0.05 cjo=4p tt=5n
Vin in 0 SIN({voff} {amp} 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO={cjo} VJ=0.7 M=0.333 TT={tt})
.hb 1meg 7
.end
";

/// The same clipper with every field static: the host-evaluated `SINE`.
const HB_DECK_STATIC: &str = "\
* D1N4148 clipper at 1 MHz, every field static
Vin in 0 SIN(0.05 2 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO=4p VJ=0.7 M=0.333 TT=5n)
.hb 1meg 7
.end
";

fn hb_deck() -> zym_circuit::spice::SpiceCircuit {
    let cfg = SpiceParseConfig {
        symbolic_params: vec!["amp".into(), "voff".into(), "cjo".into(), "tt".into()],
        ..Default::default()
    };
    parse_spice(HB_DECK, &cfg).expect("parse hb deck")
}

/// Hand-built counterpart of `HB_DECK`.
fn hb_deck_manual() -> (NonlinearNetlist, usize) {
    use zym_core::{ExprId, RegionKind};
    let mut net = NonlinearNetlist::new();
    let input = net.node("in");
    let out = net.node("out");
    let p = |net: &mut NonlinearNetlist, name: &str| -> ExprId {
        let sym = net.param(name);
        net.arena().intern_sym(RegionKind::Base, sym)
    };
    let voff = p(&mut net, "voff");
    let amp = p(&mut net, "amp");
    net.add_vsrc_sine_expr(input, GND, voff, amp, F0);
    net.add_resistor(input, out, 100.0);
    let cjo = p(&mut net, "cjo");
    let tt = p(&mut net, "tt");
    net.add_diode_with_cap(
        out,
        GND,
        2.52e-9,
        1.752 * SPICE_VT,
        cjo,
        0.7,
        0.333,
        0.5,
        tt,
    )
    .expect("diode with cap");
    (net, out.0 as usize - 1)
}

fn deck_param(plan: &HarmonicBalancePlan, name: &str) -> usize {
    (0..plan.param_count())
        .find(|&i| plan.param_name(i) == Some(name))
        .unwrap_or_else(|| panic!("plan has no parameter '{name}'"))
}

/// Corner for a deck plan with every parameter at its `.param` default
/// except `amp`, which is set to `amplitude`.
fn deck_corner(plan: &HarmonicBalancePlan, amplitude: f64) -> Vec<f64> {
    let defaults = [
        ("amp", amplitude),
        ("voff", 0.05),
        ("cjo", 4.0e-12),
        ("tt", 5.0e-9),
    ];
    (0..plan.param_count())
        .map(|i| {
            let name = plan.param_name(i).expect("param name");
            defaults
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("unexpected parameter '{name}'"))
        })
        .collect()
}

#[test]
fn spice_hb_deck_matches_the_hand_built_netlist() {
    let circuit = hb_deck();
    assert_eq!(
        circuit.analyses,
        vec![SpiceAnalysis::Hb {
            f0: 1.0e6,
            harmonics: 7
        }]
    );
    assert_eq!(circuit.param_default("amp"), Some(2.0));
    assert!(circuit.param_default("missing").is_none());
    // A live amplitude lowers to one compiled expression, not a frozen SINE.
    assert!(matches!(
        circuit.netlist.waveforms()[0].1,
        Waveform::Expr { .. }
    ));
    assert_eq!(circuit.netlist.charge_count(), 1);

    let (manual_net, manual_probe) = hb_deck_manual();
    let out = circuit.node_id("out").expect("out");
    let probe = circuit.netlist.net().node_unknown(out).expect("unknown") as usize;
    assert_eq!(probe, manual_probe);
    for solver in SOLVERS {
        let config = HbConfig::new(1.0e6, 7).with_linear_solver(solver);
        let deck = circuit
            .netlist
            .compile_hb_plan_with_config(&config)
            .expect("deck plan");
        let manual = plan(&manual_net, F0, 7, solver, SimdMode::Off);
        assert_eq!(deck.solution_len(), manual.solution_len());
        assert_eq!(deck.num_harmonics(), 7);
        assert!((deck.fundamental() - F0).abs() < 1e-3);
        let (x_deck, r_deck) = deck
            .solve_batch(&deck_corner(&deck, 2.0), 1)
            .expect("deck solve");
        let (x_manual, r_manual) = manual
            .solve_batch(&deck_corner(&manual, 2.0), 1)
            .expect("manual solve");
        assert!(r_deck.all_converged(), "{r_deck:?}");
        assert!(r_manual.all_converged(), "{r_manual:?}");
        let gap = spectrum_gap(
            &x_deck[..deck.solution_len()],
            &x_manual[..manual.solution_len()],
        );
        let top = x_manual[..manual.solution_len()]
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(gap < 1e-11 * top.max(1.0), "{solver:?}: gap {gap:e}");
    }
}

#[test]
fn spice_hb_vjp_flows_through_the_live_sine() {
    let circuit = hb_deck();
    let out = circuit.node_id("out").expect("out");
    let probe = circuit.netlist.net().node_unknown(out).expect("unknown") as usize;
    let (manual_net, _) = hb_deck_manual();
    let deck = circuit
        .netlist
        .compile_hb_plan_with_config(
            &HbConfig::new(1.0e6, 7).with_linear_solver(HbLinearSolver::DirectSparse),
        )
        .expect("deck plan");
    let manual = plan(
        &manual_net,
        F0,
        7,
        HbLinearSolver::DirectSparse,
        SimdMode::Off,
    );
    let (k, n) = (deck.spectrum_len(), deck.param_count());
    assert_eq!(n, manual.param_count());
    let amplitudes = [0.5f64, 2.0, 5.0];
    let corners: Vec<f64> = amplitudes
        .iter()
        .flat_map(|&a| deck_corner(&deck, a))
        .collect();
    // Loss: the second-harmonic cosine coefficient of `out`, once per corner.
    let mut d_loss = vec![0.0; amplitudes.len() * k];
    for (c, _) in amplitudes.iter().enumerate() {
        d_loss[c * k + 3] = 1.0;
    }
    let (mut probes, mut grads) = (
        vec![0.0; amplitudes.len() * k],
        vec![0.0; amplitudes.len() * n],
    );
    let result = deck
        .solve_batch_vjp_into(&corners, &[probe], &d_loss, &mut probes, &mut grads)
        .expect("deck vjp");
    assert!(result.all_converged(), "{result:?}");

    // Same gradient as the hand-built netlist, parameter by parameter.
    let manual_corners: Vec<f64> = amplitudes
        .iter()
        .flat_map(|&a| deck_corner(&manual, a))
        .collect();
    let (mut m_probes, mut m_grads) = (
        vec![0.0; amplitudes.len() * k],
        vec![0.0; amplitudes.len() * n],
    );
    manual
        .solve_batch_vjp_into(
            &manual_corners,
            &[probe],
            &d_loss,
            &mut m_probes,
            &mut m_grads,
        )
        .expect("manual vjp");
    for (c, &a) in amplitudes.iter().enumerate() {
        for i in 0..n {
            let name = manual.param_name(i).expect("param");
            let j = deck_param(&deck, name);
            let reference = m_grads[c * n + i];
            let got = grads[c * n + j];
            assert!(
                (got - reference).abs() <= 1e-8 * reference.abs().max(1e-12),
                "amp={a} d(c2)/d({name}): {got:e} vs {reference:e}"
            );
        }
    }

    // And against Richardson-extrapolated finite differences of the deck.
    let i_amp = deck_param(&deck, "amp");
    for (c, &a) in amplitudes.iter().enumerate() {
        let c2 = |amplitude: f64| -> f64 {
            let x = deck
                .solve_single(&deck_corner(&deck, amplitude))
                .expect("fd solve");
            x[probe * k + 3]
        };
        let (h1, h2) = (a * FD_STEP, a * FD_STEP / 2.0);
        let coarse = (c2(a + h1) - c2(a - h1)) / (2.0 * h1);
        let fine = (c2(a + h2) - c2(a - h2)) / (2.0 * h2);
        let fd = (4.0 * fine - coarse) / 3.0;
        let adjoint = grads[c * n + i_amp];
        assert!(
            (adjoint - fd).abs() <= 1e-6 * fd.abs().max(1e-12),
            "amp={a}: adjoint {adjoint:e} vs fd {fd:e}"
        );
    }
    assert_eq!(result.cases, amplitudes.len());
    assert_eq!(result.failed, 0, "{result:?}");
    let small = deck.thd(
        &deck
            .solve_single(&deck_corner(&deck, 0.05))
            .expect("small drive"),
        probe,
    );
    let large = deck.thd(
        &deck
            .solve_single(&deck_corner(&deck, 2.0))
            .expect("large drive"),
        probe,
    );
    assert!(small < 1e-3, "thd at 50 mV: {small:e}");
    assert!(
        large > 10.0 * small && large > 1.0e-2,
        "thd at 2 V: {large:e}"
    );
}

#[test]
fn spice_static_sine_deck_keeps_the_host_waveform_and_the_same_solution() {
    let circuit = parse_spice(HB_DECK_STATIC, &SpiceParseConfig::default()).expect("parse");
    assert_eq!(
        circuit.analyses,
        vec![SpiceAnalysis::Hb {
            f0: 1.0e6,
            harmonics: 7
        }]
    );
    assert!(matches!(
        circuit.netlist.waveforms()[0].1,
        Waveform::Sine { .. }
    ));
    assert_eq!(circuit.netlist.param_names().len(), 0);
    let live = hb_deck();
    for solver in SOLVERS {
        let config = HbConfig::new(1.0e6, 7).with_linear_solver(solver);
        let static_plan = circuit
            .netlist
            .compile_hb_plan_with_config(&config)
            .expect("static plan");
        assert_eq!(static_plan.param_count(), 0);
        let live_plan = live
            .netlist
            .compile_hb_plan_with_config(&config)
            .expect("live plan");
        let (x_static, r_static) = static_plan.solve_batch(&[], 1).expect("static solve");
        let (x_live, r_live) = live_plan
            .solve_batch(&deck_corner(&live_plan, 2.0), 1)
            .expect("live solve");
        assert!(r_static.all_converged() && r_live.all_converged());
        let gap = spectrum_gap(
            &x_static[..static_plan.solution_len()],
            &x_live[..live_plan.solution_len()],
        );
        assert!(gap < 1e-11, "{solver:?}: gap {gap:e}");
    }
}

#[test]
fn spice_live_sine_holds_its_offset_at_dc() {
    let circuit = hb_deck();
    let dc = zym_circuit::NonlinearDcPlan::compile(&circuit.netlist).expect("dc plan");
    let i_voff = (0..dc.param_count())
        .find(|&i| dc.param_names()[i] == "voff")
        .expect("voff on the dc plan");
    let mut corner = vec![0.0; dc.param_count()];
    corner[i_voff] = 0.05;
    let (x, stats) = dc
        .solve_batch(
            &corner,
            1,
            &zym_circuit::DcSolveConfig::default(),
            SimdMode::Off,
        )
        .expect("dc solve");
    assert!(stats.all_converged(), "{stats:?}");
    let in_unknown = circuit
        .netlist
        .net()
        .node_unknown(circuit.node_id("in").expect("in"))
        .expect("unknown");
    let out_unknown = circuit
        .netlist
        .net()
        .node_unknown(circuit.node_id("out").expect("out"))
        .expect("unknown");
    // `in` is the offset itself; `out` sags by the diode's leakage over R1.
    assert!(
        (x[in_unknown] - 0.05).abs() < 1e-12,
        "in = {}",
        x[in_unknown]
    );
    assert!(
        x[out_unknown] < 0.05 && x[out_unknown] > 0.0499,
        "out = {}",
        x[out_unknown]
    );
}

#[test]
fn spice_hb_directive_errors_carry_their_line() {
    let deck = |analysis: &str| {
        format!("* errors\nVin in 0 SIN(0 1 1meg)\nR1 in 0 1k\n{analysis}\n.end\n")
    };
    let line_of = |text: &str, needle: &str| -> usize {
        match parse_spice(text, &SpiceParseConfig::default()) {
            Err(SpiceError::Syntax { line, message }) => {
                assert!(message.contains(needle), "{message}");
                line
            }
            Err(e) => panic!("expected a syntax error, got {e:?}"),
            Ok(_) => panic!("expected a syntax error, got a parsed deck"),
        }
    };
    assert_eq!(line_of(&deck(".hb"), ".hb needs"), 4);
    assert_eq!(line_of(&deck(".hb 1meg"), ".hb needs"), 4);
    assert_eq!(line_of(&deck(".hb 0 7"), "finite and positive"), 4);
    assert_eq!(line_of(&deck(".hb -1meg 7"), "finite and positive"), 4);
    assert_eq!(line_of(&deck(".hb 1meg seven"), "not an integer"), 4);
    assert_eq!(line_of(&deck(".hb 1meg 0"), "at least 1"), 4);
    assert_eq!(line_of(&deck(".hb 1meg x"), "not an integer"), 4);
    // Tokens after `nharm` (an oversampling hint in some dialects) are ignored.
    let ok = parse_spice(
        &deck(".hb 1e6 7 oversample=4"),
        &SpiceParseConfig::default(),
    )
    .expect("parse");
    assert_eq!(
        ok.analyses,
        vec![SpiceAnalysis::Hb {
            f0: 1.0e6,
            harmonics: 7
        }]
    );
    // Every engineering suffix works, `g` included: `.hb 1g 7` is 1 GHz.
    for (text, f0) in [
        (".hb 1g 7", 1.0e9),
        (".hb 2.5meg 3", 2.5e6),
        (".hb 1k 1", 1.0e3),
    ] {
        let parsed = parse_spice(&deck(text), &SpiceParseConfig::default()).expect("parse");
        assert_eq!(
            parsed.analyses,
            vec![SpiceAnalysis::Hb {
                f0,
                harmonics: parsed_final_harmonics(text),
            }],
            "{text}"
        );
    }
    // A delayed SINE cannot be lowered to a smooth expression.
    let delayed = "\
* delayed live sine\n.param amp=1\nVin in 0 SIN(0 {amp} 1meg 10n)\nR1 in 0 1k\n.hb 1meg 7\n.end\n";
    match parse_spice(
        delayed,
        &SpiceParseConfig {
            symbolic_params: vec!["amp".into()],
            ..Default::default()
        },
    ) {
        Err(SpiceError::UnsupportedElement { line, name }) => {
            assert_eq!(line, 3);
            assert!(name.contains("t_delay"), "{name}");
        }
        Err(e) => panic!("expected an unsupported-element error, got {e:?}"),
        Ok(_) => panic!("expected an unsupported-element error, got a parsed deck"),
    }
}

const GHZ_DECK: &str = "\
* 1 GHz RC low-pass with promoted symbolic parameters
.param amp=2 r=100 c=10p
Vin in 0 SIN(0 {amp} 1g)
R1 in out {r}
C1 out 0 {c}
.hb 1g 7
.end
";

/// `.hb 1g 7` with promoted `.param` symbols drives a closed-form RC whose
/// gradient is known exactly, so the deck-level adjoint is checked against
/// both the analytic transfer function and a finite difference.
#[test]
fn spice_ghz_deck_with_symbolic_params_solves_and_differentiates() {
    let circuit = parse_spice(
        GHZ_DECK,
        &SpiceParseConfig {
            symbolic_params: vec!["amp".into(), "r".into(), "c".into()],
            ..Default::default()
        },
    )
    .expect("parse ghz deck");
    assert_eq!(
        circuit.analyses,
        vec![SpiceAnalysis::Hb {
            f0: 1.0e9,
            harmonics: 7
        }]
    );
    // The plan takes its f0 / nharm straight from the directive.
    let plan = circuit.netlist.compile_hb_plan(1.0e9, 7).expect("plan");
    let from_directive = (1.0e9, 7usize);
    assert_eq!((plan.fundamental(), plan.num_harmonics()), from_directive);
    assert_eq!(plan.param_names(), &["amp", "r", "c"]);
    let out = circuit.node_id("out").expect("out");
    let probe = circuit.netlist.net().node_unknown(out).expect("unknown") as usize;
    let k = plan.spectrum_len();
    let amp = 2.0;
    let (r, c) = (100.0, 10.0e-12);
    let params = [amp, r, c];
    let x = plan.solve_single(&params).expect("solve");
    // V = H * (-j amp) with H = 1 / (1 + j w R C), so |V1| = amp |H|.
    let wrc = TAU * 1.0e9 * r * c;
    let hmag = 1.0 / (1.0 + wrc * wrc).sqrt();
    let predicted = amp * hmag;
    let (magnitude, _) = plan.harmonic_mag_phase(&x, probe, 1);
    // The default `abs_tol_i = 1e-11` leaves ~2.5e-12 of relative error.
    assert!(
        (magnitude - predicted).abs() < 1e-9 * predicted,
        "|V1| {magnitude} vs {predicted}"
    );
    assert!(plan.thd(&x, probe) < 1e-12);

    // Adjoint of |V1| with respect to (amp, r, c).
    let row = &x[probe * k..(probe + 1) * k];
    let mut cotangent = vec![0.0; k];
    cotangent[1] = row[1] / magnitude;
    cotangent[2] = row[2] / magnitude;
    let mut grads = vec![0.0; plan.param_count()];
    let result = plan
        .solve_batch_vjp_into(&params, &[probe], &cotangent, &mut vec![0.0; k], &mut grads)
        .expect("vjp");
    assert_eq!(result.failed, 0, "{result:?}");
    // d|V1|/d(amp) = |H| exactly; the R and C entries are compared to a
    // central finite difference of the same compiled plan.
    assert!(
        (grads[0] - hmag).abs() < 1e-9 * hmag,
        "d|V1|/d(amp) {} vs {hmag}",
        grads[0]
    );
    let at = |params: [f64; 3]| -> f64 {
        let s = plan.solve_single(&params).expect("fd solve");
        plan.harmonic_mag_phase(&s, probe, 1).0
    };
    let fd = |index: usize, step: f64| -> f64 {
        let mut plus = params;
        let mut minus = params;
        plus[index] += step;
        minus[index] -= step;
        (at(plus) - at(minus)) / (2.0 * step)
    };
    for (index, step, name) in [(0usize, 2.0e-3, "amp"), (1, 1.0e-1, "r"), (2, 1.0e-14, "c")] {
        let reference = fd(index, step);
        assert!(
            (grads[index] - reference).abs() < 1e-6 * reference.abs().max(1e-12),
            "d|V1|/d({name}): adjoint {} vs fd {reference}",
            grads[index]
        );
    }
    assert!(grads[0] > 0.0 && grads[1] < 0.0 && grads[2] < 0.0);
}

#[test]
fn spice_live_sine_drives_the_transient_like_the_static_sine() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};
    let live = hb_deck();
    let static_circuit = parse_spice(HB_DECK_STATIC, &SpiceParseConfig::default()).expect("parse");
    let tcfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        ..Default::default()
    };
    let live_plan = NonlinearTransientPlan::compile(&live.netlist, tcfg.clone()).expect("tran");
    let static_plan =
        NonlinearTransientPlan::compile(&static_circuit.netlist, tcfg.clone()).expect("tran");
    assert_eq!(live_plan.waveform_count(), 1);
    assert_eq!(static_plan.waveform_count(), 1);
    let corner = |names: &[String]| -> Vec<f64> {
        names
            .iter()
            .map(|name| match name.as_str() {
                "amp" => 2.0,
                "voff" => 0.05,
                "cjo" => 4.0e-12,
                "tt" => 5.0e-9,
                other => panic!("unexpected parameter '{other}'"),
            })
            .collect()
    };
    let live_corner = corner(live_plan.param_names());
    let static_corner = corner(static_plan.param_names());
    let in_node = live.node_id("in").expect("in").0 as usize - 1;
    let out_node = live.node_id("out").expect("out").0 as usize - 1;
    let (steps, t_stop) = (400usize, 2.0e-6);
    let run = |plan: &NonlinearTransientPlan, params: &[f64]| -> Vec<f64> {
        plan.solve_fixed_step(
            params,
            1,
            None,
            t_stop,
            steps,
            &[in_node, out_node],
            SimdMode::Off,
        )
        .expect("transient")
        .0
    };
    let live_values = run(&live_plan, &live_corner);
    let static_values = run(&static_plan, &static_corner);
    let stride = steps + 1;
    let mut worst = 0.0f64;
    for step in 0..=steps {
        let t = t_stop * step as f64 / steps as f64;
        let expect = 0.05 + 2.0 * (TAU * F0 * t).sin();
        // Both lowerings force `in` to the very same analytic sine.
        assert!(
            (live_values[step] - expect).abs() < 1e-9,
            "live in[{step}] = {} vs {expect:e}",
            live_values[step]
        );
        assert!(
            (static_values[step] - expect).abs() < 1e-9,
            "static in[{step}] = {} vs {expect:e}",
            static_values[step]
        );
        worst = worst.max((live_values[stride + step] - static_values[stride + step]).abs());
    }
    assert!(worst < 1e-9, "out traces differ by {worst:e}");
}
