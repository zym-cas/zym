//! Zero-dependency SPICE `.cir` netlist frontend.
//!
//! [`parse_spice`] turns a SPICE deck into a ready-to-compile
//! [`SpiceCircuit`]: a [`NonlinearNetlist`] plus the parsed analyses, initial
//! conditions and parameter defaults. Nothing here is regex-based or
//! allocation-happy: the lexer walks `&str` slices, `+` continuation lines are
//! only joined when one is actually present, and engineering suffixes are
//! decoded arithmetically.
//!
//! # Semantics
//!
//! * Names are case-insensitive; `0` and `GND` map to [`GND`].
//! * `.param` values are folded to constants unless the name is listed in
//!   [`SpiceParseConfig::symbolic_params`], in which case it stays a live
//!   [`SymbolId`] on the [`NonlinearNetlist`] (the differentiable sizing
//!   path) and its `.param` default is reported in
//!   [`SpiceCircuit::param_defaults`].
//! * `.subckt` bodies are flattened hierarchically. Internal nodes are
//!   qualified as `xinst:local` (`x1:x2:local` for nested instances), and
//!   instance `PARAMS:` overrides shadow outer values.
//! * `D` models with `CJO` or `TT` and `C` elements written as `Q={...}`
//!   become **charge-conserving** nonlinear capacitors; a `D` model with
//!   `CJO = TT = 0` stays a pure current device, so charge-free decks pay
//!   nothing for the charge engine.
//! * `PULSE` / `SIN` / `PWL` lower to [`Waveform`]s; `EXP` — and a `SIN`
//!   whose fields name live `.param` symbols — lower to a smooth
//!   [`Waveform::Expr`]. `B` sources lower to fused nonlinear currents.
//! * `.hb f0 nharm` is recorded as [`SpiceAnalysis::Hb`]; compile the deck
//!   with [`NonlinearNetlist::compile_hb_plan`](crate::NonlinearNetlist::compile_hb_plan).
//! * Malformed input never panics: every failure is a line-numbered
//!   [`SpiceError`].

use std::borrow::Cow;
use std::collections::HashMap;

use zym_core::{Arena, ExprId, FunKind, RegionKind, SymbolId};

use crate::dc_nonlinear::NonlinearNetlist;
use crate::netlist::{NodeId, GND};
use crate::transient::Waveform;

// SPICE-standard constants.  ngspice (src/include/ngspice/const.h) uses the
// 2014 CODATA values; matching them exactly keeps `Vt = kT/q` bit-compatible
// with the reference engine instead of differing by ~3.4e-7 relative.
const BOLTZMANN: f64 = 1.380_648_52e-23;
const ELEMENTARY_CHARGE: f64 = 1.602_176_620_8e-19;

/// Parser configuration.
#[derive(Clone, Debug)]
pub struct SpiceParseConfig {
    /// Names of `.param` symbols (case-insensitive) to keep as live symbolic
    /// parameters on the [`NonlinearNetlist`] instead of substituting their
    /// defaults.
    pub symbolic_params: Vec<String>,
    /// Default temperature in Kelvin (`Vt = kT/q`, default `300.15` K).
    pub temp_k: f64,
    /// Maximum `.subckt` nesting depth (default `32`).
    pub max_subckt_depth: usize,
}

impl Default for SpiceParseConfig {
    fn default() -> Self {
        Self {
            symbolic_params: Vec::new(),
            temp_k: 300.15,
            max_subckt_depth: 32,
        }
    }
}

/// `.ac` sweep kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpiceSweep {
    Dec,
    Oct,
    Lin,
}

/// One analysis directive.
#[derive(Clone, Debug, PartialEq)]
pub enum SpiceAnalysis {
    /// `.op`
    Op,
    /// `.dc src start stop step`
    Dc {
        source: String,
        start: f64,
        stop: f64,
        step: f64,
    },
    /// `.ac dec|oct|lin n_points f_start f_stop`
    Ac {
        sweep: SpiceSweep,
        n_points: usize,
        f_start: f64,
        f_stop: f64,
    },
    /// `.tran t_step t_stop [t_start] [uic]`
    Tran {
        t_step: f64,
        t_stop: f64,
        t_start: f64,
        uic: bool,
    },
    /// `.hb f0 nharm` — periodic steady state at fundamental `f0` Hz with
    /// `nharm` harmonics; compile with
    /// [`NonlinearNetlist::compile_hb_plan`](crate::NonlinearNetlist::compile_hb_plan).
    Hb { f0: f64, harmonics: usize },
    /// `.hb2 f1 f2 order` (diamond) or `.hb2 f1 f2 h1 h2` (box) — two-tone
    /// periodic steady state; compile with
    /// [`NonlinearNetlist::compile_two_tone_hb_plan`](crate::NonlinearNetlist::compile_two_tone_hb_plan).
    Hb2 {
        f1: f64,
        f2: f64,
        truncation: crate::TwoToneTruncation,
    },
    /// `.hbpac f0 nharm [dec|oct|lin npts fstart fstop] [src=Vname] [sb=k]`
    HbPac {
        f0: f64,
        harmonics: usize,
        sweep: SpiceSweep,
        n_points: usize,
        f_start: f64,
        f_stop: f64,
        input_source: Option<usize>,
        input_sideband: isize,
    },
    /// `.pss f0_hint nharm [phase=node]` — autonomous oscillator periodic steady state.
    Pss {
        f0_hint: f64,
        harmonics: usize,
        phase_node: Option<NodeId>,
    },
    /// `.pss f0 shooting [steps=N]` or `.shooting period [steps=N]` — driven time-domain shooting PSS.
    ShootingPss {
        period: f64,
        steps_per_period: Option<usize>,
    },
    /// `.pnoise v(out[,ref]) dec|oct|lin npts fstart fstop [sb=k] [src=Vname] [insb=l] [imgsb=m] [rs=val]`
    /// or `.pnoise [auto|osc] dec|oct|lin npts fstart fstop`
    Pnoise {
        autonomous: bool,
        out_p: NodeId,
        out_n: NodeId,
        output_sideband: isize,
        input_source: Option<usize>,
        input_sideband: isize,
        image_sideband: Option<isize>,
        r_source: Option<f64>,
        sweep: SpiceSweep,
        n_points: usize,
        f_start: f64,
        f_stop: f64,
    },
    /// `.noise v(out[,ref]) src dec|oct|lin npts fstart fstop`
    Noise {
        out_p: NodeId,
        out_n: NodeId,
        input_source: usize,
        sweep: SpiceSweep,
        n_points: usize,
        f_start: f64,
        f_stop: f64,
    },
}

/// A parsed and flattened SPICE deck.
pub struct SpiceCircuit {
    /// Deck title (empty for bare snippet netlists).
    pub title: String,
    /// The flattened, ready-to-compile netlist.
    pub netlist: NonlinearNetlist,
    /// Canonical lowercased node name -> node id, in creation order.
    pub node_map: Vec<(String, NodeId)>,
    /// Defaults for every netlist parameter, aligned with
    /// [`NonlinearNetlist::param_names`].
    pub param_defaults: Vec<(String, f64)>,
    /// `.ic V(node)=value` entries.
    pub initial_conditions: Vec<(NodeId, f64)>,
    /// Parsed `.op` / `.dc` / `.ac` / `.tran` / `.hb` directives.
    pub analyses: Vec<SpiceAnalysis>,
}

impl SpiceCircuit {
    /// Compiles a Shooting PSS plan from the first `.pss ... shooting` / `.shooting` directive
    /// (or `cfg_override` when supplied).
    pub fn compile_shooting_pss_plan(
        &self,
        cfg_override: Option<crate::ShootingPssConfig>,
    ) -> Result<crate::ShootingPssPlan, crate::CircuitError> {
        let cfg = match cfg_override {
            Some(c) => c,
            None => {
                let (period, steps) = self
                    .analyses
                    .iter()
                    .find_map(|a| match *a {
                        SpiceAnalysis::ShootingPss {
                            period,
                            steps_per_period,
                        } => Some((period, steps_per_period)),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        crate::CircuitError::Shape(
                            "deck has no `.pss ... shooting` or `.shooting` directive".into(),
                        )
                    })?;
                let mut c = crate::ShootingPssConfig::new(period);
                if let Some(s) = steps {
                    c.steps_per_period = s;
                }
                c
            }
        };
        crate::ShootingPssPlan::compile(&self.netlist, &cfg)
    }

    /// Compiles the first `.noise` directive in the deck.
    pub fn compile_noise_plan(&self) -> Result<crate::noise::NoisePlan, crate::CircuitError> {
        for analysis in &self.analyses {
            if let SpiceAnalysis::Noise {
                out_p,
                out_n,
                input_source,
                ..
            } = *analysis
            {
                let config = crate::noise::NoiseConfig {
                    out_p,
                    out_n,
                    input_source: Some(input_source),
                    temp_k: crate::noise::DEFAULT_TEMP_K,
                };
                return crate::noise::NoisePlan::compile(&self.netlist, config);
            }
        }
        Err(crate::CircuitError::Shape(
            "deck has no .noise analysis".into(),
        ))
    }

    /// Frequencies of the first `.noise` directive, in Hz.
    pub fn noise_frequencies(&self) -> Option<Vec<f64>> {
        for analysis in &self.analyses {
            if let SpiceAnalysis::Noise {
                sweep,
                n_points,
                f_start,
                f_stop,
                ..
            } = *analysis
            {
                return Some(expand_sweep_frequencies(sweep, n_points, f_start, f_stop));
            }
        }
        None
    }

    /// Frequencies / offsets of the first `.pnoise` directive, in Hz.
    pub fn pnoise_frequencies(&self) -> Option<Vec<f64>> {
        for analysis in &self.analyses {
            if let SpiceAnalysis::Pnoise {
                sweep,
                n_points,
                f_start,
                f_stop,
                ..
            } = *analysis
            {
                return Some(expand_sweep_frequencies(sweep, n_points, f_start, f_stop));
            }
        }
        None
    }

    /// Node id by case-insensitive name (`0` / `gnd` map to [`GND`]).
    pub fn node_id(&self, name: &str) -> Option<NodeId> {
        let key = name.trim().to_ascii_lowercase();
        if key == "0" || key == "gnd" {
            return Some(GND);
        }
        self.node_map
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, id)| id)
    }

    /// Default value of a parameter by case-insensitive name.
    pub fn param_default(&self, name: &str) -> Option<f64> {
        let key = name.trim().to_ascii_lowercase();
        self.param_defaults
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, v)| v)
    }
}

fn expand_sweep_frequencies(
    sweep: SpiceSweep,
    n_points: usize,
    f_start: f64,
    f_stop: f64,
) -> Vec<f64> {
    let mut out = Vec::new();
    if n_points == 0 || !(f_start > 0.0) || !(f_stop > 0.0) {
        return out;
    }
    match sweep {
        SpiceSweep::Dec => {
            let count = ((f_stop / f_start).log10() * n_points as f64).floor() as usize;
            for k in 0..=count {
                out.push(f_start * 10f64.powf(k as f64 / n_points as f64));
            }
        }
        SpiceSweep::Oct => {
            let count = ((f_stop / f_start).log2() * n_points as f64).floor() as usize;
            for k in 0..=count {
                out.push(f_start * 2f64.powf(k as f64 / n_points as f64));
            }
        }
        SpiceSweep::Lin => {
            let step = (f_stop - f_start) / n_points as f64;
            let count = ((f_stop - f_start) / step).floor() as usize;
            for k in 0..=count {
                out.push(f_start + step * k as f64);
            }
        }
    }
    out
}

/// Every failure mode of the SPICE frontend.
#[derive(Clone, Debug, PartialEq)]
pub enum SpiceError {
    /// Malformed statement.
    Syntax { line: usize, message: String },
    /// An expression inside `{}` or a `.param` value could not be parsed.
    ExprParse { line: usize, message: String },
    /// A device referenced an undefined `.model`.
    UnknownModel { line: usize, name: String },
    /// An `X` element referenced an undefined `.subckt`.
    UnknownSubckt { line: usize, name: String },
    /// An `X` element supplied the wrong number of port nodes.
    SubcktPortMismatch {
        line: usize,
        name: String,
        expected: usize,
        got: usize,
    },
    /// Recursive `.subckt` instantiation.
    SubcktCycle { line: usize, name: String },
    /// A referenced `.param` has no value.
    UnknownParam { line: usize, name: String },
    /// A syntactically valid element this frontend does not lower.
    UnsupportedElement { line: usize, name: String },
    /// `.subckt` nesting exceeded [`SpiceParseConfig::max_subckt_depth`].
    DepthExceeded { line: usize, depth: usize },
}

impl std::fmt::Display for SpiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Syntax { line, message } => write!(f, "line {line}: {message}"),
            Self::ExprParse { line, message } => write!(f, "line {line}: {message}"),
            Self::UnknownModel { line, name } => write!(f, "line {line}: unknown model '{name}'"),
            Self::UnknownSubckt { line, name } => {
                write!(f, "line {line}: unknown subcircuit '{name}'")
            }
            Self::SubcktPortMismatch {
                line,
                name,
                expected,
                got,
            } => write!(
                f,
                "line {line}: subcircuit '{name}' expects {expected} ports, got {got}"
            ),
            Self::SubcktCycle { line, name } => {
                write!(f, "line {line}: recursive subcircuit '{name}'")
            }
            Self::UnknownParam { line, name } => {
                write!(f, "line {line}: unknown parameter '{name}'")
            }
            Self::UnsupportedElement { line, name } => {
                write!(f, "line {line}: unsupported element '{name}'")
            }
            Self::DepthExceeded { line, depth } => write!(
                f,
                "line {line}: subcircuit nesting depth {depth} exceeds the configured maximum"
            ),
        }
    }
}

impl std::error::Error for SpiceError {}

impl From<SpiceError> for crate::CircuitError {
    fn from(e: SpiceError) -> Self {
        crate::CircuitError::Shape(e.to_string())
    }
}

// ----------------------------------------------------------------------
// Public entry point
// ----------------------------------------------------------------------

/// Parses and flattens a SPICE `.cir` deck.
pub fn parse_spice(text: &str, config: &SpiceParseConfig) -> Result<SpiceCircuit, SpiceError> {
    let (title, lines) = logical_lines(text);
    let mut parser = Parser::new(config, title);
    // Split the deck into global definitions/parameters and the top-level body.
    let mut top: Vec<Line<'_>> = Vec::new();
    let mut stack: Vec<(SubcktDef<'_>, Vec<Line<'_>>)> = Vec::new();
    for line in lines {
        let trimmed = line.text.trim_start();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with(".subckt") {
            let (name, ports, defaults) = parse_subckt_header(&line)?;
            stack.push((
                SubcktDef {
                    name,
                    ports,
                    defaults,
                    body: Vec::new(),
                },
                Vec::new(),
            ));
            continue;
        }
        if lower.starts_with(".ends") {
            let Some((def, body)) = stack.pop() else {
                return Err(SpiceError::Syntax {
                    line: line.number,
                    message: ".ends without a matching .subckt".into(),
                });
            };
            let mut def = def;
            def.body = body;
            parser.subckts.insert(def.name.to_ascii_lowercase(), def);
            continue;
        }
        match stack.last_mut() {
            Some((_, body)) => body.push(line),
            None => top.push(line),
        }
    }
    if let Some((def, _)) = stack.pop() {
        return Err(SpiceError::Syntax {
            line: def.body.last().map(|l| l.number).unwrap_or(1),
            message: format!("subcircuit '{}' is missing .ends", def.name),
        });
    }
    parser.run(top)
}

// ----------------------------------------------------------------------
// Lexing
// ----------------------------------------------------------------------

/// One logical line. Borrowed from the deck unless a `+` continuation forced a
/// join, so a continuation-free file allocates nothing per line.
#[derive(Clone, Debug)]
struct Line<'a> {
    number: usize,
    text: Cow<'a, str>,
}

/// Splits the deck into logical lines: strips full-line and inline comments,
/// joins `+` continuations, and extracts the title line.
fn logical_lines<'a>(text: &'a str) -> (String, Vec<Line<'a>>) {
    let mut title = String::new();
    let mut title_pending = true;
    let mut out: Vec<Line<'a>> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let number = index + 1;
        let trimmed = raw.trim();
        if title_pending && !trimmed.is_empty() {
            if !trimmed.starts_with('.') && !trimmed.starts_with('*') {
                title = strip_inline_comment(trimmed).trim().to_string();
                title_pending = false;
                continue;
            }
            title_pending = false;
        }
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        let body = strip_inline_comment(trimmed);
        let body = body.trim();
        if body.is_empty() {
            continue;
        }
        if let Some(rest) = body.strip_prefix('+') {
            if let Some(previous) = out.last_mut() {
                previous.text.to_mut().push(' ');
                previous.text.to_mut().push_str(rest.trim());
                continue;
            }
            // A continuation with no predecessor behaves like a plain line.
            out.push(Line {
                number,
                text: Cow::Borrowed(rest.trim()),
            });
            continue;
        }
        out.push(Line {
            number,
            text: Cow::Borrowed(body),
        });
    }
    (title, out)
}

/// Strips `;` / `$` comments outside `{}` / `()`.
fn strip_inline_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth -= 1,
            b';' | b'$' if depth <= 0 => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

/// Whitespace tokenizer that keeps parenthesised / braced groups intact.
fn tokenize(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut depth = 0i32;
    for ch in line.chars() {
        match ch {
            '(' | '{' | '[' => {
                depth += 1;
                current.push(ch);
            }
            ')' | '}' | ']' => {
                depth -= 1;
                current.push(ch);
            }
            c if c.is_whitespace() && depth <= 0 => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Parses a SPICE engineering value (`10k`, `4.7uF`, `2.2meg`, `1mil`, ...).
fn parse_engineering(token: &str) -> Option<f64> {
    let s = token.trim();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
    }
    let start_digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i == start_digits {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let digits = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > digits {
            i = j;
        }
    }
    let mantissa: f64 = s[..i].parse().ok()?;
    let suffix = s[i..].trim().to_ascii_lowercase();
    let mult = if suffix.is_empty() {
        1.0
    } else if suffix.starts_with("mil") {
        25.4e-6
    } else if suffix.starts_with("meg") {
        1e6
    } else {
        match suffix.as_bytes()[0] {
            b'f' => 1e-15,
            b'p' => 1e-12,
            b'n' => 1e-9,
            b'u' => 1e-6,
            b'm' => 1e-3,
            b'k' => 1e3,
            b'g' => 1e9,
            b't' => 1e12,
            // Unrecognized unit letters (`ohm`, `v`, `a`, `s`, `hz`, ...) are
            // ignored; a genuinely malformed token fails later in the
            // expression parser.
            _ => 1.0,
        }
    };
    Some(mantissa * mult)
}

/// Splits `k=v k2=v2` assignments, keeping braced expressions intact.
fn split_assignments(text: &str) -> Vec<(String, String)> {
    let bytes = text.as_bytes();
    let mut starts: Vec<(usize, usize, String)> = Vec::new();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'(' | b'[' => {
                depth += 1;
                i += 1;
                continue;
            }
            b'}' | b')' | b']' => {
                depth -= 1;
                i += 1;
                continue;
            }
            _ => {}
        }
        if depth == 0 && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let start = i;
            let mut j = i;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric()
                    || bytes[j] == b'_'
                    || bytes[j] == b'.'
                    || bytes[j] == b':')
            {
                j += 1;
            }
            let name = text[start..j].to_ascii_lowercase();
            let mut k = j;
            while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
                k += 1;
            }
            if k < bytes.len() && bytes[k] == b'=' {
                starts.push((start, k + 1, name));
                i = k + 1;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    let mut out = Vec::new();
    for (index, &(start, value_start, ref name)) in starts.iter().enumerate() {
        let end = starts
            .get(index + 1)
            .map(|&(next_start, _, _)| next_start)
            .unwrap_or(text.len());
        let _ = start;
        let value = text[value_start..end].trim().trim_end_matches(',').trim();
        if value.is_empty() {
            continue;
        }
        out.push((name.clone(), value.to_string()));
    }
    out
}

/// Parses `subcktname p1 p2 ... [params: k=v ...]`.
fn parse_subckt_header(
    line: &Line,
) -> Result<(String, Vec<String>, Vec<(String, String)>), SpiceError> {
    let tokens = tokenize(&line.text);
    if tokens.len() < 2 {
        return Err(SpiceError::Syntax {
            line: line.number,
            message: ".subckt needs a name".into(),
        });
    }
    let name = tokens[1].to_ascii_lowercase();
    let mut ports = Vec::new();
    let mut defaults = Vec::new();
    let mut i = 2usize;
    while i < tokens.len() {
        let lower = tokens[i].to_ascii_lowercase();
        if lower == "params:" {
            i += 1;
            break;
        }
        if tokens[i].contains('=') {
            break;
        }
        ports.push(tokens[i].to_ascii_lowercase());
        i += 1;
    }
    let rest = tokens[i..].join(" ");
    defaults.extend(split_assignments(&rest));
    Ok((name, ports, defaults))
}

// ----------------------------------------------------------------------
// Parser state
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Binding {
    live: Option<SymbolId>,
    value: f64,
}

#[derive(Clone, Default)]
struct Scope {
    prefix: String,
    nodes: HashMap<String, NodeId>,
    params: HashMap<String, Binding>,
    elements: HashMap<String, usize>,
}

#[derive(Clone, Debug)]
struct SubcktDef<'a> {
    name: String,
    ports: Vec<String>,
    defaults: Vec<(String, String)>,
    body: Vec<Line<'a>>,
}

#[derive(Clone, Debug, Default)]
struct LocalModel {
    kind: String,
    /// Expression plus statically-known numeric default for every parameter.
    params: HashMap<String, ExprVal>,
}

impl LocalModel {
    fn val(&self, name: &str) -> Option<ExprVal> {
        self.params.get(name).copied()
    }

    fn num(&self, name: &str) -> Option<f64> {
        self.params
            .get(name)
            .and_then(|p| p.numeric)
            .filter(|v| v.is_finite())
    }
}

struct Parser<'a> {
    config: &'a SpiceParseConfig,
    net: NonlinearNetlist,
    node_map: Vec<(String, NodeId)>,
    node_index: HashMap<String, usize>,
    defaults: HashMap<u32, f64>,
    promoted: HashMap<String, SymbolId>,
    initial_conditions: Vec<(NodeId, f64)>,
    analyses: Vec<SpiceAnalysis>,
    subckts: HashMap<String, SubcktDef<'a>>,
    models: Vec<HashMap<String, LocalModel>>,
    scopes: Vec<Scope>,
    active: Vec<String>,
    title: String,
    v_thermal: f64,
}

impl<'a> Parser<'a> {
    fn new(config: &'a SpiceParseConfig, title: String) -> Self {
        let temp = if config.temp_k.is_finite() && config.temp_k > 0.0 {
            config.temp_k
        } else {
            300.15
        };
        let mut net = NonlinearNetlist::new();
        let mut promoted = HashMap::new();
        let mut defaults = HashMap::new();
        let mut root_params = HashMap::new();
        for name in &config.symbolic_params {
            let key = name.trim().to_ascii_lowercase();
            if key.is_empty() || promoted.contains_key(&key) {
                continue;
            }
            let sym = net.param(&key);
            promoted.insert(key.clone(), sym);
            defaults.insert(sym.0, f64::NAN);
            root_params.insert(
                key,
                Binding {
                    live: Some(sym),
                    value: f64::NAN,
                },
            );
        }
        Self {
            config,
            net,
            node_map: Vec::new(),
            node_index: HashMap::new(),
            defaults,
            promoted,
            initial_conditions: Vec::new(),
            analyses: Vec::new(),
            subckts: HashMap::new(),
            models: vec![HashMap::new()],
            scopes: vec![Scope {
                params: root_params,
                ..Scope::default()
            }],
            active: Vec::new(),
            title,
            v_thermal: BOLTZMANN * temp / ELEMENTARY_CHARGE,
        }
    }

    fn run(mut self, top: Vec<Line<'a>>) -> Result<SpiceCircuit, SpiceError> {
        // Global `.param` / `.model` statements are visible to every element.
        for line in &top {
            let lower = line.text.trim_start().to_ascii_lowercase();
            if lower.starts_with(".param") {
                let rest = line.text.trim_start()[".param".len()..].trim();
                self.process_params(0, line.number, rest)?;
            }
        }
        for line in &top {
            let lower = line.text.trim_start().to_ascii_lowercase();
            if lower.starts_with(".model") {
                self.process_model(0, line)?;
            }
        }
        for line in &top {
            let trimmed = line.text.trim_start();
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with(".param") || lower.starts_with(".model") {
                continue;
            }
            self.process_line(0, line)?;
        }

        let mut param_defaults = Vec::new();
        let names = self.net.param_names().to_vec();
        let symbols = self.net.param_symbols().to_vec();
        for (index, name) in names.iter().enumerate() {
            let value = symbols
                .get(index)
                .and_then(|sym| self.defaults.get(&sym.0).copied())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            param_defaults.push((name.clone(), value));
        }
        Ok(SpiceCircuit {
            title: self.title,
            netlist: self.net,
            node_map: self.node_map,
            param_defaults,
            initial_conditions: self.initial_conditions,
            analyses: self.analyses,
        })
    }

    // ------------------------------------------------------------------
    // Scopes and nodes
    // ------------------------------------------------------------------

    fn node(&mut self, scope: usize, raw: &str) -> NodeId {
        let name = raw.trim().trim_end_matches(',').to_ascii_lowercase();
        if name == "0" || name == "gnd" || name == "gnd!" {
            return GND;
        }
        if let Some(&id) = self.scopes[scope].nodes.get(&name) {
            return id;
        }
        let prefix = self.scopes[scope].prefix.clone();
        let full = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}:{name}")
        };
        let id = self.net.node(&full);
        self.scopes[scope].nodes.insert(name, id);
        if !self.node_index.contains_key(&full) {
            self.node_index.insert(full.clone(), self.node_map.len());
            self.node_map.push((full, id));
        }
        id
    }

    fn internal_node(&mut self, scope: usize, name: &str) -> NodeId {
        let prefix = self.scopes[scope].prefix.clone();
        let full = if prefix.is_empty() {
            format!("{name}:internal")
        } else {
            format!("{prefix}:{name}:internal")
        };
        let id = self.net.node(&full);
        if !self.node_index.contains_key(&full) {
            self.node_index.insert(full.clone(), self.node_map.len());
            self.node_map.push((full, id));
        }
        id
    }

    fn bind_param(
        &mut self,
        scope: usize,
        name: &str,
        raw_value: &str,
        line: usize,
    ) -> Result<(), SpiceError> {
        let key = name.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Err(SpiceError::Syntax {
                line,
                message: "empty parameter name".into(),
            });
        }
        let value = self.eval_value(scope, raw_value, line)?;
        let live = self.promoted.get(&key).copied();
        self.scopes[scope]
            .params
            .insert(key.clone(), Binding { live, value });
        if let Some(sym) = live {
            self.defaults.insert(sym.0, value);
        }
        Ok(())
    }

    fn process_params(&mut self, scope: usize, line: usize, text: &str) -> Result<(), SpiceError> {
        for (name, value) in split_assignments(text) {
            self.bind_param(scope, &name, &value, line)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Models
    // ------------------------------------------------------------------

    fn process_model(&mut self, scope: usize, line: &Line<'_>) -> Result<(), SpiceError> {
        let _ = scope;
        let rest = line.text.trim_start()[".model".len()..].trim();
        let tokens = tokenize(rest);
        if tokens.len() < 2 {
            return Err(SpiceError::Syntax {
                line: line.number,
                message: ".model needs a name and a type".into(),
            });
        }
        let name = tokens[0].to_ascii_lowercase();
        let joined = tokens[1..].join(" ");
        let (kind, args) = match joined.find('(') {
            Some(open) => {
                let kind = joined[..open].trim().to_ascii_lowercase();
                let close = joined.rfind(')').unwrap_or(joined.len());
                let inner = &joined[open + 1..close];
                (kind, inner.to_string())
            }
            None => {
                let mut parts = tokens[1..].iter();
                let kind = parts
                    .next()
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                (kind, parts.cloned().collect::<Vec<_>>().join(" "))
            }
        };
        let mut model = LocalModel {
            kind,
            params: HashMap::new(),
        };
        for (key, value) in split_assignments(&args) {
            // `LEVEL=EKV` is the symbolic alias of the EKV model level; it is
            // resolved before expression parsing so the bare word is not
            // mistaken for a parameter reference.
            let bare = value
                .trim()
                .trim_matches(|c| c == '{' || c == '}' || c == '\'');
            if key.eq_ignore_ascii_case("level") && bare.eq_ignore_ascii_case("ekv") {
                model.params.insert(
                    key,
                    ExprVal::constant(self.net.arena(), crate::ekv::EKV_LEVEL),
                );
                continue;
            }
            let val = self
                .build_expr(scope, &value, line.number, None)
                .map_err(|e| SpiceError::ExprParse {
                    line: line.number,
                    message: format!("model parameter '{key}': {e}"),
                })?;
            model.params.insert(key, val);
        }
        self.models
            .last_mut()
            .expect("model scope")
            .insert(name, model);
        Ok(())
    }

    fn ast_num(&self, value: f64) -> ExprVal {
        ExprVal::constant(self.net.arena(), value)
    }

    fn ast_abs(&self, a: ExprVal) -> ExprVal {
        if let Some(v) = a.numeric {
            if !a.live {
                return ExprVal::constant(self.net.arena(), v.abs());
            }
        }
        let expr = self
            .net
            .arena()
            .intern_fun(RegionKind::Base, FunKind::Abs, &[a.expr]);
        ExprVal {
            expr,
            numeric: a.numeric.map(f64::abs),
            live: a.live,
            sym: None,
        }
    }

    fn ast_mul(&self, a: ExprVal, b: ExprVal) -> ExprVal {
        a.combine(self.net.arena(), b, b'*')
    }

    fn ast_div(&self, a: ExprVal, b: ExprVal) -> ExprVal {
        a.combine(self.net.arena(), b, b'/')
    }

    fn model_val(&self, model: &LocalModel, name: &str, default: f64) -> ExprVal {
        model
            .val(name)
            .unwrap_or_else(|| ExprVal::constant(self.net.arena(), default))
    }

    fn model_val_alias(&self, model: &LocalModel, names: &[&str], default: f64) -> ExprVal {
        names
            .iter()
            .find_map(|n| model.val(n))
            .unwrap_or_else(|| ExprVal::constant(self.net.arena(), default))
    }

    fn model_num_or(&self, model: &LocalModel, name: &str, default: f64) -> f64 {
        model.num(name).unwrap_or(default)
    }

    fn lookup_model(&self, line: usize, name: &str) -> Result<LocalModel, SpiceError> {
        let key = name.trim().to_ascii_lowercase();
        for map in self.models.iter().rev() {
            if let Some(model) = map.get(&key) {
                return Ok(model.clone());
            }
        }
        Err(SpiceError::UnknownModel {
            line,
            name: name.to_string(),
        })
    }

    // ------------------------------------------------------------------
    // Values and expressions
    // ------------------------------------------------------------------

    fn eval_value(&self, scope: usize, raw: &str, line: usize) -> Result<f64, SpiceError> {
        let numeric = self.build_expr(scope, raw, line, None)?.numeric;
        numeric.ok_or_else(|| SpiceError::ExprParse {
            line,
            message: format!("expression '{raw}' is not statically numeric"),
        })
    }

    /// Builds an expression plus its statically-known numeric value.
    fn build_expr(
        &self,
        scope: usize,
        raw: &str,
        line: usize,
        ports: Option<&HashMap<(NodeId, NodeId), usize>>,
    ) -> Result<ExprVal, SpiceError> {
        let text = raw.trim();
        let core = if text.starts_with('{') && text.ends_with('}') && text.len() >= 2 {
            &text[1..text.len() - 1]
        } else if text.starts_with('\'') && text.ends_with('\'') && text.len() >= 2 {
            &text[1..text.len() - 1]
        } else {
            text
        };
        let mut parser = ExprParser {
            arena: self.net.arena(),
            scope: &self.scopes[scope],
            promoted: &self.promoted,
            ports,
            time: None,
            src: core.as_bytes(),
            pos: 0,
        };
        parser.parse_all().map_err(|message| SpiceError::ExprParse {
            line,
            message: format!("'{raw}': {message}"),
        })
    }

    /// Element value coercion: constant expressions become plain `f64`
    /// numerics so plans keep the fast numeric path; only live symbolic
    /// parameters stay expressions.
    fn value_expr(
        &self,
        scope: usize,
        raw: &str,
        line: usize,
    ) -> Result<crate::netlist::ElemValue, SpiceError> {
        Ok(self.build_expr(scope, raw, line, None)?.into_elem())
    }

    fn expr_of(
        &self,
        scope: usize,
        raw: &str,
        line: usize,
        ports: Option<&HashMap<(NodeId, NodeId), usize>>,
    ) -> Result<ExprVal, SpiceError> {
        self.build_expr(scope, raw, line, ports)
    }

    // ------------------------------------------------------------------
    // Statement dispatch
    // ------------------------------------------------------------------

    fn process_line(&mut self, scope: usize, line: &Line<'_>) -> Result<(), SpiceError> {
        let trimmed = line.text.trim();
        if trimmed.starts_with('.') {
            return self.process_directive(scope, line, trimmed);
        }
        self.process_element(scope, line)
    }

    fn process_directive(
        &mut self,
        scope: usize,
        line: &Line<'_>,
        trimmed: &str,
    ) -> Result<(), SpiceError> {
        let lower = trimmed.to_ascii_lowercase();
        let (keyword, rest) = match lower.split_once(char::is_whitespace) {
            Some((k, _)) => (k, trimmed[k.len()..].trim()),
            None => (lower.as_str(), ""),
        };
        match keyword {
            ".end" => Ok(()),
            ".op" => {
                self.analyses.push(SpiceAnalysis::Op);
                Ok(())
            }
            ".ic" => {
                self.parse_ic(scope, line.number, rest);
                Ok(())
            }
            ".dc" => {
                let tokens = tokenize(rest);
                if tokens.len() < 4 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".dc needs `src start stop step`".into(),
                    });
                }
                let start = parse_engineering(&tokens[1]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".dc start '{}' is not numeric", tokens[1]),
                })?;
                let stop = parse_engineering(&tokens[2]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".dc stop '{}' is not numeric", tokens[2]),
                })?;
                let step = parse_engineering(&tokens[3]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".dc step '{}' is not numeric", tokens[3]),
                })?;
                self.analyses.push(SpiceAnalysis::Dc {
                    source: tokens[0].to_ascii_lowercase(),
                    start,
                    stop,
                    step,
                });
                Ok(())
            }
            ".ac" => {
                let tokens = tokenize(rest);
                if tokens.len() < 4 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".ac needs `dec|oct|lin n fstart fstop`".into(),
                    });
                }
                let sweep = match tokens[0].to_ascii_lowercase().as_str() {
                    "dec" => SpiceSweep::Dec,
                    "oct" => SpiceSweep::Oct,
                    "lin" => SpiceSweep::Lin,
                    other => {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!(".ac sweep kind '{other}' must be dec, oct or lin"),
                        })
                    }
                };
                let n_points = tokens[1].parse::<usize>().map_err(|_| SpiceError::Syntax {
                    line: line.number,
                    message: format!(".ac point count '{}' is not an integer", tokens[1]),
                })?;
                let f_start =
                    parse_engineering(&tokens[2]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".ac fstart '{}' is not numeric", tokens[2]),
                    })?;
                let f_stop =
                    parse_engineering(&tokens[3]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".ac fstop '{}' is not numeric", tokens[3]),
                    })?;
                self.analyses.push(SpiceAnalysis::Ac {
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                });
                Ok(())
            }
            ".tran" => {
                let tokens = tokenize(rest);
                if tokens.len() < 2 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".tran needs `tstep tstop`".into(),
                    });
                }
                let t_step =
                    parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".tran tstep '{}' is not numeric", tokens[0]),
                    })?;
                let t_stop =
                    parse_engineering(&tokens[1]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".tran tstop '{}' is not numeric", tokens[1]),
                    })?;
                let mut t_start = 0.0;
                let mut uic = false;
                for token in &tokens[2..] {
                    let lower = token.to_ascii_lowercase();
                    if lower == "uic" {
                        uic = true;
                    } else if let Some(v) = parse_engineering(token) {
                        t_start = v;
                    }
                }
                self.analyses.push(SpiceAnalysis::Tran {
                    t_step,
                    t_stop,
                    t_start,
                    uic,
                });
                Ok(())
            }
            ".hb" => {
                let tokens = tokenize(rest);
                if tokens.len() < 2 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".hb needs `f0 nharm`".into(),
                    });
                }
                let f0 = parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".hb f0 '{}' is not numeric", tokens[0]),
                })?;
                if !f0.is_finite() || f0 <= 0.0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: format!(".hb f0 '{}' must be finite and positive", tokens[0]),
                    });
                }
                let harmonics = tokens[1].parse::<usize>().map_err(|_| SpiceError::Syntax {
                    line: line.number,
                    message: format!(".hb nharm '{}' is not an integer", tokens[1]),
                })?;
                if harmonics == 0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".hb nharm must be at least 1".into(),
                    });
                }
                self.analyses.push(SpiceAnalysis::Hb { f0, harmonics });
                Ok(())
            }
            ".hb2" => {
                let tokens = tokenize(rest);
                if tokens.len() < 3 || tokens.len() > 4 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".hb2 needs `f1 f2 order` (diamond) or `f1 f2 h1 h2` (box)".into(),
                    });
                }
                let f1 = parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".hb2 f1 '{}' is not numeric", tokens[0]),
                })?;
                let f2 = parse_engineering(&tokens[1]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".hb2 f2 '{}' is not numeric", tokens[1]),
                })?;
                if !f1.is_finite() || f1 <= 0.0 || !f2.is_finite() || f2 <= 0.0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".hb2 frequencies f1 and f2 must be finite and positive".into(),
                    });
                }
                let truncation = if tokens.len() == 3 {
                    let order = tokens[2].parse::<usize>().map_err(|_| SpiceError::Syntax {
                        line: line.number,
                        message: format!(".hb2 order '{}' is not an integer", tokens[2]),
                    })?;
                    if order == 0 {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: ".hb2 order must be at least 1".into(),
                        });
                    }
                    crate::TwoToneTruncation::Diamond { order }
                } else {
                    let h1 = tokens[2].parse::<usize>().map_err(|_| SpiceError::Syntax {
                        line: line.number,
                        message: format!(".hb2 h1 '{}' is not an integer", tokens[2]),
                    })?;
                    let h2 = tokens[3].parse::<usize>().map_err(|_| SpiceError::Syntax {
                        line: line.number,
                        message: format!(".hb2 h2 '{}' is not an integer", tokens[3]),
                    })?;
                    if h1 == 0 || h2 == 0 {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: ".hb2 h1 and h2 must both be at least 1".into(),
                        });
                    }
                    crate::TwoToneTruncation::Box { h1, h2 }
                };
                self.analyses
                    .push(SpiceAnalysis::Hb2 { f1, f2, truncation });
                Ok(())
            }
            ".hbpac" | ".pac" => {
                let tokens = tokenize(rest);
                if tokens.len() < 2 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message:
                            ".hbpac needs `f0 nharm [dec|oct|lin n fstart fstop] [src=name] [sb=k]`"
                                .into(),
                    });
                }
                let f0 = parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                    line: line.number,
                    message: format!(".hbpac f0 '{}' is not numeric", tokens[0]),
                })?;
                if !f0.is_finite() || f0 <= 0.0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: format!(".hbpac f0 '{}' must be finite and positive", tokens[0]),
                    });
                }
                let harmonics = tokens[1].parse::<usize>().map_err(|_| SpiceError::Syntax {
                    line: line.number,
                    message: format!(".hbpac nharm '{}' is not an integer", tokens[1]),
                })?;
                if harmonics == 0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".hbpac nharm must be at least 1".into(),
                    });
                }
                let mut sweep = SpiceSweep::Lin;
                let mut n_points = 0usize;
                let mut f_start = 0.0f64;
                let mut f_stop = 0.0f64;
                let mut input_source = None;
                let mut input_sideband = 0isize;
                let mut idx = 2usize;
                while idx < tokens.len() {
                    let tok = tokens[idx].as_str();
                    let lower = tok.to_ascii_lowercase();
                    if lower == "dec" || lower == "oct" || lower == "lin" {
                        sweep = match lower.as_str() {
                            "dec" => SpiceSweep::Dec,
                            "oct" => SpiceSweep::Oct,
                            _ => SpiceSweep::Lin,
                        };
                        if idx + 3 >= tokens.len() {
                            return Err(SpiceError::Syntax {
                                line: line.number,
                                message: ".hbpac sweep needs `dec|oct|lin n fstart fstop`".into(),
                            });
                        }
                        n_points =
                            tokens[idx + 1]
                                .parse::<usize>()
                                .map_err(|_| SpiceError::Syntax {
                                    line: line.number,
                                    message: format!(
                                        ".hbpac npts '{}' is not an integer",
                                        tokens[idx + 1]
                                    ),
                                })?;
                        f_start = parse_engineering(&tokens[idx + 2]).ok_or_else(|| {
                            SpiceError::ExprParse {
                                line: line.number,
                                message: format!(
                                    ".hbpac fstart '{}' is not numeric",
                                    tokens[idx + 2]
                                ),
                            }
                        })?;
                        f_stop = parse_engineering(&tokens[idx + 3]).ok_or_else(|| {
                            SpiceError::ExprParse {
                                line: line.number,
                                message: format!(
                                    ".hbpac fstop '{}' is not numeric",
                                    tokens[idx + 3]
                                ),
                            }
                        })?;
                        idx += 4;
                    } else if let Some(val) = lower
                        .strip_prefix("src=")
                        .and_then(|_| tok.split_once('='))
                        .map(|(_, v)| v)
                    {
                        input_source = Some(self.sense_element(scope, line.number, val)?);
                        idx += 1;
                    } else if let Some(val) = lower.strip_prefix("sb=") {
                        input_sideband = val.parse::<isize>().map_err(|_| SpiceError::Syntax {
                            line: line.number,
                            message: format!(".hbpac sb '{val}' is not an integer"),
                        })?;
                        idx += 1;
                    } else {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!("unexpected .hbpac token '{tok}'"),
                        });
                    }
                }
                self.analyses.push(SpiceAnalysis::HbPac {
                    f0,
                    harmonics,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                    input_source,
                    input_sideband,
                });
                Ok(())
            }
            ".pss" => {
                let tokens = tokenize(rest);
                if tokens.len() < 2 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message:
                            ".pss needs `f0_hint nharm [phase=node]` or `f0 shooting [steps=N]`"
                                .into(),
                    });
                }
                let f0_hint =
                    parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".pss f0 '{}' is not numeric", tokens[0]),
                    })?;
                if !f0_hint.is_finite() || f0_hint <= 0.0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: format!(".pss f0 '{}' must be finite and positive", tokens[0]),
                    });
                }
                if tokens[1].eq_ignore_ascii_case("shooting") {
                    let mut steps_per_period = None;
                    for tok in &tokens[2..] {
                        let lower = tok.to_ascii_lowercase();
                        if let Some(val) = lower.strip_prefix("steps=") {
                            let s = val.parse::<usize>().map_err(|_| SpiceError::Syntax {
                                line: line.number,
                                message: format!(".pss shooting steps '{}' is not an integer", val),
                            })?;
                            steps_per_period = Some(s);
                        } else {
                            return Err(SpiceError::Syntax {
                                line: line.number,
                                message: format!("unexpected .pss shooting option '{tok}'"),
                            });
                        }
                    }
                    self.analyses.push(SpiceAnalysis::ShootingPss {
                        period: 1.0 / f0_hint,
                        steps_per_period,
                    });
                    return Ok(());
                }
                let harmonics = tokens[1].parse::<usize>().map_err(|_| SpiceError::Syntax {
                    line: line.number,
                    message: format!(".pss nharm '{}' is not an integer", tokens[1]),
                })?;
                if harmonics == 0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".pss nharm must be at least 1".into(),
                    });
                }
                let mut phase_node = None;
                for tok in &tokens[2..] {
                    let lower = tok.to_ascii_lowercase();
                    if let Some((_, name)) = tok.split_once('=') {
                        if lower.starts_with("phase=") {
                            phase_node = Some(self.node(scope, name));
                        } else {
                            return Err(SpiceError::Syntax {
                                line: line.number,
                                message: format!("unexpected .pss option '{tok}'"),
                            });
                        }
                    } else {
                        phase_node = Some(self.node(scope, tok));
                    }
                }
                self.analyses.push(SpiceAnalysis::Pss {
                    f0_hint,
                    harmonics,
                    phase_node,
                });
                Ok(())
            }
            ".shooting" => {
                let tokens = tokenize(rest);
                if tokens.is_empty() {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".shooting needs `period [steps=N]`".into(),
                    });
                }
                let period =
                    parse_engineering(&tokens[0]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".shooting period '{}' is not numeric", tokens[0]),
                    })?;
                if !period.is_finite() || period <= 0.0 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: format!(
                            ".shooting period '{}' must be finite and positive",
                            tokens[0]
                        ),
                    });
                }
                let mut steps_per_period = None;
                for tok in &tokens[1..] {
                    let lower = tok.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("steps=") {
                        let s = val.parse::<usize>().map_err(|_| SpiceError::Syntax {
                            line: line.number,
                            message: format!(".shooting steps '{}' is not an integer", val),
                        })?;
                        steps_per_period = Some(s);
                    } else if let Ok(s) = tok.parse::<usize>() {
                        steps_per_period = Some(s);
                    } else {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!("unexpected .shooting option '{tok}'"),
                        });
                    }
                }
                self.analyses.push(SpiceAnalysis::ShootingPss {
                    period,
                    steps_per_period,
                });
                Ok(())
            }
            ".pnoise" => {
                let tokens = tokenize(rest);
                if tokens.len() < 4 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message:
                            ".pnoise needs `[v(out[,ref])|auto] dec|oct|lin n fstart fstop ...`"
                                .into(),
                    });
                }
                let t0_low = tokens[0].to_ascii_lowercase();
                let (autonomous, out_p, out_n, sweep_idx) = if t0_low == "auto" || t0_low == "osc" {
                    (true, GND, GND, 1usize)
                } else if t0_low == "dec" || t0_low == "oct" || t0_low == "lin" {
                    (true, GND, GND, 0usize)
                } else {
                    let (op, on) = self.parse_voltage_probe(scope, line.number, &tokens[0])?;
                    (false, op, on, 1usize)
                };
                if sweep_idx + 3 >= tokens.len() {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".pnoise sweep needs `dec|oct|lin n fstart fstop`".into(),
                    });
                }
                let sweep = match tokens[sweep_idx].to_ascii_lowercase().as_str() {
                    "dec" => SpiceSweep::Dec,
                    "oct" => SpiceSweep::Oct,
                    "lin" => SpiceSweep::Lin,
                    other => {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!(
                                ".pnoise sweep kind '{other}' must be dec, oct or lin"
                            ),
                        })
                    }
                };
                let n_points =
                    tokens[sweep_idx + 1]
                        .parse::<usize>()
                        .map_err(|_| SpiceError::Syntax {
                            line: line.number,
                            message: format!(
                                ".pnoise point count '{}' is not an integer",
                                tokens[sweep_idx + 1]
                            ),
                        })?;
                let f_start = parse_engineering(&tokens[sweep_idx + 2]).ok_or_else(|| {
                    SpiceError::ExprParse {
                        line: line.number,
                        message: format!(
                            ".pnoise fstart '{}' is not numeric",
                            tokens[sweep_idx + 2]
                        ),
                    }
                })?;
                let f_stop = parse_engineering(&tokens[sweep_idx + 3]).ok_or_else(|| {
                    SpiceError::ExprParse {
                        line: line.number,
                        message: format!(
                            ".pnoise fstop '{}' is not numeric",
                            tokens[sweep_idx + 3]
                        ),
                    }
                })?;
                if !(f_start.is_finite() && f_stop.is_finite() && f_start > 0.0 && f_stop > 0.0) {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".pnoise frequencies must be finite and positive".into(),
                    });
                }
                let mut output_sideband = 0isize;
                let mut input_source = None;
                let mut input_sideband = 0isize;
                let mut image_sideband = None;
                let mut r_source = None;
                for tok in &tokens[sweep_idx + 4..] {
                    let lower = tok.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("sb=") {
                        output_sideband = val.parse::<isize>().map_err(|_| SpiceError::Syntax {
                            line: line.number,
                            message: format!(".pnoise sb '{val}' is not an integer"),
                        })?;
                    } else if let Some(val) = lower.strip_prefix("insb=") {
                        input_sideband = val.parse::<isize>().map_err(|_| SpiceError::Syntax {
                            line: line.number,
                            message: format!(".pnoise insb '{val}' is not an integer"),
                        })?;
                    } else if let Some(val) = lower.strip_prefix("imgsb=") {
                        image_sideband =
                            Some(val.parse::<isize>().map_err(|_| SpiceError::Syntax {
                                line: line.number,
                                message: format!(".pnoise imgsb '{val}' is not an integer"),
                            })?);
                    } else if let Some(val) = lower
                        .strip_prefix("src=")
                        .and_then(|_| tok.split_once('='))
                        .map(|(_, v)| v)
                    {
                        input_source = Some(self.sense_element(scope, line.number, val)?);
                    } else if let Some(val) = lower
                        .strip_prefix("rs=")
                        .and_then(|_| tok.split_once('='))
                        .map(|(_, v)| v)
                    {
                        r_source =
                            Some(parse_engineering(val).ok_or_else(|| SpiceError::ExprParse {
                                line: line.number,
                                message: format!(".pnoise rs '{val}' is not numeric"),
                            })?);
                    } else {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!("unexpected .pnoise option '{tok}'"),
                        });
                    }
                }
                self.analyses.push(SpiceAnalysis::Pnoise {
                    autonomous,
                    out_p,
                    out_n,
                    output_sideband,
                    input_source,
                    input_sideband,
                    image_sideband,
                    r_source,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                });
                Ok(())
            }
            ".noise" => {
                let tokens = tokenize(rest);
                if tokens.len() < 6 {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".noise needs `v(out[,ref]) src dec|oct|lin n fstart fstop`"
                            .into(),
                    });
                }
                let (out_p, out_n) = self.parse_voltage_probe(scope, line.number, &tokens[0])?;
                let input_source = self.sense_element(scope, line.number, &tokens[1])?;
                let sweep = match tokens[2].to_ascii_lowercase().as_str() {
                    "dec" => SpiceSweep::Dec,
                    "oct" => SpiceSweep::Oct,
                    "lin" => SpiceSweep::Lin,
                    other => {
                        return Err(SpiceError::Syntax {
                            line: line.number,
                            message: format!(".noise sweep kind '{other}' must be dec, oct or lin"),
                        })
                    }
                };
                let n_points = tokens[3].parse::<usize>().map_err(|_| SpiceError::Syntax {
                    line: line.number,
                    message: format!(".noise point count '{}' is not an integer", tokens[3]),
                })?;
                let f_start =
                    parse_engineering(&tokens[4]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".noise fstart '{}' is not numeric", tokens[4]),
                    })?;
                let f_stop =
                    parse_engineering(&tokens[5]).ok_or_else(|| SpiceError::ExprParse {
                        line: line.number,
                        message: format!(".noise fstop '{}' is not numeric", tokens[5]),
                    })?;
                if !(f_start.is_finite() && f_stop.is_finite() && f_start > 0.0 && f_stop > 0.0) {
                    return Err(SpiceError::Syntax {
                        line: line.number,
                        message: ".noise frequencies must be finite and positive".into(),
                    });
                }
                self.analyses.push(SpiceAnalysis::Noise {
                    out_p,
                    out_n,
                    input_source,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                });
                Ok(())
            }
            ".param" | ".model" | ".subckt" | ".ends" => Ok(()),
            ".include" | ".lib" | ".inc" => Err(SpiceError::UnsupportedElement {
                line: line.number,
                name: keyword.to_string(),
            }),
            // Benign simulator directives that do not affect the netlist.
            ".options" | ".option" | ".temp" | ".nodeset" | ".save" | ".print" | ".plot"
            | ".probe" | ".four" | ".meas" | ".measure" | ".width" | ".global" | ".title" => Ok(()),
            other => Err(SpiceError::UnsupportedElement {
                line: line.number,
                name: other.to_string(),
            }),
        }
    }

    /// Parses `v(out)` / `v(out,ref)` into two node ids.
    fn parse_voltage_probe(
        &mut self,
        scope: usize,
        line: usize,
        raw: &str,
    ) -> Result<(NodeId, NodeId), SpiceError> {
        let text = raw.trim();
        let lower = text.to_ascii_lowercase();
        let inner = if lower.starts_with("v(") && text.ends_with(')') {
            &text[2..text.len() - 1]
        } else {
            return Err(SpiceError::Syntax {
                line,
                message: format!("noise output '{raw}' must be v(node[,ref])"),
            });
        };
        let mut parts = inner.split(',').map(str::trim);
        let p = parts.next().unwrap_or("");
        let n = parts.next().unwrap_or("0");
        if p.is_empty() {
            return Err(SpiceError::Syntax {
                line,
                message: format!("noise output '{raw}' has an empty node"),
            });
        }
        Ok((self.node(scope, p), self.node(scope, n)))
    }

    fn parse_ic(&mut self, scope: usize, line: usize, rest: &str) {
        // `V(node)=value` entries. Decoding on the raw text keeps node names
        // with dots / colons intact.
        let lower = rest.to_ascii_lowercase();
        let bytes = rest.as_bytes();
        let mut cursor = 0usize;
        while let Some(pos) = lower[cursor..].find("v(") {
            let start = cursor + pos + 2;
            let Some(close) = lower[start..].find(')') else {
                break;
            };
            let node_name = rest[start..start + close].trim().to_string();
            let mut after = start + close + 1;
            while after < bytes.len() && bytes[after] == b' ' {
                after += 1;
            }
            if after < bytes.len() && bytes[after] == b'=' {
                after += 1;
                let value_end = rest[after..]
                    .find(|c: char| c.is_whitespace())
                    .map(|k| after + k)
                    .unwrap_or(rest.len());
                let raw_value = rest[after..value_end].trim();
                if let Some(value) = self.eval_value(scope, raw_value, line).ok() {
                    let node = self.node(scope, &node_name);
                    self.initial_conditions.push((node, value));
                }
                cursor = value_end;
            } else {
                cursor = after.max(start);
            }
        }
    }

    // ------------------------------------------------------------------
    // Elements
    // ------------------------------------------------------------------

    fn process_element(&mut self, scope: usize, line: &Line<'_>) -> Result<(), SpiceError> {
        let tokens = tokenize(&line.text);
        if tokens.is_empty() {
            return Ok(());
        }
        let name = tokens[0].to_ascii_lowercase();
        let designator = name.chars().next().unwrap_or('?');
        match designator {
            'r' => self.elem_resistor(scope, line.number, &name, &tokens),
            'c' => self.elem_capacitor(scope, line.number, &name, &tokens),
            'l' => self.elem_inductor(scope, line.number, &name, &tokens),
            'v' | 'i' => self.elem_source(scope, line.number, &name, &tokens),
            'g' => self.elem_vccs(scope, line.number, &name, &tokens),
            'e' => self.elem_vcvs(scope, line.number, &name, &tokens),
            'f' => self.elem_cccs(scope, line.number, &name, &tokens),
            'h' => self.elem_ccvs(scope, line.number, &name, &tokens),
            'b' => self.elem_behavioral(scope, line.number, &tokens),
            'd' => self.elem_diode(scope, line.number, &tokens),
            'm' => self.elem_mosfet(scope, line.number, &tokens),
            'q' => self.elem_bjt(scope, line.number, &tokens),
            'k' => self.elem_mutual(scope, line.number, &name, &tokens),
            's' => self.elem_switch(scope, line.number, &name, &tokens),
            'x' => self.elem_subckt(scope, line.number, &tokens, 0),
            other => Err(SpiceError::UnsupportedElement {
                line: line.number,
                name: format!("{other} ({})", tokens[0]),
            }),
        }
    }

    fn require_nodes(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
        count: usize,
    ) -> Result<Vec<NodeId>, SpiceError> {
        if tokens.len() < 1 + count {
            return Err(SpiceError::Syntax {
                line,
                message: format!("'{}' needs {count} nodes", tokens[0]),
            });
        }
        Ok(tokens[1..=count]
            .iter()
            .map(|t| self.node(scope, t))
            .collect())
    }

    fn register_element(&mut self, scope: usize, name: &str, index: usize) {
        self.scopes[scope]
            .elements
            .insert(name.to_ascii_lowercase(), index);
    }

    fn elem_resistor(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let raw = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a resistance", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self.net.add_resistor(nodes[0], nodes[1], expr);
        // `Rxxx p n val [noiseless]` / `noiseless=1` (ngspice `noisy` flag).
        let mut noiseless = false;
        for token in &tokens[4..] {
            let lower = token.to_ascii_lowercase();
            if lower == "noiseless"
                || lower == "noisy=0"
                || lower == "noiseless=1"
                || lower == "noisy=false"
            {
                noiseless = true;
            }
        }
        if noiseless {
            self.net.mark_noiseless(index);
        }
        self.register_element(scope, name, index);
        Ok(())
    }

    fn elem_capacitor(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let raw = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a capacitance or Q={{expr}}", tokens[0]),
        })?;
        let lower = raw.to_ascii_lowercase();
        let index = if lower.starts_with("q=") {
            let p = nodes[0];
            let n = nodes[1];
            let mut port_map: HashMap<(NodeId, NodeId), usize> = HashMap::new();
            port_map.insert((p, n), 0);
            port_map.insert((n, p), 0);
            let q = self.expr_of(scope, &raw[2..], line, Some(&port_map))?;
            self.net.add_nonlinear_charge(p, n, &[(p, n)], q.expr)
        } else if lower.starts_with("c=") {
            let expr = self.value_expr(scope, &raw[2..], line)?;
            self.net.add_capacitor(nodes[0], nodes[1], expr)
        } else {
            let expr = self.value_expr(scope, raw, line)?;
            self.net.add_capacitor(nodes[0], nodes[1], expr)
        };
        self.register_element(scope, name, index);
        Ok(())
    }

    fn elem_inductor(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let raw = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs an inductance", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self.net.add_inductor(nodes[0], nodes[1], expr);
        self.register_element(scope, name, index);
        Ok(())
    }

    /// Parses `Kxxx Lname1 Lname2 value` (case-insensitive, `.param`-aware).
    fn elem_mutual(
        &mut self,
        scope: usize,
        line: usize,
        _name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        if tokens.len() < 4 {
            return Err(SpiceError::Syntax {
                line,
                message: format!("'{}' needs `L1 L2 k`", tokens[0]),
            });
        }
        let ind_a = self.sense_element(scope, line, &tokens[1])?;
        let ind_b = self.sense_element(scope, line, &tokens[2])?;
        if self.net.net().inductor_branch(ind_a).is_none() {
            return Err(SpiceError::Syntax {
                line,
                message: format!(
                    "mutual inductance references '{}', not an inductor",
                    tokens[1]
                ),
            });
        }
        if self.net.net().inductor_branch(ind_b).is_none() {
            return Err(SpiceError::Syntax {
                line,
                message: format!(
                    "mutual inductance references '{}', not an inductor",
                    tokens[2]
                ),
            });
        }
        let coupling = self.value_expr(scope, &tokens[3], line)?;
        if let Some(k) = coupling.to_f64() {
            if !k.is_finite() || k.abs() >= 1.0 {
                return Err(SpiceError::Syntax {
                    line,
                    message: format!("mutual coupling k={k} must satisfy |k| < 1"),
                });
            }
        }
        self.net
            .add_mutual_inductance(ind_a, ind_b, coupling)
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        Ok(())
    }

    /// Parses `Sxxx n+ n- nc+ nc- model [ON|OFF]`.
    fn elem_switch(
        &mut self,
        scope: usize,
        line: usize,
        _name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 4)?;
        let model_token = tokens.get(5).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a switch model", tokens[0]),
        })?;
        let model = self.lookup_model(line, model_token)?;
        if model.kind != "sw" {
            return Err(SpiceError::UnknownModel {
                line,
                name: format!("{model_token} (not a SW model)"),
            });
        }
        let ron = self.model_val(&model, "ron", 1.0);
        let roff = self.model_val(&model, "roff", 1e12);
        let vt = self.model_val_alias(&model, &["vt", "vth"], 0.0);
        let vh = self.model_val_alias(&model, &["vh", "vhy"], 0.0);
        // ngspice-47's SW is a discrete hysteresis switch. Zym models `S` as a
        // hysteresis-free C-infinity switch: a negative VH selects the smooth
        // transition width |VH|/2, a non-negative VH a sharp width. Parity
        // decks therefore compare only the fully-on / fully-off regions.
        let half = self.ast_num(0.5);
        let width = if vh.numeric.map(|v| v < 0.0).unwrap_or(true) {
            self.ast_mul(half, self.ast_abs(vh))
        } else {
            let sharp = self.ast_mul(self.ast_num(0.1), self.ast_abs(vh));
            // `max(sharp, 1e-3)` as a smooth sqrt.
            let floor = self.ast_num(1e-3);
            let s2 = self.ast_mul(sharp, sharp);
            let f2 = self.ast_mul(floor, floor);
            let root = self.net.arena().intern_fun(
                RegionKind::Base,
                FunKind::Sqrt,
                &[self.net.arena().add(RegionKind::Base, &[s2.expr, f2.expr])],
            );
            ExprVal {
                expr: root,
                numeric: sharp.numeric.map(|v| v.hypot(1e-3)).or(Some(1e-3)),
                live: sharp.live,
                sym: None,
            }
        };
        self.net
            .add_smooth_switch(
                nodes[0],
                nodes[1],
                nodes[2],
                nodes[3],
                ron.into_elem(),
                roff.into_elem(),
                vt.into_elem(),
                width.into_elem(),
            )
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn elem_source(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let is_voltage = name.starts_with('v');
        // A source's DC value stays symbolic when it names a live `.param`, so
        // `.dc`/adjoint sweeps can drive it like ngspice's source sweep.
        let mut dc: Option<ExprVal> = None;
        let mut waveform: Option<(Waveform, Option<crate::netlist::ElemValue>)> = None;
        let mut i = 3usize;
        while i < tokens.len() {
            let lower = tokens[i].to_ascii_lowercase();
            if lower == "dc" {
                i += 1;
                if i < tokens.len() {
                    dc = Some(self.build_expr(scope, &tokens[i], line, None)?);
                    i += 1;
                }
                continue;
            }
            if lower == "ac" {
                // AC magnitude / phase only affect the normalized AC analysis,
                // which always excites the selected source with unit amplitude.
                i += 1;
                while i < tokens.len() {
                    let t = tokens[i].to_ascii_lowercase();
                    if t == "dc" || waveform_keyword(t.trim_start()).is_some() {
                        break;
                    }
                    if t.contains('=') {
                        break;
                    }
                    if parse_engineering(&tokens[i]).is_none() {
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if waveform_keyword(lower.trim_start()).is_some() {
                let (kind, args) = self.collect_waveform(tokens, &mut i, line)?;
                waveform = Some(self.build_waveform(scope, kind, &args, line)?);
                continue;
            }
            if let Some((_, value)) = lower.split_once('=') {
                // Attribute-style values (`value=...`) set the DC level.
                if !value.is_empty() {
                    let raw = value.to_string();
                    dc = Some(self.build_expr(scope, &raw, line, None)?);
                }
                i += 1;
                continue;
            }
            dc = Some(self.build_expr(scope, &tokens[i], line, None)?);
            i += 1;
        }
        // With a transient function present ngspice uses the function's
        // `t = 0` sample for the operating point and ignores a separate `DC`
        // keyword; mirror that exactly (an `EXP` lowers to an opaque `Expr`
        // and supplies its own `V1` sample).
        let dc_elem = dc.map(|v| v.into_elem());
        let zero = crate::netlist::ElemValue::Numeric(0.0);
        let index = match (waveform, is_voltage) {
            (Some((waveform, wf_zero)), true) => match wf_zero {
                Some(v0) => self
                    .net
                    .add_vsrc_waveform_with_dc(nodes[0], nodes[1], waveform, v0),
                None => self.net.add_vsrc_waveform(nodes[0], nodes[1], waveform),
            },
            (Some((waveform, wf_zero)), false) => match wf_zero {
                Some(i0) => self
                    .net
                    .add_isrc_waveform_with_dc(nodes[0], nodes[1], waveform, i0),
                None => self.net.add_isrc_waveform(nodes[0], nodes[1], waveform),
            },
            (None, true) => self
                .net
                .add_vsrc(nodes[0], nodes[1], dc_elem.unwrap_or(zero)),
            (None, false) => self
                .net
                .add_isrc(nodes[0], nodes[1], dc_elem.unwrap_or(zero)),
        };
        self.register_element(scope, name, index);
        Ok(())
    }

    /// Collects a parenthesised waveform token group (`PULSE(...)`, `SIN(...)`).
    fn collect_waveform(
        &self,
        tokens: &[String],
        index: &mut usize,
        line: usize,
    ) -> Result<(String, Vec<String>), SpiceError> {
        let mut text = tokens[*index].clone();
        let mut depth = paren_depth(&text);
        if depth <= 0 && *index + 1 < tokens.len() {
            // `PULSE (0 1 ...)` with a gap between the keyword and `(`.
            *index += 1;
            text.push(' ');
            text.push_str(&tokens[*index]);
            depth = paren_depth(&text);
        }
        *index += 1;
        while depth > 0 && *index < tokens.len() {
            text.push(' ');
            text.push_str(&tokens[*index]);
            depth = paren_depth(&text);
            *index += 1;
        }
        if depth != 0 {
            return Err(SpiceError::Syntax {
                line,
                message: format!("unbalanced parentheses in '{text}'"),
            });
        }
        let open = text.find('(').unwrap_or(text.len());
        let kind = text[..open].trim().to_ascii_lowercase();
        let close = text.rfind(')').unwrap_or(text.len());
        let inner = if open < close {
            &text[open + 1..close]
        } else {
            ""
        };
        let mut args = Vec::new();
        for piece in inner.split(|c: char| c.is_whitespace() || c == ',') {
            let piece = piece.trim();
            if !piece.is_empty() {
                args.push(piece.to_string());
            }
        }
        Ok((kind, args))
    }

    /// Lowers one source waveform together with the value the element holds
    /// at DC when that differs from the waveform's `t = 0` sample.
    fn build_waveform(
        &mut self,
        scope: usize,
        kind: String,
        args: &[String],
        line: usize,
    ) -> Result<(Waveform, Option<crate::netlist::ElemValue>), SpiceError> {
        let numeric = |this: &Self, index: usize, default: f64| -> Result<f64, SpiceError> {
            match args.get(index) {
                Some(raw) => this.eval_value(scope, raw, line),
                None => Ok(default),
            }
        };
        match kind.as_str() {
            "pulse" => {
                let v1 = numeric(self, 0, 0.0)?;
                let v2 = numeric(self, 1, 1.0)?;
                let t_delay = numeric(self, 2, 0.0)?;
                let t_rise = numeric(self, 3, 0.0)?;
                let t_fall = numeric(self, 4, 0.0)?;
                let t_width = numeric(self, 5, 1e30)?;
                let period = numeric(self, 6, 0.0)?;
                Ok((
                    Waveform::Pulse {
                        v1,
                        v2,
                        t_delay,
                        t_rise,
                        t_fall,
                        t_width,
                        period,
                    },
                    None,
                ))
            }
            "sin" => self.build_sine(scope, args, line),
            "pwl" => {
                let mut points = Vec::with_capacity(args.len() / 2);
                let mut k = 0usize;
                while k + 1 < args.len() {
                    let t = self.eval_value(scope, &args[k], line)?;
                    let v = self.eval_value(scope, &args[k + 1], line)?;
                    points.push((t, v));
                    k += 2;
                }
                points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                Ok((Waveform::Pwl(points), None))
            }
            "exp" => {
                let v1 = numeric(self, 0, 0.0)?;
                let v2 = numeric(self, 1, 1.0)?;
                let td1 = numeric(self, 2, 0.0)?;
                let tau1 = numeric(self, 3, 1e-9)?.max(1e-30);
                let td2 = numeric(self, 4, f64::INFINITY)?;
                let tau2 = numeric(self, 5, 1e-9)?.max(1e-30);
                // Smooth lowering of SPICE's piecewise EXP:
                //   w(t; td, tau) = 1 - exp(-softplus((t - td)/eps) * eps/tau)
                // with eps << tau, so `w` matches `1 - exp(-(t-td)/tau)` after
                // the delay and 0 before it while staying C-infinity.
                let time = self.net.time_symbol();
                let time_expr = self.net.arena().intern_sym(RegionKind::Base, time);
                let arena = self.net.arena();
                let rk = RegionKind::Base;
                let real = |v: f64| number_expr(arena, v);
                // `eps = tau * 1e-9` makes the C-infinity corner width ~1e-9
                // of the physical time constant, so the sampled waveform
                // matches SPICE's hard `t <= TD` clamp to far below any
                // integrator error while the expression stays smooth.
                //
                // The softplus below is the overflow-safe, unbounded form
                //   sp(x) = max(x,0) + ln(1 + exp(min(x,0)))
                // (the capped `ln(1+exp(x))` would flatten large positive `x`
                // and freeze the exponential tail).
                let build_weight = |td: f64, tau: f64| -> ExprId {
                    let eps = (tau * 1e-9).max(1e-30);
                    let x = arena.mul(
                        rk,
                        &[arena.add(rk, &[time_expr, real(-td)]), real(1.0 / eps)],
                    );
                    let ax = arena.intern_fun(rk, FunKind::Abs, &[x]);
                    let half = arena.mul(rk, &[real(0.5), arena.add(rk, &[x, ax])]);
                    let neg = arena.mul(rk, &[real(0.5), arena.sub(rk, x, ax)]);
                    let tail = arena.intern_fun(
                        rk,
                        FunKind::Log,
                        &[arena.add(
                            rk,
                            &[ExprId::ONE, arena.intern_fun(rk, FunKind::Exp, &[neg])],
                        )],
                    );
                    let sp = arena.add(rk, &[half, tail]);
                    let scaled = arena.mul(rk, &[real(eps / tau), sp]);
                    let e =
                        arena.intern_fun(rk, FunKind::Exp, &[arena.mul(rk, &[real(-1.0), scaled])]);
                    arena.sub(rk, ExprId::ONE, e)
                };
                let w1 = build_weight(td1, tau1);
                let td2_eff = if td2.is_finite() { td2 } else { 1e30 };
                let w2 = build_weight(td2_eff, tau2);
                let delta = real(v2 - v1);
                let value = arena.add(
                    rk,
                    &[
                        real(v1),
                        arena.mul(rk, &[delta, w1]),
                        arena.mul(rk, &[real(-1.0), arena.mul(rk, &[delta, w2])]),
                    ],
                );
                Ok((
                    Waveform::Expr {
                        expr: value,
                        time_sym: time,
                    },
                    Some(crate::netlist::ElemValue::Numeric(v1)),
                ))
            }
            other => Err(SpiceError::UnsupportedElement {
                line,
                name: format!("{other}()"),
            }),
        }
    }

    /// Lowers `SIN(vo va freq [td] [theta] [phase])`.
    ///
    /// A deck whose fields are all static keeps the host-evaluated
    /// [`Waveform::Sine`]. As soon as one field names a live `.param` the
    /// source becomes one compiled [`Waveform::Expr`] over the netlist time
    /// symbol —
    ///
    /// ```text
    /// vo + va * exp(-theta * t) * sin(2*pi*freq*t + phase)
    /// ```
    ///
    /// — so transient and harmonic-balance plans evaluate it per corner and
    /// differentiate through it. `t < td` is a gate rather than a smooth
    /// function, so a delayed SINE cannot be lowered this way.
    fn build_sine(
        &self,
        scope: usize,
        args: &[String],
        line: usize,
    ) -> Result<(Waveform, Option<crate::netlist::ElemValue>), SpiceError> {
        let val = |this: &Self, index: usize, default: f64| -> Result<ExprVal, SpiceError> {
            match args.get(index) {
                Some(raw) => this.build_expr(scope, raw, line, None),
                None => Ok(ExprVal::constant(this.net.arena(), default)),
            }
        };
        let v_offset = val(self, 0, 0.0)?;
        let v_amp = val(self, 1, 1.0)?;
        let freq_hz = val(self, 2, 1.0)?;
        let t_delay = val(self, 3, 0.0)?;
        let damping = val(self, 4, 0.0)?;
        let phase_deg = val(self, 5, 0.0)?;
        let fields = [&v_offset, &v_amp, &freq_hz, &t_delay, &damping, &phase_deg];
        if !fields.iter().any(|f| f.live) {
            let field = |i: usize| {
                fields[i].numeric.ok_or_else(|| SpiceError::ExprParse {
                    line,
                    message: format!("sin() argument {} is not statically numeric", i + 1),
                })
            };
            return Ok((
                Waveform::Sine {
                    v_offset: field(0)?,
                    v_amp: field(1)?,
                    freq_hz: field(2)?,
                    t_delay: field(3)?,
                    damping: field(4)?,
                    phase_deg: field(5)?,
                },
                None,
            ));
        }
        if t_delay.live || t_delay.numeric != Some(0.0) {
            return Err(SpiceError::UnsupportedElement {
                line,
                name: "sin() with t_delay and a live parameter".into(),
            });
        }
        let arena = self.net.arena();
        let rk = RegionKind::Base;
        let time = self.net.time_symbol();
        let t = arena.intern_sym(rk, time);
        let real = |v: f64| number_expr(arena, v);
        // A live field keeps its expression; a static one collapses to a number.
        let piece = |v: &ExprVal| -> ExprId {
            match (v.live, v.numeric) {
                (false, Some(value)) => real(value),
                _ => v.expr,
            }
        };
        let present = |v: &ExprVal| v.live || v.numeric != Some(0.0);
        // Phase in radians, shared by the waveform and its `t = 0` sample.
        let phase_rad = std::f64::consts::PI / 180.0;
        let phase_rad_value = phase_deg.numeric.map(|d| d * phase_rad);
        let phase_expr = if phase_deg.live {
            arena.mul(rk, &[phase_deg.expr, real(phase_rad)])
        } else {
            real(phase_rad_value.unwrap_or(0.0))
        };
        let mut angle = arena.mul(rk, &[real(std::f64::consts::TAU), piece(&freq_hz), t]);
        if present(&phase_deg) {
            angle = arena.add(rk, &[angle, phase_expr]);
        }
        let mut value = arena.intern_fun(rk, FunKind::Sin, &[angle]);
        if v_amp.live || v_amp.numeric != Some(1.0) {
            value = arena.mul(rk, &[piece(&v_amp), value]);
        }
        if present(&damping) {
            let decay = arena.mul(rk, &[real(-1.0), piece(&damping), t]);
            let envelope = arena.intern_fun(rk, FunKind::Exp, &[decay]);
            value = arena.mul(rk, &[value, envelope]);
        }
        if present(&v_offset) {
            value = arena.add(rk, &[piece(&v_offset), value]);
        }
        // The element's DC value is the waveform's `t = 0` sample
        // `vo + va * sin(phase)`; a compound live expression falls back to
        // the numeric default because the DC plan takes `Sym` or a number.
        let at_zero = if present(&phase_deg) {
            let sine = ExprVal {
                expr: arena.intern_fun(rk, FunKind::Sin, &[phase_expr]),
                numeric: phase_rad_value.map(f64::sin),
                live: phase_deg.live,
                sym: None,
            };
            v_offset.combine(arena, v_amp.combine(arena, sine, b'*'), b'+')
        } else {
            v_offset
        };
        let dc = match (at_zero.sym, at_zero.numeric) {
            (Some(sym), _) => crate::netlist::ElemValue::Sym(sym),
            (None, Some(value)) => crate::netlist::ElemValue::Numeric(value),
            (None, None) => crate::netlist::ElemValue::Expr(at_zero.expr),
        };
        Ok((
            Waveform::Expr {
                expr: value,
                time_sym: time,
            },
            Some(dc),
        ))
    }

    fn elem_vccs(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 4)?;
        let raw = tokens.get(5).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a transconductance", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self
            .net
            .add_vccs(nodes[0], nodes[1], nodes[2], nodes[3], expr);
        self.register_element(scope, name, index);
        Ok(())
    }

    fn elem_vcvs(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 4)?;
        let raw = tokens.get(5).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a voltage gain", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self
            .net
            .add_vcvs(nodes[0], nodes[1], nodes[2], nodes[3], expr);
        self.register_element(scope, name, index);
        Ok(())
    }

    fn sense_element(&self, scope: usize, line: usize, raw: &str) -> Result<usize, SpiceError> {
        let key = raw.to_ascii_lowercase();
        for level in (0..=scope).rev() {
            if let Some(&index) = self.scopes[level].elements.get(&key) {
                return Ok(index);
            }
        }
        Err(SpiceError::Syntax {
            line,
            message: format!("current-controlled source references unknown element '{raw}'"),
        })
    }

    fn elem_cccs(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let sense = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a controlling source name", tokens[0]),
        })?;
        let sense_index = self.sense_element(scope, line, sense)?;
        let raw = tokens.get(4).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a current gain", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self
            .net
            .add_cccs(nodes[0], nodes[1], sense_index, expr)
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        self.register_element(scope, name, index);
        Ok(())
    }

    fn elem_ccvs(
        &mut self,
        scope: usize,
        line: usize,
        name: &str,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let sense = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a controlling source name", tokens[0]),
        })?;
        let sense_index = self.sense_element(scope, line, sense)?;
        let raw = tokens.get(4).ok_or_else(|| SpiceError::Syntax {
            line,
            message: format!("'{}' needs a transresistance", tokens[0]),
        })?;
        let expr = self.value_expr(scope, raw, line)?;
        let index = self
            .net
            .add_ccvs(nodes[0], nodes[1], sense_index, expr)
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        self.register_element(scope, name, index);
        Ok(())
    }

    fn elem_behavioral(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let mut i = 3usize;
        while i < tokens.len() {
            let token = &tokens[i];
            let lower = token.to_ascii_lowercase();
            if let Some(rest) = lower.strip_prefix("i=") {
                let raw = &token[2..];
                let raw = if rest.is_empty() && i + 1 < tokens.len() {
                    i += 1;
                    &tokens[i]
                } else {
                    raw
                };
                // Pre-resolve every V(...) probe so the expression parser can
                // map them onto the device's control ports.
                let mut ports: Vec<(NodeId, NodeId)> = Vec::new();
                let mut port_map: HashMap<(NodeId, NodeId), usize> = HashMap::new();
                for (cp, cn) in scan_voltage_probes(raw) {
                    let pair = (self.node(scope, &cp), self.node(scope, &cn));
                    if !port_map.contains_key(&pair) {
                        port_map.insert(pair, ports.len());
                        ports.push(pair);
                    }
                }
                let expr = self.build_expr(scope, raw, line, Some(&port_map))?.expr;
                self.net
                    .add_nonlinear_current(nodes[0], nodes[1], &ports, expr);
                return Ok(());
            }
            if lower.starts_with("v=") {
                return Err(SpiceError::UnsupportedElement {
                    line,
                    name: "behavioral voltage source (B...V=)".into(),
                });
            }
            i += 1;
        }
        Err(SpiceError::Syntax {
            line,
            message: "B source needs an I={expression} body".into(),
        })
    }

    fn elem_diode(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        let nodes = self.require_nodes(scope, line, tokens, 2)?;
        let model_token = tokens.get(3).ok_or_else(|| SpiceError::Syntax {
            line,
            message: "diode needs a model name".into(),
        })?;
        let model = self.lookup_model(line, model_token)?;
        if model.kind != "d" {
            return Err(SpiceError::UnknownModel {
                line,
                name: format!("{} (not a diode model)", model_token),
            });
        }
        let mut area = 1.0f64;
        for token in &tokens[4..] {
            if let Some((key, value)) = token.split_once('=') {
                if key.eq_ignore_ascii_case("area") {
                    area = parse_engineering(value).unwrap_or(1.0);
                }
            } else if let Some(v) = parse_engineering(token) {
                area = v;
            }
        }
        let area_expr = self.ast_num(area);
        let is = self.ast_mul(self.model_val(&model, "is", 1e-14), area_expr);
        let vt = self.ast_num(self.v_thermal);
        let nvt = self.ast_mul(self.model_val(&model, "n", 1.0), vt);
        let cjo = self.ast_mul(self.model_val(&model, "cjo", 0.0), area_expr);
        let cjo_num = self.model_num_or(&model, "cjo", 0.0) * area;
        let vj = self.model_val(&model, "vj", 1.0);
        let mj = self.model_val(&model, "m", 0.5);
        let fc = self.model_val(&model, "fc", 0.5);
        let tt = self.model_val(&model, "tt", 0.0);
        let tt_num = self.model_num_or(&model, "tt", 0.0) * area;
        let rs = self.model_num_or(&model, "rs", 0.0);
        let (p, q) = (nodes[0], nodes[1]);
        let emit = |this: &mut Self, p: NodeId, q: NodeId| -> Result<usize, SpiceError> {
            let index = if cjo_num != 0.0 || tt_num != 0.0 {
                this.net
                    .add_diode_with_cap(
                        p,
                        q,
                        is.into_elem(),
                        nvt.into_elem(),
                        cjo.into_elem(),
                        vj.into_elem(),
                        mj.into_elem(),
                        fc.into_elem(),
                        tt.into_elem(),
                    )
                    .map_err(|e| SpiceError::Syntax {
                        line,
                        message: e.to_string(),
                    })?
                    .0
            } else {
                this.net
                    .add_diode(p, q, is.into_elem(), nvt.into_elem())
                    .map_err(|e| SpiceError::Syntax {
                        line,
                        message: e.to_string(),
                    })?
            };
            Ok(index)
        };
        let device = if rs > 0.0 && rs.is_finite() {
            let mid = self.internal_node(scope, &tokens[0]);
            self.net.add_resistor(p, mid, rs);
            emit(self, mid, q)?
        } else {
            emit(self, p, q)?
        };
        let kf = self.model_val(&model, "kf", 0.0);
        let af = self.model_val(&model, "af", 1.0);
        let ef = self.model_num_or(&model, "ef", 1.0);
        self.net
            .attach_junction_noise(device, kf.into_elem(), af.into_elem(), ef, &tokens[0])
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        Ok(())
    }

    fn elem_mosfet(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
    ) -> Result<(), SpiceError> {
        // `M d g s [b] model [w=... l=... m=...]`
        let mut nodes = Vec::new();
        let mut i = 1usize;
        while i < tokens.len() && nodes.len() < 4 {
            if tokens[i].contains('=') {
                break;
            }
            if nodes.len() == 3 && self.is_model_name(&tokens[i]) {
                break;
            }
            nodes.push(self.node(scope, &tokens[i]));
            i += 1;
        }
        if nodes.len() < 3 {
            return Err(SpiceError::Syntax {
                line,
                message: "MOSFET needs at least drain, gate and source".into(),
            });
        }
        if i >= tokens.len() {
            return Err(SpiceError::Syntax {
                line,
                message: "MOSFET needs a model name".into(),
            });
        }
        let model_token = tokens[i].clone();
        i += 1;
        let model = self.lookup_model(line, &model_token)?;
        let pmos = match model.kind.as_str() {
            "nmos" => false,
            "pmos" => true,
            _ => {
                return Err(SpiceError::UnknownModel {
                    line,
                    name: format!("{} (not a MOSFET model)", model_token),
                })
            }
        };
        let (d, g, s) = (nodes[0], nodes[1], nodes[2]);
        let b = if nodes.len() >= 4 { nodes[3] } else { s };
        let mut w: Option<ExprVal> = model.val("w");
        let mut l: Option<ExprVal> = model.val("l");
        let mut mult: Option<ExprVal> = model.val("m");
        let mut w_num = model.num("w");
        let mut l_num = model.num("l");
        let mut m_num = model.num("m").unwrap_or(1.0);
        for token in &tokens[i..] {
            if let Some((key, value)) = token.split_once('=') {
                let val = self.build_expr(scope, value, line, None)?;
                match key.to_ascii_lowercase().as_str() {
                    "w" => {
                        w = Some(val);
                        w_num = val.numeric;
                    }
                    "l" => {
                        l = Some(val);
                        l_num = val.numeric;
                    }
                    "m" => {
                        mult = Some(val);
                        m_num = val.numeric.unwrap_or(m_num);
                    }
                    _ => {}
                }
            }
        }
        let kp = self.model_val_alias(&model, &["kp", "beta"], 0.0);
        let level = self.model_num_or(&model, "level", 1.0);
        if (level - crate::ekv::EKV_LEVEL).abs() < 0.5 {
            return self.elem_ekv_mosfet(
                scope, line, tokens, &model, pmos, d, g, s, b, i, w, l, mult, w_num, l_num,
            );
        }
        let one = self.ast_num(1.0);
        let mult_expr = mult.unwrap_or(one);
        let beta = match (w, l) {
            (Some(w), Some(l)) if l_num.map(|v| v > 0.0).unwrap_or(true) => {
                self.ast_mul(self.ast_mul(kp, self.ast_div(w, l)), mult_expr)
            }
            _ => self.ast_mul(kp, mult_expr),
        };
        let vto = self.model_val_alias(&model, &["vto", "vth"], 0.0);
        let lambda = self.model_val(&model, "lambda", 0.0);
        let device = if pmos {
            // SPICE writes a negative VTO for PMOS while Zym's low-level
            // builder takes the threshold magnitude in V_sg/V_sd.  `|VTO|`
            // also keeps the historical positive-VTO Zym decks working.
            let vth_mag = self.ast_abs(vto);
            self.net
                .add_pmos_smooth(
                    d,
                    g,
                    s,
                    beta.into_elem(),
                    vth_mag.into_elem(),
                    lambda.into_elem(),
                    1e-3,
                )
                .map_err(|e| SpiceError::Syntax {
                    line,
                    message: e.to_string(),
                })?
        } else {
            self.net
                .add_mosfet_smooth(
                    d,
                    g,
                    s,
                    beta.into_elem(),
                    vto.into_elem(),
                    lambda.into_elem(),
                    1e-3,
                )
                .map_err(|e| SpiceError::Syntax {
                    line,
                    message: e.to_string(),
                })?
        };
        // Level-1 noise: `8/3 kT gm` thermal + ngspice `NLEV` flicker law
        // (default NLEV=2 in ngspice-47).
        let w_noise = w_num.unwrap_or(1e-4).abs().max(1e-12);
        let l_noise = l_num.unwrap_or(1e-4).abs().max(1e-12);
        let tox = self.model_num_or(&model, "tox", 0.0);
        let cox = if tox > 0.0 {
            3.9 * 8.854_214_871e-12 / tox
        } else {
            3.9 * 8.854_214_871e-12 / 1e-7
        };
        let nlev = self.model_num_or(&model, "nlev", 2.0).max(0.0) as u32;
        let kf = self.model_val(&model, "kf", 0.0);
        let af = self.model_val(&model, "af", 1.0);
        let ef = self.model_num_or(&model, "ef", 1.0);
        self.net
            .attach_mos_noise(
                device,
                kf.into_elem(),
                af.into_elem(),
                ef,
                w_noise,
                l_noise,
                cox,
                nlev,
                &tokens[0],
            )
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        // Overlap / junction capacitances when the model declares them.
        let w_cap = w_num.unwrap_or(1e-4).abs().max(1e-12);
        let l_cap = l_num.unwrap_or(1e-4).abs().max(1e-12);
        let w_expr = self.ast_num(w_cap);
        let l_expr = self.ast_num(l_cap);
        let cgso = self.model_val(&model, "cgso", 0.0);
        let cgdo = self.model_val(&model, "cgdo", 0.0);
        let cgbo = self.model_val(&model, "cgbo", 0.0);
        if self.model_num_or(&model, "cgso", 0.0) > 0.0 {
            let c = self.ast_mul(cgso, w_expr);
            self.net.add_capacitor(g, s, c.into_elem());
        }
        if self.model_num_or(&model, "cgdo", 0.0) > 0.0 {
            let c = self.ast_mul(cgdo, w_expr);
            self.net.add_capacitor(g, d, c.into_elem());
        }
        if self.model_num_or(&model, "cgbo", 0.0) > 0.0 {
            let c = self.ast_mul(cgbo, l_expr);
            self.net.add_capacitor(g, b, c.into_elem());
        }
        // SPICE's `CBD`/`CBS` are zero-bias bulk-junction capacitances: the
        // small-signal value follows `C(V) = Cj0 (1 - V/PB)^-MJ`, not a fixed
        // constant. Model them as charge-conserving junction capacitors so the
        // DC/AC/transient/adjoint paths all see the same SPICE law.
        let cbd = self.model_val(&model, "cbd", 0.0);
        let cbs = self.model_val(&model, "cbs", 0.0);
        let pb = self.model_val(&model, "pb", 0.8);
        let mj = self.model_val(&model, "mj", 0.5);
        let fc_j = self.model_val(&model, "fc", 0.5);
        // The bulk junction diode is oriented bulk -> drain/source for an NMOS
        // (P-body anode) and drain/source -> bulk for a PMOS (P+ anode).  The
        // orientation matters: reverse bias must *reduce* C(V), and connecting
        // it the other way makes the varactor law run forward.
        let ((cbd_p, cbd_n), (cbs_p, cbs_n)) = if pmos {
            ((d, b), (s, b))
        } else {
            ((b, d), (b, s))
        };
        if self.model_num_or(&model, "cbd", 0.0) > 0.0 {
            self.net
                .add_junction_cap(
                    cbd_p,
                    cbd_n,
                    cbd.into_elem(),
                    pb.into_elem(),
                    mj.into_elem(),
                    fc_j.into_elem(),
                )
                .map_err(|e| SpiceError::Syntax {
                    line,
                    message: e.to_string(),
                })?;
        }
        if self.model_num_or(&model, "cbs", 0.0) > 0.0 {
            self.net
                .add_junction_cap(
                    cbs_p,
                    cbs_n,
                    cbs.into_elem(),
                    pb.into_elem(),
                    mj.into_elem(),
                    fc_j.into_elem(),
                )
                .map_err(|e| SpiceError::Syntax {
                    line,
                    message: e.to_string(),
                })?;
        }
        let _ = m_num;
        Ok(())
    }

    /// Four-terminal EKV MOSFET (`LEVEL=44` / `LEVEL=EKV`).
    ///
    /// Instance tokens `DVT={..}` and `DBETA={..}` carry Pelgrom mismatch
    /// offsets (any `.param` expression), and `M=` multiplies the geometry so
    /// a multi-finger device scales its capacitances exactly like SPICE.
    #[allow(clippy::too_many_arguments)]
    fn elem_ekv_mosfet(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
        model: &LocalModel,
        pmos: bool,
        d: NodeId,
        g: NodeId,
        s: NodeId,
        b: NodeId,
        start: usize,
        w: Option<ExprVal>,
        l: Option<ExprVal>,
        mult: Option<ExprVal>,
        w_num: Option<f64>,
        l_num: Option<f64>,
    ) -> Result<(), SpiceError> {
        let _ = (w_num, l_num);
        let mut dvt: Option<ExprVal> = None;
        let mut dbeta: Option<ExprVal> = None;
        for token in &tokens[start..] {
            if let Some((key, value)) = token.split_once('=') {
                match key.to_ascii_lowercase().as_str() {
                    "dvt" => dvt = Some(self.build_expr(scope, value, line, None)?),
                    "dbeta" => dbeta = Some(self.build_expr(scope, value, line, None)?),
                    _ => {}
                }
            }
        }
        let w = w.unwrap_or_else(|| self.ast_num(1e-4));
        let l = l.unwrap_or_else(|| self.ast_num(1e-4));
        let mult = mult.unwrap_or_else(|| self.ast_num(1.0));
        let w = self.ast_mul(w, mult);
        let kp = self.model_val_alias(model, &["kp", "beta"], 0.0);
        // SPICE writes a negative `VTO` for a PMOS; the model takes the
        // threshold magnitude and applies the polarity itself.
        let vto = self.ast_abs(self.model_val_alias(model, &["vto", "vth"], 0.0));
        let n = self.model_val(model, "n", crate::ekv::EKV_DEFAULT_N);
        let lambda = self.model_val(model, "lambda", 0.0);
        let gamma = self.model_val(model, "gamma", 0.0);
        let phi = self.model_val(model, "phi", crate::ekv::EKV_DEFAULT_PHI);
        let dvt = dvt.unwrap_or_else(|| self.model_val(model, "dvt", 0.0));
        let dbeta = dbeta.unwrap_or_else(|| self.model_val(model, "dbeta", 0.0));
        let cox = match model.val("cox") {
            Some(value) => value,
            None => {
                let tox = self.model_num_or(model, "tox", crate::ekv::EKV_DEFAULT_TOX);
                let tox = if tox > 0.0 {
                    tox
                } else {
                    crate::ekv::EKV_DEFAULT_TOX
                };
                self.ast_num(crate::ekv::EPS_OX / tox)
            }
        };
        let cgso = self.model_val(model, "cgso", 0.0);
        let cgdo = self.model_val(model, "cgdo", 0.0);
        let cgbo = self.model_val(model, "cgbo", 0.0);
        let cbd = self.model_val(model, "cbd", 0.0);
        let cbs = self.model_val(model, "cbs", 0.0);
        let pb = self.model_val(model, "pb", 0.8);
        let mj = self.model_val(model, "mj", 0.5);
        let fc = self.model_val(model, "fc", 0.5);
        let kf = self.model_val(model, "kf", 0.0);
        let af = self.model_val(model, "af", 1.0);
        let ef = self.model_num_or(model, "ef", 1.0);
        // Optional smooth short-channel extensions. Accepted spellings:
        // `DIBL`; `THETA`; `LAMBDA_CLM` (BSIM4 spelling `PCLM` also accepted);
        // `VCLM` (or `V_CLM`); `NTNOI`. All are numeric literals or promoted
        // `.param` expressions, and all default to the bypass value.
        let dibl = self.model_val(model, "dibl", crate::ekv::EKV_DIBL_DEFAULT);
        let theta = self.model_val(model, "theta", crate::ekv::EKV_THETA_DEFAULT);
        let lambda_clm = self.model_val_alias(
            model,
            &["lambda_clm", "pclm"],
            crate::ekv::EKV_LAMBDA_CLM_DEFAULT,
        );
        let v_clm = self.model_val_alias(model, &["vclm", "v_clm"], crate::ekv::EKV_V_CLM_DEFAULT);
        let ntnoi = self.model_val(model, "ntnoi", crate::ekv::EKV_NTNOI_DEFAULT);
        // EKV 2.6/3.0 core short-channel parameters. `N0` is the baseline
        // subthreshold slope, `UCRIT` the critical lateral field (V/m), `DL` /
        // `DLC` the DC / intrinsic-capacitance channel-length reductions (m).
        let n0 = self.model_val(model, "n0", crate::ekv::EKV_N0_DEFAULT);
        let ucrit = self.model_val(model, "ucrit", crate::ekv::EKV_UCRIT_DEFAULT);
        let dl = self.model_val(model, "dl", crate::ekv::EKV_DL_DEFAULT);
        let dlc = self.model_val(model, "dlc", crate::ekv::EKV_DLC_DEFAULT);
        let ut = self.ast_num(self.v_thermal);
        let mut values = crate::ekv::EkvMosValues::new();
        values.polarity = if pmos {
            crate::ekv::MosPolarity::Pmos
        } else {
            crate::ekv::MosPolarity::Nmos
        };
        values.w = w.into_elem();
        values.l = l.into_elem();
        values.kp = kp.into_elem();
        values.vto = vto.into_elem();
        values.n = n.into_elem();
        values.lambda = lambda.into_elem();
        values.ut = ut.into_elem();
        values.gamma = gamma.into_elem();
        values.phi = phi.into_elem();
        values.dvt = dvt.into_elem();
        values.dbeta = dbeta.into_elem();
        values.cox = cox.into_elem();
        values.cgso = cgso.into_elem();
        values.cgdo = cgdo.into_elem();
        values.cgbo = cgbo.into_elem();
        values.cbd = cbd.into_elem();
        values.cbs = cbs.into_elem();
        values.pb = pb.into_elem();
        values.mj = mj.into_elem();
        values.fc = fc.into_elem();
        values.kf = kf.into_elem();
        values.af = af.into_elem();
        values.ef = ef;
        values.dibl = dibl.into_elem();
        values.theta = theta.into_elem();
        values.lambda_clm = lambda_clm.into_elem();
        values.v_clm = v_clm.into_elem();
        values.ntnoi = ntnoi.into_elem();
        values.n0 = n0.into_elem();
        values.ucrit = ucrit.into_elem();
        values.dl = dl.into_elem();
        values.dlc = dlc.into_elem();
        let device = self
            .net
            .add_ekv_mos_values(d, g, s, b, &values)
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        self.net.set_mos_name(device, &tokens[0]);
        Ok(())
    }

    fn is_model_name(&self, token: &str) -> bool {
        let key = token.to_ascii_lowercase();
        self.models.iter().rev().any(|map| map.contains_key(&key))
    }

    fn elem_bjt(&mut self, scope: usize, line: usize, tokens: &[String]) -> Result<(), SpiceError> {
        // `Q c b e [s] model`
        let mut nodes = Vec::new();
        let mut i = 1usize;
        while i < tokens.len() && nodes.len() < 4 {
            if tokens[i].contains('=') {
                break;
            }
            if nodes.len() == 3 && self.is_model_name(&tokens[i]) {
                break;
            }
            nodes.push(self.node(scope, &tokens[i]));
            i += 1;
        }
        if nodes.len() < 3 || i >= tokens.len() {
            return Err(SpiceError::Syntax {
                line,
                message: "BJT needs collector, base, emitter and a model".into(),
            });
        }
        let model_token = tokens[i].clone();
        let model = self.lookup_model(line, &model_token)?;
        let pnp = match model.kind.as_str() {
            "npn" => false,
            "pnp" => true,
            _ => {
                return Err(SpiceError::UnknownModel {
                    line,
                    name: format!("{} (not a BJT model)", model_token),
                })
            }
        };
        let (c, b, e) = (nodes[0], nodes[1], nodes[2]);
        let is = self.model_val(&model, "is", 1e-16);
        let bf = self.model_val(&model, "bf", 100.0);
        let br = self.model_val(&model, "br", 1.0);
        let vt = self.ast_mul(
            self.model_val(&model, "nf", 1.0),
            self.ast_num(self.v_thermal),
        );
        let cje = self.model_val(&model, "cje", 0.0);
        let vje = self.model_val(&model, "vje", 0.75);
        let mje = self.model_val(&model, "mje", 0.33);
        let cjc = self.model_val(&model, "cjc", 0.0);
        let vjc = self.model_val(&model, "vjc", 0.75);
        let mjc = self.model_val(&model, "mjc", 0.33);
        let tf = self.model_val(&model, "tf", 0.0);
        let tr = self.model_val(&model, "tr", 0.0);
        let has_charge = [("cje", &cje), ("cjc", &cjc), ("tf", &tf), ("tr", &tr)]
            .iter()
            .any(|(_, v)| v.numeric.map(|n| n != 0.0).unwrap_or(true));
        let first = if has_charge {
            self.net
                .add_bjt_with_cap_polarity(
                    c,
                    b,
                    e,
                    is.into_elem(),
                    bf.into_elem(),
                    br.into_elem(),
                    vt.into_elem(),
                    cje.into_elem(),
                    vje.into_elem(),
                    mje.into_elem(),
                    cjc.into_elem(),
                    vjc.into_elem(),
                    mjc.into_elem(),
                    tf.into_elem(),
                    tr.into_elem(),
                    crate::netlist::ElemValue::Numeric(0.5),
                    pnp,
                )
                .map_err(|err| SpiceError::Syntax {
                    line,
                    message: err.to_string(),
                })?
        } else {
            self.net
                .add_bjt_ebers_moll_polarity(
                    c,
                    b,
                    e,
                    is.into_elem(),
                    bf.into_elem(),
                    br.into_elem(),
                    vt.into_elem(),
                    pnp,
                )
                .map_err(|err| SpiceError::Syntax {
                    line,
                    message: err.to_string(),
                })?
        };
        let kf = self.model_val(&model, "kf", 0.0);
        let af = self.model_val(&model, "af", 1.0);
        let ef = self.model_num_or(&model, "ef", 1.0);
        self.net
            .attach_bjt_noise(
                first,
                first + 1,
                kf.into_elem(),
                af.into_elem(),
                ef,
                &tokens[0],
            )
            .map_err(|e| SpiceError::Syntax {
                line,
                message: e.to_string(),
            })?;
        Ok(())
    }

    fn elem_subckt(
        &mut self,
        scope: usize,
        line: usize,
        tokens: &[String],
        depth: usize,
    ) -> Result<(), SpiceError> {
        if depth >= self.config.max_subckt_depth {
            return Err(SpiceError::DepthExceeded { line, depth });
        }
        // Find where the port list ends: the first `k=v` / `params:` token.
        let mut cut = tokens.len();
        let mut i = 1usize;
        while i < tokens.len() {
            let lower = tokens[i].to_ascii_lowercase();
            if lower == "params:" || tokens[i].contains('=') {
                cut = i;
                break;
            }
            i += 1;
        }
        if cut < 2 {
            return Err(SpiceError::Syntax {
                line,
                message: "X element needs at least a subcircuit name".into(),
            });
        }
        let subckt_name = tokens[cut - 1].to_ascii_lowercase();
        let port_tokens = &tokens[1..cut - 1];
        let mut port_ids = Vec::with_capacity(port_tokens.len());
        for token in port_tokens {
            port_ids.push(self.node(scope, token));
        }
        let overrides = split_assignments(&tokens[cut..].join(" "));
        self.instantiate(
            scope,
            line,
            &subckt_name,
            &port_ids,
            &overrides,
            &tokens[0],
            depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn instantiate(
        &mut self,
        parent: usize,
        line: usize,
        subckt_name: &str,
        ports: &[NodeId],
        overrides: &[(String, String)],
        xname: &str,
        depth: usize,
    ) -> Result<(), SpiceError> {
        let def =
            self.subckts
                .get(subckt_name)
                .cloned()
                .ok_or_else(|| SpiceError::UnknownSubckt {
                    line,
                    name: subckt_name.to_string(),
                })?;
        if def.ports.len() != ports.len() {
            return Err(SpiceError::SubcktPortMismatch {
                line,
                name: subckt_name.to_string(),
                expected: def.ports.len(),
                got: ports.len(),
            });
        }
        if self.active.iter().any(|n| n == subckt_name) {
            return Err(SpiceError::SubcktCycle {
                line,
                name: subckt_name.to_string(),
            });
        }
        if depth >= self.config.max_subckt_depth {
            return Err(SpiceError::DepthExceeded {
                line,
                depth: depth + 1,
            });
        }
        let parent_prefix = self.scopes[parent].prefix.clone();
        let prefix = if parent_prefix.is_empty() {
            xname.to_ascii_lowercase()
        } else {
            format!("{parent_prefix}:{}", xname.to_ascii_lowercase())
        };
        let mut child = Scope {
            prefix,
            params: self.scopes[parent].params.clone(),
            ..Scope::default()
        };
        for (index, port) in def.ports.iter().enumerate() {
            child.nodes.insert(port.clone(), ports[index]);
        }
        self.scopes.push(child);
        let child_index = self.scopes.len() - 1;
        self.models.push(HashMap::new());
        self.active.push(subckt_name.to_string());
        let result = (|| -> Result<(), SpiceError> {
            // Formal default parameters, then instance overrides, then body
            // `.param` statements (all evaluated in the child scope).
            for (name, value) in &def.defaults {
                self.bind_param(child_index, name, value, line)?;
            }
            for (name, value) in overrides {
                let numeric = self.eval_value(parent, value, line)?;
                let live = self.promoted.get(&name.to_ascii_lowercase()).copied();
                self.scopes[child_index].params.insert(
                    name.to_ascii_lowercase(),
                    Binding {
                        live,
                        value: numeric,
                    },
                );
                if let Some(sym) = live {
                    self.defaults.insert(sym.0, numeric);
                }
            }
            for body_line in &def.body {
                let lower = body_line.text.trim_start().to_ascii_lowercase();
                if lower.starts_with(".param") {
                    let rest = body_line.text.trim_start()[".param".len()..].trim();
                    self.process_params(child_index, body_line.number, rest)?;
                }
            }
            for body_line in &def.body {
                let lower = body_line.text.trim_start().to_ascii_lowercase();
                if lower.starts_with(".param") {
                    continue;
                }
                if lower.starts_with(".model") {
                    self.process_model(child_index, body_line)?;
                    continue;
                }
                if lower.starts_with(".subckt") || lower.starts_with(".ends") {
                    continue;
                }
                if lower.starts_with(".ic") {
                    let rest = body_line.text.trim_start()[".ic".len()..].trim();
                    self.parse_ic(child_index, body_line.number, rest);
                    continue;
                }
                let tokens = tokenize(&body_line.text);
                if tokens.is_empty() {
                    continue;
                }
                if tokens[0].to_ascii_lowercase().starts_with('x') {
                    self.elem_subckt(child_index, body_line.number, &tokens, depth + 1)?;
                } else {
                    self.process_element(child_index, body_line)?;
                }
            }
            Ok(())
        })();
        self.active.pop();
        self.models.pop();
        self.scopes.pop();
        result
    }
}

// ----------------------------------------------------------------------
// Expression parser
// ----------------------------------------------------------------------

const ADD_BP: u8 = 10;
const MUL_BP: u8 = 20;
const UNARY_BP: u8 = 30;
const POW_BP: u8 = 40;

/// An expression together with its statically-known value and whether it
/// depends on a live (differentiable) parameter.
#[derive(Clone, Copy, Debug)]
struct ExprVal {
    expr: ExprId,
    numeric: Option<f64>,
    live: bool,
    /// Set when the expression is exactly one live parameter symbol, so the
    /// netlist keeps `ElemValue::Sym` (the differentiable sizing fast path).
    sym: Option<SymbolId>,
}

impl ExprVal {
    fn constant(arena: &Arena, value: f64) -> Self {
        Self {
            expr: number_expr(arena, value),
            numeric: Some(value),
            live: false,
            sym: None,
        }
    }

    fn live(expr: ExprId, numeric: Option<f64>) -> Self {
        Self {
            expr,
            numeric,
            live: true,
            sym: None,
        }
    }

    fn symbolic(sym: SymbolId, expr: ExprId, numeric: Option<f64>) -> Self {
        Self {
            expr,
            numeric,
            live: true,
            sym: Some(sym),
        }
    }

    /// Coerces the value to a netlist element value.
    fn into_elem(self) -> crate::netlist::ElemValue {
        if !self.live {
            if let Some(value) = self.numeric {
                return crate::netlist::ElemValue::Numeric(value);
            }
        }
        if let Some(sym) = self.sym {
            return crate::netlist::ElemValue::Sym(sym);
        }
        crate::netlist::ElemValue::Expr(self.expr)
    }

    fn combine(self, arena: &Arena, other: ExprVal, op: u8) -> Self {
        let rk = RegionKind::Base;
        let numeric = self.numeric.zip(other.numeric).map(|(x, y)| match op {
            b'+' => x + y,
            b'-' => x - y,
            b'*' => x * y,
            b'/' => x / y,
            b'^' => x.powf(y),
            _ => f64::NAN,
        });
        let expr = match op {
            b'+' => arena.add(rk, &[self.expr, other.expr]),
            b'-' => arena.sub(rk, self.expr, other.expr),
            b'*' => arena.mul(rk, &[self.expr, other.expr]),
            b'/' => {
                let inv = arena.int(rk, -1);
                arena.mul(rk, &[self.expr, arena.pow(rk, other.expr, inv)])
            }
            b'^' => arena.pow(rk, self.expr, other.expr),
            _ => self.expr,
        };
        Self {
            expr,
            numeric,
            live: self.live || other.live,
            sym: None,
        }
    }

    fn neg(self, arena: &Arena) -> Self {
        let rk = RegionKind::Base;
        Self {
            expr: arena.mul(rk, &[arena.int(rk, -1), self.expr]),
            numeric: self.numeric.map(|v| -v),
            live: self.live,
            sym: None,
        }
    }
}

struct ExprParser<'a> {
    arena: &'a Arena,
    scope: &'a Scope,
    promoted: &'a HashMap<String, SymbolId>,
    ports: Option<&'a HashMap<(NodeId, NodeId), usize>>,
    time: Option<SymbolId>,
    src: &'a [u8],
    pos: usize,
}

impl ExprParser<'_> {
    fn parse_all(&mut self) -> Result<ExprVal, String> {
        let value = self.parse_bp(0)?;
        self.skip_ws();
        if self.pos < self.src.len() {
            return Err(format!(
                "unexpected '{}' at offset {}",
                self.src[self.pos] as char, self.pos
            ));
        }
        Ok(value)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_bp(&mut self, min_bp: u8) -> Result<ExprVal, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            self.skip_ws();
            let Some(op) = self.peek() else { break };
            let (bp, right) = match op {
                b'+' | b'-' => (ADD_BP, false),
                b'*' | b'/' => (MUL_BP, false),
                b'^' => (POW_BP, true),
                _ => break,
            };
            if bp < min_bp {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_bp(if right { bp } else { bp + 1 })?;
            lhs = lhs.combine(self.arena, rhs, op);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<ExprVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_bp(UNARY_BP)
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(self.parse_bp(UNARY_BP)?.neg(self.arena))
            }
            _ => self.parse_atom(),
        }
    }

    fn parse_atom(&mut self) -> Result<ExprVal, String> {
        self.skip_ws();
        let Some(byte) = self.peek() else {
            return Err("unexpected end of expression".into());
        };
        if byte == b'(' {
            self.pos += 1;
            let value = self.parse_bp(0)?;
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err("missing ')'".into());
            }
            self.pos += 1;
            return Ok(value);
        }
        if byte.is_ascii_digit() || byte == b'.' {
            return self.parse_number();
        }
        if byte.is_ascii_alphabetic() || byte == b'_' {
            return self.parse_identifier();
        }
        Err(format!("unexpected '{}'", byte as char))
    }

    fn parse_number(&mut self) -> Result<ExprVal, String> {
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_alphanumeric() || b == b'.' || b == b'+' || b == b'-' {
                if (b == b'+' || b == b'-')
                    && self.pos > start
                    && !(self.src[self.pos - 1] == b'e' || self.src[self.pos - 1] == b'E')
                {
                    break;
                }
                self.pos += 1;
            } else {
                break;
            }
        }
        let token = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
        let value = parse_engineering(token).ok_or_else(|| format!("'{token}' is not a number"))?;
        Ok(ExprVal::constant(self.arena, value))
    }

    fn parse_identifier(&mut self) -> Result<ExprVal, String> {
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b':' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let name = std::str::from_utf8(&self.src[start..self.pos])
            .unwrap_or("")
            .to_ascii_lowercase();
        self.skip_ws();
        if self.peek() == Some(b'(') {
            return self.parse_call(&name);
        }
        if name == "t" || name == "time" {
            if let Some(time) = self.time {
                return Ok(ExprVal::live(
                    self.arena.intern_sym(RegionKind::Base, time),
                    None,
                ));
            }
        }
        if name == "pi" {
            return Ok(ExprVal::constant(self.arena, std::f64::consts::PI));
        }
        if name == "e" {
            return Ok(ExprVal::constant(self.arena, std::f64::consts::E));
        }
        if let Some(binding) = self.scope.params.get(&name) {
            return Ok(match binding.live {
                Some(sym) => ExprVal::symbolic(
                    sym,
                    self.arena.intern_sym(RegionKind::Base, sym),
                    binding.value.is_finite().then_some(binding.value),
                ),
                None => ExprVal::constant(self.arena, binding.value),
            });
        }
        if let Some(&sym) = self.promoted.get(&name) {
            return Ok(ExprVal::symbolic(
                sym,
                self.arena.intern_sym(RegionKind::Base, sym),
                self.scope
                    .params
                    .get(&name)
                    .map(|b| b.value)
                    .filter(|v| v.is_finite()),
            ));
        }
        Err(format!("unknown parameter '{name}'"))
    }

    fn parse_call(&mut self, name: &str) -> Result<ExprVal, String> {
        // caller leaves `pos` on '('
        self.pos += 1;
        if name == "v" {
            let ports = self
                .ports
                .ok_or_else(|| "V(...) is only valid inside a device expression".to_string())?;
            let first = self.parse_raw_name()?;
            self.skip_ws();
            let second = if self.peek() == Some(b',') {
                self.pos += 1;
                self.parse_raw_name()?
            } else {
                "0".to_string()
            };
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err("missing ')' after V(...)".into());
            }
            self.pos += 1;
            let node = |this: &Self, raw: &str| -> NodeId {
                if raw == "0" || raw.eq_ignore_ascii_case("gnd") {
                    GND
                } else {
                    this.scope
                        .nodes
                        .get(&raw.to_ascii_lowercase())
                        .copied()
                        .unwrap_or(GND)
                }
            };
            let a = node(self, &first);
            let b = node(self, &second);
            let (index, sign) = if let Some(&index) = ports.get(&(a, b)) {
                (index, 1.0)
            } else if let Some(&index) = ports.get(&(b, a)) {
                (index, -1.0)
            } else {
                return Err(format!("V({first},{second}) was not resolved"));
            };
            let sym = self.arena.symbol(&format!("__zym_dc_port_{index}"));
            let expr = self.arena.intern_sym(RegionKind::Base, sym);
            let expr = if sign < 0.0 {
                self.arena.mul(
                    RegionKind::Base,
                    &[self.arena.int(RegionKind::Base, -1), expr],
                )
            } else {
                expr
            };
            return Ok(ExprVal::live(expr, None));
        }
        let arg = self.parse_bp(0)?;
        self.skip_ws();
        let second = if self.peek() == Some(b',') {
            self.pos += 1;
            Some(self.parse_bp(0)?)
        } else {
            None
        };
        self.skip_ws();
        if self.peek() != Some(b')') {
            return Err(format!("missing ')' after {name}(...)"));
        }
        self.pos += 1;
        let rk = RegionKind::Base;
        let mut live = arg.live || second.map(|s| s.live).unwrap_or(false);
        let numeric = match (name, second) {
            ("pow", Some(y)) => arg.numeric.zip(y.numeric).map(|(x, y)| x.powf(y)),
            _ => arg.numeric.and_then(|x| {
                Some(match name {
                    "exp" => x.exp(),
                    "ln" | "log" => x.ln(),
                    "log10" | "lg" => x.log10(),
                    "sqrt" => x.sqrt(),
                    "sin" => x.sin(),
                    "cos" => x.cos(),
                    "tan" => x.tan(),
                    "sinh" => x.sinh(),
                    "cosh" => x.cosh(),
                    "tanh" => x.tanh(),
                    "asin" => x.asin(),
                    "atan" => x.atan(),
                    "abs" => x.abs(),
                    _ => return None,
                })
            }),
        };
        let expr = match (name, second) {
            ("exp", _) => self.arena.intern_fun(rk, FunKind::Exp, &[arg.expr]),
            ("ln" | "log", _) => self.arena.intern_fun(rk, FunKind::Log, &[arg.expr]),
            ("log10" | "lg", _) => {
                let ln = self.arena.intern_fun(rk, FunKind::Log, &[arg.expr]);
                let ten = number_expr(self.arena, 10.0);
                self.arena
                    .mul(rk, &[ln, self.arena.pow(rk, ten, self.arena.int(rk, -1))])
            }
            ("sqrt", _) => self.arena.intern_fun(rk, FunKind::Sqrt, &[arg.expr]),
            ("sin", _) => self.arena.intern_fun(rk, FunKind::Sin, &[arg.expr]),
            ("cos", _) => self.arena.intern_fun(rk, FunKind::Cos, &[arg.expr]),
            ("tan", _) => self.arena.intern_fun(rk, FunKind::Tan, &[arg.expr]),
            ("sinh", _) => self.arena.intern_fun(rk, FunKind::Sinh, &[arg.expr]),
            ("cosh", _) => self.arena.intern_fun(rk, FunKind::Cosh, &[arg.expr]),
            ("tanh", _) => self.arena.intern_fun(rk, FunKind::Tanh, &[arg.expr]),
            ("asin", _) => self.arena.intern_fun(rk, FunKind::Asin, &[arg.expr]),
            ("atan", _) => self.arena.intern_fun(rk, FunKind::Atan, &[arg.expr]),
            ("abs", _) => self.arena.intern_fun(rk, FunKind::Abs, &[arg.expr]),
            ("pow", Some(y)) => self.arena.pow(rk, arg.expr, y.expr),
            _ => return Err(format!("unknown function '{name}'")),
        };
        if ![
            "exp", "ln", "log", "log10", "lg", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh",
            "asin", "atan", "abs", "pow",
        ]
        .contains(&name)
        {
            live = true;
        }
        Ok(ExprVal {
            expr,
            numeric,
            live,
            sym: None,
        })
    }

    fn parse_raw_name(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b':' || b == b'.' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err("expected a node name".into());
        }
        Ok(std::str::from_utf8(&self.src[start..self.pos])
            .unwrap_or("")
            .to_string())
    }
}

/// Extracts `V(a)` / `V(a,b)` probe node names from a behavioral source body.
fn scan_voltage_probes(text: &str) -> Vec<(String, String)> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'v' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                j += 1;
                let start = j;
                while j < bytes.len() && bytes[j] != b')' {
                    j += 1;
                }
                let inner = &text[start..j.min(text.len())];
                let mut parts = inner.split(',').map(|s| s.trim().to_string());
                let a = parts.next().unwrap_or_default();
                let b = parts.next().unwrap_or_else(|| "0".to_string());
                if !a.is_empty() {
                    out.push((a, b));
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Constant expression with an exact rational fast path.
fn number_expr(arena: &Arena, value: f64) -> ExprId {
    if value.is_finite() {
        if let Some((num, den)) = crate::netlist::rationalize_f64(value) {
            if num.abs() <= i64::MAX as i128 && den > 0 && den <= i64::MAX as i128 {
                let approx = num as f64 / den as f64;
                if (approx - value).abs() <= value.abs().max(1e-300) * 1e-15 {
                    return arena.rat(RegionKind::Base, num as i64, den as i64);
                }
            }
        }
    }
    arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, value.to_bits()),
        &[],
    )
}

fn paren_depth(text: &str) -> i32 {
    let mut depth = 0i32;
    for ch in text.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
    }
    depth
}

fn waveform_keyword(lower: &str) -> Option<&'static str> {
    let open = lower.find('(');
    let head = open.map(|i| &lower[..i]).unwrap_or(lower).trim();
    match head {
        "pulse" => Some("pulse"),
        "sin" => Some("sin"),
        "exp" => Some("exp"),
        "pwl" => Some("pwl"),
        _ => None,
    }
}
