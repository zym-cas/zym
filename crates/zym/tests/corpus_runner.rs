//! Offline golden-corpus round-trip runner.
//!
//! This integration test replays the frozen corpus under
//! `crates/zym/tests/corpus_data/*.jsonl` against Zym and verifies every case
//! with the verification mode pinned in the record.  It is deliberately
//! dependency-free apart from `zym` itself: the JSONL and TOML subset needed by
//! the corpus is parsed by the small hand-written parsers below, so the runner
//! needs no `serde`, no `toml` crate, and no process spawning.
//!
//! * [`corpus_roundtrip`] is the real integration test.  A missing corpus
//!   directory, a corpus directory with no `*.jsonl` files, a duplicate case id,
//!   or an `xfail.toml` entry naming an unknown case is a hard failure.
//! * Every agreed / single-oracle case must pass.  A failure that has an honest
//!   `xfail.toml` entry is counted as `xfail`; a case in `xfail.toml` that
//!   passes is an `xpass` and fails the run.  Disputed cases are logged and
//!   never fail the run.
//! * The unit tests at the bottom exercise the parsers and all six validators
//!   against embedded JSON fixtures, so the runner can be developed before the
//!   frozen corpus exists.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use zym::mp::{dps_to_prec, BigComplex, BigFloat};
use zym::raw::zym_core::{Assumptions, Coeff8, Predicate, RegionKind, Tri};
use zym::raw::zym_poly::{MPoly, Ordering as PolyOrdering};
use zym::raw::{zym_factor, zym_linalg, zym_poly};
use zym::{Context, Expr, LimitDir, Matrix, MonomialOrder};

// ---------------------------------------------------------------------------
// Frozen schema constants
// ---------------------------------------------------------------------------

const DOMAINS: &[&str] = &[
    "poly",
    "factor",
    "gcd",
    "resultant",
    "linalg",
    "simplify",
    "trig",
    "diff",
    "series",
    "limit",
    "integrate",
    "sum",
    "solve",
    "groebner",
    "assumptions",
    "nroots",
];

/// The frozen corpus is exactly these files; losing one must fail the gate
/// rather than silently shrinking the domain coverage.
const CORPUS_FILES: &[&str] = &[
    "assumptions.jsonl",
    "diff.jsonl",
    "factor.jsonl",
    "gcd.jsonl",
    "groebner.jsonl",
    "integrate.jsonl",
    "limit.jsonl",
    "linalg.jsonl",
    "nroots.jsonl",
    "poly.jsonl",
    "resultant.jsonl",
    "series.jsonl",
    "simplify.jsonl",
    "solve.jsonl",
    "sum.jsonl",
    "trig.jsonl",
];

/// `benchmarks/compare/oracle_harvest/stats.json` pins the frozen total; a
/// subset of files or a truncated file must not pass.  The corpus grew from
/// 1302 to 1357 records when the extra curated edge-case suite landed, so
/// this constant tracks the current frozen total.
const EXPECTED_CASE_COUNT: usize = 1357;

const OPS: &[&str] = &[
    "expand",
    "cancel",
    "factor",
    "factor_list",
    "gcd",
    "resultant",
    "simplify",
    "trigsimp",
    "fu",
    "powsimp",
    "radsimp",
    "sqrtdenest",
    "diff",
    "series",
    "limit",
    "integrate",
    "definite_integrate",
    "sum",
    "solve",
    "roots",
    "nroots",
    "groebner",
    "det",
    "solve_linear",
    "hnf",
    "snf",
    "ask",
];

const VERIFY_MODES: &[&str] = &[
    "exact_canonical",
    "multiset_up_to_unit",
    "equiv_with_probes",
    "antiderivative_with_probes",
    "reduced_groebner",
    "mp_numeric",
];

const CONSENSUS: &[&str] = &["agreed", "single_oracle", "disputed"];

const XFAIL_REASONS: &[&str] = &["bug", "unsupported_op", "timeout", "branch_cut"];

// ---------------------------------------------------------------------------
// Minimal JSON parser
// ---------------------------------------------------------------------------

/// One JSON value.  Numbers are held as `f64`: the corpus only uses them for
/// IEEE-754 probe points and small integer counts.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(value) => Some(*value),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Number(value)
                if value.is_finite()
                    && *value >= 0.0
                    && value.fract() == 0.0
                    && *value <= usize::MAX as f64 =>
            {
                Some(*value as usize)
            }
            _ => None,
        }
    }
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
}

impl JsonParser {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            pos: 0,
        }
    }

    fn error<T>(&self, message: impl Into<String>) -> Result<T, String> {
        Err(format!("json at char {}: {}", self.pos, message.into()))
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), String> {
        match self.bump() {
            Some(ch) if ch == expected => Ok(()),
            Some(ch) => self.error(format!("expected `{expected}`, found `{ch}`")),
            None => self.error(format!("expected `{expected}`, found end of input")),
        }
    }

    fn parse_document(&mut self) -> Result<Json, String> {
        self.skip_ws();
        let value = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.chars.len() {
            return self.error("trailing characters after the top-level value");
        }
        Ok(value)
    }

    fn parse_value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 128 {
            return self.error("nesting deeper than 128 levels");
        }
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_object(depth),
            Some('[') => self.parse_array(depth),
            Some('"') => Ok(Json::String(self.parse_string()?)),
            Some('t') => {
                self.parse_literal("true")?;
                Ok(Json::Bool(true))
            }
            Some('f') => {
                self.parse_literal("false")?;
                Ok(Json::Bool(false))
            }
            Some('n') => {
                self.parse_literal("null")?;
                Ok(Json::Null)
            }
            Some('-' | '0'..='9') => self.parse_number(),
            Some(ch) => self.error(format!("unexpected character `{ch}`")),
            None => self.error("unexpected end of input"),
        }
    }

    fn parse_literal(&mut self, literal: &str) -> Result<(), String> {
        for expected in literal.chars() {
            match self.bump() {
                Some(ch) if ch == expected => {}
                _ => return self.error(format!("expected literal `{literal}`")),
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, depth: usize) -> Result<Json, String> {
        self.expect('{')?;
        self.skip_ws();
        let mut entries: Vec<(String, Json)> = Vec::new();
        if matches!(self.peek(), Some('}')) {
            self.bump();
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            if !matches!(self.peek(), Some('"')) {
                return self.error("object keys must be strings");
            }
            let key = self.parse_string()?;
            if entries.iter().any(|(existing, _)| existing == &key) {
                return self.error(format!("duplicate object key `{key}`"));
            }
            self.skip_ws();
            self.expect(':')?;
            let value = self.parse_value(depth + 1)?;
            entries.push((key, value));
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some('}') => break,
                Some(ch) => return self.error(format!("expected `,` or `}}`, found `{ch}`")),
                None => return self.error("unterminated object"),
            }
        }
        Ok(Json::Object(entries))
    }

    fn parse_array(&mut self, depth: usize) -> Result<Json, String> {
        self.expect('[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if matches!(self.peek(), Some(']')) {
            self.bump();
            return Ok(Json::Array(items));
        }
        loop {
            let value = self.parse_value(depth + 1)?;
            items.push(value);
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some(']') => break,
                Some(ch) => return self.error(format!("expected `,` or `]`, found `{ch}`")),
                None => return self.error("unterminated array"),
            }
        }
        Ok(Json::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            let ch = match self.bump() {
                Some(ch) => ch,
                None => return self.error("unterminated string"),
            };
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let escape = match self.bump() {
                        Some(ch) => ch,
                        None => return self.error("unterminated escape"),
                    };
                    match escape {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let code = self.parse_hex4()?;
                            let scalar = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bump() != Some('\\') || self.bump() != Some('u') {
                                    return self.error("unpaired high surrogate");
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return self.error("invalid low surrogate");
                                }
                                0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return self.error("unpaired low surrogate");
                            } else {
                                code
                            };
                            match char::from_u32(scalar) {
                                Some(ch) => out.push(ch),
                                None => return self.error("invalid unicode scalar"),
                            }
                        }
                        other => return self.error(format!("unknown escape `\\{other}`")),
                    }
                }
                ch if (ch as u32) < 0x20 => {
                    return self.error("unescaped control character in string")
                }
                other => out.push(other),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut text = String::new();
        for _ in 0..4 {
            match self.bump() {
                Some(ch) if ch.is_ascii_hexdigit() => text.push(ch),
                _ => return self.error("expected four hexadecimal digits"),
            }
        }
        u32::from_str_radix(&text, 16).map_err(|_| "bad unicode escape".to_string())
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if matches!(self.peek(), Some('-')) {
            self.pos += 1;
        }
        match self.peek() {
            Some('0') => {
                self.pos += 1;
            }
            Some('1'..='9') => {
                while matches!(self.peek(), Some('0'..='9')) {
                    self.pos += 1;
                }
            }
            _ => return self.error("expected a digit"),
        }
        if matches!(self.peek(), Some('.')) {
            self.pos += 1;
            if !matches!(self.peek(), Some('0'..='9')) {
                return self.error("expected a digit after the decimal point");
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some('0'..='9')) {
                return self.error("expected a digit in the exponent");
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.pos += 1;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        let value: f64 = text
            .parse()
            .map_err(|_| format!("invalid number `{text}`"))?;
        if !value.is_finite() {
            return self.error(format!("non-finite number `{text}`"));
        }
        Ok(Json::Number(value))
    }
}

fn parse_json(text: &str) -> Result<Json, String> {
    JsonParser::new(text).parse_document()
}

// ---------------------------------------------------------------------------
// Minimal TOML parser for `[[case]]` tables with string fields
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct XfailEntry {
    id: String,
    reason: String,
    evidence: String,
}

/// Parses the small TOML subset used by `xfail.toml`:
///
/// ```toml
/// # comment
/// [[case]]
/// id = "..."
/// reason = "bug"                               # bug | unsupported_op | timeout | branch_cut
/// evidence = "..."
/// ```
///
/// Only `[[case]]` tables and quoted string fields are accepted; anything else
/// is a hard error so a typo cannot silently disable expected-failure
/// accounting.
fn parse_xfail(text: &str) -> Result<Vec<XfailEntry>, String> {
    let mut entries = Vec::new();
    let mut current: Option<(usize, HashMap<String, String>)> = None;

    fn flush(
        current: &mut Option<(usize, HashMap<String, String>)>,
        entries: &mut Vec<XfailEntry>,
    ) -> Result<(), String> {
        let Some((line, fields)) = current.take() else {
            return Ok(());
        };
        let id = fields
            .get("id")
            .cloned()
            .ok_or_else(|| format!("xfail.toml:{}: [[case]] is missing `id`", line))?;
        let reason = fields
            .get("reason")
            .cloned()
            .ok_or_else(|| format!("xfail.toml:{}: case `{id}` is missing `reason`", line))?;
        let evidence = fields
            .get("evidence")
            .cloned()
            .ok_or_else(|| format!("xfail.toml:{}: case `{id}` is missing `evidence`", line))?;
        if !XFAIL_REASONS.contains(&reason.as_str()) {
            return Err(format!(
                "xfail.toml:{}: case `{id}` has reason `{reason}`; expected one of {:?}",
                line, XFAIL_REASONS
            ));
        }
        if evidence.trim().is_empty() {
            return Err(format!(
                "xfail.toml:{}: case `{id}` has empty `evidence`",
                line
            ));
        }
        entries.push(XfailEntry {
            id,
            reason,
            evidence,
        });
        Ok(())
    }

    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let without_comment = strip_toml_comment(raw_line);
        let line = without_comment.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") {
            if line != "[[case]]" {
                return Err(format!(
                    "xfail.toml:{line_no}: unsupported table `{line}`; only `[[case]]` is allowed"
                ));
            }
            flush(&mut current, &mut entries)?;
            current = Some((line_no, HashMap::new()));
            continue;
        }
        if line.starts_with('[') {
            return Err(format!(
                "xfail.toml:{line_no}: unsupported table header `{line}`"
            ));
        }
        let Some((raw_key, raw_value)) = split_unquoted_once(line, '=') else {
            return Err(format!(
                "xfail.toml:{line_no}: expected `key = \"value\"`, found `{line}`"
            ));
        };
        let key = raw_key.trim();
        if key.is_empty()
            || !key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!("xfail.toml:{line_no}: invalid key `{key}`"));
        }
        let Some((table_line, fields)) = current.as_mut() else {
            return Err(format!(
                "xfail.toml:{line_no}: key `{key}` appears before any `[[case]]` table"
            ));
        };
        if !matches!(key, "id" | "reason" | "evidence") {
            return Err(format!(
                "xfail.toml:{line_no}: unknown key `{key}` in a `[[case]]` table"
            ));
        }
        if fields.contains_key(key) {
            return Err(format!(
                "xfail.toml:{line_no}: duplicate key `{key}` in the table starting at line {table_line}"
            ));
        }
        let value = parse_toml_string(raw_value.trim())
            .map_err(|message| format!("xfail.toml:{line_no}: {message}"))?;
        fields.insert(key.to_string(), value);
    }
    flush(&mut current, &mut entries)?;
    Ok(entries)
}

/// Truncates a TOML line at the first `#` that is not inside a quoted string.
fn strip_toml_comment(line: &str) -> String {
    let mut out = String::new();
    let mut double = false;
    let mut single = false;
    let mut escaped = false;
    for ch in line.chars() {
        if double {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                double = false;
            }
        } else if single {
            out.push(ch);
            if ch == '\'' {
                single = false;
            }
        } else {
            match ch {
                '"' => {
                    double = true;
                    out.push(ch);
                }
                '\'' => {
                    single = true;
                    out.push(ch);
                }
                '#' => break,
                _ => out.push(ch),
            }
        }
    }
    out
}

fn split_unquoted_once(text: &str, needle: char) -> Option<(&str, &str)> {
    let mut double = false;
    let mut single = false;
    let mut escaped = false;
    for (idx, ch) in text.char_indices() {
        if double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                double = false;
            }
        } else if single {
            if ch == '\'' {
                single = false;
            }
        } else {
            match ch {
                '"' => double = true,
                '\'' => single = true,
                _ if ch == needle => return Some((&text[..idx], &text[idx + ch.len_utf8()..])),
                _ => {}
            }
        }
    }
    None
}

fn parse_toml_string(text: &str) -> Result<String, String> {
    let mut chars = text.chars();
    let quote = match chars.next() {
        Some(ch @ ('"' | '\'')) => ch,
        _ => return Err("values must be quoted strings".to_string()),
    };
    let mut out = String::new();
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if quote == '"' {
            if escaped {
                escaped = false;
                match ch {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut hex = String::new();
                        for _ in 0..4 {
                            match chars.next() {
                                Some(c) if c.is_ascii_hexdigit() => hex.push(c),
                                _ => return Err("bad \\u escape".to_string()),
                            }
                        }
                        let code = u32::from_str_radix(&hex, 16)
                            .map_err(|_| "bad \\u escape".to_string())?;
                        match char::from_u32(code) {
                            Some(ch) => out.push(ch),
                            None => return Err("bad unicode scalar".to_string()),
                        }
                    }
                    other => return Err(format!("unknown escape `\\{other}`")),
                }
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                if chars.next().is_some() {
                    return Err("trailing characters after the quoted value".to_string());
                }
                return Ok(out);
            } else {
                out.push(ch);
            }
        } else if ch == '\'' {
            if chars.next().is_some() {
                return Err("trailing characters after the quoted value".to_string());
            }
            return Ok(out);
        } else {
            out.push(ch);
        }
    }
    Err("unterminated string".to_string())
}

// ---------------------------------------------------------------------------
// Corpus records
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum ProbePoint {
    /// One point for the single free symbol of the expected result.
    Single([f64; 2]),
    /// One point per named symbol (`x`, `n`, ...).
    Named(Vec<(String, [f64; 2])>),
}

#[derive(Clone, Debug, PartialEq)]
struct Probe {
    point: ProbePoint,
    value: Option<[f64; 2]>,
    value_mp: Option<String>,
}

#[derive(Clone, Debug)]
struct Case {
    id: String,
    domain: String,
    source: String,
    op: String,
    inputs: Json,
    verify_mode: String,
    oracles: Json,
    consensus: String,
    expected: Option<Json>,
    probes: Vec<Probe>,
    tier: String,
    origin: String,
}

impl Case {
    fn input(&self, key: &str) -> Option<&Json> {
        self.inputs.get(key)
    }

    fn input_str(&self, key: &str) -> Result<&str, String> {
        match self.input(key) {
            Some(Json::String(text)) => Ok(text),
            Some(_) => Err(self.err(format!("input `{key}` must be a string"))),
            None => Err(self.err(format!("missing input `{key}`"))),
        }
    }

    fn opt_input_str(&self, key: &str) -> Result<Option<&str>, String> {
        match self.input(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::String(text)) => Ok(Some(text)),
            Some(_) => Err(self.err(format!("input `{key}` must be a string"))),
        }
    }

    fn input_usize(&self, key: &str) -> Result<usize, String> {
        match self.input(key) {
            Some(value) => value
                .as_usize()
                .ok_or_else(|| self.err(format!("input `{key}` must be a non-negative integer"))),
            None => Err(self.err(format!("missing input `{key}`"))),
        }
    }

    fn input_str_list(&self, key: &str) -> Result<Vec<String>, String> {
        let items = self
            .input(key)
            .and_then(Json::as_array)
            .ok_or_else(|| self.err(format!("input `{key}` must be an array of strings")))?;
        items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| self.err(format!("input `{key}` entries must be strings")))
            })
            .collect()
    }

    fn err(&self, message: impl Into<String>) -> String {
        format!("{} ({}): {}", self.id, self.origin, message.into())
    }
}

fn parse_probe(value: &Json, case_origin: &str) -> Result<Probe, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("{case_origin}: probe must be an object"))?;
    let has_z = object.iter().any(|(key, _)| key == "z");
    let has_subs = object.iter().any(|(key, _)| key == "subs");
    let point = if has_z && !has_subs {
        let raw = value
            .get("z")
            .ok_or_else(|| format!("{case_origin}: probe missing `z`"))?;
        ProbePoint::Single(parse_point(raw, case_origin, "z")?)
    } else if has_subs && !has_z {
        let raw = value
            .get("subs")
            .ok_or_else(|| format!("{case_origin}: probe missing `subs`"))?;
        let entries = raw
            .as_object()
            .ok_or_else(|| format!("{case_origin}: `subs` must be an object"))?;
        if entries.is_empty() {
            return Err(format!(
                "{case_origin}: `subs` must name at least one symbol"
            ));
        }
        let mut points = Vec::with_capacity(entries.len());
        let mut seen = HashSet::new();
        for (name, value) in entries {
            if !seen.insert(name.clone()) {
                return Err(format!("{case_origin}: duplicate probe symbol `{name}`"));
            }
            points.push((name.clone(), parse_point(value, case_origin, "subs")?));
        }
        points.sort_by(|a, b| a.0.cmp(&b.0));
        ProbePoint::Named(points)
    } else if has_z {
        return Err(format!(
            "{case_origin}: probe must use exactly one of `z` or `subs`"
        ));
    } else {
        return Err(format!("{case_origin}: probe must contain `z` or `subs`"));
    };

    let reference = match value.get("value") {
        None | Some(Json::Null) => None,
        Some(raw) => Some(parse_point(raw, case_origin, "value")?),
    };
    let value_mp = match value.get("value_mp") {
        None | Some(Json::Null) => None,
        Some(Json::String(text)) => Some(text.clone()),
        Some(_) => return Err(format!("{case_origin}: probe `value_mp` must be a string")),
    };
    Ok(Probe {
        point,
        value: reference,
        value_mp,
    })
}

fn parse_point(value: &Json, origin: &str, what: &str) -> Result<[f64; 2], String> {
    let items = value
        .as_array()
        .ok_or_else(|| format!("{origin}: `{what}` must be a two-element number array"))?;
    if items.len() != 2 {
        return Err(format!(
            "{origin}: `{what}` must have exactly two elements, found {}",
            items.len()
        ));
    }
    let re = items[0]
        .as_f64()
        .ok_or_else(|| format!("{origin}: `{what}` components must be numbers"))?;
    let im = items[1]
        .as_f64()
        .ok_or_else(|| format!("{origin}: `{what}` components must be numbers"))?;
    if !re.is_finite() || !im.is_finite() {
        return Err(format!("{origin}: `{what}` components must be finite"));
    }
    Ok([re, im])
}

fn parse_case(value: &Json, origin: &str) -> Result<Case, String> {
    let _ = value
        .as_object()
        .ok_or_else(|| format!("{origin}: case record must be a JSON object"))?;
    let take_str = |key: &str| -> Result<String, String> {
        value
            .get(key)
            .and_then(Json::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{origin}: missing string field `{key}`"))
    };
    let id = take_str("id")?;
    if id.trim().is_empty() {
        return Err(format!("{origin}: `id` must not be empty"));
    }
    let domain = take_str("domain")?;
    if !DOMAINS.contains(&domain.as_str()) {
        return Err(format!("{origin}: unknown domain `{domain}`"));
    }
    let op = take_str("op")?;
    if !OPS.contains(&op.as_str()) {
        return Err(format!("{origin}: unknown op `{op}`"));
    }
    let verify_mode = take_str("verify_mode")?;
    if !VERIFY_MODES.contains(&verify_mode.as_str()) {
        return Err(format!("{origin}: unknown verify mode `{verify_mode}`"));
    }
    let consensus = take_str("consensus")?;
    if !CONSENSUS.contains(&consensus.as_str()) {
        return Err(format!("{origin}: unknown consensus `{consensus}`"));
    }
    let tier = take_str("tier")?;
    if tier != "core" && tier != "frontier" {
        return Err(format!("{origin}: unknown tier `{tier}`"));
    }
    let source = value
        .get("source")
        .and_then(Json::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("{origin}: missing string field `source`"))?;

    let inputs = value
        .get("inputs")
        .cloned()
        .ok_or_else(|| format!("{origin}: missing `inputs` object"))?;
    if inputs.as_object().is_none() {
        return Err(format!("{origin}: `inputs` must be an object"));
    }
    let oracles = match value.get("oracles") {
        Some(raw) => {
            if raw.as_object().is_none() {
                return Err(format!("{origin}: `oracles` must be an object"));
            }
            raw.clone()
        }
        None => Json::Object(Vec::new()),
    };
    let expected = match value.get("expected") {
        None | Some(Json::Null) => None,
        Some(raw) => {
            if raw.as_object().is_none() {
                return Err(format!("{origin}: `expected` must be an object or null"));
            }
            Some(raw.clone())
        }
    };
    match consensus.as_str() {
        "agreed" | "single_oracle" if expected.is_none() => {
            return Err(format!(
                "{origin}: consensus `{consensus}` requires a non-null `expected`"
            ));
        }
        "disputed" if expected.is_some() => {
            return Err(format!(
                "{origin}: disputed cases must carry `expected: null` (they are never frozen)"
            ));
        }
        _ => {}
    }

    let probes = match value.get("probes") {
        None => Vec::new(),
        Some(raw) => {
            let items = raw
                .as_array()
                .ok_or_else(|| format!("{origin}: `probes` must be an array"))?;
            items
                .iter()
                .map(|item| parse_probe(item, origin))
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok(Case {
        id,
        domain,
        source,
        op,
        inputs,
        verify_mode,
        oracles,
        consensus,
        expected,
        probes,
        tier,
        origin: origin.to_string(),
    })
}

fn parse_jsonl(text: &str, file: &str) -> Result<Vec<Case>, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut cases = Vec::new();
    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let origin = format!("{file}:{line_no}");
        let value = parse_json(line).map_err(|message| format!("{origin}: {message}"))?;
        cases.push(parse_case(&value, &origin)?);
    }
    Ok(cases)
}

// ---------------------------------------------------------------------------
// Corpus loading
// ---------------------------------------------------------------------------

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("corpus_data")
}

fn load_corpus_from(dir: &Path) -> Result<(Vec<Case>, Vec<XfailEntry>), String> {
    let dir_meta = fs::symlink_metadata(dir).map_err(|error| {
        format!(
            "corpus directory `{}` does not exist or cannot be inspected (hard failure: the frozen corpus is required): {error}",
            dir.display()
        )
    })?;
    if dir_meta.file_type().is_symlink() {
        return Err(format!(
            "corpus directory `{}` must not be a symlink (reads are confined to CARGO_MANIFEST_DIR)",
            dir.display()
        ));
    }
    if !dir.is_dir() {
        return Err(format!(
            "corpus path `{}` is not a directory (hard failure: the frozen corpus is required)",
            dir.display()
        ));
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)
        .map_err(|error| format!("cannot read corpus directory `{}`: {error}", dir.display()))?
    {
        let entry =
            entry.map_err(|error| format!("cannot read a corpus directory entry: {error}"))?;
        let file_type = entry
            .file_type()
            .map_err(|error| format!("cannot stat `{}`: {error}", entry.path().display()))?;
        // Skip symlinks: the runner reads only files that live directly in the
        // corpus directory.
        if !file_type.is_file() || file_type.is_symlink() {
            continue;
        }
        if entry.path().extension().and_then(|ext| ext.to_str()) == Some("jsonl") {
            files.push(entry.path());
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!(
            "corpus directory `{}` contains no `*.jsonl` files (hard failure)",
            dir.display()
        ));
    }
    let names: Vec<&str> = files
        .iter()
        .filter_map(|path| path.file_name().and_then(|name| name.to_str()))
        .collect();
    let missing: Vec<&str> = CORPUS_FILES
        .iter()
        .copied()
        .filter(|name| !names.contains(name))
        .collect();
    let unexpected: Vec<&str> = names
        .iter()
        .copied()
        .filter(|name| !CORPUS_FILES.contains(name))
        .collect();
    if !missing.is_empty() || !unexpected.is_empty() {
        return Err(format!(
            "corpus directory `{}` does not match the frozen manifest: missing {:?}, unexpected {:?} (hard failure)",
            dir.display(),
            missing,
            unexpected
        ));
    }

    let mut cases: Vec<Case> = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();
    for path in &files {
        let text = fs::read_to_string(path)
            .map_err(|error| format!("cannot read `{}`: {error}", path.display()))?;
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("<corpus>")
            .to_string();
        for case in parse_jsonl(&text, &file_name)? {
            if let Some(previous) = seen.insert(case.id.clone(), case.origin.clone()) {
                return Err(format!(
                    "duplicate case id `{}` in {} (already defined at {})",
                    case.id, case.origin, previous
                ));
            }
            cases.push(case);
        }
    }
    if cases.is_empty() {
        return Err(format!(
            "corpus directory `{}` defines no cases (hard failure)",
            dir.display()
        ));
    }
    if cases.len() != EXPECTED_CASE_COUNT {
        return Err(format!(
            "corpus defines {} cases but the frozen total is {} (hard failure: a file or record was lost)",
            cases.len(),
            EXPECTED_CASE_COUNT
        ));
    }

    let xfail_path = dir.join("xfail.toml");
    let xfails = match fs::symlink_metadata(&xfail_path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => {
            return Err(format!(
                "cannot inspect `{}`: {error}",
                xfail_path.display()
            ))
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "`{}` must not be a symlink (reads are confined to CARGO_MANIFEST_DIR)",
                xfail_path.display()
            ))
        }
        Ok(meta) if meta.is_file() => {
            let text = fs::read_to_string(&xfail_path)
                .map_err(|error| format!("cannot read `{}`: {error}", xfail_path.display()))?;
            parse_xfail(&text)?
        }
        Ok(_) => {
            return Err(format!(
                "`{}` exists but is not a regular file",
                xfail_path.display()
            ))
        }
    };

    let mut xfail_ids = HashSet::new();
    for entry in &xfails {
        if !xfail_ids.insert(entry.id.clone()) {
            return Err(format!(
                "xfail.toml defines case `{}` more than once",
                entry.id
            ));
        }
        if !seen.contains_key(&entry.id) {
            return Err(format!(
                "xfail.toml references unknown case id `{}` (hard error)",
                entry.id
            ));
        }
    }
    Ok((cases, xfails))
}

// ---------------------------------------------------------------------------
// Zym execution: one op per case
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum OpValue {
    Scalar(Expr),
    Vector(Vec<Expr>),
    /// Roots with multiplicities, as returned by `Expr::roots_with_multiplicity`.
    Roots(Vec<(Expr, u32)>),
    /// `factor_list` output: numeric unit and factors with multiplicities.
    Factorization(Expr, Vec<(Expr, u32)>),
    Bool(bool),
}

impl OpValue {
    fn n_ops(&self) -> Option<u64> {
        match self {
            OpValue::Scalar(expr) => Some(expr.n_ops() as u64),
            OpValue::Vector(items) => Some(items.iter().map(|item| item.n_ops() as u64).sum()),
            OpValue::Roots(items) => Some(
                items
                    .iter()
                    .map(|(root, _)| root.n_ops() as u64)
                    .sum::<u64>(),
            ),
            OpValue::Factorization(unit, factors) => Some(
                unit.n_ops() as u64
                    + factors
                        .iter()
                        .map(|(factor, _)| factor.n_ops() as u64)
                        .sum::<u64>(),
            ),
            OpValue::Bool(_) => None,
        }
    }
}

fn execute_case_value(case: &Case) -> Result<OpValue, String> {
    let ctx = Context::new();
    let got = run_op(&ctx, case)?;
    verify_case(&ctx, case, &got)?;
    Ok(got)
}

fn execute_case(case: &Case) -> Result<(), String> {
    execute_case_value(case).map(|_| ())
}

/// Per-case wall-clock budget.  Some mathematically well-posed cases send
/// Zym's integrators into non-terminating searches; without a budget a single
/// such case hangs the whole gate.  Release runs use 60 s; debug builds are
/// roughly an order of magnitude slower and get 300 s.  `ZYM_CORPUS_TIMEOUT_SECS`
/// overrides both (the runner still caps xfail(timeout) cases at 10 s).
fn case_timeout() -> Duration {
    let default = if cfg!(debug_assertions) { 300 } else { 60 };
    let seconds = std::env::var("ZYM_CORPUS_TIMEOUT_SECS")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(default);
    Duration::from_secs(seconds)
}

/// Known non-terminating cases only need to demonstrate the hang, not to burn
/// the full budget (in debug builds the default is five minutes).
fn case_budget(base: Duration, xfail: Option<&XfailEntry>) -> Duration {
    match xfail {
        Some(entry) if entry.reason == "timeout" => base.min(Duration::from_secs(10)),
        _ => base,
    }
}

/// Runs one case on a worker thread so a hang is bounded by [`case_timeout`].
/// A worker that overruns is deliberately detached: Rust cannot cancel a
/// thread, but the test binary exits (and reclaims it) once the corpus run is
/// over.  The operating system kills the abandoned thread with the process.
enum CaseOutcome {
    Ok(OpValue, Duration),
    Err(String, Duration),
    Timeout(Duration),
}

fn execute_case_guarded(case: &Case, timeout: Duration) -> CaseOutcome {
    let owned = case.clone();
    let (sender, receiver) = mpsc::channel();
    let started = Instant::now();
    let spawned = std::thread::Builder::new()
        .name(format!("corpus-{}", case.id))
        // Deep polynomial/recursion paths need more than the 2 MiB default in
        // debug builds; 64 MiB is cheap and removes stack limits as a source
        // of nondeterministic aborts.
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(|| execute_case_value(&owned)))
                .unwrap_or_else(|payload| Err(format!("panicked: {}", panic_message(&*payload))));
            let _ = sender.send(result);
        });
    let handle = match spawned {
        Ok(handle) => handle,
        Err(error) => {
            return CaseOutcome::Err(
                format!("could not spawn case worker: {error}"),
                started.elapsed(),
            )
        }
    };
    match receiver.recv_timeout(timeout) {
        Ok(Ok(value)) => {
            let _ = handle.join();
            CaseOutcome::Ok(value, started.elapsed())
        }
        Ok(Err(message)) => {
            let _ = handle.join();
            CaseOutcome::Err(message, started.elapsed())
        }
        Err(_) => CaseOutcome::Timeout(started.elapsed()),
    }
}

fn parse_expr(ctx: &Context, text: &str, what: &str) -> Result<Expr, String> {
    ctx.parse(text.trim())
        .map_err(|error| format!("cannot parse {what} `{text}`: {error}"))
}

fn input_expr(ctx: &Context, case: &Case, key: &str) -> Result<Expr, String> {
    let text = case.input_str(key)?;
    parse_expr(ctx, text, &format!("input `{key}`"))
}

fn input_symbol(ctx: &Context, case: &Case, key: &str) -> Result<Expr, String> {
    let name = case.input_str(key)?;
    Ok(ctx.symbol(name.trim()))
}

fn input_symbols(ctx: &Context, case: &Case) -> Result<Vec<Expr>, String> {
    let names = case.input_str_list("vars")?;
    if names.is_empty() {
        return Err(case.err("input `vars` must name at least one symbol"));
    }
    Ok(names.iter().map(|name| ctx.symbol(name.trim())).collect())
}

fn run_op(ctx: &Context, case: &Case) -> Result<OpValue, String> {
    let op = case.op.as_str();
    let value = match op {
        "expand" => OpValue::Scalar(input_expr(ctx, case, "expr")?.expand()),
        "cancel" => OpValue::Scalar(input_expr(ctx, case, "expr")?.cancel()),
        "factor" => OpValue::Scalar(input_expr(ctx, case, "expr")?.factor()),
        "factor_list" => {
            let (unit, factors) = input_expr(ctx, case, "expr")?.factor_list();
            OpValue::Factorization(unit, factors)
        }
        "gcd" => OpValue::Scalar(run_gcd(ctx, case)?),
        "resultant" => OpValue::Scalar(run_resultant(ctx, case)?),
        "simplify" => OpValue::Scalar(input_expr(ctx, case, "expr")?.simplify()),
        "trigsimp" => OpValue::Scalar(input_expr(ctx, case, "expr")?.trigsimp()),
        "fu" => OpValue::Scalar(input_expr(ctx, case, "expr")?.fu()),
        "powsimp" => {
            // The corpus oracle calls SymPy `powsimp(expr, force=True)`; the
            // frozen expected value therefore assumes the forced rewrite.
            let force = case.input("force").and_then(Json::as_bool).unwrap_or(true);
            OpValue::Scalar(input_expr(ctx, case, "expr")?.powsimp(force))
        }
        "radsimp" => OpValue::Scalar(input_expr(ctx, case, "expr")?.radsimp()),
        "sqrtdenest" => OpValue::Scalar(input_expr(ctx, case, "expr")?.sqrtdenest()),
        "diff" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let order = match case.input("order") {
                None => 1,
                Some(raw) => raw
                    .as_usize()
                    .ok_or_else(|| case.err("input `order` must be a non-negative integer"))?,
            };
            OpValue::Scalar(expr.diff_n(&var, order))
        }
        "series" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let point = match case.opt_input_str("point")? {
                Some(text) => parse_expr(ctx, text, "input `point`")?,
                None => ctx.zero(),
            };
            let order = case.input_usize("order")?;
            // `order` is the big-O order (terms strictly below it);
            // `series_terms` takes an inclusive degree and strips the O tail.
            let result = if order == 0 {
                ctx.zero()
            } else {
                expr.series_terms(&var, &point, (order - 1) as u32)
            };
            OpValue::Scalar(result)
        }
        "limit" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let point = match case.opt_input_str("point")? {
                Some(text) => parse_expr(ctx, text, "input `point`")?,
                None => ctx.zero(),
            };
            let dir = match case.opt_input_str("dir")?.unwrap_or("both") {
                "both" | "+-" => LimitDir::Both,
                "left" | "-" => LimitDir::Left,
                "right" | "+" => LimitDir::Right,
                other => return Err(case.err(format!("unknown limit direction `{other}`"))),
            };
            OpValue::Scalar(expr.limit(&var, &point, dir))
        }
        "integrate" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            OpValue::Scalar(expr.integrate(&var))
        }
        "definite_integrate" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let lo = input_expr(ctx, case, "lo")?;
            let hi = input_expr(ctx, case, "hi")?;
            OpValue::Scalar(expr.integrate_definite(&var, &lo, &hi))
        }
        "sum" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let lo = input_expr(ctx, case, "lo")?;
            let hi = input_expr(ctx, case, "hi")?;
            OpValue::Scalar(expr.summation(&var, &lo, &hi))
        }
        "solve" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            OpValue::Vector(expr.solve(&var))
        }
        "roots" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            OpValue::Roots(expr.roots_with_multiplicity(&var))
        }
        "nroots" => {
            let expr = input_expr(ctx, case, "expr")?;
            let var = input_symbol(ctx, case, "var")?;
            let dps = expected_dps(case);
            OpValue::Vector(
                expr.poly_nroots(&var, dps)
                    .map_err(|error| case.err(format!("poly_nroots failed: {error}")))?,
            )
        }
        "groebner" => OpValue::Vector(run_groebner(ctx, case)?),
        "det" => {
            let matrix = run_matrix(ctx, case)?;
            OpValue::Scalar(
                matrix
                    .try_det()
                    .map_err(|error| case.err(format!("determinant failed: {error}")))?,
            )
        }
        "solve_linear" => OpValue::Vector(run_solve_linear(ctx, case)?),
        "hnf" => OpValue::Vector(run_hnf(ctx, case)?),
        "snf" => OpValue::Vector(run_snf(ctx, case)?),
        "ask" => OpValue::Bool(run_ask(ctx, case)?),
        other => return Err(case.err(format!("unsupported op `{other}`"))),
    };
    Ok(value)
}

fn run_gcd(ctx: &Context, case: &Case) -> Result<Expr, String> {
    let polys = case.input_str_list("polys")?;
    if polys.len() != 2 {
        return Err(case.err("gcd needs exactly two polynomials in `polys`"));
    }
    let vars = input_symbols(ctx, case)?;
    let gens: Vec<_> = vars.iter().map(Expr::raw_id).collect();
    let (a, b) = (
        parse_expr(ctx, &polys[0], "gcd polynomial")?,
        parse_expr(ctx, &polys[1], "gcd polynomial")?,
    );
    let id = ctx.with_arena(|arena| {
        let pa = MPoly::from_dag(arena, a.raw_id(), &gens, PolyOrdering::Lex)
            .map_err(|error| format!("first gcd input is not a polynomial: {error:?}"))?;
        let pb = MPoly::from_dag(arena, b.raw_id(), &gens, PolyOrdering::Lex)
            .map_err(|error| format!("second gcd input is not a polynomial: {error:?}"))?;
        let gcd = zym_factor::gcd(&pa, &pb, arena);
        Ok::<_, String>(gcd.to_dag(arena, RegionKind::Base, &gens))
    })?;
    Ok(ctx.wrap_raw(id))
}

fn run_resultant(ctx: &Context, case: &Case) -> Result<Expr, String> {
    let polys = case.input_str_list("polys")?;
    if polys.len() != 2 {
        return Err(case.err("resultant needs exactly two polynomials in `polys`"));
    }
    let vars = input_symbols(ctx, case)?;
    let gens: Vec<_> = vars.iter().map(Expr::raw_id).collect();
    let (a, b) = (
        parse_expr(ctx, &polys[0], "resultant polynomial")?,
        parse_expr(ctx, &polys[1], "resultant polynomial")?,
    );
    let id = ctx.with_arena(|arena| {
        let pa = MPoly::from_dag(arena, a.raw_id(), &gens, PolyOrdering::Lex)
            .map_err(|error| format!("first resultant input is not a polynomial: {error:?}"))?;
        let pb = MPoly::from_dag(arena, b.raw_id(), &gens, PolyOrdering::Lex)
            .map_err(|error| format!("second resultant input is not a polynomial: {error:?}"))?;
        let result = zym_poly::resultant(&pa, &pb, 0, arena);
        Ok::<_, String>(result.to_dag(arena, RegionKind::Base, &gens))
    })?;
    Ok(ctx.wrap_raw(id))
}

fn run_groebner(ctx: &Context, case: &Case) -> Result<Vec<Expr>, String> {
    let texts = case.input_str_list("polys")?;
    let vars = input_symbols(ctx, case)?;
    let polys: Vec<Expr> = texts
        .iter()
        .map(|text| parse_expr(ctx, text, "groebner polynomial"))
        .collect::<Result<_, _>>()?;
    let order = groebner_order(case)?;
    ctx.groebner(&polys, &vars, order, None)
        .map_err(|error| case.err(format!("groebner failed: {error}")))
}

fn groebner_order(case: &Case) -> Result<MonomialOrder, String> {
    let name = case.opt_input_str("order")?.unwrap_or("grevlex");
    match name.to_ascii_lowercase().as_str() {
        "lex" => Ok(MonomialOrder::Lex),
        "grlex" | "deglex" => Ok(MonomialOrder::GrLex),
        "grevlex" | "degrevlex" => Ok(MonomialOrder::GRevLex),
        other => Err(case.err(format!("unknown monomial order `{other}`"))),
    }
}

fn read_entries(case: &Case) -> Result<Vec<Vec<String>>, String> {
    let rows = case
        .input("entries")
        .and_then(Json::as_array)
        .ok_or_else(|| case.err("input `entries` must be an array of rows"))?;
    if rows.is_empty() {
        return Err(case.err("input `entries` must contain at least one row"));
    }
    let mut out: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    let mut width = None;
    for row in rows {
        let cells = row
            .as_array()
            .ok_or_else(|| case.err("each `entries` row must be an array of strings"))?;
        if let Some(expected) = width {
            if cells.len() != expected {
                return Err(case.err("input `entries` is ragged"));
            }
        } else {
            if cells.is_empty() {
                return Err(case.err("input `entries` rows must not be empty"));
            }
            width = Some(cells.len());
        }
        out.push(
            cells
                .iter()
                .map(|cell| {
                    cell.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| case.err("matrix entries must be strings"))
                })
                .collect::<Result<_, _>>()?,
        );
    }
    Ok(out)
}

fn run_matrix(ctx: &Context, case: &Case) -> Result<Matrix, String> {
    let entries = read_entries(case)?;
    let rows: Vec<Vec<Expr>> = entries
        .iter()
        .map(|row| {
            row.iter()
                .map(|cell| parse_expr(ctx, cell, "matrix entry"))
                .collect::<Result<_, _>>()
        })
        .collect::<Result<_, _>>()?;
    Matrix::new(ctx, rows).map_err(|error| case.err(format!("invalid matrix: {error}")))
}

fn run_solve_linear(ctx: &Context, case: &Case) -> Result<Vec<Expr>, String> {
    let matrix = run_matrix(ctx, case)?;
    let rhs_texts = case.input_str_list("rhs")?;
    let rhs: Vec<Expr> = rhs_texts
        .iter()
        .map(|text| parse_expr(ctx, text, "solve_linear rhs"))
        .collect::<Result<_, _>>()?;
    matrix
        .solve(&rhs)
        .map_err(|error| case.err(format!("Matrix::solve failed: {error}")))
}

fn raw_int_matrix(case: &Case) -> Result<zym_linalg::IntMatrix, String> {
    let entries = read_entries(case)?;
    let rows = entries.len();
    let cols = entries[0].len();
    let mut data = Vec::with_capacity(rows * cols);
    for row in &entries {
        for cell in row {
            let value = cell
                .trim()
                .parse::<zym::BigInt>()
                .map_err(|_| case.err(format!("matrix entry `{cell}` is not an integer")))?;
            data.push(value);
        }
    }
    Ok(zym_linalg::IntMatrix::new(rows, cols, data))
}

fn run_hnf(ctx: &Context, case: &Case) -> Result<Vec<Expr>, String> {
    let matrix = raw_int_matrix(case)?;
    let (h, _u) = zym_linalg::hnf(&matrix);
    // The frozen expected shape is the canonical row-style HNF flattened
    // row-major; the input shape recovers the width.
    let width = matrix.cols;
    h.data
        .chunks(width)
        .flat_map(|row| row.iter())
        .map(|value| {
            let text = value.to_string();
            parse_expr(ctx, &text, "hnf entry")
        })
        .collect()
}

fn run_snf(ctx: &Context, case: &Case) -> Result<Vec<Expr>, String> {
    let matrix = raw_int_matrix(case)?;
    let (s, _u, _v) = zym_linalg::snf(&matrix);
    let diagonal = matrix.rows.min(matrix.cols);
    let mut out = Vec::with_capacity(diagonal);
    for index in 0..diagonal {
        let value = &s.data[index * s.cols + index];
        out.push(parse_expr(ctx, &value.to_string(), "snf entry")?);
    }
    Ok(out)
}

fn run_ask(ctx: &Context, case: &Case) -> Result<bool, String> {
    let expr_text = case.input_str("expr")?;
    let predicate_name = case.input_str("predicate")?;
    let predicate = parse_predicate(predicate_name)
        .ok_or_else(|| case.err(format!("unknown predicate `{predicate_name}`")))?;
    let bits = match case.input("assumptions") {
        None | Some(Json::Null) => Assumptions::NONE,
        Some(raw) => {
            let names = raw
                .as_array()
                .ok_or_else(|| case.err("input `assumptions` must be an array of strings"))?;
            let mut bits = Assumptions::NONE;
            for name in names {
                let name = name
                    .as_str()
                    .ok_or_else(|| case.err("input `assumptions` entries must be strings"))?;
                bits = bits
                    | parse_assumption(name)
                        .ok_or_else(|| case.err(format!("unknown assumption `{name}`")))?;
            }
            bits
        }
    };
    let _guard = ctx.assumptions_guard(bits);
    // The infix parser registers symbols directly, bypassing the context's
    // active-assumption path, so intern every free identifier inside the guard
    // first.  Constants and function names are skipped.
    pre_register_ask_symbols(ctx, expr_text)?;
    let expr = parse_expr(ctx, expr_text, "input `expr`")?;
    let tri = ctx.with_arena(|arena| arena.ask(expr.raw_id(), predicate));
    match tri {
        Tri::True => Ok(true),
        Tri::False => Ok(false),
        Tri::Unknown => Err(case.err(format!(
            "ask({predicate_name}) is Unknown under assumptions {bits:?}"
        ))),
    }
}

fn parse_predicate(name: &str) -> Option<Predicate> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "real" => Predicate::Real,
        "complex" => Predicate::Complex,
        "integer" => Predicate::Integer,
        "rational" => Predicate::Rational,
        "positive" => Predicate::Positive,
        "nonnegative" => Predicate::NonNegative,
        "negative" => Predicate::Negative,
        "nonpositive" => Predicate::NonPositive,
        "nonzero" => Predicate::NonZero,
        "finite" => Predicate::Finite,
        "even" => Predicate::Even,
        "odd" => Predicate::Odd,
        "zero" => Predicate::Zero,
        _ => return None,
    })
}

fn parse_assumption(name: &str) -> Option<Assumptions> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "real" => Assumptions::REAL,
        "complex" => Assumptions::COMPLEX,
        "integer" => Assumptions::INTEGER,
        "rational" => Assumptions::RATIONAL,
        "positive" => Assumptions::POSITIVE,
        "nonnegative" => Assumptions::NONNEGATIVE,
        "negative" => Assumptions::NEGATIVE,
        "nonpositive" => Assumptions::NONPOSITIVE,
        "nonzero" => Assumptions::NONZERO,
        "finite" => Assumptions::FINITE,
        "even" => Assumptions::EVEN,
        "odd" => Assumptions::ODD,
        "zero" => Assumptions::ZERO,
        _ => return None,
    })
}

fn pre_register_ask_symbols(ctx: &Context, text: &str) -> Result<(), String> {
    const RESERVED: &[&str] = &[
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "exp",
        "log",
        "ln",
        "sqrt",
        "abs",
        "sinh",
        "cosh",
        "tanh",
        "asin",
        "arcsin",
        "atan",
        "arctan",
        "gamma",
        "beta",
        "digamma",
        "polygamma",
        "zeta",
        "erf",
        "erfc",
        "besselj",
        "bessely",
        "besseli",
        "besselk",
        "airyai",
        "airybi",
        "lambertw",
        "polylog",
        "li2",
        "legendrep",
        "chebyshevt",
        "hermiteh",
        "laguerrel",
        "elliptick",
        "elliptice",
        "hypergeometric",
        "pi",
        "e",
        "E",
        "I",
        "i",
        "oo",
        "inf",
        "infinity",
        "neginfinity",
        "nan",
        "float",
        "bigfloat",
        "Complex",
        "O",
    ];
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = index;
            index += 1;
            while index < chars.len()
                && (chars[index].is_ascii_alphanumeric() || chars[index] == '_')
            {
                index += 1;
            }
            let name: String = chars[start..index].iter().collect();
            // Skip call syntax (`f(...)`), constants and built-in functions.
            let mut lookahead = index;
            while lookahead < chars.len() && chars[lookahead].is_whitespace() {
                lookahead += 1;
            }
            let is_call = lookahead < chars.len() && chars[lookahead] == '(';
            if !is_call && !RESERVED.contains(&name.as_str()) {
                ctx.try_symbol(&name)
                    .map_err(|error| format!("pre-registering symbol `{name}` failed: {error}"))?;
            }
        } else {
            index += 1;
        }
    }
    Ok(())
}

fn expected_dps(case: &Case) -> u32 {
    case.expected
        .as_ref()
        .and_then(|expected| expected.get("dps"))
        .and_then(Json::as_usize)
        .map(|value| value.min(u32::MAX as usize) as u32)
        .unwrap_or(40)
}

// ---------------------------------------------------------------------------
// Verification: exact canonical
// ---------------------------------------------------------------------------

fn verify_case(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    match case.verify_mode.as_str() {
        "exact_canonical" => verify_exact(ctx, case, got),
        "multiset_up_to_unit" => verify_multiset(ctx, case, got),
        "equiv_with_probes" => verify_equiv_with_probes(ctx, case, got),
        "antiderivative_with_probes" => verify_antiderivative(ctx, case, got),
        "reduced_groebner" => verify_reduced_groebner(ctx, case, got),
        "mp_numeric" => verify_mp_numeric(ctx, case, got),
        other => Err(case.err(format!("unsupported verify mode `{other}`"))),
    }
}

fn expected_object<'a>(case: &'a Case) -> Result<&'a Json, String> {
    case.expected
        .as_ref()
        .ok_or_else(|| case.err("case has no `expected` payload"))
}

/// Runs an optional normalisation step, reporting a panic instead of
/// unwinding the whole case.  Some debug builds of the engine trip
/// `debug_assert!` invariants in algebraic rewrites that release builds skip;
/// a failed normalisation must degrade to "not proved here" so the probe
/// fallback can still decide the case on its mathematical merits.
fn contained<T>(step: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(step))
        .map_err(|payload| format!("normalisation panicked: {}", panic_message(&*payload)))
}

/// Zero test for a computed difference whose symbolic path (`is_zero_symbolic`)
/// can itself hit the engine's debug-only canonical invariant.
fn contained_zero(expr: &Expr) -> bool {
    contained(|| expr.is_zero() || expr.is_zero_symbolic()).unwrap_or(false)
}

/// Exact algebraic zero test.  The first cheap check is structural identity;
/// otherwise the difference is cancelled/expanded and (as a last resort)
/// simplified.  There is no numeric tolerance in this mode.  A panic in any
/// optional rewrite aborts that rewrite only, never the case.
fn expr_diff_zero(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    let Ok(diff) = contained(|| a - b) else {
        return false;
    };
    if contained_zero(&diff) {
        return true;
    }
    if let Ok(cancelled) = contained(|| diff.cancel()) {
        if contained_zero(&cancelled) {
            return true;
        }
        if let Ok(expanded) = contained(|| cancelled.expand().cancel()) {
            if contained_zero(&expanded) {
                return true;
            }
        }
    }
    let Ok(simplified) = contained(|| diff.simplify()) else {
        return false;
    };
    if contained_zero(&simplified) {
        return true;
    }
    match contained(|| simplified.cancel()) {
        Ok(simplified_cancelled) => contained_zero(&simplified_cancelled),
        Err(_) => false,
    }
}

fn compare_scalar(a: &Expr, b: &Expr, what: &str) -> Result<(), String> {
    if expr_diff_zero(a, b) {
        Ok(())
    } else {
        Err(format!(
            "{what} mismatch: got `{}`, expected `{}`",
            a.to_infix(),
            b.to_infix()
        ))
    }
}

/// Exact comparison with the corpus probe fallback.  `exact_canonical` is
/// documented as symbolic equality followed by deterministic high-precision
/// probes, so an algebraically equal answer in a different normal form (for
/// example `a*x^(a - 1)` versus `a*x^a/x`) must not fail.
fn compare_scalar_or_probes(
    ctx: &Context,
    case: &Case,
    actual: &Expr,
    expected: &Expr,
) -> Result<(), String> {
    match compare_scalar(actual, expected, "expected") {
        Ok(()) => Ok(()),
        Err(symbolic_error) => match probe_equivalence(ctx, case, actual, expected) {
            Ok(()) => Ok(()),
            Err(probe_error) => Err(format!("{symbolic_error}; {probe_error}")),
        },
    }
}

fn verify_exact(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let expected = expected_object(case)?;
    if let Some(value) = expected.get("value") {
        let want = json_bool(value, case)?;
        return match got {
            OpValue::Bool(actual) if *actual == want => Ok(()),
            OpValue::Bool(actual) => Err(case.err(format!(
                "boolean value mismatch: got {actual}, expected {want}"
            ))),
            _ => Err(case.err("`expected.value` requires a boolean-producing op")),
        };
    }
    if let Some(raw) = expected.get("exprs") {
        let texts = raw_text_array(raw, case, "expected.exprs")?;
        let expected: Vec<Expr> = texts
            .iter()
            .map(|text| parse_expr(ctx, text, "expected expression"))
            .collect::<Result<_, _>>()?;
        match got {
            OpValue::Vector(actual) => {
                if actual.len() != expected.len() {
                    return Err(case.err(format!(
                        "vector length mismatch: got {}, expected {}",
                        actual.len(),
                        expected.len()
                    )));
                }
                for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                    compare_scalar(a, b, &format!("expected.exprs[{index}]"))?;
                }
                Ok(())
            }
            OpValue::Scalar(actual) if expected.len() == 1 => {
                compare_scalar_or_probes(ctx, case, actual, &expected[0])
            }
            OpValue::Scalar(_) => Err(case.err(format!(
                "`expected.exprs` has {} entries but the op produced a scalar",
                expected.len()
            ))),
            OpValue::Bool(_) => Err(case.err("`expected.exprs` requires an expression result")),
            OpValue::Roots(_) => Err(case.err("`expected.exprs` requires an expression result")),
            OpValue::Factorization(_, _) => {
                Err(case.err("`expected.exprs` requires an expression result"))
            }
        }
    } else if let Some(text) = expected.get("expr").and_then(Json::as_str) {
        let expected = parse_expr(ctx, text, "expected expression")?;
        match got {
            OpValue::Scalar(actual) => compare_scalar_or_probes(ctx, case, actual, &expected),
            OpValue::Vector(actual) if actual.len() == 1 => {
                compare_scalar_or_probes(ctx, case, &actual[0], &expected)
            }
            OpValue::Vector(_) => {
                Err(case.err("`expected.expr` is scalar but the op produced a vector"))
            }
            OpValue::Bool(_) => Err(case.err("`expected.expr` requires an expression result")),
            OpValue::Roots(_) => Err(case.err("`expected.expr` requires an expression result")),
            OpValue::Factorization(_, _) => {
                Err(case.err("`expected.expr` requires an expression result"))
            }
        }
    } else {
        Err(case.err("exact_canonical expected payload needs `expr`, `exprs` or `value`"))
    }
}

fn json_bool(value: &Json, case: &Case) -> Result<bool, String> {
    match value {
        Json::Bool(value) => Ok(*value),
        Json::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(case.err(format!("expected boolean `True`/`False`, found `{other}`"))),
        },
        _ => Err(case.err("expected a boolean value")),
    }
}

fn raw_text_array(value: &Json, case: &Case, what: &str) -> Result<Vec<String>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| case.err(format!("`{what}` must be an array of strings")))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_string)
                .ok_or_else(|| case.err(format!("`{what}` entries must be strings")))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Verification: factorise both sides, monic, compare multisets
// ---------------------------------------------------------------------------

fn is_numeric_leaf(expr: &Expr) -> bool {
    expr.is_number()
        || expr.is_zero()
        || expr
            .context()
            .with_arena(|arena| arena.bigfloat_of(expr.raw_id()).is_some())
}

/// `(canonical monic factor string, multiplicity)` for a polynomial.
///
/// `factor_list` already extracts numeric content into its unit and emits
/// factors with positive leading coefficients, so the factor spellings
/// themselves are the monic canonical forms.  A non-polynomial input returns
/// its own expression as the "unit" with no factors; that is rejected here so
/// two unrelated non-polynomials cannot compare equal by both being empty.
fn factor_multiset(expr: &Expr) -> Result<Vec<(String, u32)>, String> {
    let (unit, factors) = expr.factor_list();
    if factors.is_empty() {
        if !is_numeric_leaf(&unit) {
            return Err(format!(
                "cannot factor `{}` into polynomial factors (unit `{}` is not numeric)",
                expr.to_infix(),
                unit.to_infix()
            ));
        }
        return Ok(Vec::new());
    }
    let mut out: Vec<(String, u32)> = factors
        .into_iter()
        .map(|(factor, multiplicity)| (factor.to_infix_compact(), multiplicity))
        .collect();
    out.sort();
    Ok(out)
}

fn factor_product(ctx: &Context, case: &Case, expected: &Json) -> Result<Expr, String> {
    let mut product = match expected.get("unit") {
        None | Some(Json::Null) => ctx.one(),
        Some(Json::String(text)) => parse_expr(ctx, text, "expected unit")?,
        Some(_) => return Err(case.err("expected `unit` must be a string")),
    };
    let items = expected
        .get("factors")
        .and_then(Json::as_array)
        .ok_or_else(|| case.err("multiset expected payload needs a `factors` array"))?;
    for item in items {
        let text = item
            .get("expr")
            .and_then(Json::as_str)
            .ok_or_else(|| case.err("each expected factor needs a string `expr`"))?;
        let multiplicity = item
            .get("mult")
            .map(|raw| {
                raw.as_usize()
                    .ok_or_else(|| case.err("expected factor `mult` must be an integer"))
            })
            .transpose()?
            .unwrap_or(1);
        let factor = parse_expr(ctx, text, "expected factor")?;
        product = product * factor.powi(multiplicity as i64);
    }
    Ok(product)
}

fn expected_root_list(
    ctx: &Context,
    case: &Case,
    expected: &Json,
) -> Result<Vec<(Expr, u32)>, String> {
    let items = expected
        .get("roots")
        .and_then(Json::as_array)
        .ok_or_else(|| case.err("multiset expected payload needs a `roots` array"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let text = item
            .get("expr")
            .and_then(Json::as_str)
            .ok_or_else(|| case.err("each expected root needs a string `expr`"))?;
        let root = parse_expr(ctx, text, "expected root")?;
        let multiplicity = item
            .get("mult")
            .map(|raw| {
                raw.as_usize()
                    .ok_or_else(|| case.err("expected root `mult` must be an integer"))
            })
            .transpose()?
            .unwrap_or(1);
        out.push((root, multiplicity as u32));
    }
    Ok(out)
}

fn root_factor_string(var: &Expr, root: &Expr) -> String {
    // `var - root` is monic in `var`; the printed form is the canonical
    // spelling used on both sides.
    let factor = var - root;
    factor.to_infix_compact()
}

/// `prod (var - root)^mult` over a root set.
fn root_set_product_with_multiplicity(ctx: &Context, var: &Expr, roots: &[(Expr, u32)]) -> Expr {
    let mut product = ctx.one();
    for (root, multiplicity) in roots {
        product = product * (var - root).powi(*multiplicity as i64);
    }
    product
}

fn factorization_product(unit: &Expr, factors: &[(Expr, u32)]) -> Expr {
    let mut product = unit.clone();
    for (factor, multiplicity) in factors {
        product = product * factor.powi(*multiplicity as i64);
    }
    product
}

fn safe_factor_multiset(expr: &Expr) -> Result<Vec<(String, u32)>, String> {
    match contained(|| factor_multiset(expr)) {
        Ok(result) => result,
        Err(message) => Err(message),
    }
}

fn safe_factor_product(ctx: &Context, case: &Case, expected: &Json) -> Result<Expr, String> {
    match contained(|| factor_product(ctx, case, expected)) {
        Ok(result) => result,
        Err(message) => Err(message),
    }
}

fn safe_root_product(ctx: &Context, var: &Expr, roots: &[(Expr, u32)]) -> Result<Expr, String> {
    match contained(|| root_set_product_with_multiplicity(ctx, var, roots)) {
        Ok(product) => Ok(product),
        Err(message) => Err(message),
    }
}

/// Verifies a root/solution set without forcing an expensive symbolic
/// expansion first: cheap structural equality, then the stored numeric probes,
/// then exact polynomial comparison and factor multisets.  The probe order
/// matters for large radical products whose `cancel`/`expand` path can run
/// effectively forever in release builds while the probes decide immediately.
fn verify_root_set(
    ctx: &Context,
    case: &Case,
    var: &Expr,
    actual: &[(Expr, u32)],
    wanted: &[(Expr, u32)],
) -> Result<(), String> {
    let actual_product = safe_root_product(ctx, var, actual);
    let wanted_product = safe_root_product(ctx, var, wanted);
    if let (Ok(actual_product), Ok(wanted_product)) = (&actual_product, &wanted_product) {
        if actual_product == wanted_product {
            return Ok(());
        }
    }
    let mut probe_error = String::new();
    if !case.probes.is_empty() {
        match verify_root_products_with_probes(ctx, case, var, actual, wanted) {
            Ok(()) => return Ok(()),
            Err(message) => probe_error = message,
        }
    }
    if let (Ok(actual_product), Ok(wanted_product)) = (&actual_product, &wanted_product) {
        if expr_diff_zero(actual_product, wanted_product) {
            return Ok(());
        }
        if let (Ok(actual_multi), Ok(wanted_multi)) = (
            safe_factor_multiset(actual_product),
            safe_factor_multiset(wanted_product),
        ) {
            if actual_multi == wanted_multi {
                return Ok(());
            }
        }
    }
    let actual_text: Vec<String> = actual.iter().map(|(root, _)| root.to_infix()).collect();
    let wanted_text: Vec<String> = wanted.iter().map(|(root, _)| root.to_infix()).collect();
    Err(format!(
        "root set not proven equivalent: got {actual_text:?}, expected {wanted_text:?}; probe check: {probe_error}"
    ))
}

fn verify_multiset(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let expected = expected_object(case)?;
    if expected.get("factors").is_some() {
        let product = safe_factor_product(ctx, case, expected)?;
        if case.op == "factor_list" {
            let (actual_unit, actual_factors) = match got {
                OpValue::Factorization(unit, factors) => (unit.clone(), factors.clone()),
                OpValue::Scalar(expr) => expr.factor_list(),
                _ => return Err(case.err("factor_list multiset check needs a factor_list result")),
            };
            // Compare the reconstructed products (`unit * prod f^m`) rather
            // than the factor spellings.  This pins the expected unit: a
            // payload whose unit does not multiply back to the expected
            // polynomial must fail even when the factor multisets agree.
            let actual_product = factorization_product(&actual_unit, &actual_factors);
            return compare_scalar_or_probes(ctx, case, &actual_product, &product)
                .map_err(|error| format!("factorisation product mismatch: {error}"));
        }
        let actual_expr = match got {
            OpValue::Scalar(expr) => expr,
            _ => return Err(case.err("factor multiset check needs a scalar result")),
        };
        if case.op == "factor" {
            // The declared `unit * prod f^m` must equal the unfactored input
            // exactly (the corpus always pins it that way); this rejects a
            // wrong unit or sign instead of silently comparing factor
            // multisets only.
            return compare_scalar_or_probes(ctx, case, actual_expr, &product)
                .map_err(|error| format!("factorisation product mismatch: {error}"));
        }
        // `gcd` is pinned up to a unit: compare the extracted gcd's factor
        // multiset to the declared gcd factor(s).
        let wanted = safe_factor_multiset(&product);
        if let Ok(wanted) = &wanted {
            if let Ok(actual) = safe_factor_multiset(actual_expr) {
                if &actual == wanted {
                    return Ok(());
                }
            }
        }
        // Probe fallback for factorisations whose unit is non-rational or
        // whose spellings differ (for example `x + 2*I` factors).
        return probe_equivalence(ctx, case, actual_expr, &product)
            .map_err(|error| format!("factorisation product mismatch: {error}"));
    }
    if expected.get("roots").is_some() {
        let wanted = expected_root_list(ctx, case, expected)?;
        match case.op.as_str() {
            "solve" => {
                let actual = match got {
                    OpValue::Vector(items) => items,
                    _ => return Err(case.err("solve produced a non-vector result")),
                };
                let var = input_symbol(ctx, case, "var")?;
                // `solve` compares solution *sets*; multiplicities belong to
                // the `roots` op.  Comparing the products of the linear
                // factors is exact and also accepts representation differences
                // such as `sqrt(8)/2` versus `sqrt(2)`.
                let actual_pairs: Vec<(Expr, u32)> =
                    actual.iter().map(|root| (root.clone(), 1)).collect();
                let wanted_pairs: Vec<(Expr, u32)> =
                    wanted.iter().map(|(root, _)| (root.clone(), 1)).collect();
                let root_error =
                    match verify_root_set(ctx, case, &var, &actual_pairs, &wanted_pairs) {
                        Ok(()) => return Ok(()),
                        Err(error) => error,
                    };
                // Last resort: canonical spellings (also covers cases whose
                // root expressions cannot be numerically evaluated).
                let mut actual_set: Vec<String> = actual
                    .iter()
                    .map(|root| root_factor_string(&var, root))
                    .collect();
                let mut wanted_set: Vec<String> = wanted
                    .iter()
                    .map(|(root, _)| root_factor_string(&var, root))
                    .collect();
                actual_set.sort();
                actual_set.dedup();
                wanted_set.sort();
                wanted_set.dedup();
                if actual_set == wanted_set {
                    return Ok(());
                }
                return Err(case.err(format!(
                    "solution set mismatch: got {actual_set:?}, expected {wanted_set:?}; {root_error}"
                )));
            }
            "roots" => {
                let actual = match got {
                    OpValue::Roots(items) => items,
                    _ => return Err(case.err("roots check needs a root list")),
                };
                let var = input_symbol(ctx, case, "var")?;
                // Compare the root polynomials (unit-free: the leading
                // coefficient is pinned separately by the expected `unit`
                // against the input polynomial) exactly first, then by
                // factorization, then by numeric probes.  This accepts
                // representation differences such as `sqrt(8)/2` versus
                // `sqrt(2)` without weakening the multiplicity check.
                let root_error = match verify_root_set(ctx, case, &var, &actual, &wanted) {
                    Ok(()) => return Ok(()),
                    Err(error) => error,
                };
                // Last resort: canonical spellings with multiplicities.
                let mut actual_multi: Vec<(String, u32)> = actual
                    .iter()
                    .map(|(root, multiplicity)| (root_factor_string(&var, root), *multiplicity))
                    .collect();
                let mut wanted_multi: Vec<(String, u32)> = wanted
                    .iter()
                    .map(|(root, multiplicity)| (root_factor_string(&var, root), *multiplicity))
                    .collect();
                actual_multi.sort();
                wanted_multi.sort();
                return compare_multisets(case, &actual_multi, &wanted_multi)
                    .map_err(|error| format!("{error}; {root_error}"));
            }
            other => {
                return Err(case.err(format!(
                    "root multiset check is not defined for op `{other}`"
                )))
            }
        }
    }
    Err(case.err("multiset_up_to_unit expected payload needs `factors` or `roots`"))
}

fn compare_multisets(
    case: &Case,
    actual: &[(String, u32)],
    expected: &[(String, u32)],
) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(case.err(format!(
            "factor multiset mismatch:\n  got      {actual:?}\n  expected {expected:?}"
        )))
    }
}

// ---------------------------------------------------------------------------
// Verification: numeric probes
// ---------------------------------------------------------------------------

fn complex_point(ctx: &Context, point: [f64; 2]) -> Expr {
    // `ctx.float` keeps the exact IEEE-754 double, matching the corpus
    // generation rule (`mpmath` converts the double, not its decimal spelling).
    ctx.float(point[0]) + ctx.i() * ctx.float(point[1])
}

fn ordered_free_symbols(exprs: &[&Expr]) -> Vec<Expr> {
    let mut symbols: Vec<Expr> = Vec::new();
    for expr in exprs {
        let mut free = expr.free_symbols();
        free.sort_by_key(|symbol| symbol.to_infix());
        for symbol in free {
            if !symbols.iter().any(|existing| existing == &symbol) {
                symbols.push(symbol);
            }
        }
    }
    symbols
}

fn probe_symbol(probe: &Probe, exprs: &[&Expr]) -> Result<Option<Expr>, String> {
    match &probe.point {
        ProbePoint::Single(_) => Ok(ordered_free_symbols(exprs).into_iter().next()),
        ProbePoint::Named(_) => Ok(None),
    }
}

/// Fixed off-cut complex values used for symbols that a stored probe does not
/// mention.  `solve` probes are generated from the expected root product, so a
/// correct solution written in a different form may mention a parameter the
/// expected form cancels (`log(1/b)/log(b)` versus `-1`).  Substituting a few
/// deterministic values keeps the probe check meaningful instead of rejecting
/// the answer for having an unprobed symbol.
const DEFAULT_PROBE_VALUES: &[[f64; 2]] = &[
    [0.65, 0.40],
    [0.35, 0.55],
    [0.80, 0.30],
    [0.45, 0.70],
    [1.10, 0.35],
    [0.25, 0.65],
    [0.95, 0.45],
    [-0.50, 0.50],
];

/// Replaces every `RootOf` node by its high-precision numeric approximation so
/// `evalf_complex` (which deliberately has no `root_of` evaluator) can probe
/// degree-5+ root sets.  `Expr::root_approx` is the engine's documented
/// numeric accessor for those nodes.
fn approximate_root_of_nodes(expr: &Expr, dps: u32) -> Result<Expr, String> {
    fn collect(node: &Expr, out: &mut Vec<Expr>) {
        if node.op_kind() == "RootOf" {
            out.push(node.clone());
            return;
        }
        for arg in node.args() {
            collect(&arg, out);
        }
    }
    let mut nodes = Vec::new();
    collect(expr, &mut nodes);
    if nodes.is_empty() {
        return Ok(expr.clone());
    }
    let mut pairs = Vec::with_capacity(nodes.len());
    for node in nodes {
        let approx = node
            .root_approx(dps)
            .map_err(|error| format!("root_approx failed for `{}`: {error}", node.to_infix()))?;
        pairs.push((node, approx));
    }
    Ok(expr.xreplace(&pairs))
}

fn eval_probe(
    ctx: &Context,
    expr: &Expr,
    probe: &Probe,
    single_symbol: Option<&Expr>,
    seed: usize,
) -> Result<[f64; 2], String> {
    let expr = &approximate_root_of_nodes(expr, 50)?;
    let mut pairs: Vec<(Expr, Expr)> = match &probe.point {
        ProbePoint::Single(point) => match single_symbol {
            Some(symbol) => vec![(symbol.clone(), complex_point(ctx, *point))],
            None => Vec::new(),
        },
        ProbePoint::Named(points) => points
            .iter()
            .map(|(name, point)| (ctx.symbol(name), complex_point(ctx, *point)))
            .collect(),
    };
    let mut free = contained(|| expr.free_symbols()).map_err(|message| {
        format!(
            "probe free-symbol scan of `{}` failed: {message}",
            expr.to_infix()
        )
    })?;
    free.sort_by_key(|symbol| symbol.to_infix());
    for symbol in free {
        if pairs.iter().any(|(existing, _)| existing == &symbol) {
            continue;
        }
        let point = DEFAULT_PROBE_VALUES[seed % DEFAULT_PROBE_VALUES.len()];
        pairs.push((symbol, complex_point(ctx, point)));
    }
    let substituted = contained(|| {
        if pairs.is_empty() {
            expr.clone()
        } else {
            expr.subs(&pairs)
        }
    })
    .map_err(|message| {
        format!(
            "probe substitution in `{}` failed: {message}",
            expr.to_infix()
        )
    })?;
    let [re, im] = contained(|| substituted.evalf_complex())
        .map_err(|message| {
            format!(
                "probe evaluation of `{}` failed: {message}",
                expr.to_infix()
            )
        })?
        .map_err(|error| format!("probe evaluation of `{}` failed: {error}", expr.to_infix()))?;
    if !re.is_finite() || !im.is_finite() {
        return Err(format!(
            "probe evaluation of `{}` was not finite",
            expr.to_infix()
        ));
    }
    Ok([re, im])
}

fn probe_reference(probe: &Probe, dps: u32) -> Result<Option<[f64; 2]>, String> {
    if let Some(value) = probe.value {
        return Ok(Some(value));
    }
    if let Some(text) = &probe.value_mp {
        let value = parse_mp_complex(text, dps)?;
        return Ok(Some([value.re.to_f64(), value.im.to_f64()]));
    }
    Ok(None)
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dr = a[0] - b[0];
    let di = a[1] - b[1];
    (dr * dr + di * di).sqrt()
}

/// Relative `1e-8`, absolute `1e-9` near zero (both components).
fn close_f64(a: [f64; 2], b: [f64; 2], atol: f64, rtol: f64) -> bool {
    let scale = distance(a, [0.0, 0.0])
        .max(distance(b, [0.0, 0.0]))
        .max(1.0);
    distance(a, b) <= atol + rtol * scale
}

/// Numeric equality of two ground expressions at 40 dps.  Used when a
/// constant result (for example `sqrt(3) + 2*sqrt(5)` versus
/// `sqrt(23 + 4*sqrt(15))`) has no probe symbol to substitute and the
/// symbolic engine cannot prove the identity.
fn numeric_constant_equal(a: &Expr, b: &Expr) -> Result<bool, String> {
    if !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(false);
    }
    let dps = 40;
    let prec = dps_to_prec(dps) + 32;
    let left = to_bigcomplex(a, dps)?;
    let right = to_bigcomplex(b, dps)?;
    let tolerance = BigFloat::parse_decimal("1e-30", prec)
        .map_err(|error| format!("bad numeric tolerance: {error:?}"))?;
    Ok(bc_close(&left, &right, &tolerance, prec))
}

/// Mathematical equivalence primitive shared by every probe-bearing verify
/// mode.  Structural/canonical equality is a proof; otherwise the stored
/// probes (or, for ground constants, a high-precision evaluation) decide.
fn probe_equivalence(
    ctx: &Context,
    case: &Case,
    actual: &Expr,
    expected: &Expr,
) -> Result<(), String> {
    if expr_diff_zero(actual, expected) {
        return Ok(());
    }
    if case.probes.is_empty() {
        match numeric_constant_equal(actual, expected) {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(_) => {}
        }
        return Err(case.err(format!(
            "expressions differ and the case has no probes to establish equivalence: got `{}`, expected `{}`",
            actual.to_infix(),
            expected.to_infix()
        )));
    }
    let difference = actual - expected;
    for (index, probe) in case.probes.iter().enumerate() {
        let symbol = probe_symbol(probe, &[expected, actual])
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let got_value = eval_probe(ctx, actual, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let reference = probe_reference(probe, 40)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let expected_value = match reference {
            Some(value) => value,
            None => eval_probe(ctx, expected, probe, symbol.as_ref(), index)
                .map_err(|error| case.err(format!("probe {index}: {error}")))?,
        };
        if !close_f64(got_value, expected_value, 1e-9, 1e-8) {
            return Err(case.err(format!(
                "probe {index} value mismatch: got {:?}, expected {:?} (got `{}`, expected `{}`)",
                got_value,
                expected_value,
                actual.to_infix(),
                expected.to_infix()
            )));
        }
        let difference_value = eval_probe(ctx, &difference, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let scale = distance(expected_value, [0.0, 0.0]).max(1.0);
        let allowed = 1e-9 + 1e-8 * scale;
        if distance(difference_value, [0.0, 0.0]) > allowed {
            return Err(case.err(format!(
                "probe {index} (got - expected) = {:?}, tolerance {allowed:e} (got `{}`, expected `{}`)",
                difference_value,
                actual.to_infix(),
                expected.to_infix()
            )));
        }
    }
    Ok(())
}

/// Numeric probe comparison for two expressions built from root factors or a
/// reconstructed polynomial.  No symbolic normalisation runs first, so large
/// radical products cannot stall the check.
fn verify_probe_expression_pair(
    ctx: &Context,
    case: &Case,
    actual: &Expr,
    expected: &Expr,
    label: &str,
) -> Result<(), String> {
    if case.probes.is_empty() {
        return Err(case.err(format!(
            "{label}: no probes available to establish equivalence"
        )));
    }
    for (index, probe) in case.probes.iter().enumerate() {
        let symbol = probe_symbol(probe, &[expected, actual])
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let got_value = eval_probe(ctx, actual, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let expected_value = eval_probe(ctx, expected, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        if !close_f64(got_value, expected_value, 1e-9, 1e-8) {
            return Err(case.err(format!(
                "probe {index}: {label} mismatch: got {:?}, expected {:?}",
                got_value, expected_value
            )));
        }
    }
    Ok(())
}

/// Checks that the frozen `unit` and roots reconstruct the case input.  This
/// is what makes a wrong `unit` fail: the declared product must equal the
/// polynomial the case actually asks Zym to solve.
fn verify_expected_roots_reconstruct(
    ctx: &Context,
    case: &Case,
    expected: &Json,
    var: &Expr,
    wanted: &[(Expr, u32)],
) -> Result<(), String> {
    let unit = match expected.get("unit") {
        None | Some(Json::Null) => ctx.one(),
        Some(Json::String(text)) => parse_expr(ctx, text, "expected unit")?,
        Some(_) => return Err(case.err("expected `unit` must be a string")),
    };
    let product = safe_root_product(ctx, var, wanted)?;
    let reconstructed = match contained(|| unit * product) {
        Ok(expr) => expr,
        Err(message) => return Err(case.err(message)),
    };
    let input = input_expr(ctx, case, "expr")?;
    if case.probes.is_empty() {
        return compare_scalar_or_probes(ctx, case, &reconstructed, &input)
            .map_err(|error| format!("expected unit/roots do not reconstruct the input: {error}"));
    }
    verify_probe_expression_pair(
        ctx,
        case,
        &reconstructed,
        &input,
        "expected unit/roots reconstruction",
    )
}

/// Whether a frozen expected expression matches the case input (optionally
/// up to sign for the scalar `factor` op).  Exact first, then the stored
/// probes.  Used by the payload preflight, so failures are corpus errors and
/// can never be excused by an xfail.
fn expected_value_matches_input(ctx: &Context, case: &Case, value: &Expr, input: &Expr) -> bool {
    if expr_diff_zero(value, input) {
        return true;
    }
    if !case.probes.is_empty()
        && verify_probe_expression_pair(ctx, case, value, input, "expected payload").is_ok()
    {
        return true;
    }
    false
}

/// Validates op-specific input fields that the payload preflight never sees.
///
/// A malformed `limit` direction or a non-parseable/var-dependent definite
/// integral bound is a runner/schema error, not an engine failure, and must
/// never be excused by an xfail entry.
fn validate_op_inputs(case: &Case) -> Result<(), String> {
    let ctx = Context::new();
    match case.op.as_str() {
        "limit" => {
            if let Some(dir) = case.opt_input_str("dir")? {
                match dir {
                    "both" | "+-" | "left" | "-" | "right" | "+" => {}
                    other => {
                        return Err(case.err(format!(
                            "input `dir` must be one of both/+-/left/-/right/+, found `{other}`"
                        )))
                    }
                }
            }
            if let Some(point) = case.opt_input_str("point")? {
                if point.trim().is_empty() {
                    return Err(case.err("input `point` must be a non-empty expression"));
                }
                let _ = parse_expr(&ctx, point, "input `point`")?;
            }
            let _ = input_symbol(&ctx, case, "var")?;
        }
        "definite_integrate" => {
            let lo = input_expr(&ctx, case, "lo")?;
            let hi = input_expr(&ctx, case, "hi")?;
            let var = input_symbol(&ctx, case, "var")?;
            for (name, bound) in [("lo", &lo), ("hi", &hi)] {
                if bound.free_symbols().iter().any(|sym| sym == &var) {
                    return Err(case.err(format!(
                        "definite integral bound `{name}` must not depend on the integration variable"
                    )));
                }
            }
        }
        "sum" => {
            let lo = input_expr(&ctx, case, "lo")?;
            let hi = input_expr(&ctx, case, "hi")?;
            let var = input_symbol(&ctx, case, "var")?;
            for (name, bound) in [("lo", &lo), ("hi", &hi)] {
                if bound.free_symbols().iter().any(|sym| sym == &var) {
                    return Err(case.err(format!(
                        "summation bound `{name}` must not depend on the summation variable"
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Substitutes the expected solve/roots solutions back into the input at every
/// probe that pins the parameters. A wrong frozen root is a corpus/schema
/// error and must never be masked by an xfail entry.
fn validate_expected_solutions(ctx: &Context, case: &Case, expected: &Json) -> Result<(), String> {
    if !matches!(case.op.as_str(), "solve" | "roots") || case.verify_mode != "multiset_up_to_unit" {
        return Ok(());
    }
    let roots = expected_root_list(ctx, case, expected)?;
    if roots.is_empty() {
        // `all_roots_excluded_by_input_pole` legitimately freezes an empty set.
        return Ok(());
    }
    let input = input_expr(ctx, case, "expr")?;
    let var = input_symbol(ctx, case, "var")?;
    // Probe parameter sets (the variable itself is set to the root below).
    let mut substitutions: Vec<Vec<(Expr, Expr)>> = Vec::new();
    for probe in &case.probes {
        if let ProbePoint::Named(entries) = &probe.point {
            let mut pairs = Vec::new();
            for (name, point) in entries {
                let symbol = ctx.symbol(name.trim());
                if symbol != var {
                    pairs.push((symbol, complex_point(ctx, *point)));
                }
            }
            if !pairs.is_empty() {
                substitutions.push(pairs);
            }
        }
    }
    if substitutions.is_empty() {
        substitutions.push(Vec::new());
    }
    for pairs in substitutions {
        let base = input.subs(&pairs);
        for (root, _) in &roots {
            let root_value = root.subs(&pairs);
            if !root_value.free_symbols().is_empty() {
                continue;
            }
            let residual = base.subs(&[(var.clone(), root_value.clone())]);
            if !residual.free_symbols().is_empty() {
                continue;
            }
            let evaluated = catch_unwind(AssertUnwindSafe(|| residual.evalf_complex()));
            let Ok(Ok([re, im])) = evaluated else {
                continue;
            };
            if !re.is_finite() || !im.is_finite() {
                continue;
            }
            let magnitude = re.hypot(im);
            let scale = 1.0f64.max(magnitude.sqrt());
            let tolerance = 1e-6 * scale.max(1.0);
            if magnitude > tolerance {
                return Err(case.err(format!(
                    "expected root `{}` leaves residual {magnitude:e} (probe substitution)",
                    root.to_infix_compact()
                )));
            }
        }
    }
    Ok(())
}

/// Structural preflight of the frozen `expected` payload.  It runs before the
/// op and is independent of xfail accounting: a malformed or semantically
/// inconsistent expected payload (for example a wrong `unit`) is always a hard
/// failure, never an expected engine failure.
fn validate_expected_payload(ctx: &Context, case: &Case) -> Result<(), String> {
    let expected = expected_object(case)?;
    match case.verify_mode.as_str() {
        "exact_canonical" => {
            let forms = ["expr", "exprs", "value"]
                .iter()
                .filter(|key| expected.get(key).is_some())
                .count();
            if forms != 1 {
                return Err(case.err(
                    "exact_canonical expected payload needs exactly one of `expr`, `exprs` or `value`",
                ));
            }
            if let Some(value) = expected.get("value") {
                let _ = json_bool(value, case)?;
            }
            if let Some(raw) = expected.get("exprs") {
                for text in raw_text_array(raw, case, "expected.exprs")? {
                    let _ = parse_expr(ctx, &text, "expected expression")?;
                }
            } else if let Some(raw) = expected.get("expr") {
                let text = raw
                    .as_str()
                    .ok_or_else(|| case.err("expected `expr` must be a string"))?;
                let _ = parse_expr(ctx, text, "expected expression")?;
            }
        }
        "multiset_up_to_unit" => {
            if let Some(unit) = expected.get("unit") {
                if !matches!(unit, Json::String(_) | Json::Null) {
                    return Err(case.err("expected `unit` must be a string"));
                }
            }
            if matches!(case.op.as_str(), "gcd" | "solve") {
                let unit = expected.get("unit").and_then(Json::as_str).unwrap_or("1");
                if unit != "1" {
                    return Err(case.err(format!(
                        "`{}` expected payload pins `unit` to \"1\", found \"{unit}\"",
                        case.op
                    )));
                }
            }
            let has_factors = expected.get("factors").is_some();
            let has_roots = expected.get("roots").is_some();
            if has_factors == has_roots {
                return Err(case.err(
                    "multiset_up_to_unit expected payload needs exactly one of `factors` or `roots`",
                ));
            }
            if has_factors {
                // `factor_product` validates the unit type and every factor
                // shape before building the declared product.
                let product = safe_factor_product(ctx, case, expected)?;
                if matches!(case.op.as_str(), "factor" | "factor_list") {
                    let input = input_expr(ctx, case, "expr")?;
                    if !expected_value_matches_input(ctx, case, &product, &input) {
                        return Err(
                            case.err("expected factor unit/factors do not reconstruct the input")
                        );
                    }
                }
            } else {
                let wanted = expected_root_list(ctx, case, expected)?;
                if case.op == "roots" {
                    let var = input_symbol(ctx, case, "var")?;
                    verify_expected_roots_reconstruct(ctx, case, expected, &var, &wanted)?;
                }
                validate_expected_solutions(ctx, case, expected)?;
            }
        }
        "equiv_with_probes" | "antiderivative_with_probes" => {
            let text = expected.get("expr").and_then(Json::as_str).ok_or_else(|| {
                case.err(format!(
                    "{} expected payload needs `expr`",
                    case.verify_mode
                ))
            })?;
            let _ = parse_expr(ctx, text, "expected expression")?;
        }
        "reduced_groebner" => {
            let raw = expected
                .get("basis")
                .ok_or_else(|| case.err("reduced_groebner expected payload needs `basis`"))?;
            for text in raw_text_array(raw, case, "expected.basis")? {
                let _ = parse_expr(ctx, &text, "expected basis polynomial")?;
            }
        }
        "mp_numeric" => {
            let raw = expected
                .get("values")
                .ok_or_else(|| case.err("mp_numeric expected payload needs `values`"))?;
            let texts = raw_text_array(raw, case, "expected.values")?;
            let dps = expected_dps(case);
            for text in &texts {
                let _ = parse_mp_complex(text, dps)
                    .map_err(|error| case.err(format!("expected value `{text}`: {error}")))?;
            }
        }
        other => return Err(case.err(format!("unsupported verify mode `{other}`"))),
    }
    Ok(())
}

/// Probes the `prod (var - root)^mult` polynomial for a root/solution set.
/// The corpus stores probe values for exactly that product, so this checks
/// Zym's root set without depending on how each root radical is spelled.
fn verify_root_products_with_probes(
    ctx: &Context,
    case: &Case,
    var: &Expr,
    actual_roots: &[(Expr, u32)],
    expected_roots: &[(Expr, u32)],
) -> Result<(), String> {
    if case.probes.is_empty() {
        return Err(case.err(format!(
            "root products differ and the case has no probes to establish equivalence: got {actual_roots:?}, expected {expected_roots:?}"
        )));
    }
    let actual_product = safe_root_product(ctx, var, actual_roots)?;
    let expected_product = safe_root_product(ctx, var, expected_roots)?;
    verify_probe_expression_pair(
        ctx,
        case,
        &actual_product,
        &expected_product,
        "root product",
    )
}

fn verify_equiv_with_probes(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let expected_payload = expected_object(case)?;
    let expected_text = expected_payload
        .get("expr")
        .and_then(Json::as_str)
        .ok_or_else(|| case.err("equiv_with_probes expected payload needs `expr`"))?;
    let expected = parse_expr(ctx, expected_text, "expected expression")?;
    let actual = match got {
        OpValue::Scalar(expr) => expr,
        _ => return Err(case.err("equiv_with_probes needs a scalar result")),
    };
    probe_equivalence(ctx, case, actual, &expected)
}

fn verify_antiderivative(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let integrand = input_expr(ctx, case, "expr")?;
    let var = input_symbol(ctx, case, "var")?;
    let antiderivative = match got {
        OpValue::Scalar(expr) => expr,
        _ => return Err(case.err("antiderivative check needs a scalar result")),
    };
    if antiderivative.op_kind() == "Integral" {
        return Err(case.err("integrate left the integral unevaluated (inert Integral node)"));
    }
    let derivative = antiderivative.diff(&var);
    let expected = match expected_object(case) {
        Ok(payload) => payload
            .get("expr")
            .and_then(Json::as_str)
            .map(|text| parse_expr(ctx, text, "expected antiderivative"))
            .transpose()?,
        Err(_) => None,
    };

    if case.probes.is_empty() {
        if !expr_diff_zero(&derivative, &integrand) {
            return Err(case.err(format!(
                "derivative of the result `{}` does not match the integrand `{}`",
                derivative.to_infix(),
                integrand.to_infix()
            )));
        }
        if let Some(expected) = &expected {
            let drift = (antiderivative - expected).diff(&var);
            if !expr_diff_zero(&drift, &ctx.zero()) {
                return Err(case
                    .err("expected antiderivative and Zym result differ by a non-constant term"));
            }
        }
        return Ok(());
    }

    let derivative_difference = &derivative - &integrand;
    let mut offsets: Vec<([f64; 2], f64)> = Vec::new();
    for (index, probe) in case.probes.iter().enumerate() {
        let mut involved: Vec<&Expr> = vec![antiderivative, &integrand, &derivative];
        if let Some(expected) = &expected {
            involved.push(expected);
        }
        let symbol = probe_symbol(probe, &involved)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let residual = eval_probe(ctx, &derivative_difference, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        // Scale the derivative residual by the integrand/derivative values at
        // the probe, not by the (potentially much larger) antiderivative.
        let integrand_value = eval_probe(ctx, &integrand, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let derivative_value = eval_probe(ctx, &derivative, probe, symbol.as_ref(), index)
            .map_err(|error| case.err(format!("probe {index}: {error}")))?;
        let scale = distance(integrand_value, [0.0, 0.0])
            .max(distance(derivative_value, [0.0, 0.0]))
            .max(1.0);
        let allowed = 1e-9 + 1e-8 * scale;
        if distance(residual, [0.0, 0.0]) > allowed {
            return Err(case.err(format!(
                "probe {index}: derivative mismatch, residual {:?} (tolerance {allowed:e})",
                residual
            )));
        }
        if let Some(expected) = &expected {
            let got_value = eval_probe(ctx, antiderivative, probe, symbol.as_ref(), index)
                .map_err(|error| case.err(format!("probe {index}: {error}")))?;
            // The expected *expression* is the reference for the up-to-a-
            // constant check; the stored probe value is only a scale hint.
            let expected_value = eval_probe(ctx, expected, probe, symbol.as_ref(), index)
                .map_err(|error| case.err(format!("probe {index}: {error}")))?;
            let offset = [
                got_value[0] - expected_value[0],
                got_value[1] - expected_value[1],
            ];
            let offset_scale = distance(got_value, [0.0, 0.0])
                .max(distance(expected_value, [0.0, 0.0]))
                .max(1.0);
            offsets.push((offset, offset_scale));
        }
    }
    if offsets.len() > 1 {
        let first = offsets[0].0;
        for (index, (offset, scale)) in offsets.iter().enumerate().skip(1) {
            let allowed = 1e-7 * scale.max(1.0);
            if distance(*offset, first) > allowed {
                return Err(case.err(format!(
                    "probe {index}: result differs from the expected antiderivative by a non-constant offset {:?} (first offset {:?})",
                    offset, first
                )));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Verification: reduced Groebner basis
// ---------------------------------------------------------------------------

fn polynomial_ordering(order: MonomialOrder) -> PolyOrdering {
    match order {
        MonomialOrder::Lex => PolyOrdering::Lex,
        MonomialOrder::GrLex => PolyOrdering::DegLex,
        // `Block` is not produced by the corpus op map; reduce with the
        // engine's default order rather than guessing a product order.
        MonomialOrder::GRevLex | MonomialOrder::Block { .. } => PolyOrdering::DegRevLex,
    }
}

/// Whether every expected basis element is monic under `order`.  The frozen
/// `reduced_groebner` payload is already the unique monic reduced basis, so a
/// monic payload can be compared directly to Zym's result without feeding it
/// back through the same groebner engine (which would hide a systematic engine
/// bug).  Non-monic payloads (only the embedded unit fixture) still take the
/// normalising path.
fn expected_basis_is_monic(
    ctx: &Context,
    polys: &[Expr],
    gens: &[zym::raw::zym_core::ExprId],
    order: MonomialOrder,
) -> Result<bool, String> {
    let poly_order = polynomial_ordering(order);
    ctx.with_arena(|arena| {
        for poly in polys {
            let mpoly = MPoly::from_dag(arena, poly.raw_id(), gens, poly_order)
                .map_err(|error| format!("expected basis is not a polynomial: {error:?}"))?;
            if mpoly.is_empty() || mpoly.coeff_of(0) != Coeff8::ONE {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

fn verify_reduced_groebner(ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let expected_payload = expected_object(case)?;
    let texts = raw_text_array(
        expected_payload
            .get("basis")
            .ok_or_else(|| case.err("reduced_groebner expected payload needs `basis`"))?,
        case,
        "expected.basis",
    )?;
    let vars = input_symbols(ctx, case)?;
    let order = groebner_order(case)?;
    let expected_polys: Vec<Expr> = texts
        .iter()
        .map(|text| parse_expr(ctx, text, "expected basis polynomial"))
        .collect::<Result<_, _>>()?;
    let gens: Vec<_> = vars.iter().map(Expr::raw_id).collect();
    let expected = if expected_basis_is_monic(ctx, &expected_polys, &gens, order)? {
        expected_polys
    } else {
        // Unit fixture only: normalise a deliberately non-monic payload.
        ctx.groebner(&expected_polys, &vars, order, None)
            .map_err(|error| case.err(format!("reducing the expected basis failed: {error}")))?
    };
    let actual = match got {
        OpValue::Vector(items) => items,
        _ => return Err(case.err("reduced_groebner needs a vector result")),
    };
    if actual.len() != expected.len() {
        return Err(case.err(format!(
            "Groebner basis length mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        )));
    }
    for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        compare_scalar(a, b, &format!("basis element {index}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Verification: arbitrary-precision numeric values
// ---------------------------------------------------------------------------

fn parse_mp_real(text: &str, prec: u32) -> Result<BigFloat, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("empty numeric component".to_string());
    }
    if matches!(
        text.to_ascii_lowercase().as_str(),
        "nan" | "oo" | "+oo" | "-oo" | "inf" | "infinity" | "-inf" | "-infinity"
    ) {
        return Err(format!("non-finite numeric component `{text}`"));
    }
    BigFloat::parse_decimal(text, prec)
        .map_err(|error| format!("cannot parse numeric component `{text}`: {error:?}"))
}

/// Parses the corpus `value_mp` grammar: `<re>` or `<re> +/- <im>*I`.
fn parse_mp_complex(text: &str, dps: u32) -> Result<BigComplex, String> {
    let prec = dps_to_prec(dps.max(1)) + 32;
    let cleaned: String = text.chars().filter(|ch| !ch.is_whitespace()).collect();
    if cleaned.is_empty() {
        return Err("empty numeric value".to_string());
    }
    let imaginary = cleaned.ends_with('I') || cleaned.ends_with('i');
    if !imaginary {
        let re = parse_mp_real(&cleaned, prec)?;
        return Ok(BigComplex::new(re, BigFloat::zero(prec)));
    }
    let mut head = &cleaned[..cleaned.len() - 1];
    if let Some(stripped) = head.strip_suffix('*') {
        head = stripped;
    }
    if head.is_empty() || head == "+" {
        return Ok(BigComplex::new(BigFloat::zero(prec), BigFloat::one(prec)));
    }
    if head == "-" {
        let minus_one = BigFloat::one(prec).neg();
        return Ok(BigComplex::new(BigFloat::zero(prec), minus_one));
    }
    let bytes = head.as_bytes();
    for index in (1..bytes.len()).rev() {
        let ch = bytes[index] as char;
        if ch != '+' && ch != '-' {
            continue;
        }
        if matches!(bytes[index - 1] as char, 'e' | 'E') {
            continue;
        }
        let left = &head[..index];
        let right = &head[index..];
        let right = right.strip_prefix('+').unwrap_or(right);
        if let (Ok(re), Ok(im)) = (parse_mp_real(left, prec), parse_mp_real(right, prec)) {
            return Ok(BigComplex::new(re, im));
        }
    }
    let im = parse_mp_real(head, prec)?;
    Ok(BigComplex::new(BigFloat::zero(prec), im))
}

fn numeric_part(expr: &Expr, dps: u32) -> Result<BigFloat, String> {
    let prec = dps_to_prec(dps.max(1)) + 32;
    if expr.is_zero() {
        return Ok(BigFloat::zero(prec));
    }
    if let Some(value) = expr
        .context()
        .with_arena(|arena| arena.bigfloat_of(expr.raw_id()).cloned())
    {
        return Ok(value.with_prec(prec));
    }
    // Remaining numeric leaves (exact integers/rationals/f64 leaves, constant
    // zero) are ground, so the JIT evaluator can resolve them.
    let [re, im] = expr.evalf_complex().map_err(|error| {
        format!(
            "numeric evaluation of `{}` failed: {error}",
            expr.to_infix()
        )
    })?;
    if im != 0.0 {
        return Err(format!(
            "expected a real component, found a complex value ({im})"
        ));
    }
    if !re.is_finite() {
        return Err("numeric component is not finite".to_string());
    }
    Ok(BigFloat::from_f64(re, prec))
}

fn to_bigcomplex(expr: &Expr, dps: u32) -> Result<BigComplex, String> {
    let evaluated = expr.evalf_mp(dps.max(1));
    let (re_expr, im_expr) = evaluated.as_real_imag();
    Ok(BigComplex::new(
        numeric_part(&re_expr, dps)?,
        numeric_part(&im_expr, dps)?,
    ))
}

fn bf_close(got: &BigFloat, expected: &BigFloat, tolerance: &BigFloat, prec: u32) -> bool {
    if !got.is_finite() || !expected.is_finite() {
        return got == expected;
    }
    let diff = got.sub(expected, prec).abs();
    let one = BigFloat::one(prec);
    let abs_expected = expected.abs();
    let scale = if abs_expected.cmp(&one) == CmpOrdering::Less {
        one
    } else {
        abs_expected
    };
    let allowed = tolerance.mul(&scale, prec);
    diff.cmp(&allowed) != CmpOrdering::Greater
}

fn bc_close(got: &BigComplex, expected: &BigComplex, tolerance: &BigFloat, prec: u32) -> bool {
    bf_close(&got.re, &expected.re, tolerance, prec)
        && bf_close(&got.im, &expected.im, tolerance, prec)
}

/// Coarse, deterministic sort key that ignores the last few digits of binary
/// noise (e.g. the `1e-123` real residue of a pure imaginary root).
fn numeric_sort_key(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.10e}").parse::<f64>().unwrap_or(value)
}

fn sort_bc(values: &mut [BigComplex]) {
    values.sort_by(|a, b| {
        let left = (
            numeric_sort_key(a.re.to_f64()),
            numeric_sort_key(a.im.to_f64()),
        );
        let right = (
            numeric_sort_key(b.re.to_f64()),
            numeric_sort_key(b.im.to_f64()),
        );
        left.partial_cmp(&right).unwrap_or(CmpOrdering::Equal)
    });
}

/// Tolerance-aware multiset matching: every expected value must be matched by
/// one unused actual value.  Sorting above gives deterministic diagnostics;
/// this bijection is what makes the comparison robust when two roots differ
/// only at the noise floor.
fn match_numeric_multisets(
    actual: &[BigComplex],
    expected: &[BigComplex],
    tolerance: &BigFloat,
    prec: u32,
) -> Result<(), usize> {
    let mut used = vec![false; actual.len()];
    for (expected_index, wanted) in expected.iter().enumerate() {
        let found = actual.iter().enumerate().position(|(index, candidate)| {
            !used[index] && bc_close(candidate, wanted, tolerance, prec)
        });
        match found {
            Some(index) => used[index] = true,
            None => return Err(expected_index),
        }
    }
    Ok(())
}

fn verify_mp_numeric(_ctx: &Context, case: &Case, got: &OpValue) -> Result<(), String> {
    let expected_payload = expected_object(case)?;
    let dps = expected_dps(case);
    let prec = dps_to_prec(dps.max(1)) + 32;
    let texts = raw_text_array(
        expected_payload
            .get("values")
            .ok_or_else(|| case.err("mp_numeric expected payload needs `values`"))?,
        case,
        "expected.values",
    )?;
    let mut expected: Vec<BigComplex> = texts
        .iter()
        .map(|text| {
            parse_mp_complex(text, dps)
                .map_err(|error| case.err(format!("expected value `{text}`: {error}")))
        })
        .collect::<Result<_, _>>()?;
    let mut actual: Vec<BigComplex> = match got {
        OpValue::Scalar(expr) => {
            vec![to_bigcomplex(expr, dps)
                .map_err(|error| case.err(format!("evaluation: {error}")))?]
        }
        OpValue::Vector(items) => items
            .iter()
            .map(|expr| {
                to_bigcomplex(expr, dps).map_err(|error| case.err(format!("evaluation: {error}")))
            })
            .collect::<Result<_, _>>()?,
        OpValue::Bool(_) => return Err(case.err("mp_numeric needs a numeric result")),
        OpValue::Roots(_) => return Err(case.err("mp_numeric needs a numeric result")),
        OpValue::Factorization(_, _) => return Err(case.err("mp_numeric needs a numeric result")),
    };
    sort_bc(&mut actual);
    sort_bc(&mut expected);
    if actual.len() != expected.len() {
        return Err(case.err(format!(
            "numeric value count mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        )));
    }
    // These expected values are independently recomputed by `mpmath.quad` /
    // `mpmath.polyroots` and the README pins the numeric consensus at
    // relative `1e-9` (oracle outputs themselves carry 12-30 digits).
    let tolerance_text = "1e-9";
    let tolerance = BigFloat::parse_decimal(&tolerance_text, prec)
        .map_err(|error| case.err(format!("bad tolerance: {error:?}")))?;
    if let Err(index) = match_numeric_multisets(&actual, &expected, &tolerance, prec) {
        let wanted = &expected[index];
        let got = actual
            .iter()
            .map(|value| {
                format!(
                    "[{} + {}*I]",
                    value.re.to_decimal_string(dps),
                    value.im.to_decimal_string(dps)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(case.err(format!(
            "no numeric value matches expected[{index}] [{} + {}*I] within {tolerance_text}; got [{got}]",
            wanted.re.to_decimal_string(dps),
            wanted.im.to_decimal_string(dps)
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// xfail accounting and the summary table
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Tally {
    pass: u64,
    xfail: u64,
    xpass: u64,
    fail: u64,
    disputed: u64,
    ratios: Vec<f64>,
}

fn oracle_n_ops(oracles: &Json) -> Option<u64> {
    for name in ["sympy", "giac"] {
        let Some(record) = oracles.get(name) else {
            continue;
        };
        if record.get("status").and_then(Json::as_str) != Some("ok") {
            continue;
        }
        if let Some(value) = record.get("n_ops").and_then(Json::as_usize) {
            return Some(value as u64);
        }
    }
    None
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(CmpOrdering::Equal));
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[middle])
    } else {
        Some((values[middle - 1] + values[middle]) / 2.0)
    }
}

fn format_ratio(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.2}x"),
        None => "-".to_string(),
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Errors that mean the runner or the frozen record is malformed, not that
/// Zym failed the operation.  These can never be excused by an xfail entry.
fn is_runner_error(message: &str) -> bool {
    const MARKERS: &[&str] = &[
        "expected payload needs",
        "case has no `expected` payload",
        "cannot parse expected",
        "cannot parse input",
        "unknown op `",
        "unknown verify mode `",
        "unsupported verify mode `",
        "missing string field",
        "missing input `",
        "expected boolean",
        "expected a boolean value",
        "each `entries`",
        "input `entries`",
        "matrix entries must be strings",
        "probe must",
        "is not a two-element",
    ];
    MARKERS.iter().any(|marker| message.contains(marker))
}

/// Whether a solve/roots input belongs to the rational-polynomial class the
/// engine claims to support.  Failures inside that class are wrong answers
/// (`bug`); failures outside it (transcendental inversion such as `atan(x)-1`,
/// irreducible algebraic coefficients such as `sqrt(2)*x^2-1`, or parametric
/// coefficients) are unsupported operation classes.
fn solve_input_is_polynomial_class(case: &Case) -> bool {
    let Ok(text) = case.input_str("expr") else {
        return false;
    };
    let Ok(var_name) = case.input_str("var") else {
        return false;
    };
    let ctx = Context::new();
    let Ok(expr) = ctx.parse(text.trim()) else {
        return false;
    };
    let var = ctx.symbol(var_name.trim());
    let reduced = contained(|| expr.cancel()).unwrap_or(expr);
    let gens = [var.raw_id()];
    ctx.with_arena(|arena| {
        MPoly::from_dag(arena, reduced.raw_id(), &gens, PolyOrdering::Lex).is_ok()
    })
}

/// Maps an observed failure message to the xfail reason it actually
/// demonstrates.  `solve`/`roots` failures are `bug` only when the input is in
/// the rational-polynomial class the engine supports; unimplemented input
/// classes are `unsupported_op`.
fn observed_failure_reason(case: &Case, message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if message.contains("timed out after") {
        return "timeout";
    }
    if case.op == "solve" || case.op == "roots" {
        return if solve_input_is_polynomial_class(case) {
            "bug"
        } else {
            "unsupported_op"
        };
    }
    if lower.contains("branch cut") {
        return "branch_cut";
    }
    if message.contains("unsupported operation")
        || message.contains("inert Integral node")
        || message.contains("left the integral unevaluated")
        || message.contains("evalf() needs an expression without free symbols")
    {
        return "unsupported_op";
    }
    "bug"
}

/// Whether a declared xfail reason is consistent with the observed failure.
fn xfail_reason_matches(entry: &XfailEntry, observed: &str, _message: &str) -> bool {
    entry.reason == observed
}

fn run_corpus(cases: Vec<Case>, xfails: Vec<XfailEntry>) {
    let xfail_map: HashMap<String, XfailEntry> = xfails
        .into_iter()
        .map(|entry| (entry.id.clone(), entry))
        .collect();

    // An xfail entry for a disputed case is never an honest expected failure:
    // disputed cases are skipped by definition.
    for (id, entry) in &xfail_map {
        if let Some(case) = cases.iter().find(|case| &case.id == id) {
            if case.consensus == "disputed" {
                panic!(
                    "corpus_roundtrip: xfail.toml entry `{id}` (reason `{}`) targets a disputed case; disputed cases never fail and must not be xfailed",
                    entry.reason
                );
            }
        }
    }

    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for domain in DOMAINS {
        tallies.entry((*domain).to_string()).or_default();
    }

    let mut failures: Vec<(String, String, String)> = Vec::new();
    let mut xpasses: Vec<(String, String)> = Vec::new();
    let mut disputed: Vec<(String, String, String)> = Vec::new();
    let mut xfail_log: Vec<(String, String, String)> = Vec::new();

    let timeout = case_timeout();
    let mut slow: Vec<(String, Duration)> = Vec::new();
    for case in &cases {
        if case.consensus == "disputed" {
            tallies.entry(case.domain.clone()).or_default().disputed += 1;
            disputed.push((case.id.clone(), case.op.clone(), case.tier.clone()));
            continue;
        }
        // Progress diagnostics: with `--nocapture` this shows exactly which
        // case is slow or stuck when a run has to be interrupted.
        println!("  run {} [{} {}]", case.id, case.domain, case.op);
        let payload_check = catch_unwind(AssertUnwindSafe(|| {
            let ctx = Context::new();
            validate_op_inputs(case)?;
            validate_expected_payload(&ctx, case)
        }))
        .unwrap_or_else(|payload| Err(format!("panicked: {}", panic_message(&*payload))));
        if let Err(message) = payload_check {
            tallies.entry(case.domain.clone()).or_default().fail += 1;
            failures.push((
                case.id.clone(),
                case.op.clone(),
                format!(
                    "expected payload invalid (cannot be xfailed): {} (source `{}`, tier `{}`)",
                    message, case.source, case.tier
                ),
            ));
            continue;
        }
        let xfail = xfail_map.get(&case.id);
        let budget = case_budget(timeout, xfail);
        let outcome = execute_case_guarded(case, budget);
        let tally = tallies.entry(case.domain.clone()).or_default();
        let result = match outcome {
            CaseOutcome::Ok(got, elapsed) => {
                if elapsed > Duration::from_secs(2) {
                    slow.push((case.id.clone(), elapsed));
                }
                Ok(got)
            }
            CaseOutcome::Err(message, elapsed) => {
                if elapsed > Duration::from_secs(2) {
                    slow.push((case.id.clone(), elapsed));
                }
                Err(message)
            }
            CaseOutcome::Timeout(elapsed) => Err(format!(
                "timed out after {:.1}s (per-case budget {}s; the operation did not terminate)",
                elapsed.as_secs_f64(),
                budget.as_secs()
            )),
        };
        match result {
            Ok(got) => {
                if let Some(entry) = xfail {
                    tally.xpass += 1;
                    xpasses.push((case.id.clone(), entry.reason.clone()));
                } else {
                    tally.pass += 1;
                }
                if let (Some(zym_ops), Some(oracle_ops)) =
                    (got.n_ops(), oracle_n_ops(&case.oracles))
                {
                    // Only passing answers contribute to the cost ratio: a
                    // wrong (xfail) or skipped answer would make the number
                    // meaningless.
                    if xfail.is_none() {
                        if oracle_ops == 0 {
                            if zym_ops == 0 {
                                tally.ratios.push(1.0);
                            }
                        } else {
                            tally.ratios.push(zym_ops as f64 / oracle_ops as f64);
                        }
                    }
                }
            }
            Err(message) => {
                if is_runner_error(&message) {
                    tally.fail += 1;
                    let detail = format!(
                        "runner/schema error cannot be xfailed: {} (source `{}`, tier `{}`)",
                        message, case.source, case.tier
                    );
                    failures.push((case.id.clone(), case.op.clone(), detail));
                } else if let Some(entry) = xfail {
                    let observed = observed_failure_reason(case, &message);
                    if !xfail_reason_matches(entry, observed, &message) {
                        tally.fail += 1;
                        let detail = format!(
                            "xfail reason `{}` does not match the observed failure `{}`: {} (source `{}`, tier `{}`)",
                            entry.reason, observed, message, case.source, case.tier
                        );
                        failures.push((case.id.clone(), case.op.clone(), detail));
                    } else {
                        tally.xfail += 1;
                        xfail_log.push((case.id.clone(), entry.reason.clone(), message));
                    }
                } else {
                    tally.fail += 1;
                    let detail = format!(
                        "{} (source `{}`, tier `{}`)",
                        message, case.source, case.tier
                    );
                    failures.push((case.id.clone(), case.op.clone(), detail));
                }
            }
        }
    }

    // Compact table first: domain | pass | xfail | xpass | fail | disputed |
    // median Zym/oracle n_ops ratio.
    println!();
    println!(
        "{:<12} {:>6} {:>6} {:>6} {:>6} {:>9} {:>8}",
        "domain", "pass", "xfail", "xpass", "fail", "disputed", "n_ops"
    );
    let mut total = Tally::default();
    let mut ordered: Vec<&String> = tallies.keys().collect();
    ordered.sort();
    for domain in ordered {
        let tally = &tallies[domain];
        total.pass += tally.pass;
        total.xfail += tally.xfail;
        total.xpass += tally.xpass;
        total.fail += tally.fail;
        total.disputed += tally.disputed;
        total.ratios.extend(tally.ratios.iter().copied());
        println!(
            "{:<12} {:>6} {:>6} {:>6} {:>6} {:>9} {:>8}",
            domain,
            tally.pass,
            tally.xfail,
            tally.xpass,
            tally.fail,
            tally.disputed,
            format_ratio(median(tally.ratios.clone()))
        );
    }
    println!(
        "{:<12} {:>6} {:>6} {:>6} {:>6} {:>9} {:>8}",
        "TOTAL",
        total.pass,
        total.xfail,
        total.xpass,
        total.fail,
        total.disputed,
        format_ratio(median(total.ratios.clone()))
    );

    for (id, op, tier) in &disputed {
        println!("  disputed {id} [{op}, {tier}] (consensus disputed; logged, not failed)");
    }
    for (id, reason, message) in &xfail_log {
        println!("  xfail {id} (reason {reason}): {message}");
    }
    for (id, op, message) in &failures {
        println!("  FAIL {id} [{op}]: {message}");
    }
    for (id, reason) in &xpasses {
        println!("  XPASS {id}: passes but is listed in xfail.toml (reason {reason})");
    }
    for (id, elapsed) in &slow {
        println!("  slow {id}: {:.1}s", elapsed.as_secs_f64());
    }

    if !failures.is_empty() || !xpasses.is_empty() {
        panic!(
            "corpus_roundtrip: {} agreed/single-oracle failure(s) without an xfail entry and {} stale xfail entry(ies)",
            failures.len(),
            xpasses.len()
        );
    }
}

// ---------------------------------------------------------------------------
// Integration test
// ---------------------------------------------------------------------------

/// Replays the frozen corpus.  This is the real gate: missing corpus data is a
/// hard failure, never a silent pass.
#[test]
fn corpus_roundtrip() {
    let dir = corpus_dir();
    let (cases, xfails) =
        load_corpus_from(&dir).unwrap_or_else(|error| panic!("corpus_roundtrip: {error}"));
    run_corpus(cases, xfails);
}

// ---------------------------------------------------------------------------
// Unit tests: parsers and validators with embedded fixtures
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn first_case(jsonl: &str) -> Case {
        let mut cases = parse_jsonl(jsonl, "<embedded>").expect("embedded case parses");
        assert_eq!(cases.len(), 1);
        cases.remove(0)
    }

    fn run_case(case: &Case) -> Result<(), String> {
        execute_case(case)
    }

    fn assert_pass(case: &Case) {
        if let Err(error) = run_case(case) {
            panic!("expected case to pass: {error}");
        }
    }

    #[test]
    fn json_parser_handles_all_value_kinds_and_escapes() {
        let text =
            r#"{"a":"line\n\u00e9\ud83d\ude00","b":[1,-2.5e-3,true,false,null],"c":{"nested":[]}}"#;
        let value = parse_json(text).unwrap();
        assert_eq!(
            value.get("a").unwrap().as_str().unwrap(),
            "line\n\u{e9}\u{1f600}"
        );
        let array = value.get("b").unwrap().as_array().unwrap();
        assert_eq!(array.len(), 5);
        assert_eq!(array[0].as_usize(), Some(1));
        assert_eq!(array[1].as_f64(), Some(-2.5e-3));
        assert_eq!(array[2].as_bool(), Some(true));
        assert_eq!(array[3].as_bool(), Some(false));
        assert!(matches!(array[4], Json::Null));
        assert!(value
            .get("c")
            .unwrap()
            .get("nested")
            .unwrap()
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn json_parser_rejects_malformed_input() {
        assert!(parse_json("{").is_err());
        assert!(parse_json(r#"{"a":1,}"#).is_err());
        assert!(parse_json(r#"{"a":"unterminated}"#).is_err());
        assert!(parse_json(r#"[1 2]"#).is_err());
        assert!(parse_json("true false").is_err());
        assert!(parse_json(r#"{"a":01}"#).is_err());
    }

    #[test]
    fn xfail_toml_parser_reads_case_tables_and_comments() {
        let text = r#"
# an honest xfail
[[case]]
id = "poly_expand_deadbeef"
reason = "bug"
evidence = "got x, expected x + 1 # this hash is inside the string"
"#;
        let entries = parse_xfail(text).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, "poly_expand_deadbeef");
        assert_eq!(entries[0].reason, "bug");
        assert!(entries[0].evidence.contains('#'));
        assert!(
            parse_xfail("[[case]]\nid = \"x\"\nreason = \"nope\"\nevidence = \"e\"\n").is_err()
        );
        assert!(parse_xfail("[[case]]\nid = \"x\"\nreason = \"bug\"\n").is_err());
        assert!(parse_xfail("random = \"value\"\n").is_err());
    }

    #[test]
    fn case_loader_validates_schema() {
        let base = r#"{"id":"c1","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"(x+1)^2"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x^2+2*x+1","n_ops":4}},"consensus":"agreed","expected":{"expr":"x^2+2*x+1"},"probes":[],"tier":"core"}"#;
        let cases = parse_jsonl(base, "<embedded>").unwrap();
        assert_eq!(cases[0].id, "c1");
        assert_eq!(cases[0].probes.len(), 0);

        let bad = base.replace("\"op\":\"expand\"", "\"op\":\"not_an_op\"");
        assert!(parse_jsonl(&bad, "<embedded>").is_err());
        let null_expected =
            base.replace("\"expected\":{\"expr\":\"x^2+2*x+1\"}", "\"expected\":null");
        assert!(parse_jsonl(&null_expected, "<embedded>").is_err());
        let disputed_with_expected =
            base.replace("\"consensus\":\"agreed\"", "\"consensus\":\"disputed\"");
        assert!(parse_jsonl(&disputed_with_expected, "<embedded>").is_err());
    }

    #[test]
    fn exact_canonical_accepts_algebraic_equivalence() {
        let case = first_case(
            r#"{"id":"exact_ok","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"(x+1)^2"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x^2 + 2*x + 1","n_ops":4}},"consensus":"agreed","expected":{"expr":"x^2 + 2*x + 1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&case).is_ok());
    }

    #[test]
    fn exact_canonical_rejects_a_different_expression() {
        let case = first_case(
            r#"{"id":"exact_bad","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"(x+1)^2"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x^2 + 1","n_ops":3}},"consensus":"agreed","expected":{"expr":"x^2 + 1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&case).is_err());
    }

    #[test]
    fn factor_pins_the_global_unit() {
        // The declared `unit * prod f^m` must equal the input; a sign flip in
        // the unit is a wrong frozen payload, not an equivalent factorisation.
        let wrong_sign = first_case(
            r#"{"id":"ms_wrong_unit","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"-2*x^2+2"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"2","n_ops":4}},"consensus":"agreed","expected":{"factors":[{"expr":"x + 1","mult":1},{"expr":"x - 1","mult":1}],"unit":"2"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong_sign).is_err());

        let correct_unit = first_case(
            r#"{"id":"ms_ok","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"-2*x^2+2"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"-2","n_ops":4}},"consensus":"agreed","expected":{"factors":[{"expr":"x + 1","mult":1},{"expr":"x - 1","mult":1}],"unit":"-2"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&correct_unit).is_ok());
    }

    #[test]
    fn multiset_detects_missing_factors_and_multiplicity() {
        let missing = first_case(
            r#"{"id":"ms_bad","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"x^2-1"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&missing).is_err());

        let multiplicity = first_case(
            r#"{"id":"ms_mult","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"(x-1)^2*(x+2)"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 2","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":2},{"expr":"x + 2","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&multiplicity).is_ok());

        let wrong_mult = first_case(
            r#"{"id":"ms_wrong_mult","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"(x-1)^2*(x+2)"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 2","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1},{"expr":"x + 2","mult":2}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong_mult).is_err());
    }

    #[test]
    fn roots_multiset_compares_root_multiplicities() {
        let case = first_case(
            r#"{"id":"roots_ok","domain":"solve","source":"curated:test","op":"roots","inputs":{"expr":"x^3-2*x^2+x","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"0","mult":1},{"expr":"1","mult":2}],"unit":"1","n_ops":5}},"consensus":"agreed","expected":{"roots":[{"expr":"1","mult":2},{"expr":"0","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&case).is_ok());
    }

    #[test]
    fn roots_reconstructs_the_expected_polynomial() {
        // Zym prints the roots of x^2 - 2 as `sqrt(8)/2`; rebuilding
        // `(x - sqrt(2))*(x + sqrt(2))` must still compare equal exactly.
        let case = first_case(
            r#"{"id":"roots_radical","domain":"solve","source":"curated:test","op":"roots","inputs":{"expr":"x^2-2","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"sqrt(2)","mult":1},{"expr":"-sqrt(2)","mult":1}],"unit":"1","n_ops":5}},"consensus":"agreed","expected":{"roots":[{"expr":"-sqrt(2)","mult":1},{"expr":"sqrt(2)","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert_pass(&case);
    }

    #[test]
    fn solve_compares_root_products_exactly() {
        let radical = first_case(
            r#"{"id":"solve_radical","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"x^2-2","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"sqrt(2)","mult":1},{"expr":"-sqrt(2)","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"-sqrt(2)","mult":1},{"expr":"sqrt(2)","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert_pass(&radical);

        let transcendental = first_case(
            r#"{"id":"solve_log","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"exp(x)-2","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"log(2)","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"log(2)","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert_pass(&transcendental);

        let wrong = first_case(
            r#"{"id":"solve_wrong","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"x^2-1","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"1","mult":1},{"expr":"2","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"1","mult":1},{"expr":"2","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong).is_err());
    }

    #[test]
    fn groebner_normalizes_monic_scale_and_order() {
        // The expected basis is deliberately not monic and not in Zym's
        // leading-monomial order; reducing it with the same engine must yield
        // the canonical basis before the comparison.
        let case = first_case(
            r#"{"id":"gb_ok","domain":"groebner","source":"curated:test","op":"groebner","inputs":{"polys":["x^2+y^2-1","x-y"],"vars":["x","y"],"order":"lex"},"verify_mode":"reduced_groebner","oracles":{"sympy":{"status":"ok","basis":["y^2 - 1/2","x - y"],"n_ops":8}},"consensus":"agreed","expected":{"basis":["2*y^2 - 1","2*x - 2*y"]},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&case).is_ok());

        let wrong = first_case(
            r#"{"id":"gb_bad","domain":"groebner","source":"curated:test","op":"groebner","inputs":{"polys":["x^2+y^2-1","x-y"],"vars":["x","y"],"order":"lex"},"verify_mode":"reduced_groebner","oracles":{"sympy":{"status":"ok","basis":["x - y"],"n_ops":2}},"consensus":"agreed","expected":{"basis":["x - y"]},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong).is_err());
    }

    #[test]
    fn probe_equivalence_uses_stored_values() {
        // `sqrt(8)/2` and `sqrt(2)` are equal but not structurally identical
        // and Zym's simplifier does not denest them, so this case can only
        // pass through the probe path.
        let case = first_case(
            r#"{"id":"probe_ok","domain":"poly","source":"curated:test","op":"simplify","inputs":{"expr":"sqrt(8)/2"},"verify_mode":"equiv_with_probes","oracles":{"sympy":{"status":"ok","expr":"sqrt(2)","n_ops":1}},"consensus":"agreed","expected":{"expr":"sqrt(2)"},"probes":[{"z":[0.0,0.0],"value":[1.4142135623730951,0.0],"value_mp":"1.414213562373095048801688724209698078570"}],"tier":"core"}"#,
        );
        assert_pass(&case);

        let wrong = first_case(
            r#"{"id":"probe_bad","domain":"trig","source":"curated:test","op":"simplify","inputs":{"expr":"sin(x)^2+cos(x)^2"},"verify_mode":"equiv_with_probes","oracles":{"sympy":{"status":"ok","expr":"2","n_ops":1}},"consensus":"agreed","expected":{"expr":"2"},"probes":[{"z":[0.5,0.25],"value":[2.0,0.0],"value_mp":"2.0"}],"tier":"core"}"#,
        );
        assert!(run_case(&wrong).is_err());
    }

    #[test]
    fn probe_equivalence_supports_named_subs() {
        // Same radical-canonicalisation gap, this time with a named probe
        // symbol and no stored float value: the verifier must evaluate the
        // expected expression at the stored point.
        let case = first_case(
            r#"{"id":"probe_subs","domain":"poly","source":"curated:test","op":"simplify","inputs":{"expr":"sqrt(8)/2*x"},"verify_mode":"equiv_with_probes","oracles":{"sympy":{"status":"ok","expr":"sqrt(2)*x","n_ops":2}},"consensus":"agreed","expected":{"expr":"sqrt(2)*x"},"probes":[{"subs":{"x":[0.5,0.25]}},{"subs":{"x":[-0.3,0.4]}}],"tier":"core"}"#,
        );
        assert_pass(&case);
    }

    #[test]
    fn antiderivative_allows_a_constant_offset() {
        let case = first_case(
            r#"{"id":"anti_ok","domain":"integrate","source":"curated:test","op":"integrate","inputs":{"expr":"2*x","var":"x"},"verify_mode":"antiderivative_with_probes","oracles":{"sympy":{"status":"ok","expr":"x^2","n_ops":3}},"consensus":"agreed","expected":{"expr":"x^2 + 5"},"probes":[{"z":[0.3,0.1],"value":[5.08,0.06]},{"z":[0.7,-0.2],"value":[5.45,-0.28]}],"tier":"core"}"#,
        );
        assert_pass(&case);

        let wrong = first_case(
            r#"{"id":"anti_bad","domain":"integrate","source":"curated:test","op":"integrate","inputs":{"expr":"2*x","var":"x"},"verify_mode":"antiderivative_with_probes","oracles":{"sympy":{"status":"ok","expr":"x^3","n_ops":3}},"consensus":"agreed","expected":{"expr":"x^3"},"probes":[{"z":[0.3,0.1],"value":[0.027,0.0]},{"z":[0.7,-0.2],"value":[0.343,0.0]}],"tier":"core"}"#,
        );
        assert!(run_case(&wrong).is_err());
    }

    #[test]
    fn mp_numeric_compares_decimal_strings_and_sorts_roots() {
        let integral = first_case(
            r#"{"id":"mp_int","domain":"integrate","source":"curated:test","op":"definite_integrate","inputs":{"expr":"x^2","var":"x","lo":"0","hi":"1"},"verify_mode":"mp_numeric","oracles":{"sympy":{"status":"ok","values":["0.3333333333333333333333333333333333333333"],"dps":40}},"consensus":"agreed","expected":{"values":["0.3333333333333333333333333333333333333333"],"dps":40},"probes":[],"tier":"core"}"#,
        );
        assert_pass(&integral);

        let wrong_integral = first_case(
            r#"{"id":"mp_int_bad","domain":"integrate","source":"curated:test","op":"definite_integrate","inputs":{"expr":"x^2","var":"x","lo":"0","hi":"1"},"verify_mode":"mp_numeric","oracles":{"sympy":{"status":"ok","values":["0.5"],"dps":40}},"consensus":"agreed","expected":{"values":["0.5"],"dps":40},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong_integral).is_err());

        let roots = first_case(
            r#"{"id":"mp_roots","domain":"nroots","source":"curated:test","op":"nroots","inputs":{"expr":"x^2+1","var":"x"},"verify_mode":"mp_numeric","oracles":{"sympy":{"status":"ok","values":["0.0 + 1.0*I","0.0 - 1.0*I"],"dps":40}},"consensus":"agreed","expected":{"values":["0.0 + 1.0*I","0.0 - 1.0*I"],"dps":40},"probes":[],"tier":"core"}"#,
        );
        assert_pass(&roots);
    }

    #[test]
    fn mp_complex_parser_handles_scientific_and_signed_parts() {
        let value = parse_mp_complex("-1.5e-3 + 2.25e+4*I", 40).unwrap();
        assert_eq!(value.re.to_decimal_string(10), "-0.0015");
        assert_eq!(value.im.to_decimal_string(10), "22500");
        let pure = parse_mp_complex("-2.5*I", 40).unwrap();
        assert!(pure.re.is_zero());
        assert_eq!(pure.im.to_decimal_string(10), "-2.5");
        let real = parse_mp_complex("0.125", 40).unwrap();
        assert_eq!(real.re.to_decimal_string(10), "0.125");
        assert!(real.im.is_zero());
    }

    #[test]
    fn ask_uses_assumptions_guard_and_exact_predicate_names() {
        let case = first_case(
            r#"{"id":"ask_ok","domain":"assumptions","source":"curated:test","op":"ask","inputs":{"expr":"x","predicate":"negative","assumptions":["negative"]},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","value":"True"}},"consensus":"agreed","expected":{"value":"True"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&case).is_ok());

        let unknown = first_case(
            r#"{"id":"ask_unknown","domain":"assumptions","source":"curated:test","op":"ask","inputs":{"expr":"x","predicate":"integer","assumptions":["positive"]},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","value":"Unknown"}},"consensus":"agreed","expected":{"value":"True"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&unknown).is_err());
    }

    #[test]
    fn loader_rejects_missing_files_and_truncated_corpora() {
        let dir = std::env::temp_dir().join(format!(
            "zym-corpus-manifest-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // One frozen file missing -> hard error.
        for name in &CORPUS_FILES[1..] {
            fs::write(dir.join(name), "").unwrap();
        }
        let error = load_corpus_from(&dir).unwrap_err();
        assert!(
            error.contains("does not match the frozen manifest"),
            "{error}"
        );
        // All files present but one record -> count guard fires.
        fs::write(
            dir.join(CORPUS_FILES[0]),
            r#"{"id":"poly_expand_000000000000","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"x"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x"}},"consensus":"agreed","expected":{"expr":"x"},"probes":[],"tier":"core"}"#,
        )
        .unwrap();
        let error = load_corpus_from(&dir).unwrap_err();
        assert!(error.contains("frozen total"), "{error}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn multiset_verifier_pins_the_expected_unit() {
        let wrong_factor_list = first_case(
            r#"{"id":"unit_factor_list","domain":"factor","source":"curated:test","op":"factor_list","inputs":{"expr":"2*x^2-2"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert!(run_case(&wrong_factor_list).is_err());

        let wrong_roots = first_case(
            r#"{"id":"unit_roots","domain":"solve","source":"curated:test","op":"roots","inputs":{"expr":"2*x^2-2","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"1","mult":1},{"expr":"-1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"1","mult":1},{"expr":"-1","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        let wrong_factor = first_case(
            r#"{"id":"unit_factor","domain":"factor","source":"curated:test","op":"factor","inputs":{"expr":"2*x^2-2"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"7"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1},{"expr":"x + 1","mult":1}],"unit":"7"},"probes":[],"tier":"core"}"#,
        );
        let non_string_unit = first_case(
            r#"{"id":"unit_bad_type","domain":"factor","source":"curated:test","op":"factor_list","inputs":{"expr":"2*x^2-2"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1}],"unit":7},"probes":[],"tier":"core"}"#,
        );
        let wrong_gcd_unit = first_case(
            r#"{"id":"unit_gcd","domain":"gcd","source":"curated:test","op":"gcd","inputs":{"polys":["x^2-1","x-1"],"vars":["x"]},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","factors":[{"expr":"x - 1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"factors":[{"expr":"x - 1","mult":1}],"unit":"2"},"probes":[],"tier":"core"}"#,
        );
        let wrong_solve_unit = first_case(
            r#"{"id":"unit_solve","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"x^2-1","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"1","mult":1}],"unit":"2"},"probes":[],"tier":"core"}"#,
        );
        // The unit is validated by the payload preflight, which runs before
        // the op and cannot be excused by an xfail.
        assert!(validate_expected_payload(&Context::new(), &wrong_roots).is_err());
        assert!(validate_expected_payload(&Context::new(), &wrong_factor_list).is_err());
        assert!(validate_expected_payload(&Context::new(), &wrong_factor).is_err());
        assert!(validate_expected_payload(&Context::new(), &non_string_unit).is_err());
        assert!(validate_expected_payload(&Context::new(), &wrong_gcd_unit).is_err());
        assert!(validate_expected_payload(&Context::new(), &wrong_solve_unit).is_err());
    }

    #[test]
    #[should_panic(expected = "corpus_roundtrip")]
    fn malformed_expected_payload_is_never_xfailed() {
        let case = first_case(
            r#"{"id":"malformed","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"x"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x"}},"consensus":"agreed","expected":{"bogus":1},"probes":[],"tier":"core"}"#,
        );
        let xfail = XfailEntry {
            id: "malformed".to_string(),
            reason: "bug".to_string(),
            evidence: "synthetic".to_string(),
        };
        run_corpus(vec![case], vec![xfail]);
    }

    #[test]
    #[should_panic(expected = "corpus_roundtrip")]
    fn xfail_reason_mismatch_fails_the_gate() {
        let case = first_case(
            r#"{"id":"wrong_answer","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"(x+1)^2"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x^2+1"}},"consensus":"agreed","expected":{"expr":"x^2+1"},"probes":[],"tier":"core"}"#,
        );
        let xfail = XfailEntry {
            id: "wrong_answer".to_string(),
            reason: "timeout".to_string(),
            evidence: "synthetic".to_string(),
        };
        run_corpus(vec![case], vec![xfail]);
    }

    #[test]
    #[should_panic(expected = "corpus_roundtrip")]
    fn malformed_limit_direction_is_never_xfailed() {
        let case = first_case(
            r#"{"id":"bad_dir","domain":"limit","source":"curated:test","op":"limit","inputs":{"expr":"sin(x)/x","var":"x","point":"0","dir":"sideways"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"1"}},"consensus":"agreed","expected":{"expr":"1"},"probes":[],"tier":"core"}"#,
        );
        let xfail = XfailEntry {
            id: "bad_dir".to_string(),
            reason: "bug".to_string(),
            evidence: "synthetic".to_string(),
        };
        run_corpus(vec![case], vec![xfail]);
    }

    #[test]
    #[should_panic(expected = "corpus_roundtrip")]
    fn wrong_expected_solve_root_is_never_xfailed() {
        let case = first_case(
            r#"{"id":"bad_root","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"x^2-1","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"2","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"2","mult":1}],"unit":"1"},"probes":[{"subs":{"x":[2.0,0.0]}}],"tier":"core"}"#,
        );
        let xfail = XfailEntry {
            id: "bad_root".to_string(),
            reason: "bug".to_string(),
            evidence: "synthetic".to_string(),
        };
        run_corpus(vec![case], vec![xfail]);
    }

    #[test]
    fn disputed_case_is_logged_and_skipped() {
        let case = first_case(
            r#"{"id":"d1","domain":"poly","source":"curated:test","op":"expand","inputs":{"expr":"(x+1)^2"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"x^2+2*x+1"},"giac":{"status":"ok","expr":"x^2+1"}},"consensus":"disputed","expected":null,"probes":[],"tier":"core"}"#,
        );
        assert_eq!(case.consensus, "disputed");
        // Must log and skip, never fail or be xfailed.
        run_corpus(vec![case], Vec::new());
    }

    #[test]
    fn xfail_reason_must_match_the_observed_failure() {
        let solve_case = first_case(
            r#"{"id":"solve_reason","domain":"solve","source":"curated:test","op":"solve","inputs":{"expr":"x^2-1","var":"x"},"verify_mode":"multiset_up_to_unit","oracles":{"sympy":{"status":"ok","roots":[{"expr":"1","mult":1}],"unit":"1"}},"consensus":"agreed","expected":{"roots":[{"expr":"1","mult":1}],"unit":"1"},"probes":[],"tier":"core"}"#,
        );
        assert_eq!(
            observed_failure_reason(&solve_case, "timed out after 10.0s (per-case budget 10s)"),
            "timeout"
        );
        assert_eq!(
            observed_failure_reason(&solve_case, "solution set mismatch: got [], expected [1]"),
            "bug"
        );
        let limit_case = first_case(
            r#"{"id":"limit_reason","domain":"limit","source":"curated:test","op":"limit","inputs":{"expr":"sin(x)/x","var":"x","point":"0","dir":"both"},"verify_mode":"exact_canonical","oracles":{"sympy":{"status":"ok","expr":"1"}},"consensus":"agreed","expected":{"expr":"1"},"probes":[],"tier":"core"}"#,
        );
        assert_eq!(
            observed_failure_reason(
                &limit_case,
                "probe evaluation failed: numeric evaluation error: unsupported operation: limit"
            ),
            "unsupported_op"
        );
        assert!(is_runner_error(
            "exact_canonical expected payload needs `expr`, `exprs` or `value`"
        ));
    }
}
