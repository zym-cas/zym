//! End-to-end throughput on the frozen simplify/trig corpus.
//!
//! Reads the 149 `simplify` records from `simplify.jsonl` and the 122
//! `trigsimp`/`fu` records from `trig.jsonl`, parses every input once, and
//! times complete sweeps of the matching public entry point. This is the
//! benchmark behind `docs/perf/batch-o5-simplify-soundness-perf-2026-12.md`.

use std::hint::black_box;
use std::time::Instant;

use zym_core::{Arena, ExprId};
use zym_rules::{fu, simplify, trigsimp};
use zym_syntax::parse_infix;

const SIMPLIFY: &str = include_str!("../crates/zym/tests/corpus_data/simplify.jsonl");
const TRIG: &str = include_str!("../crates/zym/tests/corpus_data/trig.jsonl");

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Simplify,
    TrigSimp,
    Fu,
}

fn op_of(line: &str) -> Option<Op> {
    let op = field(line, "op")?;
    match op {
        "simplify" => Some(Op::Simplify),
        "trigsimp" => Some(Op::TrigSimp),
        "fu" => Some(Op::Fu),
        _ => None,
    }
}

/// Extracts a flat JSON string field (`"key":"value"`), corpus fields contain
/// no escaped quotes.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let start = line.find(&pat)? + pat.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn load_corpus(arena: &Arena) -> Vec<(Op, ExprId, String)> {
    let mut out = Vec::new();
    for text in [SIMPLIFY, TRIG] {
        for line in text.lines() {
            let Some(op) = op_of(line) else {
                continue;
            };
            let Some(expr) = field(line, "expr") else {
                continue;
            };
            let Ok(id) = parse_infix(arena, expr) else {
                panic!("corpus expression does not parse: {expr}");
            };
            out.push((op, id, expr.to_string()));
        }
    }
    out
}

fn run_one(arena: &Arena, op: Op, id: ExprId) -> ExprId {
    match op {
        Op::Simplify => simplify(arena, id),
        Op::TrigSimp => trigsimp(arena, id),
        Op::Fu => fu(arena, id),
    }
}

fn main() {
    let arena = Arena::new(16);
    let cases = load_corpus(&arena);
    let n_simplify = cases.iter().filter(|(op, ..)| *op == Op::Simplify).count();
    let n_trigsimp = cases.iter().filter(|(op, ..)| *op == Op::TrigSimp).count();
    let n_fu = cases.iter().filter(|(op, ..)| *op == Op::Fu).count();
    println!(
        "corpus: {} cases (simplify {}, trigsimp {}, fu {})",
        cases.len(),
        n_simplify,
        n_trigsimp,
        n_fu
    );

    // Warm every path once (ground caches, lazy rule tables).
    for &(op, id, _) in &cases {
        black_box(run_one(&arena, op, id));
    }

    let rounds = 30u32;
    let mut samples = Vec::with_capacity(rounds as usize);
    for _ in 0..rounds {
        let started = Instant::now();
        for &(op, id, _) in &cases {
            black_box(run_one(&arena, op, id));
        }
        samples.push(started.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = samples[samples.len() / 2];
    let min = samples[0];
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    println!(
        "sweep: median {median:.3} ms | min {min:.3} ms | mean {mean:.3} ms | {:.1} us/case",
        median * 1e3 / cases.len() as f64
    );

    for (label, group) in [
        ("simplify", Op::Simplify),
        ("trigsimp", Op::TrigSimp),
        ("fu", Op::Fu),
    ] {
        let group_cases: Vec<ExprId> = cases
            .iter()
            .filter(|(op, ..)| *op == group)
            .map(|&(_, id, _)| id)
            .collect();
        let mut best = f64::INFINITY;
        let mut group_median = Vec::with_capacity(rounds as usize);
        for _ in 0..rounds {
            let started = Instant::now();
            for &id in &group_cases {
                black_box(run_one(&arena, group, id));
            }
            let ms = started.elapsed().as_secs_f64() * 1e3;
            best = best.min(ms);
            group_median.push(ms);
        }
        group_median.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  {label:<9} n={:<4} median {:.3} ms | min {:.3} ms",
            group_cases.len(),
            group_median[group_median.len() / 2],
            best
        );
    }

    // Polynomial non-fraction shapes: the `HAS_NON_POS_INT_POW` gate must make
    // these skip `rat_normal`/`cancel` entirely.
    for text in ["(a + b)^12", "x^5 + 3*x^2 + 1", "x^5 + 3*x^2 + 1 + y^3"] {
        let id = parse_infix(&arena, text).expect("parse");
        let iters = 20_000u32;
        for _ in 0..100 {
            black_box(simplify(&arena, id));
        }
        let started = Instant::now();
        for _ in 0..iters {
            black_box(simplify(&arena, id));
        }
        let secs = started.elapsed().as_secs_f64();
        println!(
            "poly simplify({text}): {:.1} ns/iter ({iters} iters)",
            secs * 1e9 / iters as f64
        );
    }
}
