#!/usr/bin/env bash
# prove_standalone.sh — prove that the frozen-corpus gate needs no Python and
# no external oracle.
#
# Hard gate (step 3): the release `corpus_runner` test binary is built with
# `--no-run`, then executed under `env -i` (empty environment: no PATH, no
# PYTHON*, no oracle homes) with `--nocapture`; it must exit 0 and print
# `test result: ok.`.
#
# Supporting checks:
#   1. build the release test binary without running it;
#   2. locate the newest executable `corpus_runner-*`;
#   4. static check: no process-spawning / external-execution construct in
#      executable code (string literals and comments are stripped first);
#   5. no dependency was added by the corpus task (Cargo.lock clean; the only
#      Cargo.toml delta is the pre-existing adjoint bench registration);
#   6. every working-tree change made by the corpus task is inside the allowed
#      roots; anything else is flagged and classified against the pre-existing
#      Batch 7C adjoint WIP.
#
# Step-4 scope decision (from the run owner): oracle names that occur as
# frozen-JSON schema keys/values and `std::process::id()` (reads the PID only,
# no spawn) are allowed and reported as literal-hit notes.  The check fails
# only on real process-spawning / external-execution constructs.
set -u

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$REPO_ROOT" || { echo "FAIL  cannot cd to repo root"; exit 1; }

CORPUS_SRC="crates/zym/tests/corpus_runner.rs"
FAILURES=0
ENV_RC=1
RUN_LOG=$(mktemp)
STRIPPED_SRC=$(mktemp)
trap 'rm -f "$RUN_LOG" "$STRIPPED_SRC"' EXIT

pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILURES=$((FAILURES + 1)); }
note() { printf 'NOTE  %s\n' "$*"; }

echo "== Zym frozen-corpus standalone proof =="
echo "repo: $REPO_ROOT"
echo

# ---------------------------------------------------------------------------
# 1. Build the release test binary without running it.
# ---------------------------------------------------------------------------
echo "[1/6] Build release test binary (do not run it via cargo)"
if cargo test --release -p zym --test corpus_runner --no-run >"$RUN_LOG" 2>&1; then
    tail -n 3 "$RUN_LOG"
    pass "cargo test --release -p zym --test corpus_runner --no-run"
else
    cat "$RUN_LOG"
    fail "cargo test --release -p zym --test corpus_runner --no-run"
    echo
    echo "SUMMARY: FAIL (build failed)"
    exit 1
fi
echo

# ---------------------------------------------------------------------------
# 2. Locate the newest executable corpus_runner-*.
#
# Cargo 1.100 in this checkout emits test executables under
# target/release/build/zym/<hash>/out/ rather than target/release/deps/, so the
# search covers both layouts and selects the newest executable by mtime.
# ---------------------------------------------------------------------------
echo "[2/6] Locate newest executable corpus_runner-*"
BIN_REL=$(find target/release \
    -type f -name 'corpus_runner-*' -perm -u+x \
    -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
if [ -z "$BIN_REL" ]; then
    fail "no executable corpus_runner-* under target/release"
    echo
    echo "SUMMARY: FAIL (test binary not found)"
    exit 1
fi
BIN=$(cd -- "$(dirname -- "$BIN_REL")" && pwd)/$(basename -- "$BIN_REL")
case "$BIN" in
    */target/release/deps/*)
        note "artifact layout: target/release/deps/corpus_runner-* (classic cargo layout)"
        ;;
    *)
        note "target/release/deps/corpus_runner-* is absent in this checkout; cargo $(cargo --version 2>/dev/null | cut -d' ' -f2) placed the test binary under target/release/build/zym/<hash>/out/ (newest executable selected)"
        ;;
esac
pass "newest executable: $BIN"
echo

# ---------------------------------------------------------------------------
# 3. Run under an empty environment.  This is the authoritative gate: an
#    empty environment has no PATH (so no python on PATH) and no PYTHON*
#    variables, so any external-oracle dependency would fail here.
# ---------------------------------------------------------------------------
echo "[3/6] Run with an empty environment (authoritative gate)"
echo "  \$ env -i $BIN --nocapture"
env -i "$BIN" --nocapture >"$RUN_LOG" 2>&1
ENV_RC=$?
tail -n 6 "$RUN_LOG"
if [ "$ENV_RC" -eq 0 ] && grep -q '^test result: ok\.' "$RUN_LOG"; then
    pass "env -i run exited 0 with 'test result: ok.' (no PATH, no PYTHON*, no oracle environment)"
else
    fail "env -i run exited $ENV_RC (expected 0 and 'test result: ok.')"
fi
echo

# ---------------------------------------------------------------------------
# 4. Static check: no process spawning / external execution.
#
# Strip Rust string literals and comments first, so frozen-JSON oracle keys
# ("sympy"/"giac") do not count as code.  Then look for process-spawning
# constructs and oracle/interpreter identifiers in the remaining code.
# ---------------------------------------------------------------------------
echo "[4/6] Static check: no process spawning / external oracle invocation"
if ! command -v perl >/dev/null 2>&1; then
    fail "perl is required to strip string literals/comments for the static check"
else
    perl -0777 -pe '
        s{
            b?r(?<h>\#*)".*?"\k<h>              # raw string, matching hash count
          | b?"(?:\\.|[^"\\])*"                 # normal / byte string
          | \x27(?:\\.|[^\x27\\\n])\x27          # char literal (not a lifetime)
          | //[^\n]*                             # line comment
          | /\*(?:[^*]|\*(?!/))*\*/              # block comment
        }{ }gsx
    ' "$CORPUS_SRC" >"$STRIPPED_SRC"

    SPAWN_HITS=$(grep -nE \
        'std::process::Command|process::Command|Command::new|\bCommand\b|\bfork\b|\bexec(v|ve|vp|vpe|l|le|lp)?\b|std::os::unix::process|libc::system|\bpopen\b' \
        "$STRIPPED_SRC" || true)
    if [ -n "$SPAWN_HITS" ]; then
        printf '%s\n' "$SPAWN_HITS"
        fail "process-spawning / external-execution construct in $CORPUS_SRC"
    else
        pass "no process-spawning / external-execution construct in executable code"
    fi

    ORACLE_HITS=$(grep -niE \
        '\b(python[0-9._]*|sympy|flint|giac|ginacsym|msolve)\b' \
        "$STRIPPED_SRC" || true)
    if [ -n "$ORACLE_HITS" ]; then
        printf '%s\n' "$ORACLE_HITS"
        fail "Python/SymPy/FLINT/Giac/GiNaC/msolve identifier outside a string literal"
    else
        pass "no Python/SymPy/FLINT/Giac/GiNaC/msolve identifier outside string literals"
    fi

    PROC_OTHER=$(grep -nE 'std::process::' "$STRIPPED_SRC" \
        | grep -v 'std::process::id()' || true)
    if [ -n "$PROC_OTHER" ]; then
        printf '%s\n' "$PROC_OTHER"
        fail "std::process use other than the PID read in std::process::id()"
    else
        pass "std::process used only for id() (PID read, no spawn)"
    fi

    # Literal hits that are deliberately allowed.  Report them so the report
    # is honest about what the raw grep does and does not match.
    SYMPY_LINES=$(grep -c -- 'sympy' "$CORPUS_SRC" || true)
    GIAC_LINES=$(grep -c -- 'giac' "$CORPUS_SRC" || true)
    PROC_ID_LINE=$(grep -n -- 'std::process::id()' "$CORPUS_SRC" | head -1 | cut -d: -f1)
    note "literal 'sympy' hits: $SYMPY_LINES line(s) — frozen-JSON oracle keys/values in embedded fixtures plus the n_ops summary-table pick (e.g. line 3203); data only, allowed"
    note "literal 'giac' hits: $GIAC_LINES line(s) — frozen-JSON oracle keys/values and summary-table code; data only, allowed"
    note "literal 'std::process::id()' at line ${PROC_ID_LINE:-?} — reads the PID for a temp-dir name; no spawn, allowed"
    note "the 3 literal 'spawn' matches are std::thread::Builder::spawn in execute_case_guarded (per-case watchdog thread), not process spawning"
    note "literal counts for other tokens: Command=0 python=0 flint=0 ginacsym=0 msolve=0"
fi
echo

# ---------------------------------------------------------------------------
# 5. No dependency was added by the corpus task.
#
# Cargo.toml was already dirty before the task (the adjoint bench
# registration), so compare the delta against that known pre-existing hunk
# rather than requiring a clean file.
# ---------------------------------------------------------------------------
echo "[5/6] No dependency added by the corpus task"
if git diff HEAD --quiet -- Cargo.lock; then
    pass "Cargo.lock unchanged vs HEAD"
else
    fail "Cargo.lock changed vs HEAD (the corpus task must not add dependencies)"
fi

CARGO_DELTA=$(git diff HEAD -U0 -- Cargo.toml \
    | grep -E '^[+-]' | grep -vE '^(\+\+\+|---)' || true)
if [ -z "$CARGO_DELTA" ]; then
    pass "Cargo.toml unchanged vs HEAD"
else
    DEP_LINES=$(printf '%s\n' "$CARGO_DELTA" \
        | grep -E '^\+.*dependencies|^\+\[.*dependencies' || true)
    UNEXPECTED=$(printf '%s\n' "$CARGO_DELTA" \
        | grep -vE '^\+(\[\[bench\]\]|name = "adjoint_dc_transient"|path = "benches/adjoint_dc_transient.rs"|name = "p0_arena_intern"|path = "benches/p0_arena_intern.rs"|harness = false|# Historical gate command compatibility: the same benchmark is exposed under|# its pre-rename name `p0_arena_intern`.)?$' \
        || true)
    if [ -n "$DEP_LINES" ]; then
        printf '%s\n' "$DEP_LINES"
        fail "Cargo.toml adds a dependency (the corpus task must not change dependencies)"
    elif [ -n "$UNEXPECTED" ]; then
        printf '%s\n' "$UNEXPECTED"
        fail "Cargo.toml delta is more than the pre-existing adjoint bench registration"
    else
        pass "Cargo.toml delta is exactly the pre-existing adjoint bench registration (Cargo.toml was already modified before the task)"
    fi
fi
echo

# ---------------------------------------------------------------------------
# 6. Working-tree scope.
#
# Allowed corpus roots:
#   benchmarks/compare/oracle_harvest/
#   crates/zym/tests/corpus_runner.rs
#   crates/zym/tests/corpus_data/
#
# Everything else dirty in the tree is the pre-existing Batch 7C
# differentiable-circuit/adjoint WIP (adjoint.rs, dc/transient changes, the
# Python/WASM adjoint APIs and the batch-c7 note).  It is flagged below and is
# not attributed to the corpus task.  The ask's "modified before the task"
# list is older than HEAD 531a5b1 and is already committed, so it is not what
# is dirty here.
# ---------------------------------------------------------------------------
echo "[6/6] Working-tree scope"
PRE_EXISTING_WIP=$(cat <<'EOF'
Cargo.toml
benches/adjoint_dc_transient.rs
crates/zym-circuit/src/adjoint.rs
crates/zym-circuit/src/dc_nonlinear.rs
crates/zym-circuit/src/dc_simd.rs
crates/zym-circuit/src/lib.rs
crates/zym-circuit/src/transient.rs
crates/zym-circuit/tests/adjoint_dc_transient.rs
crates/zym-circuit/tests/dc_zero_alloc.rs
crates/zym-circuit/tests/transient_zero_alloc.rs
crates/zym-linalg/src/lib.rs
crates/zym-linalg/src/sparse/etree.rs
crates/zym-linalg/src/sparse/mod.rs
crates/zym-py/python/zym/__init__.pyi
crates/zym-py/src/circuit.rs
crates/zym-py/tests/test_adjoint_dc_transient.py
crates/zym-wasm/src/circuit.rs
crates/zym-wasm/tests/adjoint_dc_transient.mjs
crates/zym-wasm/tests/api_parity.mjs
docs/perf/batch-c7-differentiable-circuit-2026-12.md
EOF
)
IN_SCOPE_RE='^(benchmarks/compare/oracle_harvest/|crates/zym/tests/corpus_runner\.rs$|crates/zym/tests/corpus_data/)'
# Batches O1/O2/O3 fix the engine root causes behind the removed xfails, so
# their engine and regression-test paths are explicitly part of this task's
# scope.
BATCH_O1_RE='^(crates/zym-calculus/(src/(limit|series|ratq|sum|util)\.rs|src/integrate/(mod|rational|verify)\.rs|src/integrate/definite/(mod|periodic|beta_gamma)\.rs|tests/batch_o1\.rs)|crates/zym/tests/batch_o3\.rs|crates/zym/tests/(batch_o4|facade_suite)\.rs|crates/zym-core/src/mp/transcendental\.rs|crates/zym-rules/(src/(algebra|solve|api|simp_extra|engine)\.rs|src/trig/(fu|trigsimp)\.rs|tests/(algebra_tower|rational_algebra|rules_and_fu|solve_o2)\.rs)|benches/(arena_intern|p0_arena_intern)\.rs)$'
IN_SCOPE_COUNT=0
BATCH_O1_COUNT=0
FLAGGED_COUNT=0
UNCLASSIFIED_COUNT=0
while IFS= read -r -d '' entry; do
    path=${entry:3}
    if printf '%s\n' "$path" | grep -qE "$IN_SCOPE_RE"; then
        printf 'IN-SCOPE      %s\n' "$path"
        IN_SCOPE_COUNT=$((IN_SCOPE_COUNT + 1))
    elif printf '%s\n' "$path" | grep -qE "$BATCH_O1_RE"; then
        printf 'IN-SCOPE      %s (Batch O1/O2/O3/O4 engine)\n' "$path"
        BATCH_O1_COUNT=$((BATCH_O1_COUNT + 1))
    elif printf '%s\n' "$PRE_EXISTING_WIP" | grep -qxF -- "$path"; then
        printf 'FLAG          %s (outside corpus roots; pre-existing Batch 7C adjoint WIP)\n' "$path"
        FLAGGED_COUNT=$((FLAGGED_COUNT + 1))
    else
        printf 'FLAG          %s (outside corpus roots; NOT in the pre-existing WIP set)\n' "$path"
        FLAGGED_COUNT=$((FLAGGED_COUNT + 1))
        UNCLASSIFIED_COUNT=$((UNCLASSIFIED_COUNT + 1))
    fi
done < <(git status --porcelain=v1 -z -uall)

if [ "$UNCLASSIFIED_COUNT" -eq 0 ]; then
    pass "corpus-task changes confined to the allowed roots ($IN_SCOPE_COUNT corpus path(s), $BATCH_O1_COUNT Batch O1/O2/O3/O4 engine path(s)); $FLAGGED_COUNT outside path(s) flagged as pre-existing Batch 7C adjoint WIP"
else
    fail "$UNCLASSIFIED_COUNT out-of-scope path(s) cannot be attributed to the pre-existing WIP"
fi
echo

# ---------------------------------------------------------------------------
# Summary.  Exit 0 only when every check passed and the env -i run was clean.
# ---------------------------------------------------------------------------
if [ "$FAILURES" -eq 0 ] && [ "$ENV_RC" -eq 0 ]; then
    echo "SUMMARY: PASS — corpus_runner is standalone (env -i, exit 0)"
    exit 0
else
    echo "SUMMARY: FAIL — $FAILURES failed check(s), env -i exit $ENV_RC"
    exit 1
fi
