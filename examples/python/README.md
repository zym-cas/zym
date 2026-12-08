# Zym Python examples (uv)

Two self-checking examples:

* `zym_python_demo.py` — end-to-end tour of the native `import zym` API:
  symbols/LaTeX, circuit `parallel` folding, calculus, fused multi-output
  compilation, zero-copy `eval_into` / `eval_complex_into` /
  `eval_complex_soa_into`, pinned `SweepSession` sweeps, buffer-aliasing guards
  and timings.
* `zym_vs_sympy_demo.py` — loads **both** `zym.sympy_compat` and real `sympy` in
  one process, runs the same symbolic-algebra, simplification (18 functions),
  calculus, circuit, linear-algebra and numeric tasks through each, prints the
  outputs side by side, verifies equivalence, and times the workloads with
  `zym.bench_vs_sympy`.

## Quick start (uv)

```bash
cd examples/python
uv sync
uv run zym_python_demo.py
uv run zym_vs_sympy_demo.py
```

`uv sync` creates `.venv/` and installs `numpy`, `sympy` and `zym`. `zym` is
resolved from `crates/zym-py` (a Maturin mixed Rust/Python package), so the
**first** sync builds the extension from source: it needs a Rust toolchain
(`cargo` on `PATH`) and uv fetches `maturin` as the PEP 517 build backend.
Later syncs are cached and take a few seconds. `uv.lock` pins the resolved
versions; `uv sync --locked` reproduces the exact environment.

Python >= 3.9 is required; uv can provision an interpreter if the machine has
none.

## Without uv (prebuilt wheel)

```bash
cd examples/python
python3 -m venv .venv && . .venv/bin/activate
pip install numpy sympy maturin
maturin build --release -m ../../crates/zym-py/Cargo.toml -o dist
pip install dist/zym-0.2.1-*.whl
python zym_python_demo.py
python zym_vs_sympy_demo.py
```

Any other way of installing the `zym` wheel (for example
`maturin develop --release -m crates/zym-py/Cargo.toml` from an activated
virtual environment) works too — the examples only need `import zym` plus
NumPy (and SymPy for the comparison demo).

## Troubleshooting

* **`uv sync` fails building `zym`** — make sure `cargo --version` works; the
  extension is compiled in release mode on the first sync.
* **`ModuleNotFoundError: No module named 'zym'`** — run the scripts through
  `uv run …` from this directory (or activate `.venv/` manually).
