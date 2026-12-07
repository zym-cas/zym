#!/usr/bin/env python3
"""Curator module for the ``linalg`` domain of the Zym golden corpus.

Ops covered: ``det``, ``solve_linear``, ``hnf``, ``snf``.  Every one of those
ops maps to ``exact_canonical`` in the frozen schema (README §5), so this
domain contributes exact determinant values, ordered solution vectors, and
canonical integer normal forms; probe-bearing cases arise only for ``det``
of a symbolic matrix (the expected scalar has free symbols), and
``multiset_up_to_unit`` is unreachable here because no linalg op uses it.

Sources
-------
* ``det`` matrices from SymPy's BSD-3-Clause test modules
  ``matrices/tests/test_determinant.py`` (``test_determinant``, ``test_det``,
  ``test_issue_13835``).  Only the matrix entries are imported as expression
  strings; no test code is copied.
* Hand-written ``curated:`` cases: classic integer matrices with known
  Hermite/Smith normal forms, Hilbert/Vandermonde/Pascal/circulant
  determinants, and textbook linear systems.  The advertised
  ``benchmarks/compare/harnesses/corpus`` directory holds only the
  ``simplify_10k`` token corpus (verified: no integer matrices there), so
  the HNF/SNF reference matrices are authored here rather than imported.
* GPL/LGPL/source-available engines (FLINT, GiAC, GiNaC, msolve) are
  black-box oracles only; nothing from their test trees is read.

Authoring checks run for this module (not part of the harvest):
``det``/``solve_linear`` values were recomputed with SymPy; ``hnf`` and
``snf`` candidates were kept only when SymPy and python-flint agreed *and*
``common.canonical_row_hnf`` returned a genuinely canonical row HNF (all
five conditions) on the SymPy, direct-input, and FLINT bases.  Candidates
whose HNF canonicalisation was not stable under that shared helper were
dropped rather than shipped with a possibly wrong frozen expected value.

Run:  python3 cases/linalg.py
Writes: cases_raw/linalg.jsonl
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import common as c

SYMPY_DET = "sympy:matrices/tests/test_determinant.py"

# (inputs, sympy test name, tier, note)
DET_SYMPY = [
    ({"entries": [["-3", "2"], ["8", "-5"]]}, "test_determinant", "core", "det_2x2_int"),
    ({"entries": [["x", "1"], ["y", "2*y"]]}, "test_determinant", "core", "det_2x2_symbolic"),
    ({"entries": [["1", "1", "1"], ["1", "2", "3"], ["1", "3", "6"]]}, "test_determinant", "core", "det_3x3_int"),
    ({"entries": [["3", "-2", "0", "5"], ["-2", "1", "-2", "2"], ["0", "-2", "5", "0"], ["5", "0", "3", "4"]]}, "test_determinant", "core", "det_4x4_symm"),
    ({"entries": [["1", "2", "3", "4"], ["5", "6", "7", "8"], ["9", "10", "11", "12"], ["13", "14", "15", "16"]]}, "test_determinant", "core", "det_4x4_rank2"),
    ({"entries": [["3", "2", "0", "0", "0"], ["0", "3", "2", "0", "0"], ["0", "0", "3", "2", "0"], ["0", "0", "0", "3", "2"], ["2", "0", "0", "0", "3"]]}, "test_determinant", "core", "det_5x5_cyclic"),
    ({"entries": [["3", "0", "0", "0"], ["-2", "1", "0", "0"], ["0", "-2", "5", "0"], ["5", "0", "3", "4"]]}, "test_determinant", "core", "det_4x4_triangular"),
    ({"entries": [["1", "0", "0", "0"], ["5", "0", "0", "0"], ["9", "10", "11", "0"], ["13", "14", "15", "16"]]}, "test_determinant", "core", "det_4x4_singular"),
    ({"entries": [["3", "2", "0", "0", "0"], ["0", "3", "2", "0", "0"], ["0", "0", "3", "2", "0"], ["0", "0", "0", "3", "2"], ["0", "0", "0", "0", "3"]]}, "test_determinant", "core", "det_5x5_upper"),
    ({"entries": [["1", "0", "1", "2", "12"], ["2", "0", "1", "1", "4"], ["2", "1", "1", "-1", "3"], ["3", "2", "-1", "1", "8"], ["1", "1", "1", "0", "6"]]}, "test_determinant", "core", "det_5x5_mixed"),
    ({"entries": [["-5", "2", "3", "4", "5"], ["1", "-4", "3", "4", "5"], ["1", "2", "-3", "4", "5"], ["1", "2", "3", "-2", "5"], ["1", "2", "3", "4", "-1"]]}, "test_determinant", "core", "det_5x5_diag_perturbed"),
    ({"entries": [["2", "7", "-1", "3", "2"], ["0", "0", "1", "0", "1"], ["-2", "0", "7", "0", "2"], ["-3", "-2", "4", "5", "3"], ["1", "0", "0", "0", "1"]]}, "test_determinant", "core", "det_5x5_sparse"),
    ({"entries": [["x", "y", "z"], ["1", "0", "0"], ["y", "z", "x"]]}, "test_determinant", "core", "det_3x3_symbolic"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "8"]]}, "test_det", "core", "det_3x3_almost_singular"),
    ({"entries": [["x", "1", "2", "3"], ["4", "5", "6", "7"], ["2", "9", "10", "11"], ["12", "13", "14", "14"]]}, "test_det", "core", "det_4x4_one_param"),
    ({"entries": [["0", "a", "2*a", "3*a"], ["1", "1 + a", "1 + 2*a", "1 + 3*a"], ["2", "2 + a", "2 + 2*a", "2 + 3*a"], ["3", "3 + a", "3 + 2*a", "3 + 3*a"]]}, "test_issue_13835", "core", "det_4x4_rank_def_param"),
    ({"entries": [["0", "a", "2*a", "3*a", "4*a"], ["1", "1 + a", "1 + 2*a", "1 + 3*a", "1 + 4*a"], ["2", "2 + a", "2 + 2*a", "2 + 3*a", "2 + 4*a"], ["3", "3 + a", "3 + 2*a", "3 + 3*a", "3 + 4*a"], ["4", "4 + a", "4 + 2*a", "4 + 3*a", "4 + 4*a"]]}, "test_issue_13835", "frontier", "det_5x5_rank_def_param"),
]

# (inputs, tier, note)
DET_CURATED = [
    ({"entries": [["3", "2"], ["1", "4"]]}, "core", "det_2x2_probe_value"),
    ({"entries": [["a", "b"], ["b", "a"]]}, "core", "det_2x2_symmetric_symbolic"),
    ({"entries": [["x", "1", "1"], ["1", "x", "1"], ["1", "1", "x"]]}, "core", "det_3x3_x_plus_2_x_minus_1_sq"),
    ({"entries": [["1", "a", "a^2"], ["1", "b", "b^2"], ["1", "c", "c^2"]]}, "core", "det_3x3_vandermonde_symbolic"),
    ({"entries": [["1", "x", "x^2", "x^3"], ["1", "y", "y^2", "y^3"], ["1", "z", "z^2", "z^3"], ["1", "a", "a^2", "a^3"]]}, "frontier", "det_4x4_vandermonde_symbolic"),
    ({"entries": [["1", "1/2", "1/3", "1/4"], ["1/2", "1/3", "1/4", "1/5"], ["1/3", "1/4", "1/5", "1/6"], ["1/4", "1/5", "1/6", "1/7"]]}, "core", "det_4x4_hilbert"),
    ({"entries": [["1", "1/2", "1/3", "1/4", "1/5"], ["1/2", "1/3", "1/4", "1/5", "1/6"], ["1/3", "1/4", "1/5", "1/6", "1/7"], ["1/4", "1/5", "1/6", "1/7", "1/8"], ["1/5", "1/6", "1/7", "1/8", "1/9"]]}, "frontier", "det_5x5_hilbert"),
    ({"entries": [["2", "1", "0", "0", "0"], ["1", "2", "1", "0", "0"], ["0", "1", "2", "1", "0"], ["0", "0", "1", "2", "1"], ["0", "0", "0", "1", "2"]]}, "core", "det_5x5_tridiagonal"),
    ({"entries": [["0", "1", "2", "3"], ["-1", "0", "4", "5"], ["-2", "-4", "0", "6"], ["-3", "-5", "-6", "0"]]}, "core", "det_4x4_skew"),
    ({"entries": [["1", "1", "1", "1"], ["1", "2", "3", "4"], ["1", "3", "6", "10"], ["1", "4", "10", "20"]]}, "core", "det_4x4_pascal"),
    ({"entries": [["0", "0", "0", "-1"], ["1", "0", "0", "-1"], ["0", "1", "0", "0"], ["0", "0", "1", "0"]]}, "core", "det_4x4_companion"),
    ({"entries": [["1/2", "1/3"], ["1/4", "1/5"]]}, "core", "det_2x2_rational"),
    ({"entries": [["a", "b", "0"], ["0", "a", "b"], ["b", "0", "a"]]}, "core", "det_3x3_circulant_symbolic"),
    ({"entries": [["a", "b", "0", "0"], ["c", "d", "0", "0"], ["0", "0", "x", "y"], ["0", "0", "z", "1"]]}, "core", "det_4x4_block_symbolic"),
    ({"entries": [["0", "0", "0", "0", "1"], ["0", "0", "0", "1", "0"], ["0", "0", "1", "0", "0"], ["0", "1", "0", "0", "0"], ["1", "0", "0", "0", "0"]]}, "core", "det_5x5_reverse_perm"),
    ({"entries": [["1", "2", "4", "8"], ["1", "3", "9", "27"], ["1", "5", "25", "125"], ["1", "7", "49", "343"]]}, "core", "det_4x4_vandermonde_int"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["0", "7", "8"]]}, "core", "det_3x3_hessenberg"),
    ({"entries": [["2", "1", "1", "1"], ["1", "2", "1", "1"], ["1", "1", "2", "1"], ["1", "1", "1", "2"]]}, "core", "det_4x4_diag2_off1"),
    ({"entries": [["1", "2", "3", "4"], ["2", "3", "4", "1"], ["3", "4", "1", "2"], ["4", "1", "2", "3"]]}, "core", "det_4x4_circulant_int"),
    ({"entries": [["0", "1", "2", "3", "4"], ["-1", "0", "5", "6", "7"], ["-2", "-5", "0", "8", "9"], ["-3", "-6", "-8", "0", "10"], ["-4", "-7", "-9", "-10", "0"]]}, "core", "det_5x5_skew_odd"),
]

# (inputs, tier, note)
SOLVE_LINEAR = [
    ({"entries": [["1", "1"], ["1", "-1"]], "rhs": ["3", "1"], "vars": ["x", "y"]}, "core", "solve_2x2_sign"),
    ({"entries": [["2", "1"], ["1", "3"]], "rhs": ["5", "10"], "vars": ["x", "y"]}, "core", "solve_2x2_int"),
    ({"entries": [["2", "1", "-1"], ["-3", "-1", "2"], ["-2", "1", "2"]], "rhs": ["8", "-11", "-3"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_classic"),
    ({"entries": [["1", "1", "1"], ["0", "2", "5"], ["2", "5", "-1"]], "rhs": ["6", "-4", "27"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_mixed"),
    ({"entries": [["1", "1", "1"], ["1", "2", "3"], ["1", "4", "9"]], "rhs": ["3", "6", "14"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_unit"),
    ({"entries": [["0", "1", "1"], ["1", "0", "1"], ["1", "1", "0"]], "rhs": ["3", "4", "5"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_zero_diag"),
    ({"entries": [["1", "1", "1", "1"], ["1", "2", "4", "8"], ["1", "3", "9", "27"], ["1", "4", "16", "64"]], "rhs": ["10", "49", "142", "313"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_vandermonde"),
    ({"entries": [["2", "1", "0", "0"], ["1", "2", "1", "0"], ["0", "1", "2", "1"], ["0", "0", "1", "2"]], "rhs": ["3", "4", "4", "3"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_tridiagonal"),
    ({"entries": [["1/2", "1/3"], ["1/4", "1/5"]], "rhs": ["1", "1"], "vars": ["x", "y"]}, "core", "solve_2x2_rational"),
    ({"entries": [["1/2", "1/3", "1/4"], ["1/3", "1/4", "1/5"], ["1/4", "1/5", "1/6"]], "rhs": ["1", "1", "1"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_rational"),
    ({"entries": [["a", "b"], ["c", "d"]], "rhs": ["1", "2"], "vars": ["x", "y"]}, "core", "solve_2x2_symbolic"),
    ({"entries": [["a", "1"], ["1", "a"]], "rhs": ["1", "0"], "vars": ["x", "y"]}, "frontier", "solve_2x2_param_singular_at_1"),
    ({"entries": [["a", "b"], ["b", "a"]], "rhs": ["1", "1"], "vars": ["x", "y"]}, "core", "solve_2x2_symmetric_param"),
    ({"entries": [["a", "1", "0"], ["1", "a", "1"], ["0", "1", "a"]], "rhs": ["1", "1", "1"], "vars": ["x", "y", "z"]}, "frontier", "solve_3x3_param_tridiagonal"),
    ({"entries": [["1", "2", "3"], ["2", "5", "3"], ["1", "0", "8"]], "rhs": ["6", "14", "4"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_int_mixed"),
    ({"entries": [["0", "1", "0", "0", "0"], ["1", "0", "0", "0", "0"], ["0", "0", "0", "1", "0"], ["0", "0", "1", "0", "0"], ["0", "0", "0", "0", "1"]], "rhs": ["2", "3", "4", "5", "6"], "vars": ["x", "y", "z", "a", "b"]}, "core", "solve_5x5_permutation"),
    ({"entries": [["1", "2", "3", "4"], ["0", "1", "2", "3"], ["0", "0", "1", "2"], ["0", "0", "0", "1"]], "rhs": ["10", "9", "7", "4"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_triangular"),
    ({"entries": [["2", "1", "0", "0", "0"], ["1", "2", "1", "0", "0"], ["0", "1", "2", "1", "0"], ["0", "0", "1", "2", "1"], ["0", "0", "0", "1", "2"]], "rhs": ["3", "4", "4", "4", "3"], "vars": ["x", "y", "z", "a", "b"]}, "core", "solve_5x5_tridiagonal"),
    ({"entries": [["2", "1", "1"], ["1", "3", "2"], ["1", "0", "0"]], "rhs": ["4", "5", "1"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_permuted_pivot"),
    ({"entries": [["1/2", "1", "0", "0"], ["0", "1/3", "1", "0"], ["0", "0", "1/4", "1"], ["1", "0", "0", "1/5"]], "rhs": ["1", "1", "1", "1"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_rational_band"),
    ({"entries": [["a", "1"], ["1", "b"]], "rhs": ["1", "2"], "vars": ["x", "y"]}, "core", "solve_2x2_two_params"),
    ({"entries": [["1", "2", "0"], ["0", "1", "3"], ["2", "0", "1"]], "rhs": ["5", "7", "4"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_cycle"),
    ({"entries": [["1", "2", "3", "4", "5"], ["0", "1", "2", "3", "4"], ["0", "0", "1", "2", "3"], ["0", "0", "0", "1", "2"], ["0", "0", "0", "0", "1"]], "rhs": ["15", "10", "6", "3", "1"], "vars": ["x", "y", "z", "a", "b"]}, "core", "solve_5x5_upper"),
    ({"entries": [["3", "-1", "0"], ["-1", "3", "-1"], ["0", "-1", "3"]], "rhs": ["1", "0", "1"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_tridiagonal"),
    ({"entries": [["1", "0", "2", "0"], ["0", "1", "0", "2"], ["2", "0", "1", "0"], ["0", "2", "0", "1"]], "rhs": ["4", "6", "4", "6"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_swap_blocks"),
    ({"entries": [["5", "2", "1"], ["1", "4", "2"], ["2", "1", "5"]], "rhs": ["9", "7", "9"], "vars": ["x", "y", "z"]}, "core", "solve_3x3_spd"),
    ({"entries": [["1", "1", "1", "1"], ["1", "-1", "1", "-1"], ["1", "1", "-1", "-1"], ["1", "-1", "-1", "1"]], "rhs": ["4", "2", "0", "0"], "vars": ["x", "y", "z", "a"]}, "core", "solve_4x4_hadamard"),
]

# (inputs, tier, note)
HNF = [
    ({"entries": [["3", "2"], ["1", "4"]]}, "core", "hnf_2x2_lattice"),
    ({"entries": [["5", "0"], ["3", "2"]]}, "core", "hnf_2x2_xgcd"),
    ({"entries": [["4", "6"], ["10", "15"]]}, "core", "hnf_2x2_common_factor"),
    ({"entries": [["12", "6", "4"], ["3", "9", "6"], ["2", "16", "14"]]}, "core", "hnf_3x3_snf_prefix"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]]}, "core", "hnf_3x3_rank2"),
    ({"entries": [["2", "1", "0"], ["1", "3", "1"], ["0", "1", "2"], ["1", "0", "1"]]}, "core", "hnf_4x3_tall_rank3"),
    ({"entries": [["1", "12"], ["0", "8"], ["0", "5"]]}, "core", "hnf_3x2_gcd_rows"),
    ({"entries": [["2", "7"], ["0", "0"], ["0", "0"]]}, "core", "hnf_3x2_zero_rows"),
    ({"entries": [["0", "2"], ["2", "0"]]}, "core", "hnf_2x2_antidiag"),
    ({"entries": [["-2", "1"], ["1", "-3"]]}, "core", "hnf_2x2_negative"),
    ({"entries": [["6", "4"], ["2", "8"]]}, "core", "hnf_2x2_even"),
    ({"entries": [["1", "2", "3"], ["4", "8", "12"], ["2", "4", "6"]]}, "core", "hnf_3x3_rank1"),    ({"entries": [["2", "4", "6"], ["8", "10", "12"], ["14", "16", "18"]]}, "core", "hnf_3x3_rank2_even"),
    ({"entries": [["7", "3", "1"], ["0", "1", "0"], ["0", "0", "1"]]}, "core", "hnf_3x3_unimodular"),
    ({"entries": [["10", "0", "0"], ["0", "15", "0"], ["0", "0", "35"]]}, "core", "hnf_3x3_diagonal"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "10"], ["11", "13", "15"]]}, "core", "hnf_4x3_tall"),
    ({"entries": [["4", "6"], ["10", "14"], ["2", "4"]]}, "core", "hnf_3x2_tall"),
    ({"entries": [["1", "0", "0", "1"], ["0", "1", "0", "1"], ["0", "0", "1", "1"], ["1", "1", "1", "3"]]}, "core", "hnf_4x4_dependent"),
    ({"entries": [["1", "2", "3", "4"], ["5", "6", "7", "8"], ["9", "10", "11", "13"]]}, "core", "hnf_3x4_wide"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"]]}, "core", "hnf_2x3_full"),
    ({"entries": [["2", "4"], ["6", "8"], ["10", "12"]]}, "core", "hnf_3x2_scale"),
    ({"entries": [["10", "9", "8"], ["7", "6", "5"], ["4", "3", "2"]]}, "core", "hnf_3x3_rank2_scaled"),
    ({"entries": [["6", "0", "4"], ["0", "6", "4"], ["4", "4", "4"]]}, "core", "hnf_3x3_blocks"),
]

# (inputs, tier, note)
SNF = [
    ({"entries": [["12", "6", "4", "8"], ["3", "9", "6", "12"], ["2", "16", "14", "28"], ["20", "10", "10", "20"]]}, "frontier", "snf_4x4_invariants"),
    ({"entries": [["2", "4"]]}, "core", "snf_1x2"),
    ({"entries": [["2", "4", "4"], ["-6", "6", "12"], ["10", "-4", "-16"]]}, "core", "snf_3x3_classic"),
    ({"entries": [["2", "0"], ["0", "3"]]}, "core", "snf_2x2_diag"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"]]}, "core", "snf_3x3_rank2"),
    ({"entries": [["1", "2", "3", "4"], ["5", "6", "7", "8"], ["9", "10", "11", "12"], ["13", "14", "15", "16"]]}, "core", "snf_4x4_rank2"),
    ({"entries": [["2", "0", "0"], ["0", "4", "0"], ["0", "0", "8"]]}, "core", "snf_3x3_diag_248"),
    ({"entries": [["6", "0", "0"], ["0", "10", "0"], ["0", "0", "15"]]}, "core", "snf_3x3_diag_6_10_15"),
    ({"entries": [["0", "2"], ["2", "0"]]}, "core", "snf_2x2_antidiag"),
    ({"entries": [["2", "0", "0"], ["0", "0", "0"], ["0", "0", "5"]]}, "core", "snf_3x3_diag_rank2"),
    ({"entries": [["1", "0", "0"], ["0", "2", "0"], ["0", "0", "0"]]}, "core", "snf_3x3_diag_trailing_zero"),
    ({"entries": [["3", "0", "0"], ["0", "5", "0"], ["0", "0", "7"]]}, "core", "snf_3x3_diag_3_5_7"),
    ({"entries": [["4", "0"], ["0", "6"]]}, "core", "snf_2x2_diag_4_6"),
    ({"entries": [["0", "1"], ["1", "0"]]}, "core", "snf_2x2_swap"),
    ({"entries": [["2", "2"], ["2", "2"]]}, "core", "snf_2x2_rank1"),
    ({"entries": [["1", "2"], ["2", "4"]]}, "core", "snf_2x2_rank1_gcd1"),
    ({"entries": [["5", "0", "0"], ["0", "0", "0"], ["0", "0", "0"]]}, "core", "snf_3x3_single_entry"),
    ({"entries": [["1", "2"], ["3", "7"]]}, "core", "snf_2x2_unimodular"),
    ({"entries": [["2", "6"], ["10", "14"]]}, "core", "snf_2x2_gcd16"),
    ({"entries": [["1", "0", "0"], ["0", "3", "0"], ["0", "0", "9"]]}, "core", "snf_3x3_diag_139"),
    ({"entries": [["2", "4", "6"], ["6", "8", "10"], ["10", "12", "14"]]}, "core", "snf_3x3_rank2_arith"),
    ({"entries": [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"], ["10", "11", "12"]]}, "core", "snf_4x3_rank2"),
    ({"entries": [["2", "0", "0", "0"], ["0", "0", "1", "0"], ["0", "0", "0", "3"]]}, "core", "snf_3x4_sparse"),
    ({"entries": [["2", "1"], ["1", "2"]]}, "core", "snf_2x2_3"),
    ({"entries": [["0", "6"], ["6", "0"]]}, "core", "snf_2x2_6_6"),
    ({"entries": [["-2", "4"], ["6", "-8"]]}, "core", "snf_2x2_negative"),
]

# Exotic constructs the linalg schema cannot carry: a matrix cell that is a
# special function, Piecewise/RootOf, or an inert Integral/Sum.  The raw
# list is pre-screened so a future edit cannot silently smuggle one in.
FORBIDDEN_NAMES = {
    "meijerg", "hyper", "besselj", "bessely", "besseli", "besselk",
    "gamma", "zeta", "erf", "erfc", "Piecewise", "RootOf", "Integral",
    "Sum", "Product", "Derivative", "Limit", "Matrix", "MatrixSymbol",
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def _candidate_cells(inputs: dict):
    for key, value in inputs.items():
        if key in ("entries", "rhs"):
            for item in value:
                if isinstance(item, list):
                    for cell in item:
                        yield cell
                else:
                    yield item
        elif key in ("polys",):
            for cell in value:
                yield cell


def _skip_reason(op: str, inputs: dict) -> str | None:
    for cell in _candidate_cells(inputs):
        if not isinstance(cell, str):
            return "non-string cell"
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cell):
            if name in FORBIDDEN_NAMES:
                return "exotic construct %s" % name
        if "**" in cell or ";" in cell:
            return "not Zym infix"
    return None


def build():
    """Return (raw records, Counter of skipped reasons, duplicate count)."""
    skipped = Counter()
    duplicates = 0
    cases = []

    def add(domain, op, inputs, tier, source, note):
        reason = _skip_reason(op, inputs)
        if reason is not None:
            skipped["%s: %s" % (note, reason)] += 1
            return
        try:
            case = c.Case(
                domain=domain,
                source=source,
                op=op,
                inputs=inputs,
                tier=tier,
            )
        except c.ScopeError as exc:
            skipped["%s: scope: %s" % (note, exc)] += 1
            return
        except c.CaseError as exc:
            skipped["%s: schema: %s" % (note, exc)] += 1
            return
        cases.append(case)

    for inputs, test, tier, note in DET_SYMPY:
        add("linalg", "det", inputs, tier, c.prov("sympy", "matrices/tests/test_determinant.py", test), note)
    for inputs, tier, note in DET_CURATED:
        add("linalg", "det", inputs, tier, c.prov("curated", "cases/linalg.py", _slug(note)), note)
    for inputs, tier, note in SOLVE_LINEAR:
        add("linalg", "solve_linear", inputs, tier, c.prov("curated", "cases/linalg.py", _slug(note)), note)
    for inputs, tier, note in HNF:
        add("linalg", "hnf", inputs, tier, c.prov("curated", "cases/linalg.py", _slug(note)), note)
    for inputs, tier, note in SNF:
        add("linalg", "snf", inputs, tier, c.prov("curated", "cases/linalg.py", _slug(note)), note)

    unique, dupes = c.dedupe_cases(cases)
    duplicates += len(dupes)
    records = [
        {
            "id": case.id,
            "domain": case.domain,
            "source": case.source,
            "op": case.op,
            "inputs": case.inputs,
            "verify_mode": case.verify_mode,
            "tier": case.tier,
        }
        for case in unique
    ]
    return records, skipped, duplicates


def main() -> int:
    records, skipped, duplicates = build()
    out = os.path.join(HARNESS, "cases_raw", "linalg.jsonl")
    c.emit_jsonl(out, records)

    by_op = Counter(record["op"] for record in records)
    by_tier = Counter(record["tier"] for record in records)
    print("wrote %d cases to %s" % (len(records), out))
    print("linalg: %d" % len(records))
    for op in ("det", "solve_linear", "hnf", "snf"):
        print("  %-13s %3d" % (op, by_op.get(op, 0)))
    print("  tiers: core=%d frontier=%d" % (by_tier.get("core", 0), by_tier.get("frontier", 0)))
    print("  duplicates skipped: %d" % duplicates)
    print("  out-of-scope skipped: %d" % sum(skipped.values()))
    for reason, count in skipped.most_common(12):
        print("    %3d x %s" % (count, reason))
    return 0


if __name__ == "__main__":
    sys.exit(main())
