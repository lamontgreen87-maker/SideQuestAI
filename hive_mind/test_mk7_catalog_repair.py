"""Regression tests for Mk7 real-world catalog loader & deterministic syntax repairs."""
import ast
import codebot


def test_fast_mechanical_repair_fixes_dual_with_indent_from_ast_guard() -> None:
    broken = (
        "import os, json, h5py, numpy as np\n"
        "with h5py.File('h1.hdf5', 'r') as f:\n"
        "h1 = np.array(f['strain']['Strain'][()])\n"
        "with h5py.File('l1.hdf5', 'r') as f:\n"
        "l1 = np.array(f['strain']['Strain'][()])\n"
        "print('SEC1_OUT=1.23 | aux=4.56')\n"
        "print('PASS')\n"
    )
    err = "AST security/integrity guard rejected script: syntax_error: line 3: expected an indented block after 'with' statement on line 2"
    fixed = codebot._fast_mechanical_repair(broken, err)
    assert fixed is not None
    ast.parse(fixed)
    assert "    h1 = np.array(" in fixed
    assert "    l1 = np.array(" in fixed


def test_fast_mechanical_repair_fixes_top_level_return() -> None:
    broken = (
        "t_stat = 2.41\n"
        "p_val = 0.008\n"
        "print(f'SEC2_OUT={t_stat:.4f} | aux={p_val:.4f}')\n"
        "print('PASS')\n"
        "return t_stat, p_val\n"
    )
    err = "SyntaxError: 'return' outside function"
    fixed = codebot._fast_mechanical_repair(broken, err)
    assert fixed is not None
    ast.parse(fixed)
    assert "_ret_val = t_stat, p_val" in fixed


def test_fast_mechanical_repair_fixes_sparse_catalog_float_check() -> None:
    broken = (
        "import math\n"
        "raw_rows = [{'porb_h': 8.2, 'dist_kpc': 2.5}, {'porb_h': None, 'dist_kpc': 3.1}]\n"
        "rows = [r for r in raw_rows if all(r.get(k) is not None and isinstance(float(r[k]), (int, float)) and math.isfinite(float(r[k])) for k in ['porb_h', 'dist_kpc'])]\n"
        "print(f'SEC1_OUT={len(rows)} | aux=1.0')\n"
        "print('PASS')\n"
    )
    err = "TypeError: float() argument must be a string or a real number, not 'NoneType'"
    fixed = codebot._fast_mechanical_repair(broken, err)
    assert fixed is not None
    ast.parse(fixed)
    assert "isinstance(r.get(k), (int, float))" in fixed


def test_fast_mechanical_repair_trims_truncated_tail_after_pass() -> None:
    broken = (
        "x = 1.2345\n"
        "print(f'SEC1_OUT={x:.4f} | aux=0.5')\n"
        "print('PASS')\n"
        "extra = {'a': [1, 2\n"
    )
    err = "AST security/integrity guard rejected script: syntax_error: line 4: '{' was never closed"
    fixed = codebot._fast_mechanical_repair(broken, err)
    assert fixed is not None
    ast.parse(fixed)
    assert "extra =" not in fixed
