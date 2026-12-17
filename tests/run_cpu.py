#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Run tests/test_cpu.py with pytest if it is installed, else with this small runner (parametrize and importorskip only)."""
import importlib, inspect, os, sys, traceback
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
try:
    import pytest
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", os.path.join(os.path.dirname(__file__), "test_cpu.py")]))
except ImportError:
    pass
import types
fake = types.ModuleType("pytest")
class Skip(Exception): pass
def importorskip(n):
    try: return importlib.import_module(n)
    except ImportError: raise Skip(n)
def parametrize(name, vals):
    def deco(f): f.params = getattr(f, "params", []) + [(name, list(vals))]; return f
    return deco
fake.importorskip, fake.mark = importorskip, types.SimpleNamespace(parametrize=parametrize); sys.modules["pytest"] = fake
t = importlib.import_module("tests.test_cpu"); ok = bad = skip = 0
for n, f in inspect.getmembers(t, inspect.isfunction):
    if not n.startswith("test_"): continue
    cases = [{}]
    for name, vals in getattr(f, "params", []): cases = [dict(c, **{name: v}) for c in cases for v in vals]
    for c in cases:
        try: f(**c); ok += 1
        except Skip: skip += 1
        except Exception: bad += 1; print("FAILED", n, c); traceback.print_exc()
print(f"{ok} passed, {bad} failed, {skip} skipped"); sys.exit(1 if bad else 0)
