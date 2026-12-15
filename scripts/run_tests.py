"""Lanceur minimal sans pytest (utile hors ligne). En temps normal : `pytest`."""
import importlib
import inspect
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
failed = passed = 0
for mod_path in sorted(Path("tests").glob("test_*.py")):
    mod = importlib.import_module(f"tests.{mod_path.stem}")
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_") and not inspect.signature(fn).parameters.keys() - {"tmp_path"}:
            try:
                fn()
                passed += 1
                print(f"OK    {mod_path.stem}::{name}")
            except Exception:  # noqa: BLE001
                failed += 1
                print(f"ECHEC {mod_path.stem}::{name}")
                traceback.print_exc()
print(f"\n{passed} réussis, {failed} en échec")
raise SystemExit(1 if failed else 0)
