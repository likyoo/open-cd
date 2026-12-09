"""Run the pytest-compatible assertions when pytest is unavailable; no dependency changes."""

import inspect
import runpy
import tempfile
from pathlib import Path


if __name__ == "__main__":
    count = 0
    for name, test in runpy.run_path(str(Path(__file__).with_name("test_issue_contracts.py"))).items():
        if name.startswith("test_") and callable(test):
            with tempfile.TemporaryDirectory() as directory:
                test(Path(directory)) if inspect.signature(test).parameters else test()
            count += 1
            print(f"PASS {name}")
    print(f"{count} contract checks passed (direct Python execution; pytest not installed)")
