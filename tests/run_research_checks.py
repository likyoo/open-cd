"""Execute the same pytest-compatible tests without installing any dependencies."""

import inspect
import runpy
import tempfile
from pathlib import Path

if __name__ == "__main__":
    count = 0
    for name, test in runpy.run_path(str(Path(__file__).with_name("test_research_discovery.py"))).items():
        if name.startswith("test_") and callable(test):
            with tempfile.TemporaryDirectory() as temporary:
                test(Path(temporary)) if inspect.signature(test).parameters else test()
            count += 1
            print(f"PASS {name}")
    print(f"{count} research checks passed (direct Python assertions; pytest not installed)")
