#!/usr/bin/env python3
"""Lightweight reproducibility checks for the attack scripts.

This script does not run malware experiments. It verifies that the main
dependencies can be imported and prints the canonical commands used to launch
the MalConv and EMBER-GBDT sweeps.
"""

from __future__ import annotations

import importlib
import sys


REQUIRED_MODULES = [
    "numpy",
    "torch",
    "lief",
    "magic",
    "matplotlib",
    "secml",
    "secml_malware",
    "ember",
    "sklearn",
    "tqdm",
]


MALCONV_COMMAND = """python src/attack_paper_sweep.py \\
  --benign-dir /path/to/benign_pe_files \\
  --malware-dir /path/to/malconv_malware_300 \\
  --output-dir paper_sweep_results \\
  --threshold 0.5 \\
  --population-size 10 \\
  --subsets random75,top75,top50,top20,top10 \\
  --lambda-values 1e-3,1e-5,1e-7,1e-9 \\
  --query-budgets 10,50,100,200 \\
  --seed 42 \\
  --save-evaded"""


EMBER_COMMAND = """EMBER_MODEL_PATH=/path/to/ember_model_2018.txt \\
python src/attack_paper_sweep_ember.py \\
  --benign-dir /path/to/ember_valid_benign_1855 \\
  --malware-dir /path/to/ember_valid_malware_300 \\
  --output-dir paper_sweep_ember_results \\
  --threshold-mode fixed \\
  --threshold 0.0060 \\
  --population-size 10 \\
  --subsets random75,top75,top50,top25,top10 \\
  --lambdas 1e-3,1e-5,1e-7,1e-9 \\
  --query-budgets 10,50,100,200 \\
  --seed 42 \\
  --save-evaded"""


def main() -> int:
    missing = []
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - diagnostic script
            missing.append((module_name, str(exc)))

    if missing:
        print("Missing or failing dependencies:")
        for module_name, error in missing:
            print(f"  - {module_name}: {error}")
        print("\nInstall dependencies with:")
        print("  pip install -r requirements.txt")
        return 1

    print("All required Python modules were imported successfully.\n")
    print("Canonical MalConv command:\n")
    print(MALCONV_COMMAND)
    print("\nCanonical EMBER-GBDT command:\n")
    print(EMBER_COMMAND)
    return 0


if __name__ == "__main__":
    sys.exit(main())
