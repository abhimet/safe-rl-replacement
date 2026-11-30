"""Launch the demonstrations and verify the saved experiments."""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Public entry points. Internal experiment commands remain available below.
COMMANDS = {
    "demo": ["navigation_study/navigation_demo.py", "demo"],
    "compare": ["navigation_study/baseline_demo.py"],
    "navigation": ["navigation_study/preference_demo.py", "--refinement"],
}
RESEARCH_COMMANDS = {
    "demo-preferences": ["navigation_study/preference_demo.py"],
    "train-preferences": ["navigation_study/preference_study.py"],
    "evaluate-preferences": ["navigation_study/evaluate_preferences.py"],
    "evaluate-refinement": ["navigation_study/evaluate_all_unsafe.py"],
    "check": ["navigation_study/validate_navigation_results.py"],
    "check-gym": ["-m", "pytest", "-q", "tests/test_gymnasium_contract.py"],
    "verify-core": ["reproduce.py", "verify"],
    "verify-core-fast": ["navigation_study/validate_original_results.py"],
    "verify-extension": ["navigation_study/validate_navigation_results.py", "--full"],
    "audit-decisions": ["navigation_study/decision_audit.py"],
    "verify-generalization": ["navigation_study/generalization.py"],
    "verify-navigation": ["navigation_study/navigation_training.py", "verify"],
    "test-core": ["reproduce.py", "smoke"],
    "train-extension": ["navigation_study/navigation_training.py", "train-one"],
}


def run(command, extra=()):
    return subprocess.call([sys.executable, *command, *extra], cwd=ROOT)


def verify():
    """Check the environment, original evidence, and saved-policy demos."""
    checks = (
        ("Gymnasium API and reference dynamics", RESEARCH_COMMANDS["check-gym"]),
        ("Saved artifacts and safety trajectories", RESEARCH_COMMANDS["check"]),
        ("Navigation comparison trajectories", [*COMMANDS["navigation"], "--check"]),
        ("Original ten-seed evaluation", RESEARCH_COMMANDS["verify-core-fast"]),
    )
    failed = []
    for label, command in checks:
        print(f"\n=== {label} ===", flush=True)
        if run(command):
            failed.append(label)
    if failed:
        print("\nVerification failed: " + "; ".join(failed), file=sys.stderr)
        return 1
    print("\nPASS: all four verification stages. No models retrained.")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="MSML635 — Learning-aware action replacement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Commands:
  demo        Main safety demonstration (default)          http://127.0.0.1:8772
  compare     Published-method comparison                 http://127.0.0.1:8773
  navigation  Navigation improvement comparison           http://127.0.0.1:8774
  verify      Gymnasium, saved models and original results (no training)

Install dependencies: python -m pip install -r requirements-navigation.txt
Use Ctrl+C to stop a demonstration. See README.md for the research documentation.""",
    )
    parser.add_argument("command", nargs="?", default="demo", metavar="command")
    if not argv or argv[0].startswith("-"):
        if argv and argv[0] in ("-h", "--help"):
            parser.print_help()
            return 0
        command, extra = "demo", argv
    else:
        command, extra = argv[0], argv[1:]
    commands = {**COMMANDS, **RESEARCH_COMMANDS}
    if command not in commands and command != "verify":
        parser.error(f"unknown command {command!r}; see --help")
    if command == "verify" and extra:
        if extra in (["--help"], ["-h"]):
            print("Usage: python project.py verify\nRuns four saved-artifact and environment checks; no training.")
            return 0
        parser.error("verify takes no additional arguments")
    if importlib.util.find_spec("gymnasium") is None:
        print("Gymnasium is required. Install dependencies first:\n"
              "  python -m pip install -r requirements-navigation.txt", file=sys.stderr)
        return 1
    try:
        return verify() if command == "verify" else run(commands[command], extra)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
