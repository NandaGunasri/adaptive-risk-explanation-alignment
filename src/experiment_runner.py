"""
Master Orchestration Script for Adaptive Risk-Explanation Alignment Experiments.

Executes all experimental stages reproducibly:
1. Baseline Model Training & Scoring (Autoencoder + Isolation Forest)
2. Drift-Triggered Adaptive Recalibration
3. SHAP Explainability Attribution
4. Continuous Risk-Explanation Alignment (REA) & Controls
5. Post-Hoc Benchmark & Scenario Evaluation
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_stage(name: str, script_relpath: str):
    print(f"\n{'='*70}")
    print(f"STAGE: {name} ({script_relpath})")
    print(f"{'='*70}")
    cmd = [PYTHON, str(ROOT / script_relpath)]
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"\n[ERROR] Stage '{name}' failed with return code {result.returncode}.")
        sys.exit(result.returncode)
    print(f"[SUCCESS] Stage '{name}' completed successfully.")


def main():
    parser = argparse.ArgumentParser(description="Adaptive REA Research Experiment Runner")
    parser.add_argument("--baseline", action="store_true", help="Run AE + IF fair baseline experiment")
    parser.add_argument("--drift", action="store_true", help="Run drift-triggered adaptation experiment")
    parser.add_argument("--shap", action="store_true", help="Run SHAP explanation experiment")
    parser.add_argument("--rea", action="store_true", help="Run REA alignment & diagnostic controls")
    parser.add_argument("--eval", action="store_true", help="Run CERT R4.2 scenario & benchmark evaluation")
    parser.add_argument("--all", action="store_true", help="Run all experiment stages in order")

    args = parser.parse_args()

    # If no flags passed, default to --all
    run_all = args.all or not (args.baseline or args.drift or args.shap or args.rea or args.eval)

    if run_all or args.baseline:
        run_stage("Baseline Detection Models", "src/run_cert_ae_if_experiment.py")

    if run_all or args.drift:
        run_stage("Drift & Adaptive Recalibration", "src/run_drift_triggered_experiment.py")

    if run_all or args.shap:
        run_stage("SHAP Feature Attribution", "src/run_shap_experiment.py")

    if run_all or args.rea:
        run_stage("Risk-Explanation Alignment (REA)", "src/run_rea_experiment.py")

    if run_all or args.eval:
        run_stage("Ground-Truth & Scenario Evaluation", "src/run_scenario_evaluation.py")

    print(f"\n{'='*70}")
    print("ALL EXPERIMENTS EXECUTED SUCCESSFULLY.")
    print("Launch dashboard with: streamlit run dashboard/app.py")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
