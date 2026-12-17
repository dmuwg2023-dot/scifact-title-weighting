"""Reproduce all experiments in order with a single command."""
import subprocess
import sys
from pathlib import Path

tasks = ["-m unittest -v", "fetch_data.py", "retrieval.py tune", "controls.py tune",
         "retrieval.py test", "controls.py test", "analyze.py", "depth.py", "examples.py",
         "extend.py tune", "extend.py test", "extended_checks.py", "transfer.py",
         "graded_check.py", "plot.py", "plot_comparison.py"]
if __name__ == "__main__":
    for task in tasks:
        print("Running", task, flush=True)
        subprocess.run([sys.executable, *task.split()], check=True, cwd=Path(__file__).resolve().parent)
