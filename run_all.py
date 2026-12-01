#!/usr/bin/env python3
"""Reproduces Figures 1-5 and Tables 1-4 of the manuscript.

Usage (from this folder, on Windows, macOS or Linux):
    python run_all.py              # run every step
    python run_all.py table2 fig5  # run only the named steps (in the order below)

Each step runs a script in code/ with the same Python interpreter. Steps depend on earlier ones:
table1 writes the out-of-sample predictions, table3_fig4 the calibration results,
and table2, fig4 and fig5 read them.
"""
import os, subprocess, sys, time
from pathlib import Path

CODE = Path(__file__).resolve().parent / "code"
STEPS = [  # (name, script arguments, section and output)
    ("fig1",        ["fig1.py"],          "3.2  Figure 1"),
    ("fig2",        ["fig2.py"],          "3.4  Figure 2"),
    ("fig3",        ["fig3.py"],          "3.4  Figure 3 (a, b)"),
    ("table1",      ["table1.py"],        "4.1  Table 1 (+ out-of-sample predictions used below)"),
    ("table3_fig4", ["table3_fig4.py"],   "4.4  Table 3 (+ calibration results used by Table 2)"),
    ("table2",      ["table2.py"],        "4.2  Table 2"),
    ("table_s17",   ["table_s17.py"],     "4.2  Table 1 rows 9 and 11, Table S17"),
    ("fig4",        ["fig4.py"],          "4.4  Figure 4 (failing station areas from Table 2)"),
    ("table4",      ["table4.py", "2"],   "4.5  Table 4 and Table S5 (2 worker processes)"),
    ("fig5",        ["fig5.py"],          "4.6  Figure 5"),
    ("compare",     ["compare.py"],       "Reproduced values vs. the manuscript"),
]

def main(selected):
    names = [s[0] for s in STEPS]
    unknown = [s for s in selected if s not in names]
    if unknown:
        sys.exit(f"Unknown step(s): {', '.join(unknown)}. Choose from: {', '.join(names)}")
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")   # avoid thread oversubscription in LightGBM and GPBoost
    env.setdefault("PYTHONIOENCODING", "utf-8")
    t0 = time.time()
    for name, args, label in STEPS:
        if selected and name not in selected:
            continue
        print(f"\n=== {label}  [{name}] ===", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable] + args, cwd=CODE, env=env)
        if r.returncode != 0:
            sys.exit(f"Step '{name}' failed (exit code {r.returncode}); later steps were not run.")
        print(f"--- {name} finished in {(time.time() - t) / 60:.1f} min", flush=True)
    print(f"\nAll requested steps finished in {(time.time() - t0) / 60:.1f} min. "
          f"Outputs are in {CODE.parent / 'output'}.")

if __name__ == "__main__":
    main(sys.argv[1:])
