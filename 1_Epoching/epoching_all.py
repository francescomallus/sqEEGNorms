"""Run epoching.py for eyes-closed and eyes-open recordings of every diagnostic group.

Inputs:  a CSV with a 'diagnosis' column listing the groups to process, and, per group,
         <project_root>/<diagnosis>/PREP/<diagnosis>_<eyes>.csv (master CSV of preprocessed recordings).
Outputs: <project_root>/<diagnosis>/<EC|EO>_epochs_<duration>s[_ICA]/ (see epoching.py).

Usage:
    python epoching_all.py --counts diagnosis_counts.csv --project_root /path/to/project \
        [--epoch_duration 8] [--runica 0]
"""

import argparse
import os
import shlex
import subprocess
import sys

import pandas as pd

RESAMP_FREQ = 200
AMP_REJECT = {'eeg': 500e-6}
DETREND = 0
EVENT_CODES = {'ec': 1, 'eo': 2}


def main():
    parser = argparse.ArgumentParser(description='Run EO/EC epoching for all diagnostic groups')
    parser.add_argument('--counts', required=True, help='CSV with a diagnosis column')
    parser.add_argument('--project_root', required=True, help='Directory containing one folder per diagnosis')
    parser.add_argument('--epoch_duration', type=int, default=8, help='Epoch length in seconds')
    parser.add_argument('--runica', type=int, default=0, choices=[0, 1], help='1 applies ICA ocular-artifact removal')
    args = parser.parse_args()

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'epoching.py')
    diagnoses = pd.read_csv(args.counts)['diagnosis'].tolist()
    print(f"Found {len(diagnoses)} diagnostic groups to process.")

    for diag in diagnoses:
        print(f"\n=== Processing diagnostic group: {diag} ===")
        for eyes, event_code in EVENT_CODES.items():
            masterpath = os.path.join(args.project_root, diag, 'PREP', f"{diag}_{eyes}.csv")
            destination = os.path.join(args.project_root, diag, f"{eyes.upper()}_epochs_{args.epoch_duration}s")
            os.makedirs(destination, exist_ok=True)

            cmd = (
                f"{shlex.quote(sys.executable)} {shlex.quote(script_path)}"
                f" --control {shlex.quote(diag)}"
                f" --eyes {eyes}"
                f" --event_code {event_code}"
                f" --masterpath {shlex.quote(masterpath)}"
                f" --destination {shlex.quote(destination)}"
                f" --resamp_freq {RESAMP_FREQ}"
                f" --epoch_duration {args.epoch_duration}"
                f" --amp_reject {shlex.quote(str(AMP_REJECT))}"
                f" --detrend {DETREND}"
                f" --runica {args.runica}"
            )
            print(f"Launching: {cmd}")
            result = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Error running {eyes.upper()} for {diag}:")
                print(result.stderr)
            else:
                print(result.stdout)

    print("\nAll epoching jobs completed.")


if __name__ == '__main__':
    main()
