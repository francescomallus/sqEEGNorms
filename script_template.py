"""One-line purpose of the script.

Inputs:  what is read.
Outputs: what is written.

Usage:
    python script_name.py --config configs/paths.yaml [--option value]
"""

import argparse


def main(config_path):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the paths YAML file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.config)
