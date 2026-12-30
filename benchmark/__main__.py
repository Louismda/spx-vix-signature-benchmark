"""Command-line entry point for the benchmark."""

import argparse

from .experiment import SETTINGS, run
from .report import figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(SETTINGS), default="quick")
    parser.add_argument("--bounds", choices=("selected", "all", "off"), default="selected")
    parser.add_argument("--seed", type=int, default=94732)
    parser.add_argument("--output", default="results")
    arguments = parser.parse_args()
    tables = run(arguments.mode, None if arguments.bounds == "off" else arguments.bounds,
                 arguments.output, arguments.seed)
    figures(tables["prices"], arguments.output, tables["bounds"])


if __name__ == "__main__":
    main()
