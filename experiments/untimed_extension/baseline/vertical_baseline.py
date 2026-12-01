"""Reproduce the two- and four-particle vertical-launch fits."""
import argparse

import numpy as np

import study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--profiles", nargs="+", choices=study.PROFILES, default=study.PROFILES)
    options = parser.parse_args()
    study.XY0 = np.array([[.003, .035], [.004, .965], [.006, .070], [.008, .930]])
    study.V0 = np.array([[0., 3.8], [0., -3.8], [0., 3.2], [0., -4.4]])
    options.counts = [2, 4]
    options.methods = ["projected"]
    options.noise = [0., .0002]
    options.modes = 12
    options.points = 97
    options.maxiter = 350
    options.starts = 2
    options.seed = 6418
    study.run(options)


if __name__ == "__main__":
    main()
