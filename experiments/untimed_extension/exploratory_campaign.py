"""Reproduce the preliminary clustered layout with unmatched launch speeds."""
import argparse
from pathlib import Path

import campaign

original_releases = campaign.releases


def releases(layout):
    position, velocity = original_releases(layout)
    if layout == "clustered":
        for i, speed in enumerate((.65, .67, .69, .71, .73, .75)):
            velocity[2*i:2*i+2, 1] = (speed, -speed)
    return position, velocity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--profiles", nargs="+", default=["beta5","twin_b3_r30"])
    options = parser.parse_args()
    options.layouts = ["clustered"]
    options.counts = campaign.COUNTS
    options.method = "projected"
    campaign.releases = releases
    campaign.run(options)
