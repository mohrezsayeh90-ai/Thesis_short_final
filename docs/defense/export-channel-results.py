"""Bundle verified phase 2/4 checkpoints and thesis result archives into one HTML."""

import argparse
import base64
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.interpolate import PPoly


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INLET_SHA = "e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9"
WALL_SHA = "722df80b9524c2fc517a2a8d01360f2f5da62a6d895b7e090dcd0b02e13fad62"
STUDY = ROOT / "New_Adaptive_Particle_Results/inverse_rewrite/seed_39421/flat30"


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint: {path}")


def script(html, name):
    return re.search(r'<script id="' + re.escape(name) + r'"[^>]*>(.*?)</script>', html, re.S)[1]


def base64_bytes(value):
    return base64.b64encode(value).decode("ascii")


def inlet_bank(path):
    verify(path, INLET_SHA)
    weights, layers = [], []
    offset = 0
    with np.load(path, allow_pickle=False) as archive:
        for network in range(4):  # psi branch, pressure branch, pressure trunk, psi trunk
            net = []
            for layer in range(7):
                bias = archive[f"parameter_{network * 14 + layer * 2}"]
                weight = archive[f"parameter_{network * 14 + layer * 2 + 1}"]
                n, m = weight.shape
                assert bias.shape == (m,)
                net.append([offset, n, m])
                weights.extend((weight.ravel(), bias))
                offset += n * m + m
            layers.append(net)
    return {"weights": base64_bytes(np.concatenate(weights).astype("<f4").tobytes()), "layers": layers}


def wall_bank(path, reference_html):
    verify(path, WALL_SHA)
    weights = base64.b64decode(script(reference_html, "weights"), validate=True)
    engine = base64.b64decode(script(reference_html, "wasm"), validate=True)
    assert engine.startswith(b"\x00asm")
    # Validate the uploaded app's prepacked WASM weights against all 56 arrays.
    # Its buffer layout includes transposed network pairs and repeated gates.
    with np.load(path, allow_pickle=False) as archive:
        for key in ["mean", "std", *(f"param_{i}" for i in range(56))]:
            offset = weights.find(np.asarray(archive[key], dtype="<f4").tobytes())
            if offset < 0 or offset % 4:
                raise ValueError(f"Wall engine weights differ from checkpoint at {key}")
    return {"weights": base64_bytes(weights), "engine": base64_bytes(engine)}


def particle_inverse():
    stages = []
    for count in (2, 8, 48):
        source = STUDY / "random" / f"N{count}"
        profile = np.loadtxt(source / "inlet.csv", delimiter=",", skiprows=1)
        report = json.loads((source / "report.json").read_text())
        assert report["N"] == count
        indices = np.r_[np.arange(0, len(profile) - 1, 16), len(profile) - 1]
        stages.append({"count": count, "error": 100 * report["error"],
                       "profile": profile[indices].round(9).tolist()})
    tracks = []
    for i in range(1, 49):
        source = STUDY / "observations/random" / f"track_{i}.csv"
        tracks.append(np.loadtxt(source, delimiter=",", skiprows=1).round(8).tolist())
    return {"tracks": tracks, "stages": stages}


def wall_inverse(path):
    table = ROOT / "validation/flow_refresh_314000/wall/results.csv"
    with table.open() as handle:
        row = next(row for row in csv.DictReader(handle) if row["case"] == "P1_T5")
    with np.load(path, allow_pickle=False) as data:
        x = np.linspace(0, 5, 201)
        c, g = (PPoly(coef, np.linspace(0, 5, 81))(x) for coef in data["coeff"])
        shape = np.stack((x, c - g/2, 1 + c + g/2), axis=-1)
        replay = np.column_stack((data["fine_time"], data["fine_state"][:, :2]))
        assert np.isclose(replay[-1, 2], float(row["fem_fine_exit_y_over_W"]))
        assert np.isclose(data["target"], float(row["target_y_over_W"]))
        assert np.isclose(data["tau"], float(row["tau"]))
        return {"shape": shape.round(9).tolist(), "replay": replay.round(10).tolist(),
                "target": float(data["target"]), "tau": float(data["tau"]),
                "exit": float(row["fem_fine_exit_y_over_W"]),
                "error": 100 * float(row["fem_absolute_error_over_W"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inlet", "wall", "wall-case", "reference-html"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    data = {"inlet": inlet_bank(args.inlet), "wall": wall_bank(args.wall, args.reference_html.read_text()),
            "inverse2": particle_inverse(), "inverse4": wall_inverse(args.wall_case)}
    html_path = HERE / "04-channel-results.html"
    html = html_path.read_text()
    old = (HERE / "03-particle-results.html").read_text()
    font = re.search(r"@font-face\s*\{[^}]+\}", old)[0]
    license_text = re.search(r"<!-- Vazirmatn is distributed.*?-->", old, re.S)[0]
    html = re.sub(r"(?<=<!-- font:start -->).*?(?=<!-- font:end -->)",
                  lambda _: f"\n{license_text}\n<style>{font}</style>\n", html, flags=re.S)
    payloads = {"channel-data": json.dumps(data, separators=(",", ":"), allow_nan=False),
                "channel-worker": (HERE / "channel-results-worker.js").read_text()}
    for key, value in payloads.items():
        html, count = re.subn(r'(<script id="' + key + r'"[^>]*>).*?(</script>)',
                              lambda match: match[1] + value + match[2], html, flags=re.S)
        assert count == 1
    html_path.write_text(html)


if __name__ == "__main__":
    main()
