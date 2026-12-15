"""Export the frozen thesis model and archived shape replays for the offline slide."""

import base64
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/shape_refresh"
CHECKPOINT = RESULTS / "checkpoint.pt"
EXPECTED_SHA = "29d4d0a4784330a2543f83ade8bc0bb1f3f5c6085950b62ed4156bf293d1e51a"


def export_model():
    # The pinned archive is float64 torch.save with storage offsets all zero.
    # Read its known tensor storages directly, without deserializing pickle.
    checksum = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if checksum != EXPECTED_SHA:
        raise ValueError(f"Unexpected frozen checkpoint: {checksum}")
    with zipfile.ZipFile(CHECKPOINT) as archive:
        def tensor(storage, shape):
            return np.frombuffer(archive.read(f"best.pt/data/{storage}"), "<f8").reshape(shape)

        bounds = tensor(0, (5, 2))
        freq = tensor(1, (25,))
        transform = tensor(2, (25, 25))
        horizontal = tensor(3, (4, 25))
        transverse = tensor(4, (1, 25))
        # Equivalent to the research DirectPINN CPU evaluator.
        weights = transform @ np.concatenate((horizontal, transverse)).T
    config = json.loads((RESULTS / "model_config.json").read_text())
    return {
        "sha256": checksum,
        "step": 4808,
        "bounds": bounds.tolist(),
        "freq": freq.tolist(),
        "weights": weights.tolist(),
        "scale": config["model"]["time_feature_scale"],
        "physics": config["physics"],
    }


def encode(array):
    return base64.b64encode(np.asarray(array, dtype="<f4").tobytes()).decode("ascii")


def export_formations():
    selected = json.loads((RESULTS / "selected.json").read_text())
    with (RESULTS / "selected_metrics.csv").open() as source:
        metrics = {row["shape"]: row for row in csv.DictReader(source)}
    for shape, trial in selected.items():
        with np.load(RESULTS / "trials" / trial / "trajectories.npz") as archive:
            t = archive["shared_time"]
            positions = archive["dop853"][:, :, :2]
            assert np.all(archive["dop853_valid"][:, -1])
            assert np.allclose(t, np.linspace(t[0], t[-1], len(t)))
            yield {
                "key": shape,
                "trial": trial,
                "time": float(t[-1]),
                "start": float(t[0]),
                "frames": len(t),
                "first": np.argmax(archive["dop853_valid"], axis=1).tolist(),
                "releaseTime": archive["release_time"].tolist(),
                "release": archive["release"][:, :2].tolist(),
                "target": archive["target"].tolist(),
                "positions": encode(np.where(archive["dop853_valid"][..., None], positions, 0)),
                "boundary": int(metrics[shape]["boundary"]),
                "maxError": float(metrics[shape]["endpoint_max"]),
                "clearance": float(metrics[shape]["minimum_distance"]),
            }


def main():
    page = Path(__file__).with_name("03-particle-results.html")
    data = {"model": export_model(), "formations": list(export_formations())}
    font_source = Path(__file__).with_name("02-ai-literature.html").read_text()
    font = re.search(r"@font-face\s*\{[^}]+\}", font_source).group()
    license_text = re.search(r"<!-- Vazirmatn is distributed.*?-->", font_source, re.S).group()
    license_text = "\n".join(line.rstrip() for line in license_text.splitlines())
    html = page.read_text()
    html, count = re.subn(
        r"(?<=<!-- font:start -->).*?(?=<!-- font:end -->)",
        lambda _: "\n" + license_text + "\n<style>" + font + "</style>\n", html, flags=re.S,
    )
    assert count == 1
    html, count = re.subn(
        r"(?<=<script id=\"results-data\" type=\"application/json\">).*?(?=</script>)",
        lambda _: json.dumps(data, separators=(",", ":"), allow_nan=False), html, flags=re.S,
    )
    assert count == 1
    page.write_text(html)


if __name__ == "__main__":
    main()
