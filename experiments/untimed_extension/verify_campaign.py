"""Audit saved data, objectives, pairing and reported primary errors."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "validation/untimed_extension"


def main():
    hashes=json.loads((HERE/"baseline/input_hashes.json").read_text())["input_sha256"]
    for path in (DATA/"inputs").glob("*.npz"):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
    rows={}
    nonconverged, mismatched_events, truncated = 0, 0, 0
    for path in sorted((DATA/"runs").glob("*_N*.json")):
        r=json.loads(path.read_text())
        key=(r["profile"],r["layout"],r["count"],r["noise_sigma_H"],r["seed"])
        assert key not in rows
        rows[key]=path
        candidates=r["candidates"]
        assert len(candidates)==3 and all(c["budget"]==350 and c["iterations"]<=350 for c in candidates)
        selected=candidates[r["selected_start"]]
        assert selected["valid"]
        assert selected["objective"]==min(c["objective"] for c in candidates if c["valid"])
        nonconverged+=not selected["converged"]
        with np.load(path.with_suffix(".npz")) as a:
            error=100*np.linalg.norm(a["inlet_recovered"]-a["inlet_reference"])/np.linalg.norm(a["inlet_reference"])
            np.testing.assert_allclose(error,r["inlet_error_percent"],rtol=1e-12)
            assert a["inlet_recovered"].min()>=-1e-8
            np.testing.assert_allclose(np.trapezoid(a["inlet_recovered"],a["y"]),
                                       r["mean_speed"],rtol=1e-5)
            assert np.all(a["estimated_duration"]>0)
            for name in ("clean","observed_raw","observed_processed","replay","field_prediction"):
                assert np.isfinite(a[name]).all()
            assert np.all(a["replay"]>=-1e-10)
            assert np.all(a["replay"][:,:,1]<=1+1e-10)
            assert np.all(a["replay"][:,:,0]<=5+1e-10)
            assert np.all(a["release_position"]>0)
            assert np.all(a["release_position"][:,1]<1)
            assert np.all(a["release_velocity"][:,0]==0)
            assert len(a["clean"])==r["count"]
            if r["count"]>2:
                parent_path=path.with_name(path.name.replace(
                    "_N"+str(r["count"])+"_", "_N"+str(r["count"]-2)+"_"))
                with np.load(parent_path.with_suffix(".npz")) as parent:
                    np.testing.assert_array_equal(a["observed_processed"][:r["count"]-2],
                                                  parent["observed_processed"])
        values=[100*m["symmetric_distance_rmse_H"] for m in r["replay_metrics"]]
        np.testing.assert_allclose(np.median(values),r["median_path_error_percent_H"])
        np.testing.assert_allclose(max(values),r["max_path_error_percent_H"])
        for ref,replay in zip(r["reference_events"],r["replay_metrics"],strict=True):
            mismatched_events+=ref["stopping_event"]!=replay["stopping_event"]
            truncated+=not replay["completed"]
            assert not ref["wall_contact"] and not replay["wall_contact"]
    assert len(rows)==288
    for name in ("beta5","skew_b3","flat30","twin_b3_r30","shoulder","mixed"):
        for seed in (6418,39421,81206):
            difference=[]
            velocity=[]
            for layout in ("broad","clustered"):
                with np.load(rows[name,layout,12,.0002,seed].with_suffix(".npz")) as a:
                    difference.append(a["observed_raw"]-a["clean"])
                    velocity.append(a["release_velocity"])
            np.testing.assert_allclose(*difference,atol=2e-16,rtol=1e-10)
            np.testing.assert_array_equal(*velocity)
    print("288 saved runs verified. Paired noise, nested paths and matched velocities verified.")
    print("Selected optimizer nonconvergence:",nonconverged)
    print("Mismatched reference/replay stopping events:",mismatched_events)
    print("Truncated replays:",truncated)


if __name__=="__main__":
    main()
