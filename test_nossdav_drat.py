"""Synthetic integration test. No access to benchmark data."""
import tempfile
import csv
from pathlib import Path
import json
import numpy as np
import nossdav_drat_replay as dr

def test_replay():
    old = dr.ROOT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dr.ROOT = root = Path(tmp)
            e = root / "E3_efficiency"
            e.mkdir()
            d = dict(jpeg_encode_ms_per_image=dict(q50=1,q75=2,q10=1,q30=.8,q45=.9,q60=1.5,q90=2.5),
                     decode_preprocess_ms_per_image=2,inference_ms_per_image_b1=10)
            (e/"e3_efficiency.json").write_text(json.dumps(dict(datasets=dict(X=d))))
            p = root/"conditions"/"predictions"
            p.mkdir(parents=True)
            heads = {m+str(i):dict(method=m) for m in ["DuPo","DDO"] for i in range(3)}
            (p.parent/"X_eval.json").write_text(json.dumps(dict(results=dict(heldout_val=dict(clean=heads)))))
            for split in ("heldout_val","target_test"):
                b = np.arange(1000,1020)
                for c, scale in zip(["clean","q50","q75","q10","q30","q45","q60","q90"],
                                    [4,1,2,.5,.6,.7,.8,.9]):
                    np.savez(p/f"X_{split}_{c}.npz", labels=b, orig_bytes=b*4, wh=np.ones((20,4))*20,
                             runs=list(heads),correct=np.ones((6,20)),bytes=b*scale)
            dr.replay("X",root,False)
            with (root/"X.csv").open() as f:
                rows = list(csv.DictReader(f))
            # 策略集扩为 9 (original/q75/budget/DRAT + 4 内部消融 + ext_DSJ 外部基线)
            strategies = {r["strategy"] for r in rows}
            assert strategies == {"original","q75","budget","DRAT",
                                  "DRAT_nc","DRAT_na","DRAT_nk","DRAT_q","ext_DSJ"}
            assert len(rows)==48*6*len(strategies)
            assert all(float(r["eff_pct"])==100-float(r["miss_pct"]) for r in rows)
            assert any(float(r["miss_pct"])>0 for r in rows)
            assert all(float(r["client_overhead_ms"])>0 for r in rows if r["strategy"]=="DRAT")
    finally:
        dr.ROOT=old

if __name__=="__main__":
    test_replay()
