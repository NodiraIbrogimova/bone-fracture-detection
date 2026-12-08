#!/usr/bin/env python3
"""
Post-hoc check (run after project2.py): are truncated JPEGs a label shortcut?

All truncated files in FracAtlas are non-fractured, and a truncated JPEG decodes with a grey
band at the bottom. A CNN could learn "grey band => non-fractured". This script finds which
test images are truncated and compares their predicted fracture probabilities with those of
other non-fractured test images. It uses only results/test_predictions.csv and the raw images.

Usage: python posthoc_truncation_check.py --data-dir /path/to/FracAtlas [--results-dir results]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
a = ap.parse_args()
root, res = Path(a.data_dir), Path(a.results_dir)

pred = pd.read_csv(res / "test_predictions.csv")
ImageFile.LOAD_TRUNCATED_IMAGES = False


def is_truncated(image_id: str, y: int) -> bool:
    p = root / "images" / ("Fractured" if y == 1 else "Non_fractured") / image_id
    try:
        with Image.open(p) as im:
            im.load()
        return False
    except OSError:
        return True


pred["truncated"] = [is_truncated(i, y) for i, y in zip(pred.image_id, pred.y_true)]
thr = json.loads((res / "metrics.json").read_text())["thresholds"]["youden_on_val"]
nf = pred[pred.y_true == 0]
out = {
    "n_test": int(len(pred)), "n_truncated_in_test": int(pred.truncated.sum()),
    "truncated_label_counts": pred[pred.truncated].y_true.value_counts().to_dict(),
    "nonfractured_truncated_mean_p": float(nf[nf.truncated].p_fracture.mean()) if nf.truncated.any() else None,
    "nonfractured_intact_mean_p": float(nf[~nf.truncated].p_fracture.mean()),
    "nonfractured_truncated_specificity": float((nf[nf.truncated].p_fracture < thr).mean()) if nf.truncated.any() else None,
    "nonfractured_intact_specificity": float((nf[~nf.truncated].p_fracture < thr).mean()),
    "youden_threshold": thr,
}
(res / "posthoc_truncation_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
