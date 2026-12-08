#!/usr/bin/env python3
"""
Image-level fracture classification on musculoskeletal radiographs (FracAtlas)
==========================================================================================

Dataset : "FracAtlas Original Dataset" (Kaggle, mahmudulhasantasin)
          https://www.kaggle.com/datasets/mahmudulhasantasin/fracatlas-original-dataset
          Original: Abedeen et al., Scientific Data 10, 521 (2023), doi:10.1038/s41597-023-02432-4
          Figshare doi:10.6084/m9.figshare.22363012 - licence CC BY 4.0.
Task    : binary classification, fractured vs non-fractured, from a single X-ray image.

Pipeline (all outputs go to ./results):
  1. Locate FracAtlas (dataset.csv + images/Fractured + images/Non_fractured).
  2. Audit: file/label consistency, unreadable/truncated JPEGs, image sizes, acquisition
     shortcuts (hardware, resolution, ID-batch prevalence) and perceptual-hash duplicates.
  3. Clean: drop duplicate groups with contradictory labels; keep one copy of each duplicate.
  4. Group-aware, stratified train/val/test split (70/15/15). Groups = near-duplicate
     clusters + blocks of consecutive image IDs (a proxy: FracAtlas has no patient IDs).
  5. Baselines: prevalence, metadata-only logistic regression (shortcut check), linear probe
     on frozen ImageNet ResNet-18 features.
  6. Main model: ImageNet-pretrained ResNet-18 fine-tuned end-to-end (CPU-feasible),
     class-weighted loss, augmentation, early stopping on validation ROC-AUC.
  7. Operating thresholds chosen on validation only; test set evaluated once:
     ROC-AUC, PR-AUC, sensitivity, specificity, PPV, NPV, F1, confusion matrix,
     group-bootstrap 95% CIs, calibration, subgroup analysis (region, hardware, resolution).
  8. Explainability: Grad-CAM + "pointing game" against the radiologists' bounding boxes.
  9. Saves the trained weights, predictions and metrics.

Run:    python bone-fracture-detection.py                     (auto-detects data under /kaggle/input or --data-dir)
        python bone-fracture-detection.py --data-dir /path/to/FracAtlas --epochs 12
        python bone-fracture-detection.py --quick              (small smoke test, ~5 min on CPU)
Kaggle: Add Input -> "FracAtlas Original Dataset" (mahmudulhasantasin); Settings -> Internet ON
        (to download ImageNet weights) and GPU optional; then  !python bone-fracture-detection.py
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageFile
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2 as T

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few FracAtlas JPEGs are truncated by a few bytes (logged in the audit)
warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 256                # letter-boxed square input; FracAtlas images are mostly 373x454
DUP_HAMMING = 24              # 256-bit pHash distance: <= 24 -> same radiograph (re-export / annotated copy)
GROUP_HAMMING = 40            # <= 40 -> very similar image, kept in the same split (possible same patient)
ID_BLOCK = 10                 # consecutive image IDs grouped together (patient-ID proxy)
TEST_FRAC, VAL_FRAC = 0.15, 0.15
BATCH = 32
LR, WD = 1e-4, 1e-4
EPOCHS, PATIENCE = 15, 4
N_BOOT = 2000
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
REGIONS = ["hand", "leg", "hip", "shoulder"]
C_POS, C_NEG, C_GRAY = "#f47230", "#257de0", "#666666"   # categorical slots (orange/blue) + neutral
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.6, "axes.titleweight": "bold", "font.size": 10})


def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------------------
# Data discovery and loading
# --------------------------------------------------------------------------------------
def default_dir(name: str) -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working") / name
    try:
        return Path(__file__).resolve().parent / name
    except NameError:
        return Path.cwd() / name


def find_root(data_dir: str | None) -> Path:
    roots = [Path(data_dir)] if data_dir else []
    roots += [Path("/kaggle/input"), Path.cwd() / "data", Path.cwd()]
    for r in roots:
        if not r.exists():
            continue
        hits = [Path(dp) / "dataset.csv" for dp, _, fs in os.walk(r, followlinks=True) if "dataset.csv" in fs]
        for csv in sorted(hits):
            if (csv.parent / "images" / "Fractured").is_dir() and (csv.parent / "images" / "Non_fractured").is_dir():
                return csv.parent
    raise FileNotFoundError("FracAtlas not found: need <root>/dataset.csv and <root>/images/{Fractured,Non_fractured}. "
                            "Attach Kaggle dataset 'mahmudulhasantasin/fracatlas-original-dataset' or pass --data-dir.")


def load_metadata(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / "dataset.csv")
    df["path"] = [str(root / "images" / ("Fractured" if f == 1 else "Non_fractured") / i)
                  for i, f in zip(df.image_id, df.fractured)]
    df["id_num"] = df.image_id.str.extract(r"(\d+)").astype(int)[0]
    return df.sort_values("id_num").reset_index(drop=True)


def letterbox(im: Image.Image, size: int) -> tuple[np.ndarray, tuple[float, int, int]]:
    """Grey-scale, keep aspect ratio, pad to a square of `size`. Returns array and (scale, x_off, y_off)."""
    g = im.convert("L")
    W, H = g.size
    s = size / max(W, H)
    w, h = max(1, round(W * s)), max(1, round(H * s))
    g = g.resize((w, h), Image.BILINEAR)
    canvas = Image.new("L", (size, size), 0)
    ox, oy = (size - w) // 2, (size - h) // 2
    canvas.paste(g, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8), (s, ox, oy)


def phash_bits(im: Image.Image) -> np.ndarray:
    import imagehash
    return np.packbits(imagehash.phash(im.convert("L"), hash_size=16).hash.flatten())  # 32 bytes = 256 bits


def scan_images(df: pd.DataFrame, cache: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One pass over all JPEGs: integrity, size, pHash, letter-boxed array. Cached to disk."""
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"fracatlas_v2_{IMG_SIZE}_{len(df)}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        info = pd.read_csv(cache / f"fracatlas_v2_info_{len(df)}.csv")
        log(f"    loaded image cache {f.name}")
        return info, z["arr"], z["ph"]
    arr = np.zeros((len(df), IMG_SIZE, IMG_SIZE), np.uint8)
    ph = np.zeros((len(df), 32), np.uint8)
    rows = []
    for k, p in enumerate(df.path):
        truncated, ok = False, True
        ImageFile.LOAD_TRUNCATED_IMAGES = False  # strict decode to detect truncated files
        try:
            with Image.open(p) as im:
                im.load()
        except OSError:
            truncated = True
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(p) as im:
                W, H = im.size; mode = im.mode
                arr[k], (s, ox, oy) = letterbox(im, IMG_SIZE)
                ph[k] = phash_bits(im)
        except Exception:
            ok, W, H, mode, s, ox, oy = False, 0, 0, "", 0, 0, 0
        rows.append({"image_id": df.image_id[k], "exists": Path(p).exists(), "readable": ok,
                     "truncated": truncated, "width": W, "height": H, "mode": mode,
                     "scale": s, "x_off": ox, "y_off": oy})
        if (k + 1) % 1000 == 0:
            log(f"    scanned {k + 1}/{len(df)}")
    info = pd.DataFrame(rows)
    np.savez(f, arr=arr, ph=ph)
    info.to_csv(cache / f"fracatlas_v2_info_{len(df)}.csv", index=False)
    return info, arr, ph


def hamming_pairs(ph: np.ndarray, thr: int, chunk: int = 256) -> pd.DataFrame:
    """All pairs i<j with pHash Hamming distance <= thr (popcount on packed bits, chunked)."""
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
    out = []
    for a in range(0, len(ph), chunk):
        x = ph[a:a + chunk]
        d = pop[np.bitwise_xor(x[:, None, :], ph[None, :, :])].sum(-1)
        ii, jj = np.where(d <= thr)
        keep = jj > ii + a
        out.append(np.c_[ii[keep] + a, jj[keep], d[ii[keep], jj[keep]]])
    o = np.vstack(out) if out else np.zeros((0, 3), int)
    return pd.DataFrame(o.astype(np.int64), columns=["i", "j", "hamming"])


def components(n: int, pairs: pd.DataFrame) -> np.ndarray:
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in zip(pairs.i, pairs.j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def read_boxes(root: Path, image_id: str) -> list[tuple[float, float, float, float]]:
    f = root / "Annotations" / "YOLO" / image_id.replace(".jpg", ".txt")
    if not f.exists():
        return []
    boxes = []
    for line in f.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append(tuple(map(float, parts[1:])))  # cx, cy, w, h (normalised)
    return boxes


# --------------------------------------------------------------------------------------
# Torch model / data
# --------------------------------------------------------------------------------------
class XrayDataset(torch.utils.data.Dataset):
    def __init__(self, arr: np.ndarray, y: np.ndarray, train: bool):
        self.arr, self.y, self.train = arr, y.astype(np.float32), train
        self.aug = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])
        self.norm = T.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        x = torch.from_numpy(self.arr[i]).float().div(255).unsqueeze(0)  # (1,H,W)
        if self.train:
            x = self.aug(x)
        x = self.norm(x.expand(3, -1, -1))
        return x, torch.tensor(self.y[i])


def build_resnet18(pretrained: bool = True) -> nn.Module:
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


@torch.no_grad()
def predict(model: nn.Module, arr: np.ndarray, device, bs: int = 64) -> np.ndarray:
    model.eval()
    dl = torch.utils.data.DataLoader(XrayDataset(arr, np.zeros(len(arr)), False), batch_size=bs, shuffle=False)
    return np.concatenate([torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy() for x, _ in dl])


@torch.no_grad()
def extract_features(arr: np.ndarray, device) -> np.ndarray:
    m = build_resnet18(True); m.fc = nn.Identity(); m.to(device).eval()
    dl = torch.utils.data.DataLoader(XrayDataset(arr, np.zeros(len(arr)), False), batch_size=64, shuffle=False)
    return np.concatenate([m(x.to(device)).cpu().numpy() for x, _ in dl])


def train_model(arr_tr, y_tr, arr_va, y_va, device, epochs, out: Path) -> tuple[nn.Module, pd.DataFrame]:
    g = torch.Generator().manual_seed(SEED)
    dl = torch.utils.data.DataLoader(XrayDataset(arr_tr, y_tr, True), batch_size=BATCH, shuffle=True,
                                     generator=g, num_workers=0, drop_last=True)
    model = build_resnet18(True).to(device)
    pos_weight = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, wait, hist = -1, None, 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x).squeeze(1), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        pv = predict(model, arr_va, device)
        val_loss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                            torch.tensor(y_va, dtype=torch.float32),
                                                            weight=None))
        auc, ap = roc_auc_score(y_va, pv), average_precision_score(y_va, pv)
        hist.append({"epoch": ep, "train_loss_weighted": tot / n, "val_bce_unweighted": val_loss,
                     "val_roc_auc": auc, "val_pr_auc": ap, "lr": opt.param_groups[0]["lr"],
                     "seconds": round(time.time() - t0, 1)})
        log(f"    epoch {ep:2d}  train loss {tot / n:.4f}  val AUC {auc:.4f}  val AP {ap:.4f}  ({time.time() - t0:.0f}s)")
        if auc > best + 1e-4:
            best, wait = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                log(f"    early stopping (no val-AUC gain for {PATIENCE} epochs)")
                break
    model.load_state_dict(best_state)
    h = pd.DataFrame(hist); h.to_csv(out / "training_history.csv", index=False)
    return model, h


class GradCAM:
    """Grad-CAM on the last residual stage (layer4) of ResNet-18."""

    def __init__(self, model: nn.Module):
        self.model = model; self.act = None; self.grad = None
        layer = model.layer4
        layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        self.model.eval(); self.model.zero_grad()
        logit = self.model(x)
        logit.sum().backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1).detach().cpu().numpy()
        cam -= cam.min(axis=(1, 2), keepdims=True)
        return cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-8)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def binary_metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    safe = lambda a, b: a / b if b else float("nan")
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "sensitivity": safe(tp, tp + fn), "specificity": safe(tn, tn + fp),
            "ppv": safe(tp, tp + fp), "npv": safe(tn, tn + fn), "f1": f1_score(y, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "accuracy": (tp + tn) / len(y),
            "brier": brier_score_loss(y, p), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def group_bootstrap(y, p, groups, thr, n_boot=N_BOOT, seed=SEED) -> dict:
    """Resample split-groups (not images) so correlated images stay together."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    keys = ["roc_auc", "pr_auc", "sensitivity", "specificity", "ppv", "npv", "f1", "balanced_accuracy"]
    s = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        m = binary_metrics(y[idx], p[idx], thr)
        for k in keys:
            s[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in s.items()}


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sensitivity_threshold(y, p, target=0.90) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]])  # highest threshold reaching the target sensitivity


def tune_logreg(Xtr, ytr, Xva, yva) -> tuple:
    best = None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        clf.fit(Xtr, ytr)
        auc = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    return best


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="FracAtlas fracture classification")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--quick", action="store_true", help="smoke test on a 600-image subset, 1 epoch")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args, _ = ap.parse_known_args(argv)

    set_seed()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.results_dir) if args.results_dir else default_dir("results")
    cache = Path(args.cache_dir) if args.cache_dir else default_dir("cache")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    audit: dict = {}

    # ---- 1. load ---------------------------------------------------------------------
    root = find_root(args.data_dir)
    log(f"[1] FracAtlas root: {root}  (device={device}, torch threads={torch.get_num_threads()})")
    df = load_metadata(root)
    if args.quick:  # stratified subset for a fast smoke test
        df = df.groupby("fractured", group_keys=False).sample(frac=600 / len(df), random_state=SEED)
        df = df.sort_values("id_num").reset_index(drop=True)
        args.epochs = 1
    n0 = len(df)
    audit["n_images_listed"] = n0
    audit["label_counts"] = df.fractured.value_counts().sort_index().astype(int).to_dict()
    audit["metadata_missing_values"] = int(df.drop(columns="path").isna().sum().sum())
    audit["duplicate_image_ids"] = int(df.image_id.duplicated().sum())
    nbox = np.array([len(read_boxes(root, i)) for i in df.image_id])
    audit["fracture_count_matches_yolo_boxes"] = bool((nbox == df.fracture_count.values).all())
    audit["fractured_flag_consistent_with_boxes"] = bool(((nbox > 0).astype(int) == df.fractured.values).all())

    # ---- 2. image scan + audit ----------------------------------------------------------
    log("[2] Scanning images (integrity, size, perceptual hash, letter-box resize)")
    info, arr, ph = scan_images(df, cache)
    df = df.merge(info, on="image_id", how="left")
    audit["missing_files"] = int((~df.exists).sum())
    audit["unreadable_files"] = int((~df.readable).sum())
    audit["truncated_jpegs_loaded_with_padding"] = int(df.truncated.sum())
    audit["truncated_by_label"] = df[df.truncated].fractured.value_counts().to_dict()
    df["high_res"] = (df.width > 1000).astype(int)
    audit["image_size_counts_top"] = {f"{w}x{h}": int(c) for (w, h), c in
                                      df.groupby(["width", "height"]).size().sort_values(ascending=False).head(6).items()}
    audit["fracture_rate_by_resolution"] = df.groupby("high_res").fractured.agg(["size", "mean"]).round(3).to_dict()
    audit["fracture_rate_with_hardware"] = df.groupby("hardware").fractured.agg(["size", "mean"]).round(3).to_dict()
    audit["fracture_rate_by_region"] = {r: round(float(df[df[r] == 1].fractured.mean()), 3) for r in REGIONS}

    pairs = hamming_pairs(ph, GROUP_HAMMING)
    pairs["fa"], pairs["fb"] = df.fractured.values[pairs.i], df.fractured.values[pairs.j]
    pairs["id_a"], pairs["id_b"] = df.image_id.values[pairs.i], df.image_id.values[pairs.j]
    pairs["same_size"] = (df.width.values[pairs.i] == df.width.values[pairs.j])
    pairs.to_csv(out / "near_duplicate_pairs.csv", index=False)
    dup_pairs = pairs[pairs.hamming <= DUP_HAMMING]
    dup_comp = components(len(df), dup_pairs)
    df["dup_component"] = dup_comp
    conflict = df.groupby("dup_component").fractured.nunique()
    conflict_comps = conflict[conflict > 1].index
    audit["near_identical_pairs_hamming_le_%d" % DUP_HAMMING] = int(len(dup_pairs))
    audit["near_identical_pairs_cross_resolution"] = int((~dup_pairs.same_size).sum())
    audit["similar_pairs_hamming_%d_to_%d" % (DUP_HAMMING + 1, GROUP_HAMMING)] = int((pairs.hamming > DUP_HAMMING).sum())
    audit["duplicate_groups_size_gt1"] = int((df.dup_component.value_counts() > 1).sum())
    audit["images_in_duplicate_groups"] = int(df.dup_component.map(df.dup_component.value_counts()).gt(1).sum())
    audit["label_conflicting_duplicate_groups"] = int(len(conflict_comps))
    audit["label_conflicting_images"] = df[df.dup_component.isin(conflict_comps)].image_id.tolist()

    # leakage illustration: naive random image-level split on the raw data
    tr_n, te_n = train_test_split(np.arange(len(df)), test_size=TEST_FRAC, stratify=df.fractured, random_state=SEED)
    tr_set = set(tr_n)
    leak = sum(any(o in tr_set for o in np.where(dup_comp == dup_comp[t])[0] if o != t) for t in te_n)
    audit["naive_split_test_images_with_duplicate_in_train"] = int(leak)
    audit["naive_split_test_size"] = int(len(te_n))

    # ---- EDA figures ------------------------------------------------------------------------
    eda_figures(df, arr, pairs, out)

    # ---- 3. cleaning ---------------------------------------------------------------------------
    log("[3] Cleaning: drop label-conflicting duplicate groups, keep one image per duplicate group")
    keep = df[~df.dup_component.isin(conflict_comps) & df.readable]
    # keep the highest-resolution copy (more information), ties -> lowest ID
    keep = keep.sort_values(["dup_component", "width", "id_num"], ascending=[True, False, True])
    keep = keep.drop_duplicates("dup_component").sort_values("id_num")
    clean_idx = keep.index.to_numpy()
    d = df.loc[clean_idx].reset_index(drop=True)
    A = arr[clean_idx]
    audit["n_after_cleaning"] = int(len(d))
    audit["label_counts_after_cleaning"] = d.fractured.value_counts().sort_index().astype(int).to_dict()
    log(f"    {n0} -> {len(d)} images  (fractured {int(d.fractured.sum())})")

    # ---- 4. group-aware split -------------------------------------------------------------------
    log("[4] Group-aware stratified split")
    sim = pairs[pairs.i.isin(clean_idx) & pairs.j.isin(clean_idx)].copy()
    remap = {old: new for new, old in enumerate(clean_idx)}
    sim["i"], sim["j"] = sim.i.map(remap), sim.j.map(remap)
    block_pairs = pd.DataFrame({"i": np.arange(len(d))})
    block_id = (d.id_num // ID_BLOCK).to_numpy()
    first_in_block = pd.Series(np.arange(len(d))).groupby(block_id).transform("min").to_numpy()
    block_pairs["j"] = first_in_block
    all_links = pd.concat([sim[["i", "j"]], block_pairs[block_pairs.i != block_pairs.j]])
    groups = components(len(d), all_links)
    d["group"] = groups
    audit["n_split_groups"] = int(len(np.unique(groups)))
    audit["largest_split_group"] = int(pd.Series(groups).value_counts().max())
    y = d.fractured.to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=round(1 / TEST_FRAC), shuffle=True, random_state=SEED)
    rest, test = next(sgkf.split(np.zeros(len(d)), y, groups))
    sgkf2 = StratifiedGroupKFold(n_splits=round((1 - TEST_FRAC) / VAL_FRAC), shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(sgkf2.split(np.zeros(len(rest)), y[rest], groups[rest]))
    train, val = rest[tr_rel], rest[va_rel]
    assert not (set(groups[train]) & set(groups[test])) and not (set(groups[val]) & set(groups[test]))
    assert not (set(groups[train]) & set(groups[val]))
    d["split"] = ""
    d.loc[train, "split"], d.loc[val, "split"], d.loc[test, "split"] = "train", "val", "test"
    d[["image_id", "fractured", "group", "split", "width", "height", "hardware"] + REGIONS].to_csv(out / "splits.csv", index=False)
    split_summary = d.groupby("split").fractured.agg(n="size", fractured="sum", prevalence="mean").round(3)
    audit["split_summary"] = split_summary.to_dict(orient="index")
    log(f"    {split_summary.to_dict(orient='index')}")
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str))

    # ---- 5. baselines -------------------------------------------------------------------------
    log("[5] Baselines")
    results = {}
    yt, yv, ys = y[train], y[val], y[test]
    prev = float(yt.mean())
    results["Prevalence (constant score)"] = {"roc_auc": 0.5, "pr_auc": float(ys.mean())}
    meta_cols = REGIONS + ["mixed", "multiscan", "frontal", "lateral", "oblique", "high_res"]
    for name, cols in [("Metadata LR (no hardware)", meta_cols), ("Metadata LR (+ hardware flag)", meta_cols + ["hardware"])]:
        auc, C, clf = tune_logreg(d.loc[train, cols].values, yt, d.loc[val, cols].values, yv)
        pv, pt = clf.predict_proba(d.loc[val, cols].values)[:, 1], clf.predict_proba(d.loc[test, cols].values)[:, 1]
        results[name] = binary_metrics(ys, pt, youden_threshold(yv, pv)) | {"C": C, "val_auc": auc}
        log(f"    {name:32s} test AUC {results[name]['roc_auc']:.3f}")
    log("    extracting frozen ImageNet ResNet-18 features for the linear probe")
    F = extract_features(A, device)
    auc, C, lp = tune_logreg(F[train], yt, F[val], yv)
    pv_lp, pt_lp = lp.predict_proba(F[val])[:, 1], lp.predict_proba(F[test])[:, 1]
    results["Linear probe (frozen ResNet-18)"] = binary_metrics(ys, pt_lp, youden_threshold(yv, pv_lp)) | {"C": C, "val_auc": auc}
    log(f"    Linear probe test AUC {results['Linear probe (frozen ResNet-18)']['roc_auc']:.3f}")

    # ---- 6. fine-tune ResNet-18 ------------------------------------------------------------------
    log(f"[6] Fine-tuning ResNet-18 for up to {args.epochs} epochs (train n={len(train)}, val n={len(val)})")
    model, hist = train_model(A[train], yt, A[val], yv, device, args.epochs, out)
    torch.save(model.state_dict(), out / "resnet18_fracatlas_best.pt")
    plot_history(hist, out)

    # ---- 7. evaluation -----------------------------------------------------------------------------
    log("[7] Evaluation (thresholds fixed on validation)")
    pv = predict(model, A[val], device); pt = predict(model, A[test], device)
    thr_y, thr_s = youden_threshold(yv, pv), sensitivity_threshold(yv, pv, 0.90)
    m_y, m_s = binary_metrics(ys, pt, thr_y), binary_metrics(ys, pt, thr_s)
    ci_y = group_bootstrap(ys, pt, groups[test], thr_y)
    ci_s = group_bootstrap(ys, pt, groups[test], thr_s)
    results["Fine-tuned ResNet-18"] = m_y | {"val_auc": float(roc_auc_score(yv, pv))}
    pd.DataFrame({"image_id": d.image_id[test], "y_true": ys, "p_fracture": pt}).to_csv(out / "test_predictions.csv", index=False)
    comp = pd.DataFrame(results).T
    comp.to_csv(out / "model_comparison_test.csv")
    log("\n" + comp[["roc_auc", "pr_auc", "sensitivity", "specificity", "f1"]].round(3).to_string())

    sub = subgroup_table(d.loc[test].reset_index(drop=True), ys, pt, thr_y)
    sub.to_csv(out / "subgroup_performance_test.csv", index=False)
    log("\n" + sub.to_string(index=False))
    plot_eval(ys, pt, thr_y, thr_s, m_y, results, out)

    # ---- 8. explainability --------------------------------------------------------------------------
    log("[8] Grad-CAM and pointing game")
    pg = gradcam_analysis(model, d.loc[test].reset_index(drop=True), A[test], ys, pt, thr_y, root, device, out)

    # ---- 9. save --------------------------------------------------------------------------------------
    metrics = {
        "dataset": "FracAtlas (Kaggle mahmudulhasantasin/fracatlas-original-dataset; CC BY 4.0, Abedeen et al. 2023)",
        "data_root": str(root), "seed": SEED, "img_size": IMG_SIZE, "device": str(device),
        "quick_mode": bool(args.quick), "epochs_run": int(len(hist)),
        "best_epoch": int(hist.val_roc_auc.idxmax() + 1),
        "thresholds": {"youden_on_val": thr_y, "sens90_on_val": thr_s},
        "test_metrics_youden": m_y, "test_metrics_youden_95ci_group_bootstrap": ci_y,
        "test_metrics_sens90": m_s, "test_metrics_sens90_95ci_group_bootstrap": ci_s,
        "val_roc_auc": float(roc_auc_score(yv, pv)), "baselines_and_models_test": results,
        "pointing_game": pg,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__},
        "runtime_minutes": round((time.time() - t_start) / 60, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    log(f"[9] Done in {metrics['runtime_minutes']} min. Outputs in {out}")


# --------------------------------------------------------------------------------------
# Analysis / plotting helpers
# --------------------------------------------------------------------------------------
def subgroup_table(dt: pd.DataFrame, y, p, thr) -> pd.DataFrame:
    rows = []
    defs = {f"region={r}": dt[r] == 1 for r in REGIONS}
    defs |= {"hardware present": dt.hardware == 1, "no hardware": dt.hardware == 0,
             "high-res original (>1000 px)": dt.high_res == 1, "low-res original": dt.high_res == 0,
             "multiscan (several views)": dt.multiscan == 1, "single view": dt.multiscan == 0, "all": pd.Series(True, index=dt.index)}
    for name, mask in defs.items():
        m = mask.to_numpy()
        if m.sum() == 0:
            continue
        yy, pp = y[m], p[m]
        pred = pp >= thr
        rows.append({"subgroup": name, "n": int(m.sum()), "n_fractured": int(yy.sum()),
                     "roc_auc": round(roc_auc_score(yy, pp), 3) if 0 < yy.sum() < len(yy) else None,
                     "sensitivity": round(float(pred[yy == 1].mean()), 3) if yy.sum() else None,
                     "specificity": round(float((~pred[yy == 0]).mean()), 3) if (yy == 0).sum() else None})
    return pd.DataFrame(rows)


def eda_figures(df: pd.DataFrame, arr: np.ndarray, pairs: pd.DataFrame, out: Path) -> None:
    # (a) label distribution by region
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    reg = pd.DataFrame({r: df[df[r] == 1].fractured.value_counts().reindex([0, 1], fill_value=0) for r in REGIONS}).T
    x = np.arange(len(REGIONS))
    axes[0].bar(x - 0.18, reg[0], 0.34, color=C_NEG, label="Non-fractured")
    axes[0].bar(x + 0.18, reg[1], 0.34, color=C_POS, label="Fractured")
    axes[0].set_xticks(x); axes[0].set_xticklabels(REGIONS); axes[0].set_ylabel("Images")
    axes[0].set_title("Images per region and label"); axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="x", visible=False)
    # (b) prevalence by ID block (batch effect)
    b = df.groupby(df.id_num // 250).agg(prev=("fractured", "mean"), hi=("high_res", "mean"))
    axes[1].plot(b.index * 250, b.prev, color=C_POS, lw=2, marker="o", ms=4, label="fracture prevalence")
    axes[1].plot(b.index * 250, b.hi, color=C_GRAY, lw=2, marker="s", ms=4, label="share high-res originals")
    axes[1].set_xlabel("Image ID (blocks of 250)"); axes[1].set_ylabel("Proportion"); axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Label and acquisition vary with image ID"); axes[1].legend(frameon=False, fontsize=8)
    # (c) shortcut cues
    cues = {"all images": df.fractured.mean(), "high-res original": df[df.high_res == 1].fractured.mean(),
            "low-res original": df[df.high_res == 0].fractured.mean(), "hardware present": df[df.hardware == 1].fractured.mean(),
            "no hardware": df[df.hardware == 0].fractured.mean()}
    axes[2].barh(list(cues)[::-1], list(cues.values())[::-1], color=[C_GRAY, C_NEG, C_NEG, C_NEG, C_NEG][::-1], height=0.55)
    for i, v in enumerate(list(cues.values())[::-1]):
        axes[2].text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8)
    axes[2].set_xlim(0, 1.1); axes[2].set_xlabel("Fracture prevalence"); axes[2].set_title("Non-pathology cues")
    axes[2].grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "eda_overview.png"); plt.close(fig)

    # (d) example images
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
    for row, lab in enumerate([0, 1]):
        ids = rng.choice(np.where(df.fractured.values == lab)[0], 6, replace=False)
        for ax, i in zip(axes[row], ids):
            ax.imshow(arr[i], cmap="gray"); ax.axis("off")
            ax.set_title(f"{df.image_id[i]}\n{'fractured' if lab else 'non-fractured'}", fontsize=7)
    fig.suptitle(f"Random examples after letter-boxing to {IMG_SIZE}x{IMG_SIZE}", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "eda_examples.png"); plt.close(fig)

    # (e) duplicate examples (including label conflicts if present)
    dp = pairs[pairs.hamming <= DUP_HAMMING]
    show = pd.concat([dp[dp.fa != dp.fb].head(3), dp[(dp.fa == dp.fb) & (~dp.same_size)].head(2),
                      dp[(dp.fa == dp.fb) & dp.same_size].head(1)])
    if len(show):
        fig, axes = plt.subplots(2, len(show), figsize=(2.3 * len(show), 5))
        axes = np.array(axes).reshape(2, -1)
        for c, (_, r) in enumerate(show.iterrows()):
            for k, (ii, ff) in enumerate([(r.i, r.fa), (r.j, r.fb)]):
                axes[k, c].imshow(arr[ii], cmap="gray"); axes[k, c].axis("off")
                axes[k, c].set_title(f"{df.image_id[ii]} ({df.width[ii]}x{df.height[ii]})\nlabel={'F' if ff else 'NF'}  d={r.hamming}", fontsize=6.5,
                                     color="#c62828" if r.fa != r.fb else "#191919")
        fig.suptitle("Near-identical image pairs found by perceptual hashing (red = contradictory labels)", fontweight="bold", fontsize=10)
        fig.tight_layout(); fig.savefig(out / "eda_duplicate_examples.png"); plt.close(fig)


def plot_history(h: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(h.epoch, h.train_loss_weighted, color=C_NEG, lw=2, marker="o", ms=4)
    axes[0].set_title("Training loss (class-weighted BCE)"); axes[0].set_xlabel("Epoch")
    axes[1].plot(h.epoch, h.val_roc_auc, color=C_NEG, lw=2, marker="o", ms=4, label="ROC-AUC")
    axes[1].plot(h.epoch, h.val_pr_auc, color=C_POS, lw=2, marker="s", ms=4, label="PR-AUC")
    axes[1].axvline(h.val_roc_auc.idxmax() + 1, color=C_GRAY, ls="--", lw=1)
    axes[1].set_title("Validation metrics (dashed = kept checkpoint)"); axes[1].set_xlabel("Epoch")
    axes[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "training_curves.png"); plt.close(fig)


def plot_eval(y, p, thr_y, thr_s, m_y, results, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, color=C_NEG, lw=2, label=f"ResNet-18 (AUC {roc_auc_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    for thr, mk, lab in [(thr_y, "o", "Youden (val)"), (thr_s, "s", "sens>=0.90 (val)")]:
        pred = p >= thr
        axes[0].plot(1 - (~pred[y == 0]).mean(), pred[y == 1].mean(), mk, color=C_POS, ms=8, label=f"{lab} threshold")
    axes[0].set_xlabel("1 - specificity"); axes[0].set_ylabel("Sensitivity"); axes[0].set_title("ROC - test set")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    pr, rc, _ = precision_recall_curve(y, p)
    axes[1].plot(rc, pr, color=C_NEG, lw=2, label=f"ResNet-18 (AP {average_precision_score(y, p):.3f})")
    axes[1].axhline(y.mean(), ls="--", color="#999999", lw=1, label=f"prevalence {y.mean():.2f}")
    axes[1].set_xlabel("Recall (sensitivity)"); axes[1].set_ylabel("Precision (PPV)"); axes[1].set_title("Precision-recall - test set")
    axes[1].legend(frameon=False, fontsize=8)
    cm = np.array([[m_y["tn"], m_y["fp"]], [m_y["fn"], m_y["tp"]]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[2], linewidths=1, linecolor="white",
                xticklabels=["Pred. non-fractured", "Pred. fractured"], yticklabels=["Non-fractured", "Fractured"])
    axes[2].set_title(f"Confusion matrix (Youden threshold {thr_y:.2f})"); axes[2].grid(False)
    fig.tight_layout(); fig.savefig(out / "test_roc_pr_confusion.png"); plt.close(fig)

    # model comparison
    comp = pd.DataFrame(results).T
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = list(comp.index)
    yy = np.arange(len(names))
    ax.barh(yy - 0.18, comp.roc_auc.astype(float), 0.34, color=C_NEG, label="ROC-AUC")
    ax.barh(yy + 0.18, comp.pr_auc.astype(float), 0.34, color=C_POS, label="PR-AUC")
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_title("Test-set discrimination: baselines vs fine-tuned CNN"); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "model_comparison.png"); plt.close(fig)

    # calibration
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax.plot(mp, fr, color=C_NEG, lw=2, marker="o", ms=5)
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fracture rate")
    ax.set_title(f"Calibration (Brier {brier_score_loss(y, p):.3f})")
    fig.tight_layout(); fig.savefig(out / "test_calibration.png"); plt.close(fig)


def gradcam_analysis(model, dt: pd.DataFrame, A: np.ndarray, y, p, thr, root: Path, device, out: Path) -> dict:
    cammer = GradCAM(model)
    norm = T.Normalize(MEAN, STD)

    def cam_for(i):
        x = norm(torch.from_numpy(A[i]).float().div(255).unsqueeze(0).expand(3, -1, -1)).unsqueeze(0).to(device)
        return cammer(x)[0]

    def boxes_px(i):
        r = dt.iloc[i]; s, ox, oy = r.scale, r.x_off, r.y_off
        bx = []
        for cx, cy, w, h in read_boxes(root, r.image_id):
            x0 = (cx - w / 2) * r.width * s + ox; y0 = (cy - h / 2) * r.height * s + oy
            bx.append((x0, y0, w * r.width * s, h * r.height * s))
        return bx

    # Pointing game on fractured test images: does the CAM peak fall inside a box (15 px tolerance)?
    tol, hits, chance, n = 15, 0, [], 0
    for i in np.where(y == 1)[0]:
        bxs = boxes_px(i)
        if not bxs:
            continue
        cam = cam_for(i)
        py, px = np.unravel_index(np.argmax(cam), cam.shape)
        hit = any(x0 - tol <= px <= x0 + w + tol and y0 - tol <= py <= y0 + h + tol for x0, y0, w, h in bxs)
        hits += hit; n += 1
        # chance level: probability that a uniformly random point inside the image content hits a box
        r = dt.iloc[i]; cw, ch = r.width * r.scale, r.height * r.scale
        mask = np.zeros((IMG_SIZE, IMG_SIZE), bool)
        for x0, y0, w, h in bxs:
            mask[max(0, int(y0 - tol)):int(y0 + h + tol) + 1, max(0, int(x0 - tol)):int(x0 + w + tol) + 1] = True
        content = mask[int(r.y_off):int(r.y_off + ch), int(r.x_off):int(r.x_off + cw)]
        chance.append(content.mean())
    pg = {"n_fractured_test_images": int(n), "hit_rate": hits / n if n else None,
          "chance_hit_rate_uniform_point": float(np.mean(chance)) if chance else None, "tolerance_px": tol}
    log(f"    pointing game: {pg}")

    # Figure: TP / FN / FP examples with CAM + ground-truth boxes
    pred = p >= thr
    cats = {"True positive": np.where((y == 1) & pred)[0], "False negative": np.where((y == 1) & ~pred)[0],
            "False positive": np.where((y == 0) & pred)[0]}
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.6))
    for row, (name, idx) in enumerate(cats.items()):
        pick = rng.choice(idx, min(4, len(idx)), replace=False) if len(idx) else []
        for c in range(4):
            ax = axes[row, c]; ax.axis("off")
            if c >= len(pick):
                continue
            i = pick[c]
            ax.imshow(A[i], cmap="gray")
            ax.imshow(cam_for(i), cmap="inferno", alpha=0.35)
            for x0, y0, w, h in boxes_px(i):
                ax.add_patch(mpatches.Rectangle((x0, y0), w, h, fill=False, ec="#00e5ff", lw=1.5))
            ax.set_title(f"{name}\n{dt.image_id[i]}  p={p[i]:.2f}", fontsize=8)
    fig.suptitle("Grad-CAM (layer4) on test images; cyan = radiologist fracture boxes", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "gradcam_examples.png"); plt.close(fig)
    return pg


if __name__ == "__main__":
    main(sys.argv[1:])
