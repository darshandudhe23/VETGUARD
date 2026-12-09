"""Train and calibrate a multi-dataset cattle disease image classifier + non-cattle OOD gate.

Classes:
- FMD: Foot-and-mouth disease lesions (muzzle, mouth, hooves)
- LSD: Lumpy skin disease nodules and lesions
- UDDER_TEAT: Mastitis (inflamed/swollen udder) and teat lesions / severe teat-end hyperkeratosis
- HEALTHY FMD: Healthy muzzle / mouth / hoof controls
- HEALTHY LSD: Healthy cow skin / coat controls
- HEALTHY UDDER: Healthy cow udder and teat controls
- NOT_CATTLE: Non-cattle everyday scenes, objects, and synthetic OOD patterns

Includes SHA-256 and perceptual dHash (with horizontal flip) deduplication to avoid
near-duplicate train/val/test leakage, square-root class weighting, post-hoc temperature
scaling on validation NLL, and validation-calibrated OOD cosine threshold.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(ROOT, "image_model.onnx")
META_PATH = os.path.join(ROOT, "image_model_meta.json")

CLASSES = ["FMD", "HEALTHY FMD", "HEALTHY LSD", "HEALTHY UDDER", "LSD", "NOT_CATTLE", "UDDER_TEAT"]
CATTLE_CLASSES = ["FMD", "HEALTHY FMD", "HEALTHY LSD", "HEALTHY UDDER", "LSD", "UDDER_TEAT"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

SOURCES = {
    "zenodo_fmd": {
        "name": "FMD Cattle (University of Surrey)",
        "doi": "10.5281/zenodo.7779246",
        "url": "https://zenodo.org/records/7779246",
        "download_url": "https://zenodo.org/api/records/7779246/files/FMD_Cattle.zip/content",
        "license": "CC BY 4.0",
    },
    "lumpy_datahub": {
        "name": "Lumpy Skin Disease DataHub (unbalanced original)",
        "doi": "10.5281/zenodo.11003967",
        "url": "https://zenodo.org/records/11003967",
        "license": "CC BY 4.0",
    },
    "cattle_disease_detection": {
        "name": "Cattle Disease Detection Dataset (FMD, LSD, Mastitis/Teat, Healthy)",
        "url": "https://github.com/Ashipunaz/cattle-disease-detection",
        "license": "MIT",
    },
    "clinical_mastitis": {
        "name": "Clinical Mastitis Udder Dataset (cropped udder ROIs)",
        "url": "https://github.com/shahidabid1/Clinical-Mastitis",
        "license": "Public GitHub dataset",
    },
    "mastitis_github": {
        "name": "Mastitis Cow Disease Detection Dataset",
        "url": "https://github.com/ameyachopade/Mastitis_Cow_Disease_Detection",
        "license": "Public GitHub dataset",
    },
    "sctl": {
        "name": "SCTL Dairy Cows Teat-End Condition Dataset (Cornell)",
        "doi": "10.3390/ani12070886",
        "url": "https://github.com/YoushanZhang/SCTL",
        "license": "Academic / Public GitHub dataset",
    },
    "hf_cowteats": {
        "name": "Cowteats1 Healthy Cow Teat Dataset (Hugging Face)",
        "url": "https://huggingface.co/datasets/lakshmikarpolam/cowteats1",
        "download_url": "https://huggingface.co/datasets/lakshmikarpolam/cowteats1/resolve/main/data/train-00000-of-00001-097606405c8d15ac.parquet",
        "license": "Public Hugging Face dataset",
    },
    "imagenette": {
        "name": "Imagenette2-320 (non-cattle everyday scene & object controls)",
        "url": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
        "license": "Apache-2.0 / ImageNet",
    },
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _prep_pil(im):
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h_px = im.size
    scale = 256.0 / min(w, h_px)
    if scale < 1.0 or max(w, h_px) > 512:
        new_w, new_h = max(256, int(round(w * scale))), max(256, int(round(h_px * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    return im


def _dhash(im):
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(g.get_flattened_data())
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
    return bits


class Deduplicator:
    """Tracks SHA-256 byte hashes and 64-bit perceptual dHashes (with horizontal flip)."""

    def __init__(self, max_hamming=5, excluded_dhashes=None):
        self.seen_sha = set()
        self.seen_dhash = []
        self.max_hamming = max_hamming
        self.excluded = excluded_dhashes or []

    def accept(self, raw_bytes, im):
        h = hashlib.sha256(raw_bytes).hexdigest()
        if h in self.seen_sha:
            return False
        dh = _dhash(im)
        dh_f = _dhash(ImageOps.mirror(im))
        for ex in self.excluded:
            if (dh ^ ex).bit_count() <= 8 or (dh_f ^ ex).bit_count() <= 8:
                return False
        for prev in self.seen_dhash:
            if (dh ^ prev).bit_count() <= self.max_hamming or (dh_f ^ prev).bit_count() <= self.max_hamming:
                return False
        self.seen_sha.add(h)
        self.seen_dhash.append(dh)
        return True


def _add_pil_sample(raw_bytes, im, label_name, dedup, samples, source_tag):
    try:
        prep = _prep_pil(im)
        if not dedup.accept(raw_bytes, prep):
            return False
        samples.append((prep, CLASS_TO_IDX[label_name], source_tag))
        return True
    except Exception:
        return False


def _collect_dir(folder, label_name, dedup, samples, source_tag, limit=None, check_dhash=True):
    if not os.path.isdir(folder):
        return 0
    added = 0
    for fname in sorted(os.listdir(folder)):
        if fname.startswith(".") or fname.endswith("~"):
            continue
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            raw = open(fpath, "rb").read()
            if check_dhash:
                with Image.open(io.BytesIO(raw)) as im:
                    if _add_pil_sample(raw, im, label_name, dedup, samples, source_tag):
                        added += 1
            else:
                h = hashlib.sha256(raw).hexdigest()
                if h in dedup.seen_sha:
                    continue
                with Image.open(io.BytesIO(raw)) as im:
                    prep = _prep_pil(im)
                dedup.seen_sha.add(h)
                samples.append((prep, CLASS_TO_IDX[label_name], source_tag))
                added += 1
            if limit and added >= limit:
                break
        except Exception:
            continue
    return added


def _collect_cowteats_parquet(parquet_path, label_name, dedup, samples, source_tag, limit=None):
    if not os.path.exists(parquet_path):
        return 0
    import pyarrow.parquet as pq
    table = pq.read_table(parquet_path)
    added = 0
    for row in table.to_pylist():
        raw = row["image"]["bytes"]
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if _add_pil_sample(raw, im, label_name, dedup, samples, source_tag):
                    added += 1
            if limit and added >= limit:
                break
        except Exception:
            continue
    return added


def _collect_zip_entries(zip_path, entries, dedup, samples, source_tag):
    if not os.path.exists(zip_path):
        return {}
    counts = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        for name, label_name in entries:
            try:
                raw = zf.read(name)
                with Image.open(io.BytesIO(raw)) as im:
                    if _add_pil_sample(raw, im, label_name, dedup, samples, source_tag):
                        counts[label_name] += 1
            except Exception:
                continue
    return dict(counts)


def _collect_clinical_mastitis(cm_root, dedup, samples, max_diseased=350):
    img_root = os.path.join(cm_root, "data", "images")
    lbl_root = os.path.join(cm_root, "data", "labels")
    if not os.path.isdir(img_root):
        return {}
    names = ["Mastitis-High", "Mastitis-Low", "Mastitis-Moderate", "Mastitis-No"]
    counts = Counter()
    # Collect Mastitis-No first, then High & Moderate (skipping ambiguous Low)
    candidates = []
    for sub in sorted(os.listdir(img_root)):
        idir = os.path.join(img_root, sub)
        ldir = os.path.join(lbl_root, sub)
        if not os.path.isdir(idir):
            continue
        for fn in sorted(os.listdir(idir)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            lf = os.path.join(ldir, os.path.splitext(fn)[0] + ".txt")
            if not os.path.exists(lf):
                continue
            lines = [l.strip() for l in open(lf) if l.strip()]
            if not lines:
                continue
            cids = {int(l.split()[0]) for l in lines}
            if len(cids) != 1:
                continue
            cname = names[next(iter(cids))]
            if cname == "Mastitis-Low":
                continue
            target = "HEALTHY UDDER" if cname == "Mastitis-No" else "UDDER_TEAT"
            candidates.append((0 if target == "HEALTHY UDDER" else 1, os.path.join(idir, fn), lines[0], target))
    candidates.sort(key=lambda x: x[0])

    for _, fp, line, target in candidates:
        if target == "UDDER_TEAT" and counts["UDDER_TEAT"] >= max_diseased:
            continue
        try:
            cx, cy, bw, bh = map(float, line.split()[1:5])
            with Image.open(fp) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                pad = 1.6
                x0 = max(0, int((cx - bw * pad / 2) * w))
                y0 = max(0, int((cy - bh * pad / 2) * h))
                x1 = min(w, int((cx + bw * pad / 2) * w))
                y1 = min(h, int((cy + bh * pad / 2) * h))
                if x1 - x0 < 48 or y1 - y0 < 48:
                    continue
                crop = im.crop((x0, y0, x1, y1))
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=92)
                if _add_pil_sample(buf.getvalue(), crop, target, dedup, samples, "clinical_mastitis"):
                    counts[target] += 1
        except Exception:
            continue
    return dict(counts)


def _generate_synthetic_non_cattle(n=250, seed=42):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        mode = i % 5
        if mode == 0:
            c1 = np_rng.integers(0, 256, size=(3,), dtype=np.uint8)
            c2 = np_rng.integers(0, 256, size=(3,), dtype=np.uint8)
            t = np.linspace(0, 1, 256, dtype=np.float32)[:, None, None]
            arr = (c1[None, None, :] * (1 - t) + c2[None, None, :] * t).astype(np.uint8)
            im = Image.fromarray(np.broadcast_to(arr, (256, 256, 3)).copy())
        elif mode == 1:
            bg = tuple(int(x) for x in np_rng.integers(20, 250, size=3))
            im = Image.new("RGB", (256, 256), bg)
            draw = ImageDraw.Draw(im)
            for _ in range(rng.randint(5, 16)):
                x0, y0 = rng.randint(0, 200), rng.randint(0, 220)
                x1, y1 = min(255, x0 + rng.randint(25, 180)), min(255, y0 + rng.randint(8, 45))
                draw.rectangle([x0, y0, x1, y1], fill=tuple(int(x) for x in np_rng.integers(0, 256, size=3)))
        elif mode == 2:
            im = Image.fromarray(np_rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8))
        elif mode == 3:
            bg = tuple(int(x) for x in np_rng.integers(0, 255, size=3))
            im = Image.new("RGB", (256, 256), bg)
            draw = ImageDraw.Draw(im)
            for _ in range(rng.randint(4, 12)):
                x0, y0, r = rng.randint(0, 180), rng.randint(0, 180), rng.randint(15, 70)
                draw.ellipse([x0, y0, x0 + r, y0 + r], fill=tuple(int(x) for x in np_rng.integers(0, 256, size=3)))
        else:
            sq = rng.choice([16, 32, 64])
            c1 = np_rng.integers(0, 256, size=3, dtype=np.uint8)
            c2 = np_rng.integers(0, 256, size=3, dtype=np.uint8)
            yy, xx = np.indices((256, 256))
            im = Image.fromarray(np.where((((xx // sq + yy // sq) % 2) == 0)[..., None], c1, c2))
        out.append((im, CLASS_TO_IDX["NOT_CATTLE"], "synthetic_ood"))
    return out


def ensure_downloads(datasets_root):
    os.makedirs(datasets_root, exist_ok=True)

    zen_zip = os.path.join(datasets_root, "zenodo_fmd", "FMD_Cattle.zip")
    if not os.path.exists(zen_zip):
        os.makedirs(os.path.dirname(zen_zip), exist_ok=True)
        subprocess.run(["curl", "-sL", SOURCES["zenodo_fmd"]["download_url"], "-o", zen_zip], check=True)

    ct_path = os.path.join(datasets_root, "cowteats", "train.parquet")
    if not os.path.exists(ct_path):
        os.makedirs(os.path.dirname(ct_path), exist_ok=True)
        subprocess.run(["curl", "-sL", SOURCES["hf_cowteats"]["download_url"], "-o", ct_path], check=True)

    img_dir = os.path.join(datasets_root, "imagenette", "imagenette2-320")
    if not os.path.isdir(os.path.join(img_dir, "train")):
        tp = os.path.join(datasets_root, "imagenette", "imagenette2-320.tgz")
        os.makedirs(os.path.dirname(tp), exist_ok=True)
        if not os.path.exists(tp):
            subprocess.run(["curl", "-sL", SOURCES["imagenette"]["url"], "-o", tp], check=True)
        with tarfile.open(tp, "r:gz") as tf:
            tf.extractall(os.path.join(datasets_root, "imagenette"))

    sctl_dir = os.path.join(datasets_root, "sctl")
    os.makedirs(sctl_dir, exist_ok=True)
    for fn in ("Train_1.zip", "Train_2.zip", "Test.zip"):
        zp = os.path.join(sctl_dir, fn)
        if not os.path.exists(zp):
            subprocess.run(["curl", "-sL", f"https://raw.githubusercontent.com/YoushanZhang/SCTL/main/{fn}", "-o", zp], check=True)


def load_all_datasets(datasets_root, seed=42, exclude_image=None):
    excluded_dhashes = []
    if exclude_image and os.path.exists(exclude_image):
        with Image.open(exclude_image) as ex_im:
            excluded_dhashes.append(_dhash(_prep_pil(ex_im)))

    dedup = Deduplicator(max_hamming=5, excluded_dhashes=excluded_dhashes)
    samples = []

    # 1. Zenodo FMD_Cattle
    zen_zip = os.path.join(datasets_root, "zenodo_fmd", "FMD_Cattle.zip")
    if os.path.exists(zen_zip):
        with zipfile.ZipFile(zen_zip) as zf:
            entries = []
            for n in sorted(zf.namelist()):
                if n.endswith("/") or n.endswith("~") or "/." in n:
                    continue
                parts = n.split("/")
                if len(parts) >= 3 and parts[1] == "0":
                    entries.append((n, "HEALTHY FMD"))
                elif len(parts) >= 3 and parts[1] == "1":
                    entries.append((n, "FMD"))
        print("  zenodo_fmd:", _collect_zip_entries(zen_zip, entries, dedup, samples, "zenodo_fmd"))

    # 2. LumpySkinDisease_DataHub (unbalanced original)
    lsd_zip = os.path.join(datasets_root, "lumpy_datahub", "lumpy_unbalanced.zip")
    if os.path.exists(lsd_zip):
        with zipfile.ZipFile(lsd_zip) as zf:
            entries = []
            for n in sorted(zf.namelist()):
                if n.endswith("/") or "/." in n:
                    continue
                bn = os.path.basename(n).lower()
                if bn.startswith(("mild", "seve")):
                    entries.append((n, "LSD"))
                elif bn.startswith("norm"):
                    entries.append((n, "HEALTHY LSD"))
        print("  lumpy_datahub:", _collect_zip_entries(lsd_zip, entries, dedup, samples, "lumpy_datahub"))

    # 3. Cattle Disease Detection (FMD, LSD, Mastitis/Teat, Healthy) - non-aug only
    cdd_root = os.path.join(datasets_root, "cattle_disease_detection", "New-Cattle-Diseasee-3")
    if os.path.isdir(cdd_root):
        cdd_counts = Counter()
        for cls_dir, target in [("fmd", "FMD"), ("lumpy skin", "LSD"), ("mastitis", "UDDER_TEAT"), ("healthy", None)]:
            for sp in ("train", "valid", "test"):
                folder = os.path.join(cdd_root, sp, cls_dir)
                if not os.path.isdir(folder):
                    continue
                for fn in sorted(os.listdir(folder)):
                    if fn.startswith((".", "aug_", "aug2_")) or fn.endswith("~"):
                        continue
                    fp = os.path.join(folder, fn)
                    if not os.path.isfile(fp):
                        continue
                    lbl = target
                    if lbl is None:
                        lbl = "HEALTHY UDDER" if ("normal" in fn.lower() or "teat" in fn.lower()) else "HEALTHY LSD"
                    try:
                        raw = open(fp, "rb").read()
                        with Image.open(io.BytesIO(raw)) as im:
                            if _add_pil_sample(raw, im, lbl, dedup, samples, "cattle_disease_detection"):
                                cdd_counts[lbl] += 1
                    except Exception:
                        continue
        print("  cattle_disease_detection:", dict(cdd_counts))

    # 4. Mastitis_Cow_Disease_Detection (GitHub udder photos)
    mg_root = os.path.join(datasets_root, "mastitis_github", "Dataset")
    if os.path.isdir(mg_root):
        n_mg_m = _collect_dir(os.path.join(mg_root, "Mastitis_images"), "UDDER_TEAT", dedup, samples, "mastitis_github")
        n_mg_h = _collect_dir(os.path.join(mg_root, "healthy_images"), "HEALTHY UDDER", dedup, samples, "mastitis_github")
        print(f"  mastitis_github: UDDER_TEAT={n_mg_m}, HEALTHY UDDER={n_mg_h}")

    # 5. Clinical-Mastitis (cropped udder ROIs)
    cm_root = os.path.join(datasets_root, "clinical_mastitis")
    if os.path.isdir(cm_root):
        print("  clinical_mastitis:", _collect_clinical_mastitis(cm_root, dedup, samples, max_diseased=350))

    # 6. SCTL Dairy Cow Teat-End Hyperkeratosis (Score 1 healthy vs Score 3/4 severe lesions)
    sctl_dir = os.path.join(datasets_root, "sctl")
    sctl_counts = Counter()
    for zp_name, default_lbl, cap in [("Train_2.zip", "UDDER_TEAT", None), ("Train_1.zip", "HEALTHY UDDER", 350)]:
        zp = os.path.join(sctl_dir, zp_name)
        if os.path.exists(zp):
            with zipfile.ZipFile(zp) as zf:
                imgs = [n for n in sorted(zf.namelist()) if n.lower().endswith((".jpg", ".jpeg", ".png")) and "/." not in n]
                if cap:
                    imgs = imgs[:cap]
                res = _collect_zip_entries(zp, [(n, default_lbl) for n in imgs], dedup, samples, "sctl")
                sctl_counts.update(res)
    test_zp = os.path.join(sctl_dir, "Test.zip")
    if os.path.exists(test_zp):
        with zipfile.ZipFile(test_zp) as zf:
            entries = []
            c1_n = 0
            for n in sorted(zf.namelist()):
                if not n.lower().endswith((".jpg", ".jpeg", ".png")) or "/." in n:
                    continue
                m = re.search(r"_(C\d)_", n)
                if not m:
                    continue
                if m.group(1) in ("C3", "C4"):
                    entries.append((n, "UDDER_TEAT"))
                elif m.group(1) == "C1" and c1_n < 100:
                    entries.append((n, "HEALTHY UDDER"))
                    c1_n += 1
        sctl_counts.update(_collect_zip_entries(test_zp, entries, dedup, samples, "sctl"))
    if sctl_counts:
        print("  sctl:", dict(sctl_counts))

    # 7. Hugging Face cowteats1 (healthy cow teat controls)
    ct_path = os.path.join(datasets_root, "cowteats", "train.parquet")
    nct = _collect_cowteats_parquet(ct_path, "HEALTHY UDDER", dedup, samples, "hf_cowteats", limit=350)
    print(f"  hf_cowteats (HEALTHY UDDER): {nct}")

    # 8. Imagenette2-320 (non-cattle controls)
    img_dir = os.path.join(datasets_root, "imagenette", "imagenette2-320")
    if not os.path.isdir(os.path.join(img_dir, "train")):
        tp = os.path.join(datasets_root, "imagenette", "imagenette2-320.tgz")
        if os.path.exists(tp):
            with tarfile.open(tp, "r:gz") as tf:
                tf.extractall(os.path.join(datasets_root, "imagenette"))

    img_train = os.path.join(img_dir, "train")
    nc_real = 0
    for sub in sorted(os.listdir(img_train)):
        sub_p = os.path.join(img_train, sub)
        if os.path.isdir(sub_p):
            nc_real += _collect_dir(sub_p, "NOT_CATTLE", dedup, samples, "imagenette_train", limit=150, check_dhash=False)
    print(f"  imagenette_train (NOT_CATTLE): {nc_real}")

    syn = _generate_synthetic_non_cattle(250, seed=seed)
    samples.extend(syn)
    print(f"  synthetic_ood (NOT_CATTLE): {len(syn)}")

    ood_val_samples = []
    img_val = os.path.join(img_dir, "val")
    for sub in sorted(os.listdir(img_val)):
        sub_p = os.path.join(img_val, sub)
        if os.path.isdir(sub_p):
            _collect_dir(sub_p, "NOT_CATTLE", dedup, ood_val_samples, "imagenette_val", limit=50, check_dhash=False)
    ood_val_samples.extend(_generate_synthetic_non_cattle(100, seed=seed + 999))
    print(f"  independent unseen OOD test pool: {len(ood_val_samples)}")
    return samples, ood_val_samples


class CachedImageDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.transform(self.items[idx][0]), self.items[idx][1]


class DualOutputBackbone(nn.Module):
    def __init__(self, arch, num_classes=len(CLASSES)):
        super().__init__()
        self.arch = arch
        if arch == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4, m.avgpool)
            self.head = nn.Linear(m.fc.in_features, num_classes)
        elif arch == "resnet34":
            m = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4, m.avgpool)
            self.head = nn.Linear(m.fc.in_features, num_classes)
        elif arch == "mobilenet_v3_large":
            m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
            for pname, p in m.named_parameters():
                if not pname.startswith(("features.10", "features.11", "features.12", "features.13", "features.14", "features.15", "features.16", "classifier")):
                    p.requires_grad = False
            self.features = m.features
            self.avgpool = m.avgpool
            self.proj = nn.Sequential(m.classifier[0], m.classifier[1], m.classifier[2])
            self.head = nn.Linear(m.classifier[3].in_features, num_classes)
        else:
            raise ValueError(f"Unknown architecture: {arch}")

    def forward(self, x):
        if self.arch == "mobilenet_v3_large":
            feat = torch.flatten(self.avgpool(self.features(x)), 1)
            emb = self.proj(feat)
        else:
            emb = torch.flatten(self.stem(x), 1)
        emb_norm = F.normalize(emb, p=2, dim=1)
        logits = self.head(emb)
        return logits, emb_norm


def _softmax_np(logits, temp=1.0):
    z = logits / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_model(model, loader, device, temp=1.0):
    model.eval()
    logits_all, emb_all, labels_all = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits, emb = model(x.to(device))
            logits_all.append(logits.cpu().numpy())
            emb_all.append(emb.cpu().numpy())
            labels_all.append(y.numpy())
    logits = np.vstack(logits_all)
    probs = _softmax_np(logits, temp=temp)
    embs = np.vstack(emb_all)
    y_true = np.concatenate(labels_all)
    y_pred = probs.argmax(axis=1)
    return {
        "logits": logits,
        "probs": probs,
        "embs": embs,
        "y_true": y_true,
        "y_pred": y_pred,
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "loss": float(log_loss(y_true, probs, labels=list(range(len(CLASSES))))),
    }


def fit_temperature(val_logits, val_y):
    def nll(t):
        p = _softmax_np(val_logits, temp=float(t))
        return float(log_loss(val_y, p, labels=list(range(len(CLASSES)))))
    res = minimize_scalar(nll, bounds=(0.5, 4.0), method="bounded")
    return round(float(res.x), 3)


def train_candidate(arch, train_items, val_items, class_weights, epochs, batch_size, device):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_loader = DataLoader(CachedImageDataset(train_items, train_tf), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(CachedImageDataset(val_items, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)

    model = DualOutputBackbone(arch, num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score, best_loss, best_state, best_metrics = -1.0, 1e9, None, None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        scheduler.step()

        val_m = evaluate_model(model, val_loader, device)
        print(
            f"  [{arch}] Epoch {epoch:02d}/{epochs} | train_loss={total_loss/len(train_items):.4f} "
            f"| val_acc={val_m['acc']*100:.1f}% | val_macro_f1={val_m['macro_f1']*100:.1f}% | val_loss={val_m['loss']:.4f}"
        )
        if val_m["macro_f1"] > best_score or (abs(val_m["macro_f1"] - best_score) < 1e-4 and val_m["loss"] < best_loss):
            best_score, best_loss = val_m["macro_f1"], val_m["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = val_m

    model.load_state_dict(best_state)
    return model, best_metrics, time.time() - t0


def compute_centroids_and_ood(model, train_items, val_items, ood_items, temp, batch_size, device):
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tr_loader = DataLoader(CachedImageDataset(train_items, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    tr_m = evaluate_model(model, tr_loader, device, temp=temp)

    centroids = {}
    for cls in CATTLE_CLASSES:
        mask = tr_m["y_true"] == CLASS_TO_IDX[cls]
        c_vec = tr_m["embs"][mask].mean(axis=0)
        centroids[cls] = c_vec / (np.linalg.norm(c_vec) + 1e-8)
    centroid_mat = np.stack([centroids[c] for c in CATTLE_CLASSES], axis=0)

    val_loader = DataLoader(CachedImageDataset(val_items, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    val_m = evaluate_model(model, val_loader, device, temp=temp)
    cattle_mask = val_m["y_true"] != CLASS_TO_IDX["NOT_CATTLE"]
    cattle_sims = (val_m["embs"][cattle_mask] @ centroid_mat.T).max(axis=1)

    ood_loader = DataLoader(CachedImageDataset(ood_items, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    ood_m = evaluate_model(model, ood_loader, device, temp=temp)
    ood_sims = (ood_m["embs"] @ centroid_mat.T).max(axis=1)
    ood_p_nc = ood_m["probs"][:, CLASS_TO_IDX["NOT_CATTLE"]]

    sim_thresh = float(np.percentile(cattle_sims, 2.0))
    ood_rejected = (ood_p_nc >= 0.25) | (ood_sims < sim_thresh)
    cattle_kept = (val_m["probs"][cattle_mask, CLASS_TO_IDX["NOT_CATTLE"]] < 0.25) & (cattle_sims >= sim_thresh)
    print(f"OOD cosine threshold={sim_thresh:.3f} | cattle val kept={cattle_kept.mean()*100:.1f}% | unseen OOD rejected={ood_rejected.mean()*100:.1f}%")
    return {c: centroids[c].tolist() for c in CATTLE_CLASSES}, round(sim_thresh, 4), round(float(ood_rejected.mean() * 100.0), 1)


def clinical_metrics(probs, y_true):
    clin_labels = ["Foot-and-mouth disease", "Lumpy skin disease", "Mastitis / Udder or teat", "Healthy", "Not cattle"]
    p_clin = np.column_stack([
        probs[:, CLASS_TO_IDX["FMD"]],
        probs[:, CLASS_TO_IDX["LSD"]],
        probs[:, CLASS_TO_IDX["UDDER_TEAT"]],
        probs[:, CLASS_TO_IDX["HEALTHY FMD"]] + probs[:, CLASS_TO_IDX["HEALTHY LSD"]] + probs[:, CLASS_TO_IDX["HEALTHY UDDER"]],
        probs[:, CLASS_TO_IDX["NOT_CATTLE"]],
    ])
    map_idx = {
        "FMD": 0,
        "LSD": 1,
        "UDDER_TEAT": 2,
        "HEALTHY FMD": 3,
        "HEALTHY LSD": 3,
        "HEALTHY UDDER": 3,
        "NOT_CATTLE": 4,
    }
    y_true_clin = np.array([map_idx[CLASSES[y]] for y in y_true])
    y_pred_clin = p_clin.argmax(axis=1)
    rep = classification_report(y_true_clin, y_pred_clin, target_names=clin_labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true_clin, y_pred_clin).tolist()
    return {
        "labels": clin_labels,
        "acc": round(100.0 * accuracy_score(y_true_clin, y_pred_clin), 1),
        "balanced_acc": round(100.0 * balanced_accuracy_score(y_true_clin, y_pred_clin), 1),
        "macro_f1": round(100.0 * f1_score(y_true_clin, y_pred_clin, average="macro"), 1),
        "per_class": {
            lbl: {
                "precision": round(100.0 * rep[lbl]["precision"], 1),
                "recall": round(100.0 * rep[lbl]["recall"], 1),
                "f1": round(100.0 * rep[lbl]["f1-score"], 1),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in clin_labels
        },
        "confusion_matrix": cm,
    }


def export_onnx(model, out_path, sample_tensor):
    import onnx
    import onnxruntime as ort

    model_cpu = model.cpu().eval()
    tmp_path = out_path + ".tmp.onnx"
    torch.onnx.export(
        model_cpu,
        sample_tensor,
        tmp_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits", "embedding"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        dynamo=False,
    )
    onnx_model = onnx.load(tmp_path, load_external_data=True)
    onnx.save_model(onnx_model, out_path, save_as_external_data=False)
    for ext in (tmp_path, tmp_path + ".data"):
        if os.path.exists(ext):
            os.remove(ext)

    with torch.no_grad():
        pt_logits, pt_emb = model_cpu(sample_tensor)
        pt_logits, pt_emb = pt_logits.numpy(), pt_emb.numpy()
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_logits, ort_emb = sess.run(["logits", "embedding"], {"image": sample_tensor.numpy()})
    max_diff = float(max(np.max(np.abs(pt_logits - ort_logits)), np.max(np.abs(pt_emb - ort_emb))))
    print(f"ONNX export verified (single file {os.path.getsize(out_path)/1e6:.2f} MB, max diff={max_diff:.2e})")
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff}")


def main():
    parser = argparse.ArgumentParser(description="Train multi-dataset VetGuard cattle vision model.")
    parser.add_argument("--datasets-root", default=os.path.join(ROOT, "data", "datasets"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=["resnet18"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-image", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    if args.download:
        ensure_downloads(args.datasets_root)

    print(f"Loading and deduplicating all datasets from {args.datasets_root}...")
    samples, ood_val_samples = load_all_datasets(args.datasets_root, seed=args.seed, exclude_image=args.exclude_image)
    labels = np.array([s[1] for s in samples])
    counts = Counter(labels.tolist())
    print("Combined counts:", {CLASSES[k]: v for k, v in sorted(counts.items())}, f"(total={len(samples)})")

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=args.seed)
    train_idx, temp_idx = next(sss1.split(np.zeros(len(samples)), labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(temp_idx)), labels[temp_idx]))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    train_items = [samples[i] for i in train_idx]
    val_items = [samples[i] for i in val_idx]
    test_items = [samples[i] for i in test_idx]
    print(f"Split sizes: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    train_counts = Counter(s[1] for s in train_items)
    raw_w = np.array([np.sqrt(len(train_items) / (len(CLASSES) * train_counts[i])) for i in range(len(CLASSES))], dtype=np.float32)
    raw_w = raw_w / raw_w.mean()
    class_weights = torch.tensor(raw_w, dtype=torch.float32)
    print("Class weights (sqrt balanced):", {CLASSES[i]: round(float(raw_w[i]), 3) for i in range(len(CLASSES))})

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    candidates_summary = {}
    best_arch, best_model, best_val_m, best_val_f1, best_val_loss = None, None, None, -1.0, 1e9
    for arch in args.models:
        print(f"\n=== Training candidate: {arch} ===")
        model, val_m, elapsed = train_candidate(
            arch, train_items, val_items, class_weights, args.epochs, args.batch_size, device
        )
        candidates_summary[arch] = {
            "val_acc": round(val_m["acc"] * 100.0, 1),
            "val_balanced_acc": round(val_m["balanced_acc"] * 100.0, 1),
            "val_macro_f1": round(val_m["macro_f1"] * 100.0, 1),
            "val_loss": round(val_m["loss"], 4),
            "train_seconds": round(elapsed, 1),
        }
        if val_m["macro_f1"] > best_val_f1 or (abs(val_m["macro_f1"] - best_val_f1) < 1e-4 and val_m["loss"] < best_val_loss):
            best_val_f1, best_val_loss = val_m["macro_f1"], val_m["loss"]
            best_arch, best_model, best_val_m = arch, model, val_m

    temp = fit_temperature(best_val_m["logits"], best_val_m["y_true"])
    print(f"\nCalibrated validation temperature T={temp}")

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_loader = DataLoader(CachedImageDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_m = evaluate_model(best_model, test_loader, device, temp=temp)
    clin_m = clinical_metrics(test_m["probs"], test_m["y_true"])
    centroids, sim_thresh, unseen_ood_rej = compute_centroids_and_ood(
        best_model, train_items, val_items, ood_val_samples, temp, args.batch_size, device
    )

    print(f"\n=== Winner: {best_arch} ===")
    print(f"Held-out 7-class test: acc={test_m['acc']*100:.1f}%, balanced_acc={test_m['balanced_acc']*100:.1f}%, macro_f1={test_m['macro_f1']*100:.1f}%")
    print(f"Held-out 5-class clinical+OOD: acc={clin_m['acc']}%, balanced_acc={clin_m['balanced_acc']}%, macro_f1={clin_m['macro_f1']}%")
    print("Per-class clinical test report:", json.dumps(clin_m["per_class"], indent=2))
    print("Clinical confusion matrix:", clin_m["confusion_matrix"])

    sample_batch = torch.stack([eval_tf(test_items[i][0]) for i in range(min(4, len(test_items)))])
    export_onnx(best_model, ONNX_PATH, sample_batch)

    cattle_total = sum(v for k, v in counts.items() if CLASSES[k] != "NOT_CATTLE")
    meta = {
        "available": True,
        "algo": best_arch,
        "temperature": temp,
        "image_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "classes": CLASSES,
        "cattle_classes": CATTLE_CLASSES,
        "centroids": centroids,
        "ood_sim_threshold": sim_thresh,
        "not_cattle_prob_threshold": 0.25,
        "dataset": {
            "name": "Multi-source Cattle FMD / LSD / Udder-Teat Disease / Healthy + Non-Cattle OOD Benchmark",
            "doi": "10.5281/zenodo.7779246; 10.5281/zenodo.11003967; 10.3390/ani12070886",
            "sources": list(SOURCES.values()),
            "total_images": len(samples),
            "cattle_images": cattle_total,
            "class_counts": {CLASSES[k]: v for k, v in sorted(counts.items())},
        },
        "split": {
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
            "unseen_ood_test": len(ood_val_samples),
            "seed": args.seed,
        },
        "test_metrics": {
            "seven_class_acc": round(test_m["acc"] * 100.0, 1),
            "seven_class_balanced_acc": round(test_m["balanced_acc"] * 100.0, 1),
            "seven_class_macro_f1": round(test_m["macro_f1"] * 100.0, 1),
            "clinical_acc": clin_m["acc"],
            "clinical_balanced_acc": clin_m["balanced_acc"],
            "clinical_macro_f1": clin_m["macro_f1"],
            "clinical_per_class": clin_m["per_class"],
            "clinical_confusion_matrix": clin_m["confusion_matrix"],
            "clinical_labels": clin_m["labels"],
            "unseen_ood_rejection_rate": unseen_ood_rej,
        },
        "compared": candidates_summary,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model to {ONNX_PATH} and metadata to {META_PATH}")


if __name__ == "__main__":
    main()
