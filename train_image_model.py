"""Train and calibrate a multi-dataset cattle disease image classifier + non-cattle OOD gate.

Datasets used:
1. Mendeley Data FMD-LSD Differential Diagnosis (DOI: 10.17632/ggpwpscjvm.1, CC BY 4.0)
2. Zenodo FMD Cattle (DOI: 10.5281/zenodo.7779246, CC BY 4.0) - excluding '~' backup duplicates
3. Mendeley Data Lumpy Skin Images Dataset (DOI: 10.17632/w36hpf86j2.1, CC BY 4.0)
4. Hugging Face cowteats1 (450 healthy cow teat controls)
5. Non-cattle controls: Imagenette2-320 + synthetic UI/gradient/noise patterns

Includes square-root class weighting, post-hoc temperature scaling on validation NLL,
and validation-calibrated OOD cosine threshold.
"""
import argparse
import hashlib
import io
import json
import os
import random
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

CLASSES = ["FMD", "HEALTHY FMD", "HEALTHY LSD", "LSD", "NOT_CATTLE"]
CATTLE_CLASSES = ["FMD", "HEALTHY FMD", "HEALTHY LSD", "LSD"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

SOURCES = {
    "mendeley_fmd_lsd": {
        "name": "Field-Oriented FMD-LSD Differential Diagnosis Dataset",
        "doi": "10.17632/ggpwpscjvm.1",
        "url": "https://data.mendeley.com/datasets/ggpwpscjvm/1",
        "download_url": "https://data.mendeley.com/public-files/datasets/ggpwpscjvm/files/18cdf313-82c9-4ff0-a887-0028519ac449/file_downloaded",
        "license": "CC BY 4.0",
    },
    "zenodo_fmd": {
        "name": "FMD Cattle (University of Surrey)",
        "doi": "10.5281/zenodo.7779246",
        "url": "https://zenodo.org/records/7779246",
        "download_url": "https://zenodo.org/api/records/7779246/files/FMD_Cattle.zip/content",
        "license": "CC BY 4.0",
    },
    "mendeley_lsd": {
        "name": "Lumpy Skin Images Dataset",
        "doi": "10.17632/w36hpf86j2.1",
        "url": "https://data.mendeley.com/datasets/w36hpf86j2/1",
        "download_url": "https://data.mendeley.com/public-files/datasets/w36hpf86j2/files/9bac7442-f3db-4ed8-b39c-b66c48e3677f/file_downloaded",
        "license": "CC BY 4.0",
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


def _collect_dir(folder, label_name, seen_hashes, samples, source_tag, limit=None):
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
            with open(fpath, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if h in seen_hashes:
                continue
            with Image.open(fpath) as im:
                prep = _prep_pil(im)
            seen_hashes.add(h)
            samples.append((prep, CLASS_TO_IDX[label_name], source_tag))
            added += 1
            if limit and added >= limit:
                break
        except Exception:
            continue
    return added


def _collect_cowteats_parquet(parquet_path, label_name, seen_hashes, samples, source_tag):
    if not os.path.exists(parquet_path):
        return 0
    import pyarrow.parquet as pq
    table = pq.read_table(parquet_path)
    added = 0
    for row in table.to_pylist():
        raw = row["image"]["bytes"]
        h = hashlib.sha256(raw).hexdigest()
        if h in seen_hashes:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im:
                prep = _prep_pil(im)
            seen_hashes.add(h)
            samples.append((prep, CLASS_TO_IDX[label_name], source_tag))
            added += 1
        except Exception:
            continue
    return added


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
    fmd_lsd_dir = os.path.join(datasets_root, "fmd_lsd")
    if not os.path.isdir(os.path.join(fmd_lsd_dir, "images")):
        zp = os.path.join(datasets_root, "FMD_LSD.zip")
        if not os.path.exists(zp):
            urllib.request.urlretrieve(SOURCES["mendeley_fmd_lsd"]["download_url"], zp)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(fmd_lsd_dir)

    zen_dir = os.path.join(datasets_root, "zenodo_fmd", "extracted")
    if not os.path.isdir(os.path.join(zen_dir, "FMD_Cattle")):
        zp = os.path.join(datasets_root, "zenodo_fmd", "FMD_Cattle.zip")
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        if not os.path.exists(zp):
            urllib.request.urlretrieve(SOURCES["zenodo_fmd"]["download_url"], zp)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(zen_dir)

    mlsd_dir = os.path.join(datasets_root, "mendeley_lsd", "extracted")
    if not os.path.isdir(os.path.join(mlsd_dir, "Lumpy Skin")):
        zp = os.path.join(datasets_root, "mendeley_lsd", "lsd.zip")
        os.makedirs(os.path.dirname(zp), exist_ok=True)
        if not os.path.exists(zp):
            urllib.request.urlretrieve(SOURCES["mendeley_lsd"]["download_url"], zp)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(mlsd_dir)

    ct_path = os.path.join(datasets_root, "cowteats", "train.parquet")
    if not os.path.exists(ct_path):
        os.makedirs(os.path.dirname(ct_path), exist_ok=True)
        urllib.request.urlretrieve(SOURCES["hf_cowteats"]["download_url"], ct_path)

    img_dir = os.path.join(datasets_root, "imagenette", "imagenette2-320")
    if not os.path.isdir(os.path.join(img_dir, "train")):
        tp = os.path.join(datasets_root, "imagenette", "imagenette2-320.tgz")
        os.makedirs(os.path.dirname(tp), exist_ok=True)
        if not os.path.exists(tp):
            urllib.request.urlretrieve(SOURCES["imagenette"]["url"], tp)
        with tarfile.open(tp, "r:gz") as tf:
            tf.extractall(os.path.join(datasets_root, "imagenette"))


def load_all_datasets(datasets_root, seed=42):
    seen_hashes = set()
    samples = []

    base1 = os.path.join(datasets_root, "fmd_lsd", "images")
    for cls in ["FMD", "HEALTHY FMD", "HEALTHY LSD", "LSD"]:
        n = _collect_dir(os.path.join(base1, cls), cls, seen_hashes, samples, "mendeley_fmd_lsd")
        print(f"  mendeley_fmd_lsd/{cls}: {n}")

    base2 = os.path.join(datasets_root, "zenodo_fmd", "extracted", "FMD_Cattle")
    n0 = _collect_dir(os.path.join(base2, "0"), "HEALTHY FMD", seen_hashes, samples, "zenodo_fmd")
    n1 = _collect_dir(os.path.join(base2, "1"), "FMD", seen_hashes, samples, "zenodo_fmd")
    print(f"  zenodo_fmd/0 (HEALTHY FMD): {n0}, zenodo_fmd/1 (FMD): {n1}")

    base3 = os.path.join(datasets_root, "mendeley_lsd", "extracted")
    nl = _collect_dir(os.path.join(base3, "Lumpy Skin"), "LSD", seen_hashes, samples, "mendeley_lsd")
    nn = _collect_dir(os.path.join(base3, "Normal Skin"), "HEALTHY LSD", seen_hashes, samples, "mendeley_lsd")
    print(f"  mendeley_lsd/Lumpy Skin (LSD): {nl}, Normal Skin (HEALTHY LSD): {nn}")

    ct_path = os.path.join(datasets_root, "cowteats", "train.parquet")
    nct = _collect_cowteats_parquet(ct_path, "HEALTHY FMD", seen_hashes, samples, "hf_cowteats")
    print(f"  hf_cowteats (HEALTHY FMD/teat): {nct}")

    img_train = os.path.join(datasets_root, "imagenette", "imagenette2-320", "train")
    nc_real = 0
    for sub in sorted(os.listdir(img_train)):
        sub_p = os.path.join(img_train, sub)
        if os.path.isdir(sub_p):
            nc_real += _collect_dir(sub_p, "NOT_CATTLE", seen_hashes, samples, "imagenette_train", limit=150)
    print(f"  imagenette_train (NOT_CATTLE): {nc_real}")

    syn = _generate_synthetic_non_cattle(250, seed=seed)
    samples.extend(syn)
    print(f"  synthetic_ood (NOT_CATTLE): {len(syn)}")

    ood_val_samples = []
    img_val = os.path.join(datasets_root, "imagenette", "imagenette2-320", "val")
    for sub in sorted(os.listdir(img_val)):
        sub_p = os.path.join(img_val, sub)
        if os.path.isdir(sub_p):
            _collect_dir(sub_p, "NOT_CATTLE", seen_hashes, ood_val_samples, "imagenette_val", limit=50)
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
    def __init__(self, arch, num_classes=5):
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
    clin_labels = ["Foot-and-mouth disease", "Lumpy skin disease", "Healthy", "Not cattle"]
    p_clin = np.column_stack([
        probs[:, CLASS_TO_IDX["FMD"]],
        probs[:, CLASS_TO_IDX["LSD"]],
        probs[:, CLASS_TO_IDX["HEALTHY FMD"]] + probs[:, CLASS_TO_IDX["HEALTHY LSD"]],
        probs[:, CLASS_TO_IDX["NOT_CATTLE"]],
    ])
    y_true_clin = np.array([
        0 if CLASSES[y] == "FMD" else 1 if CLASSES[y] == "LSD" else 3 if CLASSES[y] == "NOT_CATTLE" else 2
        for y in y_true
    ])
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
    parser.add_argument("--models", nargs="+", default=["resnet18", "resnet34"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    if args.download:
        ensure_downloads(args.datasets_root)

    print(f"Loading and deduplicating all datasets from {args.datasets_root}...")
    samples, ood_val_samples = load_all_datasets(args.datasets_root, seed=args.seed)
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

    # Square-root inverse class weights prevent extreme healthy->LSD false positives while helping FMD recall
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
    print(f"Held-out 5-class test: acc={test_m['acc']*100:.1f}%, balanced_acc={test_m['balanced_acc']*100:.1f}%, macro_f1={test_m['macro_f1']*100:.1f}%")
    print(f"Held-out 4-class clinical+OOD: acc={clin_m['acc']}%, balanced_acc={clin_m['balanced_acc']}%, macro_f1={clin_m['macro_f1']}%")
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
            "name": "Multi-source Cattle FMD/LSD/Teat-Control + Non-Cattle OOD Benchmark",
            "doi": "10.17632/ggpwpscjvm.1; 10.5281/zenodo.7779246; 10.17632/w36hpf86j2.1",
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
            "five_class_acc": round(test_m["acc"] * 100.0, 1),
            "five_class_balanced_acc": round(test_m["balanced_acc"] * 100.0, 1),
            "five_class_macro_f1": round(test_m["macro_f1"] * 100.0, 1),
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
