"""Train and benchmark an image-based cattle disease classifier (FMD, LSD, Healthy)
from the Mendeley Data FMD-LSD Differential Diagnosis dataset (DOI: 10.17632/ggpwpscjvm.1,
CC BY 4.0) and export the winning model to ONNX for lightweight inference.
"""
import argparse
import hashlib
import json
import os
import random
import time
import urllib.request
import zipfile
from collections import Counter

import numpy as np
from PIL import Image, ImageOps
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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(ROOT, "image_model.onnx")
META_PATH = os.path.join(ROOT, "image_model_meta.json")
DEFAULT_DATA_DIR = os.path.join(ROOT, "data", "fmd_lsd")

DATASET_META = {
    "name": "A Field-Oriented Benchmark Dataset for FMD–LSD Differential Diagnosis in Beef Cattle Under Unconstrained Farm Conditions",
    "doi": "10.17632/ggpwpscjvm.1",
    "url": "https://data.mendeley.com/datasets/ggpwpscjvm/1",
    "download_url": "https://data.mendeley.com/public-files/datasets/ggpwpscjvm/files/18cdf313-82c9-4ff0-a887-0028519ac449/file_downloaded",
    "sha256": "f296b2548cca807b4a7fe662823cdd9d0ae41b4f5f1fd2d4cc17aea25d810fcf",
    "license": "CC BY 4.0",
    "authors": "Audity Rani Paul, Susmoy Biswas (Daffodil International University)",
}

CLASSES = ["FMD", "HEALTHY FMD", "HEALTHY LSD", "LSD"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
CLINICAL_MAP = {
    "FMD": "Foot-and-mouth disease",
    "LSD": "Lumpy skin disease",
    "HEALTHY FMD": "Healthy",
    "HEALTHY LSD": "Healthy",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_and_extract(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    images_dir = os.path.join(data_dir, "images")
    if os.path.isdir(images_dir) and all(os.path.isdir(os.path.join(images_dir, c)) for c in CLASSES):
        print(f"Dataset already present at {images_dir}")
        return images_dir

    zip_path = os.path.join(data_dir, "FMD_LSD.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading Mendeley dataset ({DATASET_META['doi']})...")
        urllib.request.urlretrieve(DATASET_META["download_url"], zip_path)

    digest = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DATASET_META["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {zip_path}: got {digest.hexdigest()}")

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return images_dir


def load_samples(images_dir):
    samples = []
    seen_hashes = set()
    for cls in CLASSES:
        cls_dir = os.path.join(images_dir, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for fname in sorted(os.listdir(cls_dir)):
            if fname.startswith("."):
                continue
            fpath = os.path.join(cls_dir, fname)
            if not os.path.isfile(fpath):
                continue
            with open(fpath, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            with Image.open(fpath) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                # Pre-resize shorter side to 256 for fast augmentation during training
                w, h_px = im.size
                scale = 256.0 / min(w, h_px)
                if scale < 1.0 or max(w, h_px) > 512:
                    new_w, new_h = max(256, int(round(w * scale))), max(256, int(round(h_px * scale)))
                    im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
                samples.append((im, CLASS_TO_IDX[cls]))
    return samples


class CachedImageDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, label = self.items[idx]
        return self.transform(img), label


def build_backbone(name, num_classes=4):
    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        model = models.mobilenet_v3_large(weights=weights)
        for pname, p in model.named_parameters():
            if not pname.startswith(("features.12", "features.13", "features.14", "features.15", "features.16", "classifier")):
                p.requires_grad = False
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        for pname, p in model.named_parameters():
            if not pname.startswith(("features.8", "features.9", "features.10", "features.11", "features.12", "classifier")):
                p.requires_grad = False
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        for pname, p in model.named_parameters():
            if not pname.startswith(("features.5", "features.6", "features.7", "features.8", "classifier")):
                p.requires_grad = False
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model
    raise ValueError(f"Unknown architecture: {name}")


def evaluate_model(model, loader, device):
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_all.append(probs)
            labels_all.append(y.numpy())
    probs = np.vstack(probs_all)
    y_true = np.concatenate(labels_all)
    y_pred = probs.argmax(axis=1)
    return {
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "loss": float(log_loss(y_true, probs, labels=list(range(len(CLASSES))))),
    }


def train_candidate(arch, train_items, val_items, class_weights, epochs, batch_size, device):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.72, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_loader = DataLoader(CachedImageDataset(train_items, train_tf), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(CachedImageDataset(val_items, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_backbone(arch, num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)

    # Fine-tune trainable parameters with cosine schedule
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_loss = 1e9
    best_state = None
    best_metrics = None

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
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
            best_score = val_m["macro_f1"]
            best_loss = val_m["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = val_m

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    return model, best_metrics, elapsed


def clinical_metrics(probs, y_true):
    """Collapse HEALTHY FMD + HEALTHY LSD into a single 'Healthy' clinical class."""
    clin_labels = ["Foot-and-mouth disease", "Lumpy skin disease", "Healthy"]
    p_clin = np.column_stack([
        probs[:, CLASS_TO_IDX["FMD"]],
        probs[:, CLASS_TO_IDX["LSD"]],
        probs[:, CLASS_TO_IDX["HEALTHY FMD"]] + probs[:, CLASS_TO_IDX["HEALTHY LSD"]],
    ])
    y_true_clin = np.array([
        0 if CLASSES[y] == "FMD" else 1 if CLASSES[y] == "LSD" else 2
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
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    # Consolidate into a single self-contained ONNX file if external data was created
    onnx_model = onnx.load(tmp_path, load_external_data=True)
    onnx.save_model(onnx_model, out_path, save_as_external_data=False)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    if os.path.exists(tmp_path + ".data"):
        os.remove(tmp_path + ".data")

    # Verify ONNX numerical parity with PyTorch
    with torch.no_grad():
        pt_out = model_cpu(sample_tensor).numpy()
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"image": sample_tensor.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"ONNX export verified (single file {os.path.getsize(out_path)/1e6:.2f} MB, max logit diff={max_diff:.2e})")
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff}")


def main():
    parser = argparse.ArgumentParser(description="Train VetGuard cattle disease image model.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory containing images/ or where dataset will be downloaded.")
    parser.add_argument("--download", action="store_true", help="Download dataset from Mendeley Data if not already present.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_large"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    images_dir = os.path.join(args.data_dir, "images")
    if args.download or not os.path.isdir(images_dir):
        images_dir = download_and_extract(args.data_dir)

    print(f"Loading and deduplicating images from {images_dir}...")
    samples = load_samples(images_dir)
    labels = np.array([y for _, y in samples])
    counts = Counter(labels.tolist())
    print("Dataset counts:", {CLASSES[k]: v for k, v in sorted(counts.items())}, f"(total={len(samples)})")

    # Stratified 70% train / 15% val / 15% test split
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=args.seed)
    train_idx, temp_idx = next(sss1.split(np.zeros(len(samples)), labels))
    temp_labels = labels[temp_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(temp_idx)), temp_labels))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_items = [samples[i] for i in train_idx]
    val_items = [samples[i] for i in val_idx]
    test_items = [samples[i] for i in test_idx]
    print(f"Split sizes: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    train_counts = Counter(y for _, y in train_items)
    total_train = len(train_items)
    raw_weights = [total_train / (len(CLASSES) * train_counts[i]) for i in range(len(CLASSES))]
    class_weights = torch.tensor(raw_weights, dtype=torch.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    candidates_summary = {}
    best_arch = None
    best_model = None
    best_val_f1 = -1.0
    best_val_loss = 1e9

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
            best_val_f1 = val_m["macro_f1"]
            best_val_loss = val_m["loss"]
            best_arch = arch
            best_model = model

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_loader = DataLoader(CachedImageDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_m = evaluate_model(best_model, test_loader, device)
    clin_m = clinical_metrics(test_m["probs"], test_m["y_true"])

    print(f"\n=== Winner: {best_arch} ===")
    print(f"Held-out 4-class test: acc={test_m['acc']*100:.1f}%, balanced_acc={test_m['balanced_acc']*100:.1f}%, macro_f1={test_m['macro_f1']*100:.1f}%")
    print(f"Held-out 3-class clinical (FMD / LSD / Healthy): acc={clin_m['acc']}%, balanced_acc={clin_m['balanced_acc']}%, macro_f1={clin_m['macro_f1']}%")
    print("Per-class clinical test report:", json.dumps(clin_m["per_class"], indent=2))

    sample_batch = torch.stack([eval_tf(test_items[i][0]) for i in range(min(4, len(test_items)))])
    export_onnx(best_model, ONNX_PATH, sample_batch)

    meta = {
        "available": True,
        "algo": best_arch,
        "image_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "classes": CLASSES,
        "clinical_map": CLINICAL_MAP,
        "dataset": {
            "name": DATASET_META["name"],
            "doi": DATASET_META["doi"],
            "url": DATASET_META["url"],
            "license": DATASET_META["license"],
            "authors": DATASET_META["authors"],
            "total_images": len(samples),
            "class_counts": {CLASSES[k]: v for k, v in sorted(counts.items())},
        },
        "split": {
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
            "seed": args.seed,
        },
        "test_metrics": {
            "four_class_acc": round(test_m["acc"] * 100.0, 1),
            "four_class_balanced_acc": round(test_m["balanced_acc"] * 100.0, 1),
            "four_class_macro_f1": round(test_m["macro_f1"] * 100.0, 1),
            "clinical_acc": clin_m["acc"],
            "clinical_balanced_acc": clin_m["balanced_acc"],
            "clinical_macro_f1": clin_m["macro_f1"],
            "clinical_per_class": clin_m["per_class"],
            "clinical_confusion_matrix": clin_m["confusion_matrix"],
            "clinical_labels": clin_m["labels"],
        },
        "compared": candidates_summary,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model to {ONNX_PATH} and metadata to {META_PATH}")


if __name__ == "__main__":
    main()
