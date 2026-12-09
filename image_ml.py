"""Image-based cattle disease screening (FMD, Lumpy Skin Disease, Mastitis / Udder & Teat Disease, Healthy) + Non-Cattle OOD rejection.

Uses 4-view test-time augmentation (TTA) and temperature-scaled probabilities on a dual-output ONNX model:
- Rejects random / non-cattle images via an explicit NOT_CATTLE class probability
  and L2-normalized embedding cosine similarity against cattle class centroids.
- When cattle are detected and visual confidence is high, returns the specific
  identified condition name.
- When cattle are detected but specific disease confidence is low/mixed, returns
  broad fallback categories (Skin or lumps, Foot, Udder or teat).
"""
import io
import json
import os
import threading

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import ml

try:
    import onnxruntime as ort
except ImportError:
    ort = None

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "image_model.onnx")
META_PATH = os.path.join(ROOT, "image_model_meta.json")

Image.MAX_IMAGE_PIXELS = 40_000_000

CONF_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.20
# Smooth synthetic images (gradients, flat colours) can fool the network: a plain grey gradient was "identified" as FMD at 84%.
# Real photos always carry fine detail (sensor noise, hair, skin texture). Measured on the 224px greyscale image, mean absolute Laplacian:
# synthetic 0.0-0.8, natural photos >= 3, even a heavily blurred photo 1.4. Below this value the image is rejected before the network runs.
MIN_DETAIL = 1.0
# When "Healthy" leads but disease probabilities together still score at least this much, the photo is not called healthy.
MIXED_LESION_SIGNAL = 0.25
NOT_IDENTIFIED_MESSAGE = (
    "Not conclusive. Visual confidence is low or split across Foot-and-mouth disease, Lumpy skin disease, "
    "Mastitis / udder or teat disease, and Healthy controls. Treat the categories below as pointers only, "
    "check the animal for fever, milk clots, and mouth/foot/skin signs, and ask a veterinarian."
)

_sess = None
_meta = None
_lock = threading.Lock()


def _load_meta():
    global _meta
    if _meta is None:
        if not os.path.exists(META_PATH):
            return None
        with open(META_PATH, encoding="utf-8") as f:
            _meta = json.load(f)
    return _meta


def info():
    meta = _load_meta()
    if not meta or not os.path.exists(MODEL_PATH) or ort is None:
        return {
            "available": False,
            "reason": "onnxruntime not installed" if ort is None else "image model not trained yet",
        }
    return {
        "available": True,
        "algo": meta["algo"],
        "temperature": meta.get("temperature", 1.0),
        "tta_views": 4,
        "conf_threshold": CONF_THRESHOLD,
        "margin_threshold": MARGIN_THRESHOLD,
        "ood_sim_threshold": meta.get("ood_sim_threshold"),
        "classes": meta["classes"],
        "dataset": meta["dataset"],
        "split": meta["split"],
        "test_metrics": meta["test_metrics"],
        "compared": meta["compared"],
    }


def _ensure():
    global _sess
    if ort is None:
        raise RuntimeError("onnxruntime is required for image prediction")
    meta = _load_meta()
    if not meta or not os.path.exists(MODEL_PATH):
        raise RuntimeError("Image model not found. Run train_image_model.py first.")
    if _sess is None:
        with _lock:   # gunicorn runs several threads: create the session once
            if _sess is None:
                _sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _sess, meta


def _resize_short(im, target_short):
    w, h = im.size
    if w <= h:
        new_w = target_short
        new_h = max(target_short, int(round(h * (target_short / w))))
    else:
        new_h = target_short
        new_w = max(target_short, int(round(w * (target_short / h))))
    return im.resize((new_w, new_h), Image.Resampling.BILINEAR)


def _to_tensor(im, mean_arr, std_arr):
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return (arr - mean_arr) / std_arr


def _decode(raw_bytes):
    """Decode safely to an RGB PIL image."""
    if not raw_bytes:
        raise ValueError("Empty image file")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.size[0] * im.size[1] > Image.MAX_IMAGE_PIXELS:   # Pillow only warns up to 2x the limit, so refuse here
                raise ValueError("Image is too large for analysis")
            im = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unsupported or unreadable image file") from exc
    w, h = im.size
    if w < 16 or h < 16:
        raise ValueError("Image is too small for analysis")
    return im


def detail_score(im):
    """Mean absolute Laplacian of the 224x224 greyscale image: ~0 for gradients and flat colours, >= 3 for normal photos."""
    g = np.asarray(im.convert("L").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.mean())


# Colour is a main cue for this model (red, inflamed skin). A colourless photo was answered "Healthy LSD 64%" for the red, swollen
# mastitis udder used to test it, and only just failed the cattle-similarity check (0.747 against a 0.7485 threshold). Measured on the
# 224px image, mean channel spread: colour photos 20-30+, a 95% desaturated photo 1.6, a greyscale photo 0.0.
MIN_CHROMA = 2.0
GRAYSCALE_MESSAGE = ("This photo has almost no colour (black-and-white or night-camera image). Redness and swelling are the main visual signs, so the "
                     "result would be unreliable. Upload a colour photo taken in daylight.")


def chroma_score(im):
    a = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    return float((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean() / 2)


def preprocess_tta(raw_bytes, size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), im=None):
    """Build 4 TTA crops (256-scale + 236-scale, each with horizontal mirror) from raw bytes (or an already decoded image)."""
    if im is None:
        im = _decode(raw_bytes)

    mean_arr = np.array(mean, dtype=np.float32)[:, None, None]
    std_arr = np.array(std, dtype=np.float32)[:, None, None]

    views = []
    for short_side in (256, 236):
        scaled = _resize_short(im, short_side)
        sw, sh = scaled.size
        left = (sw - size) // 2
        top = (sh - size) // 2
        crop = scaled.crop((left, top, left + size, top + size))
        views.append(_to_tensor(crop, mean_arr, std_arr))
        views.append(_to_tensor(ImageOps.mirror(crop), mean_arr, std_arr))
    return np.stack(views, axis=0)


def _softmax_batch(logits, temp=1.0):
    x = logits / max(0.1, float(temp))
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _disease_meta():
    return {**ml.D, **getattr(ml, "EXTRA", {})}


def _combine_with_symptoms(p_fmd, p_lsd, symptom_ids, p_udder=0.0):
    """Photo evidence updates the symptom model's probabilities. Scoring itself is ml.score (one path, no copy of it here)."""
    valid = [i for i in symptom_ids if i in ml.IDX]
    if len(set(valid)) < 2:
        return None
    p_sym, names = ml.score(valid)
    boost = {"Foot-and-mouth disease": p_fmd, "Lumpy skin disease": p_lsd, "Mastitis": p_udder}
    mult = np.array([0.5 + 2.5 * min(1.0, max(0.0, boost[n])) if n in boost else 1.0 for n in names])
    p_comb = p_sym * mult
    total = float(p_comb.sum())
    if total > 0:
        p_comb = p_comb / total
    return ml.describe(p_comb, names)


def _build_fallback_categories(p_fmd, p_lsd, p_udder=None):
    """Broad visual triage categories when a specific disease cannot be confirmed."""
    udder_score = float(min(1.0, p_fmd + p_lsd)) if p_udder is None else float(p_udder)
    cats = [
        {
            "id": "skin",
            "name": "Skin or lumps",
            "score": round(float(p_lsd), 3),
            "summary": "Firm lumps, skin nodules or swellings, crusts, circular patches, hair loss or itching.",
            "diseases": [
                "Lumpy skin disease",
                "Bovine papillomatosis (warts)",
                "Actinomycosis (lumpy jaw)",
                "Bovine leucosis",
                "Ringworm",
                "Dermatophilosis (rain scald)",
                "Mange or skin infestation",
            ],
            "symptoms": ["skin_nodules", "swollen_lymph", "tumours", "warts", "hair_loss", "itching", "ring_lesions"],
        },
        {
            "id": "foot",
            "name": "Foot",
            "score": round(float(p_fmd), 3),
            "summary": "Hoof, interdigital, lower limb, or muzzle/oral sores and lameness.",
            "diseases": [
                "Foot-and-mouth disease",
                "Foot rot or foot infection",
                "Vesicular stomatitis",
            ],
            "symptoms": ["foot_swelling", "hoof_lesions", "lameness", "mouth_blisters"],
        },
    ]
    cats.append({
        "id": "udder",
        "name": "Udder or teat",
        "score": round(udder_score, 3),
        "summary": "Redness, swelling, heat, scabs, sores, hyperkeratosis or cracks on the udder or teats (mastitis, teat-end lesions, pseudocowpox, herpes mammillitis, or injury).",
        "diseases": ["Mastitis", "Foot-and-mouth disease", "Lumpy skin disease"],
        "symptoms": ["udder_swelling", "abnormal_milk", "milk_drop", "mouth_blisters", "skin_nodules"],
    })
    cats.sort(key=lambda c: c["score"], reverse=True)
    return cats


def predict_image(raw_bytes, symptoms=None):
    sess, meta = _ensure()
    im = _decode(raw_bytes)
    detail = detail_score(im)
    if detail < MIN_DETAIL:
        return {
            "is_cattle": False,
            "identified": False,
            "identified_name": None,
            "confidence": 0.0,
            "margin": 0.0,
            "cattle_similarity": 0.0,
            "detail_score": round(detail, 2),
            "results": [],
            "fallback_categories": [],
            "message": "This image has almost no visible detail (flat colour or smooth gradient), so it cannot be a photo of an animal. Upload a clear photo of the animal's muzzle, mouth, hooves, or skin.",
            "raw_probs": {},
            "model": f"{meta['algo']} (4-view TTA)",
            "dataset_doi": meta["dataset"]["doi"],
        }
    if chroma_score(im) < MIN_CHROMA:
        return {
            "is_cattle": False,
            "reason": "grayscale",
            "identified": False,
            "identified_name": None,
            "confidence": 0.0,
            "margin": 0.0,
            "cattle_similarity": 0.0,
            "results": [],
            "fallback_categories": [],
            "message": GRAYSCALE_MESSAGE,
            "raw_probs": {},
            "model": f"{meta['algo']} (4-view TTA)",
            "dataset_doi": meta["dataset"]["doi"],
        }
    inp = preprocess_tta(
        raw_bytes,
        im=im,
        size=meta.get("image_size", 224),
        mean=meta.get("mean", [0.485, 0.456, 0.406]),
        std=meta.get("std", [0.229, 0.224, 0.225]),
    )
    logits, emb = sess.run(["logits", "embedding"], {"image": inp})
    temp = float(meta.get("temperature", 1.0))
    probs = _softmax_batch(logits, temp=temp).mean(axis=0)
    emb_mean = emb.mean(axis=0)
    emb_mean = emb_mean / (np.linalg.norm(emb_mean) + 1e-8)

    classes = meta["classes"]
    raw = {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)}

    p_nc = float(probs[classes.index("NOT_CATTLE")]) if "NOT_CATTLE" in classes else 0.0
    nc_thresh = float(meta.get("not_cattle_prob_threshold", 0.25))
    sim_thresh = float(meta.get("ood_sim_threshold", 0.35))
    centroids = meta.get("centroids", {})
    cattle_classes = meta.get("cattle_classes", ["FMD", "HEALTHY FMD", "HEALTHY LSD", "LSD"])
    if centroids:
        cmat = np.stack([np.array(centroids[c], dtype=np.float32) for c in cattle_classes], axis=0)
        max_sim = float((cmat @ emb_mean).max())
    else:
        max_sim = 1.0

    is_cattle = bool(p_nc < nc_thresh and max_sim >= sim_thresh)

    if not is_cattle:
        return {
            "is_cattle": False,
            "identified": False,
            "identified_name": None,
            "confidence": round(p_nc, 3),
            "margin": 0.0,
            "cattle_similarity": round(max_sim, 3),
            "results": [],
            "fallback_categories": [],
            "message": "No cattle or livestock lesion detected in this image. Upload a clear photo of the animal's muzzle, mouth, hooves, skin, udder, or teats.",
            "raw_probs": raw,
            "model": f"{meta['algo']} (4-view TTA)",
            "dataset_doi": meta["dataset"]["doi"],
        }

    denom = max(1e-6, 1.0 - p_nc)
    p_fmd = float(probs[classes.index("FMD")]) / denom
    p_lsd = float(probs[classes.index("LSD")]) / denom
    p_udder = float(probs[classes.index("UDDER_TEAT")]) / denom if "UDDER_TEAT" in classes else 0.0
    p_hfmd = float(probs[classes.index("HEALTHY FMD")]) / denom if "HEALTHY FMD" in classes else 0.0
    p_hlsd = float(probs[classes.index("HEALTHY LSD")]) / denom if "HEALTHY LSD" in classes else 0.0
    p_hudder = float(probs[classes.index("HEALTHY UDDER")]) / denom if "HEALTHY UDDER" in classes else 0.0
    p_healthy = p_hfmd + p_hlsd + p_hudder

    info_map = _disease_meta()
    fmd_info = info_map["Foot-and-mouth disease"]
    lsd_info = info_map["Lumpy skin disease"]
    mastitis_info = info_map["Mastitis"]
    if p_hudder >= p_hfmd and p_hudder >= p_hlsd:
        healthy_view = "Matched healthy udder/teat reference view"
    elif p_hfmd >= p_hlsd:
        healthy_view = "Matched healthy muzzle/hoof reference view"
    else:
        healthy_view = "Matched healthy skin/coat reference view"

    candidates = [
        dict(
            name="Foot-and-mouth disease",
            prob=round(p_fmd, 3),
            urgency=fmd_info[0],
            flag=fmd_info[1],
            note=fmd_info[2],
            detail="Visual signs consistent with FMD lesions on muzzle, mouth, feet, or teats.",
        ),
        dict(
            name="Lumpy skin disease",
            prob=round(p_lsd, 3),
            urgency=lsd_info[0],
            flag=lsd_info[1],
            note=lsd_info[2],
            detail="Visual signs consistent with nodular skin lesions of LSD.",
        ),
        dict(
            name="Mastitis (udder or teat disease)",
            prob=round(p_udder, 3),
            urgency=mastitis_info[0],
            flag=mastitis_info[1],
            note="Inflamed udder or teat lesion (mastitis, teat-end hyperkeratosis, scabs, or injury). Check the milk for clots, milk affected cows last, and consult a veterinarian. Any antibiotic course must be logged for withdrawal.",
            detail="Visual signs consistent with udder inflammation (mastitis) or teat lesions.",
        ),
        dict(
            name="Healthy (no disease lesions seen)",
            prob=round(p_healthy, 3),
            urgency="Routine",
            flag="",
            note="No characteristic FMD, Lumpy Skin Disease, or udder/teat lesions detected in this photo. If the animal shows other signs, run the symptom check or consult a veterinarian.",
            detail=healthy_view,
        ),
    ]
    candidates.sort(key=lambda item: item["prob"], reverse=True)

    top1, top2 = candidates[0], candidates[1]
    margin = round(top1["prob"] - top2["prob"], 3)
    identified = bool(top1["prob"] >= CONF_THRESHOLD and margin >= MARGIN_THRESHOLD)
    lesion_signal = p_fmd + p_lsd + p_udder
    mixed = top1["name"].startswith("Healthy") and lesion_signal >= MIXED_LESION_SIGNAL
    if mixed:
        identified = False   # a "Healthy" headline over a visible lesion signal would reassure wrongly

    out = {
        "is_cattle": True,
        "identified": identified,
        "identified_name": top1["name"] if identified else None,
        "confidence": top1["prob"],
        "margin": margin,
        "cattle_similarity": round(max_sim, 3),
        "results": candidates,
        "fallback_categories": [] if identified else _build_fallback_categories(p_fmd, p_lsd, p_udder=p_udder),
        "mixed_signal": mixed,
        "message": None if identified else NOT_IDENTIFIED_MESSAGE,
        "raw_probs": raw,
        "model": f"{meta['algo']} (4-view TTA)",
        "dataset_doi": meta["dataset"]["doi"],
    }
    if symptoms:
        combined = _combine_with_symptoms(p_fmd, p_lsd, symptoms, p_udder=p_udder)
        if combined is not None:
            out["combined"] = combined
    return out
