"""Image-based cattle disease screening (FMD, Lumpy Skin Disease, Healthy) + Non-Cattle OOD rejection.

Uses 4-view test-time augmentation (TTA) and temperature-scaled probabilities on a dual-output ONNX model:
- Rejects random / non-cattle images via an explicit NOT_CATTLE class probability
  and L2-normalized embedding cosine similarity against cattle class centroids.
- When cattle are detected and visual confidence is high, returns the specific
  identified condition name.
- When cattle are detected but specific disease confidence is low/mixed, returns
  broad fallback categories (Skin or lumps, Foot).
"""
import io
import json
import os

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

CONF_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.20
# Smooth synthetic images (gradients, flat colours) can fool the network: a plain grey gradient was "identified" as FMD at 84%.
# Real photos always carry fine detail (sensor noise, hair, skin texture). Measured on the 224px greyscale image, mean absolute Laplacian:
# synthetic 0.0-0.8, natural photos >= 3, even a heavily blurred photo 1.4. Below this value the image is rejected before the network runs.
MIN_DETAIL = 1.0
# When "Healthy" leads but FMD+LSD together still score at least this much, the photo is not called healthy (seen with scabbed teats,
# which the model never saw: its training has FMD/LSD lesions and only healthy teats).
MIXED_LESION_SIGNAL = 0.25
NOT_IDENTIFIED_MESSAGE = (
    "Not conclusive. This image model only knows FMD and lumpy skin disease lesions (mouth, feet, skin) and healthy teats, "
    "so it cannot recognise other lesions such as teat scabs, pseudocowpox, herpes mammillitis, injuries or ringworm. "
    "Treat the categories below as pointers only, check the animal for fever and mouth or foot signs, and ask a veterinarian."
)

_sess = None
_meta = None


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


def _combine_with_symptoms(p_fmd, p_lsd, symptom_ids):
    """Bayes-style visual likelihood update over VetGuard's 60-disease symptom model."""
    valid = [i for i in symptom_ids if i in ml.IDX]
    uniq = set(valid)
    if len(uniq) < 2:
        return None
    x = np.zeros((1, len(ml.SYMPTOMS)), int)
    for i in uniq:
        x[0, ml.IDX[i]] = 1
    mdl, bnb, names, _ = ml.ensure()
    w_abs = min(1.0, max(0.0, (len(uniq) - 2) / 4.0))
    lp1 = bnb.feature_log_prob_
    lp0 = np.log(np.clip(1.0 - np.exp(lp1), 1e-12, 1.0))
    lp = bnb.class_log_prior_ + (x @ lp1.T)[0] + w_abs * ((1 - x) @ lp0.T)[0]
    lp -= lp.max()
    p_bnb = np.exp(lp)
    p_bnb /= p_bnb.sum()
    raw_p = p_bnb if (len(uniq) <= 4 or mdl is bnb) else (0.5 * p_bnb + 0.5 * mdl.predict_proba(x)[0])
    p_sym = ml.adjust(raw_p, names)

    mult = np.ones_like(p_sym)
    for idx, name in enumerate(names):
        if name == "Foot-and-mouth disease":
            mult[idx] = 0.5 + 2.5 * min(1.0, max(0.0, p_fmd))
        elif name == "Lumpy skin disease":
            mult[idx] = 0.5 + 2.5 * min(1.0, max(0.0, p_lsd))

    p_comb = p_sym * mult
    total = float(np.sum(p_comb))
    if total > 0:
        p_comb /= total

    order = np.argsort(p_comb)[::-1][:3]
    dflt = ("See a vet", "", "", {})
    info_map = _disease_meta()
    return [
        dict(
            name=names[k],
            prob=round(float(p_comb[k]), 3),
            urgency=info_map.get(names[k], dflt)[0],
            flag=info_map.get(names[k], dflt)[1],
            note=info_map.get(names[k], dflt)[2],
            profile_only=names[k] in set(ml.ensure()[3].get("profile_only", [])),
        )
        for k in order
        if k == order[0] or p_comb[k] >= 0.03
    ]


def _build_fallback_categories(p_fmd, p_lsd):
    """Broad visual triage categories when a specific disease cannot be confirmed."""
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
        "score": round(float(min(1.0, p_fmd + p_lsd)), 3),
        "summary": "Scabs, sores, blisters, cracks or swelling on the teats or udder. Common causes are injury, pseudocowpox, herpes mammillitis and cowpox/buffalopox. FMD and lumpy skin disease can also affect the teats but usually come with mouth, foot or skin signs and fever.",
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
            "message": "No cattle or livestock lesion detected in this image. Upload a clear photo of the animal's muzzle, mouth, hooves, or skin.",
            "raw_probs": raw,
            "model": f"{meta['algo']} (4-view TTA)",
            "dataset_doi": meta["dataset"]["doi"],
        }

    denom = max(1e-6, 1.0 - p_nc)
    p_fmd = float(probs[classes.index("FMD")]) / denom
    p_lsd = float(probs[classes.index("LSD")]) / denom
    p_hfmd = float(probs[classes.index("HEALTHY FMD")]) / denom
    p_hlsd = float(probs[classes.index("HEALTHY LSD")]) / denom
    p_healthy = p_hfmd + p_hlsd

    info_map = _disease_meta()
    fmd_info = info_map["Foot-and-mouth disease"]
    lsd_info = info_map["Lumpy skin disease"]
    healthy_view = "Matched healthy muzzle/hoof/udder reference view" if p_hfmd >= p_hlsd else "Matched healthy skin/coat reference view"

    candidates = [
        dict(
            name="Foot-and-mouth disease",
            prob=round(p_fmd, 3),
            urgency=fmd_info[0],
            flag=fmd_info[1],
            note=fmd_info[2],
            detail="Visual signs consistent with FMD lesions on muzzle, mouth, feet, or teats (teat/udder sores can also occur in Mastitis — check milk and mouth).",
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
            name="Healthy (no FMD/LSD lesions seen)",
            prob=round(p_healthy, 3),
            urgency="Routine",
            flag="",
            note="No characteristic FMD or Lumpy Skin Disease lesions detected in this photo. If the animal shows other signs, run the symptom check or consult a veterinarian.",
            detail=healthy_view,
        ),
    ]
    candidates.sort(key=lambda item: item["prob"], reverse=True)

    top1, top2 = candidates[0], candidates[1]
    margin = round(top1["prob"] - top2["prob"], 3)
    identified = bool(top1["prob"] >= CONF_THRESHOLD and margin >= MARGIN_THRESHOLD)
    lesion_signal = p_fmd + p_lsd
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
        "fallback_categories": [] if identified else _build_fallback_categories(p_fmd, p_lsd),
        "mixed_signal": mixed,
        "message": None if identified else NOT_IDENTIFIED_MESSAGE,
        "raw_probs": raw,
        "model": f"{meta['algo']} (4-view TTA)",
        "dataset_doi": meta["dataset"]["doi"],
    }
    if symptoms:
        combined = _combine_with_symptoms(p_fmd, p_lsd, symptoms)
        if combined is not None:
            out["combined"] = combined
    return out
