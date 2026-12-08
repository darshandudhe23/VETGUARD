"""Symptom profiles grounded in a cited source (data/guide_evidence.csv).

Source: Queensland DPI, "The Northern Australia Cattle disease guide for producers" (2025), adapted from
Animal Health Australia's Cattle Diseases Farmers' Guide. The guide lists clinical signs but gives no
frequencies, so a sign it lists keeps the probability already in ml.py, or DEFAULT_P if ml.py had none.
Signs that ml.py had but the guide does not list are dropped for guide-covered diseases (see GUIDE_AUDIT.md).
"""
import csv, os
EVID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guide_evidence.csv")
DEFAULT_P = 0.6
# Signs the guide does not list but that are established for a notifiable disease. Dropping them made fever count as evidence AGAINST
# foot-and-mouth disease (fever + mouth blisters ranked it below Vesicular stomatitis). They keep ml.py's author probability and are marked
# "author signs" in the provenance. A veterinarian should review this list.
AUTHOR_KEEP = {
    "Foot-and-mouth disease": ("fever", "off_feed", "milk_drop"),
    "Bloat": ("off_feed", "depression"),
    "Bovine ephemeral fever (three-day sickness)": ("stiff_muscles", "lameness", "milk_drop"),
    # The guide omits these, so they were learned at ~0.01 and ticking them counted as evidence AGAINST the disease
    # (cough + nasal discharge + fever + off feed did not return Pneumonia in the top 3). Defining signs of the disease, so kept.
    "Pneumonia or respiratory infection": ("fever", "off_feed"),
    "Infectious bovine rhinotracheitis (IBR)": ("fever", "off_feed"),
    "Black quarter": ("muscle_swelling",),
    "Mange or skin infestation": ("itching",),
    "Milk fever (low calcium)": ("off_feed",),
}

def load():
    ev = {}
    if os.path.exists(EVID):
        for r in csv.DictReader(open(EVID, encoding="utf-8")):
            ev.setdefault(r["disease"], {})[r["symptom_id"]] = (r["evidence"], r["printed_page"])
    return ev

IDEAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ideal_profiles.csv")

def merge_ideal(prof, rows):
    """rows: [(disease, symptom, prevalence)] estimated from real lab-confirmed cases. Adds those signs (union with the
    guide's) and uses the observed prevalence as their probability."""
    for d, s, p in rows:
        if d in prof: prof[d][s] = p
    return prof

def load_ideal():
    if not os.path.exists(IDEAL): return []
    return [(r["disease"], r["symptom_id"], float(r["prevalence_in_cases"])) for r in csv.DictReader(open(IDEAL, encoding="utf-8"))]

def grounded(D):
    """Return ({disease: {symptom: prob}}, {disease: 'guide p.N' or 'author'})."""
    ev, prof, prov = load(), {}, {}
    for nm, (_u, _f, _n, p) in D.items():
        if nm in ev:
            prof[nm] = {s: p.get(s, DEFAULT_P) for s in ev[nm]}
            prov[nm] = "guide p.%s" % next(iter(ev[nm].values()))[1]
            keep = [s for s in AUTHOR_KEEP.get(nm, ()) if s in p]
            for s in keep: prof[nm][s] = p[s]
            if keep: prov[nm] += " + author signs (%s)" % ", ".join(keep)
        else:
            prof[nm], prov[nm] = dict(p), "author"
    real = load_ideal(); merge_ideal(prof, real)
    for d in {r[0] for r in real}: prov[d] += " + IDEAL real cases"
    return prof, prov
