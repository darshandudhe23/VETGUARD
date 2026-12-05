"""Symptom-based disease prediction for cattle and buffalo (Bernoulli Naive Bayes)."""
import os, numpy as np, joblib
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict, StratifiedKFold, StratifiedGroupKFold
MODE = os.environ.get("VETGUARD_DATA", "extended")   # extended (default: IDEAL real + Kaggle + symptom-table diseases) | combined (the previous 8-disease model, kept unchanged) | ideal (the original 3 real diseases) | kaggle | synthetic
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib" if MODE == "combined" else "model_%s.joblib" % MODE)
_ALL = [("fever","Fever or hot body"),("off_feed","Not eating or ruminating"),("milk_drop","Sudden drop in milk"),("abnormal_milk","Clots, watery or bloody milk"),("udder_swelling","Hot, swollen or hard udder"),("mouth_blisters","Blisters or sores in mouth or on feet"),("drooling","Drooling or frothy saliva"),("lameness","Lameness or reluctance to walk"),("skin_nodules","Firm lumps or nodules on skin"),("swollen_lymph","Swollen lymph glands"),("nasal_discharge","Nasal discharge"),("cough","Coughing"),("breathing_difficulty","Fast or difficult breathing"),("throat_swelling","Swelling of throat or neck"),("muscle_swelling","Painful swelling in a limb or hip muscle"),("recumbent","Unable to stand"),("recent_calving","Calved in the last 2 weeks"),("bloated_abdomen","Swollen left side of abdomen"),("red_urine","Red or brown urine"),("pale_membranes","Pale or yellow gums and eyes"),("diarrhoea","Diarrhoea"),("dehydration","Sunken eyes, dry nose"),("weakness","Weakness or staggering"),("itching","Itching or rubbing"),("hair_loss","Hair loss, scabs or crusts"),("abortion","Aborted calf"),("foul_discharge","Foul-smelling vaginal discharge"),("sweet_breath","Sweet acetone smell on breath"),("weight_loss","Weight loss"),("sudden_death","Found dead suddenly"),("bleeding_orifices","Blood from nose, mouth or anus"),("tick_infestation","Many ticks on body"),("depression","Dull, depressed"),("eye_discharge","Watery or pus-like eye discharge"),("cloudy_eye","Cloudy or white eye surface"),("jaw_swelling","Swelling under the jaw"),("nervous_signs","Aggression, head pressing, circling or paralysis"),("stiff_muscles","Stiff muscles or rigid legs"),("foot_swelling","Swollen, foul-smelling foot or hoof"),("prolapse","Tissue protruding from the vagina"),("straining","Straining repeatedly"),("ring_lesions","Circular scaly patches on skin"),("hoof_lesions","Blisters or sores on the hooves"),("limb_swelling","Swelling of a limb or extremities"),("crepitus","Crackling sound or gas felt under the skin"),("chills","Chills or shivering"),("sweating","Sweating"),("chest_discomfort","Chest discomfort or painful breathing"),("joint_swelling","Swollen joints"),("abdominal_pain","Belly pain, kicking at the belly"),("bloody_diarrhoea","Bloody diarrhoea"),("warts","Warts or skin growths"),("tumours","Tumours or large growths"),("difficulty_swallowing","Difficulty chewing or swallowing"),("tongue_swelling","Swollen or hard tongue"),("face_swelling","Swelling of the face or lips"),("infertility","Repeat breeding or not conceiving"),("urination_difficulty","Straining or unable to urinate")]
SYMPTOMS = _ALL if MODE == "extended" else _ALL[:48]   # the 10 symptoms added for the symptom-table diseases belong to extended only: spare zero columns would shift the older models slightly
IDX = {s: i for i, (s, _) in enumerate(SYMPTOMS)}
# disease: (urgency, flag, note, {symptom: probability of being present}). Expert-style profiles: have a veterinarian review them.
D = {
"Mastitis": ("See a vet soon", "", "Inflamed udder. Check the milk for clots. Any antibiotic course must be logged for withdrawal.", {"udder_swelling":.9,"abnormal_milk":.9,"milk_drop":.8,"fever":.5,"off_feed":.3}),
"Foot-and-mouth disease": ("Emergency", "Report to the veterinary officer", "Highly contagious. Isolate the animal and keep people and vehicles away.", {"fever":.9,"mouth_blisters":.9,"drooling":.85,"lameness":.7,"off_feed":.8,"milk_drop":.8}),
"Lumpy skin disease": ("See a vet today", "Report to the veterinary officer", "Skin nodules with fever. Isolate the animal and control biting flies.", {"skin_nodules":.95,"fever":.8,"swollen_lymph":.7,"nasal_discharge":.5,"milk_drop":.6,"off_feed":.5}),
"Haemorrhagic septicaemia": ("Emergency", "", "Can kill within hours, especially in buffalo. Call a vet immediately.", {"fever":.9,"throat_swelling":.8,"breathing_difficulty":.7,"depression":.7,"drooling":.4,"recumbent":.4,"sudden_death":.2}),
"Black quarter": ("Emergency", "", "Rapidly fatal, mostly in young cattle. Call a vet immediately.", {"fever":.8,"muscle_swelling":.9,"lameness":.7,"depression":.6,"recumbent":.4}),
"Milk fever (low calcium)": ("Emergency", "", "Occurs around calving. Needs urgent veterinary treatment.", {"recent_calving":.9,"recumbent":.9,"weakness":.7,"off_feed":.7,"fever":.05}),
"Bloat": ("Emergency", "", "Gas build-up in the rumen. Keep the animal standing and call a vet now.", {"bloated_abdomen":.95,"breathing_difficulty":.5,"off_feed":.7,"depression":.4}),
"Theileriosis": ("See a vet today", "", "Tick-borne blood parasite. Confirm with a blood smear.", {"fever":.9,"swollen_lymph":.9,"pale_membranes":.6,"off_feed":.7,"milk_drop":.6,"tick_infestation":.6}),
"Babesiosis (tick fever)": ("See a vet today", "", "Tick-borne. Red urine and pale gums are warning signs.", {"fever":.8,"red_urine":.9,"pale_membranes":.8,"weakness":.6,"off_feed":.6,"tick_infestation":.7}),
"Ketosis": ("See a vet soon", "", "Energy shortage in early lactation. Review feeding with your vet.", {"recent_calving":.7,"off_feed":.8,"milk_drop":.8,"weight_loss":.5,"sweet_breath":.7,"fever":.05}),
"Pneumonia or respiratory infection": ("See a vet today", "", "Keep the animal warm, dry and away from the herd.", {"cough":.9,"nasal_discharge":.8,"breathing_difficulty":.8,"fever":.7,"off_feed":.6,"depression":.5}),
"Diarrhoea or enteritis": ("See a vet soon", "", "Watch for dehydration and give fluids as advised by a vet, especially in calves.", {"diarrhoea":.95,"dehydration":.7,"weakness":.6,"off_feed":.6,"fever":.3}),
"Mange or skin infestation": ("See a vet soon", "", "Isolate and avoid sharing grooming tools.", {"itching":.9,"hair_loss":.8,"weight_loss":.2}),
"Brucellosis": ("See a vet today", "Can infect humans (zoonotic)", "Late-term abortion. Wear gloves, do not use raw milk, and test the herd.", {"abortion":.9,"foul_discharge":.3,"fever":.2,"milk_drop":.3}),
"Metritis (uterine infection)": ("See a vet today", "", "Occurs after calving. Antibiotic use must be logged for withdrawal.", {"recent_calving":.8,"foul_discharge":.9,"fever":.5,"off_feed":.5,"milk_drop":.5}),
"Anthrax": ("Emergency", "Report to the veterinary officer; can infect humans", "Do not open a carcass. Call the veterinary officer immediately.", {"sudden_death":.9,"bleeding_orifices":.6,"fever":.5}),
"Bovine ephemeral fever (three-day sickness)": ("See a vet today", "", "Sudden fever and stiffness, usually settling in a few days. Keep the animal comfortable and give water.", {"fever":.9,"stiff_muscles":.6,"lameness":.7,"recumbent":.5,"nasal_discharge":.5,"drooling":.4,"off_feed":.8,"milk_drop":.8,"eye_discharge":.4}),
"Tuberculosis": ("See a vet soon", "Can infect humans (zoonotic)", "Chronic disease. Do not use raw milk and ask your vet about tuberculin testing.", {"weight_loss":.8,"cough":.6,"swollen_lymph":.5,"milk_drop":.5,"fever":.3,"breathing_difficulty":.3,"off_feed":.3}),
"Johne's disease (paratuberculosis)": ("See a vet soon", "", "Chronic wasting with diarrhoea despite a normal appetite. Needs laboratory testing.", {"diarrhoea":.85,"weight_loss":.9,"milk_drop":.6,"jaw_swelling":.4,"weakness":.3,"off_feed":.15}),
"Infectious bovine rhinotracheitis (IBR)": ("See a vet today", "", "Respiratory and eye disease that spreads between animals. Isolate sick animals.", {"fever":.85,"nasal_discharge":.9,"cough":.6,"eye_discharge":.7,"breathing_difficulty":.4,"milk_drop":.6,"off_feed":.6,"abortion":.15}),
"Bovine viral diarrhoea": ("See a vet today", "", "Virus with mouth sores and diarrhoea. Isolate the animal and ask about testing.", {"fever":.7,"diarrhoea":.7,"nasal_discharge":.4,"mouth_blisters":.4,"drooling":.3,"off_feed":.7,"milk_drop":.5,"abortion":.2,"dehydration":.4,"depression":.4}),
"Anaplasmosis": ("See a vet today", "", "Tick-borne anaemia without red urine. Confirm with a blood smear and control ticks.", {"fever":.8,"pale_membranes":.9,"weakness":.7,"weight_loss":.4,"off_feed":.6,"tick_infestation":.6,"milk_drop":.6,"red_urine":.05}),
"Trypanosomosis (surra)": ("See a vet today", "", "Spread by biting flies. Confirm with a blood smear.", {"fever":.7,"weight_loss":.6,"pale_membranes":.7,"weakness":.6,"milk_drop":.5,"swollen_lymph":.5,"abortion":.15}),
"Fascioliasis (liver fluke)": ("See a vet soon", "", "Parasite from wet pastures. Deworming drugs also have withdrawal periods, so log them.", {"weight_loss":.7,"diarrhoea":.5,"jaw_swelling":.6,"pale_membranes":.5,"weakness":.5,"milk_drop":.5,"off_feed":.4}),
"Ringworm": ("See a vet soon", "Can infect humans (zoonotic)", "Fungal skin disease. Wear gloves and disinfect brushes and sheds.", {"ring_lesions":.95,"hair_loss":.6,"itching":.3}),
"Pink eye (infectious keratoconjunctivitis)": ("See a vet soon", "", "Keep the animal out of strong sun and flies, and treat early to protect the eye.", {"eye_discharge":.95,"cloudy_eye":.8,"fever":.2,"milk_drop":.2}),
"Rabies": ("Emergency", "Can infect humans; report to the veterinary officer", "Do not touch saliva or handle the animal bare-handed. Isolate it and call the veterinary officer now.", {"nervous_signs":.95,"drooling":.8,"sudden_death":.2,"depression":.3,"off_feed":.5,"recumbent":.4,"weakness":.4}),
"Tetanus": ("Emergency", "", "Stiff muscles after a wound. Keep the animal quiet and call a vet immediately.", {"stiff_muscles":.95,"recumbent":.5,"bloated_abdomen":.3,"drooling":.3,"breathing_difficulty":.3}),
"Rumen acidosis (grain overload)": ("See a vet today", "", "Follows a sudden grain or feed change. Withhold grain and call a vet.", {"diarrhoea":.7,"off_feed":.9,"bloated_abdomen":.4,"dehydration":.5,"depression":.6,"weakness":.5,"lameness":.3,"milk_drop":.8}),
"Foot rot or foot infection": ("See a vet soon", "", "Clean the hoof and keep the animal on dry ground until a vet sees it.", {"lameness":.95,"foot_swelling":.9,"fever":.4,"milk_drop":.4,"off_feed":.4}),
"Vaginal or uterine prolapse": ("Emergency", "", "Keep the tissue clean and moist and call a vet immediately.", {"prolapse":.95,"straining":.6,"recent_calving":.5,"weakness":.3}),
"Grass tetany (low magnesium)": ("Emergency", "", "Sudden nervous signs, often on lush pasture. Needs urgent veterinary treatment.", {"nervous_signs":.8,"recumbent":.5,"sudden_death":.3,"off_feed":.4,"milk_drop":.5}),
}
EXTRA = {  # notes for the real-data diseases. Sources: DAHD/FAO Standard Veterinary Treatment Guidelines (SVTG) 2024. No doses: drug and dose are for a registered vet.
"Theileriosis": (D["Theileriosis"][0], D["Theileriosis"][1], "Tick-borne blood parasite. Typical signs: fever, swollen lymph nodes, nasal discharge, laboured breathing, poor appetite (SVTG p.156). Confirm with a blood smear.", {}),
"Gastrointestinal worm infection": ("See a vet soon", "", "Typical signs: anaemia (pale gums and eyelids), diarrhoea, weight loss (SVTG p.161). Confirm with a faecal egg count. Deworming drugs have withdrawal periods, so log them.", {}),
"Coccidiosis": ("See a vet soon", "", "Intestinal parasite of young stock. The Indian treatment guidelines have no cattle entry for it. Confirm with a faecal oocyst count and ask a vet.", {}),
# Diseases added from data/vet_symptom_table.csv. The table lists signs only, so these notes are general safety advice with no drugs or doses. Have a veterinarian review them.
"Leptospirosis": ("See a vet today", "Can infect humans (zoonotic)", "Bacterial disease spread in urine and aborted material. Wear gloves, avoid contact with urine and afterbirths, and ask a vet to confirm. Antibiotic courses must be logged for withdrawal.", {}),
"Bovine spongiform encephalopathy (BSE)": ("Emergency", "Report to the veterinary officer", "Slow, fatal nervous disease. Rabies, listeriosis and grass tetany look similar, so a vet must examine the animal. Isolate it, keep it out of the food chain, and report suspected cases.", {}),
"Bovine papillomatosis (warts)": ("See a vet soon", "", "Viral warts that spread by contact and shared equipment. They usually clear on their own. Ask a vet if they are on the teats, eyes or mouth.", {}),
"Salmonellosis": ("See a vet today", "Can infect humans (zoonotic)", "Bacterial diarrhoea with fever. Isolate the animal, offer clean water, wash hands well and do not use raw milk. Antibiotic courses must be logged for withdrawal.", {}),
"Actinomycosis (lumpy jaw)": ("See a vet soon", "", "Chronic bone infection that makes the jaw swell hard and chewing painful. Treatment is long and works best when started early.", {}),
"Actinobacillosis (wooden tongue)": ("See a vet soon", "", "Hard, swollen tongue with drooling and difficulty eating. Needs a vet, and the animal may need help to feed.", {}),
"Bluetongue": ("See a vet today", "Report to the veterinary officer", "Insect-borne virus with fever, face swelling and mouth sores. Control biting midges, give shade and soft feed, and report suspected cases.", {}),
"Clostridial enterotoxaemia": ("Emergency", "", "Toxin-producing gut bacteria, often after a rich feed. Can kill within hours. Call a vet now and ask about herd vaccination.", {}),
"Malignant catarrhal fever": ("See a vet today", "", "Severe, usually fatal virus with fever, nose and eye discharge and mouth sores. Linked to contact with sheep. Isolate the animal and call a vet.", {}),
"Dermatophilosis (rain scald)": ("See a vet soon", "", "Bacterial skin infection with crusts, common in wet weather. Keep the animal dry and ask a vet before treating.", {}),
"Bovine leucosis": ("See a vet soon", "", "Virus linked to enlarged lymph nodes and tumours. It has no cure. Confirm with a blood test and ask a vet about herd control.", {}),
"Calf scours (E. coli, rotavirus)": ("See a vet today", "", "Calf diarrhoea can cause fatal dehydration within a day or two. Keep the calf warm, keep it drinking and give fluids as advised by a vet. Wash hands afterwards.", {}),
"Q fever": ("See a vet soon", "Can infect humans (zoonotic)", "Spread through birth fluids and afterbirths. Wear gloves, handle aborted material with care and do not use raw milk. Confirm with a laboratory test.", {}),
"Trichomoniasis": ("See a vet soon", "", "Venereal disease that causes repeat breeding and early abortion. Confirm with a laboratory test and ask a vet about bull testing and artificial insemination.", {}),
"Vesicular stomatitis": ("Emergency", "Report to the veterinary officer", "Looks like foot-and-mouth disease (blisters in the mouth and on the teats). Treat it as suspected FMD: isolate the animal and report until a vet rules it out.", {}),
"Heartwater": ("Emergency", "", "Tick-borne disease with fever and nervous signs, fatal if untreated. It occurs mainly in Africa and the Caribbean. Call a vet now and control ticks.", {}),
"Haemorrhagic enteritis": ("See a vet today", "", "Bloody diarrhoea with belly pain and fever. Causes include parasites, bacteria and toxins. Keep the animal drinking and call a vet.", {}),
"Atypical interstitial pneumonia": ("Emergency", "", "Sudden severe breathing trouble, often days after cattle move onto lush pasture. Keep the animal calm and call a vet now.", {}),
"Listeriosis": ("See a vet today", "Can infect humans (zoonotic)", "Nervous disease linked to spoiled silage, with circling, drooling and abortion. Nervous signs can also be rabies, so avoid touching saliva, wear gloves and do not use raw milk.", {}),
"Botulism": ("Emergency", "", "Paralysis from a toxin in spoiled feed or carcass material. Often fatal. Stop the suspect feed and call a vet now.", {}),
"Calf diphtheria": ("See a vet today", "", "Throat infection of young calves with fever and trouble swallowing. Isolate the calf, clean feeding equipment and call a vet. Antibiotic courses must be logged for withdrawal.", {}),
"Urolithiasis": ("Emergency", "", "Urinary stones can block the urine flow, mostly in male animals, and the bladder can burst. Call a vet now.", {}),
"Neosporosis": ("See a vet soon", "", "Parasite that causes abortion, sometimes repeatedly in a herd. Keep dogs away from afterbirths and carcasses, and send the aborted calf and a blood sample to a laboratory.", {}),
"Mycoplasma bovis infection": ("See a vet today", "", "Causes pneumonia and joint swelling, and often resists common antibiotics. Isolate the animal and ask a vet about laboratory testing.", {}),
"Clostridial dysentery": ("Emergency", "", "Sudden bloody diarrhoea, mostly in young animals, that can kill within hours. Call a vet now and ask about vaccination.", {}),
"Rift Valley fever": ("Emergency", "Report to the veterinary officer; can infect humans", "Mosquito-borne virus causing abortions and deaths of young animals. It occurs mainly in Africa and the Arabian Peninsula. Handle aborted material and carcasses only with protection, and report suspected cases.", {}),
}
_m = None
if os.environ.get("VETGUARD_PROFILES", "guide") == "guide":
    import guide; PROFILES, PROV = guide.grounded(D)   # cited profiles where the guide covers the disease
else:
    PROFILES, PROV = {k: v[3] for k, v in D.items()}, {k: "author" for k in D}

def make(n=300, seed=0):
    """Generate cases per disease. Each case reports only 40-100% of its signs, so the model learns from partial input."""
    r, names, X, y = np.random.default_rng(seed), list(D), [], []
    for k, nm in enumerate(names):
        p = np.full(len(SYMPTOMS), 0.02)
        for s, v in PROFILES[nm].items(): p[IDX[s]] = v
        have, seen = r.random((n, len(p))) < p, r.random((n, 1)) * 0.6 + 0.4
        X.append((have & (r.random((n, len(p))) < seen)).astype(int)); y += [k] * n
    return np.vstack(X), np.array(y), names

DATA = os.path.join(os.path.dirname(MODEL), "data", "real_cases.csv")      # IDEAL project, lab-confirmed real cases (3 diseases)
KAGGLE = os.path.join(os.path.dirname(MODEL), "data", "kaggle_cases.csv")  # Kaggle animal-disease dataset, mapped and balanced (5 diseases)
PARQUET = os.path.join(os.path.dirname(MODEL), "data", "parquet_cases.csv")  # cases simulated from the cow rows of data/vet_symptom_table.csv (see tools/build_parquet_cases.py)
MASK = {"tick_infestation"}   # in the combined model ticks only identify the IDEAL source (95-100% of its cases, none of Kaggle's), so it is ignored

def load_real():
    """Case files: 0/1 columns named like the symptom ids plus a 'disease' column. Which files are used depends on VETGUARD_DATA."""
    import csv
    files = {"extended": [(DATA, "ideal"), (KAGGLE, "kaggle"), (PARQUET, "parquet")], "combined": [(DATA, "ideal"), (KAGGLE, "kaggle")], "ideal": [(DATA, "ideal")], "kaggle": [(KAGGLE, "kaggle")]}.get(MODE)
    if not files: return None   # synthetic
    rows = []
    for path, name in files:
        if os.path.exists(path): rows += [dict(r, _src=name, _i=i) for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8"))) if (r.get("disease") or "").strip()]
    if len(rows) < 30: return None
    hide = MASK if MODE in ("combined", "extended") else set()
    X = np.array([[0 if s in hide else (1 if str(r.get(s, "0")).strip().lower() in ("1", "yes", "true") else 0) for s, _ in SYMPTOMS] for r in rows])
    g = [(r.get("CalfID") or "%s%d" % (r["_src"], r["_i"])) for r in rows]   # CalfID groups repeat visits of one animal
    return X, [r["disease"].strip() for r in rows], g, np.array([r["_src"] for r in rows])

def candidates(bal=False):
    w = "balanced" if bal else None   # bal: every disease counts equally, whatever its number of cases
    return {"Bernoulli Naive Bayes": BernoulliNB(fit_prior=not bal), "Logistic regression": LogisticRegression(C=2.0, max_iter=1000, class_weight=w),
            "Random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=1, class_weight=w)}

def train():
    """Compare three classifiers by cross-validated log loss, keep the best. Real cases are used if data/real_cases.csv exists."""
    global _m
    real = load_real()
    bal, srcs = MODE in ("combined", "extended", "kaggle"), None
    if real:
        X, lab, grp, srcs = real
        if MODE == "extended":
            missing = [nm for nm in D if nm not in set(lab)]
            if missing:
                r_ext = np.random.default_rng(42)
                for nm in missing:
                    p = np.full(len(SYMPTOMS), 0.02)
                    for s, v in PROFILES[nm].items():
                        if s in IDX: p[IDX[s]] = v
                    have, seen = r_ext.random((100, len(p))) < p, r_ext.random((100, 1)) * 0.6 + 0.4
                    Xm = (have & (r_ext.random((100, len(p))) < seen)).astype(int)
                    for s in MASK: Xm[:, IDX[s]] = 0
                    X = np.vstack([X, Xm])
                    lab += [nm] * 100
                    grp += ["core_%s_%d" % (nm, i) for i in range(100)]
                    srcs = np.concatenate([srcs, np.array(["core"] * 100)])
        names = sorted(set(lab)); y = np.array([names.index(l) for l in lab])
        src = {"extended": "real lab-confirmed IDEAL cases (3 diseases), Kaggle animal-disease cases (5 diseases), symptom-table cases (%d diseases) and core veterinary profiles (%d diseases)" % (len(set(lab) - {"Anthrax", "Black quarter", "Foot-and-mouth disease", "Lumpy skin disease", "Pneumonia or respiratory infection", "Gastrointestinal worm infection", "Theileriosis", "Coccidiosis"} - set(D)), len([nm for nm in D if nm in set(lab)])), "combined": "real lab-confirmed IDEAL cases (3 diseases) plus Kaggle animal-disease cases (5 diseases)", "ideal": "real cases from data/real_cases.csv (IDEAL project, lab-confirmed)", "kaggle": "Kaggle animal-disease cases"}[MODE]
    else:
        grp = None; X, y, names = make(); src = "synthetic cases generated from expert-style symptom profiles, not real records"
    k, res = min(5, int(np.bincount(y).min())), {}
    if k >= 2:
        cv = StratifiedGroupKFold(k, shuffle=True, random_state=1) if grp is not None else StratifiedKFold(k, shuffle=True, random_state=1)
        Ps = {}
        for nm, mdl in candidates(bal).items():
            P = Ps[nm] = cross_val_predict(mdl, X, y, cv=cv, groups=grp, method="predict_proba")
            res[nm] = dict(loss=log_loss(y, P, labels=np.arange(len(names))), top1=100 * float(np.mean(P.argmax(1) == y)),
                           top3=100 * float(np.mean([y[i] in np.argsort(P[i])[-3:] for i in range(len(y))])))
    best = min(res, key=lambda q: res[q]["loss"]) if res else "Bernoulli Naive Bayes"
    meta = dict(source=src, n=int(len(y)), diseases=len(names), algo=best, acc=round(res[best]["top1"], 1) if res else None,
                top3=round(res[best]["top3"], 1) if res else None, sourced=sum(v != "author" for v in PROV.values()), baseline=round(100 * float(np.bincount(y).max()) / len(y), 1), compared={q: round(v["top1"], 1) for q, v in res.items()})
    if res:
        pred = Ps[best].argmax(1)
        meta["recall"] = {names[k]: round(100 * float(np.mean(pred[y == k] == k)), 1) for k in range(len(names))}
        if srcs is not None and len(set(srcs)) > 1: meta["by_source"] = {str(q): round(100 * float(np.mean(pred[srcs == q] == y[srcs == q])), 1) for q in sorted(set(srcs))}
    joblib.dump((candidates(bal)[best].fit(X, y), names, meta), MODEL); _m = None
    return meta["acc"]

def ensure():
    global _m
    if _m is None:
        try:
            _m = joblib.load(MODEL)
            if len(_m) != 3 or _m[0].n_features_in_ != len(SYMPTOMS): raise ValueError("old model format")
        except Exception: train(); _m = joblib.load(MODEL)
    return _m

def info(): return ensure()[2]

def predict(ids):
    if any(i not in IDX for i in ids): raise ValueError("Unknown symptom")
    x = np.zeros((1, len(SYMPTOMS)), int)
    for i in set(ids): x[0, IDX[i]] = 1
    mdl, names, _ = ensure(); p = mdl.predict_proba(x)[0]; order = np.argsort(p)[::-1][:3]
    dflt = ("See a vet", "", "", {}); INFO = {**D, **EXTRA}
    return [dict(name=names[k], prob=round(float(p[k]), 3), urgency=INFO.get(names[k], dflt)[0], flag=INFO.get(names[k], dflt)[1], note=INFO.get(names[k], dflt)[2]) for k in order if k == order[0] or p[k] >= 0.03]
