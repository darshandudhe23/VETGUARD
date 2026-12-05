"""Build data/parquet_cases.csv from the symptom table (train-00000-of-00001.parquet, columns "Disease Name" and "Symptoms").
Usage (from the project folder):  python tools/build_parquet_cases.py [table.parquet|table.csv] [cases_per_disease]
Default input is data/vet_symptom_table.csv (a CSV copy of the parquet). A .parquet input needs pyarrow (pip install pyarrow).

WHAT THE SOURCE IS: one symptom list per disease and species (410 rows, 5 species), not case records. Only the 77 'cow' rows are used,
because the app is for cattle and buffalo. Each disease therefore has ONE to THREE symptom lists, so training cases are SIMULATED from
those lists: every listed sign is kept with probability KEEP, and any other sign appears with probability NOISE.
That makes the cases template-derived, like the Kaggle ones: cross-validated accuracy on them is NOT clinical accuracy.

Every cow row is either added to a disease (INCLUDE) or left out with a reason (EXCLUDE). The script stops if a row is in neither."""
import os, re, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.environ["VETGUARD_DATA"] = "extended"
import ml
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "vet_symptom_table.csv")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
KEEP, NOISE = 0.85, 0.02
df = pd.read_parquet(src) if src.endswith(".parquet") else pd.read_csv(src)
cow = df[df["Symptoms"].str.lower().str.startswith("cow:")]

# disease label (names match ml.D / ml.EXTRA so the app's notes are found) -> row numbers in the table. Rows that name the same disease are merged.
INCLUDE = {
 "Tuberculosis": [0], "Brucellosis": [1], "Johne's disease (paratuberculosis)": [4, 16, 71], "Mastitis": [5], "Bovine viral diarrhoea": [7],
 "Leptospirosis": [10], "Bovine spongiform encephalopathy (BSE)": [11], "Infectious bovine rhinotracheitis (IBR)": [12, 49], "Ketosis": [13],
 "Milk fever (low calcium)": [14, 63], "Bovine papillomatosis (warts)": [15, 59, 68], "Salmonellosis": [18], "Ringworm": [19, 36],
 "Actinomycosis (lumpy jaw)": [21], "Actinobacillosis (wooden tongue)": [22], "Anaplasmosis": [23, 62], "Bluetongue": [24],
 "Clostridial enterotoxaemia": [25], "Babesiosis (tick fever)": [26], "Malignant catarrhal fever": [28, 70], "Dermatophilosis (rain scald)": [29],
 "Bovine leucosis": [30, 67], "Calf scours (E. coli, rotavirus)": [33, 37, 69], "Trypanosomosis (surra)": [34], "Haemorrhagic septicaemia": [35],
 "Q fever": [39], "Trichomoniasis": [40], "Vesicular stomatitis": [41], "Bovine ephemeral fever (three-day sickness)": [42], "Heartwater": [43],
 "Haemorrhagic enteritis": [44], "Atypical interstitial pneumonia": [45], "Listeriosis": [46], "Vaginal or uterine prolapse": [48], "Rabies": [50],
 "Botulism": [51], "Calf diphtheria": [52], "Grass tetany (low magnesium)": [55], "Urolithiasis": [56], "Pink eye (infectious keratoconjunctivitis)": [57, 60],
 "Neosporosis": [58], "Clostridial dysentery": [61], "Mycoplasma bovis infection": [65], "Tetanus": [72], "Rift Valley fever": [73]}
_in_model = "already in the model; the original data for it is kept unchanged"
_resp = "respiratory signs only (cough, nasal discharge, fast breathing, fever): identical to the existing 'Pneumonia or respiratory infection', so it cannot be told apart"
EXCLUDE = {2: _in_model, 3: _in_model, 54: _in_model, 6: _in_model, 8: _in_model, 38: _in_model,
 9: _resp, 20: _resp, 27: _resp, 31: _resp, 32: _resp, 47: _resp,
 17: "Rinderpest was declared eradicated worldwide in 2011; a suggestion of it would nearly always be BVD or malignant catarrhal fever",
 53: "same signs as Anaplasmosis (fever, anaemia, jaundice); cannot be told apart", 64: "same signs as Anaplasmosis (fever, weight loss, anaemia, jaundice); cannot be told apart",
 66: "rare inherited condition of some breeds, and its signs match BSE", 75: "same signs as Bluetongue (fever, facial swelling, lameness)",
 74: "a disease of sheep and goats, not clinical in cattle", 76: "a disease of sheep and goats, not of cattle"}
rows_ix = {i for i in cow.index}; seen = [i for v in INCLUDE.values() for i in v] + list(EXCLUDE)
assert len(seen) == len(set(seen)) and set(seen) == rows_ix, ("rows not accounted for:", sorted(rows_ix - set(seen)), "unknown/duplicate:", sorted(set(seen) - rows_ix))

U = None   # a sign in the table that the app has no symptom for: left out
M = {"coughing": "cough", "weight loss": "weight_loss", "lethargy": "depression", "swollen lymph nodes": "swollen_lymph", "enlarged lymph nodes": "swollen_lymph",
 "abortion": "abortion", "joint swelling": "joint_swelling", "fever": "fever", "high fever": "fever", "sudden fever": "fever", "chronic diarrhea": "diarrhoea",
 "diarrhea": "diarrhoea", "diarrhea in calves": "diarrhoea", "reduced milk production": "milk_drop", "decreased milk production": "milk_drop",
 "reduced milk yield": "milk_drop", "udder swelling": "udder_swelling", "loss of appetite": "off_feed", "decreased appetite": "off_feed",
 "difficulty eating": "difficulty_swallowing", "difficulty chewing": "difficulty_swallowing", "difficulty swallowing": "difficulty_swallowing",
 "respiratory distress": "breathing_difficulty", "difficulty breathing": "breathing_difficulty", "rapid breathing": "breathing_difficulty",
 "mouth ulcers": "mouth_blisters", "mouth sores": "mouth_blisters", "blisters on mouth and lips and udder": "mouth_blisters", "jaundice": "pale_membranes",
 "anemia": "pale_membranes", "red urine": "red_urine", "neurological issues": "nervous_signs", "neurological symptoms": "nervous_signs",
 "neurological signs in calves": "nervous_signs", "changes in behavior": "nervous_signs", "abnormal behavior": "nervous_signs", "aggression": "nervous_signs",
 "paralysis": "nervous_signs", "seizures": "nervous_signs", "muscle spasms": "nervous_signs", "nervous signs": "nervous_signs", "circling": "nervous_signs",
 "nasal discharge": "nasal_discharge", "conjunctivitis": "eye_discharge", "eye discharge": "eye_discharge", "eye lesions": "cloudy_eye",
 "corneal ulcer": "cloudy_eye", "blindness": "cloudy_eye", "muscle weakness": "weakness", "uncoordinated movements": "weakness", "loss of balance": "weakness",
 "weakness": "weakness", "collapse": "recumbent", "circular lesions on skin": "ring_lesions", "circular skin lesions": "ring_lesions", "crusty patches": "hair_loss",
 "hair loss": "hair_loss", "crusty skin lesions": "hair_loss", "swelling of the jaw": "jaw_swelling", "swelling of the tongue": "tongue_swelling",
 "salivation": "drooling", "drooling": "drooling", "abdominal pain": "abdominal_pain", "swelling of the face": "face_swelling", "dehydration": "dehydration", "tumors": "tumours",
 "swelling of the throat": "throat_swelling", "swollen throat": "throat_swelling", "infertility": "infertility", "muscle stiffness": "stiff_muscles",
 "lockjaw": "stiff_muscles", "spasms": "stiff_muscles", "bloody diarrhea": ["diarrhoea", "bloody_diarrhoea"], "protrusion of vaginal tissue": "prolapse",
 "difficulty urinating": "urination_difficulty", "sudden death": "sudden_death", "lameness": "lameness", "swelling in muscles": "muscle_swelling",
 "warts on skin": "warts", "growths in the mouth": "warts", "skin growths": "warts", "growths around eyes": "warts", "warts on teats": "warts", "teats": "warts", "eyelids": "warts",
 "swelling": U, "discomfort": U, "restlessness": U, "genital tract inflammation": U}   # generic or unmappable signs are left out
def signs(text):
    t = re.sub(r"^cow:\s*", "", text.strip(), flags=re.I).lower().replace("mouth, lips, and udder", "mouth and lips and udder")
    out, bad = [], []
    for p in (x.strip() for x in t.split(",")):
        if p not in M: bad.append(p)
        elif M[p]: out += [M[p]] if isinstance(M[p], str) else M[p]
    return sorted(set(out)), bad

ids = [s for s, _ in ml.SYMPTOMS]; assert all(s in ids for v in M.values() if v for s in ([v] if isinstance(v, str) else v)), "symptom id missing from ml.SYMPTOMS"
rng, out, report = np.random.default_rng(0), [], []
noise_ok = np.array([s != "tick_infestation" for s in ids])
for dz, rws in INCLUDE.items():
    templates = []
    for r in rws:
        s, bad = signs(cow.loc[r, "Symptoms"]); assert not bad, (r, bad); assert s, (r, "no sign could be mapped"); templates.append(s)
    report.append((dz, len(rws), sorted(set(sum(templates, [])))))
    for _ in range(N):
        t = templates[rng.integers(len(templates))]; v = dict.fromkeys(ids, 0)
        kept = [s for s in t if rng.random() < KEEP] or [t[rng.integers(len(t))]]   # at least one listed sign
        for s in kept: v[s] = 1
        for s, ok in zip(ids, noise_ok):
            if ok and rng.random() < NOISE: v[s] = 1
        out.append(dict(v, disease=dz, source="parquet"))
res = pd.DataFrame(out); res.to_csv(os.path.join(HERE, "data", "parquet_cases.csv"), index=False)
print("%d simulated cases, %d diseases, %d table rows used, %d left out" % (len(res), len(INCLUDE), sum(len(v) for v in INCLUDE.values()), len(EXCLUDE)))
for dz, n, s in report: print("  %-46s rows:%d  signs: %s" % (dz, n, ", ".join(s)))
print("Left out:"); [print("  row %-3d %-52s %s" % (i, cow.loc[i, "Disease Name"], why)) for i, why in sorted(EXCLUDE.items())]
