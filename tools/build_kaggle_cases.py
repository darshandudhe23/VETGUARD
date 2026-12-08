"""Build data/kaggle_cases.csv from animal_disease_dataset.csv (Kaggle). Usage: python tools/build_kaggle_cases.py <csv> [cases_per_disease]
Symptoms are mapped onto the app's symptom ids (6 new ids were added for signs the app lacked). Each disease is randomly
balanced to N cases (default 100): the file is only ~82 repeated symptom templates, and 43k rows would swamp the 120 real IDEAL cases.
Temperature >= 103 F is mapped to fever (it carries no disease signal in this file); animal and age are not used."""
import sys, pandas as pd
src = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
SYM = {"loss of appetite": "off_feed", "depression": "depression", "painless lumps": "skin_nodules", "lameness": "lameness",
 "difficulty walking": "lameness", "swelling in muscle": "muscle_swelling", "swelling in limb": "limb_swelling", "swelling in extremities": "limb_swelling",
 "crackling sound": "crepitus", "swelling in neck": "throat_swelling", "swelling in abdomen": "bloated_abdomen", "chills": "chills", "sweats": "sweating",
 "chest discomfort": "chest_discomfort", "fatigue": "weakness", "shortness of breath": "breathing_difficulty"}
for part in ("mouth", "gums", "tongue"): SYM["blisters on " + part] = SYM["sores on " + part] = "mouth_blisters"
SYM["blisters on hooves"] = SYM["sores on hooves"] = "hoof_lesions"
DIS = {"anthrax": "Anthrax", "blackleg": "Black quarter", "foot and mouth": "Foot-and-mouth disease", "lumpy virus": "Lumpy skin disease"}   # "pneumonia" is deliberately left out: its rows (lumps, appetite loss, depression) are identical to 'lumpy virus' and teach the wrong picture of respiratory disease
df = pd.read_csv(src); df = df[df["Disease"].isin(DIS)]; unk = set(pd.concat([df["Symptom 1"], df["Symptom 2"], df["Symptom 3"]])) - set(SYM); assert not unk, unk
ids = sorted(set(SYM.values()) | {"fever"}); rows = []
for _, r in df.groupby("Disease").sample(N, random_state=0).iterrows():
    d = {s: 0 for s in ids}
    for c in ("Symptom 1", "Symptom 2", "Symptom 3"): d[SYM[r[c]]] = 1
    d["fever"] = int(r["Temperature"] >= 103); d["disease"] = DIS[r["Disease"]]; d["source"] = "kaggle"; rows.append(d)
out = pd.DataFrame(rows); out.to_csv("data/kaggle_cases.csv", index=False)
print(len(out), "rows"); print(out.disease.value_counts().to_string())
