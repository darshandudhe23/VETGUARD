"""Build data/ideal_cases.csv from the IDEAL database (Univ. of Edinburgh DataShare, hdl 10283/3572).
One row per clinical-episode visit (Visit type 'Clinical [VCC]'). Symptom columns use ml.py ids.
Label = lab-confirmed pathogen at the SAME visit. Visits with 0 or >1 mapped label are excluded."""
import sys, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "."
rd = lambda f: pd.read_csv(f"{src}/{f}", low_memory=False, encoding="latin1")
cal, clin, tst = rd("ideal_calf.csv"), rd("ideal_clinical.csv"), rd("ideal_test.csv")
cal = cal[cal["Visit type"].str.contains("linical", na=False)].set_index("VisitID")
cl = clin[clin.VisitID.isin(cal.index)].copy()
T, C, B = (cl["Disorder/lesion type"].fillna("")), cl["Disorder/lesion category"].fillna(""), cl["Body part affected by disorder/lesion"].fillna("")
def has(mask): return set(cl.VisitID[mask])
rules = {  # symptom id -> set of visits where IDEAL records it
 "off_feed": has(T.isin(["Decreased appetite","Anorexia","Decreased water intake"])),
 "depression": has(T.str.startswith("Lethargy")),
 "weakness": has(T.str.startswith(("Weakness","General weakness"))),
 "recumbent": has(T.eq("Recumbency")),
 "weight_loss": has(T.isin(["Weight loss/loss of condition","Cachexy/extreme thinness"])),
 "pale_membranes": has(T.eq("Pallor")),
 "cough": has(T.eq("Cough")),
 "breathing_difficulty": has(T.isin(["Shallow/rapid breathing","Costo-abdominal respiration","Deep/lauboured breathing"])),
 "swollen_lymph": has(B.str.contains("Lypmh node") & T.isin(["Enlarged","Swollen","Lymph nodes"])),
 "skin_nodules": has(T.isin(["Non-exudative nodules / granules","Nodular lesions","Granulomas/nodules","Exudative nodules / granules"])),
 "hair_loss": has(T.isin(["Alopecia","Generalised alopecia","Scabs","Crusts"])),
 "nasal_discharge": has(B.str.startswith("Nasal") & C.str.contains("Discharge")),
 "eye_discharge": has(T.eq("Ocular discharge") | (B.str.contains("Ocular|Eye|Conjunctiva") & C.str.contains("Discharge"))),
 "cloudy_eye": has(T.eq("Corneal opacity")),
 "jaw_swelling": has(B.str.contains("Inter-Mandibular") & T.isin(["Swelling / oedema","Swollen","Enlarged"])),
 "lameness": has(T.eq("Limping") | C.eq("Gait")),
 "dehydration": has(T.eq("Sunken")),
 "diarrhoea": has(T.eq("Diarrhoea: not bloody")),
}
rows = []
temp, fam, ela, cons = cal["Rectal temperature"], cal["Famacha score (left)"], cal["Elasticity"], cal["Consistency of faeces"]
tk = (cal["Rhipicephalus appendiculatus infestation"].isin(["Present","Severe"]) | cal["Amblyomma spp. infestation"].isin(["Present","Severe"]))
for v in cal.index:
    r = {"VisitID": v, "CalfID": cal.at[v, "CalfID"]}
    for s, vs in rules.items(): r[s] = int(v in vs)
    r["fever"] = int(temp.get(v, float("nan")) >= 39.5)          # >=39.5 C for a calf
    r["pale_membranes"] = int(r["pale_membranes"] or fam.get(v, 0) >= 4)  # FAMACHA 4-5 = anaemic
    r["dehydration"] = int(r["dehydration"] or ela.get(v) == "Poor")
    r["diarrhoea"] = int(r["diarrhoea"] or cons.get(v) == "Diarrhoea")
    r["tick_infestation"] = int(bool(tk.get(v, False)))
    r["recent_calving"] = 0
    rows.append(r)
X = pd.DataFrame(rows).set_index("VisitID")
# labels from lab results at the same visit
tc = tst[tst.VisitID.isin(X.index)]
pres = tc[tc["Diagnostic test result"].eq("Present")]
def vis(mask): return set(pres.VisitID[mask(pres)])
ag = lambda *k: (lambda d: d["Pathological agent"].str.contains("|".join(k), na=False))
lab = {  # listed in priority order: a visit gets the FIRST disease whose lab test is positive
 "Theileriosis": vis(lambda d: d.Test.eq("RLB (T. parva)")),
 "Trypanosomosis (surra)": vis(ag("Trypanosoma")),
 "Anaplasmosis": vis(lambda d: d.Test.eq("Giemsa - Mcr") & d["Pathological agent"].eq("Anaplasma spp.")),
 "Lungworm (Dictyocaulus)": vis(ag("Dictyocaulus")),
 "Coccidiosis": vis(ag("Coccidia", "Eimeria")),
 "Gastrointestinal worm infection": vis(ag("Strongyle eggs", "Strongyloides", "Toxocara", "Nematodirus", "Trichuris", "Moniezia")),
}
tested = set(tc.VisitID)
X.assign(tparva=[int(v in lab["Theileriosis"]) for v in X.index]).reset_index().to_csv("data/ideal_all_visits.csv", index=False)
MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 15
out, ct = [], {}
for v in X.index:
    if v not in tested: continue
    l = next((k for k, vs in lab.items() if v in vs), None)
    if l: out.append({**X.loc[v].to_dict(), "VisitID": v, "disease": l}); ct[l] = ct.get(l, 0) + 1
D = pd.DataFrame(out)
keep = [k for k, n in ct.items() if n >= MIN]
print("clinical visits:", len(X), "| with lab tests:", len(tested), "| with a mapped positive result:", len(D))
print("cases per disease (priority labelling):", ct)
print("KEPT (>= %d real cases):" % MIN, keep, "| DROPPED (too few to learn):", [k for k in ct if k not in keep])
D = D[D.disease.isin(keep)]
D.to_csv("data/real_cases.csv", index=False)
print("\nreal_cases.csv:", len(D), "rows from", D.CalfID.nunique(), "calves"); print(D.disease.value_counts().to_string())
