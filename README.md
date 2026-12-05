# VetGuard AI
Flask + SQLAlchemy (SQLite default, MySQL/Postgres optional) with a scikit-learn symptom-based disease predictor.

## Run (Windows)
Install Python 3.12 (tick "Add python.exe to PATH") and double-click `run.bat`. Login: admin / vetguard123.
Manual: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `python app.py`.

## ML model
**Default:** `extended` mode, 60 diseases: the 8 of the previous model (3 from real IDEAL cases, 5 from a Kaggle dataset), 45 added from a symptom table (`data/vet_symptom_table.csv`, cow rows only), plus 7 core profiles from `ml.D` (including `Bloat`, `Foot rot`, `Mange`, `Rumen acidosis`, `Metritis`, `Fascioliasis`, and `Diarrhoea`). `VETGUARD_DATA=combined` is the previous 8-disease model, kept unchanged (same results, same `model.joblib`). `ideal` gives the original 3-disease real-data model, `kaggle` the 5 Kaggle diseases, `synthetic` the 32-disease synthetic model. Read the limits in `data/DATA_SOURCES.md` first.

**Image screening (`image_ml.py` + `image_model.onnx`):** Screens cattle photos (muzzle, mouth, hooves, or skin) for **Foot-and-mouth disease**, **Lumpy skin disease**, and **Healthy** controls, and rejects non-cattle / random images via a dedicated `NOT_CATTLE` class plus L2-normalized embedding cosine distance. Trained on **4,722 unique images** combining Mendeley FMD-LSD (`10.17632/ggpwpscjvm.1`), Zenodo FMD Cattle (`10.5281/zenodo.7779246`), Mendeley Lumpy Skin (`10.17632/w36hpf86j2.1`), and Imagenette/synthetic non-cattle controls using `mobilenet_v3_large` (**94.6%** clinical+OOD test accuracy, **99.8%** unseen OOD rejection) with 4-view TTA via `onnxruntime`. Retrain with `pip install -r requirements-train.txt` and `python train_image_model.py --download`.

`ml.py` covers 32 cattle/buffalo diseases and 42 symptoms. It generates training cases from expert-style symptom profiles (each case reports only 40-100% of its signs), compares Bernoulli Naive Bayes, logistic regression and random forest by cross-validated log loss, and keeps the best. It trains on first start and saves `model.joblib`; `python train_model.py` retrains and prints the comparison.
The data is synthetic, so the accuracy shown is not clinical accuracy. Have a veterinarian review the profiles in `ml.py`. If `data/real_cases.csv` exists, the model trains on it instead. Decision support only, not a diagnosis.

## Other parts
- `compliance.py` + `data/reference.json`: withdrawal logic, reference MRLs (EU/Codex-style, not verified against FSSAI) and prohibited drugs.
- CSRF tokens on all writes; login limited to 5 attempts/min per IP, API to 120/min per IP (in memory, per process).
- Animals page: add and edit animals. FARAD or vet intervals can be entered per treatment.
- Deploy: `Procfile` + gunicorn; use a hosted database on free tiers.

## Antimicrobial use limits
`data/reference.json` > `amu_limits` sets rolling-window limits per animal (courses, treatment days, restricted-drug courses) and per farm (treatment days per animal). The dashboard shows farm and animal status. A treatment that would put an animal over its limit is refused with a 409 unless a justification is entered, which is stored with the record. Thresholds are demo values: set them from your veterinary authority.

## Residue tests and certificates
- Residue tests page: record rapid or lab results per animal and sample. A positive result blocks that product until a later negative test. A negative result does not shorten the withdrawal period.
- Market check: when an animal or milk batch is cleared, "Issue certificate" creates a code with a QR page at `/verify/<code>` (public, rate limited). It re-checks live status, so it turns NOT VALID after a new treatment or positive test, and expires after 24 hours for milk and 72 for meat (demo values). QR images need the `segno` package; without it the page still works without the QR.
- Disease model provenance and real-data training: see `data/DATA_SOURCES.md`.

## Vaccination, audit log, exports, national ID
- Vaccination page: record vaccinations; the table lists animals not recorded, due within 30 days, or overdue. Intervals are in `data/reference.json` > `vaccines` (typical schedules, confirm locally).
- Audit log page: every successful save and every login is recorded in a hash-chained log. Altering any row breaks the chain and the page shows "Chain broken". This detects tampering after the fact, it does not prevent it.
- Dashboard: download treatments and the AMU report as CSV (formula characters are escaped).
- Animals: optional Pashu Aadhaar or ear tag number.
