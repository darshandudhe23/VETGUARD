# VetGuard AI
Flask + SQLAlchemy (SQLite default, MySQL/Postgres optional) with a scikit-learn symptom-based disease predictor.

## Run (Windows)
Install Python 3.12 (tick "Add python.exe to PATH") and double-click `run.bat`. Login: admin / vetguard123.
Manual: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `python app.py`.

## ML models (2 in total)
**1. Disease model (`ml.py`, saved as `model.joblib`):** one model for 60 cattle/buffalo diseases from 58 symptoms. Cross-validated top-1 73.5%, top-3 91.2%, after removing duplicate rows. By data source (top-1): Kaggle 87.1%, simulated symptom table 75.2%, profile-generated 72.9%, **real IDEAL cases only about 34%**, so the headline figure is mostly measured on simulated data. Some diseases cannot be told apart from these signs alone (IDEAL Coccidiosis, GI worms and Theileriosis share almost the same pattern; Coccidiosis recall is 23.8%). It is trained on real lab-confirmed IDEAL cases (3 diseases), Kaggle animal-disease cases (4 diseases; its Pneumonia rows were removed because they are lumps/appetite loss/depression, identical to its Lumpy skin disease rows), simulated symptom-table cases (`data/vet_symptom_table.csv`, 45 diseases) and cases generated from the cited/expert profiles in `ml.D` for every disease (including Bloat, LSD, FMD, Ephemeral fever, and Anthrax). `ml.py` compares Bernoulli Naive Bayes, logistic regression and random forest by cross-validated log loss and stores both the winning model and Bernoulli Naive Bayes for partial-observation scoring on short 2–4 symptom lists. `ml.REGION_PRIOR` scales down sporadic/exotic differentials (`Vesicular stomatitis`, `Heartwater`, `Rift Valley fever`, `Malignant catarrhal fever`) at prediction time. `guide.AUTHOR_KEEP` restores key signs for FMD, Bloat, and Bovine ephemeral fever (`69.2%` recall). Eight diseases have no real or simulated case rows and are learned only from cases generated from their expert profile (Bloat, Diarrhoea or enteritis, Fascioliasis, Foot rot, Mange, Metritis, Pneumonia, Rumen acidosis). Results for them carry a `profile_only` flag and a note in the UI (`model_info.profile_only` lists them). `guide.AUTHOR_KEEP` also keeps signs the guide omits for Pneumonia, IBR, Black quarter, Mange and Milk fever. Decision support only, not a diagnosis. Have a veterinarian review the profiles in `ml.py`.

**2. Image model (`image_ml.py` + `image_model.onnx`):** see below. The two models are independent; the app can combine their outputs. Fallback photo categories are "Skin or lumps" and "Foot" (the model has one skin class, so the lumps and skin groups share one score).

**Image screening:** Screens cattle photos (muzzle, mouth, hooves, teats, or skin) for **Foot-and-mouth disease**, **Lumpy skin disease**, and **Healthy** controls, and rejects non-cattle / random images via a texture check (`image_ml.MIN_DETAIL`: flat colours and smooth gradients have no photographic detail and are refused before the network runs; a plain gradient was previously identified as FMD at 84%), a dedicated `NOT_CATTLE` class plus L2-normalized embedding cosine distance. Trained on **5,238 unique images** combining Mendeley FMD-LSD (`10.17632/ggpwpscjvm.1`), Zenodo FMD Cattle (`10.5281/zenodo.7779246`), Mendeley Lumpy Skin (`10.17632/w36hpf86j2.1`), Hugging Face `cowteats1` (450 healthy cow teats), and Imagenette/synthetic non-cattle controls using full-network `resnet18` (**96.4%** clinical+OOD test accuracy, **94.8%** macro-F1, **99.5%** unseen OOD rejection) with validation temperature scaling (`T=0.749`) and 4-view TTA via `onnxruntime`. Retrain with `pip install -r requirements-train.txt` and `python train_image_model.py --download`.

## Deploying securely
Set these environment variables in production (`VETGUARD_ENV=production`, or any Heroku dyno, makes the app refuse to start without the first two):
- `SECRET_KEY`: signs sessions. Locally, if unset, a random key is created once in `instance/secret_key`.
- `ADMIN_PASSWORD`: used when the admin user is first created. Locally the default `vetguard123` is used with a warning.
- `VETGUARD_PROXIES`: number of reverse proxies in front of the app (default 1 on Heroku, else 0) so rate limits use the real client IP.

## Other parts
- `compliance.py` + `data/reference.json`: withdrawal logic, reference MRLs (EU/Codex-style, not verified against FSSAI) and prohibited drugs.
- CSRF tokens on all writes; login limited to 5 attempts/min per IP, API to 120/min per IP via the shared SQLAlchemy `RateHit` table (safe across multiple Gunicorn workers and servers sharing PostgreSQL).
- Animals page: add and edit animals. FARAD or vet intervals can be entered per treatment.
- Deploy: `Procfile` + gunicorn; use a hosted database on free tiers.

## Antimicrobial use limits
`data/reference.json` > `amu_limits` sets rolling-window limits per animal (courses, treatment days, restricted-drug courses) and per farm (treatment days per animal). The dashboard shows farm and animal status. A treatment that would put an animal over its limit is refused with a 409 unless a justification is entered, which is stored with the record. Thresholds are demo values: set them from your veterinary authority.

## Residue tests and certificates
- Residue tests page: record rapid or lab results per animal and sample. A positive result blocks that product until a later negative test. A negative result does not shorten the withdrawal period.
- Market check: when an animal or milk batch is cleared, "Issue certificate" creates a code with a QR page at `/verify/<code>` (public, rate limited; shows only animal tags and status, no names or farms). It re-checks live status, so it turns NOT VALID after a new treatment or positive test, and expires after 24 hours for milk and 72 for meat (demo values). QR images need the `segno` package; without it the page still works without the QR.
- Disease model provenance and real-data training: see `data/DATA_SOURCES.md`.

## Vaccination, audit log, exports, national ID
- Vaccination page: record vaccinations; the table lists animals not recorded, due within 30 days, or overdue. Intervals are in `data/reference.json` > `vaccines` (typical schedules, confirm locally).
- Audit log page: every successful save and every login is recorded in a hash-chained log (writes are locked and a unique index on the previous hash stops concurrent writes from forking the chain). Altering any row breaks the chain and the page shows "Chain broken". This detects tampering after the fact, it does not prevent it.
- Dashboard: download treatments and the AMU report as CSV (formula characters are escaped).
- Animals: optional Pashu Aadhaar or ear tag number.
