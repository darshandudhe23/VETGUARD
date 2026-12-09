# VetGuard AI
Flask + SQLAlchemy (SQLite default, MySQL/Postgres optional) with two ML models: a symptom-based disease predictor and a photo-based image screener.

## Run (Windows)
Install Python 3.12 (tick "Add python.exe to PATH") and double-click `run.bat`. Login: admin / vetguard123.
Manual: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `python app.py`.

## ML models (exactly 2: one for symptoms, one for photos)
**1. Symptom model (`ml.py`, saved as `model.npz`):** one model for 60 cattle/buffalo diseases from 58 symptoms. It is a single blend of Bernoulli Naive Bayes and logistic regression stored as plain numpy arrays (no scikit-learn needed to load it, so it cannot break on a different scikit-learn version). With 4 or fewer signs ticked only the Naive Bayes part is used; from 5 signs the two are averaged. Cross-validated top-1 73.6%, top-3 91.3%, after removing duplicate rows. By data source (top-1): Kaggle 84.7%, simulated symptom table 74.7%, profile-generated 73.5%, **real IDEAL cases only about 35%**, so the headline figure is mostly measured on simulated data. Some diseases cannot be told apart from these signs alone (IDEAL Coccidiosis, GI worms and Theileriosis share almost the same pattern; Coccidiosis recall is 23.8%). It is trained on real lab-confirmed IDEAL cases (3 diseases), Kaggle animal-disease cases (4 diseases; its Pneumonia rows were removed because they are lumps/appetite loss/depression, identical to its Lumpy skin disease rows), simulated symptom-table cases (`data/vet_symptom_table.csv`, 45 diseases) and cases generated from the cited/expert profiles in `ml.D` for every disease (including Bloat, LSD, FMD, Ephemeral fever, and Anthrax). `ml.score()` is the only scoring path: the symptom check and the photo + symptom combination in `image_ml.py` both call it. `ml.REGION_PRIOR` scales down sporadic/exotic differentials (`Vesicular stomatitis`, `Heartwater`, `Rift Valley fever`, `Malignant catarrhal fever`) at prediction time. `guide.AUTHOR_KEEP` restores key signs for FMD, Bloat, and Bovine ephemeral fever (`69.2%` recall). Eight diseases have no real or simulated case rows and are learned only from cases generated from their expert profile (Bloat, Diarrhoea or enteritis, Fascioliasis, Foot rot, Mange, Metritis, Pneumonia, Rumen acidosis). Results for them carry a `profile_only` flag and a note in the UI (`model_info.profile_only` lists them). `guide.AUTHOR_KEEP` also keeps signs the guide omits for Pneumonia, IBR, Black quarter, Mange and Milk fever. Decision support only, not a diagnosis. Have a veterinarian review the profiles in `ml.py`.

**2. Image model (`image_ml.py` + `image_model.onnx`):** see below. One ResNet-18 network. The two models are independent; the app can combine their outputs (photo evidence re-weights the symptom model's probabilities for FMD, LSD and mastitis). Fallback photo categories are "Skin or lumps", "Foot", and "Udder or teat".

**Image screening:** Screens cattle photos (muzzle, mouth, hooves, skin, udder, or teats) for **Foot-and-mouth disease**, **Lumpy skin disease**, **Mastitis (udder or teat disease)**, and **Healthy** controls, and rejects colourless (black-and-white / night-camera) photos with a "colour photo needed" message, and rejects non-cattle / random images via a texture check (`image_ml.MIN_DETAIL`: flat colours and smooth gradients have no photographic detail and are refused before the network runs), a dedicated `NOT_CATTLE` class plus L2-normalized embedding cosine distance. Trained on **5,788 perceptually deduplicated images** combining Zenodo FMD Cattle (`10.5281/zenodo.7779246`), Lumpy Skin Disease DataHub (`10.5281/zenodo.11003967`), Cattle Disease Detection (`Ashipunaz/cattle-disease-detection`), `Clinical-Mastitis`, `Mastitis_Cow_Disease_Detection`, SCTL Dairy Cow Teat-End Hyperkeratosis (`10.3390/ani12070886`), Hugging Face `cowteats1`, and Imagenette/synthetic non-cattle controls using full-network `resnet18` (**92.9%** clinical+OOD test accuracy, **90.7%** macro-F1, **90.0%** Mastitis/Udder-Teat F1, **99.2%** unseen OOD rejection) with validation temperature scaling (`T=0.698`) and 4-view TTA via `onnxruntime`. Retrain with `pip install -r requirements-train.txt` and `python train_image_model.py --download`.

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
- Market check: when an animal or milk batch is cleared, "Issue certificate" creates a code with a verification page at `/verify/<code>` (public, rate limited; shows only animal tags and status, no names or farms). It re-checks live status, so it turns NOT VALID after a new treatment or positive test, and expires after 24 hours for milk and 72 for meat (demo values).
- Disease model provenance and real-data training: see `data/DATA_SOURCES.md`.

## Vaccination, audit log, exports, national ID
- Vaccination page: record vaccinations; the table lists animals not recorded, due within 30 days, or overdue. Intervals are in `data/reference.json` > `vaccines` (typical schedules, confirm locally).
- Audit log page: every successful save and every login is recorded in a hash-chained log (writes are locked and a unique index on the previous hash stops concurrent writes from forking the chain). Altering any row breaks the chain and the page shows "Chain broken". This detects tampering after the fact, it does not prevent it.
- Dashboard: download treatments and the AMU report as CSV (formula characters are escaped).
- Animals: optional Pashu Aadhaar or ear tag number.
