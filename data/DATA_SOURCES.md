# Disease model data: provenance

The project has one disease model (`model.joblib`, trained by `python train_model.py` from the files below). Cross-validated top-1 73.5% and top-3 91.2% over 6,364 cases and 60 diseases (real IDEAL cases 33.6%, Kaggle 87.1%, simulated table cases 75.2%, profile cases 72.9%). Exact duplicate rows are removed before training and testing; earlier figures (80.7%, 84.6%) counted repeated rows in both train and test folds. Diseases with no real IDEAL rows also get 100 cases generated from their cited/expert profile.

## Real data: IDEAL (3 diseases, `data/real_cases.csv`)
IDEAL project database, University of Edinburgh DataShare, hdl 10283/3572 (Bronsvoort et al. 2013, BMC Vet Res 9:171). 120 laboratory-confirmed clinical episodes from 99 Kenyan calves:
Gastrointestinal worm infection 58, Theileriosis 41, Coccidiosis 21. Build with `tools/build_ideal_cases.py <folder with the IDEAL csv files>`. Check the DataShare licence before redistributing.

## Kaggle data (4 diseases, `data/kaggle_cases.csv`)
`animal_disease_dataset.csv` (43,778 rows): Anthrax, Black quarter (blackleg), Foot-and-mouth disease, Lumpy skin disease ("lumpy virus"). The dataset's Pneumonia rows are excluded: they list painless lumps, loss of appetite and depression, which is not a respiratory picture and made the model link lumps to pneumonia. Build with `tools/build_kaggle_cases.py <csv> [cases per disease]`.
- Symptoms are mapped onto the app's symptom list; six new symptoms were added for signs it lacked (hoof lesions, limb swelling, crackling under the skin, chills, sweating, chest discomfort).
- Each disease is randomly balanced to 100 cases. The file is only about 82 repeated symptom templates, and all 43,778 rows would outnumber the 120 real cases 360 to 1.
- Temperature of 103 F or more is mapped to fever. Animal and age are not used (they carry no disease signal in this file).

## Limits to keep in mind
1. **Kaggle's Pneumonia rows were removed** (identical symptoms to its Lumpy skin disease rows). Pneumonia, like seven other diseases (Bloat, Diarrhoea or enteritis, Fascioliasis, Foot rot, Mange, Metritis, Rumen acidosis), is now learned only from cases generated from its expert profile. They are flagged `profile_only` in results.
2. **The real and Kaggle data have different styles.** Symptoms alone identify the data source perfectly (AUC 1.000): real cases have about 5.7 signs, Kaggle cases exactly 3 from a narrow list. Only 1% of real cases are predicted as a Kaggle disease and 0% the other way. So it chooses a group by the style of the input, not by clinical likelihood, and it never really weighs, say, Theileriosis against Anthrax. `python tools/source_check.py` reproduces this.
3. "Many ticks" is ignored by the model, because it only marks the IDEAL source (95-100% of its cases, none of Kaggle's).
4. The Kaggle diseases score near their ceiling (about 80%), because of limit 1. The real diseases stay weak: coccidiosis and worm infection look alike on symptoms.
5. IDEAL is East African calves, a small sample. Kaggle's origin is undocumented. See sections 5 and 9 of `GUIDE_AUDIT.md`.

## Cross-checks and notes (not training data)
- *Standard Veterinary Treatment Guidelines for Livestock and Poultry*, DAHD (Govt of India) with FAO and USAID, 2024: `data/svtg_vs_real.csv` sets its listed signs (Theileriosis p.156, Gastrointestinal Nematodosis p.161) beside the real cases. The app notes cite it and give no doses. It has no cattle coccidiosis entry.
- Queensland DPI cattle disease guide: used for the cited profiles (`data/guide_evidence.csv`).

## Symptom table (45 added diseases, `data/parquet_cases.csv`)
`train-00000-of-00001.parquet` (CSV copy: `data/vet_symptom_table.csv`): 410 rows with only two columns, "Disease Name" and "Symptoms" (e.g. "cow: Fever, red urine, jaundice"), for cow, goat, sheep, horse and hen. Its original source and licence are not recorded in the file (Hugging Face export): check them before redistributing. Build with `python tools/build_parquet_cases.py`.
- **It is a reference table, not case data.** Each disease has one to three symptom lists per species. Only the 77 cow rows are used (the app is for cattle and buffalo). 58 rows became 45 diseases (rows naming the same disease are merged); 19 rows were left out, each with its reason printed by the script.
- **Cases are simulated:** 100 per disease, each listed sign kept with probability 0.85, any other sign added with probability 0.02. The accuracy on them (86.1%) is circular, like the synthetic mode, and says nothing about clinical accuracy.
- Ten symptoms were added for signs the app lacked (swollen joints, belly pain, bloody diarrhoea, warts, tumours, difficulty swallowing, swollen tongue, face swelling, repeat breeding, straining to urinate). They are part of the single model's 58 symptoms; the older 48-symptom modes no longer exist so their results do not move.
- Notes for the new diseases (`EXTRA` in `ml.py`) are general safety advice with no drugs or doses. Have a veterinarian review them.

### Left out of the table, and why
Anthrax, Blackleg, Foot-and-mouth, Lumpy skin disease, Theileriosis (already in the model; the original data stays). Six respiratory diseases (bovine respiratory disease, pasteurellosis, CBPP, calf pneumonia, BRSV, parainfluenza-3) list the same cough / nasal discharge / fast breathing / fever signs as "Pneumonia or respiratory infection". Rinderpest (eradicated in 2011). Eperythrozoonosis and Ehrlichiosis (same signs as Anaplasmosis). Weaver syndrome (rare, inherited, signs match BSE). Epizootic haemorrhagic disease (same signs as Bluetongue). PPR and Scrapie (sheep and goat diseases).

### Limits of the extended model
1. **Real-case accuracy did not improve; it fell slightly** (IDEAL 47.5% to 43.3%). 12% of real IDEAL cases are now predicted as one of the new diseases. Coccidiosis is found only about 5% of the time (it was 19%), and Theileriosis and worm infection are confused as before.
2. **Some added diseases cannot be told apart:** Anaplasmosis and Trypanosomosis have identical listed signs (about 40% confused with each other), and Clostridial dysentery / enterotoxaemia, Trichomoniasis / Neosporosis and Leptospirosis / Babesiosis overlap heavily. Treat any list of two or three near-equal candidates as "needs a vet and a lab test".
3. Several added diseases are not reported in India (Heartwater, Rift Valley fever). Remove them from `INCLUDE` in the build script if you want them out.
4. Added diseases with one or two listed signs (warts, prolapse, tetanus, BSE) are easily over-predicted when those signs are chosen.

## Image-based screening model (`image_ml.py` + `image_model.onnx`)
- **Cattle Datasets (3,488 unique deduplicated images):**
  1. *A Field-Oriented Benchmark Dataset for FMD–LSD Differential Diagnosis in Beef Cattle Under Unconstrained Farm Conditions* (Audity Rani Paul & Susmoy Biswas, Daffodil International University), Mendeley Data [DOI `10.17632/ggpwpscjvm.1`](https://data.mendeley.com/datasets/ggpwpscjvm/1), CC BY 4.0 (1,683 images: `FMD` 247, `LSD` 476, `HEALTHY FMD` 268, `HEALTHY LSD` 692).
  2. *FMD Cattle* (Abbie Osborn, University of Surrey), Zenodo [DOI `10.5281/zenodo.7779246`](https://zenodo.org/records/7779246), CC BY 4.0 (336 unique images after excluding `~` backup copies: `FMD` 168, `HEALTHY FMD` 168).
  3. *Lumpy Skin Images Dataset* (Sachin Kumar & Sourabh Shastri), Mendeley Data [DOI `10.17632/w36hpf86j2.1`](https://data.mendeley.com/datasets/w36hpf86j2/1), CC BY 4.0 (1,019 unique images: `LSD` 322, `HEALTHY LSD` 697).
  4. *Cowteats1 Healthy Cow Teat Dataset* (Hugging Face `lakshmikarpolam/cowteats1`): 450 healthy cow teat controls (`HEALTHY FMD`), preventing healthy udders/teats from falsely triggering FMD.
- **Non-Cattle OOD Rejection (`NOT_CATTLE`, 1,750 images + 600 unseen OOD validation):**
  - 1,500 everyday object/animal/scene photos from `Imagenette2-320/train` + 250 synthetic UI/noise/gradient patterns, plus 600 unseen OOD images (`Imagenette2-320/val` + synthetic) for threshold calibration.
- **Training & evaluation (`train_image_model.py`):** Exact SHA-256 deduplication across all sources (5,238 total images) and stratified 70% train (3,666) / 15% validation (786) / 15% held-out test (786) split (`seed=42`). Compares full-network `resnet18` and `resnet34` with square-root balanced class weights and post-hoc validation temperature scaling (`T=0.749`); selects `resnet18` (**96.4%** 4-class clinical+OOD test accuracy, **94.8%** macro-F1; `FMD` precision **93.4%** / recall **90.5%**, `LSD` precision **90.2%** / recall **92.4%**, `Healthy` recall **97.4%**; **99.5%** rejection on 600 unseen OOD images at cosine threshold `0.730` and `NOT_CATTLE` prob threshold `0.25`).
- **Symptom coverage (`ml.py`):** `model.joblib` covers **60 diseases** (6,366 deduplicated + core-profile cases; CV top-1 **72.8%**, top-3 **91.0%**) with partial-observation Naive Bayes + Logistic Regression ensemble so short 2–4 symptom lists rank multi-symptom emergency diseases (like FMD and Bloat) accurately.
- **Retraining:** `pip install -r requirements-train.txt` and `python train_image_model.py --download`.
