# Source audit for the VetGuard disease model

Generated from `data/guide_evidence.csv` and the profiles in `ml.py`. Nothing here was invented: each row of the evidence file cites a printed page of the guide.

## 1. Authoritative source used

**The Northern Australia Cattle disease guide for producers** (Queensland Department of Primary Industries, 2025, 80 pages), adapted from *Cattle Diseases, Farmers' Guide* by Animal Health Australia and DPIR Biosecurity SA, funded by the Northern Australia Coordination Network.

What it gives us: the clinical signs listed for each disease, with page numbers. What it does **not** give: how often each sign occurs, so those probabilities are still author-assigned (see section 4).

## 2. Coverage: 20 of 32 diseases have cited profiles

| Disease | Guide page | Signs cited | Signs in the author's profile the guide does not list (p>=0.5, dropped) | Guide signs not in the author's profile (added at p=0.6) | Indirect support only |
|---|---|---|---|---|---|
| Foot-and-mouth disease | 15 | 5 | fever, off_feed, milk_drop | nasal_discharge, depression | - |
| Lumpy skin disease | 16 | 9 | milk_drop | eye_discharge, depression, weight_loss, abortion | - |
| Black quarter | 33 | 6 | muscle_swelling | off_feed, stiff_muscles, sudden_death | - |
| Milk fever (low calcium) | 49 | 4 | off_feed | nervous_signs | recent_calving |
| Bloat | 25 | 3 | off_feed | recumbent | - |
| Theileriosis | 28 | 3 | fever, swollen_lymph, off_feed, milk_drop, tick_infestation | weakness, abortion | - |
| Babesiosis (tick fever) | 62 | 8 | tick_infestation | depression, abortion, recumbent | - |
| Ketosis | 45 | 6 | milk_drop | depression, nervous_signs | recent_calving |
| Pneumonia or respiratory infection | 30 | 7 | fever, off_feed | eye_discharge, drooling, sudden_death | - |
| Mange or skin infestation | 40 | 2 | itching | - | - |
| Bovine ephemeral fever (three-day sickness) | 61 | 5 | milk_drop, lameness, stiff_muscles, nasal_discharge | depression, abortion | - |
| Johne's disease (paratuberculosis) | 29 | 2 | milk_drop | - | - |
| Infectious bovine rhinotracheitis (IBR) | 44 | 4 | fever, milk_drop, off_feed | drooling | - |
| Bovine viral diarrhoea | 31 | 9 | off_feed, milk_drop | eye_discharge, lameness | - |
| Anaplasmosis | 62 | 7 | tick_infestation, milk_drop | depression, abortion, recumbent | - |
| Ringworm | 57 | 2 | - | - | - |
| Pink eye (infectious keratoconjunctivitis) | 52 | 2 | - | - | - |
| Tetanus | 60 | 4 | - | lameness | - |
| Rumen acidosis (grain overload) | 23 | 7 | milk_drop, weakness | recumbent | - |
| Grass tetany (low magnesium) | 41 | 6 | milk_drop | drooling, stiff_muscles, recent_calving | recumbent |

**Not covered by the guide (profiles remain author-written, no citation):** Mastitis, Haemorrhagic septicaemia, Diarrhoea or enteritis, Brucellosis, Metritis (uterine infection), Anthrax, Tuberculosis, Trypanosomosis (surra), Fascioliasis (liver fluke), Rabies, Foot rot or foot infection, Vaginal or uterine prolapse.

These include diseases common in India (haemorrhagic septicaemia, trypanosomosis, brucellosis, anthrax, rabies) that are not in an Australian guide. Cite a different source (e.g. a state animal husbandry department or a veterinary textbook) for them, or say plainly they are author-written.

## 3. Limits of the guide as a source

- It is a producer quick-reference and says it is not exhaustive. A sign missing from it (for example fever in foot-and-mouth disease) is not proof the sign is wrong, only that the guide does not list it.
- It is written for Northern Australian cattle. Disease behaviour and prevalence differ in India, and buffalo are barely covered.
- Milk fever and ketosis link to calving or lactation only indirectly (prevention and risk-factor text), marked 'indirect' in the evidence file.
- Ringworm: the guide says it is usually not itchy, so the original itching signal (0.3) is dropped. IBR: the guide says the abortion strain is not present in Australia, so abortion is dropped from IBR for this source.

## 4. What the training data is, honestly

The 9,600 training cases are **synthetic**, generated from symptom profiles. For 20 diseases the *set of signs* comes from the guide; the *probabilities* (how often each sign appears) are the author's, except signs newly added from the guide, which use a neutral 0.6. Cross-validated accuracy therefore measures how well the model separates those profiles, **not clinical accuracy**.

On synthetic cases the guide-grounded and author-only profiles score about the same (66-67% top-1). **That number is circular and says nothing about real animals.** Section 6 tests against real cases and shows a real problem it hid.

## 5. The `archive.zip` CSV is not a reliable source

`animal_disease_dataset.csv` (43,778 rows; 5 diseases) was tested before use. Findings:

1. **Two diseases are indistinguishable.** 'Lumpy virus' and 'pneumonia' (14,522 rows together) share one identical symptom set (depression, loss of appetite, painless lumps) for every row. No model can tell them apart: lumpy virus F1 is 0.30 and pneumonia 0.32, close to a coin flip. The best possible accuracy for any model is 83.6%.
2. **Age and temperature carry no signal.** Mean temperature is 102.2-102.3 F and mean age 6.7-6.8 years for all five diseases, so the columns are random noise.
3. **Animal is unrelated to disease.** Lumpy skin disease appears in sheep and goats in 46% of its rows, but the guide (p.16) describes it as a disease of cattle and water buffalo.
4. **Human-style symptoms.** 'Chills', 'sweats', 'chest discomfort', 'fatigue' and 'shortness of breath' never appear in the guide (0 mentions each), and 'painless lumps' as a pneumonia sign is not clinically meaningful.
5. **No provenance.** The file has no author, clinic, date or collection method. Its very regular structure (82 distinct symptom sets for 43,778 rows) indicates it was generated, not collected.

Recommendation: do not present this CSV as clinical data. If you want to mention it, describe it as a synthetic public dataset that you evaluated and rejected, with the reasons above.

## 6. Real-data validation (IDEAL project)
**Source:** IDEAL (Infectious Diseases of East African Livestock) database, University of Edinburgh DataShare, hdl 10283/3572. Bronsvoort et al. 2013, BMC Vet Res 9:171. 548 calves in western Kenya, followed with clinical visits and laboratory tests. Check the licence on DataShare before redistributing it.

**What was built** (`tools/build_ideal_cases.py`): 216 clinical-episode visits, each with signs mapped to the app's symptom ids and a diagnosis taken only from a laboratory result at the same visit. After removing visits with no mapped lab result or with mixed infections, **58 episodes from 53 calves** remain: Theileriosis (*T. parva*, RLB test) 36, enteritis (E. coli or coccidia with diarrhoea) 14, trypanosomosis 5, anaplasmosis 3.

**Finding 1: the guide alone is a poor fit for Theileriosis.** The guide describes *Theileria orientalis* (anaemia), not East Coast fever / tropical theileriosis. Tested on real episodes, guide-only profiles score 14% top-1 and 24% top-3 overall, and **0%** on Theileriosis.

**Finding 2: real data supports five signs for Theileriosis** (`data/ideal_profiles.csv`, Fisher exact p < 0.05 against other clinical visits, 41 positive episodes): fever 90%, swollen lymph nodes 95%, nasal discharge 68%, breathing difficulty 54%, reduced appetite 49%.

**Result** (`tools/ideal_cv.py`, 5-fold split by calf, the IDEAL-based profile estimated only from the training calves):

| Profiles | Top-1 | Top-3 | Theileriosis top-1 / top-3 |
|---|---|---|---|
| Author-written (original) | 41% | 69% | 58% / 81% |
| Guide only | 14% | 24% | 0% / 0% |
| **Guide + IDEAL (shipped default)** | 34% | 66% | 42% / 75% |

**Limits, stated plainly:**
- 58 episodes is small. With 36 Theileriosis cases the uncertainty is roughly +/-15 points, so author-written and guide+IDEAL **cannot be told apart** on this test.
- Only 4 diseases can be checked. Trypanosomosis (5) and anaplasmosis (3) are too few to conclude anything.
- IDEAL is East African **calves**. The app is for adult cattle and buffalo in India. Pale or absent signs in calves may differ in adults, and calves do not abort or calve.
- Almost every IDEAL calf had ticks, so tick infestation does not discriminate there. It was left out of the estimated profile.
- The other 28 diseases have no real-data check at all.

## 7. Default model is now trained on real data only
The default model uses `data/real_cases.csv` (IDEAL, 120 lab-confirmed episodes, 99 calves, 3 diseases) with cross-validation grouped by calf.
Results: 53.3% top-1 against 48.3% for always guessing the commonest disease. Theileriosis one-vs-rest AUC about 0.7; coccidiosis and worm infection about 0.55-0.6 (near chance).
Conclusion: with symptoms alone, real data can only partly identify Theileriosis and cannot separate the two intestinal parasites. The scripts used for the section 6 experiment were removed once real-only training replaced it; its numbers describe the synthetic model only.
(Historical note: the separate synthetic, ideal, kaggle and combined model modes were later merged into the single model described in the README.)

## 8. Official Indian guideline (SVTG 2024): cross-check against real cases
Source: *Standard Veterinary Treatment Guidelines for Livestock and Poultry*, DAHD (Govt of India) with FAO and USAID, Oct 2024, 406 pages. Full table: `data/svtg_vs_real.csv`.
- **Theileriosis (p.156, tropical theileriosis, *T. annulata*):** the guide's main signs (swollen lymph nodes, fever, nasal discharge, laboured breathing, inappetence) are the ones most common in the real IDEAL cases (95%, 90%, 68%, 54%, 49%). IDEAL is *T. parva* in Kenya, so two independent sources and two species agree on the syndrome. Coughing is listed by the guide but seen in only 2% of real cases.
- **Gastrointestinal worm infection (p.161):** the guide lists anaemia, jaw oedema, anorexia, diarrhoea, weight loss and dehydration. Real cases show weight loss 47%, anaemia 33%, anorexia 33%, diarrhoea 12%, jaw swelling 0%. Real worm cases also commonly showed fever (69%) and swollen lymph nodes (76%), which the guide does not list, probably because of co-infection.
- **Coccidiosis:** no cattle entry in the guide (its coccidiosis chapter is for poultry). The app note for it is therefore uncited.
- The guide covers many diseases the Australian guide lacked (haemorrhagic septicaemia, brucellosis, anthrax, trypanosomosis, rabies). It could replace the Australian guide as the cited source for the synthetic 32-disease model, which has not been done yet.

## 9. Kaggle dataset added (since merged into the single model)
At the project owner's request the Kaggle `animal_disease_dataset.csv` was added as extra training data and the original 3-disease real-data model was kept (`VETGUARD_DATA=ideal`). Section 5's findings still apply and now bound what the model can do:
- Anthrax, Black quarter and Foot-and-mouth disease are found 100% of the time, and Lumpy skin disease and Pneumonia about 40-70%, because their rows share one identical symptom set (about 50/50 is the maximum).
- Combined top-1 is 75.0%, but that is a blend: 81.6% on the Kaggle cases, 47.5% on the real IDEAL cases.
- Symptoms alone identify the source perfectly (AUC 1.000; 5.7 signs per real case against exactly 3 for Kaggle). The combined model therefore behaves as two separate models joined together, so its ranking across the two groups reflects data style, not clinical likelihood.
- The original 3-disease model scores 55.8% now against 53.3% before. The data and method are the same: adding six empty symptom columns changed the random forest's random feature sampling, so treat the two as equal.


## Update: author signs restored for FMD

The guide (p.15) does not list fever, off-feed or milk drop for foot-and-mouth disease. Dropping them made fever count as evidence against FMD. `guide.AUTHOR_KEEP` now keeps these three signs at the author's probabilities (0.9, 0.8, 0.8). They are author-assigned, not cited. A veterinarian should review them.
