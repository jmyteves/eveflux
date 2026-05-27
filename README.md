# EveFlux 🌿

> **A machine-learning engine to predict and estimate how your body processes the chemicals in your skincare — personalised to you.** 🌐 **Live demo:** https://jmyteves.github.io/eveflux/


![version](https://img.shields.io/badge/version-0.1.0-C98895)
![status](https://img.shields.io/badge/status-research--prototype-AD8C74)
![data](https://img.shields.io/badge/data-synthetic-80785A)
![license](https://img.shields.io/badge/license-MIT-C98895)

---

## What is EveFlux?

EveFlux models the **dermal absorption and systemic metabolism** of cosmetic ingredients based on:
- User physiology — age, weight, height, skin type, activity level
- Product usage — amount applied, frequency, application area
- Compound chemistry — molecular descriptors computed from SMILES via RDKit

It combines established pharmacokinetic principles (Potts-Guy permeability, one-compartment modelling, Du Bois BSA) with machine learning to classify metabolic rate and predict compound half-life.


---

## How it works

```
Ingredient list (INCI)
        ↓
Molecular descriptors (RDKit)   ←→   User physiology profile
        ↓
Dermal absorption (Potts-Guy)
        ↓
One-compartment PK model
        ↓
XGBoost classifier  →  Fast / Moderate / Slow metabolism
Random Forest       →  Predicted half-life (hours)
        ↓
Interactive dashboard (React)
```

---

## Project structure

```
eveflux/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── build_dataset.py        # Compound library + user profiles + exposure calculation
│   └── train_model.py          # ML model training + evaluation + report card
│
├── data/
│   ├── eveflux_dataset.csv     # 2,745 records × 26 columns (synthetic)
│   ├── compound_library.csv    # 45 INCI compounds with RDKit descriptors
│   └── user_profiles.csv       # 500 synthetic user profiles
│
├── models/
│   ├── clf_model.pkl           # XGBoost metabolism classifier
│   ├── reg_model.pkl           # Random Forest half-life regressor
│   └── model_metadata.json     # Model specs + performance metrics
│
├── outputs/
│   └── eveflux_report.png      # Training report card
│
└── app/
    └── eveflux_app.jsx         # React interactive dashboard
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/eveflux.git
cd eveflux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the synthetic dataset
python src/build_dataset.py

# 4. Train the models
python src/train_model.py
```

---

## Dataset

All data is **synthetically generated** — no real patient or user data.

| File | Records | Description |
|---|---|---|
| `eveflux_dataset.csv` | 2,745 | Main training set — user × compound exposure records |
| `compound_library.csv` | 45 | INCI compounds with SMILES + RDKit molecular descriptors |
| `user_profiles.csv` | 500 | Synthetic user profiles (age, weight, BSA, skin type, activity) |

**Key features:** MW, logP, HBD, HBA, TPSA, Kp (Potts-Guy), absorbed dose (μg/day), Cmax proxy, half-life

---

## Model performance

| Model | Type | Metric | Score |
|---|---|---|---|
| Metabolism classifier | XGBoost | CV Accuracy | 100%* |
| Half-life regressor | Random Forest | R² | 0.9996 |
| Half-life regressor | Random Forest | MAE | 0.10 h |

*Perfect accuracy reflects that labels were derived from the same rule set — expected at this stage. Performance will drop to a realistic range (~70–85%) once real experimental noise and external validation data are introduced.

---

## Science

- **Dermal permeability:** Potts-Guy equation — `log Kp = 0.71·logP − 0.0061·MW − 6.3`
- **Body surface area:** Du Bois formula — `BSA = 0.007184 × W^0.425 × H^0.725`
- **Face area:** ~3.5% of total BSA
- **Absorption:** Flux × area × contact time × skin type modifier
- **Clearance:** One-compartment model adjusted for hepatic blood flow

---

## Roadmap

- [ ] Expand compound library via PubChem/CosIng API (~25k INCI entries)
- [ ] Ingredient image OCR pipeline (photo → INCI name → compound lookup)
- [ ] User profile input form in dashboard
- [ ] Validation against published experimental absorption data
- [ ] REST API (FastAPI)
- [ ] Multi-product / routine stacking

---

## Disclaimer

EveFlux is a research prototype built on a synthetic dataset. It is not validated against clinical or experimental data. **Not medical advice.** All predictions are illustrative.

---

## Author

**Dr. Joji Marie Teves**
Postdoctoral Researcher · IDIBELL, Barcelona · reNEW, Copenhagen ·
Stem Cells · Endometrial Biology · Biological Data Science
