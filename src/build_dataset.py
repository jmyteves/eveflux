"""
EveFlux — Dataset Generator
A machine-learning engine to predict and estimate how your body processes
the chemicals in your skincare — personalised to you.

Phase 1: Synthetic dataset generation
Phase 2: Baseline ML model training
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import warnings
warnings.filterwarnings("ignore")
import json

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. COSMETIC COMPOUND LIBRARY
#    Real INCI names + SMILES for common cosmetic ingredients
# ─────────────────────────────────────────────
COSMETIC_COMPOUNDS = [
    # Humectants / moisturisers
    ("Glycerin", "OCC(O)CO", "humectant"),
    ("Hyaluronic Acid", "OC[C@@H]1OC(O)[C@H](NC(C)=O)[C@@H](O)[C@H]1O", "humectant"),
    ("Propylene Glycol", "CC(O)CO", "humectant"),
    ("Butylene Glycol", "CCC(O)CO", "humectant"),
    ("Urea", "NC(N)=O", "humectant"),
    ("Sorbitol", "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", "humectant"),
    ("Panthenol", "OCC(C)(CO)C(=O)NCCC(O)=O", "humectant"),

    # Emollients / occlusives
    ("Squalane", "CC(C)CCCC(C)CCCC(C)CCCC(C)CCC=C(C)C", "emollient"),
    ("Dimethicone", "C[Si](C)(C)O[Si](C)(C)C", "emollient"),
    ("Cetyl Alcohol", "CCCCCCCCCCCCCCCCO", "emollient"),
    ("Stearic Acid", "CCCCCCCCCCCCCCCCCC(O)=O", "emollient"),
    ("Caprylic/Capric Triglyceride", "CCCCCCCC(=O)OCC(COC(=O)CCCCCCCC)OC(=O)CCCCCCCC", "emollient"),
    ("Isopropyl Myristate", "CCCCCCCCCCCCCC(=O)OC(C)C", "emollient"),
    ("Jojoba Oil (Simmondsin)", "CCCCCCCCCCCCCCCCCC(=O)OCC=CCCCCCCCCCCCCCCCCC", "emollient"),

    # UV filters / sunscreen actives
    ("Oxybenzone", "OC1=CC(=CC=C1)C(=O)C1=CC=CC=C1OC", "UV_filter"),
    ("Octinoxate", "CCCCC(CC)COC(=O)C=CC1=CC=C(OC)C=C1", "UV_filter"),
    ("Avobenzone", "CC(C)(C)C1=CC(=O)C=C(C=CC2=CC=C(OC)C=C2)C1=O", "UV_filter"),
    ("Homosalate", "CC1CCC(C(C)C)C(OC(=O)C2=CC=CC=C2O)C1", "UV_filter"),
    ("Octocrylene", "CCCCC(CC)COC(=O)C(=CC1=CC=CC=C1)C#N", "UV_filter"),

    # Preservatives
    ("Methylparaben", "COC(=O)C1=CC=C(O)C=C1", "preservative"),
    ("Propylparaben", "CCCOC(=O)C1=CC=C(O)C=C1", "preservative"),
    ("Phenoxyethanol", "OCC OC1=CC=CC=C1", "preservative"),
    ("Benzyl Alcohol", "OCC1=CC=CC=C1", "preservative"),
    ("Sodium Benzoate", "OC(=O)C1=CC=CC=C1", "preservative"),

    # Actives
    ("Retinol", "OC/C=C(/C=C/C1=C(C)CCCC1(C)C)\\C", "active"),
    ("Niacinamide", "NC(=O)C1=CC=CN=C1", "active"),
    ("Ascorbic Acid", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O", "active"),
    ("Salicylic Acid", "OC(=O)C1=CC=CC=C1O", "active"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "active"),
    ("Kojic Acid", "OCC1=CC(=O)C(O)=CO1", "active"),
    ("Alpha Arbutin", "OC[C@H]1O[C@@H](OC2=CC=C(O)C=C2)[C@H](O)[C@@H](O)[C@@H]1O", "active"),
    ("Azelaic Acid", "OC(=O)CCCCCCCC(O)=O", "active"),
    ("Tranexamic Acid", "NC1CCC(CC(O)=O)CC1", "active"),
    ("Resveratrol", "OC1=CC=C(C=CC2=CC(O)=CC(O)=C2)C=C1", "active"),

    # Fragrances (common allergens)
    ("Limonene", "CC1=CCC(=CC1)C(C)=C", "fragrance"),
    ("Linalool", "CC(C)=CCCC(C)(O)C=C", "fragrance"),
    ("Geraniol", "CC(C)=CCC/C(C)=C/CO", "fragrance"),
    ("Eugenol", "CC(=C)CCC1=CC=C(O)C(OC)=C1", "fragrance"),
    ("Benzyl Benzoate", "O=C(OCc1ccccc1)c1ccccc1", "fragrance"),
    ("Citronellol", "CC(CCCO)CCC=C(C)C", "fragrance"),

    # Surfactants / cleansers
    ("Sodium Lauryl Sulfate", "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]", "surfactant"),
    ("Cocamidopropyl Betaine", "CCCCCCCCCCCC(=O)NCC(=O)[O-]", "surfactant"),
    ("Lauryl Glucoside", "CCCCCCCCCCCCO[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O", "surfactant"),

    # Peptides (simplified)
    ("Palmitoyl Pentapeptide-4", "CCCCCCCCCCCCCCCC(=O)NCCCC[C@@H](N)C(=O)O", "peptide"),
    ("Acetyl Hexapeptide-3", "CC(=O)NCCCC[C@@H](N)C(=O)O", "peptide"),
]

def smiles_to_descriptors(smiles):
    """Compute key molecular descriptors from SMILES using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return {
            "MW": Descriptors.MolWt(mol),
            "logP": Descriptors.MolLogP(mol),
            "HBD": rdMolDescriptors.CalcNumHBD(mol),   # H-bond donors
            "HBA": rdMolDescriptors.CalcNumHBA(mol),   # H-bond acceptors
            "TPSA": Descriptors.TPSA(mol),             # topological polar surface area
            "RotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "RingCount": rdMolDescriptors.CalcNumRings(mol),
        }
    except Exception:
        return None

def potts_guy_permeability(logP, MW):
    """
    Potts-Guy equation for skin permeability coefficient (Kp, cm/h).
    log Kp = 0.71*logP - 0.0061*MW - 6.3
    """
    log_kp = 0.71 * logP - 0.0061 * MW - 6.3
    return 10 ** log_kp  # cm/h

def estimate_metabolism_class(logP, MW, TPSA, HBD, category):
    """
    Rule-based synthetic metabolism label.
    Combines Lipinski-like rules with category knowledge.
    Returns: half_life_hours (float), metabolism_class (0=fast, 1=moderate, 2=slow)
    """
    # Base score
    score = 0

    # logP: moderate (1-3) favours hepatic metabolism
    if 1 <= logP <= 3:
        score += 2
    elif logP > 4:
        score += 1  # more lipophilic → slower clearance

    # MW: larger molecules slower metabolism
    if MW < 200:
        score += 2
    elif MW < 400:
        score += 1
    else:
        score += 0  # large molecules slower

    # TPSA: high TPSA = poor absorption = faster apparent clearance
    if TPSA > 120:
        score -= 1

    # Category adjustments
    cat_modifiers = {
        "UV_filter": -1,   # UV filters persist — slower metabolism
        "fragrance": +1,   # fragrances metabolised quickly
        "preservative": +1,
        "active": 0,
        "humectant": +2,   # mostly stay in skin / renal excretion
        "emollient": -1,
        "surfactant": +1,
        "peptide": -2,     # peptides slow to metabolise systemically
    }
    score += cat_modifiers.get(category, 0)

    # Map score → half-life and class
    if score >= 4:
        hl = np.random.normal(2.5, 0.8)    # fast: ~2.5h
        cls = 0
    elif score >= 2:
        hl = np.random.normal(8.0, 2.0)    # moderate: ~8h
        cls = 1
    else:
        hl = np.random.normal(24.0, 6.0)   # slow: ~24h
        cls = 2

    return max(0.5, hl), cls

# ─────────────────────────────────────────────
# 2. BUILD COMPOUND DATAFRAME
# ─────────────────────────────────────────────
print("Building compound library...")
compound_rows = []
for name, smiles, category in COSMETIC_COMPOUNDS:
    descs = smiles_to_descriptors(smiles)
    if descs is None:
        continue
    kp = potts_guy_permeability(descs["logP"], descs["MW"])
    hl, cls = estimate_metabolism_class(
        descs["logP"], descs["MW"], descs["TPSA"], descs["HBD"], category
    )
    row = {"compound_name": name, "category": category, "SMILES": smiles, **descs,
           "Kp_cm_h": kp, "half_life_h": hl, "metabolism_class": cls}
    compound_rows.append(row)

compounds_df = pd.DataFrame(compound_rows)
print(f"  → {len(compounds_df)} compounds with descriptors")

# ─────────────────────────────────────────────
# 3. SYNTHETIC USER PROFILES
# ─────────────────────────────────────────────
print("Generating synthetic user profiles...")

N_USERS = 500

def du_bois_bsa(weight_kg, height_cm):
    """Du Bois formula: Body Surface Area (m²)"""
    return 0.007184 * (weight_kg ** 0.425) * (height_cm ** 0.725)

def generate_users(n):
    sex = np.random.choice(["F", "M"], size=n, p=[0.78, 0.22])  # cosmetic users skew female
    age = np.random.normal(32, 10, n).clip(18, 70).astype(int)

    # Height/weight by sex
    height = np.where(sex == "F",
                      np.random.normal(163, 7, n),
                      np.random.normal(176, 8, n)).clip(145, 200)
    weight = np.where(sex == "F",
                      np.random.normal(65, 12, n),
                      np.random.normal(78, 14, n)).clip(45, 130)

    bmi = weight / (height / 100) ** 2
    bsa = du_bois_bsa(weight, height)
    face_bsa = bsa * 0.035  # face ≈ 3.5% of total BSA

    activity = np.random.choice(["sedentary", "light", "moderate", "active"], n,
                                 p=[0.25, 0.35, 0.25, 0.15])
    # Activity → hepatic blood flow modifier
    hbf_modifier = {"sedentary": 0.85, "light": 1.0, "moderate": 1.1, "active": 1.2}
    hbf = np.array([hbf_modifier[a] for a in activity])

    skin_type = np.random.choice(["dry", "normal", "oily", "combo"], n,
                                  p=[0.20, 0.35, 0.25, 0.20])
    # Skin type → absorption modifier
    skin_mod = {"dry": 1.15, "normal": 1.0, "oily": 0.85, "combo": 0.95}
    skin_factor = np.array([skin_mod[s] for s in skin_type])

    return pd.DataFrame({
        "user_id": [f"USR_{i:04d}" for i in range(n)],
        "sex": sex, "age": age, "height_cm": height.round(1),
        "weight_kg": weight.round(1), "bmi": bmi.round(1), "bsa_m2": bsa.round(3),
        "face_bsa_m2": face_bsa.round(4),
        "activity_level": activity,
        "hepatic_flow_modifier": hbf.round(2),
        "skin_type": skin_type,
        "skin_absorption_factor": skin_factor.round(2),
    })

users_df = generate_users(N_USERS)
print(f"  → {len(users_df)} synthetic users")

# ─────────────────────────────────────────────
# 4. USAGE + EXPOSURE ESTIMATION
# ─────────────────────────────────────────────
print("Computing dermal exposure and absorbed doses...")

USAGE_AMOUNTS = {
    "pea_am": 0.3,   # grams, morning application
    "pea_pm": 0.3,   # grams, evening application
}
PRODUCT_CONC = 0.05  # assume compound is 5% of formulation (typical)
APPLICATIONS_PER_DAY = 2

rows = []
n_compounds = len(compounds_df)

for _, user in users_df.iterrows():
    # Sample 3–8 compounds per user (their skincare routine)
    routine = compounds_df.sample(n=np.random.randint(3, 9))
    for _, cpd in routine.iterrows():
        # Dose per application (mg)
        dose_per_app_g = USAGE_AMOUNTS["pea_am"] * PRODUCT_CONC
        dose_per_app_mg = dose_per_app_g * 1000

        # Absorbed dose via Potts-Guy (flux × area × time)
        # flux = Kp (cm/h) × concentration (mg/cm²)
        face_area_cm2 = user["face_bsa_m2"] * 10000
        conc_on_skin = dose_per_app_mg / face_area_cm2  # mg/cm²
        flux = cpd["Kp_cm_h"] * conc_on_skin  # mg/cm²/h
        absorbed_mg_per_day = flux * face_area_cm2 * 8 * APPLICATIONS_PER_DAY  # 8h contact
        absorbed_mg_per_day *= user["skin_absorption_factor"]

        # Body weight normalised dose
        dose_per_kg = absorbed_mg_per_day / user["weight_kg"]

        # Estimated plasma Cmax proxy (simplified one-compartment)
        # Vd assumed 0.6 L/kg; F (bioavailability) from logP approximation
        F = min(0.9, max(0.05, 0.1 * cpd["logP"] + 0.2))
        Vd = 0.6 * user["weight_kg"]
        Cmax_ng_ml = (absorbed_mg_per_day * F * 1e6) / Vd  # convert mg → ng

        # Clearance modifier from user hepatic flow + activity
        adjusted_hl = cpd["half_life_h"] / user["hepatic_flow_modifier"]

        rows.append({
            # identifiers
            "user_id": user["user_id"],
            "compound_name": cpd["compound_name"],
            "compound_category": cpd["category"],
            # user features
            "sex": user["sex"],
            "age": user["age"],
            "bmi": user["bmi"],
            "weight_kg": user["weight_kg"],
            "height_cm": user["height_cm"],
            "activity_level": user["activity_level"],
            "skin_type": user["skin_type"],
            "hepatic_flow_modifier": user["hepatic_flow_modifier"],
            "skin_absorption_factor": user["skin_absorption_factor"],
            # compound features
            "MW": cpd["MW"],
            "logP": cpd["logP"],
            "HBD": cpd["HBD"],
            "HBA": cpd["HBA"],
            "TPSA": cpd["TPSA"],
            "RotBonds": cpd["RotBonds"],
            "AromaticRings": cpd["AromaticRings"],
            "RingCount": cpd["RingCount"],
            "Kp_cm_h": cpd["Kp_cm_h"],
            # derived exposure
            "absorbed_dose_mg_day": round(absorbed_mg_per_day, 6),
            "dose_per_kg_mg": round(dose_per_kg, 6),
            "Cmax_ng_ml": round(Cmax_ng_ml, 4),
            # targets
            "half_life_h": round(adjusted_hl, 2),
            "metabolism_class": cpd["metabolism_class"],  # 0=fast, 1=moderate, 2=slow
        })

df = pd.DataFrame(rows)
print(f"  → {len(df)} exposure records generated")

# ─────────────────────────────────────────────
# 5. SAVE DATASET
# ─────────────────────────────────────────────
df.to_csv("/home/claude/eveflux/eveflux_dataset.csv", index=False)
compounds_df.to_csv("/home/claude/eveflux/compound_library.csv", index=False)
users_df.to_csv("/home/claude/eveflux/user_profiles.csv", index=False)
print(f"\n✅ Dataset saved: {len(df)} rows × {len(df.columns)} columns")
print(f"   Metabolism class distribution:\n{df['metabolism_class'].value_counts().sort_index().rename({0:'fast',1:'moderate',2:'slow'}).to_string()}")
