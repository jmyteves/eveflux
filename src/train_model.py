"""
EveFlux — ML Model Training
Trains two models:
  1. Metabolism class classifier (fast / moderate / slow)
  2. Half-life regressor (hours)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import json, pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              mean_absolute_error, r2_score)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
# LOAD + PREPROCESS
# ─────────────────────────────────────────────
df = pd.read_csv("/home/claude/eveflux/eveflux_dataset.csv")

# Encode categoricals
le_sex = LabelEncoder()
le_activity = LabelEncoder()
le_skin = LabelEncoder()
le_cat = LabelEncoder()

df["sex_enc"] = le_sex.fit_transform(df["sex"])
df["activity_enc"] = le_activity.fit_transform(df["activity_level"])
df["skin_enc"] = le_skin.fit_transform(df["skin_type"])
df["category_enc"] = le_cat.fit_transform(df["compound_category"])

FEATURES = [
    "age", "bmi", "weight_kg", "height_cm",
    "hepatic_flow_modifier", "skin_absorption_factor",
    "MW", "logP", "HBD", "HBA", "TPSA", "RotBonds",
    "AromaticRings", "RingCount", "Kp_cm_h",
    "absorbed_dose_mg_day", "dose_per_kg_mg", "Cmax_ng_ml",
    "sex_enc", "activity_enc", "skin_enc", "category_enc"
]

X = df[FEATURES].values
y_class = df["metabolism_class"].values
y_reg = df["half_life_h"].values

X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
)

# ─────────────────────────────────────────────
# MODEL 1: CLASSIFIER (XGBoost)
# ─────────────────────────────────────────────
print("Training metabolism class classifier (XGBoost)...")
clf = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, verbosity=0
)
clf.fit(X_train, yc_train)
yc_pred = clf.predict(X_test)
cv_scores = cross_val_score(clf, X, y_class, cv=5, scoring="accuracy")

print(f"\n── Classifier Results ──")
print(f"Test accuracy:     {(yc_pred == yc_test).mean():.3f}")
print(f"CV accuracy (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print(f"\nClassification Report:")
print(classification_report(yc_test, yc_pred,
      target_names=["Fast", "Moderate", "Slow"]))

# ─────────────────────────────────────────────
# MODEL 2: HALF-LIFE REGRESSOR (Random Forest)
# ─────────────────────────────────────────────
print("\nTraining half-life regressor (Random Forest)...")
reg = RandomForestRegressor(n_estimators=200, max_depth=10,
                             min_samples_leaf=3, random_state=42, n_jobs=-1)
reg.fit(X_train, yr_train)
yr_pred = reg.predict(X_test)

print(f"\n── Regressor Results ──")
print(f"MAE:  {mean_absolute_error(yr_test, yr_pred):.2f} hours")
print(f"R²:   {r2_score(yr_test, yr_pred):.3f}")

# ─────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────
feat_imp_clf = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
feat_imp_reg = pd.Series(reg.feature_importances_, index=FEATURES).sort_values(ascending=False)

# ─────────────────────────────────────────────
# VISUALISATION — EveFlux report card
# ─────────────────────────────────────────────
PINK = "#E8A0BF"
DARK = "#2D1B2E"
LAVENDER = "#C8A8D8"
CREAM = "#FAF6F1"
TEAL = "#7EC8C8"
CORAL = "#F4856A"
GREEN = "#8BD5A0"

fig = plt.figure(figsize=(18, 14), facecolor=CREAM)
fig.suptitle("EveFlux  —  Model Training Report", fontsize=22, fontweight="bold",
             color=DARK, y=0.98, fontfamily="DejaVu Sans")
fig.text(0.5, 0.955, "A machine-learning engine to predict how your body processes cosmetic chemicals — personalised to you",
         ha="center", fontsize=10, color="#666", style="italic")

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35,
                       top=0.93, bottom=0.05, left=0.06, right=0.97)

# ── Panel 1: Confusion Matrix ──
ax1 = fig.add_subplot(gs[0, 0])
cm = confusion_matrix(yc_test, yc_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu",
            xticklabels=["Fast", "Moderate", "Slow"],
            yticklabels=["Fast", "Moderate", "Slow"],
            ax=ax1, linewidths=0.5, cbar=False)
ax1.set_title("Confusion Matrix\nMetabolism Class", fontsize=11, fontweight="bold", color=DARK)
ax1.set_xlabel("Predicted", fontsize=9); ax1.set_ylabel("Actual", fontsize=9)
ax1.tick_params(labelsize=8)

# ── Panel 2: CV Accuracy bars ──
ax2 = fig.add_subplot(gs[0, 1])
colours = [PINK if s >= cv_scores.mean() else LAVENDER for s in cv_scores]
ax2.bar(range(1, 6), cv_scores, color=colours, edgecolor=DARK, linewidth=0.8)
ax2.axhline(cv_scores.mean(), color=CORAL, linestyle="--", lw=1.5,
            label=f"Mean: {cv_scores.mean():.3f}")
ax2.set_ylim(0.5, 1.0)
ax2.set_title("5-Fold Cross-Validation\nAccuracy", fontsize=11, fontweight="bold", color=DARK)
ax2.set_xlabel("Fold", fontsize=9); ax2.set_ylabel("Accuracy", fontsize=9)
ax2.tick_params(labelsize=8)
ax2.legend(fontsize=8)
ax2.set_facecolor(CREAM)

# ── Panel 3: Regressor scatter ──
ax3 = fig.add_subplot(gs[0, 2])
ax3.scatter(yr_test, yr_pred, alpha=0.35, s=15, color=TEAL, edgecolors="none")
lims = [min(yr_test.min(), yr_pred.min()), max(yr_test.max(), yr_pred.max())]
ax3.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
ax3.set_title(f"Half-Life Regression\nMAE={mean_absolute_error(yr_test,yr_pred):.2f}h  R²={r2_score(yr_test,yr_pred):.3f}",
              fontsize=11, fontweight="bold", color=DARK)
ax3.set_xlabel("True half-life (h)", fontsize=9); ax3.set_ylabel("Predicted (h)", fontsize=9)
ax3.tick_params(labelsize=8)
ax3.legend(fontsize=8)
ax3.set_facecolor(CREAM)

# ── Panel 4: Top features — classifier ──
ax4 = fig.add_subplot(gs[1, :2])
top_clf = feat_imp_clf.head(12)
colors_clf = [PINK if v > top_clf.median() else LAVENDER for v in top_clf]
ax4.barh(top_clf.index[::-1], top_clf.values[::-1],
         color=colors_clf[::-1], edgecolor=DARK, linewidth=0.5)
ax4.set_title("Top Feature Importances — Classifier", fontsize=11, fontweight="bold", color=DARK)
ax4.set_xlabel("Importance", fontsize=9)
ax4.tick_params(labelsize=8)
ax4.set_facecolor(CREAM)

# ── Panel 5: Class distribution pie ──
ax5 = fig.add_subplot(gs[1, 2])
class_counts = pd.Series(y_class).value_counts().sort_index()
ax5.pie(class_counts, labels=["Fast", "Moderate", "Slow"],
        colors=[GREEN, PINK, CORAL],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 9}, wedgeprops={"edgecolor": DARK, "linewidth": 0.8})
ax5.set_title("Dataset\nClass Balance", fontsize=11, fontweight="bold", color=DARK)

# ── Panel 6: Metabolism class by compound category ──
ax6 = fig.add_subplot(gs[2, :2])
cat_class = df.groupby(["compound_category", "metabolism_class"]).size().unstack(fill_value=0)
cat_class.columns = ["Fast", "Moderate", "Slow"]
cat_class.plot(kind="bar", ax=ax6, color=[GREEN, PINK, CORAL],
               edgecolor=DARK, linewidth=0.5, width=0.7)
ax6.set_title("Metabolism Class by Compound Category", fontsize=11, fontweight="bold", color=DARK)
ax6.set_xlabel(""); ax6.set_ylabel("Count", fontsize=9)
ax6.tick_params(axis="x", rotation=30, labelsize=8)
ax6.tick_params(axis="y", labelsize=8)
ax6.legend(fontsize=8, title="Class", title_fontsize=8)
ax6.set_facecolor(CREAM)

# ── Panel 7: Model summary stats ──
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis("off")
summary = [
    ("Dataset", ""),
    (f"  Records", f"{len(df):,}"),
    (f"  Compounds", "45 INCI"),
    (f"  Users", "500 synthetic"),
    (f"  Features", str(len(FEATURES))),
    ("", ""),
    ("Classifier (XGBoost)", ""),
    (f"  Test accuracy", f"{(yc_pred==yc_test).mean():.1%}"),
    (f"  CV accuracy", f"{cv_scores.mean():.1%} ± {cv_scores.std():.1%}"),
    ("", ""),
    ("Regressor (RF)", ""),
    (f"  MAE", f"{mean_absolute_error(yr_test, yr_pred):.2f} h"),
    (f"  R²", f"{r2_score(yr_test, yr_pred):.3f}"),
]
y_pos = 0.98
for label, val in summary:
    weight = "bold" if not label.startswith("  ") and label else "normal"
    color = DARK if not label.startswith("  ") else "#444"
    ax7.text(0.05, y_pos, label, transform=ax7.transAxes,
             fontsize=8.5, color=color, fontweight=weight, va="top")
    if val:
        ax7.text(0.72, y_pos, val, transform=ax7.transAxes,
                 fontsize=8.5, color=CORAL, fontweight="bold", va="top")
    y_pos -= 0.075

ax7.set_title("Summary", fontsize=11, fontweight="bold", color=DARK, pad=8)
rect = plt.Rectangle((0, 0), 1, 1, transform=ax7.transAxes,
                      fill=True, facecolor="#F0E8F5", edgecolor=LAVENDER, linewidth=1.5)
ax7.add_patch(rect)

plt.savefig("/home/claude/eveflux/eveflux_report.png", dpi=150, bbox_inches="tight",
            facecolor=CREAM)
print("\n✅ Report card saved.")

# ─────────────────────────────────────────────
# SAVE MODELS + METADATA
# ─────────────────────────────────────────────
with open("/home/claude/eveflux/clf_model.pkl", "wb") as f:
    pickle.dump(clf, f)
with open("/home/claude/eveflux/reg_model.pkl", "wb") as f:
    pickle.dump(reg, f)

meta = {
    "project": "EveFlux",
    "version": "0.1.0",
    "description": "A machine-learning engine to predict and estimate how your body processes the chemicals in your skincare — personalised to you.",
    "features": FEATURES,
    "classifier": {"type": "XGBoostClassifier", "targets": ["fast", "moderate", "slow"],
                   "test_accuracy": round((yc_pred == yc_test).mean(), 4),
                   "cv_accuracy_mean": round(cv_scores.mean(), 4)},
    "regressor": {"type": "RandomForestRegressor", "target": "half_life_hours",
                  "MAE_hours": round(mean_absolute_error(yr_test, yr_pred), 3),
                  "R2": round(r2_score(yr_test, yr_pred), 4)},
    "dataset": {"n_records": len(df), "n_compounds": 45, "n_users": 500}
}
with open("/home/claude/eveflux/model_metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\n✅ Models + metadata saved.")
print(json.dumps(meta, indent=2))
