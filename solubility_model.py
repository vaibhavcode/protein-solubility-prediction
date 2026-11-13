"""
Protein Solubility Prediction (E. coli) - Soluble vs Insoluble
Dataset: eSOL (Niwa et al., 2009) - 3,148 E. coli proteins with measured solubility %
Model:   Random Forest classifier (Logistic Regression used as a simple baseline)
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv("esol_dataset.csv", index_col=0)
df.columns = ["gene", "solubility", "sequence"]
df = df.drop_duplicates(subset="sequence")          # remove repeated proteins

# Label: solubility >= 30% -> Soluble (1), else Insoluble (0)  (standard eSOL cutoff)
df["label"] = (df["solubility"] >= 30).astype(int)
print(f"Proteins: {len(df)} | Soluble: {df.label.sum()} | Insoluble: {(df.label == 0).sum()}")

# ---------------------------------------------------------------
# 2. FEATURES (all computed from the amino acid sequence)
# ---------------------------------------------------------------
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

def extract_features(seq):
    p = ProteinAnalysis(seq)
    f = {f"aa_{a}": seq.count(a) / len(seq) for a in AMINO_ACIDS}   # 20 amino acid composition values
    f["length"] = len(seq)
    f["molecular_weight"] = p.molecular_weight()
    f["isoelectric_point"] = p.isoelectric_point()   # pI
    f["hydrophobicity"] = p.gravy()                  # GRAVY hydrophobicity index
    f["aromaticity"] = p.aromaticity()
    f["instability_index"] = p.instability_index()
    return f

X = pd.DataFrame([extract_features(s) for s in df["sequence"]])
y = df["label"].values
print(f"Features per protein: {X.shape[1]}")

# ---------------------------------------------------------------
# 3. TRAIN / TEST SPLIT (80% train, 20% test)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------------------------------------------
# 4. MODELS
# ---------------------------------------------------------------
models = {
    "Logistic Regression (baseline)": make_pipeline(StandardScaler(),
                                                    LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    }

print("\n=== TEST SET RESULTS ===")
print(pd.DataFrame(results).T.round(3).to_string())

# ---------------------------------------------------------------
# 5. PLOTS (confusion matrix + top features of the Random Forest)
# ---------------------------------------------------------------
rf = models["Random Forest"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay(confusion_matrix(y_test, rf.predict(X_test)),
                       display_labels=["Insoluble", "Soluble"]).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Random Forest - Confusion Matrix")

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
imp.plot.barh(ax=ax[1], color="steelblue")
ax[1].set_title("Top 10 Most Important Features")
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("\nTop features:", list(imp.index[::-1][:5]))
print("Saved plot: results.png")

# ---------------------------------------------------------------
# 6. PREDICT A NEW PROTEIN
# ---------------------------------------------------------------
def predict_protein(sequence):
    feats = pd.DataFrame([extract_features(sequence.strip().upper())])
    p = rf.predict_proba(feats)[0, 1]
    return ("Soluble" if p >= 0.5 else "Insoluble"), p

example = df.iloc[0]["sequence"]
label, prob = predict_protein(example)
print(f"\nExample ({df.iloc[0]['gene']}): predicted {label} (P(soluble)={prob:.2f}), "
      f"actual solubility = {df.iloc[0]['solubility']}%")
