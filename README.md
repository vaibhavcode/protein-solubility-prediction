# Protein Solubility Prediction in E. coli (Soluble vs Insoluble)

## Problem
Predict whether a protein will be soluble or insoluble when made in E. coli, so
failed expression experiments can be avoided. This is **binary classification**
(supervised learning: we train on proteins whose answer is already known).

## Dataset
**eSOL** (Niwa et al., 2009, PNAS): 3,148 real E. coli proteins, each with an
experimentally measured solubility %.
Source used: https://github.com/xiaomizhou616/protein_solubility (`solubility2.csv`)
Original database: https://www.tanpaku.org/tp-esol/

- Columns: gene name, solubility %, amino acid sequence
- Label: solubility >= 30% -> **Soluble**, otherwise **Insoluble** (common cutoff in the literature)
- After removing 22 duplicate sequences: 3,126 proteins (1,927 soluble / 1,199 insoluble)

## Features (26, computed from the sequence with Biopython)
| Type | Features |
|---|---|
| Amino acid composition | % of each of the 20 amino acids |
| Molecular weight | mass of the protein |
| Isoelectric point (pI) | pH at which the protein has zero net charge |
| Hydrophobicity index | GRAVY score (how "water-hating" the protein is) |
| Others | length, aromaticity, instability index |

## Method
1. Load data and create the Soluble/Insoluble label
2. Compute the 26 features from each sequence
3. Split 80% train / 20% test (stratified, so class ratio is kept)
4. Train **Logistic Regression** (simple baseline) and **Random Forest** (main model)
5. Evaluate on the unseen 20% test set

**Random Forest in one line:** many decision trees each vote on the answer; the majority wins.
It handles many features well and shows which features matter most.

## Results (test set, 625 proteins)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.714 | 0.742 | 0.821 | 0.780 | 0.774 |
| **Random Forest** | **0.732** | 0.762 | 0.821 | 0.791 | **0.799** |

Most important features: isoelectric point, molecular weight, lysine (K) content, length.
Plot: `results.png` (confusion matrix + feature importance).

## Metrics in plain words
- **Accuracy**: % of proteins classified correctly
- **Precision**: of proteins predicted Soluble, how many truly are
- **Recall**: of truly Soluble proteins, how many we found
- **F1**: balance of precision and recall
- **ROC-AUC**: how well the model ranks soluble above insoluble (0.5 = random, 1.0 = perfect)

## Limitations (say this to the prof, it shows understanding)
- Only sequence-based features are used; real solubility also depends on temperature, expression conditions, etc.
- eSOL is cell-free expression of E. coli proteins only; results may not transfer to other organisms.
- ~73% accuracy is in line with published sequence-based models on this dataset.

## Run
```
pip install biopython scikit-learn pandas matplotlib
python solubility_model.py
```
