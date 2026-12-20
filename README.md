# Ensemble Learning - Voting Classifier

ML course assignment: multiclass classification using ensemble learning (voting).

**Dataset:** [Student Stress Factors](https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis) from Kaggle
- 1100 students, 20 features (sleep quality, study load, anxiety, bullying, noise level...)
- target: `stress_level` (0 = low, 1 = medium, 2 = high)

**Models:**
1. Logistic Regression
2. SVM
3. Random Forest
4. Hard Voting (LR + SVM + RF)
5. Soft Voting (LR + SVM + RF)

**Metrics:** Accuracy, Precision, Recall, F1 (macro), confusion matrix, classification report + 5-fold cross validation

## Results

| Model | Test Accuracy | CV Accuracy (5-fold) |
|---|---|---|
| Logistic Regression | 0.8818 | 0.8909 |
| SVM | 0.8773 | 0.8755 |
| Random Forest | 0.8909 | 0.8845 |
| Hard Voting | 0.8864 | 0.8800 |
| Soft Voting | 0.8773 | 0.8891 |

All models are very close (the 3 base models disagree on only 14 of 220 test samples), so voting didn't give a big jump, but it stays close to the best model no matter how the data is split. Final choice: **Soft Voting**.

Notebook on Kaggle: https://www.kaggle.com/code/aishadarweesh/ensemble-learning-voting-student-stress
