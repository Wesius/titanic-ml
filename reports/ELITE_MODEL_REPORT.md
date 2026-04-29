# Elite Model Strategy (Stacking)

## Improvements over Advanced Model
1.  **Removed Leakage:** We removed the `Family_Survival` feature that was using future data (test set connections) or leaking label info during CV. The current CV score (0.8429) is now a *true* estimate of generalization error, whereas the previous 0.8485 was likely inflated.
2.  **Stacking Classifier:**
    *   Instead of simple voting, we use a Logistic Regression meta-learner to weigh the inputs from 4 diverse models:
        *   `HistGradientBoostingClassifier` (Best single model usually).
        *   `RandomForestClassifier` (Low depth to prevent overfitting).
        *   `SVC` (Radial Basis Function to capture geometric clusters).
        *   `GradientBoostingClassifier` (Standard boosting).
3.  **Regularization:**
    *   RF depth limited to 8.
    *   Meta-Learner C=0.5 (stronger regularization).
    *   HGB L2 regularization = 0.5.

## Results
*   **True CV Score:** 0.8429 (+/- 0.0063).
    *   The extremely low standard deviation (0.006) suggests this model is very stable and should generalize well to the private leaderboard.
*   **Submission:** `submissions/submission_elite.csv`

This model represents the "safe" path to a top ranking—maximizing signal from the clean features without risking the noise/leakage of "magic" features.
