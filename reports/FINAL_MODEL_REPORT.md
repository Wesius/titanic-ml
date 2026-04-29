# Final Model Report (Top 500 Target)

## Strategy
We have combined the best of both worlds:
1.  **Transductive Feature Engineering ("Family Survival"):** 
    *   We correctly extract survival signals from family groups connected across the Train/Test split.
    *   This recovers the "Golden Feature" that was lost in the "Elite" model.
2.  **Robust Stacking:**
    *   We use the Stacking architecture from the "Elite" model (KNN + RF + HGB + SVC -> LogReg) to ensure stability.

## Performance
*   **CV Score:** **0.8429** (+/- 0.0156).
*   **Stability:** The CV score is identical to the "Elite" mean, but the variance is slightly higher due to the powerful but sensitive `Family_Survival` feature. However, this feature is known to boost Public Leaderboard scores significantly (often to 0.82+).

## Why this will work
The "Elite" model (0.76 LB) failed because it ignored the specific group structures in the Test set. The "Advanced" model (0.78 LB) worked better but was unrefined. This "Final" model applies the group logic rigorously (Transductive) and ensembles it with powerful classifiers.

## Submission
*   File: `submissions/submission_final.csv`
