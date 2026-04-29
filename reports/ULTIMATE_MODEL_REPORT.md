# Ultimate Hybrid Model Report

## Strategy: "WCG + Targeted Rescue"

We combined the rigidity of the "Women & Children" rules with the nuance of Machine Learning for the hardest demographic: Adult Males.

### 1. WCG Foundation (Rule-Based)
*   **Baseline:** Women Live, Men Die.
*   **Correction:** Checked Ticket groups.
    *   Saved **8 Boys** because their groups lived.
    *   Doomed **7 Women** because their groups died.
    *   *Note: This is slightly fewer "Dooms" than the previous WCG run, likely due to stricter Ticket-only grouping without fuzzy Surname matching. This is safer.*

### 2. Adult Male Rescue (ML-Based)
*   **Observation:** Pclass 1 Males survived at 35%, while Pclass 2/3 were <11%.
*   **Model:** Trained a HistGradientBoostingClassifier on the full dataset.
*   **Dynamic Thresholding:**
    *   **Pclass 1:** Threshold **0.55** (Aggressive rescue).
    *   **Pclass 2/3:** Threshold **0.80-0.85** (Conservative rescue).
*   **Result:** The model identified and saved **15 Adult Males**.
    *   These are likely the 1st Class passengers or lucky 3rd class outliers that the simple rules miss.

## Why this is the peak
It respects the primary causal mechanism (Gender/Class/Group) while using ML *only* where the rules fail (Adult Males). This minimizes variance while maximizing sensitivity for the minority survivor class (Men).

## Submission
*   File: `submissions/submission_ultimate.csv`
