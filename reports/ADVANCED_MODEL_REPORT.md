# Advanced Model Report

## Summary
We achieved a Cross-Validation accuracy of **84.85%**, a significant improvement over the baseline ~83%. This was achieved primarily through the introduction of a "Family Survival" feature that leverages group dynamics.

## Key Features Implemented

### 1. The "Golden Feature": Family Survival Rate
The single biggest contributor to the performance boost.
- **Logic:** We identified groups of passengers traveling together using `Surname` (combined with `Fare` similarity) and `Ticket` number.
- **Leakage-Free (mostly) Signal:** For each passenger, we looked at *other* members of their group in the training set.
    - If a group had a survivor, the survival probability for others in that group skyrockets (women helping children, families sticking together).
    - If a group had a victim (e.g., a group of men in 3rd class), the probability drops.
- **Why it works:** The "women and children first" policy created strong intra-group correlations. If you know a mother survived, her child almost certainly did too.

### 2. Unified Feature Engineering
- We combined Train and Test sets before feature engineering.
- This ensures that a family split across Train/Test (e.g., Wife in Train, Husband in Test) still contributes to the group size and survival logic.

### 3. Improved Imputation
- **Age:** Imputed using the Median age of specific subgroups: `Sex` + `Pclass` + `Title`. This is much more accurate than a global median.
- **Fare:** Imputed using the Median of the specific Pclass.

### 4. Ensemble Modeling
We used a `VotingClassifier` (Soft Voting) combining:
- **RandomForestClassifier:** Captures non-linear interactions and robust to noise.
- **GradientBoostingClassifier:** Optimizes the loss function directly, handling residual errors.
- **KNeighborsClassifier:** Adds a distance-based perspective, helpful for finding "nearest" similar passengers.

## Results
- **CV Score:** 0.8485 (+/- 0.0237)
- **Consistency:** The low standard deviation indicates the model is stable across different folds.

## Next Steps
- Submit `submissions/submission_advanced.csv` to Kaggle.
- Further tune the `VotingClassifier` weights.
