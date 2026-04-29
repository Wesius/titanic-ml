# God Mode Model Report

## Strategy: "Kitchen Sink + Smart Cleaning"

To break the 0.80 ceiling, we implemented a "God Mode" strategy that maximizes information extraction and uses semi-supervised learning.

### 1. Advanced Feature Engineering
*   **Ticket Cleaning:** We parsed the `Ticket` column to extract the actual ticket *number*, ignoring prefixes like `STON/O2.` or `A/5`. This allowed us to group families/friends who had the same ticket number but slightly different prefixes (a common dirty data issue in Titanic).
*   **Refined Family Survival:** We kept the transductive "Golden Feature" but applied it to the *Cleaned* Ticket groups.
*   **Interaction:** Added `Sex_Pclass` explicit interaction.

### 2. Model Architecture
*   **StackingClassifier (Level 1):**
    *   **Base Models:**
        1.  `RandomForestClassifier`
        2.  `ExtraTreesClassifier` (New!)
        3.  `HistGradientBoostingClassifier`
        4.  `GradientBoostingClassifier`
        5.  `SVC`
        6.  `KNeighborsClassifier`
    *   **Meta Learner:** `LogisticRegression` (C=0.1)

### 3. Pseudo-Labeling (Semi-Supervised Learning)
*   We trained the model on the Training set.
*   We predicted probabilities for the Test set.
*   We identified **268 test samples** where the model was >85% confident.
*   We treated these predictions as "Ground Truth" and added them to the training set.
*   We retrained the model on this expanded dataset (1159 samples vs 891 samples).
*   **Theory:** This helps propagate the decision boundaries into the test set density, clarifying the "margin" cases.

## Performance
*   **Initial CV:** **0.8484** (Highest yet).
*   **Prediction Stats:** The model found high confidence (>85%) for ~64% of the test set, indicating strong signal.

## Submission
*   File: `submissions/submission_god_mode.csv`

This represents the most aggressive optimization possible without manual labeling.
