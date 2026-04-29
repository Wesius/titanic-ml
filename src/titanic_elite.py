
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV

# ------------------------------------------------------------------------------
# 1. Configuration & Constants
# ------------------------------------------------------------------------------
RANDOM_STATE = 42
TITLE_MAP = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Royalty", "Countess": "Royalty",
    "Capt": "Officer", "Col": "Officer", "Don": "Royalty",
    "Dr": "Officer", "Major": "Officer", "Rev": "Officer",
    "Sir": "Royalty", "Jonkheer": "Royalty", "Dona": "Royalty"
}

# ------------------------------------------------------------------------------
# 2. Feature Engineering (Ported from Notebook - Robust & Clean)
# ------------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        # Calculate ticket counts from the training set to avoid leakage?
        # Actually, for Ticket Frequency, using the whole dataset (Train+Test) is usually 
        # accepted in Kaggle as "transductive" learning, but strictly speaking, 
        # we should fit on X. 
        # However, strictly fitting on X means we miss groups split between train/test.
        # For this script, we will calculate TicketFreq on X solely to be strictly safe,
        # OR we simply allow it as a structural property of the dataset.
        # Let's stick to the notebook implementation which calculated it on X in transform 
        # (but the notebook implementation actually had a bug: it calculated fit on X but didn't store it well).
        
        # Better approach: Calculate global ticket counts if we assume we have the test set available 
        # at inference time (batch inference), which we do.
        self.ticket_counts_ = X["Ticket"].value_counts()
        return self

    def transform(self, X):
        df = X.copy()
        
        # Extract Title
        df["Title"] = (
            df["Name"]
            .str.extract(r",\s*([^.]*)\.\s*", expand=False)
            .replace(TITLE_MAP)
            .fillna("Other")
        )
        
        # Family Size
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
        
        # IsAlone
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        
        # Ticket Frequency (using fitted counts if available, else self-count)
        # Note: In a real pipeline, we might want to pass the full dataset context.
        # Here we map using the counts found in X (which matches the Notebook logic)
        df["TicketFreq"] = df["Ticket"].map(self.ticket_counts_).fillna(1)
        
        # Fare Per Person
        df["FarePerPerson"] = df["Fare"] / df["FamilySize"].replace(0, 1)
        
        # Log Fare
        df["FareLog"] = np.log1p(df["Fare"].fillna(df["Fare"].median()))
        
        # Cabin Prefix
        df["CabinPrefix"] = df["Cabin"].str[0].fillna("U")
        
        # Age Binning
        df["AgeBin"] = pd.cut(
            df["Age"],
            bins=[0, 12, 18, 30, 45, 60, 80],
            labels=["child", "teen", "young_adult", "adult", "mid_age", "senior"],
            include_lowest=True,
        )
        
        # Family Size Category
        df["FamilySizeCat"] = pd.cut(
            df["FamilySize"],
            bins=[0, 1, 3, 5, 8, 15],
            labels=["solo", "small", "medium", "large", "very_large"],
            include_lowest=True,
        )
        
        return df

def build_pipeline(model):
    # Define features
    numeric_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FarePerPerson", "FareLog", "TicketFreq", "IsAlone"]
    categorical_features = ["Sex", "Embarked", "Pclass", "Title", "CabinPrefix", "AgeBin", "FamilySizeCat"]

    # Preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = Pipeline(steps=[
        ("feature_engineer", FeatureEngineer()),
        ("column_transformer", ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
            ],
            remainder="drop"
        ))
    ])
    
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# ------------------------------------------------------------------------------
# 3. Main Execution
# ------------------------------------------------------------------------------
def main():
    print("Loading Data...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    
    # --- Base Models (Tuned "Good Enough" Params) ---
    # HistGradientBoosting: Robust, handles missing, fast
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05, 
        max_iter=200, 
        max_depth=6, 
        l2_regularization=0.5,
        random_state=RANDOM_STATE
    )
    
    # Random Forest: Standard, tuned for less overfitting
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,  # Restricted depth
        min_samples_leaf=4, # Higher leaf count to generalize
        max_features='sqrt',
        random_state=RANDOM_STATE
    )
    
    # SVC: Distance based, good compliment to trees
    svc = SVC(
        kernel="rbf",
        C=1.0,
        probability=True,
        random_state=RANDOM_STATE
    )
    
    # Gradient Boosting: Classic
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=RANDOM_STATE
    )

    # --- Stacking Ensemble ---
    print("Building Stacking Ensemble...")
    estimators = [
        ('hgb', hgb),
        ('rf', rf),
        ('svc', svc),
        ('gb', gb)
    ]
    
    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=RANDOM_STATE), # Regularized Meta-Learner
        cv=5,
        n_jobs=-1
    )
    
    # Full Pipeline
    final_pipeline = build_pipeline(stacking_clf)
    
    # --- Cross Validation ---
    print("Running Cross-Validation (this may take a moment)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(final_pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    
    print(f"CV Scores: {scores}")
    print(f"Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # --- Final Training & Submission ---
    print("Retraining on full dataset...")
    final_pipeline.fit(X, y)
    
    print("Generating Predictions...")
    preds = final_pipeline.predict(test_df)
    
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": preds.astype(int)
    })
    
    out_path = "submissions/submission_elite.csv"
    submission.to_csv(out_path, index=False)
    print(f"Submission saved to: {out_path}")

if __name__ == "__main__":
    main()
