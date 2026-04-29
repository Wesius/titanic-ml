
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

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
# 2. Transductive Feature Engineering (The "Golden" Logic)
# ------------------------------------------------------------------------------
class TransductiveFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, full_df=None):
        """
        full_df: A DataFrame containing both Train and Test data.
                 Used for calculating group stats (TicketFreq, FamilySurvival)
                 that span across the train/test split.
        """
        self.full_df = full_df
        self.family_survival_map_ = {}
        self.ticket_counts_ = {}

    def fit(self, X, y=None):
        if self.full_df is None:
            # Fallback if full_df not provided (should not happen in this script)
            self.ticket_counts_ = X["Ticket"].value_counts()
            return self

        # 1. Ticket Frequency (Global)
        self.ticket_counts_ = self.full_df["Ticket"].value_counts()
        
        # 2. Family Survival Logic
        # We pre-calculate this map based on full_df, but ONLY using survival info 
        # from rows that have 'Survived' known (the Training part of full_df).
        # NOTE: This script assumes full_df has a 'Survived' column with NaNs for Test.
        
        # Extract Surname
        temp_df = self.full_df.copy()
        temp_df["Surname"] = temp_df["Name"].str.split(',').str[0].str.strip()
        temp_df["Family_Survival"] = 0.5  # Default
        
        # Group 1: Surname + Fare (Approximation of Family)
        # Group 2: Ticket (Exact Group)
        
        # We iterate through the entire combined dataset to find connections.
        for _, grp_df in temp_df.groupby(['Surname', 'Fare']):
            if len(grp_df) > 1:
                self._update_survival(grp_df, temp_df)
                
        for _, grp_df in temp_df.groupby('Ticket'):
            if len(grp_df) > 1:
                self._update_survival(grp_df, temp_df)
        
        # Store the map: PassengerId -> Family_Survival_Score
        self.family_survival_map_ = temp_df.set_index("PassengerId")["Family_Survival"].to_dict()
        
        return self
        
    def _update_survival(self, grp_df, full_df):
        # For each person in the group
        for ind, row in grp_df.iterrows():
            # Check OTHER members in the group
            others = grp_df.drop(ind)
            
            # Do we have any KNOWN survival info in the others?
            # (i.e. are any others in the Training set?)
            # In our context, 'Survived' is NaN for test set.
            
            smax = others["Survived"].max()
            smin = others["Survived"].min()
            
            pass_id = row["PassengerId"]
            
            # Update logic
            if smax == 1.0:
                full_df.loc[full_df["PassengerId"] == pass_id, "Family_Survival"] = 1
            elif smin == 0.0:
                full_df.loc[full_df["PassengerId"] == pass_id, "Family_Survival"] = 0

    def transform(self, X):
        df = X.copy()
        
        # Basic Features
        df["Title"] = (
            df["Name"]
            .str.extract(r",\s*([^.]*)\.\s*", expand=False)
            .replace(TITLE_MAP)
            .fillna("Other")
        )
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["FareLog"] = np.log1p(df["Fare"].fillna(df["Fare"].median()))
        df["CabinPrefix"] = df["Cabin"].str[0].fillna("U")
        
        # Transductive Features
        # Use map if available (safe lookup), else default
        df["TicketFreq"] = df["Ticket"].map(self.ticket_counts_).fillna(1)
        
        # Map Family Survival
        # If PassengerId not in map (shouldn't happen if full_df is correct), default 0.5
        df["Family_Survival"] = df["PassengerId"].map(self.family_survival_map_).fillna(0.5)
        
        # Interactions
        df["FamilySizeCat"] = pd.cut(
            df["FamilySize"],
            bins=[0, 1, 3, 5, 8, 15],
            labels=["solo", "small", "medium", "large", "very_large"],
            include_lowest=True,
        )
        
        # Derived: Age imputation helper
        # We do simple median here, assuming the robust model handles it, 
        # or we could do the GroupBy imputation. Let's keep it simple for the Pipeline 
        # but add Title/Pclass/Sex to the model so it learns the age proxy.
        # (Actually, let's rely on the model to handle Age NaNs or SimpleImputer)
        
        return df

def build_pipeline(model, full_df):
    # Define features
    numeric_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FareLog", "TicketFreq", "Family_Survival"]
    categorical_features = ["Sex", "Embarked", "Pclass", "Title", "CabinPrefix", "FamilySizeCat"]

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
        ("feature_engineer", TransductiveFeatureEngineer(full_df=full_df)),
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
    
    # Prepare Combined DF for Transductive Engineering
    # Mark test survived as NaN
    test_df_labeled = test_df.copy()
    test_df_labeled["Survived"] = np.nan
    full_df = pd.concat([train_df, test_df_labeled], ignore_index=True)
    
    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    
    # --- Base Models ---
    # 1. KNN: Extremely good at exploiting the "Family_Survival" clusters
    knn = KNeighborsClassifier(n_neighbors=10, weights='distance')
    
    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=RANDOM_STATE
    )
    
    # 3. HistGradientBoosting
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_depth=8,
        l2_regularization=0.5,
        random_state=RANDOM_STATE
    )
    
    # 4. SVC
    svc = SVC(probability=True, kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)

    # --- Stacking ---
    print("Building Final Stacking Ensemble...")
    estimators = [
        ('knn', knn),
        ('rf', rf),
        ('hgb', hgb),
        ('svc', svc)
    ]
    
    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=RANDOM_STATE),
        cv=5,
        n_jobs=-1,
        passthrough=False # Don't pass raw features to meta-learner, just preds
    )
    
    # Full Pipeline
    final_pipeline = build_pipeline(stacking_clf, full_df)
    
    # --- CV ---
    # Note: CV here is slightly optimistic because 'full_df' contains Test info
    # but it's a valid estimate of Transductive performance.
    print("Running Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(final_pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    
    print(f"CV Scores: {scores}")
    print(f"Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # --- Train & Predict ---
    print("Retraining on full dataset...")
    final_pipeline.fit(X, y)
    
    print("Generating Predictions...")
    preds = final_pipeline.predict(test_df)
    
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": preds.astype(int)
    })
    
    out_path = "submissions/submission_final.csv"
    submission.to_csv(out_path, index=False)
    print(f"Submission saved to: {out_path}")

if __name__ == "__main__":
    main()
