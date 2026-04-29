
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, StackingClassifier, VotingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# ------------------------------------------------------------------------------
# 1. Configuration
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
# 2. Advanced Feature Engineering
# ------------------------------------------------------------------------------
class GodModeFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, full_df=None):
        self.full_df = full_df
        self.family_survival_map_ = {}
        self.ticket_counts_ = {}

    def fit(self, X, y=None):
        if self.full_df is None:
            # Fallback (should strictly be provided)
            self.full_df = X.copy() 
            
        # -------------------------------------------------------
        # 1. Ticket Cleaning & Frequency
        # -------------------------------------------------------
        # Function to clean ticket (get last number)
        def clean_ticket(t):
            t = t.replace('.', '').replace('/', '').strip().split(' ')[-1]
            if not t.isdigit():
                return "X"
            return t

        temp_df = self.full_df.copy()
        temp_df['TicketClean'] = temp_df['Ticket'].apply(clean_ticket)
        
        # Ticket Frequency on CLEAN tickets
        self.ticket_counts_ = temp_df['TicketClean'].value_counts()
        temp_df['TicketFreq'] = temp_df['TicketClean'].map(self.ticket_counts_)
        
        # -------------------------------------------------------
        # 2. Family Survival (The "Golden" Feature)
        # -------------------------------------------------------
        temp_df["Surname"] = temp_df["Name"].str.split(',').str[0].str.strip()
        temp_df["Family_Survival"] = 0.5 # Default
        
        # Groups: (Surname + Fare) OR (TicketClean)
        # We iterate to find survival signals
        
        # Create a unified group ID to simplify logic? 
        # No, let's iterate specifically like before but robustly
        
        for _, grp_df in temp_df.groupby(['Surname', 'Fare']):
            if len(grp_df) > 1:
                self._update_survival(grp_df, temp_df)
                
        for _, grp_df in temp_df.groupby('TicketClean'):
            if len(grp_df) > 1:
                self._update_survival(grp_df, temp_df)
                
        self.family_survival_map_ = temp_df.set_index("PassengerId")["Family_Survival"].to_dict()
        self.ticket_clean_map_ = temp_df.set_index("Ticket")["TicketClean"].to_dict() # Map raw ticket to clean
        
        return self

    def _update_survival(self, grp_df, full_df):
        for ind, row in grp_df.iterrows():
            pass_id = row["PassengerId"]
            others = grp_df.drop(ind)
            
            # Check known survivors in the group
            # Note: In full_df, 'Survived' is NaN for test set
            smax = others["Survived"].max()
            smin = others["Survived"].min()
            
            if smax == 1.0:
                full_df.loc[full_df["PassengerId"] == pass_id, "Family_Survival"] = 1
            elif smin == 0.0:
                full_df.loc[full_df["PassengerId"] == pass_id, "Family_Survival"] = 0

    def transform(self, X):
        df = X.copy()
        
        # Basic Extraction
        df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.\s*", expand=False).replace(TITLE_MAP).fillna("Other")
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["FareLog"] = np.log1p(df["Fare"].fillna(df["Fare"].median()))
        df["CabinPrefix"] = df["Cabin"].str[0].fillna("U")
        
        # Transductive Features
        # Clean ticket first
        df["TicketClean"] = df["Ticket"].apply(lambda x: x.replace('.', '').replace('/', '').strip().split(' ')[-1])
        df.loc[~df["TicketClean"].str.isdigit(), "TicketClean"] = "X"
        
        df["TicketFreq"] = df["TicketClean"].map(self.ticket_counts_).fillna(1)
        df["Family_Survival"] = df["PassengerId"].map(self.family_survival_map_).fillna(0.5)
        
        # Interactions
        # Sex_Code * Pclass (0-1 * 1-3 is messy)
        # Let's just OneHot Sex and Pclass, the model picks up the interaction.
        # But we can create a "Sex_Pclass" string feature for OneHot
        df["Sex_Pclass"] = df["Sex"] + "_" + df["Pclass"].astype(str)
        
        # Age/Fare Binning
        df["AgeBin"] = pd.cut(df["Age"], 5, labels=False)
        df["FareBin"] = pd.qcut(df["Fare"], 5, labels=False)
        
        return df

def build_pipeline(model, full_df):
    numeric_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FareLog", "TicketFreq", "Family_Survival"]
    categorical_features = ["Sex", "Embarked", "Pclass", "Title", "CabinPrefix", "Sex_Pclass"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = Pipeline(steps=[
        ("feature_engineer", GodModeFeatureEngineer(full_df=full_df)),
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
# 3. Model Definition
# ------------------------------------------------------------------------------
def get_stacking_model():
    # Level 0
    # 1. Random Forest (Entropy based, varied depth)
    rf = RandomForestClassifier(n_estimators=500, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=RANDOM_STATE)
    
    # 2. Extra Trees (More randomness, reduces variance)
    et = ExtraTreesClassifier(n_estimators=500, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=RANDOM_STATE)
    
    # 3. HistGradientBoosting (LightGBM equivalent)
    hgb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_depth=8, min_samples_leaf=10, l2_regularization=0.5, random_state=RANDOM_STATE)
    
    # 4. GradientBoosting (Standard)
    gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE)
    
    # 5. SVC (Probability)
    svc = SVC(probability=True, kernel='rbf', C=50, gamma='auto', random_state=RANDOM_STATE)
    
    # 6. KNN (Distance)
    knn = KNeighborsClassifier(n_neighbors=9, p=1, weights='distance') # p=1 is Manhattan distance
    
    estimators = [
        ('rf', rf),
        ('et', et),
        ('hgb', hgb),
        ('gb', gb),
        ('svc', svc),
        ('knn', knn)
    ]
    
    # Level 1 (Meta)
    # Logistic Regression is standard. 
    # Let's use simple LogisticRegression with moderate regularization
    clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.1, random_state=RANDOM_STATE),
        n_jobs=-1
    )
    
    return clf

# ------------------------------------------------------------------------------
# 4. Main Execution (Pseudo-Labeling Loop)
# ------------------------------------------------------------------------------
def main():
    print("Loading Data...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    # 1. Initial Training
    print("\n--- Phase 1: Initial Training ---")
    # Prepare Full DF for Transductive Feature Engineering
    test_df_labeled = test_df.copy()
    test_df_labeled["Survived"] = np.nan
    full_df = pd.concat([train_df, test_df_labeled], ignore_index=True)
    
    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    
    model = get_stacking_model()
    pipeline = build_pipeline(model, full_df)
    
    print("Running Cross-Validation...")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE) # 10 folds for better precision
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"Initial CV: {scores.mean():.5f} (+/- {scores.std():.5f})")
    
    pipeline.fit(X, y)
    
    # 2. Pseudo-Labeling
    print("\n--- Phase 2: Pseudo-Labeling ---")
    # Predict on Test
    probs = pipeline.predict_proba(test_df)
    preds = pipeline.predict(test_df)
    
    # Find confident predictions
    # Confidence threshold: 85% confidence
    # Or top N confident? Let's do threshold.
    max_probs = np.max(probs, axis=1)
    print(f"Max Probability Stats: Mean={max_probs.mean():.4f}, Max={max_probs.max():.4f}, Min={max_probs.min():.4f}")
    
    high_conf_indices = np.where(max_probs > 0.85)[0]
    
    print(f"Found {len(high_conf_indices)} high-confidence test samples.")
    
    if len(high_conf_indices) > 0:
        # Create Pseudo-Labeled Data
        pseudo_X = test_df.iloc[high_conf_indices].copy()
        pseudo_y = preds[high_conf_indices]
        
        # Add to Train
        X_pseudo = pd.concat([X, pseudo_X], ignore_index=True)
        y_pseudo = pd.concat([y, pd.Series(pseudo_y)], ignore_index=True)
        
        print(f"Retraining with {len(X_pseudo)} samples...")
        
        # We need to rebuild the pipeline (feature engineer might need update if we were re-calculating stats,
        # but here 'full_df' is already global, so the map is static. Ideally we re-calc map but that risks leakage circle.
        # Let's keep the map static (derived from original Truth) to be safe.)
        
        pipeline.fit(X_pseudo, y_pseudo)
    else:
        print("No pseudo-labels added.")
        
    # 3. Final Prediction
    print("\n--- Phase 3: Final Prediction ---")
    final_preds = pipeline.predict(test_df)
    
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": final_preds.astype(int)
    })
    
    out_path = "submissions/submission_god_mode.csv"
    submission.to_csv(out_path, index=False)
    print(f"Submission saved to: {out_path}")

if __name__ == "__main__":
    main()
