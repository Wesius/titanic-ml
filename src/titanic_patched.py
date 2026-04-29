
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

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
# 2. Transductive Feature Engineering (Gender-Aware)
# ------------------------------------------------------------------------------
class PatchedFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, full_df=None):
        self.full_df = full_df
        self.ticket_stats_ = {}
        self.surname_stats_ = {}

    def fit(self, X, y=None):
        if self.full_df is None:
            self.full_df = X.copy() 

        temp_df = self.full_df.copy()
        
        # Clean Ticket
        def clean_ticket(t):
            t = str(t).replace('.', '').replace('/', '').strip().split(' ')[-1]
            return t if t.isdigit() else "X"
        
        temp_df['TicketClean'] = temp_df['Ticket'].apply(clean_ticket)
        temp_df['Surname'] = temp_df['Name'].str.split(',').str[0].str.strip()
        
        # -------------------------------------------------------
        # Logic: Calculate Group Survival Rates (Transductive)
        # -------------------------------------------------------
        # We iterate over groups. If a group has TRAINING data, we calculate the rate.
        # We store this map.
        
        self.group_survival_ = {} # Map PassengerId -> SurvivalRate of *Group*
        
        # Helper to process groups
        def process_groups(grouper_cols):
            for _, grp in temp_df.groupby(grouper_cols):
                if len(grp) > 1:
                    # Check for known outcomes (Train set members)
                    known = grp[grp['Survived'].notna()]
                    
                    if len(known) > 0:
                        # Group Signal
                        s_rate = known['Survived'].mean()
                        
                        # If unanimous (0 or 1), strong signal.
                        # If mixed, weak signal.
                        
                        # Assign to ALL members of the group (Transductive)
                        # Exception: Don't use the passenger's OWN outcome to predict themselves 
                        # (Standard Leave-One-Out for Train, but for Test we use all Train)
                        
                        for idx, row in grp.iterrows():
                            pid = row['PassengerId']
                            
                            # Leave-One-Out Logic
                            others = known[known['PassengerId'] != pid]
                            
                            if len(others) > 0:
                                self.group_survival_[pid] = others['Survived'].mean()
                            else:
                                # If I am the only known one, or no knowns left
                                # Then for Test set member, using 'known' is fine.
                                # For Train set member, we have no info from others.
                                pass

        # 1. Group by TicketClean
        process_groups(['TicketClean'])
        
        # 2. Group by Surname (Secondary, overwrite if Ticket didn't find anything?)
        # Actually, Ticket is stricter. Surname is looser. 
        # Let's do Surname first, then Ticket overwrites (because Ticket is stronger link).
        process_groups(['Surname', 'Fare']) # Surname+Fare is safer than just Surname
        process_groups(['TicketClean'])
        
        return self

    def transform(self, X):
        df = X.copy()
        
        # 1. Basic Features
        df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.\s*", expand=False).replace(TITLE_MAP).fillna("Other")
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["FareLog"] = np.log1p(df["Fare"].fillna(df["Fare"].median()))
        df["CabinPrefix"] = df["Cabin"].str[0].fillna("U")
        
        # 2. Transductive Signal
        # Default to -1 (Unknown) so the model treats it distinct from 0.0 (Dead) or 0.5 (Mixed)
        df["Group_Survival"] = df["PassengerId"].map(self.group_survival_).fillna(-1)
        
        # 3. Explicit Interaction: GroupSignal * Sex
        # If GroupSurvival is High (1.0) and I am Male -> ?
        # If GroupSurvival is Low (0.0) -> Everyone Dies.
        
        # Let's create a categorical feature for this state
        # -1: Unknown
        # 0.0: Doom Group
        # 1.0: Golden Group
        # 0.1-0.9: Mixed
        
        df['Group_Code'] = 'Unknown'
        df.loc[df['Group_Survival'] == 1.0, 'Group_Code'] = 'Live'
        df.loc[df['Group_Survival'] == 0.0, 'Group_Code'] = 'Die'
        df.loc[(df['Group_Survival'] > 0) & (df['Group_Survival'] < 1), 'Group_Code'] = 'Mixed'
        
        # 4. Age Imputation (Smart)
        df['Age'] = df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
        df['Age'] = df['Age'].fillna(df['Age'].median())
        
        df["AgeBin"] = pd.cut(df["Age"], 5, labels=False)
        df["FareBin"] = pd.qcut(df["Fare"], 5, labels=False)

        return df

def build_pipeline(model, full_df):
    numeric_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FareLog", "Group_Survival"]
    categorical_features = ["Sex", "Embarked", "Pclass", "Title", "CabinPrefix", "Group_Code", "AgeBin", "FareBin"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = Pipeline(steps=[
        ("feature_engineer", PatchedFeatureEngineer(full_df=full_df)),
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
# 3. Stacking Logic
# ------------------------------------------------------------------------------
def main():
    print("Loading Data...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    # Prepare Full DF
    test_df_labeled = test_df.copy()
    test_df_labeled["Survived"] = np.nan
    full_df = pd.concat([train_df, test_df_labeled], ignore_index=True)
    
    X = train_df.drop("Survived", axis=1)
    y = train_df["Survived"]
    
    # Base Estimators
    # 1. HGB - The workhorse
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_depth=6, l2_regularization=0.5, random_state=RANDOM_STATE
    )
    
    # 2. RF - The stabilizer
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=8, min_samples_leaf=3, random_state=RANDOM_STATE
    )
    
    # 3. SVC - The geometrician
    svc = SVC(probability=True, kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)
    
    # 4. KNN - The cluster finder (very good for the Group features)
    knn = KNeighborsClassifier(n_neighbors=12, weights='distance')

    estimators = [('hgb', hgb), ('rf', rf), ('svc', svc), ('knn', knn)]
    
    stacking_clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=RANDOM_STATE),
        cv=5,
        n_jobs=-1
    )
    
    pipeline = build_pipeline(stacking_clf, full_df)
    
    print("Running Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    
    print(f"CV Scores: {scores}")
    print(f"Mean CV Accuracy: {scores.mean():.5f} (+/- {scores.std():.5f})")
    
    # Train & Submit
    print("Retraining...")
    pipeline.fit(X, y)
    
    print("Generating Submission...")
    preds = pipeline.predict(test_df)
    
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": preds.astype(int)
    })
    
    out_path = "submissions/submission_patched.csv"
    submission.to_csv(out_path, index=False)
    print(f"Submission saved to: {out_path}")

if __name__ == "__main__":
    main()
