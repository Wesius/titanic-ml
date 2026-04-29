
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

def clean_ticket(t):
    t = str(t).replace('.', '').replace('/', '').strip().split(' ')[-1]
    return t if t.isdigit() else "X"

def get_ultimate_prediction():
    print("Loading Data...")
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    # --------------------------------------------------------------------------
    # PHASE 1: The WCG (Woman-Child-Group) Rules
    # --------------------------------------------------------------------------
    print("Phase 1: Executing WCG Rules...")
    
    # Setup Combined
    test['Survived'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    
    # Basic Extraction
    combined['Title'] = combined['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    combined['Surname'] = combined['Name'].apply(lambda x: x.split(',')[0].strip())
    combined['TicketClean'] = combined['Ticket'].apply(clean_ticket)
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    
    # Impute Age for "Boy" detection
    combined['Age'] = combined.groupby(['Pclass', 'Sex', 'Title'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # Identify Groups & Calculate Survival
    # Map: GroupID -> Survival (0, 1, 0.5)
    ticket_survival = {}
    
    for t, grp in combined.groupby('TicketClean'):
        if len(grp) > 1:
            # Check for known WCG members (Women/Boys in Train)
            # Definition of WCG member: Female OR Master OR (Male & Age<14)
            mask_wcg = (grp['Sex'] == 'female') | (grp['Title'] == 'Master') | ((grp['Sex'] == 'male') & (grp['Age'] < 14))
            mask_train = grp['Survived'].notna()
            
            known_wcg = grp[mask_wcg & mask_train]
            
            if len(known_wcg) > 0:
                if known_wcg['Survived'].mean() == 1.0:
                    ticket_survival[t] = 1
                elif known_wcg['Survived'].mean() == 0.0:
                    ticket_survival[t] = 0
                else:
                    ticket_survival[t] = 0.5 # Mixed
    
    # Initial Predictions (Gender Baseline)
    test['Survived'] = np.where(test['Sex'] == 'female', 1, 0)
    
    # Apply WCG Corrections
    flip_live = 0
    flip_die = 0
    
    for idx, row in test.iterrows():
        # Is Boy?
        title = combined.loc[891+idx, 'Title']
        age = combined.loc[891+idx, 'Age']
        is_boy = (title == 'Master') or (row['Sex'] == 'male' and age < 14)
        is_female = (row['Sex'] == 'female')
        
        tid = clean_ticket(row['Ticket'])
        
        if tid in ticket_survival:
            signal = ticket_survival[tid]
            
            if signal == 1 and is_boy:
                test.loc[idx, 'Survived'] = 1
                flip_live += 1
            elif signal == 0 and is_female:
                test.loc[idx, 'Survived'] = 0
                flip_die += 1
                
    print(f"WCG Corrections: {flip_live} Boys Saved, {flip_die} Women Doomed.")
    
    # --------------------------------------------------------------------------
    # PHASE 2: The Adult Male Rescue (ML)
    # --------------------------------------------------------------------------
    print("Phase 2: Adult Male Rescue Operation...")
    
    # Filter for Adult Males in Train to build a specialized model
    # We include ALL data for training, but we focus feature engineering on things that matter for men.
    
    # Feature Engineering for ML
    def engineer(df):
        df = df.copy()
        df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False).replace(TITLE_MAP).fillna("Other")
        df['TicketClean'] = df['Ticket'].apply(clean_ticket)
        
        # Frequency Encoding
        tc = combined['TicketClean'].value_counts()
        df['TicketFreq'] = df['TicketClean'].map(tc)
        
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['FareLog'] = np.log1p(df['Fare'].fillna(df['Fare'].median()))
        df['CabinPrefix'] = df['Cabin'].str[0].fillna("U")
        
        # Interaction
        df['Pclass_Sex'] = df['Pclass'].astype(str) + "_" + df['Sex']
        
        return df

    X = engineer(train)
    X_test = engineer(test)
    
    # Pipeline
    numeric = ['Age', 'Fare', 'FamilySize', 'TicketFreq', 'FareLog']
    categorical = ['Pclass', 'Sex', 'Embarked', 'Title', 'CabinPrefix', 'IsAlone']
    
    # Preprocessor
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scl', StandardScaler())]), numeric),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('enc', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])
    
    # Model: HistGradientBoosting (Robust)
    model = Pipeline([
        ('pre', pre),
        ('clf', HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=6, l2_regularization=0.5, random_state=RANDOM_STATE))
    ])
    
    model.fit(X.drop('Survived', axis=1), X['Survived'])
    probs = model.predict_proba(X_test)[:, 1]
    
    # Rescue Logic
    # We only intervene on Adult Males (who are currently predicted 0 by baseline)
    # We do NOT touch Females or Boys (who are handled by WCG rules)
    
    rescued = 0
    
    for idx, row in test.iterrows():
        # Check if Adult Male (Predicted 0)
        # We defined Adult Male as: Male AND (Not Master AND Age >= 14)
        # WCG logic above already set Survived=1 for "Boys" in surviving groups.
        # So we just look at rows where Survived is currently 0 AND Sex is Male.
        
        if row['Survived'] == 0 and row['Sex'] == 'male':
            # Get Probability
            p = probs[idx]
            pclass = row['Pclass']
            
            # Dynamic Thresholds
            # Pclass 1 males had 35% survival -> Lower threshold to catch them
            # Pclass 2 males had 8% survival -> Very High threshold
            # Pclass 3 males had 11% survival -> High threshold
            
            threshold = 0.95 # Default safe
            
            if pclass == 1:
                threshold = 0.55 # Aggressive rescue for Rich Men
            elif pclass == 2:
                threshold = 0.85 # Very Conservative
            elif pclass == 3:
                threshold = 0.80 # Conservative
                
            if p > threshold:
                test.loc[idx, 'Survived'] = 1
                rescued += 1
                
    print(f"ML Rescue: Saved {rescued} Adult Males.")
    
    # Save
    test[['PassengerId', 'Survived']].astype(int).to_csv('submissions/submission_ultimate.csv', index=False)
    print("Saved to submissions/submission_ultimate.csv")

if __name__ == "__main__":
    get_ultimate_prediction()
