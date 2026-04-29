
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def clean_ticket(ticket):
    ticket = str(ticket).replace('.', '').replace('/', '').strip().split(' ')[-1]
    return ticket

def get_wcg_model():
    # 1. Load Data
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    # Combine for Grouping
    test['Survived'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    
    # 2. Basic Features
    combined['Title'] = combined['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    combined['Surname'] = combined['Name'].apply(lambda x: x.split(',')[0].strip())
    combined['TicketClean'] = combined['Ticket'].apply(clean_ticket)
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    
    # 3. Identify WCG (Woman-Child-Groups)
    # Definition of "Boy": Master title or (Male and Age < 14)
    # We need to impute Age for accurate "Boy" detection? 
    # Actually, 'Master' covers most boys. Let's check Age<14 too.
    
    # Simple Age Imputation for "Boy" check
    combined['Age'] = combined['Age'].fillna(combined.groupby(['Pclass', 'Title'])['Age'].transform('median'))
    
    def is_boy(row):
        return (row['Title'] == 'Master') or (row['Sex'] == 'male' and row['Age'] < 14)
    
    def is_female(row):
        return row['Sex'] == 'female'

    # 4. Build The "Golden" Group List
    # We look for groups where we have Knowledge (Train data).
    # We track the survival state of the "Woman-Child" subset of each group.
    
    # Grouping identifiers
    combined['GroupId_Ticket'] = combined['TicketClean']
    combined['GroupId_Surname'] = combined['Surname'] + "-" + combined['Fare'].astype(str)
    
    # Map: GroupId -> Survival Signal (0=AllDied, 1=AllLived, 0.5=Mixed/Unknown)
    
    ticket_survival = {}
    surname_survival = {}
    
    # Analyze Ticket Groups
    for grp_id, grp in combined.groupby('GroupId_Ticket'):
        if len(grp) > 1:
            # Filter for Women/Boys in Train
            wc_train = grp[((grp['Sex'] == 'female') | (grp['Title'] == 'Master')) & (grp['Survived'].notna())]
            if len(wc_train) > 0:
                if wc_train['Survived'].mean() == 1.0:
                    ticket_survival[grp_id] = 1
                elif wc_train['Survived'].mean() == 0.0:
                    ticket_survival[grp_id] = 0
                else:
                    ticket_survival[grp_id] = 0.5 # Mixed
                    
    # Analyze Surname Groups (Weaker, but catches split tickets)
    for grp_id, grp in combined.groupby('GroupId_Surname'):
        if len(grp) > 1:
            wc_train = grp[((grp['Sex'] == 'female') | (grp['Title'] == 'Master')) & (grp['Survived'].notna())]
            if len(wc_train) > 0:
                if wc_train['Survived'].mean() == 1.0:
                    surname_survival[grp_id] = 1
                elif wc_train['Survived'].mean() == 0.0:
                    surname_survival[grp_id] = 0
                else:
                    surname_survival[grp_id] = 0.5

    # 5. Apply Rules to Test Set
    # Start with Gender Baseline
    test_pred = test.copy()
    test_pred['Survived'] = np.where(test_pred['Sex'] == 'female', 1, 0)
    
    # Prepare features for correction
    test_pred['Title'] = test_pred['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    test_pred['Surname'] = test_pred['Name'].apply(lambda x: x.split(',')[0].strip())
    test_pred['TicketClean'] = test_pred['Ticket'].apply(clean_ticket)
    # Impute age for boy check
    # (We reuse the combined imputation from above effectively by doing it locally or assuming similar distribution)
    # Actually, let's map the imputed age back from combined
    test_pred['Age'] = combined.loc[combined['set'] == 'test', 'Age'].values if 'set' in combined.columns else combined.iloc[891:]['Age'].values

    # Counts
    flip_to_live = 0
    flip_to_die = 0

    # Iterate and Correct
    for idx, row in test_pred.iterrows():
        is_b = (row['Title'] == 'Master') or (row['Sex'] == 'male' and row['Age'] < 14)
        is_f = (row['Sex'] == 'female')
        
        # Identifiers
        tid = row['TicketClean']
        sid = row['Surname'] + "-" + str(row['Fare'])
        
        signal = -1
        
        # Check Ticket Signal (Stronger)
        if tid in ticket_survival:
            signal = ticket_survival[tid]
        
        # Check Surname Signal (Weaker, only if Ticket is silent)
        if signal == -1 and sid in surname_survival:
            signal = surname_survival[sid]
            
        # Apply Logic
        if signal == 1:
            # Group Lived. 
            # If Boy (currently 0) -> Flip to 1
            if is_b:
                test_pred.loc[idx, 'Survived'] = 1
                flip_to_live += 1
            # If Female (currently 1) -> Stay 1
            
        elif signal == 0:
            # Group Died.
            # If Female (currently 1) -> Flip to 0
            if is_f:
                test_pred.loc[idx, 'Survived'] = 0
                flip_to_die += 1
            # If Boy (currently 0) -> Stay 0
    
    print(f"Rule-Based Corrections: {flip_to_live} Boys Saved, {flip_to_die} Women Doomed.")

    # 6. Modeling for the "Unknowns" (Adult Males)
    # The rules handle Women and Children very well.
    # Adult Males are the hard part. Most die (0).
    # We train a model on Adult Males ONLY to find the few survivors.
    
    print("Training Adult Male Model...")
    
    # Filter Train for Adult Males
    # Definition: Male & Not Master & Age > 14
    train_males = combined[
        (combined['Survived'].notna()) & 
        (combined['Sex'] == 'male') & 
        (combined['Title'] != 'Master')
    ].copy()
    
    # Features
    features = ['Pclass', 'Age', 'Fare', 'SibSp', 'Parch']
    X_male = train_males[features].fillna(0)
    y_male = train_males['Survived']
    
    # Model: Conservative Random Forest
    rf = RandomForestClassifier(n_estimators=1000, max_depth=5, min_samples_leaf=5, random_state=42)
    rf.fit(X_male, y_male)
    
    # Predict on Test Adult Males
    test_males_mask = (
        (test_pred['Sex'] == 'male') & 
        (test_pred['Title'] != 'Master')
    )
    
    X_test_male = test_pred.loc[test_males_mask, features].fillna(0)
    
    # Only predict 1 if VERY confident
    probs = rf.predict_proba(X_test_male)[:, 1]
    male_preds = (probs > 0.85).astype(int) # Conservative threshold
    
    # Update predictions
    # Current prediction for males is 0. We only update to 1.
    current_preds = test_pred.loc[test_males_mask, 'Survived'].values
    new_preds = current_preds | male_preds # Union (if either says 1, it's 1)
    
    updates = np.sum(new_preds != current_preds)
    print(f"ML Corrections: {updates} Adult Males Saved.")
    
    test_pred.loc[test_males_mask, 'Survived'] = new_preds

    # 7. Save
    submission = test_pred[['PassengerId', 'Survived']].astype(int)
    submission.to_csv('submissions/submission_wcg.csv', index=False)
    print("Submission saved to submissions/submission_wcg.csv")

if __name__ == "__main__":
    get_wcg_model()
