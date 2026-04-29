
import pandas as pd
import numpy as np

def clean_ticket(ticket):
    ticket = str(ticket).replace('.', '').replace('/', '').strip().split(' ')[-1]
    return ticket if ticket.isdigit() else "X"

def get_refined_model():
    print("Loading Data...")
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    test['Survived'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    
    # 1. Feature Engineering
    combined['Title'] = combined['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    combined['Surname'] = combined['Name'].apply(lambda x: x.split(',')[0].strip())
    combined['TicketClean'] = combined['Ticket'].apply(clean_ticket)
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    
    # Impute Age
    combined['Age'] = combined.groupby(['Pclass', 'Title'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # 2. Baseline
    test_pred = test.copy()
    test_pred['Survived'] = np.where(test_pred['Sex'] == 'female', 1, 0)
    
    # 3. Group Logic (Ticket & Surname)
    # We prioritize Ticket. If Ticket is "Unknown", we check Surname.
    
    # Map: ID -> Survival Signal
    ticket_signal = {}
    surname_signal = {}
    
    # Ticket Signal
    for t, grp in combined.groupby('TicketClean'):
        if len(grp) > 1:
            known = grp[grp['Survived'].notna()]
            if len(known) > 0:
                s_mean = known['Survived'].mean()
                if s_mean == 1.0:
                    ticket_signal[t] = 1
                elif s_mean == 0.0:
                    ticket_signal[t] = 0
    
    # Surname Signal (Only for Pclass 3? Or All?)
    # Large families usually stick together.
    for s, grp in combined.groupby('Surname'):
        if len(grp) > 1:
            known = grp[grp['Survived'].notna()]
            if len(known) > 0:
                s_mean = known['Survived'].mean()
                if s_mean == 1.0:
                    surname_signal[s] = 1
                elif s_mean == 0.0:
                    surname_signal[s] = 0

    # 4. Apply Corrections
    
    corrections = 0
    
    for idx, row in test_pred.iterrows():
        # Identity
        # Note: Using index 891+idx to access 'combined' data
        c_row = combined.iloc[891+idx]
        
        is_female = (row['Sex'] == 'female')
        is_male = (row['Sex'] == 'male')
        title = c_row['Title']
        age = c_row['Age']
        
        # Definition of "Boy": Master OR (Male & Age < 14.5)
        is_boy = (title == 'Master') or (is_male and age < 14.5)
        
        # IDs
        tid = c_row['TicketClean']
        surname = c_row['Surname']
        
        # Determine Signal
        signal = -1 # Unknown
        
        # Priority 1: Ticket
        if tid in ticket_signal:
            signal = ticket_signal[tid]
        
        # Priority 2: Surname (Only if Ticket is silent)
        # BUT: Be careful. Surnames are common (e.g., "Smith").
        # Only use Surname if FamilySize matches or Pclass matches to reduce collision risk.
        elif surname in surname_signal:
            # Check collision risk: Are all people with this Surname in the same Pclass?
            s_grp = combined[combined['Surname'] == surname]
            if s_grp['Pclass'].nunique() == 1:
                signal = surname_signal[surname]
        
        # Apply Logic
        original = test_pred.loc[idx, 'Survived']
        
        if signal == 1:
            # Group Lived
            if is_boy:
                test_pred.loc[idx, 'Survived'] = 1
            if is_female:
                test_pred.loc[idx, 'Survived'] = 1
                
        elif signal == 0:
            # Group Died
            if is_female:
                test_pred.loc[idx, 'Survived'] = 0
            if is_boy:
                test_pred.loc[idx, 'Survived'] = 0
                
        if test_pred.loc[idx, 'Survived'] != original:
            corrections += 1

    print(f"WCG Refined Corrections: {corrections}")
    
    # 5. The "Boy" Exception (Pclass 1/2)
    # If a Boy is in Pclass 1 or 2, and hasn't been handled (still 0), save him.
    # Rich kids survive.
    
    rich_boys = 0
    for idx, row in test_pred.iterrows():
        c_row = combined.iloc[891+idx]
        title = c_row['Title']
        age = c_row['Age']
        is_boy = (title == 'Master') or (row['Sex'] == 'male' and age < 14.5)
        
        if is_boy and row['Pclass'] <= 2:
            if test_pred.loc[idx, 'Survived'] == 0:
                test_pred.loc[idx, 'Survived'] = 1
                rich_boys += 1
                
    print(f"Rich Boy Rescue: {rich_boys}")
    
    # 6. Save
    test_pred[['PassengerId', 'Survived']].astype(int).to_csv('submissions/submission_refined.csv', index=False)
    print("Saved to submissions/submission_refined.csv")

if __name__ == "__main__":
    get_refined_model()
