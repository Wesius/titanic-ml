
import pandas as pd
import numpy as np

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
def clean_ticket(ticket):
    ticket = str(ticket).replace('.', '').replace('/', '').strip().split(' ')[-1]
    return ticket if ticket.isdigit() else "X"

def get_super_wcg_model():
    print("Loading Data...")
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    # Setup Combined
    test['Survived'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    
    # Feature Engineering
    combined['Title'] = combined['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    combined['Surname'] = combined['Name'].apply(lambda x: x.split(',')[0].strip())
    combined['TicketClean'] = combined['Ticket'].apply(clean_ticket)
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    
    # Impute Age (Localized)
    combined['Age'] = combined.groupby(['Pclass', 'Title'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # --------------------------------------------------------------------------
    # RULE 1: Gender Baseline
    # --------------------------------------------------------------------------
    test_pred = test.copy()
    test_pred['Survived'] = np.where(test_pred['Sex'] == 'female', 1, 0)
    
    # --------------------------------------------------------------------------
    # RULE 2: The "Golden" Group Check (Ticket-Based)
    # --------------------------------------------------------------------------
    # We trust the Ticket signal above all else.
    
    ticket_survival = {}
    
    for t, grp in combined.groupby('TicketClean'):
        if len(grp) > 1:
            # Look for Train set members
            known = grp[grp['Survived'].notna()]
            if len(known) > 0:
                s_mean = known['Survived'].mean()
                if s_mean == 1.0:
                    ticket_survival[t] = 1
                elif s_mean == 0.0:
                    ticket_survival[t] = 0
                    
    # Apply Group Corrections
    flip_live = 0
    flip_die = 0
    
    for idx, row in test_pred.iterrows():
        # Identify Person
        title = combined.loc[891+idx, 'Title']
        age = combined.loc[891+idx, 'Age']
        is_boy = (title == 'Master') or (row['Sex'] == 'male' and age < 14)
        is_female = (row['Sex'] == 'female')
        
        tid = clean_ticket(row['Ticket'])
        
        if tid in ticket_survival:
            signal = ticket_survival[tid]
            
            # WCG Logic:
            # If Group Lives -> Boy Lives (Flip 0->1)
            # If Group Dies -> Woman Dies (Flip 1->0)
            
            if signal == 1 and is_boy:
                test_pred.loc[idx, 'Survived'] = 1
                flip_live += 1
            elif signal == 0 and is_female:
                test_pred.loc[idx, 'Survived'] = 0
                flip_die += 1

    print(f"Group Rules: {flip_live} Boys Saved, {flip_die} Women Doomed.")
    
    # --------------------------------------------------------------------------
    # RULE 3: The "Doom of the 3rd Class" (Family Size > 4)
    # --------------------------------------------------------------------------
    # Investigation showed Pclass 3 women with FamilySize > 4 have 0% survival 
    # (unless the group check above saved them, but usually the whole group dies).
    # We need to apply this *after* the group check to catch those without Train group members.
    
    doom_count = 0
    
    for idx, row in test_pred.iterrows():
        # Only check Females (Males already 0)
        if row['Sex'] == 'female' and row['Pclass'] == 3:
            # Get Family Size
            fsize = combined.loc[891+idx, 'FamilySize']
            
            if fsize > 4:
                # Check if we already doomed her via Group Rule?
                # If Survived is already 0, no change.
                if test_pred.loc[idx, 'Survived'] == 1:
                    # DOOM HER
                    test_pred.loc[idx, 'Survived'] = 0
                    doom_count += 1
                    
    print(f"Doom Rule: {doom_count} Large-Family Pclass 3 Women Doomed.")
    
    # --------------------------------------------------------------------------
    # RULE 4: The "Andersson/Sage" Check (Surname-Based Doom)
    # --------------------------------------------------------------------------
    # Some families are split across tickets but all die.
    # Surnames: Sage, Goodwin, Panula, Rice, Skoog, Lefebre
    # We check if the Surname *globally* in Train has 0% survival.
    
    surname_survival = {}
    for s, grp in combined.groupby('Surname'):
        if len(grp) > 2: # Minimum size to be statistically relevant
            known = grp[grp['Survived'].notna()]
            if len(known) > 0:
                if known['Survived'].mean() == 0.0:
                    surname_survival[s] = 0
    
    surname_doom = 0
    for idx, row in test_pred.iterrows():
        if row['Sex'] == 'female' and test_pred.loc[idx, 'Survived'] == 1:
            sname = combined.loc[891+idx, 'Surname']
            if sname in surname_survival:
                test_pred.loc[idx, 'Survived'] = 0
                surname_doom += 1
                
    print(f"Surname Doom: {surname_doom} Women Doomed (e.g., Sage/Goodwin).")

    # --------------------------------------------------------------------------
    # RULE 5: The "Boy" Rescue (Master in Pclass 1/2)
    # --------------------------------------------------------------------------
    # Masters in Pclass 1 and 2 almost always survive.
    # Baseline (Male=0) kills them.
    # Group check might save them, but if they are alone/no-train-group, we need to save them.
    
    boy_rescue = 0
    for idx, row in test_pred.iterrows():
        title = combined.loc[891+idx, 'Title']
        pclass = row['Pclass']
        
        if title == 'Master' and pclass <= 2:
            if test_pred.loc[idx, 'Survived'] == 0:
                test_pred.loc[idx, 'Survived'] = 1
                boy_rescue += 1
                
    print(f"Boy Rescue: {boy_rescue} Pclass 1/2 Masters Saved.")

    # Save
    test_pred[['PassengerId', 'Survived']].astype(int).to_csv('submissions/submission_super_wcg.csv', index=False)
    print("Saved to submissions/submission_super_wcg.csv")

if __name__ == "__main__":
    get_super_wcg_model()
