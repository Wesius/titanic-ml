
import pandas as pd
import numpy as np

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 1000)

def clean_ticket(t):
    t = str(t)
    t = t.replace('.', '').replace('/', '').strip().split(' ')[-1]
    if not t.isdigit():
        return "X"
    return t

def investigate():
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    train['set'] = 'train'
    test['set'] = 'test'
    
    test['Survived'] = np.nan
    combined = pd.concat([train, test], ignore_index=True)
    
    combined['Surname'] = combined['Name'].apply(lambda x: x.split(',')[0].strip())
    combined['TicketClean'] = combined['Ticket'].apply(clean_ticket)
    combined['Title'] = combined['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    
    # 1. Identify Groups
    # Group by TicketClean
    ticket_counts = combined['TicketClean'].value_counts()
    combined['TicketCount'] = combined['TicketClean'].map(ticket_counts)
    
    print("--- INVESTIGATION 1: Mixed Survival Groups (Train Set) ---")
    # Find groups in Train where survival is mixed (0 and 1)
    # This helps identify where the 'Family Survival' rule fails
    
    train_subset = combined[combined['Survived'].notna()]
    
    mixed_groups = []
    for t, grp in train_subset.groupby('TicketClean'):
        if len(grp) > 1:
            s = grp['Survived'].unique()
            if len(s) > 1: # Both 0 and 1 present
                mixed_groups.append(t)
                
    print(f"Found {len(mixed_groups)} mixed survival ticket groups in Train.")
    
    # Display a few mixed groups to see what's happening
    if len(mixed_groups) > 0:
        print("\nExample Mixed Groups:")
        for t in mixed_groups[:5]:
            print(f"\nTicket: {t}")
            print(combined[combined['TicketClean'] == t][['Survived', 'Name', 'Sex', 'Age', 'Title', 'Pclass', 'Fare']])

    print("\n\n--- INVESTIGATION 2: Train-Test Split Groups ---")
    # Find groups that exist in BOTH Train and Test
    # These are the ones our model gains the most information from.
    
    # We use the combined dataframe which has TicketClean
    train_part = combined[combined['set'] == 'train']
    test_part = combined[combined['set'] == 'test']
    
    train_tickets = set(train_part['TicketClean'].unique())
    test_tickets = set(test_part['TicketClean'].unique())
    common_tickets = train_tickets.intersection(test_tickets)
    
    print(f"Found {len(common_tickets)} tickets shared between Train and Test.")
    
    # Let's look at high-value shared tickets (where Train part has clear signal)
    print("\nPotentially High-Value Shared Groups (Train signal -> Test):")
    
    for t in list(common_tickets):
        grp = combined[combined['TicketClean'] == t]
        train_part = grp[grp['Survived'].notna()]
        test_part = grp[grp['Survived'].isna()]
        
        if len(train_part) > 0 and len(test_part) > 0:
            # Check if train part is unanimous
            s_mean = train_part['Survived'].mean()
            if s_mean == 0 or s_mean == 1:
                print(f"\nTicket: {t} | Signal: {'ALL DIED' if s_mean==0 else 'ALL SURVIVED'}")
                print(grp[['Survived', 'Name', 'Sex', 'Age', 'Title', 'Pclass']])

    print("\n\n--- INVESTIGATION 3: The 'Andersson' / Large Family Problem ---")
    # Large families often die in 3rd class. Let's check specific surnames.
    target_surnames = ['Andersson', 'Sage', 'Goodwin', 'Asplund', 'Panula', 'Rice']
    for name in target_surnames:
        grp = combined[combined['Surname'] == name]
        if len(grp) > 0:
            print(f"\nFamily: {name} (Ticket Count: {len(grp)})")
            print(grp[['Survived', 'Name', 'Ticket', 'Sex', 'Age', 'Pclass']])

if __name__ == "__main__":
    investigate()
