
import pandas as pd
import numpy as np

def investigate_large_families():
    train = pd.read_csv('data/train.csv')
    
    # Feature Engineering
    train['FamilySize'] = train['SibSp'] + train['Parch'] + 1
    train['Surname'] = train['Name'].apply(lambda x: x.split(',')[0].strip())
    
    # Filter: Women in Pclass 3
    women_p3 = train[(train['Sex'] == 'female') & (train['Pclass'] == 3)]
    
    print("--- Pclass 3 Women Survival by Family Size ---")
    print(women_p3.groupby('FamilySize')['Survived'].agg(['count', 'mean']))
    
    print("\n--- Specific Large Families in Pclass 3 (Size > 4) ---")
    large_fam_women = women_p3[women_p3['FamilySize'] > 4]
    print(large_fam_women.groupby('Surname')['Survived'].agg(['count', 'mean', 'sum']))
    
    # Filter: Men in Pclass 1
    men_p1 = train[(train['Sex'] == 'male') & (train['Pclass'] == 1)]
    print("\n--- Pclass 1 Men Survival ---")
    print(f"Overall: {men_p1['Survived'].mean():.2%}")
    
    # Do they have family?
    print("\nSurvival by FamilySize (Pclass 1 Men):")
    print(men_p1.groupby('FamilySize')['Survived'].agg(['count', 'mean']))
    
    # Check 'Title' influence (Dr, Col, Sir, etc)
    men_p1['Title'] = men_p1['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    print("\nSurvival by Title (Pclass 1 Men):")
    print(men_p1.groupby('Title')['Survived'].agg(['count', 'mean']))

if __name__ == "__main__":
    investigate_large_families()
