
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def analyze_males():
    df = pd.read_csv('data/train.csv')
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Filter Adult Males
    # We consider "Boy" as Master or Age < 14
    # So Adult Male is NOT Master AND (Age >= 14 OR Age is NaN)
    # Actually, let's just look at non-Masters for simplicity, then filter age. 
    
    males = df[(df['Sex'] == 'male') & (df['Title'] != 'Master')].copy()
    males['Age'] = males['Age'].fillna(30) # Fill with arbitrary adult age
    males = males[males['Age'] >= 14]
    
    print(f"Total Adult Males: {len(males)}")
    print(f"Survived: {males['Survived'].sum()} ({males['Survived'].mean():.2%})")
    
    print("\nSurvival by Pclass:")
    print(males.groupby('Pclass')['Survived'].agg(['count', 'mean']))
    
    print("\nSurvival by Embarked:")
    print(males.groupby('Embarked')['Survived'].agg(['count', 'mean']))
    
    # Check if being alone matters
    males['FamilySize'] = males['SibSp'] + males['Parch'] + 1
    print("\nSurvival by FamilySize:")
    print(males.groupby('FamilySize')['Survived'].agg(['count', 'mean']))
    
    # Check High Fare
    males['HighFare'] = males['Fare'] > 50
    print("\nSurvival by High Fare (>50):")
    print(males.groupby('HighFare')['Survived'].agg(['count', 'mean']))

if __name__ == "__main__":
    analyze_males()
