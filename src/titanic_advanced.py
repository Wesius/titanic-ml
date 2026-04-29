
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Load Data
def load_data():
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    # Store PassengerId for submission
    test_ids = test['PassengerId']
    
    # Merge for uniform preprocessing
    train['set'] = 'train'
    test['set'] = 'test'
    combined = pd.concat([train, test], ignore_index=True)
    
    return train, test, combined, test_ids

# Feature Engineering
def engineer_features(df):
    # 1. Title Extraction
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    title_mapping = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", 
        "Master": "Master", "Dr": "Officer", "Rev": "Officer", 
        "Col": "Officer", "Major": "Officer", "Mlle": "Miss", 
        "Countess": "Royalty", "Ms": "Mrs", "Lady": "Royalty", 
        "Jonkheer": "Royalty", "Don": "Royalty", "Dona" : "Royalty", 
        "Mme": "Mrs", "Capt": "Officer", "Sir": "Royalty"
    }
    df['Title'] = df['Title'].map(title_mapping)
    
    # 2. Family Size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # 3. Ticket Frequency
    df['TicketFreq'] = df.groupby('Ticket')['Ticket'].transform('count')
    
    # 4. Adjusted Family Size (Max of FamilySize and TicketFreq)
    # Many groups travel on same ticket but aren't strict siblings/parch
    df['GroupSize'] = df[['FamilySize', 'TicketFreq']].max(axis=1)
    
    # 5. Surname Extraction
    df['Surname'] = df['Name'].apply(lambda x: x.split(',')[0].strip())
    
    # 6. Family Survival Rate (The "Golden Feature")
    df['Family_Survival'] = 0.5 # Default
    
    # We need to look at surviving relatives in the TRAIN set only to avoid leakage if we were doing this "properly",
    # but for the Kaggle competition context, we use all available information from the Train set to inform the Test set.
    # We iterate over the COMBINED dataframe.
    
    for grp, grp_df in df.groupby(['Surname', 'Fare']):
        # If this group is large enough to be a family
        if (len(grp_df) > 1):
            # Check if anyone in this group has a known Survived status (i.e., is in Train set)
            # We must exclude the passenger themselves from the calculation if they are in the train set
            for ind, row in grp_df.iterrows():
                smax = grp_df.drop(ind)['Survived'].max()
                smin = grp_df.drop(ind)['Survived'].min()
                
                if (smax == 1.0):
                    df.loc[ind, 'Family_Survival'] = 1
                elif (smin == 0.0):
                    df.loc[ind, 'Family_Survival'] = 0

    # Also check Ticket groups (overrides Surname if ticket link is found, as it's tighter)
    for _, grp_df in df.groupby('Ticket'):
        if (len(grp_df) > 1):
            for ind, row in grp_df.iterrows():
                if (row['Family_Survival'] == 0) or (row['Family_Survival'] == 0.5):
                    smax = grp_df.drop(ind)['Survived'].max()
                    smin = grp_df.drop(ind)['Survived'].min()
                    
                    if (smax == 1.0):
                        df.loc[ind, 'Family_Survival'] = 1
                    elif (smin == 0.0):
                        df.loc[ind, 'Family_Survival'] = 0
                        
    # 7. Cabin Deck
    df['Deck'] = df['Cabin'].apply(lambda x: x[0] if pd.notnull(x) else 'M')
    # Group rare decks
    df['Deck'] = df['Deck'].replace(['A', 'B', 'C', 'T'], 'ABC')
    df['Deck'] = df['Deck'].replace(['D', 'E'], 'DE')
    df['Deck'] = df['Deck'].replace(['F', 'G'], 'FG')
    
    # 8. Impute Age
    # Group by Sex, Pclass, and Title to impute
    df['Age'] = df.groupby(['Sex', 'Pclass', 'Title'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # 9. Binning
    df['FareBin'] = pd.qcut(df['Fare'], 5)
    df['AgeBin'] = pd.cut(df['Age'].astype(int), 5)
    
    return df

def preprocess_pipeline(df):
    # Convert categories to codes
    # We use LabelEncoder for tree models usually, but OneHot is often safer for general usage.
    # However, for High Cardinality, Label Encoding is okay for Trees.
    
    label_cols = ['Sex', 'Title', 'Deck', 'Embarked', 'AgeBin', 'FareBin']
    for col in label_cols:
        df[col] = df[col].astype(str)
        df[col] = df[col].fillna('Unknown')
        df[col] = LabelEncoder().fit_transform(df[col])
        
    # Fill missing Fare
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    
    # Select features
    features = ['Pclass', 'Sex', 'Age', 'Fare', 'FamilySize', 
                'TicketFreq', 'Title', 'Deck', 'Family_Survival', 'GroupSize']
    
    return df[features]

def main():
    print("Loading data...")
    train_raw, test_raw, combined, test_ids = load_data()
    
    print("Engineering features...")
    combined = engineer_features(combined)
    
    print("Preprocessing...")
    combined_processed = preprocess_pipeline(combined)
    
    # Split back
    train_X = combined_processed[combined['set'] == 'train']
    train_y = train_raw['Survived']
    test_X = combined_processed[combined['set'] == 'test']
    
    # Scaling (helpful for some models, neutral for trees)
    scaler = StandardScaler()
    train_X = pd.DataFrame(scaler.fit_transform(train_X), columns=train_X.columns)
    test_X = pd.DataFrame(scaler.transform(test_X), columns=test_X.columns)
    
    # Model Setup
    print("Training Ensemble...")
    
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=2,
        random_state=42
    )
    
    # Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    
    # KNN (adds diversity)
    knn = KNeighborsClassifier(n_neighbors=9)
    
    # Voting Classifier
    voting_clf = VotingClassifier(
        estimators=[
            ('rf', rf), 
            ('gb', gb),
            ('knn', knn)
        ],
        voting='soft'
    )
    
    # Cross Validation
    scores = cross_val_score(voting_clf, train_X, train_y, cv=5, scoring='accuracy')
    print(f"CV Scores: {scores}")
    print(f"Mean CV Score: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # Fit on full training data
    voting_clf.fit(train_X, train_y)
    
    # Predict
    predictions = voting_clf.predict(test_X)
    
    # Save
    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': predictions.astype(int)
    })
    
    output_path = 'submissions/submission_advanced.csv'
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")

if __name__ == "__main__":
    main()
