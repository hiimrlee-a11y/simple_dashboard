import pandas as pd
import numpy as np
import json

df = pd.read_csv('titanic.csv')

print("=== Original Data Info ===")
print(f"Shape: {df.shape}")
print(f"Missing:\n{df.isnull().sum()}")
print(f"\nAGE missing: {df['AGE'].isnull().sum()} ({df['AGE'].isnull().mean()*100:.1f}%)")
print(f"CARBIN missing: {df['CARBIN'].isnull().sum()} ({df['CARBIN'].isnull().mean()*100:.1f}%)")
print(f"EMBARKED missing: {df['EMBARKED'].isnull().sum()}")

df_clean = df.copy()

df_clean['AGE'] = df_clean['AGE'].fillna(df_clean['AGE'].median())

df_clean['CARBIN'] = df_clean['CARBIN'].fillna('Unknown')
df_clean['HAS_CABIN'] = (df_clean['CARBIN'] != 'Unknown').astype(int)
df_clean['DECK'] = df_clean['CARBIN'].str[0].fillna('U')

df_clean['EMBARKED'] = df_clean['EMBARKED'].fillna(df_clean['EMBARKED'].mode()[0])

df_clean['FAMILY_SIZE'] = df_clean['SIBSP'] + df_clean['PARCH'] + 1
df_clean['IS_ALONE'] = (df_clean['FAMILY_SIZE'] == 1).astype(int)

df_clean['TITLE'] = df_clean['NAME'].str.extract(r' ([A-Za-z]+)\.', expand=False)
title_map = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
    'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
    'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs', 'Don': 'Rare',
    'Lady': 'Rare', 'Sir': 'Rare', 'Jonkheer': 'Rare', 'Capt': 'Rare',
    'Countess': 'Rare', 'Dona': 'Rare'
}
df_clean['TITLE'] = df_clean['TITLE'].map(title_map).fillna('Rare')

Q1 = df_clean['FARE'].quantile(0.25)
Q3 = df_clean['FARE'].quantile(0.75)
IQR = Q3 - Q1
df_clean['FARE_OUTLIER'] = ((df_clean['FARE'] < Q1 - 1.5*IQR) | (df_clean['FARE'] > Q3 + 1.5*IQR)).astype(int)

df_clean.to_csv('titanic_cleaned.csv', index=False)

print("\n=== Cleaned Data Info ===")
print(f"Shape: {df_clean.shape}")
print(f"Missing:\n{df_clean.isnull().sum()}")

stats = {
    "total_passengers": int(len(df_clean)),
    "survived": int(df_clean['SURVIVED'].sum()),
    "survival_rate": float(df_clean['SURVIVED'].mean() * 100),
    "by_sex": df_clean.groupby('SEX')['SURVIVED'].agg(['count', 'sum', 'mean']).round(3).to_dict(),
    "by_class": df_clean.groupby('PCLASS')['SURVIVED'].agg(['count', 'sum', 'mean']).round(3).to_dict(),
    "by_embarked": df_clean.groupby('EMBARKED')['SURVIVED'].agg(['count', 'sum', 'mean']).round(3).to_dict(),
    "age_stats": df_clean['AGE'].describe().round(2).to_dict(),
    "fare_stats": df_clean['FARE'].describe().round(2).to_dict(),
    "family_survival": df_clean.groupby('FAMILY_SIZE')['SURVIVED'].mean().round(3).to_dict(),
    "title_survival": df_clean.groupby('TITLE')['SURVIVED'].mean().round(3).to_dict(),
    "deck_survival": df_clean.groupby('DECK')['SURVIVED'].mean().round(3).to_dict(),
    "alone_survival": df_clean.groupby('IS_ALONE')['SURVIVED'].mean().round(3).to_dict(),
}

with open('analysis_results.json', 'w') as f:
    json.dump(stats, f, indent=2)

print("\n=== Key Insights ===")
print(f"Overall survival rate: {stats['survival_rate']:.1f}%")
for sex in ['female', 'male']:
    if sex in stats['by_sex']['mean']:
        print(f"{sex.capitalize()} survival: {stats['by_sex']['mean'][sex]*100:.1f}%")
for cls in [1, 2, 3]:
    if cls in stats['by_class']['mean']:
        print(f"Class {cls} survival: {stats['by_class']['mean'][cls]*100:.1f}%")