import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('WELFake_Dataset.csv')

# Display basic information
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Class distribution
print("\nClass Distribution:")
print(df['label'].value_counts())

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Save a class distribution plot
plt.figure(figsize=(8, 6))
sns.countplot(x='label', data=df)
plt.title('Distribution of Fake vs Real News')
plt.xlabel('Label (0=Fake, 1=Real)')
plt.ylabel('Count')
plt.savefig('class_distribution.png')
plt.close()

print("\nAnalysis complete. Class distribution plot saved as 'class_distribution.png'")