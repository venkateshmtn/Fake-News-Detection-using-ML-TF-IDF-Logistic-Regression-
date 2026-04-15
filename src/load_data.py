import pandas as pd

# Load data
df_fake = pd.read_csv('data/Fake.csv')
df_real = pd.read_csv('data/True.csv')

# Add labels
df_fake['label'] = 0   # Fake
df_real['label'] = 1   # Real

# Combine datasets
df = pd.concat([df_fake, df_real], ignore_index=True)

# Shuffle
df = df.sample(frac=1).reset_index(drop=True)

# Check
print("Shape:", df.shape)
print(df['label'].value_counts())

print(df.head())