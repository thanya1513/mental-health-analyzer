import pandas as pd

df = pd.read_csv("mood_dataset_300.csv")
print("📊 Label Counts:")
print(df['label'].value_counts())
