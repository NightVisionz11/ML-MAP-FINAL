import pandas as pd

df = pd.read_csv("data/train.csv")
print(df["Misconception"].value_counts().head(20))