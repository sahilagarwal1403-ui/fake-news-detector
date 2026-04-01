import pandas as pd

fake = pd.read_csv('Fake.csv')
real = pd.read_csv('True.csv')

fake['label'] = 0
real['label'] = 1

df = pd.concat([fake, real], ignore_index=True)
df['content'] = df['title'] + " " + df['text']
df = df[['content', 'label']]
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv('news_data.csv', index=False)
print(f"Dataset ready! Total rows: {len(df)}")
print(df['label'].value_counts())