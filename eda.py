# Author: Your Name
# Project: Fake News Detection System

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

df = pd.read_csv('news_data.csv')
os.makedirs('outputs', exist_ok=True)

# 1. Class Distribution
counts = df['label'].value_counts()
plt.figure(figsize=(6,4))
plt.bar(['Fake','Real'], [counts[0], counts[1]], color=['#e74c3c','#2ecc71'])
plt.title('Class Distribution of News Articles')
plt.ylabel('Number of Articles')
plt.savefig('outputs/class_distribution.png')
plt.close()
print("✅ Class distribution chart saved")

# 2. Article Length Distribution
df['length'] = df['content'].apply(lambda x: len(str(x).split()))
plt.figure(figsize=(8,4))
plt.hist(df[df['label']==0]['length'], bins=50, alpha=0.6, color='#e74c3c', label='Fake')
plt.hist(df[df['label']==1]['length'], bins=50, alpha=0.6, color='#2ecc71', label='Real')
plt.title('Article Length Distribution')
plt.xlabel('Word Count')
plt.ylabel('Frequency')
plt.legend()
plt.savefig('outputs/length_distribution.png')
plt.close()
print("✅ Length distribution chart saved")

# 3. Word Cloud - Fake News
fake_text = ' '.join(df[df['label']==0]['content'].astype(str))
wc = WordCloud(width=800, height=400, background_color='white',
               colormap='Reds').generate(fake_text)
plt.figure(figsize=(10,5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words in Fake News')
plt.savefig('outputs/wordcloud_fake.png')
plt.close()
print("✅ Wordcloud saved")