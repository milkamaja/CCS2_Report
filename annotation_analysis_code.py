df1 = pd.read_csv('emoji_mixed_functions_annotation.csv', sep=';')
df2 = pd.read_csv('emoji_mixed_functions_annotation_batch2.csv', sep=';')
df_combined = pd.concat([df1, df2], ignore_index=True)
df_combined.to_csv('emoji_mixed_functions_combined_1000.csv', index=False)

import random
import pandas as pd
import numpy as np
from datasets import load_dataset

random.seed(999)
np.random.seed(999)
 
df = pd.read_csv('emoji_mixed_functions_combined_1000.csv', sep=';', on_bad_lines='skip', engine='python')
print(f"Total tweets: {len(df)}")

# MARK TWEETS TO EXCLUDE
 
df['function'] = df['function'].astype(str)

# Separate excluded 
df_excluded = df[df['function'].str.upper() == 'X']
df_keep = df[df['function'].isin(['0', '1'])]

print(f"\nAfter marking:")
print(f"  Kept (0 or 1): {len(df_keep)} tweets")
print(f"  Excluded (X):  {len(df_excluded)} tweets")

# Per-emoji
print(f"\nExcluded tweets per emoji:")
for emoji in sorted(df['emoji'].unique()):
    excl = df_excluded[df_excluded['emoji'] == emoji]
    kept = df_keep[df_keep['emoji'] == emoji]
    print(f"  {emoji}: {len(excl)} excluded, {len(kept)} kept")

target_per_emoji = 200
replacements_needed = {}

for emoji in sorted(df['emoji'].unique()):
    kept_count = len(df_keep[df_keep['emoji'] == emoji])
    needed = target_per_emoji - kept_count
    replacements_needed[emoji] = max(0, needed)
    print(f"  {emoji}: need {needed} replacements")

 
# SAMPLE REPLACEMENT 
 
dataset = load_dataset("tweet_eval", "emoji")
train_data = dataset['train']

label2id = {
    '❤': 0, '😍': 1, '😂': 2, '💕': 3, '🔥': 4,
    '😊': 5, '😎': 6, '✨': 7, '💙': 8, '😘': 9,
    '📷': 10, '🇺🇸': 11, '☀': 12, '💜': 13, '😉': 14,
    '💯': 15, '😁': 16, '🎄': 17, '📸': 18, '😜': 19
}

target_emojis = ['❤', '🔥', '💯', '😂', '✨']
target_ids = [label2id[emoji] for emoji in target_emojis]

LOWER_CHAR = 20
UPPER_CHAR = 200

used_texts = set(df['text'].str.strip().tolist())

def filter_fn(example):
    length = len(example['text'])
    text_stripped = example['text'].strip()
    return (
        (example['label'] in target_ids) and
        (LOWER_CHAR <= length <= UPPER_CHAR) and
        (text_stripped not in used_texts)
    )

filtered_data = train_data.filter(filter_fn)

# Group available tweets by label
tweets_by_label = defaultdict(list)
for example in filtered_data:
    tweets_by_label[example['label']].append(example['text'])

# Sample replacements
new_samples = []
for emoji_char in target_emojis:
    label_id = label2id[emoji_char]
    needed = replacements_needed[emoji_char]
    available = tweets_by_label[label_id]
    
    if needed > 0 and len(available) >= needed:
        chosen = random.sample(available, needed)
        for text in chosen:
            new_samples.append({
                'tweet_id': None,  
                'label_id': label_id,
                'emoji': emoji_char,
                'text': text,
                'function': None 
            })
        

df_replacements = pd.DataFrame(new_samples)
print(f"\nReplacement tweets to annotate: {len(df_replacements)}")

 
# COMBINE KEPT + REPLACEMENTS
 
df_keep = df_keep.copy()
df_keep['function'] = df_keep['function'].astype(int)

if len(df_replacements) > 0:
    df_replacements['tweet_id'] = range(len(df_keep), len(df_keep) + len(df_replacements))
    df_final = pd.concat([df_keep, df_replacements], ignore_index=True)
else:
    df_final = df_keep.copy()

print(f"\nFinal dataset: {len(df_final)} tweets")
print(f"Per emoji:")
for emoji in target_emojis:
    count = len(df_final[df_final['emoji'] == emoji])
    print(f"  {emoji}: {count}")


# replacements to a new csv for annotation
if len(df_replacements) > 0:
    df_replacements.to_csv('emoji_replacements_to_annotate.csv', index=False, sep=',')
    print(f"\nSaved {len(df_replacements)} replacements")

# kept tweets
df_keep.to_csv('emoji_kept_after_exclusion.csv', index=False, sep=',')
print(f"Saved {len(df_keep)} kept tweets")


# analysis part

from scipy.stats import mannwhitneyu
from collections import Counter
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('emoji_mixed_functions_combined_1000.csv', sep=',', on_bad_lines='skip', engine='python')
df['function'] = pd.to_numeric(df['function'], errors='coerce')
df = df.dropna(subset=['function'])
df['function'] = df['function'].astype(int)

print(f"Loaded: {len(df)} tweets")
print(f"Semantic (1): {sum(df['function']==1)}, Paralinguistic (0): {sum(df['function']==0)}")

 
# FEATURE EXTRACTION
 
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
analyzer = SentimentIntensityAnalyzer()

def extract_features(text):
    features = {}
    text = str(text)
    doc = nlp(text[:500])
    tokens = [t.text for t in doc if not t.is_space]
    
    features['token_count'] = len(tokens)
    features['char_length'] = len(text)
    
    content_pos = {'NOUN', 'VERB', 'ADJ', 'ADV'}
    content_tokens = [t.text for t in doc if t.pos_ in content_pos]
    features['content_ratio'] = len(content_tokens) / len(tokens) if tokens else 0
    
    scores = analyzer.polarity_scores(text)
    features['sentiment_compound'] = scores['compound']
    features['sentiment_intensity'] = abs(scores['compound'])
    
    word_freq = Counter([t.lower() for t in tokens if t.isalpha()])
    total_words = sum(word_freq.values())
    if total_words > 0:
        probs = [c/total_words for c in word_freq.values()]
        features['word_entropy'] = -sum(p * np.log2(p) for p in probs if p > 0)
    else:
        features['word_entropy'] = 0
    
    features['hashtag_count'] = text.count('#')
    features['mention_count'] = text.count('@')
    features['exclamation_count'] = text.count('!')
    
    return features

feature_dicts = []
for _, row in df.iterrows():
    feats = extract_features(row['text'])
    feats['function'] = row['function']
    feats['emoji'] = row['emoji']
    feature_dicts.append(feats)

df_feat = pd.DataFrame(feature_dicts)

 
# FULL  ANALYSIS
 
semantic = df_feat[df_feat['function'] == 1]
paralinguistic = df_feat[df_feat['function'] == 0]

features_to_test = [
    'token_count', 'content_ratio', 'word_entropy',
    'sentiment_compound', 'sentiment_intensity',
    'hashtag_count', 'mention_count', 'exclamation_count'
]

  
print(f"FULL DATASET (n={len(df_feat)}): Semantic={len(semantic)} vs Paralinguistic={len(paralinguistic)}")
  

full_results = {}
for feature in features_to_test:
    s_vals = semantic[feature]
    p_vals = paralinguistic[feature]
    stat, p = mannwhitneyu(s_vals, p_vals, alternative='two-sided')
    pooled_sd = np.sqrt((s_vals.var() + p_vals.var()) / 2)
    d = (s_vals.mean() - p_vals.mean()) / pooled_sd if pooled_sd > 0 else 0
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    full_results[feature] = {'s_mean': s_vals.mean(), 'p_mean': p_vals.mean(), 'd': d, 'p': p, 'sig': sig}
    
    print(f"\n{feature}:")
    print(f"  Semantic: {s_vals.mean():.3f} | Paralinguistic: {p_vals.mean():.3f}")
    print(f"  Cohen's d: {d:.3f} | p = {p:.4f} {sig}")

 
# 4. WITHIN-EMOJI ANALYSIS
 
print("WITHIN-EMOJI ANALYSIS")
  
for emoji in ['❤', '🔥', '😂', '✨']:  # Skip 💯 (n=5 Semantic)
    subset = df_feat[df_feat['emoji'] == emoji]
    s_sub = subset[subset['function'] == 1]
    p_sub = subset[subset['function'] == 0]
    
    print(f"\n--- {emoji}: Semantic (n={len(s_sub)}) vs Paralinguistic (n={len(p_sub)}) ---")
    
    for feature in features_to_test:
        s_vals = s_sub[feature]
        p_vals = p_sub[feature]
        
        if len(s_sub) < 5 or len(p_sub) < 5:
            print(f"  {feature}: insufficient data")
            continue
            
        stat, p = mannwhitneyu(s_vals, p_vals, alternative='two-sided')
        pooled_sd = np.sqrt((s_vals.var() + p_vals.var()) / 2)
        d = (s_vals.mean() - p_vals.mean()) / pooled_sd if pooled_sd > 0 else 0
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        
        if p < 0.05:
            print(f"  {feature}: d={d:.3f}, p={p:.4f} {sig}")

#  CLASSIFIER

feature_cols = [
    'token_count', 'content_ratio', 'word_entropy',
    'sentiment_compound', 'sentiment_intensity',
    'hashtag_count', 'mention_count', 'exclamation_count'
]

X = df_feat[feature_cols].values
y = df_feat['function'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(model, X_scaled, y, cv=cv,
                        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])

  
print("CLASSIFIER (5-fold CV, class_weight='balanced')")
  
for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
    vals = scores[f'test_{metric}']
    print(f"  {metric:15s}: {vals.mean():.3f} (±{vals.std():.3f})")

# Feature importance
model.fit(X_scaled, y)
importance = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': model.coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)

  
print("FEATURE IMPORTANCE")
print(importance.to_string(index=False))

# teraz statystyka dlugosc sd itp

df = pd.read_csv('emoji_final_1000_clean.csv', sep=';', on_bad_lines='skip')

lengths = df['text'].str.len()

print(f"\nTotal tweets: {len(df)}")

print(f"\nDescriptive Statistics:")
print(f"  Mean length:   {lengths.mean():.1f} characters")
print(f"  Median length: {lengths.median():.0f} characters")
print(f"  Std deviation: {lengths.std():.1f} characters")
print(f"  Minimum:       {lengths.min()} characters")
print(f"  Maximum:       {lengths.max()} characters")

# count excluded tweets
below_20 = sum(lengths < 20)
above_140 = sum(lengths > 140)

print("\n")
print(f"thresholds:")
print(f"Tweets below 20 characters: {below_20} ({below_20/len(df)*100:.1f}%)")
print(f"Tweets above 140 characters: {above_140} ({above_140/len(df)*100:.1f}%)")

# percentiles
print(f"\nPercentiles:")
for p in [5, 10, 25, 50, 75, 90, 95, 99]:
    print(f"  {p}th percentile: {np.percentile(lengths, p):.0f} characters")
