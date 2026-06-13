# -*- coding: utf-8 -*-
"""
Course: Data Science: Machine Learning and Natural Language Processing
Final Project: Sentiment Analysis on IMDB Movie Reviews
Author: Liao Yijing
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

import nltk
# Download required NLTK data (silent mode to prevent console clutter)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score

# =============================================================================
# 1. TEXT PRE-PROCESSING UTILITIES (Based on Course Methodology)
# =============================================================================

def clean_txt(str_in):
    """
    Cleans the input string by removing non-alphabetic characters.
    Retains single quotes and converts the string to lowercase.
    """
    cln_txt = re.sub("[^A-Za-z']+", " ", str_in).strip().lower()
    return cln_txt

def rem_sw(str_in):
    """
    Removes standard NLTK English stopwords.
    Injects custom domain-specific stopwords to enhance model focus.
    """
    sw = list(set(stopwords.words('english')))
    # Adding custom stopwords highly frequent in movie reviews but lack sentiment
    custom_sw = ['movie', 'film', 'one', 'see', 'make', 'watch', 'even', 'time']
    sw.extend(custom_sw)
    
    tmp_ar = [w for w in str_in.split() if w not in sw]
    return " ".join(tmp_ar)

def ps_lemma(str_in, mode="lemma"):
    """
    Applies WordNetLemmatizer to extract canonical word forms.
    """
    tmp_ar = []
    lemmatizer = WordNetLemmatizer()
    for c in str_in.split():
        tmp_ar.append(lemmatizer.lemmatize(c))
    return " ".join(tmp_ar)

# =============================================================================
# 2. MAIN PIPELINE: DATA LOADING & CLEANING
# =============================================================================

print("Step 1: Initializing paths and loading dataset...")
# Using the exact absolute path you provided
data_path = r"C:\Users\Lenovo\Desktop\NLP_Final_Project\data\IMDB_Dataset.csv"
out_path = r"C:\Users\Lenovo\Desktop\NLP_Final_Project\output\\"

# Ensure the output directory exists
if not os.path.exists(out_path):
    os.makedirs(out_path)

# Load dataset (Sampling the first 5000 rows to ensure fast execution time)
try:
    raw_data = pd.read_csv(data_path).dropna()
except FileNotFoundError:
    print(f"\nError: Could not find the file at {data_path}.")
    print("Please make sure the file name and path are exactly correct!")
    exit()

df = raw_data.iloc[:5000].copy() 

print("Step 2: Executing text pre-processing pipeline...")
# Apply standard NLP cleaning pipeline
df["clean_review"] = df["review"].apply(clean_txt)
df["body_sw"] = df["clean_review"].apply(rem_sw)
df["body_processed"] = df["body_sw"].apply(lambda x: ps_lemma(x, mode="lemma"))

# Convert categorical labels to numerical binary formats
df["label"] = df["sentiment"].map({'positive': 1, 'negative': 0})

# =============================================================================
# 3. VISUALIZATION: WORD CLOUD GENERATION
# =============================================================================

print("Step 3: Generating WordCloud visualizations...")
pos_text = df[df['label'] == 1]['body_processed'].str.cat(sep=" ")

# Generate word cloud for positive reviews
wordcloud = WordCloud(width=800, height=400, 
                      background_color='black', 
                      colormap='Greens',
                      max_words=100).generate(pos_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.title("High Frequency Terms in Positive Reviews", fontsize=16, color='black')
plt.axis('off')
plt.tight_layout()
plt.savefig(out_path + "positive_wordcloud.png", dpi=300)
plt.close()
print(f"WordCloud successfully saved to {out_path}")

# =============================================================================
# 4. FEATURE ENGINEERING & VECTORIZATION
# =============================================================================

print("Step 4: Constructing TF-IDF feature matrix...")
# Utilizing Unigrams and Bigrams to capture contextual sentiment
tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
X_features = tfidf_vec.fit_transform(df["body_processed"]).toarray()
y_labels = df["label"].values

# Split data into 80% training and 20% validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y_labels, test_size=0.20, random_state=42
)

# =============================================================================
# 5. MACHINE LEARNING MODELING & GRID SEARCH
# =============================================================================

print("Step 5: Training Gaussian Naive Bayes with GridSearchCV...")
# Implement GridSearchCV to find the optimal smoothing parameter
gnb = GaussianNB()
parameters = {"var_smoothing": [1e-9, 1e-5, 1e-3, 1e-1]}

clf = GridSearchCV(gnb, parameters, cv=3, scoring='accuracy')
clf.fit(X_train, y_train)

best_model = clf.best_estimator_
print(f"Optimal Hyperparameters: {clf.best_params_}")

# =============================================================================
# 6. EVALUATION & CONFUSION MATRIX
# =============================================================================

print("Step 6: Evaluating model performance...")
y_pred = best_model.predict(X_test)

# Calculate standard metrics
acc = accuracy_score(y_test, y_pred)
metrics = pd.DataFrame(precision_recall_fscore_support(y_test, y_pred, average='weighted'))
metrics.index = ["Precision", "Recall", "F1-Score", "Support"]

print(f"\nModel Accuracy: {acc * 100:.2f}%")
print("\nEvaluation Metrics:")
print(metrics.iloc[:3, :1].to_string(header=False))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative', 'Positive'], 
            yticklabels=['Negative', 'Positive'])
plt.ylabel('Actual Sentiment')
plt.xlabel('Predicted Sentiment')
plt.title('Confusion Matrix: Gaussian Naive Bayes')
plt.tight_layout()
plt.savefig(out_path + "confusion_matrix.png", dpi=300)
plt.close()

print(f"Confusion Matrix successfully saved to {out_path}")
print("\n--- Pipeline Execution Completed Successfully ---")