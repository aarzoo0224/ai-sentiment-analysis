import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# ---------------------------
# 1. LOAD DATASET
# ---------------------------
df = pd.read_csv("amazon_alexa.tsv", sep="\t", quotechar='"')  # Kaggle dataset

# columns: verified_reviews, feedback, rating

X = df["verified_reviews"]
# Create balanced sentiment labels: ratings 1-2 = Negative (0), 3 = Neutral (1), 4-5 = Positive (2)
y = df["rating"].apply(lambda x: 0 if x <= 2 else (1 if x == 3 else 2))

# ---------------------------
# 2. TEXT PREPROCESSING (basic)
# ---------------------------
X = X.fillna("")

# ---------------------------
# 3. TF-IDF VECTORIZATION
# ---------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2),
    stop_words="english"
)

X_tfidf = vectorizer.fit_transform(X)

# ---------------------------
# 4. TRAIN TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. TRAIN SVM MODEL
# ---------------------------
model = LinearSVC()
model.fit(X_train, y_train)

# ---------------------------
# 6. TEST ACCURACY
# ---------------------------
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# ---------------------------
# 7. SAVE MODELS (.pkl FILES)
# ---------------------------
pickle.dump(model, open("svm.pkl", "wb"))
pickle.dump(vectorizer, open("tfidf.pkl", "wb"))

print("Models saved successfully!")