import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("sms_data.csv")
X = df['text'].values
y = df['label'].map({'ham':0, 'spam':1}).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
vec = TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_features=5000)
X_train_vec = vec.fit_transform(X_train)
X_test_vec = vec.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['ham','spam']))

joblib.dump(model, "model.pkl")
joblib.dump(vec, "vectorizer.pkl")
print("Saved model.pkl and vectorizer.pkl")