import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
nltk.download('stopwords')
nltk.download('wordnet')
df = pd.read_csv("customer_support_tickets.csv")

print(df.head())
print(df.columns)
df = df[['Ticket Description','Ticket Type','Ticket Priority']]

df.dropna(inplace=True)

df.head()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()

    words = [w for w in words if w not in stop_words]

    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)

df['clean_text'] = df['Ticket Description'].apply(clean_text)
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df['clean_text'])

y = df['Ticket Type']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)     
print("Accuracy:",
      accuracy_score(y_test,predictions))

print(classification_report(
      y_test,
      predictions))
cm = confusion_matrix(y_test,predictions)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
X_priority = tfidf.fit_transform(df['clean_text'])

y_priority = df['Ticket Priority']

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_priority,
    y_priority,
    test_size=0.2,
    random_state=42
)

priority_model = LogisticRegression(max_iter=1000)

priority_model.fit(X_train_p,y_train_p)

priority_pred = priority_model.predict(X_test_p)

print(
    classification_report(
        y_test_p,
        priority_pred
    )
)
new_ticket = [
    "Payment failed but money was deducted from my account"
]

new_ticket_clean = [clean_text(x) for x in new_ticket]

new_vector = tfidf.transform(new_ticket_clean)

category = model.predict(new_vector)[0]

priority = priority_model.predict(new_vector)[0]

print("Category :", category)
print("Priority :", priority)