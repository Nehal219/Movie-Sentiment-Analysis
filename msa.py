import pandas as pd
import numpy as np
import re
import nltk
import spacy
import emoji
import matplotlib.pyplot as plt
import seaborn as sns

from langdetect import detect

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')
nltk.download('wordnet')


nlp = spacy.load("en_core_web_sm")


df = pd.read_csv(r"./Movie Sentiment Analysis/Dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nSentiment Counts:")
print(df['sentiment'].value_counts())


stop_words = set(stopwords.words('english'))   #NLP tools

stemmer = PorterStemmer()

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):              #processing

    text = text.lower()

    text = emoji.replace_emoji(text, replace='')

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    stemmed_words = [stemmer.stem(word) for word in words]

    lemmatized_words = [lemmatizer.lemmatize(word) for word in stemmed_words]

    return " ".join(lemmatized_words)


df['clean_review'] = df['review'].apply(preprocess_text)    #preprocessing

print("\nCleaned Reviews:")
print(df[['review', 'clean_review']].head())

sample_text = df['review'][0]           #POS Tagging

doc = nlp(sample_text)

print("\nPOS TAGGING EXAMPLE:\n")

for token in doc[:15]:
    print(token.text, " ---> ", token.pos_)


print("\nNAMED ENTITIES:\n")        #NER

for ent in doc.ents:
    print(ent.text, " ---> ", ent.label_)


print("\nLANGUAGE DETECTION:\n")        #Language Detection

lang = detect(df['review'][0])

print("Detected Language:", lang)


df['sentiment'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})


X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'],
    df['sentiment'],
    test_size=0.2,
    random_state=42
)


bow = CountVectorizer(                      #BoW
    max_features=5000,
    ngram_range=(1,2)
)

X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

print("\nBag of Words Shape:")
print(X_train_bow.shape)


tfidf = TfidfVectorizer(                    #tf -idf
    max_features=5000,
    ngram_range=(1,2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Shape:")
print(X_train_tfidf.shape)


print("\nSparse Matrix Example:")
print(X_train_tfidf)


models = {                                  #model train

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "SVM": LinearSVC()
}


for name, model in models.items():          # Evaluate

    print("\n")
    print("="*50)

    print(f"MODEL: {name}")

    print("="*50)

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:")
    print(accuracy)

    print("\nClassification Report:\n")

    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"Confusion Matrix - {name}")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()


sample_reviews = [                              # custom testing

    "This movie was absolutely fantastic. I loved it!",

    "Worst movie ever. Waste of time."
]

sample_clean = [
    preprocess_text(review)
    for review in sample_reviews
]

sample_vector = tfidf.transform(sample_clean)

best_model = LogisticRegression(max_iter=1000)

best_model.fit(X_train_tfidf, y_train)

predictions = best_model.predict(sample_vector)

for review, pred in zip(sample_reviews, predictions):

    sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"

    print("\nReview:")
    print(review)

    print("Prediction:", sentiment)