import nltk
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from nltk.corpus import movie_reviews, stopwords

# Stop words


# Prepare the data
nltk.download("movie_reviews")


# Load the dataset
document = [
    (" ".join(movie_reviews.words(fileid)), category)
    for category in movie_reviews.categories()
    for fileid in movie_reviews.fileids()
]


# Creating dataframe

df = pd.DataFrame(document, columns=["reviews", "sentiment"])

# Converting into vector 

vector = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1,2)
)
X = vector.fit_transform(df["reviews"])
y = df["sentiment"]

# Spliting data and training them
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train a Naive Bayer model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print(f"Accuracy Score: {accuracy_score(y_test, y_pred)}")
print(f"Classification Report: {classification_report(y_test, y_pred)}")

# Define a range of alpha value to test
param_grid = {'alpha': [0.1, 0.5, 1.0, 5.0, 10.0]}

grid_search = GridSearchCV(MultinomialNB(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

print(f"Best Alpha: {grid_search.best_params_}")
print(f"Best accuracy: {grid_search.best_score_}")

# This runs the model 5 times on different data splits and returns the scores
score = cross_val_score(model, X, y, cv=5)
print(f"Average Accuracy: {score.mean()}")

# Prediction
def predict_sentiment(text):
    text_vector = vector.transform([text])
    prediction = model.predict(text_vector)
    return prediction[0]

text_sentiment = input(str("Enter your sentiment: "))
print(predict_sentiment(text_sentiment))