#install dependies
pip install streamlit tweepy nltk scikit-learn

import streamlit as st
import tweepy
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

# --- Twitter API credentials ---
API_KEY = "YOUR_API_KEY"
API_SECRET = "YOUR_API_SECRET"
ACCESS_TOKEN = "YOUR_ACCESS_TOKEN"
ACCESS_SECRET = "YOUR_ACCESS_SECRET"

# --- Authenticate with Twitter ---
auth = tweepy.OAuth1UserHandler(API_KEY, API_SECRET, ACCESS_TOKEN, ACCESS_SECRET)
api = tweepy.API(auth)

# --- Download VADER lexicon ---
nltk.download('vader_lexicon')

# --- Custom Transformer for VADER Features ---
class VaderSentimentTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        features = []
        for text in X:
            scores = self.sia.polarity_scores(text)
            features.append([scores['neg'], scores['neu'], scores['pos'], scores['compound']])
        return np.array(features)

# --- Example training data (replace with real dataset for better accuracy) ---
texts = [
    "I love this product! It's amazing and works perfectly.",
    "This is the worst service I have ever experienced.",
    "It's okay, not great but not terrible either.",
    "Absolutely fantastic experience, will buy again!",
    "Terrible quality, broke after one use.",
    "Meh, it’s fine I guess."
]
labels = [1, 0, 2, 1, 0, 2]  # 1=Positive, 0=Negative, 2=Neutral

# --- Build hybrid feature extractor ---
vectorizer = TfidfVectorizer()
vader_transformer = VaderSentimentTransformer()
combined_features = FeatureUnion([
    ("tfidf", vectorizer),
    ("vader", vader_transformer)
])

# --- Train model ---
X_train_combined = combined_features.fit_transform(texts)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_combined, labels)

# --- Streamlit UI ---
st.title("📊 Live Twitter Sentiment Dashboard")
st.markdown("Analyze tweets in real-time using a **Hybrid NLP Model (VADER + ML)**")

keyword = st.text_input("Enter keyword or hashtag:", "AI")
tweet_count = st.slider("Number of tweets to fetch:", 5, 50, 10)

if st.button("Analyze Tweets"):
    tweets = api.search_tweets(q=keyword, lang="en", count=tweet_count, tweet_mode="extended")
    
    pos_count, neg_count, neu_count = 0, 0, 0
    for tweet in tweets:
        text = tweet.full_text
        features = combined_features.transform([text])
        pred = model.predict(features)[0]
        sentiment = {1: "Positive", 0: "Negative", 2: "Neutral"}[pred]
        
        if sentiment == "Positive":
            pos_count += 1
        elif sentiment == "Negative":
            neg_count += 1
        else:
            neu_count += 1
        
        st.write(f"**Tweet:** {text}")
        st.write(f"**Sentiment:** {sentiment}")
        st.markdown("---")
    
    # Display sentiment summary
    st.subheader("📈 Sentiment Summary")
    st.bar_chart({
        "Positive": [pos_count],
        "Negative": [neg_count],
        "Neutral": [neu_count]
    })
#code for running the dashboard
streamlit run app.py
# expected results
#1-auto refresh for live streaming
#2-store result in database for future referral purposes
