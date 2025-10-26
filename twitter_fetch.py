import tweepy
import pandas as pd
import pickle

# Twitter API keys
api_key = "YOUR_API_KEY"
api_secret = "YOUR_API_SECRET"
access_token = "YOUR_ACCESS_TOKEN"
access_secret = "YOUR_ACCESS_SECRET"

# Auth
auth = tweepy.OAuth1UserHandler(api_key, api_secret, access_token, access_secret)
api = tweepy.API(auth)

# Load your trained model
model = pickle.load(open("LinearSVC.pkl", "rb"))
vectorizer = pickle.load(open("tfidfvectorizer.pkl", "rb"))

# Fetch tweets
tweets = api.search_tweets(q="cyberbullying", lang="en", count=10)

for tweet in tweets:
    text = tweet.text
    transformed = vectorizer.transform([text])
    prediction = model.predict(transformed)
    print(text, " -> ", prediction)
