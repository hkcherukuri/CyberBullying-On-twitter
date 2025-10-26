import pickle

# Load the trained model (example: Logistic Regression)
model = pickle.load(open("LogisticRegression.pkl", "rb"))

# Load the TF-IDF vectorizer
vectorizer = pickle.load(open("tfidfvectoizer.pkl", "rb"))

def predict_tweet(tweet):
    # Transform input text
    features = vectorizer.transform([tweet])
    
    # Predict
    prediction = model.predict(features)[0]

    if prediction == 1:
        return "⚠️ Cyberbullying detected!"
    else:
        return "✅ Not cyberbullying."

# --------------------------
# Example tweets to test
# --------------------------
tweets = [
    "You are such a loser, nobody likes you.",  # bullying
    "Have a nice day, my friend!",             # not bullying
    "I hate you, go away.",                    # bullying
    "You are doing great, keep it up!"         # not bullying
]

for t in tweets:
    print(f"Tweet: {t}")
    print("Result:", predict_tweet(t))
    print("-" * 50)
