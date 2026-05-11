import pickle
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "analyzer/svm.pkl")
vect_path = os.path.join(BASE_DIR, "analyzer/tfidf.pkl")
model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vect_path, "rb"))

def ml_predict(text):
    # Handle very short texts with keyword-based classification
    text_lower = text.lower().strip()
    if len(text_lower) < 10:
        # Simple keyword classification for very short inputs
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'hate', 'worst', 'false', 'poor', 'disappointing', 'useless']
        positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 'perfect', 'awesome', 'fantastic']
        neutral_words = ['okay', 'ok', 'average', 'fine', 'decent']
        
        if any(word in text_lower for word in negative_words):
            return "Negative", 0.8
        elif any(word in text_lower for word in positive_words):
            return "Positive", 0.8
        elif any(word in text_lower for word in neutral_words):
            return "Neutral", 0.7
        else:
            # Default to neutral for unknown short texts
            return "Neutral", 0.5

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    
    # Get confidence score using decision function
    decision_scores = model.decision_function(vec)[0]
    # Use the score for the predicted class
    confidence = decision_scores[pred]
    # Convert to probability-like score (0-1 range)
    confidence = 1 / (1 + 2.71828 ** (-confidence))
    # Convert to regular Python float
    confidence = float(confidence)
    
    # Convert prediction to sentiment label
    if pred == 2:
        sentiment = "Positive"
    elif pred == 1:
        sentiment = "Neutral"
    else:
        sentiment = "Negative"
    
    return sentiment, confidence