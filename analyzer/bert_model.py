from transformers import pipeline

bert = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    truncation=True
)

def bert_predict(text):
    res = bert(text)[0]

    label = res['label']
    score = res['score']

    sentiment = "Positive"
    if "1" in label or "2" in label:
        sentiment = "Negative"
    elif "3" in label:
        sentiment = "Neutral"

    return sentiment, score