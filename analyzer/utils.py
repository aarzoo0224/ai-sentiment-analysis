import pandas as pd
from .bert_model import bert_predict

def process_csv(file):
    df = pd.read_csv(file, sep="\t", quotechar='"')

    results = []

    for text in df["verified_reviews"]:
        # Filter out NaN values and ensure string type
        if pd.isna(text) or not isinstance(text, str):
            continue
        sentiment, score = bert_predict(text)

        results.append({
            "text": text,
            "sentiment": sentiment,
            "confidence": score
        })

    return results