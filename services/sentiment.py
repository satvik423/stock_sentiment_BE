from transformers import BertForSequenceClassification, AutoTokenizer, pipeline
import pandas as pd
from collections import Counter

def load_model():
    model = BertForSequenceClassification.from_pretrained(
        "StephanAkkerman/FinTwitBERT-sentiment",
        num_labels=3,
        id2label={0: "neutral", 1: "positive", 2: "negative"},
        label2id={"neutral": 0, "positive": 1, "negative": 2},
    )
    tokenizer = AutoTokenizer.from_pretrained("StephanAkkerman/FinTwitBERT-sentiment")
    classifier = pipeline(
        "text-classification", model=model, tokenizer=tokenizer,
        device=-1, top_k=None, padding=True, truncation=True, max_length=256
    )
    print("Model loaded successfully")
    return classifier

def analyze_articles(articles, classifier):
    results = []
    dates = []
    for article in articles:
        text = article["title"] + " " + article.get("summary", "")
        output = classifier(text[:512])[0]
        best = max(output, key=lambda x: x["score"])
        results.append({
            "title": article["title"],
            "sentiment": best["label"],
            "confidence": round(best["score"], 3),
            "link": article["link"],
            "date": article["published"]
        })
        # force tz-naive
        dates.append(pd.to_datetime(article["published"]).tz_localize(None))
    
    distribution = dict(Counter([r["sentiment"] for r in results]))
    print(f"Sentiment distribution computed")
    return {"articles": results, "distribution": distribution, "dates": dates}

