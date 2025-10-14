from transformers import BertForSequenceClassification, AutoTokenizer, pipeline
import pandas as pd
from collections import Counter

def load_model():
    # We'll use FinBERT, a well-regarded model fine-tuned on financial news.
    model = BertForSequenceClassification.from_pretrained(
        "ProsusAI/finbert",
        num_labels=3,
        id2label={ 0: "positive",1: "negative",2: "neutral"},
        label2id={"positive": 0, "negative": 1, "neutral": 2},
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "ProsusAI/finbert"
    )

    # Construct a Huggingface pipeline!
    classifier = pipeline(
        "text-classification", model=model, tokenizer=tokenizer, device=1, 
        top_k=None, padding=True, truncation=True, max_length=256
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

