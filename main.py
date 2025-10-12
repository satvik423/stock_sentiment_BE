# main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from services.news import get_news
from services.sentiment import load_model, analyze_articles
from services.stocks import get_stock_history
from models.schemas import SentimentRequest
import sys
import asyncio

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
app = FastAPI(title="Stock News Sentiment API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model once at startup
classifier = load_model()

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/news/{ticker}")
async def fetch_news(ticker: str):
    articles = get_news(ticker)
    if not articles:
        raise HTTPException(status_code=404, detail="No news found")
    return {"ticker": ticker, "articles": articles}

@app.post("/sentiment")
async def sentiment_analysis(request: SentimentRequest):
    return analyze_articles(request.articles, classifier)

@app.get("/analyze/{ticker}")
async def full_analysis(ticker: str):
    # Step 1: Fetch news
    articles = get_news(ticker)
    if not articles:
        raise HTTPException(status_code=404, detail="No news found")

    # Step 2: Sentiment classification
    sentiment_results = analyze_articles(articles, classifier)

    # Step 3: Stock data (and currency)
    if sentiment_results["dates"]:
        start_date = min(sentiment_results["dates"])
        end_date = max(sentiment_results["dates"])
        stock_data, currency = get_stock_history(ticker, start_date, end_date)
    else:
        stock_data, currency = [], None

    return {
        "ticker": ticker,
        "articles": sentiment_results["articles"],
        "sentiment_distribution": sentiment_results["distribution"],
        "stock_data": stock_data,
        "currency": currency,
    }
