import feedparser

def get_news(ticker: str):
    url = f"https://news.google.com/rss/search?q={ticker}+stock"
    feed = feedparser.parse(url)
    articles = []
    for entry in feed.entries[:100]:
        articles.append({
            "title": entry.title,
            "summary": getattr(entry, "summary", ""),
            "link": entry.link,
            "published": entry.published,
        })
    print(f"Fetched {len(articles)} articles for {ticker}")
    return articles
