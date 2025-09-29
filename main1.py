import feedparser

def get_news(ticker="TSLA"):
    url = f"https://news.google.com/rss/search?q={ticker}+stock"
    feed = feedparser.parse(url)
    articles = []
    for entry in feed.entries:  # get latest 20
        articles.append({
            "title": entry.title,
            "summary": entry.summary,
            "link": entry.link,
            "published": entry.published
        })
    return articles

news = get_news("TSLA")
print(f"Fetched {len(news)} articles")
for n in news:
    print(n["title"])
