import streamlit as st
import feedparser
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from transformers import BertForSequenceClassification, AutoTokenizer, pipeline
import plotly.graph_objects as go

# ==============================
# Load Sentiment Model
# ==============================
@st.cache_resource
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
        device=-1,   # CPU
        top_k=None, padding=True, truncation=True, max_length=256
    )
    return classifier

# ==============================
# Fetch News
# ==============================
def get_news(ticker="TSLA"):
    url = f"https://news.google.com/rss/search?q={ticker}+stock"
    feed = feedparser.parse(url)
    articles = []
    for entry in feed.entries[:100]:  # try up to 100 if available
        articles.append({
            "title": entry.title,
            "summary": entry.summary if hasattr(entry, "summary") else "",
            "link": entry.link,
            "published": entry.published
        })
    return articles

# ==============================
# Streamlit App
# ==============================
st.title("📰 Stock News Sentiment Dashboard")

ticker = st.text_input("Enter stock ticker (e.g. TSLA, INFY, AAPL)", "TSLA")

if st.button("Analyze News"):
    st.info(f"Fetching latest news for **{ticker}**...")
    articles = get_news(ticker)

    if not articles:
        st.error("No news found. Try another ticker.")
    else:
        classifier = load_model()
        titles, sentiments, scores, links, dates = [], [], [], [], []

        for article in articles:
            text = article["title"] + " " + article["summary"]
            output = classifier(text[:512])[0]  # classify (truncate if too long)
            best = max(output, key=lambda x: x["score"])  # label with highest confidence
            titles.append(article["title"])
            sentiments.append(best["label"])
            scores.append(round(best["score"], 3))
            links.append(article["link"])
            dates.append(article["published"])

        df = pd.DataFrame({
            "Date": dates,
            "Title": titles,
            "Sentiment": sentiments,
            "Confidence": scores,
            "Link": links
        })

        # Clean date format
        df["Date"] = pd.to_datetime(df["Date"])

        # Show table
        st.subheader("Latest News & Sentiment")
        st.dataframe(df[["Date", "Title", "Sentiment", "Confidence"]])

        # Sentiment distribution
        st.subheader("📊 Sentiment Distribution")
        sentiment_counts = df["Sentiment"].value_counts()
        fig, ax = plt.subplots()
        sentiment_counts.plot(kind="bar", color=["green", "gray", "red"], ax=ax)
        ax.set_ylabel("Number of Articles")
        st.pyplot(fig)

        # ==============================
        # Dot overlay sentiment on stock price
        # ==============================
        # ==============================
        # Stock Price + Sentiment Overlay
        # ==============================
        st.subheader("📈 Stock Price with News Sentiment")

        # Get date range from news
        start_date = df["Date"].min().strftime("%Y-%m-%d")
        end_date = df["Date"].max().strftime("%Y-%m-%d")

        stock = yf.Ticker(ticker)
        hist = stock.history(start=start_date, end=end_date, interval="1d")

        if hist.empty:
            st.warning("No stock data found.")
        else:
            fig = go.Figure()

            # Add stock closing price line
            fig.add_trace(go.Scatter(
                x=hist.index,
                y=hist["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color="blue")
            ))

            # Map sentiment colors
            sentiment_colors = {"positive": "green", "neutral": "gray", "negative": "red"}

            # Ensure stock index is datetime (no timezone)
            hist.index = pd.to_datetime(hist.index).tz_localize(None)

            # Overlay news sentiment points
            for i, row in df.iterrows():
                # Find closest trading day (nearest available in stock data)
                article_date = row["Date"].floor("D")  # drop time
                closest_date = hist.index[hist.index.get_indexer([article_date], method="nearest")][0]

                y_val = hist.loc[closest_date]["Close"]

                fig.add_trace(go.Scatter(
                    x=[closest_date],
                    y=[y_val],
                    mode="markers",
                    marker=dict(color=sentiment_colors[row["Sentiment"]], size=10, line=dict(color="black", width=1)),
                    name=row["Sentiment"],
                    text=f"{row['Title']}<br>({row['Sentiment']}, {row['Confidence']})<br><a href='{row['Link']}'>Read More</a>",
                    hoverinfo="text"
                ))

            fig.update_layout(
                title=f"{ticker} - Price with News Sentiment",
                xaxis_title="Date",
                yaxis_title="Stock Price",
                hovermode="closest",
                legend_title="Sentiment",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)
