from pydantic import BaseModel
from typing import List, Dict

class Article(BaseModel):
    title: str
    summary: str = ""
    link: str
    published: str

class SentimentRequest(BaseModel):
    articles: List[Dict]
