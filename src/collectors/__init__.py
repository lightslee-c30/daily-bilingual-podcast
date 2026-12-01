from src.collectors.base import BaseCollector
from src.collectors.google_news_collector import GoogleNewsCollector
from src.collectors.prepared_subject_collector import PreparedSubjectCollector
from src.collectors.reddit_rss_collector import RedditRssCollector

COLLECTOR_REGISTRY = {
    "reddit_rss": RedditRssCollector,
    "google_news": GoogleNewsCollector,
    "prepared_subject": PreparedSubjectCollector,
}

__all__ = [
    "BaseCollector",
    "RedditRssCollector",
    "GoogleNewsCollector",
    "PreparedSubjectCollector",
    "COLLECTOR_REGISTRY",
]
