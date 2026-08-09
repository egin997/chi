"""Static web collection with resumable crawl state."""

from chimera.collector.web.crawler import WebCollector
from chimera.collector.web.models import WebCollectionReport, WebCollectorOptions

__all__ = ["WebCollector", "WebCollectionReport", "WebCollectorOptions"]
