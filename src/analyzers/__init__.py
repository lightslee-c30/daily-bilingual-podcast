from src.analyzers.base_subject_analyzer import BaseSubjectAnalyzer
from src.analyzers.textbook_subject_analyzer import TextbookSubjectAnalyzer

ANALYZER_REGISTRY = {
    "textbook": TextbookSubjectAnalyzer,
}

__all__ = [
    "BaseSubjectAnalyzer",
    "TextbookSubjectAnalyzer",
    "ANALYZER_REGISTRY",
]
