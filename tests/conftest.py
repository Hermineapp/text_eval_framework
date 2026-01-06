"""
Pytest configuration and shared fixtures for the test suite.
"""

import pytest
from typing import List, Dict, Any


@pytest.fixture
def sample_references() -> List[str]:
    """Sample reference texts for testing."""
    return [
        "The cat is sitting on the mat.",
        "The weather is beautiful today.",
        "I enjoy reading books in the library.",
    ]


@pytest.fixture
def sample_candidates() -> List[str]:
    """Sample candidate texts for testing."""
    return [
        "A cat sits on the mat.",
        "Today has wonderful weather.",
        "Reading books at the library is enjoyable.",
    ]


@pytest.fixture
def sample_human_scores() -> List[float]:
    """Sample human evaluation scores for testing."""
    return [4.5, 4.0, 3.5]


@pytest.fixture
def identical_texts() -> tuple:
    """Identical reference and candidate texts for testing perfect scores."""
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Hello world, this is a test.",
    ]
    return texts, texts.copy()


@pytest.fixture
def empty_texts() -> tuple:
    """Empty text lists for edge case testing."""
    return [], []


@pytest.fixture
def single_text() -> tuple:
    """Single text pair for minimal testing."""
    return ["This is a test."], ["This is a test."]
