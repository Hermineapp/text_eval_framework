"""
Model caching utilities to avoid reloading heavy models multiple times.

This module provides a singleton cache for expensive model objects like
BERT, BART, SentenceTransformers, etc. This significantly improves performance
when the same model is used multiple times or when instantiating multiple
metrics that share the same underlying model.
"""

import logging
import threading
from typing import Any, Callable, Dict, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')


class ModelCache:
    """
    Thread-safe singleton cache for expensive model objects.

    Usage:
        cache = ModelCache()

        # Get or load a model
        model = cache.get_or_load(
            key="bert-base-uncased",
            loader=lambda: BertModel.from_pretrained("bert-base-uncased")
        )

        # Check if model is cached
        if cache.has("bert-base-uncased"):
            model = cache.get("bert-base-uncased")

        # Clear specific model
        cache.clear("bert-base-uncased")

        # Clear all models
        cache.clear_all()
    """

    _instance: Optional['ModelCache'] = None
    _lock = threading.Lock()

    def __new__(cls) -> 'ModelCache':
        """Singleton pattern - ensure only one cache instance exists."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._cache: Dict[str, Any] = {}
                    cls._instance._cache_lock = threading.Lock()
        return cls._instance

    def get_or_load(self, key: str, loader: Callable[[], T], force_reload: bool = False) -> T:
        """
        Get a cached model or load it if not present.

        Args:
            key: Unique identifier for the model (e.g., model name/path)
            loader: Function to call if model is not cached
            force_reload: If True, reload even if cached

        Returns:
            The cached or newly loaded model
        """
        with self._cache_lock:
            if force_reload or key not in self._cache:
                logger.info(f"Loading model: {key}")
                try:
                    self._cache[key] = loader()
                    logger.info(f"Model loaded and cached: {key}")
                except Exception as e:
                    logger.error(f"Failed to load model {key}: {e}")
                    raise
            else:
                logger.debug(f"Using cached model: {key}")

            return self._cache[key]

    def get(self, key: str) -> Optional[Any]:
        """
        Get a cached model without loading.

        Args:
            key: Unique identifier for the model

        Returns:
            The cached model or None if not found
        """
        with self._cache_lock:
            return self._cache.get(key)

    def has(self, key: str) -> bool:
        """
        Check if a model is cached.

        Args:
            key: Unique identifier for the model

        Returns:
            True if the model is cached
        """
        with self._cache_lock:
            return key in self._cache

    def clear(self, key: str) -> bool:
        """
        Remove a specific model from the cache.

        Args:
            key: Unique identifier for the model

        Returns:
            True if the model was removed, False if not found
        """
        with self._cache_lock:
            if key in self._cache:
                del self._cache[key]
                logger.info(f"Cleared model from cache: {key}")
                return True
            return False

    def clear_all(self) -> int:
        """
        Clear all models from the cache.

        Returns:
            Number of models cleared
        """
        with self._cache_lock:
            count = len(self._cache)
            self._cache.clear()
            logger.info(f"Cleared {count} models from cache")
            return count

    def list_cached(self) -> list:
        """
        List all cached model keys.

        Returns:
            List of cached model keys
        """
        with self._cache_lock:
            return list(self._cache.keys())

    def cache_size(self) -> int:
        """
        Get the number of cached models.

        Returns:
            Number of cached models
        """
        with self._cache_lock:
            return len(self._cache)


# Global cache instance
_model_cache = ModelCache()


def get_model_cache() -> ModelCache:
    """
    Get the global model cache instance.

    Returns:
        The singleton ModelCache instance
    """
    return _model_cache


def cached_model(key: str, loader: Callable[[], T], force_reload: bool = False) -> T:
    """
    Convenience function to get or load a cached model.

    Args:
        key: Unique identifier for the model
        loader: Function to call if model is not cached
        force_reload: If True, reload even if cached

    Returns:
        The cached or newly loaded model

    Example:
        from utils.model_cache import cached_model

        bert_model = cached_model(
            "bert-base-uncased",
            lambda: BertModel.from_pretrained("bert-base-uncased")
        )
    """
    return _model_cache.get_or_load(key, loader, force_reload)
