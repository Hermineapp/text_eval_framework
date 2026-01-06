"""
Async utilities for LLM-based metrics.

This module provides async wrappers and utilities for making concurrent
API calls to LLM providers (OpenAI, Ollama, etc.) which significantly
speeds up evaluation when processing large datasets.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')


class AsyncBatcher:
    """
    Utility class for batching async operations with rate limiting.

    This is useful for making concurrent API calls while respecting
    rate limits imposed by API providers.

    Example:
        async def call_api(prompt):
            # Your API call here
            return result

        batcher = AsyncBatcher(max_concurrent=5, rate_limit=10)
        prompts = ["prompt1", "prompt2", "prompt3", ...]
        results = await batcher.execute_batch(call_api, prompts)
    """

    def __init__(self, max_concurrent: int = 5, rate_limit: float = 10.0):
        """
        Initialize the async batcher.

        Args:
            max_concurrent: Maximum number of concurrent operations
            rate_limit: Maximum operations per second (0 for unlimited)
        """
        self.max_concurrent = max_concurrent
        self.rate_limit = rate_limit
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.min_interval = 1.0 / rate_limit if rate_limit > 0 else 0
        self._last_call_time = 0.0

    async def _rate_limited_call(self, func: Callable, arg: Any) -> Any:
        """Execute a single call with rate limiting."""
        async with self.semaphore:
            if self.min_interval > 0:
                now = asyncio.get_event_loop().time()
                wait_time = self.min_interval - (now - self._last_call_time)
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                self._last_call_time = asyncio.get_event_loop().time()

            return await func(arg)

    async def execute_batch(self,
                           func: Callable[[Any], Any],
                           items: List[Any],
                           show_progress: bool = False) -> List[Any]:
        """
        Execute a function on a batch of items concurrently.

        Args:
            func: Async function to execute for each item
            items: List of items to process
            show_progress: Whether to log progress

        Returns:
            List of results in the same order as input items
        """
        tasks = [self._rate_limited_call(func, item) for item in items]

        if show_progress:
            results = []
            for i, coro in enumerate(asyncio.as_completed(tasks)):
                result = await coro
                results.append(result)
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(items)} items")
            # Note: as_completed doesn't preserve order, so we need to handle this
            # For order preservation, use gather instead
            return await asyncio.gather(*tasks)
        else:
            return await asyncio.gather(*tasks)


def run_async(coro):
    """
    Run an async coroutine from synchronous code.

    This is a convenience function for running async code from
    synchronous contexts (like the standard compute() method).

    Args:
        coro: The coroutine to run

    Returns:
        The result of the coroutine
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    return loop.run_until_complete(coro)


def make_async(func: Callable[..., T]) -> Callable[..., T]:
    """
    Decorator to make a synchronous function awaitable.

    This wraps the function in a thread pool executor to avoid
    blocking the event loop.

    Args:
        func: The synchronous function to wrap

    Returns:
        An async version of the function
    """
    async def wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as executor:
            return await loop.run_in_executor(
                executor,
                lambda: func(*args, **kwargs)
            )
    return wrapper


async def gather_with_concurrency(n: int, *coros):
    """
    Run coroutines with a limit on concurrent execution.

    Args:
        n: Maximum number of concurrent coroutines
        *coros: Coroutines to execute

    Returns:
        List of results from all coroutines
    """
    semaphore = asyncio.Semaphore(n)

    async def sem_coro(coro):
        async with semaphore:
            return await coro

    return await asyncio.gather(*(sem_coro(c) for c in coros))


class RetryableAsyncCall:
    """
    Wrapper for making API calls with automatic retry on failure.

    Example:
        async def call_api(prompt):
            # API call that might fail
            pass

        retryable = RetryableAsyncCall(max_retries=3, delay=1.0)
        result = await retryable.call(call_api, "my prompt")
    """

    def __init__(self,
                 max_retries: int = 3,
                 delay: float = 1.0,
                 backoff_factor: float = 2.0,
                 exceptions: tuple = (Exception,)):
        """
        Initialize retry handler.

        Args:
            max_retries: Maximum number of retry attempts
            delay: Initial delay between retries in seconds
            backoff_factor: Multiplier for delay after each retry
            exceptions: Tuple of exception types to catch and retry
        """
        self.max_retries = max_retries
        self.delay = delay
        self.backoff_factor = backoff_factor
        self.exceptions = exceptions

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Call the function with automatic retry on failure.

        Args:
            func: Async function to call
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function

        Returns:
            Result of the function call

        Raises:
            The last exception if all retries fail
        """
        last_exception = None
        current_delay = self.delay

        for attempt in range(self.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except self.exceptions as e:
                last_exception = e
                if attempt < self.max_retries:
                    logger.warning(
                        f"Attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {current_delay:.1f}s..."
                    )
                    await asyncio.sleep(current_delay)
                    current_delay *= self.backoff_factor

        raise last_exception
