# Contributing to Text Eval Framework

Thank you for your interest in contributing to Text Eval Framework! This document provides guidelines and instructions for contributing.

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Git

### Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/text_eval_framework.git
   cd text_eval_framework
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

4. Run tests to verify your setup:
   ```bash
   pytest
   ```

## How to Contribute

### Reporting Issues

- Check existing issues before creating a new one
- Use the issue templates when available
- Provide a clear title and description
- Include steps to reproduce bugs
- Mention your Python version and operating system

### Pull Requests

1. Create a new branch for your feature or fix:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following the coding standards below

3. Add or update tests as needed

4. Run the test suite:
   ```bash
   pytest
   pytest --cov=text_eval_framework  # With coverage
   ```

5. Commit your changes with clear messages:
   ```bash
   git commit -m "Add feature: description of the feature"
   ```

6. Push and create a pull request:
   ```bash
   git push origin feature/your-feature-name
   ```

## Coding Standards

### Code Style

- Follow PEP 8 guidelines
- Use type hints for function signatures
- Maximum line length: 100 characters
- Use descriptive variable and function names

### Docstrings

- Use Google-style docstrings
- Document all public functions, classes, and methods
- Include examples in docstrings when helpful

Example:
```python
def compute(self, references: List[str], candidates: List[str]) -> Dict[str, Any]:
    """
    Compute metric scores between references and candidates.

    Args:
        references: List of reference texts
        candidates: List of candidate texts to evaluate

    Returns:
        Dictionary containing 'score' (global average) and
        'individual_scores' (per-document scores)

    Raises:
        ValueError: If the number of references doesn't match candidates
    """
```

### Adding New Metrics

To add a new metric:

1. Create a new file in `metrics/` directory
2. Inherit from `TextMetric` base class
3. Implement required methods: `name` property and `compute()` method
4. Add the metric to `metrics/__init__.py`
5. Add tests in `tests/test_metrics.py`
6. Update documentation

Example metric structure:
```python
from typing import List, Dict, Any
from ..core.metric_interface import TextMetric

class MyNewMetric(TextMetric):
    """Brief description of the metric."""

    def __init__(self, param1: str = "default"):
        self.param1 = param1

    @property
    def name(self) -> str:
        return "my_metric"

    def compute(self, references: List[str], candidates: List[str], **kwargs) -> Dict[str, Any]:
        # Implementation
        scores = []
        for ref, cand in zip(references, candidates):
            score = self._calculate_score(ref, cand)
            scores.append(score)

        return {
            'score': sum(scores) / len(scores),
            'individual_scores': scores
        }
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=text_eval_framework

# Run specific test file
pytest tests/test_metrics.py

# Run specific test
pytest tests/test_metrics.py::TestBLEUMetric::test_compute
```

### Writing Tests

- Place tests in the `tests/` directory
- Use pytest fixtures for common setup
- Test both normal cases and edge cases
- Mock external dependencies (API calls, heavy models)

## Documentation

- Update README.md for user-facing changes
- Add docstrings for new functions and classes
- Update CHANGELOG.md with your changes

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

If you have questions, feel free to open an issue for discussion.
