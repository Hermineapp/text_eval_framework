# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-01-10

### Added
- Initial public release
- Core evaluation framework with `TextEvaluator` class
- Plugin architecture with `TextMetric` abstract base class
- 13+ evaluation metrics:
  - **Traditional metrics**: BLEU, ROUGE, METEOR
  - **Embedding-based metrics**: BERTScore, Sentence-BERT, MoverScore, BARTScore
  - **Task-specific metrics**: QuestEval, UniEval
  - **LLM-based metrics**: G-Eval (OpenAI/Ollama), SEval-Ex
- Human correlation analysis (Pearson, Spearman, Kendall)
- Batch evaluation with checkpoint/resume capability
- Progress bars for long evaluations
- Model caching for efficient repeated evaluations
- Async utilities for LLM-based metrics
- Configuration via YAML/JSON files
- CLI interface via `main.py`
- Comprehensive test suite
- Support for multiple data formats (CSV, JSON, TXT, TSV)

### Documentation
- README with installation and usage examples
- CONTRIBUTING guidelines
- API documentation in docstrings

## [Unreleased]

### Planned
- Additional metrics (COMET, BLEURTScore)
- Web interface for evaluation
- Multilingual support expansion
- Pre-computed baseline scores for normalization
