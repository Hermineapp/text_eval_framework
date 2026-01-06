# Text Evaluation Framework

A comprehensive Python framework for evaluating generated text against reference texts using multiple evaluation metrics, with capabilities to correlate automated metric scores against human judgments.

## Features

- **13+ Evaluation Metrics**: BLEU, ROUGE, BERT-Score, METEOR, Sentence-BERT, MoverScore, BARTScore, QuestEval, UniEval, G-Eval, and more
- **Human Correlation Analysis**: Compute Pearson, Spearman, and Kendall correlations with human evaluation scores
- **Flexible I/O**: Support for CSV, JSON, TSV, and TXT formats
- **Visualization**: Generate correlation heatmaps, scatter plots, and distribution charts
- **CLI & API**: Use via command line or integrate into your Python projects
- **Extensible**: Easy to add custom metrics via the plugin architecture

## Installation

### From Source

```bash
git clone https://github.com/your-org/text-eval-framework.git
cd text-eval-framework
pip install -e .
```

### With Optional Dependencies

```bash
# Install with deep learning metrics (BERT-Score, Sentence-BERT, etc.)
pip install -e ".[deep-learning]"

# Install with LLM support (G-Eval with OpenAI/Ollama)
pip install -e ".[llm]"

# Install all optional dependencies
pip install -e ".[all]"

# Install development dependencies
pip install -e ".[dev]"
```

## Quick Start

### Python API

```python
from core.evaluator import TextEvaluator
from metrics import BLEUMetric, ROUGEMetric, BERTScoreMetric

# Initialize evaluator
evaluator = TextEvaluator()

# Add metrics
evaluator.add_metric(BLEUMetric())
evaluator.add_metric(ROUGEMetric())
evaluator.add_metric(BERTScoreMetric())

# Prepare data
references = [
    "The cat is on the mat.",
    "The weather is nice today.",
    "I love reading books."
]
candidates = [
    "There is a cat on the mat.",
    "We have good weather today.",
    "Books are my favorite thing to read."
]

# Evaluate
results = evaluator.evaluate(references, candidates)

# Print results
for metric_name, metric_results in results.items():
    print(f"{metric_name}: {metric_results['score']:.4f}")
```

### With Human Correlation

```python
# Human evaluation scores (1-5 scale)
human_scores = [4.5, 4.0, 3.5]

# Evaluate with correlation analysis
results = evaluator.evaluate_with_human_correlation(
    references,
    candidates,
    human_scores,
    correlation_methods=['pearson', 'spearman', 'kendall']
)

# Print correlation report
print(results['correlation_report'])
print(f"Best metric: {results['best_metric']}")
```

### Command Line Interface

```bash
# Basic evaluation
text-eval --references refs.txt --candidates cands.txt --metrics bleu rouge

# With human correlation
text-eval -r refs.txt -C cands.txt -s human_scores.csv --visualize

# Using configuration file
text-eval --config config.yaml --output results/

# List available metrics
text-eval --list-metrics

# Create example config
text-eval --create-config example_config.yaml
```

## Available Metrics

| Metric | Type | Description |
|--------|------|-------------|
| **BLEU** | Lexical | N-gram overlap for translation quality |
| **ROUGE** | Lexical | Recall-oriented metric for summarization |
| **METEOR** | Lexical | Translation metric with stemming & synonyms |
| **BERT-Score** | Neural | Contextual similarity via BERT embeddings |
| **Sentence-BERT** | Neural | Semantic similarity via sentence embeddings |
| **MoverScore** | Neural | Word embedding distance metric |
| **BARTScore** | Neural | BART-based semantic evaluation |
| **QuestEval** | QA-based | Question-answering based evaluation |
| **UniEval** | Neural | Multi-task unified evaluation |
| **G-Eval** | LLM-based | GPT-4/Claude evaluation with chain-of-thought |
| **S-Eval-Ex** | Semantic | Semantic similarity with hallucination detection |

## Configuration

Create a YAML configuration file for complex setups:

```yaml
metrics:
  - name: metrics.bleu.BLEUMetric
    params:
      weights: [0.25, 0.25, 0.25, 0.25]
      smoothing: method1

  - name: metrics.rouge.ROUGEMetric
    params:
      rouge_types: [rouge1, rouge2, rougeL]
      use_stemmer: true

  - name: metrics.bert_score.BERTScoreMetric
    params:
      model_name: microsoft/deberta-xlarge-mnli
      batch_size: 32

correlation:
  methods: [pearson, spearman, kendall]
  visualization:
    heatmap: true
    scatter_plots: true
```

## Adding Custom Metrics

Extend the `TextMetric` base class:

```python
from core.metric_interface import TextMetric
from typing import List, Dict, Any

class MyCustomMetric(TextMetric):
    @property
    def name(self) -> str:
        return "my_metric"

    def compute(self, references: List[str], candidates: List[str], **kwargs) -> Dict[str, Any]:
        scores = []
        for ref, cand in zip(references, candidates):
            # Your scoring logic here
            score = self._calculate_score(ref, cand)
            scores.append(score)

        return {
            'score': sum(scores) / len(scores),
            'individual_scores': scores
        }

    def _calculate_score(self, reference: str, candidate: str) -> float:
        # Implementation
        pass
```

## Project Structure

```
text_eval_framework/
├── core/                   # Core framework components
│   ├── evaluator.py        # Main TextEvaluator class
│   ├── metric_interface.py # Abstract TextMetric interface
│   ├── correlation.py      # Correlation calculation
│   └── report.py           # Report generation
├── metrics/                # Metric implementations
│   ├── bleu.py
│   ├── rouge.py
│   ├── bert_score.py
│   ├── geval.py
│   └── ...
├── utils/                  # Utilities
│   ├── config.py           # Configuration handling
│   ├── data_loader.py      # Data loading
│   └── visualization.py    # Plotting functions
├── examples/               # Usage examples
├── tests/                  # Test suite
├── main.py                 # CLI entry point
└── pyproject.toml          # Package configuration
```

## Performance

The framework includes built-in performance tracking:

```python
# After evaluation
evaluator.print_timing_report()
```

Output:
```
================================================================================
METRIC PERFORMANCE REPORT
================================================================================
Metric               Total Time (s)  Avg Time (s/doc)     Documents  Calls
--------------------------------------------------------------------------------
bert_score           45.230          0.015                3000       1
geval_relevance      120.500         0.040                3000       1
bleu                 2.100           0.001                3000       1
--------------------------------------------------------------------------------
TOTAL                167.830
================================================================================
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Install dev dependencies (`pip install -e ".[dev]"`)
4. Make your changes
5. Run tests (`pytest`)
6. Format code (`black . && isort .`)
7. Commit your changes (`git commit -m 'Add amazing feature'`)
8. Push to the branch (`git push origin feature/amazing-feature`)
9. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{text_eval_framework,
  title = {Text Evaluation Framework},
  year = {2024},
  url = {https://github.com/your-org/text-eval-framework}
}
```

## Acknowledgments

This framework builds upon several excellent libraries and research:
- [NLTK](https://www.nltk.org/) for BLEU and METEOR
- [Hugging Face](https://huggingface.co/) for transformers and datasets
- [BERTScore](https://github.com/Tiiiger/bert_score)
- [G-Eval](https://arxiv.org/abs/2303.16634) by Liu et al.
- [UniEval](https://arxiv.org/abs/2210.07197) by Zhong et al.
