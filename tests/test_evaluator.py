"""
Tests for the TextEvaluator class.
"""

import pytest
import tempfile
import os
import json
import yaml
from typing import List, Dict, Any

from core.evaluator import TextEvaluator
from core.metric_interface import TextMetric


class MockMetric(TextMetric):
    """A simple mock metric for testing."""

    def __init__(self, name: str = "mock_metric", score: float = 0.5):
        self._name = name
        self._score = score

    @property
    def name(self) -> str:
        return self._name

    def compute(self, references: List[str], candidates: List[str], **kwargs) -> Dict[str, Any]:
        individual_scores = [self._score] * len(references)
        return {
            'score': self._score,
            'individual_scores': individual_scores
        }


class TestTextEvaluator:
    """Test suite for TextEvaluator."""

    def test_init(self):
        """Test evaluator initialization."""
        evaluator = TextEvaluator()
        assert evaluator.metrics == {}
        assert evaluator.metric_timings == {}

    def test_add_metric(self):
        """Test adding a metric to the evaluator."""
        evaluator = TextEvaluator()
        metric = MockMetric("test_metric")
        evaluator.add_metric(metric)

        assert "test_metric" in evaluator.metrics
        assert evaluator.metrics["test_metric"] is metric

    def test_add_multiple_metrics(self):
        """Test adding multiple metrics."""
        evaluator = TextEvaluator()
        metric1 = MockMetric("metric1", 0.5)
        metric2 = MockMetric("metric2", 0.8)

        evaluator.add_metric(metric1)
        evaluator.add_metric(metric2)

        assert len(evaluator.metrics) == 2
        assert "metric1" in evaluator.metrics
        assert "metric2" in evaluator.metrics

    def test_evaluate_basic(self, sample_references, sample_candidates):
        """Test basic evaluation functionality."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("mock", 0.75))

        results = evaluator.evaluate(sample_references, sample_candidates)

        assert "mock" in results
        assert results["mock"]["score"] == 0.75
        assert len(results["mock"]["individual_scores"]) == len(sample_references)

    def test_evaluate_specific_metrics(self, sample_references, sample_candidates):
        """Test evaluation with specific metrics."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("metric1", 0.5))
        evaluator.add_metric(MockMetric("metric2", 0.8))

        results = evaluator.evaluate(
            sample_references,
            sample_candidates,
            metrics=["metric1"]
        )

        assert "metric1" in results
        assert "metric2" not in results

    def test_evaluate_no_metrics_raises(self, sample_references, sample_candidates):
        """Test that evaluation without metrics raises an error."""
        evaluator = TextEvaluator()

        with pytest.raises(ValueError, match="Aucune métrique disponible"):
            evaluator.evaluate(sample_references, sample_candidates)

    def test_timing_tracking(self, sample_references, sample_candidates):
        """Test that metric timing is tracked."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("timed_metric"))

        evaluator.evaluate(sample_references, sample_candidates)

        assert "timed_metric" in evaluator.metric_timings
        timing = evaluator.metric_timings["timed_metric"]
        assert timing['total_time'] > 0
        assert timing['call_count'] == 1
        assert timing['num_documents'] == len(sample_candidates)

    def test_timing_summary(self, sample_references, sample_candidates):
        """Test timing summary generation."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("metric"))

        evaluator.evaluate(sample_references, sample_candidates)
        summary = evaluator.get_timing_summary()

        assert "metric" in summary
        assert "total_time" in summary["metric"]
        assert "avg_time_per_document" in summary["metric"]
        assert "num_documents_processed" in summary["metric"]
        assert "num_calls" in summary["metric"]

    def test_evaluate_with_human_correlation(
        self, sample_references, sample_candidates, sample_human_scores
    ):
        """Test evaluation with human correlation."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("metric"))

        results = evaluator.evaluate_with_human_correlation(
            sample_references,
            sample_candidates,
            sample_human_scores
        )

        assert "evaluation_results" in results
        assert "correlations" in results
        assert "correlation_report" in results
        assert "best_metric" in results

    def test_evaluate_with_human_correlation_mismatched_length(
        self, sample_references, sample_candidates
    ):
        """Test that mismatched human scores raises an error."""
        evaluator = TextEvaluator()
        evaluator.add_metric(MockMetric("metric"))

        with pytest.raises(ValueError, match="ne correspond pas"):
            evaluator.evaluate_with_human_correlation(
                sample_references,
                sample_candidates,
                [1.0]  # Wrong length
            )

    def test_from_config_yaml(self):
        """Test loading configuration from YAML."""
        config = {
            'metrics': [
                {'name': 'metrics.bleu.BLEUMetric', 'params': {}}
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            f.flush()

            evaluator = TextEvaluator()
            try:
                evaluator.from_config(f.name)
                assert 'bleu' in evaluator.metrics
            except ImportError:
                # NLTK might not be available in test environment
                pytest.skip("NLTK not available")
            finally:
                os.unlink(f.name)

    def test_from_config_json(self):
        """Test loading configuration from JSON."""
        config = {
            'metrics': [
                {'name': 'metrics.bleu.BLEUMetric', 'params': {}}
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config, f)
            f.flush()

            evaluator = TextEvaluator()
            try:
                evaluator.from_config(f.name)
                assert 'bleu' in evaluator.metrics
            except ImportError:
                pytest.skip("NLTK not available")
            finally:
                os.unlink(f.name)

    def test_from_config_unsupported_format(self):
        """Test that unsupported config format raises error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("test")
            f.flush()

            evaluator = TextEvaluator()
            try:
                with pytest.raises(ValueError, match="non supporté"):
                    evaluator.from_config(f.name)
            finally:
                os.unlink(f.name)

    def test_load_metric_invalid_path(self):
        """Test that invalid metric path raises error."""
        evaluator = TextEvaluator()

        with pytest.raises(ValueError, match="Impossible de charger"):
            evaluator.load_metric("nonexistent.module.Metric")
