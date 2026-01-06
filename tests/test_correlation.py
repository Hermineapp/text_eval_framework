"""
Tests for the MetricCorrelation class.
"""

import pytest
import numpy as np
from typing import Dict, List

from core.correlation import MetricCorrelation


class TestMetricCorrelation:
    """Test suite for MetricCorrelation."""

    def test_init(self):
        """Test correlation initialization."""
        corr = MetricCorrelation()

        assert 'pearson' in corr.correlation_methods
        assert 'spearman' in corr.correlation_methods
        assert 'kendall' in corr.correlation_methods

    def test_add_correlation_method(self):
        """Test adding a custom correlation method."""
        corr = MetricCorrelation()

        def custom_corr(x, y):
            return 0.5

        corr.add_correlation_method('custom', custom_corr)

        assert 'custom' in corr.correlation_methods

    def test_compute_correlations_perfect(self):
        """Test correlation computation with perfectly correlated data."""
        corr = MetricCorrelation()

        metric_scores = {
            'metric1': [1.0, 2.0, 3.0, 4.0, 5.0]
        }
        human_scores = [1.0, 2.0, 3.0, 4.0, 5.0]

        results = corr.compute_correlations(metric_scores, human_scores)

        assert 'metric1' in results
        assert results['metric1']['pearson'] == pytest.approx(1.0, abs=0.001)
        assert results['metric1']['spearman'] == pytest.approx(1.0, abs=0.001)
        assert results['metric1']['kendall'] == pytest.approx(1.0, abs=0.001)

    def test_compute_correlations_negative(self):
        """Test correlation computation with negatively correlated data."""
        corr = MetricCorrelation()

        metric_scores = {
            'metric1': [5.0, 4.0, 3.0, 2.0, 1.0]
        }
        human_scores = [1.0, 2.0, 3.0, 4.0, 5.0]

        results = corr.compute_correlations(metric_scores, human_scores)

        assert results['metric1']['pearson'] == pytest.approx(-1.0, abs=0.001)
        assert results['metric1']['spearman'] == pytest.approx(-1.0, abs=0.001)

    def test_compute_correlations_specific_methods(self):
        """Test correlation computation with specific methods."""
        corr = MetricCorrelation()

        metric_scores = {
            'metric1': [1.0, 2.0, 3.0, 4.0, 5.0]
        }
        human_scores = [1.0, 2.0, 3.0, 4.0, 5.0]

        results = corr.compute_correlations(
            metric_scores,
            human_scores,
            methods=['pearson']
        )

        assert 'pearson' in results['metric1']
        # Only requested methods should be computed
        # (but spearman/kendall might still be present depending on implementation)

    def test_compute_correlations_mismatched_length(self):
        """Test that mismatched lengths raise an error."""
        corr = MetricCorrelation()

        metric_scores = {'metric1': [1.0, 2.0, 3.0]}
        human_scores = [1.0, 2.0]

        with pytest.raises(ValueError, match="ne correspond pas"):
            corr.compute_correlations(metric_scores, human_scores)

    def test_compute_correlations_multiple_metrics(self):
        """Test correlation computation with multiple metrics."""
        corr = MetricCorrelation()

        metric_scores = {
            'metric1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'metric2': [5.0, 4.0, 3.0, 2.0, 1.0],
            'metric3': [1.0, 1.5, 2.5, 4.0, 5.5]
        }
        human_scores = [1.0, 2.0, 3.0, 4.0, 5.0]

        results = corr.compute_correlations(metric_scores, human_scores)

        assert len(results) == 3
        assert 'metric1' in results
        assert 'metric2' in results
        assert 'metric3' in results

    def test_generate_correlation_report(self):
        """Test correlation report generation."""
        corr = MetricCorrelation()

        correlations = {
            'metric1': {'pearson': 0.9, 'spearman': 0.85, 'kendall': 0.8},
            'metric2': {'pearson': 0.7, 'spearman': 0.65, 'kendall': 0.6}
        }

        report = corr.generate_correlation_report(correlations)

        assert 'Metric' in report.columns
        assert len(report) == 2

    def test_find_best_metric(self):
        """Test finding the best metric."""
        corr = MetricCorrelation()

        correlations = {
            'metric1': {'pearson': 0.5, 'spearman': 0.45},
            'metric2': {'pearson': 0.9, 'spearman': 0.85},
            'metric3': {'pearson': 0.7, 'spearman': 0.65}
        }

        best_metric, best_corr = corr.find_best_metric(correlations, method='pearson')

        assert best_metric == 'metric2'
        assert best_corr == pytest.approx(0.9)

    def test_find_best_metric_spearman(self):
        """Test finding best metric using Spearman correlation."""
        corr = MetricCorrelation()

        correlations = {
            'metric1': {'pearson': 0.9, 'spearman': 0.5},
            'metric2': {'pearson': 0.5, 'spearman': 0.95}
        }

        best_metric, best_corr = corr.find_best_metric(correlations, method='spearman')

        assert best_metric == 'metric2'
        assert best_corr == pytest.approx(0.95)

    def test_find_best_metric_with_absolute(self):
        """Test finding best metric using absolute correlation."""
        corr = MetricCorrelation()

        correlations = {
            'metric1': {'pearson': 0.5},
            'metric2': {'pearson': -0.9}  # Strong negative correlation
        }

        # Without absolute, metric1 wins
        best_metric, _ = corr.find_best_metric(correlations, method='pearson', use_absolute=False)
        assert best_metric == 'metric1'

        # With absolute, metric2 wins (stronger correlation magnitude)
        best_metric, best_corr = corr.find_best_metric(
            correlations, method='pearson', use_absolute=True
        )
        assert best_metric == 'metric2'
        assert best_corr == pytest.approx(-0.9)

    def test_find_best_metric_with_none_values(self):
        """Test finding best metric when some values are None."""
        corr = MetricCorrelation()

        correlations = {
            'metric1': {'pearson': None, 'spearman': 0.5},
            'metric2': {'pearson': 0.7, 'spearman': 0.6}
        }

        best_metric, best_corr = corr.find_best_metric(correlations, method='pearson')

        assert best_metric == 'metric2'
        assert best_corr == pytest.approx(0.7)

    def test_find_best_metric_empty(self):
        """Test finding best metric with empty correlations."""
        corr = MetricCorrelation()

        correlations = {}
        best_metric, best_corr = corr.find_best_metric(correlations, method='pearson')

        assert best_metric is None
        assert best_corr == -float('inf')
