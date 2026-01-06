"""
Tests for metric implementations.
"""

import pytest
from typing import List

# Import base class
from core.metric_interface import TextMetric


class TestTextMetricInterface:
    """Test suite for TextMetric interface."""

    def test_cannot_instantiate_abstract(self):
        """Test that TextMetric cannot be instantiated directly."""
        with pytest.raises(TypeError):
            TextMetric()

    def test_interface_requirements(self):
        """Test that subclasses must implement required methods."""

        class IncompleteMetric(TextMetric):
            pass

        with pytest.raises(TypeError):
            IncompleteMetric()

    def test_complete_implementation(self):
        """Test a complete metric implementation."""

        class CompleteMetric(TextMetric):
            @property
            def name(self) -> str:
                return "complete_metric"

            def compute(self, references, candidates, **kwargs):
                return {'score': 0.5, 'individual_scores': [0.5] * len(references)}

        metric = CompleteMetric()
        assert metric.name == "complete_metric"
        assert metric.requires_tokenization is False  # Default value

    def test_preprocess_default(self):
        """Test default preprocess behavior."""

        class SimpleMetric(TextMetric):
            @property
            def name(self) -> str:
                return "simple"

            def compute(self, references, candidates, **kwargs):
                return {'score': 0.5, 'individual_scores': []}

        metric = SimpleMetric()
        texts = ["Hello", "World"]
        assert metric.preprocess(texts) == texts


class TestBLEUMetric:
    """Test suite for BLEUMetric."""

    @pytest.fixture
    def bleu_metric(self):
        """Create a BLEUMetric instance."""
        try:
            from metrics.bleu import BLEUMetric
            return BLEUMetric()
        except ImportError:
            pytest.skip("NLTK not available")

    def test_name(self, bleu_metric):
        """Test metric name."""
        assert bleu_metric.name == "bleu"

    def test_requires_tokenization(self, bleu_metric):
        """Test tokenization requirement."""
        assert bleu_metric.requires_tokenization is True

    def test_identical_texts(self, bleu_metric, identical_texts):
        """Test BLEU score for identical texts."""
        refs, cands = identical_texts
        results = bleu_metric.compute(refs, cands)

        assert 'score' in results
        assert 'individual_scores' in results
        assert results['score'] == pytest.approx(1.0, abs=0.001)

    def test_different_texts(self, bleu_metric, sample_references, sample_candidates):
        """Test BLEU score for different texts."""
        results = bleu_metric.compute(sample_references, sample_candidates)

        assert 'score' in results
        assert 0.0 <= results['score'] <= 1.0
        assert len(results['individual_scores']) == len(sample_references)

    def test_preprocess(self, bleu_metric):
        """Test text preprocessing."""
        texts = ["Hello World", "This is a test"]
        processed = bleu_metric.preprocess(texts)

        assert len(processed) == 2
        assert all(isinstance(t, list) for t in processed)
        assert processed[0] == ["hello", "world"]


class TestROUGEMetric:
    """Test suite for ROUGEMetric."""

    @pytest.fixture
    def rouge_metric(self):
        """Create a ROUGEMetric instance."""
        try:
            from metrics.rouge import ROUGEMetric
            return ROUGEMetric()
        except ImportError:
            pytest.skip("rouge_score not available")

    def test_name(self, rouge_metric):
        """Test metric name."""
        assert rouge_metric.name == "rouge"

    def test_identical_texts(self, rouge_metric, identical_texts):
        """Test ROUGE score for identical texts."""
        refs, cands = identical_texts
        results = rouge_metric.compute(refs, cands)

        assert 'score' in results
        assert results['score'] == pytest.approx(1.0, abs=0.001)

    def test_rouge_variants(self, rouge_metric, sample_references, sample_candidates):
        """Test that all ROUGE variants are computed."""
        results = rouge_metric.compute(sample_references, sample_candidates)

        assert 'rouge1' in results
        assert 'rouge2' in results
        assert 'rougeL' in results

    def test_rouge_structure(self, rouge_metric, sample_references, sample_candidates):
        """Test ROUGE result structure."""
        results = rouge_metric.compute(sample_references, sample_candidates)

        for variant in ['rouge1', 'rouge2', 'rougeL']:
            assert 'score' in results[variant]
            assert 'individual_scores' in results[variant]


class TestBERTScoreMetric:
    """Test suite for BERTScoreMetric."""

    @pytest.fixture
    def bertscore_metric(self):
        """Create a BERTScoreMetric instance."""
        try:
            from metrics.bert_score import BERTScoreMetric
            return BERTScoreMetric(model_name="bert-base-uncased")
        except ImportError:
            pytest.skip("bert_score or torch not available")

    def test_name(self, bertscore_metric):
        """Test metric name."""
        assert bertscore_metric.name == "bert_score"

    def test_compute_structure(self, bertscore_metric, sample_references, sample_candidates):
        """Test BERTScore result structure."""
        results = bertscore_metric.compute(sample_references, sample_candidates)

        assert 'score' in results
        assert 'individual_scores' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1' in results

    def test_score_range(self, bertscore_metric, sample_references, sample_candidates):
        """Test that scores are in valid range."""
        results = bertscore_metric.compute(sample_references, sample_candidates)

        # BERTScore with rescaling can produce values in [0, 1]
        assert all(0.0 <= s <= 1.0 for s in results['individual_scores'])


class TestMETEORMetric:
    """Test suite for METEORMetric."""

    @pytest.fixture
    def meteor_metric(self):
        """Create a METEORMetric instance."""
        try:
            from metrics.meteor import METEORMetric
            return METEORMetric()
        except ImportError:
            pytest.skip("NLTK not available")

    def test_name(self, meteor_metric):
        """Test metric name."""
        assert meteor_metric.name == "meteor"

    def test_identical_texts(self, meteor_metric, identical_texts):
        """Test METEOR score for identical texts."""
        refs, cands = identical_texts
        results = meteor_metric.compute(refs, cands)

        assert 'score' in results
        assert results['score'] == pytest.approx(1.0, abs=0.001)

    def test_params_in_result(self, meteor_metric, sample_references, sample_candidates):
        """Test that params are included in results."""
        results = meteor_metric.compute(sample_references, sample_candidates)

        assert 'params' in results
        assert 'alpha' in results['params']
        assert 'beta' in results['params']
        assert 'gamma' in results['params']


class TestSentenceBERTMetric:
    """Test suite for SentenceBERTMetric."""

    @pytest.fixture
    def sbert_metric(self):
        """Create a SentenceBERTMetric instance."""
        try:
            from metrics.sentence_bert import SentenceBERTMetric
            return SentenceBERTMetric(model_name="all-MiniLM-L6-v2")
        except ImportError:
            pytest.skip("sentence-transformers not available")

    def test_name_includes_model(self, sbert_metric):
        """Test that metric name includes model name."""
        assert "sbert" in sbert_metric.name
        assert "MiniLM" in sbert_metric.name or "minilm" in sbert_metric.name.lower()

    def test_identical_texts(self, sbert_metric, identical_texts):
        """Test SentenceBERT score for identical texts."""
        refs, cands = identical_texts
        results = sbert_metric.compute(refs, cands)

        assert 'score' in results
        # Identical texts should have very high similarity
        assert results['score'] > 0.99

    def test_compute_structure(self, sbert_metric, sample_references, sample_candidates):
        """Test SentenceBERT result structure."""
        results = sbert_metric.compute(sample_references, sample_candidates)

        assert 'score' in results
        assert 'individual_scores' in results
        assert 'model' in results
        assert 'similarity_metric' in results


class TestMetricMismatchedLengths:
    """Test that all metrics handle mismatched lengths correctly."""

    @pytest.fixture(params=['bleu', 'rouge', 'meteor'])
    def metric(self, request):
        """Create metric instances."""
        try:
            if request.param == 'bleu':
                from metrics.bleu import BLEUMetric
                return BLEUMetric()
            elif request.param == 'rouge':
                from metrics.rouge import ROUGEMetric
                return ROUGEMetric()
            elif request.param == 'meteor':
                from metrics.meteor import METEORMetric
                return METEORMetric()
        except ImportError:
            pytest.skip(f"{request.param} dependencies not available")

    def test_mismatched_lengths(self, metric):
        """Test that mismatched lengths raise an error or handle gracefully."""
        refs = ["text1", "text2", "text3"]
        cands = ["cand1"]

        # Different metrics may handle this differently
        # Most should raise ValueError
        try:
            result = metric.compute(refs, cands)
            # If no error, check result structure
            assert 'score' in result
        except (ValueError, IndexError):
            # Expected behavior
            pass
