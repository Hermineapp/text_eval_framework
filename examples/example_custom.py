"""
Example demonstrating how to create and use a custom metric.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Any

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.metric_interface import TextMetric
from core.evaluator import TextEvaluator


class JaccardSimilarityMetric(TextMetric):
    """
    Metric based on the Jaccard similarity index.

    The Jaccard index measures similarity between two sets by dividing
    the size of their intersection by the size of their union.
    """

    def __init__(self, tokenize: bool = True, lowercase: bool = True):
        """
        Initialize the Jaccard similarity metric.

        Args:
            tokenize: Whether to tokenize texts into words
            lowercase: Whether to convert texts to lowercase
        """
        self.tokenize = tokenize
        self.lowercase = lowercase

    @property
    def name(self) -> str:
        """Return the metric name."""
        return "jaccard"

    @property
    def requires_tokenization(self) -> bool:
        """Indicate if the metric requires specific tokenization."""
        return self.tokenize

    def preprocess(self, texts: List[str]) -> List[Any]:
        """
        Preprocess texts for the metric.

        Args:
            texts: List of texts to preprocess

        Returns:
            List of preprocessed texts (word sets)
        """
        if isinstance(texts[0], set):
            return texts

        result = []
        for text in texts:
            if self.lowercase:
                text = text.lower()

            if self.tokenize:
                tokens = text.split()
                result.append(set(tokens))
            else:
                result.append(set(text))

        return result

    def compute(self, references: List[Any], candidates: List[Any], **kwargs) -> Dict[str, Any]:
        """
        Compute Jaccard similarity between references and candidates.

        Args:
            references: List of reference texts (preprocessed or not)
            candidates: List of candidate texts (preprocessed or not)
            **kwargs: Additional parameters

        Returns:
            Dict containing global score and individual scores
        """
        if self.requires_tokenization and not kwargs.get('already_preprocessed', False):
            refs = self.preprocess(references)
            cands = self.preprocess(candidates)
        else:
            refs = references
            cands = candidates

        individual_scores = []

        for ref_set, cand_set in zip(refs, cands):
            intersection = len(ref_set.intersection(cand_set))
            union = len(ref_set.union(cand_set))

            if union == 0:
                score = 0
            else:
                score = intersection / union

            individual_scores.append(score)

        return {
            'score': np.mean(individual_scores),
            'individual_scores': individual_scores
        }


def main():
    # Create the evaluator
    evaluator = TextEvaluator()

    # Add our custom metric
    evaluator.add_metric(JaccardSimilarityMetric())

    # Texts to evaluate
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

    # Display results
    print("\nEvaluation results:")
    for metric_name, metric_results in results.items():
        print(f"\n{metric_name}:")
        print(f"  Global score: {metric_results['score']:.4f}")
        print(f"  Individual scores: {[round(s, 4) for s in metric_results['individual_scores']]}")

    # Evaluate with simulated human scores
    human_scores = [0.7, 0.8, 0.5]

    correlation_results = evaluator.evaluate_with_human_correlation(
        references,
        candidates,
        human_scores
    )

    print("\nCorrelation report with human evaluations:")
    print(correlation_results['correlation_report'])

    # Generate a report
    report = evaluator.generate_report(correlation_results)
    print("\nReport summary:")
    print(report.summary())


if __name__ == "__main__":
    main()
