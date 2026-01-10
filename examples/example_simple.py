"""
Simple example demonstrating basic usage of the text evaluation framework.
"""

import sys
import os

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from core.evaluator import TextEvaluator
from metrics.bleu import BLEUMetric
from metrics.rouge import ROUGEMetric


def main():
    # Create the evaluator
    evaluator = TextEvaluator()

    # Add metrics
    evaluator.add_metric(BLEUMetric())

    try:
        evaluator.add_metric(ROUGEMetric())
        print("ROUGE metric loaded successfully.")
    except ImportError:
        print("ROUGE metric could not be loaded. Check that dependencies are installed.")
    except Exception as e:
        print(f"Error loading ROUGE metric: {e}")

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

    # Generate a report
    report = evaluator.generate_report(results)
    print("\nReport summary:")
    print(report.summary())

    # Save the report
    output_dir = os.path.join(parent_dir, "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)
    saved_files = report.save(output_dir)
    print(f"\nReport saved to: {', '.join(saved_files.values())}")


if __name__ == "__main__":
    main()
