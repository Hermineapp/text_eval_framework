"""
Example demonstrating human correlation analysis with the framework.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.evaluator import TextEvaluator
from metrics.bleu import BLEUMetric
from metrics.rouge import ROUGEMetric
from utils.visualization import plot_metric_correlations, plot_metric_vs_human


def main():
    # Create the evaluator
    evaluator = TextEvaluator()

    # Add metrics
    evaluator.add_metric(BLEUMetric())
    evaluator.add_metric(ROUGEMetric())

    # Sample data
    references = [
        "The cat is on the mat.",
        "The weather is nice today.",
        "I love reading books.",
        "Paris is the capital of France.",
        "The Eiffel Tower is in Paris."
    ]
    candidates = [
        "There is a cat on the mat.",
        "We have good weather today.",
        "Books are my favorite thing to read.",
        "Paris serves as France's capital city.",
        "The Eiffel Tower can be found in Paris."
    ]

    # Human scores (1-5 scale, where 5 is the best quality)
    human_scores = [4.2, 3.8, 3.5, 4.5, 4.0]

    # Evaluate and calculate correlations
    results = evaluator.evaluate_with_human_correlation(
        references,
        candidates,
        human_scores,
        correlation_methods=['pearson', 'spearman']
    )

    # Display evaluation results
    print("Metric evaluation results:")
    for metric_name, metric_results in results['evaluation_results'].items():
        print(f"\n{metric_name}:")
        print(f"  Global score: {metric_results['score']:.4f}")
        print(f"  Individual scores: {[round(s, 4) for s in metric_results['individual_scores']]}")

    # Display correlation report
    print("\nCorrelation report with human evaluations:")
    print(results['correlation_report'])

    # Identify the metric most correlated with human judgments
    best_metric, best_correlation = results['best_metric']
    print(f"\nMetric most correlated with human judgments: {best_metric} ({best_correlation:.3f})")

    # Visualizations
    output_dir = "correlation_results"
    os.makedirs(output_dir, exist_ok=True)

    # Create correlation heatmap
    plot_metric_correlations(
        results['correlation_report'],
        save_path=os.path.join(output_dir, "correlation_heatmap.png")
    )
    print(f"\nCorrelation heatmap saved to: {os.path.join(output_dir, 'correlation_heatmap.png')}")

    # Create visualizations for each metric
    for metric, metric_results in results['evaluation_results'].items():
        if 'individual_scores' in metric_results:
            for method, corr_value in results['correlations'][metric].items():
                plot_metric_vs_human(
                    metric_results['individual_scores'],
                    human_scores,
                    metric,
                    corr_value,
                    correlation_type=method.capitalize(),
                    save_path=os.path.join(output_dir, f"{metric}_{method}_correlation.png")
                )
    print(f"Correlation visualizations saved to: {output_dir}")

    # Generate a report
    report = evaluator.generate_report(results, output_dir)
    print("\nReport summary:")
    print(report.summary())


if __name__ == "__main__":
    main()
