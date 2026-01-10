"""
Complete example using the framework with YAML configuration and visualizations.
"""

import sys
import os
import argparse
import pandas as pd

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.evaluator import TextEvaluator
from utils.data_loader import load_eval_data
from utils.config import load_config, validate_config, save_config, create_default_config
from utils.visualization import create_correlation_dashboard


def create_example_config(output_path: str) -> None:
    """
    Create an example configuration file.

    Args:
        output_path: Output path for the configuration file
    """
    config = create_default_config()
    save_config(config, output_path)
    print(f"Example configuration created and saved to: {output_path}")


def create_example_data(output_dir: str) -> None:
    """
    Create example data files.

    Args:
        output_dir: Output directory for the data files
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create example data
    data = {
        'reference': [
            "The cat is on the mat.",
            "The weather is nice today.",
            "I love reading books.",
            "Paris is the capital of France.",
            "The Eiffel Tower is in Paris."
        ],
        'candidate': [
            "There is a cat on the mat.",
            "We have good weather today.",
            "Books are my favorite thing to read.",
            "Paris serves as France's capital city.",
            "The Eiffel Tower can be found in Paris."
        ],
        'human_score': [4.2, 3.8, 3.5, 4.5, 4.0]
    }

    # Save as CSV
    df = pd.DataFrame(data)
    csv_path = os.path.join(output_dir, "example_data.csv")
    df.to_csv(csv_path, index=False)

    # Save references and candidates separately
    with open(os.path.join(output_dir, "references.txt"), 'w') as f:
        f.write('\n'.join(data['reference']))

    with open(os.path.join(output_dir, "candidates.txt"), 'w') as f:
        f.write('\n'.join(data['candidate']))

    # Save human scores separately
    human_scores_df = pd.DataFrame({'score': data['human_score']})
    human_scores_df.to_csv(os.path.join(output_dir, "human_scores.csv"), index=False)

    print(f"Example data created and saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Complete text evaluation framework example")
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")
    parser.add_argument("--data", type=str, help="Path to CSV data file")
    parser.add_argument("--human-scores", type=str, help="Path to human scores file")
    parser.add_argument("--output", type=str, default="results", help="Output directory for results")
    parser.add_argument("--create-config", type=str, help="Create example config and save to path")
    parser.add_argument("--create-data", type=str, help="Create example data and save to directory")

    args = parser.parse_args()

    # Handle special arguments
    if args.create_config:
        create_example_config(args.create_config)
        return

    if args.create_data:
        create_example_data(args.create_data)
        return

    # Create the evaluator
    evaluator = TextEvaluator()

    # Configure from file if provided
    if args.config:
        print(f"Loading configuration from: {args.config}")
        try:
            evaluator.from_config(args.config)
        except Exception as e:
            print(f"Error loading configuration: {e}")
            return
    else:
        # Default minimal configuration
        from metrics.bleu import BLEUMetric
        from metrics.rouge import ROUGEMetric

        print("Using default configuration (BLEU and ROUGE)")
        evaluator.add_metric(BLEUMetric())
        evaluator.add_metric(ROUGEMetric())

    # Load data
    if args.data:
        print(f"Loading data from: {args.data}")
        try:
            data = load_eval_data(args.data, args.human_scores)
            references = data['references']
            candidates = data['candidates']
            human_scores = data.get('human_scores')
        except Exception as e:
            print(f"Error loading data: {e}")
            return
    else:
        # Example data
        print("Using example data")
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
        human_scores = [4.2, 3.8, 3.5]

    # Create output directories
    os.makedirs(args.output, exist_ok=True)
    visualizations_dir = os.path.join(args.output, "visualizations")
    os.makedirs(visualizations_dir, exist_ok=True)

    # Evaluate with correlation if human scores available
    if human_scores:
        print(f"Evaluating with human score correlation ({len(human_scores)} scores)")
        results = evaluator.evaluate_with_human_correlation(
            references,
            candidates,
            human_scores
        )

        # Add human scores to results for visualization
        results['human_scores'] = human_scores

        # Create visualization dashboard
        print("Creating visualizations...")
        viz_files = create_correlation_dashboard(results, visualizations_dir)
        print(f"{len(viz_files)} visualizations created in: {visualizations_dir}")

        # Display correlation report
        print("\nCorrelation report with human evaluations:")
        print(results['correlation_report'])

        # Identify best metric
        best_metric, best_correlation = results['best_metric']
        print(f"\nMetric most correlated with human judgments: {best_metric} ({best_correlation:.3f})")
    else:
        print("Evaluating without correlation (no human scores available)")
        results = evaluator.evaluate(references, candidates)

    # Generate report
    report = evaluator.generate_report(results, args.output)

    print("\nReport summary:")
    print(report.summary())
    print(f"\nFull report saved to: {args.output}")


if __name__ == "__main__":
    main()
