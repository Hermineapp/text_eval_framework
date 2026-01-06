"""
Module principal contenant la classe TextEvaluator qui gère l'évaluation des textes.
"""

import importlib
import json
import logging
import os
import time
from datetime import datetime
from typing import List, Dict, Any, Type, Optional, Union

import pandas as pd
import yaml
from tqdm import tqdm

from .metric_interface import TextMetric
from .correlation import MetricCorrelation
from .report import Report

# Configure module logger
logger = logging.getLogger(__name__)


class TextEvaluator:
    """Classe principale du framework d'évaluation."""

    def __init__(self, show_progress: bool = True):
        """
        Initialise l'évaluateur avec un dictionnaire vide de métriques.

        Args:
            show_progress: Whether to show progress bars during evaluation
        """
        self.metrics = {}
        self.correlation = MetricCorrelation()
        self.visualization_config = {}
        self.metric_timings = {}
        self.show_progress = show_progress

    def add_metric(self, metric: TextMetric) -> None:
        """
        Ajoute une métrique à l'évaluateur.

        Args:
            metric: Instance d'une classe implémentant TextMetric
        """
        self.metrics[metric.name] = metric

    def load_metric(self, metric_path: str, **kwargs) -> None:
        """
        Charge dynamiquement une métrique depuis un module.

        Args:
            metric_path: Chemin du module et nom de la classe (ex: "metrics.bleu.BLEUMetric")
            **kwargs: Paramètres à passer au constructeur de la métrique

        Raises:
            ValueError: Si la métrique ne peut pas être chargée
        """
        try:
            # Gérer les chemins absolus et relatifs
            if metric_path.startswith("text_eval_framework."):
                # Format absolu (après installation du package)
                module_path, class_name = metric_path.rsplit('.', 1)
                try:
                    module = importlib.import_module(module_path)
                except ImportError:
                    # Essayer avec le chemin relatif si le chemin absolu échoue
                    relative_path = '.'.join(module_path.split('.')[1:])
                    module = importlib.import_module(relative_path)
            else:
                # Format relatif (dans le développement)
                module_path, class_name = metric_path.rsplit('.', 1)
                module = importlib.import_module(module_path)

            metric_class = getattr(module, class_name)
            metric = metric_class(**kwargs)
            self.add_metric(metric)
        except (ImportError, AttributeError) as e:
            raise ValueError(f"Impossible de charger la métrique {metric_path}: {e}")

    def evaluate(self, references: List[str], candidates: List[str],
                 metrics: Optional[List[str]] = None,
                 show_progress: Optional[bool] = None) -> Dict[str, Any]:
        """
        Évalue les textes candidats par rapport aux références.

        Args:
            references: Liste de textes de référence
            candidates: Liste de textes candidats à évaluer
            metrics: Liste des noms de métriques à utiliser (None = toutes)
            show_progress: Override instance-level progress bar setting

        Returns:
            dict: Résultats pour chaque métrique
        """
        if metrics is None:
            metrics_to_use = self.metrics
        else:
            metrics_to_use = {k: self.metrics[k] for k in metrics if k in self.metrics}

        if not metrics_to_use:
            raise ValueError("Aucune métrique disponible pour l'évaluation.")

        # Determine whether to show progress
        use_progress = show_progress if show_progress is not None else self.show_progress

        results = {}
        metric_iterator = tqdm(
            metrics_to_use.items(),
            desc="Evaluating metrics",
            disable=not use_progress
        )

        for name, metric in metric_iterator:
            if use_progress:
                metric_iterator.set_description(f"Evaluating {name}")

            refs = metric.preprocess(references) if hasattr(metric, 'preprocess') else references
            cands = metric.preprocess(candidates) if hasattr(metric, 'preprocess') else candidates

            # Measure execution time
            start_time = time.time()
            metric_results = metric.compute(refs, cands)
            end_time = time.time()
            execution_time = end_time - start_time

            # Store timing information
            if name not in self.metric_timings:
                self.metric_timings[name] = {
                    'total_time': 0.0,
                    'call_count': 0,
                    'num_documents': 0
                }
            self.metric_timings[name]['total_time'] += execution_time
            self.metric_timings[name]['call_count'] += 1
            self.metric_timings[name]['num_documents'] += len(candidates)

            results[name] = metric_results

            # Ajout des métriques dérivées pour ROUGE (précision et rappel)
            if name == "rouge" and 'precision' in metric_results and 'recall' in metric_results:
                results["rouge_precision"] = metric_results["precision"]
                results["rouge_recall"] = metric_results["recall"]
                results["rouge_f1"] = metric_results["f1"]

        return results

    def evaluate_batch(self,
                       references: List[str],
                       candidates: List[str],
                       metrics: Optional[List[str]] = None,
                       batch_size: int = 100,
                       checkpoint_path: Optional[str] = None,
                       checkpoint_frequency: int = 10,
                       resume: bool = True) -> Dict[str, Any]:
        """
        Évalue les textes en lots avec sauvegarde de checkpoints.

        This method is designed for large-scale evaluations where you want to:
        - Process data in batches to manage memory
        - Save intermediate results to resume if interrupted
        - See progress during long evaluations

        Args:
            references: Liste de textes de référence
            candidates: Liste de textes candidats à évaluer
            metrics: Liste des noms de métriques à utiliser (None = toutes)
            batch_size: Nombre de documents par lot
            checkpoint_path: Chemin pour sauvegarder les checkpoints (None = pas de checkpoint)
            checkpoint_frequency: Sauvegarder un checkpoint tous les N lots
            resume: Si True, reprendre depuis le dernier checkpoint

        Returns:
            dict: Résultats pour chaque métrique
        """
        if metrics is None:
            metrics_to_use = list(self.metrics.keys())
        else:
            metrics_to_use = [m for m in metrics if m in self.metrics]

        if not metrics_to_use:
            raise ValueError("Aucune métrique disponible pour l'évaluation.")

        # Initialize or load checkpoint
        start_idx = 0
        results = {metric: {'individual_scores': []} for metric in metrics_to_use}

        if checkpoint_path and resume and os.path.exists(checkpoint_path):
            checkpoint = self._load_checkpoint(checkpoint_path)
            if checkpoint:
                start_idx = checkpoint.get('processed_count', 0)
                results = checkpoint.get('results', results)
                logger.info(f"Resumed from checkpoint at index {start_idx}")

        total_docs = len(candidates)
        num_batches = (total_docs - start_idx + batch_size - 1) // batch_size

        # Process in batches with progress bar
        batch_iterator = tqdm(
            range(start_idx, total_docs, batch_size),
            desc="Processing batches",
            total=num_batches,
            disable=not self.show_progress
        )

        batch_count = 0
        for batch_start in batch_iterator:
            batch_end = min(batch_start + batch_size, total_docs)
            batch_refs = references[batch_start:batch_end]
            batch_cands = candidates[batch_start:batch_end]

            batch_iterator.set_description(
                f"Batch {batch_count + 1}/{num_batches} (docs {batch_start}-{batch_end})"
            )

            # Evaluate this batch
            batch_results = self.evaluate(
                batch_refs, batch_cands,
                metrics=metrics_to_use,
                show_progress=False
            )

            # Aggregate results
            for metric_name, metric_result in batch_results.items():
                if metric_name in results:
                    if 'individual_scores' in metric_result:
                        results[metric_name]['individual_scores'].extend(
                            metric_result['individual_scores']
                        )

            batch_count += 1

            # Save checkpoint
            if checkpoint_path and batch_count % checkpoint_frequency == 0:
                self._save_checkpoint(checkpoint_path, batch_end, results)
                logger.debug(f"Checkpoint saved at index {batch_end}")

        # Calculate final global scores
        for metric_name in results:
            scores = results[metric_name]['individual_scores']
            if scores:
                results[metric_name]['score'] = sum(scores) / len(scores)
            else:
                results[metric_name]['score'] = 0.0

        # Clean up checkpoint if completed
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            logger.info("Evaluation completed, checkpoint file removed")

        return results

    def _save_checkpoint(self, path: str, processed_count: int, results: Dict) -> None:
        """Save evaluation checkpoint to file."""
        checkpoint = {
            'processed_count': processed_count,
            'results': results,
            'timestamp': datetime.now().isoformat(),
            'metrics': list(self.metrics.keys())
        }
        with open(path, 'w') as f:
            json.dump(checkpoint, f)

    def _load_checkpoint(self, path: str) -> Optional[Dict]:
        """Load evaluation checkpoint from file."""
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load checkpoint: {e}")
            return None

    def get_timing_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Génère un résumé des temps d'exécution des métriques.

        Returns:
            Dict: Résumé des timings avec temps total et moyen par document
        """
        summary = {}
        for name, timing in self.metric_timings.items():
            avg_time_per_doc = timing['total_time'] / timing['num_documents'] if timing['num_documents'] > 0 else 0
            summary[name] = {
                'total_time': timing['total_time'],
                'avg_time_per_document': avg_time_per_doc,
                'num_documents_processed': timing['num_documents'],
                'num_calls': timing['call_count']
            }
        return summary

    def print_timing_report(self) -> None:
        """
        Affiche un rapport sur les temps d'exécution des métriques.
        """
        if not self.metric_timings:
            print("Aucune information de timing disponible.")
            return

        summary = self.get_timing_summary()
        print("\n" + "=" * 80)
        print("RAPPORT DE PERFORMANCE DES MÉTRIQUES")
        print("=" * 80)

        # Sort metrics by total time (descending)
        sorted_metrics = sorted(summary.items(), key=lambda x: x[1]['total_time'], reverse=True)

        print(f"{'Métrique':<20} {'Temps total (s)':<15} {'Temps moyen (s/doc)':<20} {'Documents':<10} {'Appels':<10}")
        print("-" * 80)

        for name, timing in sorted_metrics:
            print(
                f"{name:<20} {timing['total_time']:<15.3f} {timing['avg_time_per_document']:<20.3f} {timing['num_documents_processed']:<10} {timing['num_calls']:<10}")

        # Calculate grand totals
        total_time = sum(t['total_time'] for t in summary.values())
        total_docs = max(t['num_documents_processed'] for t in summary.values()) if summary else 0

        print("-" * 80)
        print(f"{'TOTAL':<20} {total_time:<15.3f}")
        print("=" * 80)

    def evaluate_with_human_correlation(self,
                                      references: List[str],
                                      candidates: List[str],
                                      human_scores: List[float],
                                      metrics: Optional[List[str]] = None,
                                      correlation_methods: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Évalue les textes et calcule les corrélations avec les scores humains.

        Args:
            references: Liste de textes de référence
            candidates: Liste de textes candidats
            human_scores: Liste des scores d'évaluation humaine
            metrics: Liste des métriques à utiliser (None = toutes)
            correlation_methods: Liste des méthodes de corrélation à utiliser

        Returns:
            dict: Résultats d'évaluation et corrélations
        """
        # Vérifier que les dimensions sont correctes
        if len(candidates) != len(human_scores):
            raise ValueError(
                f"Le nombre de candidats ({len(candidates)}) ne correspond pas "
                f"au nombre de scores humains ({len(human_scores)})"
            )

        # Évaluer avec toutes les métriques
        eval_results = self.evaluate(references, candidates, metrics)

        # Extraire les scores individuels pour chaque métrique
        metric_scores = {}
        for metric_name, result in eval_results.items():
            if 'individual_scores' in result:
                metric_scores[metric_name] = result['individual_scores']

        # Calculer les corrélations
        correlations = self.correlation.compute_correlations(
            metric_scores,
            human_scores,
            correlation_methods
        )

        # Rapport de corrélation
        correlation_report = self.correlation.generate_correlation_report(correlations)

        # Déterminer la meilleure métrique
        best_metric = self.correlation.find_best_metric(correlations, 'spearman')

        return {
            'evaluation_results': eval_results,
            'correlations': correlations,
            'correlation_report': correlation_report,
            'best_metric': best_metric
        }

    def from_config(self, config_path: str) -> None:
        """
        Configure l'évaluateur à partir d'un fichier YAML ou JSON.

        Args:
            config_path: Chemin vers le fichier de configuration

        Raises:
            ValueError: Si le format de configuration n'est pas supporté
        """
        ext = config_path.split('.')[-1].lower()

        with open(config_path, 'r') as f:
            if ext == 'json':
                config = json.load(f)
            elif ext in ('yaml', 'yml'):
                config = yaml.safe_load(f)
            else:
                raise ValueError(f"Format de configuration non supporté: {ext}")

        # Charger les métriques (use .get() to avoid mutating the config)
        for metric_config in config.get('metrics', []):
            name = metric_config.get('name')
            params = metric_config.get('params', {})
            if name:
                self.load_metric(name, **params)
            else:
                logger.warning("Configuration de métrique sans nom ignorée")

        # Charger la configuration de corrélation si présente
        if 'correlation' in config:
            corr_config = config['correlation']

            # Configuration des méthodes de corrélation
            if 'methods' in corr_config:
                for method in corr_config['methods']:
                    if method not in self.correlation.correlation_methods:
                        logger.warning(f"Méthode de corrélation non supportée: {method}")

            # Configuration des chemins de données
            if 'data' in corr_config and 'human_scores_path' in corr_config['data']:
                self.human_scores_path = corr_config['data']['human_scores_path']

                if 'references_path' in corr_config['data']:
                    self.references_path = corr_config['data']['references_path']
                if 'candidates_path' in corr_config['data']:
                    self.candidates_path = corr_config['data']['candidates_path']

            # Configuration de la visualisation
            if 'visualization' in corr_config:
                self.visualization_config = corr_config['visualization']

    def load_human_scores(self, filepath: str) -> List[float]:
        """
        Charge les scores humains depuis un fichier CSV ou JSON.

        Args:
            filepath: Chemin vers le fichier de scores

        Returns:
            List[float]: Liste des scores humains

        Raises:
            ValueError: Si le format du fichier n'est pas reconnu
        """
        ext = filepath.split('.')[-1].lower()

        if ext == 'csv':
            df = pd.read_csv(filepath)
            score_columns = [col for col in df.columns
                           if 'score' in col.lower() or 'human' in col.lower() or 'eval' in col.lower()]

            if score_columns:
                return df[score_columns[0]].tolist()
            else:
                return df.iloc[:, -1].tolist()

        elif ext == 'json':
            with open(filepath, 'r') as f:
                data = json.load(f)

            if isinstance(data, list):
                if all(isinstance(item, (int, float)) for item in data):
                    return data
                elif all(isinstance(item, dict) for item in data):
                    potential_keys = ['score', 'human_score', 'evaluation', 'rating']
                    for key in potential_keys:
                        if key in data[0]:
                            return [item[key] for item in data]

            elif isinstance(data, dict):
                potential_keys = ['scores', 'human_scores', 'evaluations', 'ratings']
                for key in potential_keys:
                    if key in data and isinstance(data[key], list):
                        return data[key]

        raise ValueError(f"Impossible de charger les scores humains depuis {filepath}. Format non reconnu.")

    def generate_report(self, results: Dict[str, Any], output_dir: Optional[str] = None) -> Report:
        """
        Génère un rapport à partir des résultats d'évaluation.

        Args:
            results: Résultats d'évaluation
            output_dir: Répertoire de sortie pour sauvegarder le rapport (optionnel)

        Returns:
            Report: Objet rapport
        """
        report = Report(results)

        if output_dir:
            report.save(output_dir)

        return report
