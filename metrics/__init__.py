"""
Package contenant les implémentations des différentes métriques d'évaluation.
"""

from .bleu import BLEUMetric
from .rouge import ROUGEMetric
from .bert_score import BERTScoreMetric
from .meteor import METEORMetric
from .sentence_bert import SentenceBERTMetric
from .questeval import QuestEvalMetric
from .bartscore import BartScoreMetric
from .unieval import UniEvalMetric
from .geval import GEvalMetric
from .moverscore import MoverScoreMetric
from .seval_ex import SEvalExMetric
from .HFrouge import HuggingFaceRougeMetric

__all__ = [
    # Lexical metrics
    'BLEUMetric',
    'ROUGEMetric',
    'METEORMetric',
    'HuggingFaceRougeMetric',
    # Neural embedding-based metrics
    'BERTScoreMetric',
    'SentenceBERTMetric',
    'MoverScoreMetric',
    'BartScoreMetric',
    # Task-specific neural metrics
    'QuestEvalMetric',
    'UniEvalMetric',
    # LLM-based metrics
    'GEvalMetric',
    'SEvalExMetric',
]
