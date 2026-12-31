"""
src/evaluation/metrics.py
Evaluation metrics: ROUGE-L, BERTScore, Sent-F1, Sentiment Variance (SV), JSD.
"""
from typing import List, Dict, Tuple
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

from src.model.sentiment_classifier import FrozenSentimentClassifier


class EvaluationMetrics:
    def __init__(
        self,
        sentiment_classifier: FrozenSentimentClassifier,
        bertscore_model: str = "distilbert-base-multilingual-cased",
    ):
        self.sentiment_classifier = sentiment_classifier
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        self.bertscore_model = bertscore_model
    
    def compute_rouge(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute ROUGE-1, ROUGE-2, ROUGE-L F1."""
        scores = {"rouge1": [], "rouge2": [], "rougeL": []}
        for pred, ref in zip(predictions, references):
            result = self.rouge_scorer.score(ref, pred)
            for key in scores:
                scores[key].append(result[key].fmeasure)
        
        return {key: sum(vals) / len(vals) for key, vals in scores.items()}
    
    def compute_bertscore(
        self, predictions: List[str], references: List[str], lang: str = "en"
    ) -> Dict[str, float]:
        """Compute BERTScore (P, R, F1)."""
        P, R, F1 = bert_score_fn(
            predictions, references,
            model_type=self.bertscore_model,
            lang=lang,
            verbose=False,
        )
        return {
            "bertscore_precision": P.mean().item(),
            "bertscore_recall": R.mean().item(),
            "bertscore_f1": F1.mean().item(),
        }
    
    def compute_sent_f1(
        self, predictions: List[str], references: List[str]
    ) -> float:
        """
        Sent-F1: F1 measure of sentiment label match.
        1.0 if labels match, else 0.0.
        """
        pred_labels = self.sentiment_classifier.predict_label(predictions)
        ref_labels = self.sentiment_classifier.predict_label(references)
        
        matches = sum(1 for p, r in zip(pred_labels, ref_labels) if p == r)
        return matches / len(predictions)
    
    def compute_sentiment_variance(self, texts: List[str]) -> float:
        """
        Sentiment Variance (SV): variance of sentiment probabilities.
        High SV indicates sentiment diversity in the sample.
        """
        probs = self.sentiment_classifier.predict_proba(texts)  # (N, 3)
        # Variance per category, then average
        variance = probs.var(dim=0).mean().item()
        return variance
    
    def compute_jsd(
        self, predictions: List[str], references: List[str]
    ) -> float:
        """
        Jensen-Shannon Divergence between sentiment distributions
        of predictions and references.
        """
        pred_probs = self.sentiment_classifier.predict_proba(predictions)
        ref_probs = self.sentiment_classifier.predict_proba(references)
        
        # Average distributions over sample
        pred_dist = pred_probs.mean(dim=0)
        ref_dist = ref_probs.mean(dim=0)
        
        # JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5 * (P + Q)
        m_dist = 0.5 * (pred_dist + ref_dist)
        kl_pm = F.kl_div(pred_dist.log(), m_dist, reduction="sum")
        kl_qm = F.kl_div(ref_dist.log(), m_dist, reduction="sum")
        jsd = 0.5 * (kl_pm + kl_qm)
        
        return jsd.item()
    
    def compute_all_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute all metrics and return dictionary."""
        metrics = {}
        
        # ROUGE
        metrics.update(self.compute_rouge(predictions, references))
        
        # BERTScore
        metrics.update(self.compute_bertscore(predictions, references))
        
        # Sent-F1
        metrics["sent_f1"] = self.compute_sent_f1(predictions, references)
        
        # Sentiment Variance
        metrics["sentiment_variance_pred"] = self.compute_sentiment_variance(predictions)
        metrics["sentiment_variance_ref"] = self.compute_sentiment_variance(references)
        
        # JSD
        metrics["jsd"] = self.compute_jsd(predictions, references)
        
        return metrics
