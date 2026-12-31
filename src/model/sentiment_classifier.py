"""
src/model/sentiment_classifier.py
Frozen RoBERTa sentiment classifier.
Used for:
  - Computing reward in PPO (Sent-F1 relative to reference),
  - Evaluating Sentiment Variance (SV) and JSD,
  - Building sentiment_mask for Sentiment-Aware KL (eq. 7).
"""
from typing import List
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class FrozenSentimentClassifier:
    # Label indices for cardiffnlp/twitter-roberta-base-sentiment-latest
    LABEL2IDX = {"negative": 0, "neutral": 1, "positive": 2}

    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
        device: str = "cuda",
        max_length: int = 512,
    ):
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, torch_dtype=torch.bfloat16
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def predict_proba(self, texts: List[str]) -> torch.Tensor:
        """Return tensor of shape (B, 3): [neg, neu, pos]."""
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_length,
        ).to(self.device)
        logits = self.model(**enc).logits
        return F.softmax(logits.float(), dim=-1)

    def predict_label(self, texts: List[str]) -> List[str]:
        """Predict sentiment labels for input texts."""
        probs = self.predict_proba(texts)
        idx = probs.argmax(dim=-1).tolist()
        inv = {v: k for k, v in self.LABEL2IDX.items()}
        return [inv[i] for i in idx]

    def sentiment_mask_from_text(
        self, texts: List[str], lm_tokenizer, threshold: float = 0.6
    ) -> torch.Tensor:
        """
        Build binary mask of sentiment tokens for Sentiment-Aware KL.
        Tokens belonging to sentiment-laden words get value 1, others 0.
        Returns tensor of shape (B, T) on lm_tokenizer device.
        """
        # Simple lexicon; paper uses attribution-based approach -
        # this is a fast proxy for the mask.
        lexicon = {
            "good", "great", "excellent", "amazing", "love", "best", "wonderful",
            "happy", "awesome", "fantastic", "perfect", "beautiful", "brilliant",
            "bad", "terrible", "awful", "worst", "hate", "horrible", "poor",
            "sad", "angry", "disgusting", "ugly", "boring", "disappointing",
        }
        masks = []
        for text in texts:
            ids = lm_tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=self.max_length,
            )["input_ids"][0]
            tokens = lm_tokenizer.convert_ids_to_tokens(ids)
            mask = torch.zeros_like(ids, dtype=torch.float32)
            for i, tok in enumerate(tokens):
                clean = tok.lstrip("Ġ").lower()
                if clean in lexicon:
                    mask[i] = 1.0
            masks.append(mask)
        return torch.nn.utils.rnn.pad_sequence(
            masks, batch_first=True, padding_value=0.0
        )
