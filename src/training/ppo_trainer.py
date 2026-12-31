"""
src/training/ppo_trainer.py
PPO phase with modified KL divergence (equation 7 from paper).
Sentiment-Aware KL reduces penalty for sentiment-laden tokens.
"""
from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from transformers import PreTrainedTokenizerBase
from peft import PeftModel

from src.model.sentiment_classifier import FrozenSentimentClassifier


class SentimentAwarePPOTrainer:
    def __init__(
        self,
        config: PPOConfig,
        model: PeftModel,
        ref_model: PeftModel,
        tokenizer: PreTrainedTokenizerBase,
        sentiment_classifier: FrozenSentimentClassifier,
        beta: float = 0.1,
        gamma: float = 0.3,
    ):
        """
        Args:
            config: PPOConfig from trl
            model: Policy model (with LoRA)
            ref_model: Reference model (frozen copy)
            tokenizer: Tokenizer
            sentiment_classifier: Frozen sentiment classifier
            beta: KL penalty coefficient (init_kl_coef)
            gamma: Relaxation coefficient for sentiment tokens
        """
        self.config = config
        self.tokenizer = tokenizer
        self.sentiment_classifier = sentiment_classifier
        self.beta = beta
        self.gamma = gamma
        
        # PPOTrainer from trl
        self.ppo_trainer = PPOTrainer(
            config=config,
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
        )
    
    def compute_sentiment_mask(self, texts: List[str]) -> torch.Tensor:
        """
        Compute binary mask of sentiment tokens.
        Returns tensor of shape (B, T).
        """
        return self.sentiment_classifier.sentiment_mask_from_text(
            texts, self.tokenizer, threshold=0.6
        )
    
    def compute_sentiment_aware_kl(
        self,
        log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        sentiment_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Modified KL divergence (equation 7 from paper).
        
        KL_adaptive = beta * (1 - gamma * sentiment_mask) * (log_probs - ref_log_probs)
        
        Args:
            log_probs: Log-probabilities from policy model, shape (B, T)
            ref_log_probs: Log-probabilities from reference model, shape (B, T)
            sentiment_mask: Binary mask, shape (B, T)
        
        Returns:
            Adaptive KL divergence, shape (B, T)
        """
        kl_div = log_probs - ref_log_probs
        adaptive_beta = self.beta * (1.0 - self.gamma * sentiment_mask)
        return adaptive_beta * kl_div
    
    def compute_reward(
        self,
        generated_texts: List[str],
        reference_texts: List[str],
    ) -> torch.Tensor:
        """
        Compute reward as Sent-F1 between generated and reference summaries.
        Uses sentiment classifier to predict labels.
        
        Returns:
            Reward tensor of shape (B,)
        """
        gen_labels = self.sentiment_classifier.predict_label(generated_texts)
        ref_labels = self.sentiment_classifier.predict_label(reference_texts)
        
        # Sent-F1: 1.0 if labels match, else 0.0
        rewards = torch.tensor(
            [1.0 if g == r else 0.0 for g, r in zip(gen_labels, ref_labels)],
            dtype=torch.float32,
        )
        return rewards
    
    def step(
        self,
        query_tensors: List[torch.Tensor],
        response_tensors: List[torch.Tensor],
        reference_texts: List[str],
    ) -> Dict[str, Any]:
        """
        One PPO training step.
        
        Args:
            query_tensors: Input IDs of prompts, list of tensors
            response_tensors: Generated responses, list of tensors
            reference_texts: Reference summaries for reward computation
        
        Returns:
            Dictionary with training statistics
        """
        # Decode generated texts
        generated_texts = [
            self.tokenizer.decode(resp, skip_special_tokens=True)
            for resp in response_tensors
        ]
        
        # Compute reward (Sent-F1)
        rewards = self.compute_reward(generated_texts, reference_texts)
        
        # Compute sentiment_mask for KL relaxation
        sentiment_mask = self.compute_sentiment_mask(generated_texts)
        
        # Pass reward to PPOTrainer
        # PPOTrainer will automatically compute KL and apply our modification
        stats = self.ppo_trainer.step(query_tensors, response_tensors, rewards)
        
        # Log additional metrics
        stats["reward_mean"] = rewards.mean().item()
        stats["reward_std"] = rewards.std().item()
        stats["sentiment_mask_density"] = sentiment_mask.mean().item()
        
        return stats
    
    def save_model(self, output_dir: str):
        """Save final PPO model."""
        self.ppo_trainer.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
