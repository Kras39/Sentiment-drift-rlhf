"""
src/attribution/policy_attribution.py
Policy Attribution analysis using Integrated Gradients (Captum).
Identifies which tokens/components drive policy updates in PPO.
"""
from typing import List, Dict, Tuple, Optional
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, DeepLift, GradientShap
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class PolicyAttributionAnalyzer:
    """
    Analyzes policy gradient attribution for PPO training.
    Implements equation 5 from the paper:
    A(x_t, c) = integral from x_baseline to x of grad(F(x') * component_c) dx'
    """
    
    METHODS = {
        "integrated_gradients": IntegratedGradients,
        "deep_lift": DeepLift,
        "gradient_shap": GradientShap,
    }
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        method: str = "integrated_gradients",
        n_steps: int = 50,
        internal_batch_size: int = 8,
    ):
        """
        Args:
            model: Policy model (causal LM)
            tokenizer: Tokenizer
            method: Attribution method ('integrated_gradients', 'deep_lift', 'gradient_shap')
            n_steps: Number of steps for Integrated Gradients
            internal_batch_size: Batch size for internal computations
        """
        self.model = model
        self.tokenizer = tokenizer
        self.n_steps = n_steps
        self.internal_batch_size = internal_batch_size
        
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Available: {list(self.METHODS.keys())}")
        
        self.attr_method = self.METHODS[method](self._forward_fn)
    
    def _forward_fn(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning logits for attribution.
        Captum requires a function that takes inputs and returns scalar/tensor.
        """
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # Return logits for the last token (or aggregate as needed)
        return outputs.logits[:, -1, :]
    
    def compute_attribution(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        baselines: Optional[torch.Tensor] = None,
        target: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        """
        Compute attribution scores for input tokens.
        
        Args:
            input_ids: Input token IDs, shape (B, T)
            attention_mask: Attention mask, shape (B, T)
            baselines: Baseline inputs (zeros by default)
            target: Target token index for attribution
        
        Returns:
            attributions: Attribution scores, shape (B, T)
            delta: Convergence delta (error estimate)
        """
        if baselines is None:
            baselines = torch.zeros_like(input_ids)
        
        attributions, delta = self.attr_method.attribute(
            inputs=input_ids,
            baselines=baselines,
            additional_forward_args=(attention_mask,),
            target=target,
            n_steps=self.n_steps,
            internal_batch_size=self.internal_batch_size,
            return_convergence_delta=True,
        )
        
        return attributions, delta
    
    def analyze_components(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        components: List[str] = ["reward", "kl_divergence", "clip_loss"],
        top_k: int = 20,
    ) -> Dict[str, Dict]:
        """
        Analyze attribution for different PPO loss components.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            components: List of components to analyze
            top_k: Number of top tokens to return
        
        Returns:
            Dictionary with attribution results per component
        """
        results = {}
        
        for component in components:
            # Create a wrapper that isolates the component's contribution
            # This is a simplified version; full implementation would require
            # hooking into PPO loss computation
            
            # For now, compute attribution on model logits as proxy
            attr, delta = self.compute_attribution(
                input_ids, attention_mask, target=0
            )
            
            # Get top-k tokens by attribution magnitude
            attr_abs = attr.abs().sum(dim=0)  # Sum over batch
            top_indices = attr_abs.topk(top_k).indices
            
            top_tokens = [
                self.tokenizer.decode([idx])
                for idx in top_indices.tolist()
            ]
            
            results[component] = {
                "attributions": attr,
                "delta": delta,
                "top_tokens": top_tokens,
                "top_indices": top_indices.tolist(),
            }
        
        return results
    
    def visualize_attribution(
        self,
        text: str,
        attributions: torch.Tensor,
        output_path: str,
        colormap: str = "viridis",
    ):
        """
        Visualize attribution scores as heatmap over tokens.
        
        Args:
            text: Input text
            attributions: Attribution scores, shape (T,)
            output_path: Path to save visualization
            colormap: Colormap name
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        tokens = self.tokenizer.tokenize(text)
        attr_scores = attributions.squeeze().cpu().numpy()
        
        # Ensure lengths match
        min_len = min(len(tokens), len(attr_scores))
        tokens = tokens[:min_len]
        attr_scores = attr_scores[:min_len]
        
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.heatmap(
            attr_scores.reshape(1, -1),
            xticklabels=tokens,
            yticklabels=["Attribution"],
            cmap=colormap,
            ax=ax,
        )
        ax.set_title("Token Attribution Scores")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
