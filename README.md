# Sentiment Drift in RLHF: Policy Attribution Analysis

This repository implements the methodology from the paper **Why Summaries Turn Neutral: Policy Attribution for Sentiment Drift in Reinforcement Learning from Human Feedback** (SEPLN 2026).

## Overview
The project investigates sentiment drift in RLHF-trained summarization models and proposes **Sentiment-Aware KL** divergence to preserve affective alignment during policy optimization.

### Key Contributions
1. **Sentiment-Aware KL Divergence** (Equation 7): Adaptive KL penalty that relaxes constraints on sentiment-laden tokens
2. **Policy Attribution Analysis** (Equation 5): Integrated Gradients-based method to identify which loss components drive policy updates
3. **Comprehensive Evaluation**: ROUGE-L, BERTScore, Sent-F1, Sentiment Variance (SV), Jensen-Shannon Divergence (JSD)

## Installation
### Prerequisites
- Python 3.11+, AMD MI210 GPUs with ROCm 6.2+, PyTorch 2.5.1+rocm6.2

### Setup
```bash
python3 -m venv sepln_rlhf_env && source sepln_rlhf_env/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/rocm6.2
pip install transformers==4.46.3 trl==0.11.4 peft==0.13.2 accelerate==0.34.2 datasets==3.2.0 rouge-score==0.1.2 bert-score==0.3.13 captum==0.7.0 scikit-learn==1.5.2 pandas==2.2.3 matplotlib==3.9.2 seaborn==0.13.2 wandb==0.18.7
```

## Usage
```bash
python scripts/train_sft.py --config configs/train_config.yaml --output_dir ./results/models/sft
python scripts/train_ppo.py --config configs/train_config.yaml --sft_checkpoint ./results/models/sft --output_dir ./results/models/ppo
python scripts/evaluate.py --config configs/eval_config.yaml --checkpoint ./results/models/ppo --output_file ./results/metrics/eval_results.json
python scripts/run_attribution.py --config configs/attribution_config.yaml --checkpoint ./results/models/ppo --output_dir ./results/attribution
```

## Key Equations
- **Sentiment-Aware KL**: KL_adaptive = β * (1 - γ * sentiment_mask) * (log π_θ - log π_ref)
- **Policy Attribution**: A(x_t, c) = ∫_{x_baseline}^{x} ∇(F(x') * component_c) dx'

## Citation
```bibtex
@inproceedings{kra2026sentiment,
  title={Why Summaries Turn Neutral: Policy Attribution for Sentiment Drift in Reinforcement Learning from Human Feedback},
  author={Kra, Mikhails},
  booktitle={SEPLN 2026: Procesamiento del Lenguaje Natural},
  number={77},
  year={2026}
}
```
