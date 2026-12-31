"""
scripts/train_ppo.py
Launch PPO phase with Sentiment-Aware KL.
"""
import argparse
import yaml
import torch
from pathlib import Path
from trl import PPOConfig

from src.data import load_summarization_dataset
from src.model import load_base_model_and_tokenizer, apply_lora, FrozenSentimentClassifier
from src.training import SentimentAwarePPOTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Run PPO training")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--sft_checkpoint", type=str, default="./results/models/sft")
    parser.add_argument("--output_dir", type=str, default="./results/models/ppo")
    return parser.parse_args()


def main():
    args = parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    torch.manual_seed(config["project"]["seed"])
    
    print("Loading datasets...")
    train_ds = load_summarization_dataset(config["data"]["dataset_name"], split=config["data"]["train_split"])
    
    print("Loading model from SFT checkpoint...")
    model, tokenizer = load_base_model_and_tokenizer(
        model_name=args.sft_checkpoint, tokenizer_name=config["model"]["tokenizer_name"],
        torch_dtype=config["model"]["torch_dtype"], use_flash_attention=config["model"]["use_flash_attention"],
    )
    
    print("Applying LoRA...")
    model = apply_lora(model, config["lora"])
    
    print("Loading reference model...")
    ref_model, _ = load_base_model_and_tokenizer(
        model_name=args.sft_checkpoint, tokenizer_name=config["model"]["tokenizer_name"],
        torch_dtype=config["model"]["torch_dtype"],
    )
    ref_model = apply_lora(ref_model, config["lora"])
    for param in ref_model.parameters():
        param.requires_grad = False
    
    print("Loading sentiment classifier...")
    sentiment_classifier = FrozenSentimentClassifier(
        model_name=config["sentiment_classifier"]["model_name"], device="cuda",
        max_length=config["sentiment_classifier"]["max_length"],
    )
    
    ppo_config = PPOConfig(
        model_name=args.sft_checkpoint, learning_rate=config["ppo"]["learning_rate"],
        batch_size=config["ppo"]["batch_size"], mini_batch_size=config["ppo"]["mini_batch_size"],
        ppo_epochs=config["ppo"]["num_ppo_epochs"], gamma=config["ppo"]["gamma"],
        lam=config["ppo"]["lam"], cliprange=config["ppo"]["cliprange"],
        cliprange_value=config["ppo"]["cliprange_value"], vf_coef=config["ppo"]["vf_coef"],
        init_kl_coef=config["ppo"]["init_kl_coef"], horizon=config["ppo"]["horizon"],
    )
    
    print("Initializing PPO trainer...")
    trainer = SentimentAwarePPOTrainer(
        config=ppo_config, model=model, ref_model=ref_model, tokenizer=tokenizer,
        sentiment_classifier=sentiment_classifier, beta=config["ppo"]["init_kl_coef"],
        gamma=config["ppo"]["sentiment_relaxation"],
    )
    
    print("Starting PPO training...")
    # Extend with full generation/reward loop as needed
    
    trainer.save_model(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
