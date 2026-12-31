"""
scripts/train_sft.py
Launch SFT (Supervised Fine-Tuning) phase.
"""
import argparse
import yaml
import torch
from pathlib import Path

from src.data import load_summarization_dataset, tokenize_fn
from src.model import load_base_model_and_tokenizer, apply_lora
from src.training import SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Run SFT training")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--output_dir", type=str, default="./results/models/sft")
    return parser.parse_args()


def main():
    args = parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    torch.manual_seed(config["project"]["seed"])
    
    print("Loading datasets...")
    train_ds = load_summarization_dataset(
        config["data"]["dataset_name"], split=config["data"]["train_split"]
    )
    val_ds = load_summarization_dataset(
        config["data"]["dataset_name"], split=config["data"]["val_split"]
    )
    
    print("Loading model...")
    model, tokenizer = load_base_model_and_tokenizer(
        model_name=config["model"]["base_model"],
        tokenizer_name=config["model"]["tokenizer_name"],
        torch_dtype=config["model"]["torch_dtype"],
        use_flash_attention=config["model"]["use_flash_attention"],
    )
    
    print("Applying LoRA...")
    model = apply_lora(model, config["lora"])
    
    print("Tokenizing datasets...")
    train_ds = train_ds.map(
        lambda x: tokenize_fn(x, tokenizer, max_input_length=config["data"]["max_input_length"], max_target_length=config["data"]["max_target_length"]),
        batched=True, remove_columns=train_ds.column_names,
    )
    val_ds = val_ds.map(
        lambda x: tokenize_fn(x, tokenizer, max_input_length=config["data"]["max_input_length"], max_target_length=config["data"]["max_target_length"]),
        batched=True, remove_columns=val_ds.column_names,
    )
    
    training_args = {"output_dir": args.output_dir, "use_wandb": config["project"]["use_wandb"], **config["sft"]}
    
    print("Initializing SFT trainer...")
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=val_ds, training_args=training_args)
    
    print("Starting SFT training...")
    best_checkpoint = trainer.train()
    print(f"Best checkpoint: {best_checkpoint}")
    
    trainer.save_model(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
