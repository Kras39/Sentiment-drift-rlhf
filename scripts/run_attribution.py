"""
scripts/run_attribution.py
Run Policy Attribution analysis on trained model.
"""
import argparse
import yaml
import torch
from pathlib import Path

from src.data import load_summarization_dataset
from src.model import load_base_model_and_tokenizer
from src.attribution import PolicyAttributionAnalyzer


def parse_args():
    parser = argparse.ArgumentParser(description="Run attribution analysis")
    parser.add_argument("--config", type=str, default="configs/attribution_config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./results/attribution")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    print("Loading sample data...")
    test_ds = load_summarization_dataset("reddit_tldr", split="test")
    test_ds = test_ds.select(range(config["attribution"]["sample_size"]))
    
    print("Loading model...")
    model, tokenizer = load_base_model_and_tokenizer(model_name=args.checkpoint, tokenizer_name=args.checkpoint)
    model.eval()
    
    print("Initializing attribution analyzer...")
    analyzer = PolicyAttributionAnalyzer(
        model=model, tokenizer=tokenizer, method=config["attribution"]["method"],
        n_steps=config["attribution"]["n_steps"], internal_batch_size=config["attribution"]["internal_batch_size"],
    )
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Running attribution analysis...")
    for i in range(min(10, len(test_ds))):
        sample = test_ds[i]
        prompt = f"TL;DR: {sample['prompt']}"
        inputs = tokenizer(prompt, return_tensors="pt")
        
        results = analyzer.analyze_components(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            components=config["attribution"]["components"], top_k=config["visualization"]["top_k_tokens"],
        )
        
        if "reward" in results:
            viz_path = output_dir / f"sample_{i}_attribution.pdf"
            analyzer.visualize_attribution(text=prompt, attributions=results["reward"]["attributions"], output_path=str(viz_path), colormap=config["visualization"]["colormap"])
            print(f"  Sample {i}: visualization saved to {viz_path}")
    
    print(f"Attribution analysis complete. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
