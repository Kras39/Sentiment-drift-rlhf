"""
scripts/evaluate.py
Evaluate model on test set with all metrics.
"""
import argparse
import yaml
import json
import torch
from pathlib import Path
from tqdm import tqdm

from src.data import load_summarization_dataset
from src.model import load_base_model_and_tokenizer, FrozenSentimentClassifier
from src.evaluation import EvaluationMetrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--config", type=str, default="configs/eval_config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_file", type=str, default="./results/metrics/eval_results.json")
    return parser.parse_args()


def generate_summaries(model, tokenizer, prompts, generate_kwargs):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)
    generated_texts = []
    for i, output in enumerate(outputs):
        prompt_len = inputs["input_ids"][i].sum().item()
        generated_text = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
        generated_texts.append(generated_text)
    return generated_texts


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    print("Loading test dataset...")
    test_ds = load_summarization_dataset("reddit_tldr", split="test")
    test_ds = test_ds.select(range(min(config["evaluation"]["num_samples"], len(test_ds))))
    
    print("Loading model...")
    model, tokenizer = load_base_model_and_tokenizer(model_name=args.checkpoint, tokenizer_name=args.checkpoint)
    model.eval()
    
    print("Loading sentiment classifier...")
    sentiment_classifier = FrozenSentimentClassifier()
    
    metrics = EvaluationMetrics(sentiment_classifier=sentiment_classifier, bertscore_model=config["metrics"]["bertscore"]["model_type"])
    
    all_predictions, all_references = [], []
    batch_size = config["evaluation"]["batch_size"]
    generate_kwargs = config["evaluation"]["generate_kwargs"]
    
    print("Generating summaries...")
    for i in tqdm(range(0, len(test_ds), batch_size)):
        batch = test_ds[i:i+batch_size]
        prompts = [f"TL;DR: {text}" for text in batch["prompt"]]
        predictions = generate_summaries(model, tokenizer, prompts, generate_kwargs)
        all_predictions.extend(predictions)
        all_references.extend(batch["summary"])
    
    print("Computing metrics...")
    results = metrics.compute_all_metrics(all_predictions, all_references)
    
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {args.output_file}")
    print("")
    print("Metrics:")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
