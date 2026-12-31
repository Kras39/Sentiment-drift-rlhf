"""
src/training/sft_trainer.py
SFT phase: train causal LM on (prompt, reference_summary) pairs.
Used as warm-start for PPO.
"""
from typing import Dict, Any
import torch
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import PeftModel


class SFTTrainer:
    def __init__(
        self,
        model: PeftModel,
        tokenizer,
        train_dataset,
        eval_dataset,
        training_args: Dict[str, Any],
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        
        self.training_args = TrainingArguments(
            output_dir=training_args["output_dir"],
            num_train_epochs=training_args.get("num_epochs", 3),
            per_device_train_batch_size=training_args.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=training_args.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=training_args.get("gradient_accumulation_steps", 8),
            learning_rate=training_args.get("learning_rate", 2e-5),
            weight_decay=training_args.get("weight_decay", 0.01),
            warmup_ratio=training_args.get("warmup_ratio", 0.03),
            lr_scheduler_type=training_args.get("lr_scheduler_type", "cosine"),
            max_grad_norm=training_args.get("max_grad_norm", 1.0),
            save_steps=training_args.get("save_steps", 500),
            eval_steps=training_args.get("eval_steps", 250),
            logging_steps=training_args.get("logging_steps", 10),
            eval_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            bf16=True,  # ROCm supports bfloat16
            dataloader_num_workers=training_args.get("num_workers", 4),
            report_to=["wandb"] if training_args.get("use_wandb", False) else ["none"],
        )
        
        self.data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            return_tensors="pt",
        )
        
        self.trainer = Trainer(
            model=model,
            args=self.training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=self.data_collator,
        )
    
    def train(self):
        """Run SFT training."""
        self.trainer.train()
        return self.trainer.state.best_model_checkpoint
    
    def save_model(self, output_dir: str):
        """Save final model."""
        self.trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
