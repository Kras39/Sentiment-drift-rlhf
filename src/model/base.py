"""
src/model/base.py
Load base causal LM and apply LoRA via PEFT.
Compatible with ROCm (bfloat16).
"""
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType


def get_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch.dtype."""
    return {"float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16}[dtype_str]


def load_base_model_and_tokenizer(
    model_name: str,
    tokenizer_name: Optional[str] = None,
    torch_dtype: str = "bfloat16",
    use_flash_attention: bool = False,
    device_map: str = "auto",
):
    """Load base causal LM and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name or model_name,
        padding_side="left",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = dict(
        torch_dtype=get_dtype(torch_dtype),
        device_map=device_map,
        trust_remote_code=True,
    )
    if use_flash_attention:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def apply_lora(model, lora_cfg: dict):
    """Apply LoRA adapter to model."""
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        target_modules=lora_cfg.get("target_modules",
                                    ["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    return get_peft_model(model, peft_config)
