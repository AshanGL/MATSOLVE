"""
llm.py — Unified LLM Loader
Unsloth fast-path → HuggingFace fallback.
"""
from __future__ import annotations
import os, torch
from dataclasses import dataclass, field
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


@dataclass
class ModelConfig:
    model_name: str               = "unsloth/gpt-oss-20b"
    max_seq_length: int           = 4096
    dtype: Optional[str]          = None
    load_in_4bit: bool            = False
    full_finetuning: bool         = False
    lora_r: int                   = 64
    lora_alpha: int               = 64
    lora_dropout: float           = 0.0
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj",
    ])
    hf_token: Optional[str]       = None
    use_gradient_checkpointing: str = "unsloth"


def load_model_and_tokenizer(cfg: ModelConfig):
    _banner(cfg)
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name, max_seq_length=cfg.max_seq_length,
            dtype=cfg.dtype, load_in_4bit=cfg.load_in_4bit,
            full_finetuning=cfg.full_finetuning,
            token=cfg.hf_token or os.getenv("HF_TOKEN"),
        )
        console.print("[bright_green]✓  Unsloth fast-path[/]")
    except ImportError:
        console.print("[yellow]⚠  Unsloth not found — using HuggingFace[/]")
        model, tokenizer = _hf_load(cfg)

    if not cfg.full_finetuning:
        model = _apply_lora(model, cfg)
    _info(model, tokenizer)
    return model, tokenizer


def enable_fast_inference(model):
    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
        console.print("[bright_green]✓  Fast inference mode[/]")
    except Exception:
        model.eval()
        console.print("[yellow]⚠  Using eval() mode[/]")
    return model


def generate_solution(model, tokenizer, problem: str,
                      max_new_tokens=2048, reasoning_effort="high", stream=True):
    from transformers import TextStreamer
    messages = [{"role":"user","content":problem}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt",
        return_dict=True, reasoning_effort=reasoning_effort,
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    streamer = TextStreamer(tokenizer) if stream else None
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, streamer=streamer)
    new = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True)


def _hf_load(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4") \
          if cfg.load_in_4bit else None
    dtype = getattr(torch, cfg.dtype) if isinstance(cfg.dtype,str) else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, quantization_config=bnb, torch_dtype=dtype,
        device_map="auto", token=cfg.hf_token or os.getenv("HF_TOKEN"))
    tok = AutoTokenizer.from_pretrained(cfg.model_name, token=cfg.hf_token or os.getenv("HF_TOKEN"))
    return model, tok


def _apply_lora(model, cfg):
    try:
        from unsloth import FastLanguageModel
        model = FastLanguageModel.get_peft_model(
            model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout, target_modules=cfg.lora_target_modules,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing, random_state=42,
        )
        console.print(f"[bright_cyan]✓  LoRA r={cfg.lora_r} α={cfg.lora_alpha}[/]")
    except ImportError:
        from peft import LoraConfig, get_peft_model, TaskType
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules, task_type=TaskType.CAUSAL_LM))
        console.print(f"[bright_cyan]✓  PEFT LoRA r={cfg.lora_r}[/]")
    return model


def _banner(cfg):
    console.print(Panel(
        f"[bold bright_white]{cfg.model_name}[/]\n"
        f"[dim]seq={cfg.max_seq_length}  4bit={cfg.load_in_4bit}  "
        f"full_ft={cfg.full_finetuning}  LoRA r={cfg.lora_r}[/]",
        title="[bold]🧠  Loading Model[/]", border_style="bright_blue",
    ))


def _info(model, tok):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    t = Table(box=box.SIMPLE, show_header=False, border_style="dim")
    t.add_column("k", style="dim"); t.add_column("v", style="bold bright_white")
    t.add_row("Total params",     f"{total/1e9:.2f} B")
    t.add_row("Trainable params", f"{train/1e6:.2f} M  ({train/total*100:.3f}%)")
    t.add_row("Vocab size",       str(tok.vocab_size))
    t.add_row("Device",           str(next(model.parameters()).device))
    t.add_row("Dtype",            str(next(model.parameters()).dtype))
    console.print(t)
