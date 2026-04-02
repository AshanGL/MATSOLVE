"""
train.py — Training Engine (SFT + GRPO)

GRPO reward functions are wired to match the architecture:
  • Exact-match reward     ← Answer Verifier signal
  • Step-quality reward    ← PRM step scores
  • Format reward          ← Step Scorer heuristics
These feed back into the MRVM Weight Updater (GRPO) stage.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    output_dir: str                     = "./checkpoints"
    run_name: str                       = "olympiad-solver"
    num_train_epochs: int               = 3
    per_device_train_batch_size: int    = 2
    per_device_eval_batch_size: int     = 2
    gradient_accumulation_steps: int    = 4
    learning_rate: float                = 2e-4
    warmup_ratio: float                 = 0.05
    lr_scheduler_type: str              = "cosine"
    weight_decay: float                 = 0.01
    max_grad_norm: float                = 1.0
    max_seq_length: int                 = 4096
    packing: bool                       = True
    eval_strategy: str                  = "steps"
    eval_steps: int                     = 50
    save_strategy: str                  = "steps"
    save_steps: int                     = 100
    save_total_limit: int               = 3
    load_best_model_at_end: bool        = True
    metric_for_best_model: str          = "eval_loss"
    logging_steps: int                  = 10
    report_to: str                      = "none"
    bf16: bool                          = True
    fp16: bool                          = False
    # GRPO
    use_grpo: bool                      = False
    grpo_num_generations: int           = 4
    grpo_max_prompt_length: int         = 1024
    grpo_max_completion_length: int     = 3072
    dataloader_num_workers: int         = 2
    seed: int                           = 42


# ─────────────────────────────────────────────────────────────────────────────
# SFT
# ─────────────────────────────────────────────────────────────────────────────
def train_sft(model, tokenizer, train_dataset, eval_dataset, cfg: TrainingConfig):
    from trl import SFTTrainer, SFTConfig
    _banner("SFT", cfg, len(train_dataset), len(eval_dataset))

    args = SFTConfig(
        output_dir=cfg.output_dir, run_name=cfg.run_name,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type, weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm, max_seq_length=cfg.max_seq_length,
        packing=cfg.packing, eval_strategy=cfg.eval_strategy, eval_steps=cfg.eval_steps,
        save_strategy=cfg.save_strategy, save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=cfg.load_best_model_at_end,
        metric_for_best_model=cfg.metric_for_best_model,
        logging_steps=cfg.logging_steps, report_to=cfg.report_to,
        bf16=cfg.bf16, fp16=cfg.fp16,
        dataloader_num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed, dataset_text_field="text",
    )
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=train_dataset, eval_dataset=eval_dataset, args=args,
    )
    console.print("[bright_yellow]🚀  SFT training started…[/]")
    result = trainer.train()
    _show_metrics(result)
    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# GRPO reward functions  (wired to architecture stages)
# ─────────────────────────────────────────────────────────────────────────────
def _reward_exact_match(prompts, completions, answers=None, **kw) -> list[float]:
    """Answer Verifier signal: +1 for correct final answer."""
    rewards = []
    for i, c in enumerate(completions):
        text = c[0]["content"] if isinstance(c, list) else c
        nums = re.findall(r"-?\d+(?:[./]\d+)?", text.replace(",", ""))
        pred = nums[-1] if nums else ""
        ref  = str(answers[i]).strip() if answers and i < len(answers) else ""
        rewards.append(1.0 if pred.strip() == ref else 0.0)
    return rewards


def _reward_step_quality(prompts, completions, **kw) -> list[float]:
    """
    PRM proxy: reward based on mean step quality (mirrors score_steps in inference.py).
    This is the step-level reward signal from the PRM stage.
    """
    rewards = []
    for c in completions:
        text   = c[0]["content"] if isinstance(c, list) else c
        steps  = re.split(r"\n(?=Step \d+|^\d+\.)", text, flags=re.MULTILINE)
        scores = []
        for s in steps:
            if not s.strip(): continue
            sc = 0.5
            if re.search(r"[=+\-*/^√∫∑]", s):              sc += 0.15
            if re.search(r"\b(therefore|thus|since|hence)\b", s, re.I): sc += 0.15
            if re.match(r"^(Step \d+|\d+\.)", s.strip()):    sc += 0.10
            if len(s.strip()) < 30:                          sc -= 0.20
            scores.append(min(max(sc, 0.0), 1.0))
        rewards.append(float(np.mean(scores)) if scores else 0.3)
    return rewards


def _reward_format(prompts, completions, **kw) -> list[float]:
    """Step Scorer: reward structured reasoning format."""
    rewards = []
    for c in completions:
        text = c[0]["content"] if isinstance(c, list) else c
        sc   = 0.0
        if re.search(r"(step \d+|^\d+\.)", text, re.I|re.M): sc += 0.3
        if re.search(r"\b(therefore|thus|hence|∴)\b", text, re.I): sc += 0.3
        if re.search(r"\b(final answer|answer)\b.*[:=]", text, re.I): sc += 0.4
        rewards.append(sc)
    return rewards


def _reward_length(prompts, completions, **kw) -> list[float]:
    """Penalise trivially short completions."""
    return [
        0.0 if len((c[0]["content"] if isinstance(c,list) else c)) < 80 else 0.1
        for c in completions
    ]


# ─────────────────────────────────────────────────────────────────────────────
# GRPO  (MRVM Weight Updater stage)
# ─────────────────────────────────────────────────────────────────────────────
def train_grpo(model, tokenizer, train_dataset, eval_dataset, cfg: TrainingConfig):
    from trl import GRPOTrainer, GRPOConfig
    _banner("GRPO", cfg, len(train_dataset), len(eval_dataset))

    args = GRPOConfig(
        output_dir=cfg.output_dir, run_name=cfg.run_name+"-grpo",
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type, weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps, save_steps=cfg.save_steps,
        bf16=cfg.bf16, fp16=cfg.fp16,
        num_generations=cfg.grpo_num_generations,
        max_prompt_length=cfg.grpo_max_prompt_length,
        max_completion_length=cfg.grpo_max_completion_length,
        report_to=cfg.report_to, seed=cfg.seed,
    )
    trainer = GRPOTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=train_dataset,
        reward_funcs=[
            _reward_exact_match,   # Answer Verifier
            _reward_step_quality,  # PRM step scores
            _reward_format,        # Step Scorer format
            _reward_length,        # length guard
        ],
        args=args,
    )
    console.print("[bright_yellow]🚀  GRPO training started (MRVM Weight Updater)…[/]")
    result = trainer.train()
    _show_metrics(result)
    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _banner(mode, cfg, n_tr, n_ev):
    eff = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    steps = math.ceil(n_tr / eff) * cfg.num_train_epochs
    color = "bright_cyan" if mode == "SFT" else "bright_magenta"
    console.print(Panel(
        f"[bold {color}]Mode:[/] {mode}\n"
        f"[dim]Train={n_tr}  Eval={n_ev}  Epochs={cfg.num_train_epochs}  "
        f"EffBatch={eff}  LR={cfg.learning_rate:.0e}  ~{steps} steps[/]",
        title=f"[bold]🏋  Training — {mode}[/]", border_style=color,
    ))


def _show_metrics(result):
    m = result.metrics if hasattr(result, "metrics") else {}
    if not m:
        console.print("[bright_green]✅  Training complete.[/]")
        return
    t = Table(box=box.SIMPLE, show_header=False, border_style="dim")
    t.add_column("Metric", style="dim")
    t.add_column("Value", style="bold bright_green")
    for k, v in m.items():
        t.add_row(k.replace("_"," ").title(), f"{v:.4f}" if isinstance(v,float) else str(v))
    console.print(Panel(t, title="[bold]✅  Training Complete[/]", border_style="bright_green"))
