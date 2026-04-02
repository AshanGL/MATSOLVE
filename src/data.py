"""
data.py — OlymMATH Dataset Loader
Handles JSONL loading, splitting, chat-template formatting, and rich display.
"""

import json
import random
from pathlib import Path
from typing import Optional
from collections import Counter

from datasets import Dataset
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()

SYSTEM_PROMPT = (
    "You are an elite olympiad mathematics solver. "
    "Think step-by-step with rigorous logic. "
    "Label each step clearly. "
    "State your final answer explicitly at the end."
)


def format_example(problem: str, answer: str) -> list[dict]:
    return [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": problem},
        {"role": "assistant", "content": f"**Solution:**\n\n{answer}"},
    ]


def apply_chat_template(tokenizer, example: dict) -> dict:
    messages = format_example(example["problem"], example["answer"])
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
    )
    return {"text": text}


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_dataset_split(
    jsonl_path: str | Path,
    train_pct: float = 0.80,
    seed: int = 42,
    max_samples: Optional[int] = None,
) -> tuple[Dataset, Dataset]:
    records = load_jsonl(jsonl_path)
    random.seed(seed)
    random.shuffle(records)
    if max_samples:
        records = records[:max_samples]
    idx = int(len(records) * train_pct)
    train_r, eval_r = records[:idx], records[idx:]
    _summary(records, train_r, eval_r)
    return Dataset.from_list(train_r), Dataset.from_list(eval_r)


def _summary(all_r, tr, ev):
    subj = Counter(r.get("subject","?") for r in all_r)
    colors = {"Algebra":"bright_cyan","Geometry":"bright_green",
              "Combinatorics":"bright_yellow","Number Theory":"bright_magenta"}

    t = Table(title="📊  OlymMATH Dataset", box=box.ROUNDED, border_style="bright_blue",
              header_style="bold bright_white on dark_blue", show_footer=True)
    t.add_column("Split",    style="bold", footer="Total")
    t.add_column("Samples",  justify="right", footer=str(len(all_r)))
    t.add_column("% Data",   justify="right", footer="100%")
    t.add_row("Train", str(len(tr)), f"{len(tr)/len(all_r)*100:.1f}%", style="bright_green")
    t.add_row("Eval",  str(len(ev)), f"{len(ev)/len(all_r)*100:.1f}%", style="bright_yellow")
    console.print(t)

    s = Table(title="🔬  Subject Distribution", box=box.SIMPLE_HEAD,
              border_style="dim", header_style="bold")
    s.add_column("Subject")
    s.add_column("Count", justify="right")
    s.add_column("Bar")
    for subj_name, cnt in subj.most_common():
        c = colors.get(subj_name, "white")
        bar = f"[{c}]{'█' * int(cnt/len(all_r)*30)}[/]"
        s.add_row(f"[{c}]{subj_name}[/]", str(cnt), bar)
    console.print(s)
