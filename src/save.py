"""
save.py — Complete Architecture Save / Load
Saves adapter, tokenizer, both configs, architecture metadata, and optional GGUF.
"""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree
from rich import box

console = Console()


def save_complete(model, tokenizer, model_cfg, train_cfg, output_dir,
                  run_stats=None, push_to_hub=False, hub_repo_id=None,
                  save_gguf=False, gguf_quantization="q4_k_m") -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    console.print(Panel(f"[dim]{out}[/]", title="[bold bright_blue]💾  Saving Architecture[/]", border_style="bright_blue"))

    # Adapter
    _step("Model weights…")
    try:
        model.save_pretrained(str(out / "adapter"))
        console.print("   [bright_green]✓[/] adapter/")
    except Exception as e:
        console.print(f"   [bright_red]✗[/] {e}")

    # Tokenizer
    _step("Tokenizer…")
    tokenizer.save_pretrained(str(out / "tokenizer"))
    console.print("   [bright_green]✓[/] tokenizer/")

    # Configs
    _step("Configs…")
    _jdump(out / "model_config.json",  _dc(model_cfg))
    _jdump(out / "train_config.json",  _dc(train_cfg))
    console.print("   [bright_green]✓[/] model_config.json + train_config.json")

    # Architecture metadata
    _step("Architecture metadata…")
    _jdump(out / "architecture.json", {
        "version": "2.0",
        "pipeline": [
            "subject_classifier_confidence_gate",
            "problem_decomposer_lemmas_subgoals",
            "prompt_builder",
            "embedding_store_online_updates",
            "llm_solver_a_frozen",
            "llm_solver_b_frozen",
            "step_scorer_a",
            "step_scorer_b",
            "process_reward_model_prm",
            "answer_verifier",
            "mrvm_weight_updater_grpo",
        ],
        "model_name": getattr(model_cfg, "model_name", "?"),
        "saved_at":   datetime.now().isoformat(),
        "run_stats":  run_stats or {},
    })
    console.print("   [bright_green]✓[/] architecture.json")

    # GGUF
    if save_gguf:
        _step(f"GGUF ({gguf_quantization})…")
        gguf = out / "gguf"; gguf.mkdir(exist_ok=True)
        try:
            model.save_pretrained_gguf(str(gguf), tokenizer, quantization_method=gguf_quantization)
            console.print(f"   [bright_green]✓[/] gguf/")
        except Exception as e:
            console.print(f"   [bright_yellow]⚠  skipped:[/] {e}")

    # Hub
    if push_to_hub and hub_repo_id:
        _step(f"Push to Hub: {hub_repo_id}…")
        try:
            model.push_to_hub(hub_repo_id)
            tokenizer.push_to_hub(hub_repo_id)
            console.print(f"   [bright_green]✓[/] https://huggingface.co/{hub_repo_id}")
        except Exception as e:
            console.print(f"   [bright_red]✗[/] {e}")

    _tree(out)
    return out


def load_complete(saved_dir, device="auto"):
    sd = Path(saved_dir)
    console.print(Panel(f"[dim]{sd}[/]", title="[bold bright_blue]📂  Loading Architecture[/]", border_style="bright_blue"))
    meta   = _jload(sd / "architecture.json")
    mcfg_d = _jload(sd / "model_config.json")
    tcfg_d = _jload(sd / "train_config.json")

    _step(f"Loading {mcfg_d.get('model_name','?')}…")
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(sd/"adapter"),
            dtype=mcfg_d.get("dtype"), max_seq_length=mcfg_d.get("max_seq_length",4096),
            load_in_4bit=mcfg_d.get("load_in_4bit",False),
        )
        console.print("   [bright_green]✓[/] Unsloth")
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model     = AutoModelForCausalLM.from_pretrained(str(sd/"adapter"), device_map=device)
        tokenizer = AutoTokenizer.from_pretrained(str(sd/"tokenizer"))
        console.print("   [bright_green]✓[/] HuggingFace")

    console.print(Panel(
        f"Model: {mcfg_d.get('model_name','?')}\n"
        f"Saved: {meta.get('saved_at','?')}\n"
        f"Pipeline stages: {len(meta.get('pipeline',[]))}",
        title="[bold bright_green]✅  Loaded[/]", border_style="bright_green",
    ))
    return model, tokenizer, mcfg_d, tcfg_d, meta


def _step(msg): console.print(f"[bright_blue]→[/] {msg}")
def _dc(obj):
    import dataclasses
    return dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else getattr(obj,"__dict__",{})
def _jdump(p, d):
    with open(p,"w") as f: json.dump(d, f, indent=2, default=str)
def _jload(p):
    if not Path(p).exists(): return {}
    with open(p) as f: return json.load(f)
def _fmt(n):
    for u in ("B","KB","MB","GB"):
        if n<1024: return f"{n:.1f} {u}"
        n/=1024
    return f"{n:.1f} TB"
def _tree(d: Path):
    tree = Tree(f"[bold]{d.name}/[/]")
    for c in sorted(d.iterdir()):
        if c.is_dir():
            b = tree.add(f"[bright_cyan]📁 {c.name}/[/]")
            for f in sorted(c.iterdir())[:4]:
                b.add(f"[dim]{f.name}  {_fmt(f.stat().st_size)}[/]")
        else:
            tree.add(f"[bright_white]📄 {c.name}[/]  [dim]{_fmt(c.stat().st_size)}[/]")
    console.print(Panel(tree, title="[bold]📦  Saved Files[/]", border_style="dim"))
