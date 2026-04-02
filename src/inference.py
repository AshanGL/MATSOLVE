"""
inference.py — Full Architecture Pipeline (matches improved_architecture.svg exactly)

Flow:
  Input
    → Subject Classifier + Confidence Gate          [MRVM, purple]
    → Problem Decomposer (lemmas / subgoals)        [MRVM, purple]
    ↙                              ↘
  Prompt Builder                  Embedding Store   [green, online updates]
  (injects strategy + subgoal)  ← (retrieval dashed)
    ↓                              ↓
  LLM Solver A (frozen)       LLM Solver B (frozen) [grey boxes]
    ↓                              ↓
  Step Scorer A               Step Scorer B         [orange NEW]
            ↘                ↙
         Process Reward Model (PRM)                  [orange NEW — scores each reasoning step]
                    ↓
            Answer Verifier                          [orange — final + step-level reward]
                    ↓
          MRVM Weight Updater (GRPO)                 [green]
        ↗ online feedback → Embedding Store
        ↗ re-prompt on fail → Prompt Builder
"""

from __future__ import annotations

import re
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import torch
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree
from rich.table import Table
from rich import box

console = Console()

SUBJECTS = ["Algebra", "Geometry", "Combinatorics", "Number Theory", "Calculus", "Other"]


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SubGoal:
    id: int
    description: str
    strategy: str = ""
    solution_a: str = ""
    solution_b: str = ""
    step_scores_a: list[float] = field(default_factory=list)
    step_scores_b: list[float] = field(default_factory=list)
    prm_score: float = 0.0
    best_solution: str = ""


@dataclass
class SolveResult:
    problem: str
    subject: str
    classifier_confidence: float
    parallel_paths_used: bool
    subgoals: list[SubGoal]
    final_answer: str
    verified: bool
    verifier_score: float
    reprompt_count: int
    elapsed_sec: float


# ─────────────────────────────────────────────────────────────────────────────
# In-memory Embedding Store  (online updates after each successful solve)
# ─────────────────────────────────────────────────────────────────────────────
class EmbeddingStore:
    """
    Lightweight vector store.
    Replace with FAISS / ChromaDB for production scale.
    Updated online after every solve (green feedback loop in diagram).
    """
    def __init__(self):
        self._entries: list[dict] = []

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(128, dtype=np.float32)
        for ch in text[:512]:
            vec[ord(ch) % 128] += 1.0
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec

    def add(self, problem: str, solution: str, subject: str):
        self._entries.append({
            "problem": problem, "solution": solution,
            "subject": subject, "embedding": self._embed(problem),
        })

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self._entries:
            return []
        q = self._embed(query)
        scored = sorted(
            [(float(np.dot(e["embedding"], q)), e) for e in self._entries],
            reverse=True,
        )
        return [e for _, e in scored[:top_k]]

    def __len__(self):
        return len(self._entries)


# Global session-level store — MRVM updates it online
_store = EmbeddingStore()


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Subject Classifier + Confidence Gate
# ─────────────────────────────────────────────────────────────────────────────
def classify_and_gate(
    model, tokenizer, problem: str, threshold: float = 0.60
) -> tuple[str, float, bool]:
    """
    Returns (subject, confidence, parallel_paths_activated).
    parallel=True when confidence < threshold → both LLM A and B are used.
    """
    prompt = (
        f"Classify into ONE of: {', '.join(SUBJECTS)}.\n"
        f"Reply ONLY: <subject>|<confidence_0_to_100>\n\n"
        f"Problem: {problem[:600]}"
    )
    raw = _gen(model, tokenizer, prompt, max_new_tokens=20)
    m = re.search(r"(\w[\w\s]+)\|(\d+)", raw)
    if m:
        subj = next((s for s in SUBJECTS if s.lower() in m.group(1).lower()), "Other")
        conf = min(max(float(m.group(2)) / 100.0, 0.0), 1.0)
    else:
        subj, conf = "Other", 0.45
    return subj, conf, conf < threshold


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Problem Decomposer  (NEW: splits into lemmas / subgoals)
# ─────────────────────────────────────────────────────────────────────────────
def decompose(model, tokenizer, problem: str, subject: str) -> list[str]:
    prompt = (
        f"Decompose this {subject} olympiad problem into 2-4 lemmas or subgoals.\n"
        f"Number each: 1. ... 2. ...\n\nProblem: {problem}"
    )
    raw = _gen(model, tokenizer, prompt, max_new_tokens=512)
    parts = re.split(r"\n\s*\d+\.", "\n" + raw)
    out = [p.strip() for p in parts if len(p.strip()) > 15]
    return out[:4] if out else [problem]


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3a — Prompt Builder  (injects strategy + subgoal from embedding store)
# ─────────────────────────────────────────────────────────────────────────────
_STRATEGY = {
    "Algebra":       "Apply AM-GM, Cauchy-Schwarz, or algebraic manipulation.",
    "Geometry":      "Use coordinates, trigonometry, or synthetic methods.",
    "Combinatorics": "Use counting principles, pigeonhole, or generating functions.",
    "Number Theory": "Use modular arithmetic, divisibility, or Diophantine analysis.",
    "Calculus":      "Use derivatives, integrals, or limit analysis.",
    "Other":         "Apply rigorous step-by-step mathematical reasoning.",
}

def build_prompt(subgoal: str, subject: str, similar: list[dict]) -> str:
    strategy = _STRATEGY.get(subject, _STRATEGY["Other"])
    ex_block = ""
    if similar:
        ex_block = "\n\nRelevant similar problems:\n"
        for i, e in enumerate(similar[:2], 1):
            ex_block += f"\nEx {i}: {e['problem'][:180]}\nApproach: {e['solution'][:180]}\n"
    return (
        f"Strategy hint: {strategy}\n"
        f"Subgoal: {subgoal}"
        f"{ex_block}\n\n"
        f"Solve step-by-step. Label each step (Step 1:, Step 2:, …)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3b — LLM Solver A / B  (frozen backbone)
# ─────────────────────────────────────────────────────────────────────────────
def llm_solve(model, tokenizer, prompt: str, temperature: float = 0.0) -> str:
    return _gen(model, tokenizer, prompt, max_new_tokens=1024, temperature=temperature)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4a — Step Scorer  (feeds per-step scores to PRM)
# ─────────────────────────────────────────────────────────────────────────────
def score_steps(solution: str) -> list[float]:
    steps = re.split(r"\n(?=Step \d+|^\d+\.)", solution, flags=re.MULTILINE)
    scores = []
    for s in steps:
        if not s.strip():
            continue
        sc = 0.5
        if re.search(r"[=+\-*/^√∫∑]", s):            sc += 0.15
        if re.search(r"\b(therefore|thus|since|hence)\b", s, re.I): sc += 0.15
        if re.match(r"^(Step \d+|\d+\.)", s.strip()):  sc += 0.10
        if len(s.strip()) < 30:                        sc -= 0.20
        scores.append(min(max(sc, 0.0), 1.0))
    return scores or [0.5]


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4b — Process Reward Model (PRM)   NEW
# ─────────────────────────────────────────────────────────────────────────────
def prm_select(
    sol_a: str, sol_b: str,
    sc_a: list[float], sc_b: list[float],
) -> tuple[str, float]:
    """Scores each reasoning step; picks the solution with higher mean step quality."""
    avg_a = float(np.mean(sc_a)) if sc_a else 0.0
    avg_b = float(np.mean(sc_b)) if sc_b else 0.0
    return (sol_a, avg_a) if avg_a >= avg_b else (sol_b, avg_b)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Answer Verifier  (final + step-level reward signal)
# ─────────────────────────────────────────────────────────────────────────────
def verify(model, tokenizer, problem: str, solution: str) -> tuple[bool, float]:
    prompt = (
        f"Verify this math solution carefully. Check every step.\n"
        f"Reply: VALID|<0-100>  or  INVALID|<0-100>\n\n"
        f"Problem: {problem[:400]}\nSolution: {solution[:800]}"
    )
    raw = _gen(model, tokenizer, prompt, max_new_tokens=30)
    ok = "VALID" in raw.upper() and "INVALID" not in raw.upper()
    m = re.search(r"\|(\d+)", raw)
    score = float(m.group(1)) / 100.0 if m else (0.75 if ok else 0.25)
    return ok, score


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6 — MRVM Online Update  (green feedback → Embedding Store)
# ─────────────────────────────────────────────────────────────────────────────
def mrvm_online_update(problem: str, solution: str, subject: str, score: float) -> bool:
    """Add high-quality solutions to the embedding store after each solve."""
    if score > 0.60:
        _store.add(problem, solution, subject)
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def solve(
    model, tokenizer, problem: str,
    confidence_threshold: float = 0.60,
    max_reprompts: int = 2,
    verbose: bool = True,
) -> SolveResult:
    t0 = time.time()
    reprompts = 0

    if verbose:
        console.print(Panel(
            f"[italic]{problem[:350]}{'…' if len(problem)>350 else ''}[/]",
            title="[bold bright_yellow]📐  Olympiad Problem[/]", border_style="yellow",
        ))

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    _s("1", "Subject Classifier + Confidence Gate", "#534AB7")
    subject, conf, parallel = classify_and_gate(model, tokenizer, problem, confidence_threshold)
    console.print(
        f"   Subject=[bright_cyan]{subject}[/]  Conf=[{'bright_green' if not parallel else 'bright_yellow'}]{conf:.0%}[/]"
        + ("  [bright_yellow]→ parallel paths ON[/]" if parallel else "")
    )

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    _s("2", "Problem Decomposer  (lemmas / subgoals)", "#534AB7")
    sg_texts = decompose(model, tokenizer, problem, subject)
    if parallel:
        alt = decompose(model, tokenizer, problem, "Other")
        sg_texts = list(dict.fromkeys(sg_texts + alt))[:4]
    console.print(f"   {len(sg_texts)} subgoal(s) identified")

    # Embedding store retrieval (dashed arrow in diagram)
    similar = _store.retrieve(problem, top_k=3)
    if similar:
        console.print(f"   [bright_green]Embedding store:[/] retrieved {len(similar)} similar problems")

    # ── Stages 3–4 per subgoal ────────────────────────────────────────────────
    subgoals: list[SubGoal] = []
    for i, sg_text in enumerate(sg_texts):
        sg = SubGoal(id=i+1, description=sg_text)

        _s(f"3a", f"Prompt Builder  [dim](subgoal {i+1}/{len(sg_texts)})[/]", "#534AB7")
        sg.strategy = build_prompt(sg_text, subject, similar)

        _s(f"3b", "LLM Solver A  [dim](frozen)[/]", "#888780")
        sg.solution_a = llm_solve(model, tokenizer, sg.strategy, temperature=0.0)

        if parallel:
            _s(f"3b", "LLM Solver B  [dim](frozen — parallel path)[/]", "#888780")
            sg.solution_b = llm_solve(model, tokenizer, sg.strategy, temperature=0.3)
        else:
            sg.solution_b = sg.solution_a

        _s(f"4a", "Step Scorer A + B", "#BA7517")
        sg.step_scores_a = score_steps(sg.solution_a)
        sg.step_scores_b = score_steps(sg.solution_b)

        _s(f"4b", "Process Reward Model (PRM)  [dim](scores each reasoning step)[/]", "#D85A30")
        sg.best_solution, sg.prm_score = prm_select(
            sg.solution_a, sg.solution_b, sg.step_scores_a, sg.step_scores_b
        )
        console.print(
            f"   PRM=[bright_magenta]{sg.prm_score:.2f}[/]  "
            f"steps_A={len(sg.step_scores_a)}  steps_B={len(sg.step_scores_b)}"
        )
        subgoals.append(sg)

    # ── Stage 5 — Answer Verifier ─────────────────────────────────────────────
    _s("5", "Answer Verifier  [dim](final + step-level reward signal)[/]", "#D85A30")
    combined = "\n\n".join(f"Subgoal {sg.id}:\n{sg.best_solution}" for sg in subgoals)
    ok, v_score = verify(model, tokenizer, problem, combined)

    # Red dashed feedback loop: re-prompt on fail
    while not ok and reprompts < max_reprompts:
        reprompts += 1
        console.print(
            f"   [bright_red]✗ failed (score={v_score:.2f}) → re-prompting [{reprompts}/{max_reprompts}][/]"
        )
        for sg in subgoals:
            fix = (
                f"Fix this incorrect solution.\nProblem: {sg.description}\n"
                f"Wrong attempt: {sg.best_solution[:400]}\nCorrected solution:"
            )
            sg.best_solution = _gen(model, tokenizer, fix, max_new_tokens=1024)
            sg.step_scores_a = score_steps(sg.best_solution)
        combined = "\n\n".join(f"Subgoal {sg.id}:\n{sg.best_solution}" for sg in subgoals)
        ok, v_score = verify(model, tokenizer, problem, combined)

    console.print(
        f"   {'[bright_green]✅ VERIFIED[/]' if ok else '[bright_red]⚠ UNVERIFIED[/]'}  "
        f"score={v_score:.2f}  reprompts={reprompts}"
    )

    # ── Stage 6 — MRVM online update (green loop → embedding store) ───────────
    _s("6", "MRVM Online Update → Embedding Store", "#1D9E75")
    stored = mrvm_online_update(problem, combined, subject, v_score)
    console.print(
        f"   {'[bright_green]stored[/]' if stored else '[dim]skipped (low quality)[/]'}  "
        f"store size={len(_store)}"
    )

    result = SolveResult(
        problem=problem, subject=subject,
        classifier_confidence=conf, parallel_paths_used=parallel,
        subgoals=subgoals, final_answer=combined,
        verified=ok, verifier_score=v_score,
        reprompt_count=reprompts, elapsed_sec=time.time()-t0,
    )
    if verbose:
        _print_result(result)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_batch(model, tokenizer, examples: list[dict],
                   confidence_threshold: float = 0.60, verbose: bool = False) -> dict:
    correct, results = 0, []
    for ex in examples:
        res = solve(model, tokenizer, ex["problem"],
                    confidence_threshold=confidence_threshold, verbose=verbose)
        nums = re.findall(r"-?\d+(?:[./]\d+)?", res.final_answer.replace(",", ""))
        pred = nums[-1] if nums else ""
        ok = pred.strip() == str(ex.get("answer","")).strip()
        if ok: correct += 1
        results.append({"result": res, "correct": ok})
    acc = correct / len(examples) if examples else 0.0
    _eval_table(results, acc)
    return {"accuracy": acc, "results": results}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _gen(model, tokenizer, prompt, max_new_tokens=256, temperature=0.0):
    dev = next(model.parameters()).device
    inp = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(dev)
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=max_new_tokens,
            do_sample=temperature>0, temperature=temperature if temperature>0 else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _s(num, name, color="#534AB7"):
    console.print(f"\n[bold {color}]▶ Stage {num}[/] [bold]{name}[/]")


def _print_result(r: SolveResult):
    tree = Tree(
        f"[bold bright_green]🏆 Solution[/]  "
        f"[dim]{r.elapsed_sec:.1f}s · {r.subject} · "
        f"parallel={'yes' if r.parallel_paths_used else 'no'} · reprompts={r.reprompt_count}[/]"
    )
    for sg in r.subgoals:
        b = tree.add(f"[cyan]Subgoal {sg.id}[/]  [dim]PRM={sg.prm_score:.2f}  steps={len(sg.step_scores_a)}[/]")
        b.add(f"[dim]{sg.best_solution[:150]}…[/]")
    tree.add(
        f"[bold]Verifier:[/] {'[bright_green]✅ VALID[/]' if r.verified else '[bright_red]❌ INVALID[/]'}  "
        f"score={r.verifier_score:.2f}"
    )
    console.print(tree)


def _eval_table(results, accuracy):
    t = Table(title="📊 Evaluation", box=box.ROUNDED, border_style="bright_blue")
    t.add_column("#", width=4, style="dim")
    t.add_column("Subject")
    t.add_column("‖", justify="center", header="Parallel")
    t.add_column("PRM", justify="right")
    t.add_column("✓", justify="center", header="Verified")
    t.add_column("Ans", justify="center")
    t.add_column("Time", justify="right")
    for i, r in enumerate(results[:25], 1):
        res = r["result"]
        avg = float(np.mean([sg.prm_score for sg in res.subgoals])) if res.subgoals else 0.0
        t.add_row(
            str(i), res.subject,
            "⚡" if res.parallel_paths_used else "—",
            f"{avg:.2f}",
            "✅" if res.verified else "❌",
            "[bright_green]✓[/]" if r["correct"] else "[bright_red]✗[/]",
            f"{res.elapsed_sec:.1f}s",
        )
    console.print(t)
    c = "bright_green" if accuracy>=0.5 else "bright_yellow" if accuracy>=0.25 else "bright_red"
    console.print(f"\n[bold {c}]Accuracy: {accuracy:.1%}[/]  ({sum(r['correct'] for r in results)}/{len(results)})")
