"""
RAG Evaluation: RAGAS metrics + custom metrics for pipeline quality assessment.
Measures: Faithfulness, Answer Relevancy, Context Precision, Context Recall.
"""

import json
import time
from typing import List, Optional, Dict
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from src.config import EVAL_DIR


# =============================================================
# Evaluation Dataset
# =============================================================
@dataclass
class EvalSample:
    """Single evaluation sample."""
    question: str
    ground_truth: str  # expected answer
    contexts: List[str] = field(default_factory=list)  # retrieved contexts
    answer: str = ""  # generated answer
    metadata: dict = field(default_factory=dict)


def load_eval_dataset(path: str) -> List[EvalSample]:
    """Load evaluation dataset from JSON.

    Expected format:
    [
        {
            "question": "What is X?",
            "ground_truth": "X is ...",
            "metadata": {}  (optional)
        }
    ]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = []
    for item in data:
        samples.append(EvalSample(
            question=item["question"],
            ground_truth=item["ground_truth"],
            metadata=item.get("metadata", {}),
        ))
    print(f"  ✓ Loaded {len(samples)} evaluation samples from {path}")
    return samples


def save_eval_dataset(samples: List[EvalSample], path: str):
    """Save evaluation dataset to JSON."""
    data = []
    for s in samples:
        data.append({
            "question": s.question,
            "ground_truth": s.ground_truth,
            "answer": s.answer,
            "contexts": s.contexts,
            "metadata": s.metadata,
        })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Saved {len(samples)} samples to {path}")


# =============================================================
# Custom Metrics (No External Dependencies)
# =============================================================
def exact_match(prediction: str, ground_truth: str) -> float:
    """Exact string match (case-insensitive)."""
    return 1.0 if prediction.strip().lower() == ground_truth.strip().lower() else 0.0


def f1_score_text(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score between prediction and ground truth."""
    pred_tokens = set(prediction.lower().split())
    truth_tokens = set(ground_truth.lower().split())

    if not pred_tokens or not truth_tokens:
        return 0.0

    common = pred_tokens & truth_tokens
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return 2 * (precision * recall) / (precision + recall)


def context_hit_rate(
    retrieved_docs: List[Document],
    ground_truth: str,
    threshold: float = 0.3,
) -> float:
    """Fraction of retrieved docs whose content overlaps with the ground truth."""
    if not retrieved_docs:
        return 0.0
    hits = 0
    truth_tokens = set(ground_truth.lower().split())
    for doc in retrieved_docs:
        doc_tokens = set(doc.page_content.lower().split())
        overlap = len(truth_tokens & doc_tokens) / max(len(truth_tokens), 1)
        if overlap >= threshold:
            hits += 1
    return hits / len(retrieved_docs)


def answer_in_context(answer: str, contexts: List[str]) -> float:
    """Check if answer tokens are grounded in the context (faithfulness proxy)."""
    if not answer or not contexts:
        return 0.0
    answer_tokens = set(answer.lower().split())
    context_tokens = set()
    for ctx in contexts:
        context_tokens.update(ctx.lower().split())

    # Remove common stop words
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on",
                  "at", "to", "for", "of", "and", "or", "but", "not", "it",
                  "this", "that", "with", "from", "by", "as"}
    answer_tokens -= stop_words
    if not answer_tokens:
        return 1.0

    grounded = answer_tokens & context_tokens
    return len(grounded) / len(answer_tokens)


# =============================================================
# RAGAS Evaluation (Optional — requires ragas package)
# =============================================================
def evaluate_with_ragas(
    samples: List[EvalSample],
    metrics: Optional[List[str]] = None,
) -> Dict:
    """
    Run RAGAS evaluation on the samples.

    Requires: pip install ragas

    Args:
        samples: List of EvalSample with question, answer, contexts, ground_truth.
        metrics: List of RAGAS metrics to compute. Default: all core metrics.

    Returns:
        Dictionary of metric scores.
    """
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset
    except ImportError:
        print("  ⚠ RAGAS not installed. Run: pip install ragas datasets")
        print("    Falling back to custom metrics.")
        return evaluate_custom(samples)

    # Build HuggingFace dataset
    data = {
        "question": [s.question for s in samples],
        "answer": [s.answer for s in samples],
        "contexts": [s.contexts for s in samples],
        "ground_truth": [s.ground_truth for s in samples],
    }
    dataset = Dataset.from_dict(data)

    # Select metrics
    all_metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    print(f"\n  Running RAGAS evaluation on {len(samples)} samples...")
    result = ragas_evaluate(dataset=dataset, metrics=all_metrics)

    return dict(result)


def evaluate_custom(samples: List[EvalSample]) -> Dict:
    """Evaluate using custom metrics (no external dependencies)."""
    results = {
        "exact_match": [],
        "f1_score": [],
        "faithfulness_proxy": [],
        "context_hit_rate": [],
    }

    for s in samples:
        results["exact_match"].append(exact_match(s.answer, s.ground_truth))
        results["f1_score"].append(f1_score_text(s.answer, s.ground_truth))
        results["faithfulness_proxy"].append(answer_in_context(s.answer, s.contexts))

    # Compute averages
    avg_results = {}
    for metric, values in results.items():
        avg_results[metric] = round(sum(values) / max(len(values), 1), 4)
    avg_results["num_samples"] = len(samples)

    return avg_results


# =============================================================
# Full Evaluation Pipeline
# =============================================================
def run_evaluation(
    rag_chain,  # RAGChain instance
    eval_path: str,
    use_ragas: bool = True,
    save_results: bool = True,
) -> Dict:
    """
    Run end-to-end evaluation:
    1. Load eval dataset
    2. Generate answers for each question
    3. Compute metrics
    4. Save results

    Args:
        rag_chain: Initialized RAGChain instance.
        eval_path: Path to evaluation dataset JSON.
        use_ragas: Whether to use RAGAS metrics.
        save_results: Whether to save results to file.

    Returns:
        Evaluation results dictionary.
    """
    print("\n" + "=" * 60)
    print("  RAG Evaluation Pipeline")
    print("=" * 60)

    # Load dataset
    samples = load_eval_dataset(eval_path)

    # Generate answers
    print(f"\n  Generating answers for {len(samples)} questions...")
    t0 = time.time()
    for i, sample in enumerate(samples):
        response = rag_chain.query(sample.question, use_memory=False)
        sample.answer = response.answer
        sample.contexts = [doc.page_content for doc in response.source_documents]
        print(f"    [{i+1}/{len(samples)}] {sample.question[:50]}...")
    gen_time = time.time() - t0
    print(f"  ✓ Generated in {gen_time:.1f}s")

    # Compute metrics
    print("\n  Computing metrics...")
    if use_ragas:
        metrics = evaluate_with_ragas(samples)
    else:
        metrics = evaluate_custom(samples)

    metrics["generation_time_total"] = round(gen_time, 2)
    metrics["avg_time_per_question"] = round(gen_time / max(len(samples), 1), 2)

    # Display results
    print("\n┌─────────────────────────────┐")
    print("  │    Evaluation Results       │")
    print("  ├─────────────────────────────┤")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  │  {k:<22} {v:.4f} │")
        else:
            print(f"  │  {k:<22} {v!s:>5} │")
    print("  └─────────────────────────────┘")

    # Save
    if save_results:
        Path(EVAL_DIR).mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")

        results_path = str(Path(EVAL_DIR) / f"eval_results_{ts}.json")
        with open(results_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n  ✓ Results saved to {results_path}")

        samples_path = str(Path(EVAL_DIR) / f"eval_samples_{ts}.json")
        save_eval_dataset(samples, samples_path)

    return metrics


# =============================================================
# Create Sample Eval Dataset
# =============================================================
def create_sample_eval_dataset(output_path: str):
    """Create a template evaluation dataset for the user to fill in."""
    template = [
        {
            "question": "What is the main topic of the document?",
            "ground_truth": "The document discusses [topic].",
            "metadata": {"difficulty": "easy"},
        },
        {
            "question": "What are the key findings mentioned?",
            "ground_truth": "The key findings include [finding 1] and [finding 2].",
            "metadata": {"difficulty": "medium"},
        },
        {
            "question": "What methodology was used?",
            "ground_truth": "The methodology involves [method description].",
            "metadata": {"difficulty": "medium"},
        },
    ]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=2)
    print(f"  ✓ Template eval dataset saved to {output_path}")
    print("    Edit the file with your own questions & ground truth answers.")


if __name__ == "__main__":
    print("Evaluation module loaded.")
    print("To create a template eval dataset:")
    print("  create_sample_eval_dataset('eval/eval_dataset.json')")
