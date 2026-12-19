"""Reproducible Hit@4, citation, and refusal evaluator for study-rag-api."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.rag import TOP_K, answer_question, get_collection_stats, retrieve

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = BASE_DIR / "data" / "eval_questions.json"
DEFAULT_OUTPUT = BASE_DIR / "eval_results.json"


def _load_eval_set(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    answerable = raw.get("answerable", [])
    unanswerable = raw.get("unanswerable", [])
    if not answerable:
        raise ValueError("`answerable` in eval_questions.json cannot be empty.")
    for item in answerable:
        if not item.get("question") or not item.get("expected_pages"):
            raise ValueError(f"Each item needs question & expected_pages: {item}")
    return answerable, unanswerable


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval Hit@K and grounding.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--with-llm", action="store_true", help="Also check citations and refusals with Gemini.")
    parser.add_argument("--sleep", type=float, default=13.0, help="Seconds to pause between Gemini calls.")
    args = parser.parse_args()

    answerable, unanswerable = _load_eval_set(args.questions)
    stats = get_collection_stats()

    hits = 0
    cited = 0
    answerable_results: list[dict[str, Any]] = []

    print(f"Evaluating {len(answerable)} answerable question(s) (Hit@{args.top_k}, with_llm={args.with_llm})...")
    for idx, item in enumerate(answerable, start=1):
        qid = item.get("id", f"q{idx}")
        question = item["question"].strip()
        expected_pages = [int(p) for p in item["expected_pages"]]

        if args.with_llm:
            resp = answer_question(question, top_k=args.top_k)
            sources = resp["sources"]
            has_citation = bool(resp["cited_pages"])
            if has_citation:
                cited += 1
            time.sleep(max(0.0, args.sleep))
        else:
            sources = retrieve(question, top_k=args.top_k)
            resp = None
            has_citation = None

        retrieved_pages = [int(src["page"]) for src in sources]
        hit = any(p in retrieved_pages for p in expected_pages)
        if hit:
            hits += 1

        top_sim = sources[0]["similarity"] if sources else 0.0
        extra = f" | cited={resp['cited_pages']} | refused={resp['refused']}" if resp else ""
        print(
            f"  [{'HIT ' if hit else 'MISS'}] {qid}: expected={expected_pages} "
            f"retrieved={retrieved_pages} top_sim={top_sim:.4f}{extra}"
        )

        record: dict[str, Any] = {
            "id": qid,
            "question": question,
            "expected_pages": expected_pages,
            "retrieved_pages": retrieved_pages,
            "top_similarity": top_sim,
            "hit_at_k": hit,
        }
        if resp is not None:
            record.update(
                {
                    "answer": resp["answer"],
                    "cited_pages": resp["cited_pages"],
                    "has_citation": has_citation,
                    "refused": resp["refused"],
                }
            )
        answerable_results.append(record)

    refusals = 0
    unanswerable_results: list[dict[str, Any]] = []
    if args.with_llm and unanswerable:
        print(f"\nEvaluating {len(unanswerable)} unanswerable question(s)...")
        for idx, item in enumerate(unanswerable, start=1):
            qid = item.get("id", f"u{idx}")
            question = item["question"].strip()
            resp = answer_question(question, top_k=args.top_k)
            if resp["refused"]:
                refusals += 1
            print(f"  [{'REFUSED' if resp['refused'] else 'LEAKED '}] {qid}: {resp['answer'][:110]}")
            unanswerable_results.append(
                {
                    "id": qid,
                    "question": question,
                    "refused": resp["refused"],
                    "answer": resp["answer"],
                    "retrieved_pages": [int(s["page"]) for s in resp["sources"]],
                }
            )
            time.sleep(max(0.0, args.sleep))

    n_ans = len(answerable)
    n_unans = len(unanswerable)
    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": stats["model"],
        "collection": stats["collection"],
        "pages_indexed": stats["pages_indexed"],
        "chunks_indexed": stats["chunks_indexed"],
        "top_k": args.top_k,
        "with_llm": args.with_llm,
        "answerable_count": n_ans,
        "hits_at_k": hits,
        "hit_at_k_pct": round((hits / n_ans) * 100.0, 1),
        "cited_answerable_count": cited if args.with_llm else None,
        "citation_rate_pct": round((cited / n_ans) * 100.0, 1) if args.with_llm else None,
        "unanswerable_count": n_unans,
        "unanswerable_refusal_count": refusals if args.with_llm else None,
        "unanswerable_refusal_pct": (
            round((refusals / n_unans) * 100.0, 1) if args.with_llm and n_unans else None
        ),
        "answerable_results": answerable_results,
        "unanswerable_results": unanswerable_results,
    }

    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.output}")
    print(f"Pages: {report['pages_indexed']} | Chunks: {report['chunks_indexed']}")
    print(f"Hit@{args.top_k}: {hits}/{n_ans} ({report['hit_at_k_pct']:.1f}%)")
    if args.with_llm:
        print(f"Cited answers: {cited}/{n_ans} ({report['citation_rate_pct']:.1f}%)")
        print(f"Unanswerable refused: {refusals}/{n_unans} ({report['unanswerable_refusal_pct']:.1f}%)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
