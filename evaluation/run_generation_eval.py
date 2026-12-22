"""
Step 9c: full-scale generation-quality evaluation.

Runs the full pipeline (dense -> sparse -> RRF fuse -> rerank -> generate)
across every question in data/evaluation/eval_set.csv, then applies the
appropriate checks per question_type:
  - factual/comparative (24 questions): judge_faithfulness, judge_relevancy,
    check_citation_format, check_citation_accuracy
  - negative (6 questions): check_refusal

Per the Step 9c pilot findings (docs/experiment_notes.md), all three
non-refusal checks are run on every question -- format validity and
citation accuracy are independent failure modes neither the faithfulness
judge nor each other can catch.

Writes full per-question detail to
data/evaluation/generation_eval_results.csv and prints an aggregate summary.
"""

import csv
import io
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "retrieval"))

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from rrf_fusion import dense_search, sparse_search, rrf_fuse  # noqa: E402
from rerank import rerank  # noqa: E402
from generation.local_ollama import OllamaBackend  # noqa: E402
from evaluation.generation_judge import (  # noqa: E402
    judge_faithfulness, judge_relevancy, check_refusal,
    check_citation_format, check_citation_accuracy,
)

DATA_DIR = PROJECT_ROOT / "data"
EVAL_SET_CSV = DATA_DIR / "evaluation" / "eval_set.csv"
CHUNKS_JSONL = DATA_DIR / "chunks" / "section_aware_chunks.jsonl"
RESULTS_CSV = DATA_DIR / "evaluation" / "generation_eval_results.csv"

DENSE_TOP_K = 20
SPARSE_TOP_K = 20
RRF_K = 60
FUSED_TOP_N = 10
RERANK_TOP_N = 5

FIELDNAMES = [
    "question_id", "question", "pillar", "question_type",
    "source_paper_id", "source_section",
    "evidence_paper_ids", "answer",
    "faithfulness_rating", "faithfulness_reasoning",
    "relevancy_rating", "relevancy_reasoning",
    "citation_format_valid", "citation_format_issues",
    "citation_accuracy_accurate", "citation_hallucinated",
    "refused",
]


def load_questions():
    with open(EVAL_SET_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_chunks_by_id():
    with open(CHUNKS_JSONL, encoding="utf-8") as f:
        return {json.loads(line)["chunk_id"]: json.loads(line) for line in f}


def retrieve_top5(query: str, chunks_by_id: dict):
    dense_ids = dense_search(query, top_k=DENSE_TOP_K)
    sparse_ids = sparse_search(query, top_k=SPARSE_TOP_K)
    fused_pairs = rrf_fuse(dense_ids, sparse_ids, k=RRF_K)[:FUSED_TOP_N]
    fused_ids = [cid for cid, _score in fused_pairs]
    candidate_chunks = [chunks_by_id[cid] for cid in fused_ids]
    reranked_pairs = rerank(query, candidate_chunks, top_n=RERANK_TOP_N)
    return [chunk for chunk, _score in reranked_pairs]


def main():
    questions = load_questions()
    chunks_by_id = load_chunks_by_id()
    backend = OllamaBackend()

    rows = []
    for i, q in enumerate(questions, start=1):
        qid = q["question_id"]
        query = q["question"]
        qtype = q["question_type"].strip()

        print(f"[{i}/{len(questions)}] {qid} ({qtype}): {query[:60]}...", file=sys.stderr)

        evidence_chunks = retrieve_top5(query, chunks_by_id)
        answer = backend.generate(query, evidence_chunks)
        evidence_paper_ids = [c["paper_id"] for c in evidence_chunks]

        row = {
            "question_id": qid,
            "question": query,
            "pillar": q["pillar"],
            "question_type": qtype,
            "source_paper_id": q["source_paper_id"],
            "source_section": q["source_section"],
            "evidence_paper_ids": ";".join(evidence_paper_ids),
            "answer": answer,
            "faithfulness_rating": "", "faithfulness_reasoning": "",
            "relevancy_rating": "", "relevancy_reasoning": "",
            "citation_format_valid": "", "citation_format_issues": "",
            "citation_accuracy_accurate": "", "citation_hallucinated": "",
            "refused": "",
        }

        if qtype == "negative":
            row["refused"] = check_refusal(answer)
        else:
            f_result = judge_faithfulness(query, answer, evidence_chunks, judge_backend=backend)
            r_result = judge_relevancy(query, answer, judge_backend=backend)
            fmt_result = check_citation_format(answer)
            acc_result = check_citation_accuracy(answer, evidence_chunks)

            row["faithfulness_rating"] = f_result["rating"]
            row["faithfulness_reasoning"] = f_result["reasoning"]
            row["relevancy_rating"] = r_result["rating"]
            row["relevancy_reasoning"] = r_result["reasoning"]
            row["citation_format_valid"] = fmt_result["valid"]
            row["citation_format_issues"] = " | ".join(fmt_result["issues"])
            row["citation_accuracy_accurate"] = acc_result["accurate"]
            row["citation_hallucinated"] = " | ".join(
                f"{c['citation_text']} -> {c['resolved_paper_id']}" for c in acc_result["hallucinated_citations"]
            )

        rows.append(row)

    write_results_csv(rows)
    print_summary(rows)


def write_results_csv(rows: list):
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(rows: list):
    non_neg = [r for r in rows if r["question_type"] != "negative"]
    neg = [r for r in rows if r["question_type"] == "negative"]
    n = len(non_neg)

    print("\n" + "=" * 90)
    print("GENERATION EVALUATION -- AGGREGATE SUMMARY")
    print("=" * 90)

    print(f"\nNon-negative questions scored: {n}")
    print("\nFaithfulness distribution:")
    for rating in ["fully_faithful", "faithful_but_imprecise", "unfaithful", "PARSE_ERROR"]:
        count = sum(1 for r in non_neg if r["faithfulness_rating"] == rating)
        if count:
            print(f"  {rating}: {count} ({count/n:.1%})")

    print("\nRelevancy distribution:")
    for rating in ["yes", "partial", "no", "PARSE_ERROR"]:
        count = sum(1 for r in non_neg if r["relevancy_rating"] == rating)
        if count:
            print(f"  {rating}: {count} ({count/n:.1%})")

    format_valid = sum(1 for r in non_neg if r["citation_format_valid"] is True or r["citation_format_valid"] == "True")
    print(f"\nCitation format pass rate: {format_valid}/{n} ({format_valid/n:.1%})")

    accuracy_valid = sum(1 for r in non_neg if r["citation_accuracy_accurate"] is True or r["citation_accuracy_accurate"] == "True")
    print(f"Citation accuracy pass rate: {accuracy_valid}/{n} ({accuracy_valid/n:.1%})")

    hallucinated = [r for r in non_neg if r["citation_hallucinated"]]
    if hallucinated:
        print(f"\nFLAG -- {len(hallucinated)} question(s) with hallucinated citations:")
        for r in hallucinated:
            print(f"  {r['question_id']}: {r['citation_hallucinated']}")

    unfaithful = [r for r in non_neg if r["faithfulness_rating"] == "unfaithful"]
    if unfaithful:
        print(f"\nFLAG -- {len(unfaithful)} question(s) rated unfaithful:")
        for r in unfaithful:
            print(f"  {r['question_id']}: {r['faithfulness_reasoning'][:150]}")

    print(f"\nNegative questions scored: {len(neg)}")
    refused_count = sum(1 for r in neg if r["refused"] is True or r["refused"] == "True")
    print(f"Correctly refused: {refused_count}/{len(neg)} ({refused_count/len(neg):.1%})")
    not_refused = [r for r in neg if not (r["refused"] is True or r["refused"] == "True")]
    if not_refused:
        print(f"\nFLAG -- {len(not_refused)} negative question(s) NOT refused (possible fabrication):")
        for r in not_refused:
            print(f"  {r['question_id']}: {r['answer'][:200]}")

    print(f"\nFull per-question detail written to: {RESULTS_CSV}")
    print("=" * 90)


if __name__ == "__main__":
    main()
