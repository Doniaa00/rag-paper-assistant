# RAG Paper Assistant

Ask a question about fraud detection, anomaly detection or class imbalance, and get an answer drawn from 51 research papers, with citations. When the papers do not contain the answer, the assistant says so.

Everything runs locally on a laptop with a 6 GB GPU. No paid API is used.

**Status:** in progress. The pipeline works end to end from the command line and has been evaluated. There is no user interface yet.

## Results

Measured on 30 hand-written questions: 24 that the papers can answer and 6 that they cannot.

| Is the right paper in the top 5? | All 24 | Factual (15) | Comparative (9) |
|---|---|---|---|
| Keyword search (BM25) | 83% | 93% | 67% |
| Dense search (BGE-M3) | 92% | 100% | 78% |
| Both, fused | 79% | 93% | 56% |
| **Fused, then reranked** | **96%** | 93% | **100%** |

Fusing the two searches makes the top 5 worse on its own. It still puts the right paper in the top 10 for all 24 questions, and the reranker then moves it up. Comparative questions gain the most.

| Answer quality | Result |
|---|---|
| Refuses questions the papers cannot answer | 6 of 6 |
| Cites only papers that were retrieved, before the citation guard | 21 of 24 |
| Fully faithful to the evidence | 19 of 24 |
| Fully answers the question | 12 of 24 |

| Speed and memory (RTX 3050 6 GB laptop) | Average over 30 questions |
|---|---|
| Full response | 8.2 s |
| Time to first token | 1.1 s |
| Generation speed | 55 tokens per second |
| Peak GPU memory | 3.4 GB |

Faithfulness and relevance were rated by the same 3B model that writes the answers, so read them as indicative. I also reviewed 9 answers by hand without seeing the ratings, which revealed the blind spots listed under [Known limits](#known-limits).

## How it works

```mermaid
flowchart LR
  Q[Question] --> D["Dense search<br/>BGE-M3 + Qdrant, top 20"]
  Q --> S["Keyword search<br/>BM25, top 20"]
  D --> F["Rank fusion<br/>top 10"]
  S --> F
  F --> R["Cross-encoder reranker<br/>top 5"]
  R --> G["Qwen2.5 3B<br/>via Ollama"]
  G --> C["Citation guard"]
  C --> A[Cited answer]
```

1. **Corpus.** 292 candidate papers from arXiv, narrowed to 51: 21 on fraud detection, 16 on anomaly detection and 14 on class imbalance.
2. **Parsing.** GROBID turns each PDF into structured sections.
3. **Chunking.** 1,834 chunks of up to about 450 tokens. A chunk never crosses a section boundary, so every citation can name its section.
4. **Retrieval.** Dense and keyword search run separately, and their rankings are combined with Reciprocal Rank Fusion (k = 60).
5. **Reranking.** `bge-reranker-v2-m3` rescores the ten fused candidates and keeps five.
6. **Generation.** `qwen2.5:3b-instruct` answers using only those five chunks.
7. **Citation guard.** Every citation is checked against the retrieved chunks before the answer is returned.

## Design choices

**Why keep keyword search when dense search scores higher?** One evaluation question is worded so differently from its source that dense search misses the paper completely, while BM25 ranks it 4th. With reranking, dense search alone ties the hybrid on hit rate (96%), so this is a choice for robustness on a small test set, not a proven gain.

**Why these fusion settings?** I compared the default with other values of k, weighted fusion, dense-only retrieval and different pool sizes. None did better after reranking. Weighted fusion looked better before reranking and was worse after it, so I judge changes on the final output only.

**Why a citation guard?** Three of the 24 answers cited a paper that was not in the evidence. The most misleading case had the right section title attached to the wrong paper. The guard corrects the paper when the section title matches the evidence, and otherwise replaces the citation with `[source could not be verified]`. Checked against the 24 stored answers, it acted on exactly those three and left the other 21 unchanged.

**Why run the embedding model on the CPU?** It leaves GPU memory for the reranker and the language model.

The full reasoning, including what went wrong, is in [docs/experiment_notes.md](docs/experiment_notes.md).

## Run it

You need Python, Docker, [Ollama](https://ollama.com) and an NVIDIA GPU: the reranker requires CUDA. The chunks, embeddings and keyword index are already in the repository, so you do not need to download or parse any papers.

```bash
git clone https://github.com/Doniaa00/rag-paper-assistant.git
cd rag-paper-assistant
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS or Linux

pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install FlagEmbedding qdrant-client rank-bm25 numpy requests

docker run -d -p 6333:6333 qdrant/qdrant
python ingestion/build_qdrant_index.py     # loads the stored embeddings into Qdrant

ollama pull qwen2.5:3b-instruct
python generation/run_end_to_end.py        # prints the evidence and a cited answer
```

To ask your own question, change `query` in `main()` in `generation/run_end_to_end.py`.

The first run downloads the two BGE models. If a download stays at 0 bytes, set `HF_HUB_DISABLE_XET=1` and try again. Other setup notes are in [docs/environment_notes.md](docs/environment_notes.md).

To repeat the evaluation:

```bash
python evaluation/run_retrieval_eval.py              # retrieval table
python evaluation/run_generation_eval.py             # answer quality
pip install psutil
python evaluation/systems_metrics.py                 # speed and memory
python retrieval/experiment2_fusion_sweep.py         # fusion comparison
```

These scripts overwrite the matching files in `data/evaluation/`. Commit or copy the originals first.

Retrieval scores should repeat exactly. Answer-quality scores will vary a little, because the language model does not write the same text every time. The citation score should also come out higher than 21 of 24: that figure was measured before the citation guard existed, and the guard now runs on every answer.

## Repository structure

```text
ingestion/     Paper search, PDF download, GROBID parsing, chunking, embeddings, indexes
retrieval/     Dense and keyword search, rank fusion, reranking, fusion experiment
generation/    Model interface, Ollama backend, prompt, citation guard
evaluation/    Retrieval metrics, answer judge, speed and memory, guard check
data/          Paper list, parsed papers, chunks, embeddings, evaluation results
docs/          Experiment notes, known limitations, environment notes
```

## Known limits

- **Small evaluation set.** With 24 answerable questions, one question moves a score by about 4 points.
- **One correct paper per question.** Some questions are answered by more than one paper, so a few recorded misses are arguably correct.
- **Citations are checked by paper, not by claim.** The guard confirms that a cited paper was retrieved, not that it supports that exact sentence.
- **The judge can miss contradictions** inside an answer. The hand review found one.
- **Citation format is unreliable.** Only 3 of 24 answers followed the requested format exactly. Three rounds of prompt changes did not fix it, which suggests a limit of the 3B model.
- **Two answerable questions were declined.** In both, the right paper was retrieved but not the section that held the answer.

More detail in [docs/known_limitations.md](docs/known_limitations.md).

## Author

**Donia Mabrouk**: [Portfolio](https://doniaa00.github.io/donia-portfolio/), [LinkedIn](https://www.linkedin.com/in/donia-mabrouk-19030932a), [GitHub](https://github.com/Doniaa00)
