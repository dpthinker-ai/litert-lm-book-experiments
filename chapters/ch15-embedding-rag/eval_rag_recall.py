#!/usr/bin/env python3
"""Chapter 15: Corpus-free EmbeddingGemma 2 RAG recall evaluator & offline Table 15-5 verifier.

Usage:
  1) Offline recomputation of Table 15-5 from anonymized per-query records (no private corpus needed):
       python3 chapters/ch15-embedding-rag/eval_rag_recall.py \
         --recompute-from data/v0.20.0/mac-emb2-ch15-v0.20.0/rag_recall_anonymized.json

  2) Run on your own corpus JSON ({"docs": [{"title": ..., "content": ...}], "queries": [{"query": ..., "gold_idx": 0}]}):
       python3 chapters/ch15-embedding-rag/eval_rag_recall.py \
         --model /path/to/embeddinggemma-2-740m.litertlm --corpus /path/to/your_corpus.json --out /tmp/emb2-out.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def recompute_from_anonymized(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_key: dict[tuple[str, int], list[dict]] = {}
    for rec in data["records"]:
        by_key.setdefault((rec["mode"], int(rec["dim"])), []).append(rec)

    model = data.get("model", "(unspecified)")
    rev = data.get("model_revision", "")
    ver = data.get("litert_lm_version", "(unspecified)")
    rev_str = f" (rev {rev})" if rev else ""
    print(f"Model: {model}{rev_str}, LiteRT-LM {ver}")
    print(f"Dataset: {data['num_docs']} docs, {data['num_queries']} queries (anonymized)")
    default_templates = {
        "with_prefix": {"doc": "title: {title} | text: {content}", "query": "task: search result | query: {query}"},
        "no_prefix": {"doc": "{title}：{content}", "query": "{query}"},
    }
    templates = data.get("format_templates") or default_templates
    for mode in ["with_prefix", "no_prefix"]:
        tpl = templates.get(mode, default_templates[mode])
        print(f"\n[{mode}] doc={tpl['doc']!r} query={tpl['query']!r}")
        for dim in [768, 512, 256, 128]:
            recs = by_key[(mode, dim)]
            n = len(recs)
            r1 = sum(1 for r in recs if r["gold_rank"] == 1)
            r3 = sum(1 for r in recs if r["gold_rank"] <= 3)
            avg_margin = statistics.mean(r["margin"] for r in recs)
            print(f"  dim={dim:3d}: R@1={r1}/{n} ({r1/n*100:5.1f}%)  R@3={r3}/{n} ({r3/n*100:5.1f}%)  avg_margin={avg_margin:.4f}")
    return 0


def run_live(model_path: Path, corpus_path: Path, out_path: Path, cache_dir: Path, model_revision: str = "") -> int:
    import importlib.metadata
    import numpy as np
    import litert_lm
    from litert_lm import Backend, EmbeddingEngine, EmbeddingOptions

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = [(d["title"], d["content"]) for d in corpus["docs"]]
    queries = [(q["query"], int(q["gold_idx"])) for q in corpus["queries"]]

    litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    eng = EmbeddingEngine(str(model_path), backend=Backend.CPU(thread_count=8), cache_dir=str(cache_dir))

    records = []
    try:
        for mode in ["with_prefix", "no_prefix"]:
            for dim in [768, 512, 256, 128]:
                opts = EmbeddingOptions(normalize=True, output_size=dim)
                if mode == "with_prefix":
                    doc_texts = [f"title: {t} | text: {c}" for t, c in docs]
                    q_texts = [f"task: search result | query: {q}" for q, _ in queries]
                else:
                    doc_texts = [f"{t}：{c}" for t, c in docs]
                    q_texts = [q for q, _ in queries]
                doc_embs = np.array([eng.compute_embedding(x, options=opts).embedding for x in doc_texts], dtype=np.float32)
                q_embs = np.array([eng.compute_embedding(x, options=opts).embedding for x in q_texts], dtype=np.float32)
                sims = q_embs @ doc_embs.T
                for i, (_, gold) in enumerate(queries):
                    order = np.argsort(-sims[i])
                    rank = int(np.where(order == gold)[0][0]) + 1
                    pos = float(sims[i, gold])
                    neg_best = float(max(sims[i, j] for j in range(len(docs)) if j != gold))
                    records.append({
                        "mode": mode, "dim": dim, "query_id": f"q{i+1:02d}", "gold_doc_id": f"d{gold+1:02d}",
                        "gold_rank": rank, "top1_hit": rank == 1, "top3_hit": rank <= 3,
                        "margin": round(pos - neg_best, 6),
                    })
    finally:
        eng.close()

    try:
        lm_ver = importlib.metadata.version("litert-lm")
    except importlib.metadata.PackageNotFoundError:
        lm_ver = ""
    out = {
        "model": model_path.name,
        "model_revision": model_revision,
        "litert_lm_version": lm_ver,
        "backend": "CPU(thread_count=8)",
        "num_docs": len(docs),
        "num_queries": len(queries),
        "format_templates": {
            "with_prefix": {"doc": "title: {title} | text: {content}", "query": "task: search result | query: {query}"},
            "no_prefix": {"doc": "{title}：{content}", "query": "{query}"},
        },
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return recompute_from_anonymized(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recompute-from", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--out", type=Path, default=Path("/tmp/ch15-rag-recall.json"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/ch15-emb2-cache"))
    args = ap.parse_args()
    if args.recompute_from:
        return recompute_from_anonymized(args.recompute_from)
    if args.model and args.corpus:
        return run_live(args.model, args.corpus, args.out, args.cache_dir, args.model_revision)
    ap.error("Specify either --recompute-from or both --model and --corpus")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
