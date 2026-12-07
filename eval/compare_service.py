"""Replay saved candidates without model calls. Metrics use annotated chunk identities."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from ranking import prioritize


def key(m):
    return m["source"], m["chunk_index"]


def compare():
    data = (D / "questions.jsonl").read_bytes()
    questions = {q["question_id"]: q for q in map(json.loads, data.decode("utf-8-sig").splitlines())}
    saved = json.loads((D / "ranks.json").read_text(encoding="utf8"))
    for version in ("v2", "v3.4"):
        path = D / "results" / version / "ragas_samples.jsonl"
        if path.exists():
            print(version, "local evaluation")
            rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        else:
            print(version, "published ranks")
            from data_preparation import prepare_documents
            source = D.parent / "query-params.md"
            docs = prepare_documents(source.read_text(encoding="utf8"), source.name)
            chunks = {d.metadata["chunk_index"]: dict(metadata=d.metadata, text=d.page_content) for d in docs}
            rows = [dict(question_id=r["question_id"], questions_sha256=saved["questions_sha256"],
                         original_top5=[chunks[i] for i in r["original"]],
                         ranked_top5=[chunks[i] for i in r["ranked"]]) for r in saved[version]]
        if sorted(r["question_id"] for r in rows) != sorted(questions):
            raise ValueError("题号不匹配")
        for mode in ("original", "ranked", "service"):
            if version == "v2" and mode == "service":
                continue
            for k in (1, 2, 3, 5):
                recall, rr, full = [], [], []
                for r in rows:
                    q = questions[r["question_id"]]
                    if r["questions_sha256"] != hashlib.sha256(data).hexdigest():
                        raise ValueError("题集变化")
                    gold = set(map(key, q["gold_chunks"]))
                    docs = (prioritize(q["question"], r["ranked_top5"]) if mode == "service"
                            else r[mode + "_top5"])
                    hits = [key(d["metadata"]) for d in docs[:k]]
                    recall.append(len(gold.intersection(hits)) / len(gold))
                    full.append(gold.issubset(hits))
                    rr.append(next((1/i for i, h in enumerate(hits, 1) if h in gold), 0))
                    if mode == "service" and k == 3:
                        if not full[-1] or (r["question_id"] == "Q007" and rr[-1] != 1):
                            raise AssertionError(r["question_id"])
                print(version, mode, k, f"recall={mean(recall):.4f} MRR={mean(rr):.4f}",
                      f"full={sum(full)}/{len(rows)}")


if __name__ == "__main__":
    compare()
