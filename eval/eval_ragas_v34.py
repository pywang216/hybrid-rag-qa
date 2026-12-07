"""评估 V3.4 或通过 --samples 指定的服务采集文件。"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean


EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results" / "v3.4"
RETRY_STATUSES = {"failed", "timeout", "nonfinite"}


def read_by_question(data, filename):
    rows = {}
    for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{filename} 第 {line_number} 行不是有效 JSON") from exc
        question_id = row.get("question_id") if isinstance(row, dict) else None
        if not isinstance(question_id, str) or not question_id or question_id in rows:
            raise ValueError(f"{filename} 第 {line_number} 行的题号缺失或重复")
        rows[question_id] = row
    return rows


def latest_sample_file():
    candidates = list(RESULTS_DIR.glob("ragas_samples*.jsonl"))
    if not candidates:
        raise ValueError(f"{RESULTS_DIR} 下没有采集文件。请先用 --model 和 --hybrid 运行 eval_collect.py")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def check_contexts(row):
    k = row["top_k"]
    groups = {"original_top5": 5, "ranked_top5": 5, "hits": k, "retrieved_contexts": k}
    for field, size in groups.items():
        items = row.get(field)
        if not isinstance(items, list) or len(items) != size:
            raise ValueError(f"{row['question_id']} 的 {field} 应包含 {size} 条记录")

    pairs = zip(row["hits"], row["ranked_top5"][:k], row["retrieved_contexts"])
    for hit, ranked, context in pairs:
        if (
            not isinstance(hit, dict)
            or not isinstance(ranked, dict)
            or not isinstance(hit.get("metadata"), dict)
            or hit["metadata"] != ranked.get("metadata")
            or not isinstance(ranked.get("text"), str)
            or not ranked["text"].strip()
            or not isinstance(context, str)
            or ranked["text"].strip() not in context
        ):
            raise ValueError(f"{row['question_id']} 的生成上下文与 最终排序 不一致")


def load_input(path):
    questions_file = EVAL_DIR / "questions.jsonl"
    questions_data = questions_file.read_bytes()
    questions = read_by_question(questions_data, questions_file.name)
    sample_data = path.read_bytes()
    samples = read_by_question(sample_data, path.name)
    if not questions or samples.keys() != questions.keys():
        missing = ", ".join(sorted(questions.keys() - samples.keys())) or "无"
        extra = ", ".join(sorted(samples.keys() - questions.keys())) or "无"
        raise ValueError(f"采集题号与题集不匹配。缺少 {missing}，多出 {extra}")

    digest = sha256(questions_data).hexdigest()
    for question_id, question in questions.items():
        row = samples[question_id]
        if row.get("questions_sha256") != digest or row.get("top_k") != (3 if row.get("pipeline") == "service" else 2):
            raise ValueError(f"{question_id} 的题集哈希或 TopK 与当前评估配置不匹配")
        if row.get("retrieval_mode") not in (None, "hybrid"):
            raise ValueError(f"{question_id} 未标记为 Hybrid 采集")
        if (row.get("user_input") != question["question"]
                or row.get("reference") != question["reference_answer"]):
            raise ValueError(f"{question_id} 的题目或参考答案与题集不匹配")
        status = row.get("status")
        if status not in ("ok", "retrieval_failed", "rerank_failed", "generation_failed", "pipeline_failed"):
            raise ValueError(f"{question_id} 缺少有效的采集状态")
        if status == "ok":
            response = row.get("response")
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"{question_id} 的回答为空")
            check_contexts(row)

    return list(samples.values()), digest, sha256(sample_data).hexdigest()


def score(metric, name, row):
    inputs = {
        "user_input": row["user_input"],
        "retrieved_contexts": row["retrieved_contexts"],
    }
    key = "response" if name == "Faithfulness" else "reference"
    inputs[key] = row[key]
    try:
        value = float(metric.score(**inputs).value)
    except Exception as exc:
        details = str(exc).lower()
        error_types = []
        blocked = False
        seen = set()
        while exc is not None and id(exc) not in seen:
            seen.add(id(exc))
            error_types.append(type(exc).__name__)
            blocked |= getattr(exc, "code", None) == "Arrearage"
            exc = exc.__cause__ or exc.__context__
        if blocked:
            return {"status": "failed", "value": None, "errors": error_types, "code": "Arrearage"}
        timeout = "timeout" in details or "timed out" in details or any(
            "timeout" in name.lower() for name in error_types
        )
        return {"status": "timeout" if timeout else "failed", "value": None, "errors": error_types}

    if not math.isfinite(value) or not 0 <= value <= 1:
        return {"status": "nonfinite", "value": None}
    return {"status": "ok", "value": value}


def save_reports(folder, run, rows, metric_names):
    summary = {}
    for name in metric_names:
        scores = [row["scores"][name] for row in rows]
        valid = [item["value"] for item in scores if item["status"] == "ok"]
        summary[name] = {
            "macro": mean(valid) if valid else None,
            "valid": len(valid),
            "counts": dict(Counter(item["status"] for item in scores)),
        }

    run["updated"] = datetime.now(timezone.utc).isoformat()
    reports = {
        "ragas_v34.json": {"run": run, "rows": rows},
        "ragas_v34_summary.json": {"run": run, "metrics": summary},
    }
    for name, report in reports.items():
        path = folder / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, help="指定采集文件，默认选择 V3.4 目录里最近更新的一份")
    parser.add_argument("--check-only", action="store_true", help="离线校验采集文件")
    parser.add_argument("--resume", type=Path, help="从同一采集文件的完整报告续评")
    parser.add_argument("--retry-timeout", type=int, default=240, help="重试时单次请求超时秒数")
    parser.add_argument("--retry-no-thinking", action="store_true",
                        help="仅在支持 enable_thinking 的服务上使用。改变评审设置，需单独报告")
    args = parser.parse_args()
    if args.retry_timeout < 1:
        parser.error("超时必须为正数")
    try:
        samples = (args.samples or latest_sample_file()).resolve()
        rows, questions_digest, samples_digest = load_input(samples)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    counts = Counter(row["status"] for row in rows)
    print(f"采集文件 {samples}\n题目 {len(rows)}，成功采集 {counts['ok']}", flush=True)
    if counts["ok"] < len(rows):
        print("采集状态", dict(counts), flush=True)
    missing_mode = [row["question_id"] for row in rows if row.get("retrieval_mode") is None]
    if missing_mode:
        print("以下样本没有记录检索模式，请核对采集时使用了 --hybrid", ", ".join(missing_mode), flush=True)
    if args.check_only:
        return 0
    if not counts["ok"]:
        parser.error("采集文件里没有成功生成回答的题目")

    sys.path.insert(0, str(EVAL_DIR.parent))
    try:
        import config_data as config
        from openai import OpenAI
        from ragas.llms import llm_factory
        from ragas.metrics import collections as metrics
    except ImportError as exc:
        parser.error(f"项目配置或 RAGAS 评估环境缺少依赖。{exc}")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        parser.error("当前环境缺少 OPENAI_API_KEY，请在本机加载原 Judge 凭据")

    metric_types = {
        "Faithfulness": metrics.Faithfulness,
        "ContextPrecision": metrics.ContextPrecision,
        "ContextRecall": metrics.ContextRecall,
    }
    for row in rows:
        status = "pending" if row["status"] == "ok" else "skipped"
        row["scores"] = {name: {"status": status, "value": None} for name in metric_types}

    if args.resume:
        old = json.loads(args.resume.read_text(encoding="utf8"))
        if (old["run"]["samples_sha256"] != samples_digest
                or old["run"]["judge"] != config.chat_model_name
                or old["run"]["ragas"] != version("ragas")):
            parser.error("续评样本、模型或 Ragas 版本不一致")
        previous = {r["question_id"]: r for r in old["rows"]}
        for row in rows:
            if row["status"] == "ok":
                row["scores"] = previous[row["question_id"]]["scores"]

    now = datetime.now(timezone.utc)
    root = samples.parent if rows[0].get("pipeline") == "service" else RESULTS_DIR
    folder = root / now.strftime("%Y%m%dT%H%M%S%f")
    retry_options = {"max_tokens": 4096}
    if args.retry_no_thinking:
        retry_options.update(temperature=0.2, extra_body={"enable_thinking": False})
    with OpenAI(base_url=config.base_url, timeout=90, max_retries=0) as client:
        llm = llm_factory(config.chat_model_name, provider="openai", client=client)
        run = {
            "started": now.isoformat(), "parent": str(args.resume) if args.resume else None,
            "judge": config.chat_model_name,
            "ragas": version("ragas"),
            "questions_sha256": questions_digest,
            "samples": samples.name,
            "samples_sha256": samples_digest,
            "timeout_seconds": 90,
            "max_tokens": llm.model_args["max_tokens"],
            "missing_retrieval_mode": missing_mode,
        }
        folder.mkdir(parents=True)
        print(f"输出目录 {folder}", flush=True)
        summary = save_reports(folder, run, rows, metric_types)
        for attempt in (1, 2):
            eligible = {"pending"} if attempt == 1 else RETRY_STATUSES
            jobs = [
                (row, name) for row in rows for name in metric_types
                if row["scores"][name]["status"] in eligible
            ]
            if not jobs:
                continue
            if attempt == 2:
                llm = llm_factory(config.chat_model_name, provider="openai",
                                  client=client.with_options(timeout=args.retry_timeout), **retry_options)
            scorers = {name: metric_type(llm=llm) for name, metric_type in metric_types.items()}
            for row, name in jobs:
                result = score(scorers[name], name, row)
                if attempt == 2:
                    result.update(previous=row["scores"][name], timeout_seconds=args.retry_timeout, **retry_options)
                row["scores"][name] = result
                summary = save_reports(folder, run, rows, metric_types)
                print(row["question_id"], name, result["status"], result["value"], flush=True)
                if result.get("code") == "Arrearage":
                    print("模型账户不可用，已保存进度。恢复后使用 --resume 续评。")
                    return 1

    for name, stats in summary.items():
        macro = f"{stats['macro']:.4f}" if stats["macro"] is not None else "无有效分数"
        print(f"{name} {macro}，有效 {stats['valid']}/{len(rows)}", flush=True)
    return int(any(stats["valid"] < len(rows) for stats in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
