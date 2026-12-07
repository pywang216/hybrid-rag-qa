import re


def rerank(question, documents, tokenizer, model):
    import torch

    # 每个输入是同一个问题和一个候选块的正文。
    pairs = []
    for doc in documents:
        pairs.append([question, doc.page_content])

    # 一次处理五对文本。每对得到一个原始相关性分数。
    inputs = tokenizer(pairs, padding=True, truncation=True,
                       max_length=512, return_tensors="pt")
    with torch.inference_mode():
        scores = model(**inputs).logits.flatten().tolist()

    # 保存原顺序。original_rank 从 1 开始，方便回查原文。
    candidates = []
    for i, doc in enumerate(documents):
        candidates.append({
            "original_rank": i + 1,
            "metadata": doc.metadata,
            "text": doc.page_content,
            "score": scores[i]
        })

    # 降序排列，同分时保留原顺序。
    ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)
    return candidates, ranked


def prioritize(question, ranked):
    # 省略参数时，优先明确写出该参数 is omitted 的证据。
    if not re.search(r"省略|未提供|未传|omitted", question, re.I):
        return ranked
    names = set(re.findall(r"[a-z_][a-z_0-9]*", question.lower()))

    def explicit(item):
        subjects = re.findall(
            r"\b([a-z_][a-z_0-9]*)`?\s+is omitted",
            item["text"].lower())
        return bool(names.intersection(subjects))

    return sorted(ranked, key=explicit, reverse=True)
