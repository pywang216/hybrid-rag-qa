"""Run against the isolated fastapi-md-test fixture only."""
import json
import os
from pathlib import Path
import re
import sys
import time

import httpx

questions = list(map(json.loads, Path(__file__).with_name("questions.jsonl").read_text(encoding="utf8").splitlines()))
with httpx.Client(base_url=sys.argv[1], timeout=210, trust_env=False) as client:
    for route in ("live", "ready"):
        client.get("/health/" + route).raise_for_status()
    assert client.post("/v1/ask", json={"question": "x"}).status_code == 401
    client.headers["Authorization"] = "Bearer " + os.environ["RAG_TOKEN"]
    assert client.post("/v1/ask", json={"question": " "}).status_code == 422
    for q in questions + [dict(question_id="outside", question="这份资料规定的酒店退房时间是几点？")]:
        start = time.monotonic()
        r = client.post("/v1/ask", json={"question": q["question"]})
        r.raise_for_status()
        data = r.json()
        refs = data["sources"]
        print(q["question_id"], r.headers["x-request-id"], round(time.monotonic()-start, 2),
              data["status"], [s["chunk_index"] for s in refs], data["answer"], flush=True)
        if q["question_id"] == "outside":
            assert data["status"] == "insufficient" and not refs
            continue
        assert data["status"] == "answered" and refs
        assert all(s["version"] == "fastapi-md-test" and s["text"] for s in refs)
        assert {s["id"] for s in refs} == set(map(int, re.findall(r"\[(\d+)\]", data["answer"])))
        if q["question_id"] == "Q006":
            assert {3, 4} <= {s["chunk_index"] for s in refs}
            assert re.search("yes.*True.*off.*False", data["answer"], re.S | re.I)
        if q["question_id"] == "Q007":
            assert refs[0]["id"] == 1 and refs[0]["chunk_index"] == 4
            assert "false" in data["answer"].lower()
