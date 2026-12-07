import os
import unittest
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from openai import APITimeoutError

from pipeline import Pipeline, REFUSAL
from ranking import prioritize
from service_api import app, slot


class Acceptance(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, RAG_DB="unused", RAG_TOKEN="test", RAG_VERSION="v", RAG_WEIGHTS="unused")
        env.start()
        self.addCleanup(env.stop)
        factory = patch("service_api.Pipeline")
        self.engine = factory.start().return_value
        self.addCleanup(factory.stop)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def post(self, question="question"):
        return self.client.post("/v1/ask", json={"question": question},
                                headers={"Authorization": "Bearer test"})

    def test_health_auth_validation(self):
        for path in ("/health/live", "/health/ready"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.post("/v1/ask", json={"question": "a"}).status_code, 401)
        for invalid in ("  ", "x"*1001):
            self.assertEqual(self.post(invalid).status_code, 422)
        self.engine.ask.assert_not_called()

    def test_busy_timeout_and_recovery(self):
        with slot:
            self.assertEqual(self.post().status_code, 503)
        self.engine.ask.side_effect = APITimeoutError(request=httpx.Request("POST", "https://example.org"))
        self.assertEqual(self.post().status_code, 504)
        self.engine.ask.side_effect = ValueError("secret")
        response = self.post()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret", response.text)
        self.engine.ask.side_effect = None
        self.engine.ask.return_value = dict(status="answered", answer="a", sources=[], private="secret")
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["X-Request-ID"])
        self.assertNotIn("private", response.json())

    def test_evidence(self):
        p = Pipeline.__new__(Pipeline)
        p.version = "v"
        p.chat = Mock()
        p.retrieve = Mock(return_value=([], []))
        self.assertEqual(p.ask("q", "id")["status"], "insufficient")
        p.chat.invoke.assert_not_called()
        p.retrieve.return_value = [], [dict(text="a", metadata=dict(source="a.md", chunk_index=4))]
        p.chat.invoke.return_value.content = "[2]"
        with self.assertRaises(ValueError):
            p.ask("q", "id")
        p.chat.invoke.return_value.content = REFUSAL
        self.assertEqual(p.ask("q", "id")["sources"], [])
        p.chat.invoke.return_value.content = "a [1]"
        self.assertEqual(p.ask("q", "id")["sources"][0]["chunk_index"], 4)

    def test_omission(self):
        docs = [dict(text="example"), dict(text="If `flag` is omitted, Framework uses its default.")]
        self.assertEqual(prioritize("省略 flag", docs), docs[::-1])
        self.assertEqual(prioritize("Framework 省略 limit", docs), docs)
        self.assertEqual(prioritize("flag 类型", docs), docs)
    def test_dense_fallback_keeps_version(self):
        from vector_store import VectorStoreService
        store = VectorStoreService.__new__(VectorStoreService)
        store.search_dense = Mock(return_value=["a", "b"])
        store.search_bm25 = Mock(side_effect=RuntimeError("private"))
        with self.assertLogs("vector_store") as logs:
            self.assertEqual(store.search_hybrid("q", "v", final_k=1), ["a"])
        self.assertNotIn("private", str(logs.output))
        store.search_dense.assert_called_once_with("q", "v", 5)
        store.search_bm25.assert_called_once_with("q", "v", 5)

    def test_rate_limit(self):
        from openai import RateLimitError
        request = httpx.Request("POST", "https://example.org")
        self.engine.ask.side_effect = RateLimitError(
            "busy", response=httpx.Response(429, request=request), body=None)
        self.assertEqual(self.post().status_code, 503)

    def test_account_block_stops_scoring(self):
        from eval.eval_ragas_v34 import score
        from openai import BadRequestError
        request = httpx.Request("POST", "https://example.org")
        error = BadRequestError("private", response=httpx.Response(400, request=request),
                                body={"code": "Arrearage"})
        self.engine.ask.side_effect = error
        response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "provider_unavailable")
        wrapped = RuntimeError()
        wrapped.__cause__ = error
        metric = Mock()
        metric.score.side_effect = wrapped
        result = score(metric, "Faithfulness", dict(user_input="q", retrieved_contexts=[], response="a"))
        self.assertEqual(result["code"], "Arrearage")
        self.assertIsNone(result["value"])
