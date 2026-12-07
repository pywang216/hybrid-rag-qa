import hmac
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APITimeoutError, RateLimitError
from pydantic import BaseModel, ConfigDict, Field

from pipeline import Pipeline, log


@asynccontextmanager
async def lifespan(app):
    token = os.environ["RAG_TOKEN"]
    if not token.strip() or not token.isascii() or any(c.isspace() for c in token):
        raise RuntimeError("RAG_TOKEN 需要非空、无空格的 ASCII 值")
    app.state.auth = ("Bearer " + token).encode()
    app.state.engine = Pipeline(os.environ["RAG_DB"],
                                os.environ["RAG_VERSION"], os.environ["RAG_WEIGHTS"])
    yield
    app.state.engine = None


app = FastAPI(lifespan=lifespan)
slot = threading.Lock()


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    id: int
    source: str
    chunk_index: int | None
    version: str
    text: str


class Answer(BaseModel):
    status: Literal["answered", "insufficient"]
    answer: str
    sources: list[Source]


@app.middleware("http")
async def trace(request: Request, call_next):
    request.state.trace = uuid.uuid4().hex
    start = time.monotonic()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.trace
    log.info("request id=%s status=%d ms=%d", request.state.trace, response.status_code,
             1000 * (time.monotonic() - start))
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "invalid_request"}, status_code=422)


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready():
    if not getattr(app.state, "engine", None):
        raise HTTPException(503, "unavailable")
    return {"status": "ready"}


@app.post("/v1/ask", response_model=Answer)
def ask(body: Query, request: Request, authorization: str = Header("")):
    if not hmac.compare_digest(authorization.encode(), app.state.auth):
        raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
    if not slot.acquire(blocking=False):
        raise HTTPException(503, "busy", headers={"Retry-After": "2"})
    try:
        result = app.state.engine.ask(body.question, request.state.trace)
        log.info("answer id=%s decision=%s citations=%d", request.state.trace,
                 result["status"], len(result["sources"]))
        return Answer.model_validate(result)
    except Exception as exc:
        log.warning("failure id=%s type=%s", request.state.trace, type(exc).__name__)
        if getattr(exc, "code", None) == "Arrearage":
            log.error("provider_account_unavailable id=%s code=Arrearage", request.state.trace)
            raise HTTPException(503, "provider_unavailable") from None
        if isinstance(exc, APITimeoutError):
            raise HTTPException(504, "upstream_timeout") from None
        if isinstance(exc, RateLimitError):
            raise HTTPException(503, "upstream_busy") from None
        raise HTTPException(502, "answer_failed") from None
    finally:
        slot.release()
