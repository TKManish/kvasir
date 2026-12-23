from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from kvasir.engine.scheduler import Scheduler
from kvasir.model.llama import MiniLlama
from kvasir.server.engine import Engine, Stream


class GenerateBody(BaseModel):
    prompt: str | None = None
    prompt_ids: list[int] | None = Field(default=None, min_length=1)
    max_new_tokens: int = Field(ge=1)
    eos_token_id: int | None = None
    temperature: float = Field(default=0.0, ge=0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0, le=1)
    seed: int | None = None
    stream: bool = True


def event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


class TextDecoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.sent = 0

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return ""
        piece = text[self.sent :]
        self.sent = len(text)
        return piece

    def rest(self) -> str:
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        piece = text[self.sent :]
        self.sent = len(text)
        return piece


def create_app(model: MiniLlama, num_slots: int, max_len: int, tokenizer=None, scheduler=None) -> FastAPI:
    if scheduler is None:
        scheduler = Scheduler(model, num_slots, max_len)
    engine = Engine(scheduler)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="kvasir", lifespan=lifespan)
    app.state.engine = engine

    async def token_events(stream: Stream):
        decoder = TextDecoder(tokenizer) if tokenizer is not None else None
        try:
            while True:
                item = await stream.queue.get()
                if item is None:
                    if decoder is not None:
                        leftover = decoder.rest()
                        if leftover:
                            yield event({"text": leftover})
                    yield event({"done": True})
                    return
                if isinstance(item, Exception):
                    yield event({"error": str(item)})
                    return
                payload = {"token": item}
                if decoder is not None:
                    payload["text"] = decoder.add(item)
                yield event(payload)
        finally:
            engine.cancel(stream)

    def prepare(body: GenerateBody) -> tuple[list[int], int | None]:
        if (body.prompt is None) == (body.prompt_ids is None):
            raise HTTPException(status_code=400, detail="send exactly one of prompt and prompt_ids")
        if body.prompt is not None:
            if tokenizer is None:
                raise HTTPException(status_code=400, detail="this server has no tokenizer, send prompt_ids")
            prompt_ids = tokenizer.encode(body.prompt)
            eos = body.eos_token_id if body.eos_token_id is not None else tokenizer.eos_token_id
            return prompt_ids, eos
        return body.prompt_ids, body.eos_token_id

    @app.post("/generate")
    async def generate(body: GenerateBody):
        prompt_ids, eos_token_id = prepare(body)
        sampling = dict(temperature=body.temperature, top_k=body.top_k, top_p=body.top_p, seed=body.seed)
        try:
            scheduler.check_request(
                prompt_ids, body.max_new_tokens, eos_token_id, body.temperature, body.top_k, body.top_p
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        stream = engine.submit(prompt_ids, body.max_new_tokens, eos_token_id, **sampling)
        if body.stream:
            return StreamingResponse(
                token_events(stream),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        tokens = []
        try:
            while True:
                item = await stream.queue.get()
                if item is None:
                    result = {"token_ids": tokens}
                    if tokenizer is not None:
                        result["text"] = tokenizer.decode(tokens, skip_special_tokens=True)
                    return result
                if isinstance(item, Exception):
                    raise HTTPException(status_code=500, detail=str(item))
                tokens.append(item)
        finally:
            engine.cancel(stream)

    @app.get("/stats")
    def stats():
        return engine.stats()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app
