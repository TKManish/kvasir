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
    prompt_ids: list[int] = Field(min_length=1)
    max_new_tokens: int = Field(ge=1)
    eos_token_id: int | None = None
    stream: bool = True


def event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def create_app(model: MiniLlama, num_slots: int, max_len: int) -> FastAPI:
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
        try:
            while True:
                item = await stream.queue.get()
                if item is None:
                    yield event({"done": True})
                    return
                if isinstance(item, Exception):
                    yield event({"error": str(item)})
                    return
                yield event({"token": item})
        finally:
            engine.cancel(stream)

    @app.post("/generate")
    async def generate(body: GenerateBody):
        try:
            scheduler.check_request(body.prompt_ids, body.max_new_tokens, body.eos_token_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        stream = engine.submit(body.prompt_ids, body.max_new_tokens, body.eos_token_id)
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
                    return {"token_ids": tokens}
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
