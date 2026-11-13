from __future__ import annotations

import asyncio
import queue
import threading

from kvasir.engine.scheduler import Scheduler


class Stream:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.request_id: int | None = None

    def push(self, item) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, item)


class Engine:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.wake = threading.Event()
        self.streams: dict[int, Stream] = {}
        self.stopping = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()
        if self.thread is not None:
            self.thread.join()

    def submit(self, prompt_ids: list[int], max_new_tokens: int, eos_token_id: int | None, **sampling) -> Stream:
        stream = Stream(asyncio.get_running_loop())
        self.inbox.put(("add", stream, prompt_ids, max_new_tokens, eos_token_id, sampling))
        self.wake.set()
        return stream

    def cancel(self, stream: Stream) -> None:
        self.inbox.put(("cancel", stream))
        self.wake.set()

    def stats(self) -> dict[str, int]:
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "free_slots": self.scheduler.cache.num_free,
            "num_slots": self.scheduler.cache.num_slots,
        }

    def drain_inbox(self) -> None:
        while True:
            try:
                command = self.inbox.get_nowait()
            except queue.Empty:
                return
            if command[0] == "add":
                _, stream, prompt_ids, max_new_tokens, eos_token_id, sampling = command
                try:
                    stream.request_id = self.scheduler.add_request(
                        prompt_ids, max_new_tokens, eos_token_id, **sampling
                    )
                except ValueError as error:
                    stream.push(error)
                    continue
                self.streams[stream.request_id] = stream
            else:
                stream = command[1]
                if stream.request_id is not None:
                    self.scheduler.cancel_request(stream.request_id)
                    self.streams.pop(stream.request_id, None)

    def dispatch(self, emitted: list[tuple[int, int]]) -> None:
        for request_id, token in emitted:
            stream = self.streams.get(request_id)
            if stream is not None:
                stream.push(token)
        for request_id in {request_id for request_id, _ in emitted}:
            if request_id in self.scheduler.finished:
                del self.scheduler.finished[request_id]
                stream = self.streams.pop(request_id, None)
                if stream is not None:
                    stream.push(None)

    def fail_all(self, error: Exception) -> None:
        for stream in self.streams.values():
            stream.push(error)
        self.streams.clear()

    def run(self) -> None:
        try:
            while not self.stopping:
                self.drain_inbox()
                if not self.scheduler.has_work():
                    self.wake.wait()
                    self.wake.clear()
                    continue
                self.dispatch(self.scheduler.step())
        except Exception as error:
            self.fail_all(error)
