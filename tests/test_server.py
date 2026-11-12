import contextlib
import json
import socket
import threading
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import torch
import uvicorn

from kvasir.engine.generate import generate
from kvasir.model.llama import MiniLlama
from kvasir.server.app import create_app


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


@contextlib.contextmanager
def running_server(model, num_slots=3, max_len=64):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    app = create_app(model, num_slots, max_len)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.02)
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{port}", engine=app.state.engine)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="module")
def server(model):
    with running_server(model) as running:
        yield running


@pytest.fixture(scope="module")
def base_url(server):
    return server.url


def make_prompt(seed, length):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (length,), generator=g).tolist()


def reference(model, prompt, new_tokens):
    return generate(model, torch.tensor([prompt]), new_tokens)[0, len(prompt):].tolist()


def read_events(response):
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


def wait_for(condition, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_health_and_stats(base_url):
    assert httpx.get(f"{base_url}/health").json() == {"status": "ok"}
    stats = httpx.get(f"{base_url}/stats").json()
    assert stats["num_slots"] == 3


def test_non_streaming_response_matches_plain_generation(base_url, model):
    prompt = make_prompt(1, 7)
    response = httpx.post(
        f"{base_url}/generate", json={"prompt_ids": prompt, "max_new_tokens": 8, "stream": False}, timeout=30
    )
    assert response.status_code == 200
    assert response.json()["token_ids"] == reference(model, prompt, 8)


def test_streaming_response_sends_one_event_per_token_then_done(base_url, model):
    prompt = make_prompt(2, 6)
    with httpx.stream(
        "POST", f"{base_url}/generate", json={"prompt_ids": prompt, "max_new_tokens": 7}, timeout=30
    ) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = read_events(response)
    assert events[-1] == {"done": True}
    assert [e["token"] for e in events[:-1]] == reference(model, prompt, 7)


def test_tokens_arrive_while_generation_is_still_running(model):
    original = model.forward_slots

    def slow(input_ids, cache, slots, positions):
        time.sleep(0.05)
        return original(input_ids, cache, slots, positions)

    model.forward_slots = slow
    try:
        with running_server(model) as running:
            url = running.url
            started = time.time()
            with httpx.stream(
                "POST", f"{url}/generate", json={"prompt_ids": make_prompt(3, 5), "max_new_tokens": 20}, timeout=30
            ) as response:
                lines = response.iter_lines()
                first = next(line for line in lines if line.startswith("data: "))
                first_after = time.time() - started
                rest = [line for line in lines if line.startswith("data: ")]
    finally:
        del model.forward_slots
    assert json.loads(first[6:]).get("token") is not None
    assert first_after < 0.5
    assert len(rest) == 20


def test_many_concurrent_requests_each_get_their_own_correct_output(base_url, server, model):
    prompts = [make_prompt(10 + i, 4 + i) for i in range(8)]

    def call(prompt):
        response = httpx.post(
            f"{base_url}/generate", json={"prompt_ids": prompt, "max_new_tokens": 6, "stream": False}, timeout=60
        )
        return response.json()["token_ids"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call, prompts))
    for prompt, result in zip(prompts, results):
        assert result == reference(model, prompt, 6)
    assert wait_for(lambda: httpx.get(f"{base_url}/stats").json()["free_slots"] == 3)
    assert server.engine.scheduler.finished == {}
    assert server.engine.streams == {}


def test_invalid_requests_get_an_error_and_do_not_break_the_server(base_url, model):
    post = lambda body: httpx.post(f"{base_url}/generate", json=body, timeout=30)
    assert post({"prompt_ids": [], "max_new_tokens": 4}).status_code == 422
    assert post({"prompt_ids": [1, 2], "max_new_tokens": 0}).status_code == 422
    assert post({"prompt_ids": [1, 999], "max_new_tokens": 4}).status_code == 400
    assert post({"prompt_ids": make_prompt(4, 60), "max_new_tokens": 10}).status_code == 400
    assert post({"prompt_ids": [1, 2], "max_new_tokens": 4, "eos_token_id": 500}).status_code == 400
    prompt = make_prompt(5, 5)
    ok = post({"prompt_ids": prompt, "max_new_tokens": 4, "stream": False})
    assert ok.json()["token_ids"] == reference(model, prompt, 4)


def test_eos_token_ends_the_stream_early(base_url, model):
    prompt = make_prompt(6, 6)
    full = reference(model, prompt, 10)
    response = httpx.post(
        f"{base_url}/generate",
        json={"prompt_ids": prompt, "max_new_tokens": 10, "eos_token_id": full[2], "stream": False},
        timeout=30,
    )
    expected = full[: full.index(full[2]) + 1]
    assert response.json()["token_ids"] == expected


def test_a_client_that_disconnects_frees_its_slot(model):
    original = model.forward_slots

    def slow(input_ids, cache, slots, positions):
        time.sleep(0.1)
        return original(input_ids, cache, slots, positions)

    model.forward_slots = slow
    try:
        with running_server(model, num_slots=2, max_len=64) as running:
            url = running.url
            with httpx.stream(
                "POST", f"{url}/generate", json={"prompt_ids": make_prompt(7, 5), "max_new_tokens": 50}, timeout=30
            ) as response:
                next(line for line in response.iter_lines() if line.startswith("data: "))
                assert httpx.get(f"{url}/stats").json()["free_slots"] == 1
            assert wait_for(lambda: httpx.get(f"{url}/stats").json()["free_slots"] == 2, timeout=1.5)
            assert httpx.get(f"{url}/stats").json()["running"] == 0
    finally:
        del model.forward_slots
