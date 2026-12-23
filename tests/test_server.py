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
from kvasir.engine.paged_scheduler import PagedScheduler
from kvasir.model.llama import MiniLlama
from kvasir.server.app import create_app


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


@contextlib.contextmanager
def running_server(model, num_slots=3, max_len=64, tokenizer=None, scheduler=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    app = create_app(model, num_slots, max_len, tokenizer, scheduler)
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


@pytest.fixture(scope="module")
def text_server(model, tiny_tokenizer):
    with running_server(model, tokenizer=tiny_tokenizer(127)) as running:
        yield running


def words(ids):
    return " ".join(f"t{i:03d}" for i in ids)


def test_a_text_prompt_gives_the_same_tokens_and_the_decoded_text(text_server, model, tiny_tokenizer):
    ids = [5, 17, 42, 8]
    response = httpx.post(
        f"{text_server.url}/generate",
        json={"prompt": words(ids), "max_new_tokens": 6, "stream": False, "eos_token_id": 126},
        timeout=30,
    )
    body = response.json()
    assert body["token_ids"] == reference(model, ids, 6)
    assert body["text"] == tiny_tokenizer(127).decode(body["token_ids"], skip_special_tokens=True)


def test_streamed_text_pieces_add_up_to_the_full_text(text_server, model, tiny_tokenizer):
    ids = [9, 10, 11]
    with httpx.stream(
        "POST",
        f"{text_server.url}/generate",
        json={"prompt": words(ids), "max_new_tokens": 8, "eos_token_id": 126},
        timeout=30,
    ) as response:
        events = read_events(response)
    tokens = [e["token"] for e in events if "token" in e]
    text = "".join(e.get("text", "") for e in events)
    assert tokens == reference(model, ids, 8)
    assert text == tiny_tokenizer(127).decode(tokens, skip_special_tokens=True)


def test_the_tokenizer_eos_is_used_when_none_is_given(model, tiny_tokenizer):
    prompt = make_prompt(8, 5)
    full = reference(model, prompt, 10)
    eos = full[2]
    with running_server(model, tokenizer=tiny_tokenizer(eos)) as running:
        response = httpx.post(
            f"{running.url}/generate",
            json={"prompt": words(prompt), "max_new_tokens": 10, "stream": False},
            timeout=30,
        )
    assert response.json()["token_ids"] == full[: full.index(eos) + 1]


def test_exactly_one_of_prompt_and_prompt_ids_is_required(text_server):
    post = lambda body: httpx.post(f"{text_server.url}/generate", json=body, timeout=30)
    assert post({"max_new_tokens": 4}).status_code == 400
    assert post({"prompt": "w5", "prompt_ids": [5], "max_new_tokens": 4}).status_code == 400


def test_a_text_prompt_is_refused_when_the_server_has_no_tokenizer(base_url):
    response = httpx.post(f"{base_url}/generate", json={"prompt": "t005 t006", "max_new_tokens": 4}, timeout=30)
    assert response.status_code == 400


def test_sampling_options_work_and_a_seed_makes_them_repeatable(base_url, model):
    prompt = make_prompt(9, 6)
    body = {
        "prompt_ids": prompt,
        "max_new_tokens": 10,
        "stream": False,
        "temperature": 1.2,
        "top_k": 30,
        "top_p": 0.95,
        "seed": 11,
    }
    first = httpx.post(f"{base_url}/generate", json=body, timeout=30).json()["token_ids"]
    second = httpx.post(f"{base_url}/generate", json=body, timeout=30).json()["token_ids"]
    other = httpx.post(f"{base_url}/generate", json={**body, "seed": 12}, timeout=30).json()["token_ids"]
    generator = torch.Generator().manual_seed(11)
    expected = generate(
        model, torch.tensor([prompt]), 10, temperature=1.2, top_k=30, top_p=0.95, generator=generator
    )[0, len(prompt):].tolist()
    assert first == second == expected
    assert other != first


def test_bad_sampling_options_are_rejected(base_url):
    post = lambda extra: httpx.post(
        f"{base_url}/generate", json={"prompt_ids": [1, 2], "max_new_tokens": 4, **extra}, timeout=30
    )
    assert post({"temperature": -1}).status_code == 422
    assert post({"top_k": 0}).status_code == 422
    assert post({"top_p": 0}).status_code == 422
    assert post({"top_p": 1.5}).status_code == 422


def test_paged_server_gives_correct_output_and_reports_prefix_hits(model):
    scheduler = PagedScheduler(model, 64, 4, 64, max_running=4)
    shared = make_prompt(21, 12)
    prompts = [shared + make_prompt(30 + i, 3) for i in range(4)]
    with running_server(model, scheduler=scheduler) as running:
        url = running.url
        first = httpx.post(
            f"{url}/generate", json={"prompt_ids": prompts[0], "max_new_tokens": 5, "stream": False}, timeout=60
        )
        assert first.json()["token_ids"] == reference(model, prompts[0], 5)

        def call(prompt):
            response = httpx.post(
                f"{url}/generate", json={"prompt_ids": prompt, "max_new_tokens": 5, "stream": False}, timeout=60
            )
            return response.json()["token_ids"]

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(call, prompts[1:]))
        for prompt, result in zip(prompts[1:], results):
            assert result == reference(model, prompt, 5)
        assert wait_for(lambda: httpx.get(f"{url}/stats").json()["free_blocks"] == 64)
        stats = httpx.get(f"{url}/stats").json()
        assert stats["cached_prompt_tokens"] >= 3 * 12


def test_paged_server_frees_blocks_when_a_client_disconnects(model):
    original = model.forward_slots

    def slow(input_ids, cache, slots, positions):
        time.sleep(0.1)
        return original(input_ids, cache, slots, positions)

    model.forward_slots = slow
    scheduler = PagedScheduler(model, 32, 4, 64, max_running=2)
    try:
        with running_server(model, scheduler=scheduler) as running:
            url = running.url
            with httpx.stream(
                "POST", f"{url}/generate", json={"prompt_ids": make_prompt(7, 5), "max_new_tokens": 40}, timeout=30
            ) as response:
                next(line for line in response.iter_lines() if line.startswith("data: "))
                assert httpx.get(f"{url}/stats").json()["free_blocks"] < 32
            assert wait_for(lambda: httpx.get(f"{url}/stats").json()["free_blocks"] == 32, timeout=1.5)
    finally:
        del model.forward_slots
