import pytest

from kvasir.model.llama import MiniLlama
from kvasir.prefixbench import MODES, make_workload, run


@pytest.fixture(scope="module")
def model(hf_model):
    return MiniLlama.from_hf(hf_model)


def test_every_mode_gives_the_same_outputs_and_prefix_mode_prefills_less(model):
    work = make_workload(120, 8, shared_len=24, unique_len=4, new_tokens=5)
    rows = run(model, work, concurrency=2, max_len=40, block_size=4, repeats=1)
    assert [r["mode"] for r in rows] == list(MODES)
    assert all(r["outputs"] == rows[0]["outputs"] for r in rows)
    by_mode = {r["mode"]: r for r in rows}
    assert by_mode["slots"]["prefilled_tokens"] == by_mode["slots"]["prompt_tokens"]
    assert by_mode["paged"]["prefilled_tokens"] == by_mode["paged"]["prompt_tokens"]
    assert by_mode["paged+prefix"]["prefilled_tokens"] < by_mode["paged+prefix"]["prompt_tokens"] // 2
