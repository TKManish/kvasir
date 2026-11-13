from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    @classmethod
    def from_hf(cls, hf) -> "ModelConfig":
        rope_params = getattr(hf, "rope_parameters", None) or getattr(hf, "rope_scaling", None)
        if rope_params:
            rope_type = rope_params.get("rope_type", rope_params.get("type"))
            if rope_type not in (None, "default"):
                raise ValueError(f"rope type {rope_type!r} is not supported, only plain rotary embeddings are")
        rope_theta = getattr(hf, "rope_theta", None)
        if rope_theta is None:
            rope_theta = hf.rope_parameters["rope_theta"]
        head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_layers=hf.num_hidden_layers,
            num_heads=hf.num_attention_heads,
            num_kv_heads=hf.num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=hf.rms_norm_eps,
            rope_theta=float(rope_theta),
            max_position_embeddings=hf.max_position_embeddings,
            tie_word_embeddings=bool(hf.tie_word_embeddings),
        )
