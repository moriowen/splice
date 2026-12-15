import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM

from splice.forward import ModelView


@pytest.fixture(scope="session", params=["qwen3", "mistral"])
def view(request):
    """Tiny random model in fp32 on CPU, once per architecture. Qwen3 matches Qwen3-8B
    (QK-norm, GQA, theta 1e6, no sliding window); Mistral matches Mistral-7B v0.3 (phase 1).
    E0 logic is exercised without a GPU."""
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    common = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        initializer_range=0.2,  # large enough that attention is far from uniform
    )
    rope = {"rope_theta": 1e6, "rope_type": "default"}
    if request.param == "qwen3":
        cfg = Qwen3Config(**common, rope_parameters=rope, use_sliding_window=False)
        model = Qwen3ForCausalLM(cfg)
    else:
        cfg = MistralConfig(**common, rope_parameters=rope, sliding_window=None)
        model = MistralForCausalLM(cfg)
    model = model.eval().to(torch.float32)
    model.config._attn_implementation = "sdpa"
    return ModelView(model)


@pytest.fixture
def ids():
    g = torch.Generator().manual_seed(1)
    return lambda n: torch.randint(5, 256, (n,), generator=g).tolist()
