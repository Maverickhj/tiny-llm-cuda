import pytest
import torch
import torch.nn as nn

from tiny_llm import *
from .utils import *

# @pytest.mark.parametrize("stream", AVAILABLE_STREAMS, ids=AVAILABLE_STREAMS_IDS)
# @pytest.mark.parametrize("precision", PRECISIONS, ids=PRECISION_IDS)
# def test_task_1_softmax(stream: torch.Stream, precision: torch.dtype):
#     with torch.stream(stream):
#         BATCH_SIZE = 10
#         DIM = 10
#         for _ in range(100):
#             x = torch.random.uniform(shape=(BATCH_SIZE, DIM), dtype=precision)
#             user_output = softmax(x, axis=-1)
#             reference_output = torch.softmax(x, dim=-1)
#             assert_allclose(user_output, reference_output, precision=precision)


@pytest.mark.parametrize("precision", PRECISIONS, ids=PRECISION_IDS)
@pytest.mark.parametrize(
    "batch_dimension", [0, 1, 2], ids=["batch_0", "batch_1", "batch_2"]
)
def test_task_1_simple_attention(
    precision: torch.dtype, batch_dimension: int
):
    """
    Test if `scaled_dot_product_attention_simple` can process Q/K/V correctly.
    We assume Q/K/V are of the same dimensions and test different batch dimensions.
    """
    BATCH_SIZE = ()
    if batch_dimension == 1:
        BATCH_SIZE = (2, 3)
    elif batch_dimension == 2:
        BATCH_SIZE = (2, 3, 3)
    DIM_L = 4
    DIM_D = 5
    for _ in range(100):
        query = torch.rand((*BATCH_SIZE, DIM_L, DIM_D), dtype=precision)
        key = torch.rand((*BATCH_SIZE, DIM_L, DIM_D), dtype=precision)
        value = torch.rand((*BATCH_SIZE, DIM_L, DIM_D), dtype=precision)
        reference_output = torch.nn.functional.scaled_dot_product_attention(
            query.reshape(1, -1, DIM_L, DIM_D),
            key.reshape(1, -1, DIM_L, DIM_D),
            value.reshape(1, -1, DIM_L, DIM_D),
            scale=1.0 / (DIM_D ** 0.5),
        ).reshape(*BATCH_SIZE, DIM_L, DIM_D)
        user_output = scaled_dot_product_attention_simple(
            query,
            key,
            value,
        )
        assert_allclose(user_output, reference_output, precision=precision)



@pytest.mark.parametrize("precision", PRECISIONS, ids=PRECISION_IDS)
@pytest.mark.parametrize(
    "batch_dimension", [0, 1, 2], ids=["batch_0", "batch_1", "batch_2"]
)
def test_task_1_simple_attention_scale_mask(
    precision: torch.dtype, batch_dimension: int
):
    """
    Test if `scaled_dot_product_attention_simple` can process scale and mask correctly.
    """
    BATCH_SIZE = ()
    if batch_dimension == 1:
        BATCH_SIZE = (2, 3)
    elif batch_dimension == 2:
        BATCH_SIZE = (2, 3, 3)
    DIM_L = 4
    DIM_D = 5
    for _ in range(100):
        query = torch.rand(*BATCH_SIZE, DIM_L, DIM_D, dtype=precision)
        key = torch.rand(*BATCH_SIZE, DIM_L, DIM_D, dtype=precision)
        value = torch.rand(*BATCH_SIZE, DIM_L, DIM_D, dtype=precision)
        mask = torch.rand(*BATCH_SIZE, DIM_L, DIM_L, dtype=precision)
        scale = 0.5
        reference_output = torch.nn.functional.scaled_dot_product_attention(
            query.reshape(1, -1, DIM_L, DIM_D),
            key.reshape(1, -1, DIM_L, DIM_D),
            value.reshape(1, -1, DIM_L, DIM_D),
            attn_mask=mask.reshape(1, -1, DIM_L, DIM_L),
            scale=scale).reshape(*BATCH_SIZE, DIM_L, DIM_D)
        user_output = scaled_dot_product_attention_simple(
            query,
            key,
            value,
            scale=scale,
            mask=mask,
        )
        assert_allclose(user_output, reference_output, precision=precision)


@pytest.mark.parametrize("precision", PRECISIONS, ids=PRECISION_IDS)
def test_task_2_linear(precision: torch.dtype):
    BATCH_SIZE = 10
    DIM_Y = 10
    DIM_X = 12
    for _ in range(100):
        x = torch.rand(BATCH_SIZE, DIM_Y, DIM_X, dtype=precision)
        w = torch.rand(DIM_Y, DIM_X, dtype=precision)
        b = torch.rand((DIM_Y,), dtype=precision)
        user_output = linear(x, w, b)
        reference_output = torch.matmul(x, w.T) + b
        assert_allclose(user_output, reference_output, precision=precision)


@pytest.mark.parametrize("precision", PRECISIONS, ids=PRECISION_IDS)
def test_task_2_simple_multi_head_attention(precision: torch.dtype):
    """
    Test if `MultiHeadAttention` can process everything correctly. We assume Q/K/V are of the same dimensions.
    """
    L = 10
    D = 9
    H = 3
    BATCH_SIZE = 10
    for _ in range(100):
        query = torch.randn(BATCH_SIZE, L, H * D, dtype=precision)
        key = torch.randn(BATCH_SIZE, L, H * D, dtype=precision)
        value = torch.randn(BATCH_SIZE, L, H * D, dtype=precision)
        q_proj_weight = torch.randn(BATCH_SIZE, H * D, H * D, dtype=precision)
        k_proj_weight = torch.randn(BATCH_SIZE, H * D, H * D, dtype=precision)
        v_proj_weight = torch.randn(BATCH_SIZE, H * D, H * D, dtype=precision)
        out_proj_weight = torch.randn(H * D, H * D, dtype=precision)
        mask = torch.randn(L, L, dtype=precision)

        # Use torch built-in MultiHeadAttention as reference
        reference_mha = torch.nn.modules.MultiheadAttention(embed_dim=H * D, num_heads=H, dtype=precision)

        # Set the weights manually to match our test case
        reference_mha.register_parameter("q_proj_weight", torch.nn.Parameter(q_proj_weight))
        reference_mha.register_parameter("k_proj_weight", torch.nn.Parameter(k_proj_weight))
        reference_mha.register_parameter("v_proj_weight", torch.nn.Parameter(v_proj_weight))
        # reference_mha.out_proj.weight = torch.nn.Parameter(out_proj_weight)

        reference_output, _ = reference_mha(query, key, value, attn_mask=mask)
        reference_output = linear(reference_output, out_proj_weight)

        user_output = SimpleMultiHeadAttention(
            H * D,
            H,
            q_proj_weight,
            k_proj_weight,
            v_proj_weight,
            out_proj_weight,
        )(
            query,
            key,
            value,
            mask=mask,
        )
        assert_allclose(user_output, reference_output, precision=precision)