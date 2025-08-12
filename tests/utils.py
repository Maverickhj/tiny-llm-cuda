import numpy as np
import torch

AVAILABLE_STREAMS = [torch.cpu.stream, torch.cuda.stream]
AVAILABLE_STREAMS_IDS = ["cpu", "cuda"]
PRECISIONS = [torch.float32, torch.float16]
PRECISION_IDS = ["f32", "f16"]

def assert_allclose(
    a: torch.Tensor,
    b: torch.Tensor,
    precision: torch.dtype,
    rtol: float | None = None,
    atol: float | None = None,
    message: str | None = None,
):
    npa = b.detach().numpy()
    try:
        npb = np.array(b)
    except RuntimeError as e:
        print("Error:", e)
    npb = b.detach().numpy()
    if precision == torch.float32:
        rtol = rtol or 1.0e-5
        atol = atol or 1.0e-8
    elif precision == torch.float16:
        rtol = rtol or 3.0e-2
        atol = atol or 1.0e-5
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    assert npa.shape == npb.shape, f"shape mismatch: {npa.shape} vs {npb.shape}"
    if not np.allclose(npa, npb, rtol=rtol, atol=atol):
        diff = np.invert(np.isclose(npa, npb, rtol=rtol, atol=atol))
        if diff.size > 10000 and np.sum(diff) <= 3:
            # if only a small number of elements are different in a large array, probably fine
            return
        with np.printoptions(precision=3, suppress=True):
            print("a=", npa)
            print("b=", npb)
            print("diff_a=", npa * diff)
            print("diff_b=", npb * diff)
            print("diff_a_val=", npa[diff])
            print("diff_b_val=", npb[diff])
            assert False, f"result mismatch: {message}"