"""Loaded automatically by every Python process the tests start (this folder is first on PYTHONPATH).

Hides the Apple GPU (MPS) so every script runs on the CPU - CUDA is hidden by CUDA_VISIBLE_DEVICES="" - and asks
PyTorch for deterministic algorithms, so repeated runs give exactly the same numbers. Not used outside the tests.
"""
import functools

try:
    import torch

    @functools.wraps(torch.backends.mps.is_available)   # keeps __wrapped__, which torch._dynamo looks up
    def _no_mps():
        return False

    torch.backends.mps.is_available = _no_mps
    torch.use_deterministic_algorithms(True, warn_only=True)
except ImportError:
    pass
