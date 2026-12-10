import pytest
import torch


@pytest.fixture(autouse=True)
def _isolate_tf32(request):
    # test_iHC.py enables TF32 at import time, which leaks into every other module collected in the
    # same session and makes fp32 reference matmuls inexact. Only that module wants TF32.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = request.module.__name__.endswith("test_iHC")
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous
