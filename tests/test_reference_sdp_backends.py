"""One SDPA backend setting for every inference path: the server and eval.model_loader both turn cuDNN's off."""

from __future__ import annotations

import inspect

import torch

from kotodama.eval import model_loader
from kotodama.model.llama import use_reference_sdp_backends
from kotodama.serve import server


def test_the_helper_turns_cudnn_sdp_off():
    torch.backends.cuda.enable_cudnn_sdp(True)
    use_reference_sdp_backends()
    assert not torch.backends.cuda.cudnn_sdp_enabled()


def test_the_server_and_the_eval_loader_share_it():
    assert "use_reference_sdp_backends()" in inspect.getsource(server.load_model)
    assert "use_reference_sdp_backends()" in inspect.getsource(model_loader.load_model)
    assert "enable_cudnn_sdp(" not in inspect.getsource(server)  # no second copy of the setting
