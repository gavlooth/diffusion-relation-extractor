"""Opt-in cost measurement of the actual selector at recorded hard-batch slot counts."""

import json
import os
import time

import pytest
import torch

from dre.head.revision import RevisionNetwork


@pytest.mark.skipif(os.environ.get("DRE_REVISION_GPU") != "1", reason="GPU cost measurement is opt-in")
def test_revision_gpu_cost(capsys):
    torch.cuda.set_per_process_memory_fraction(0.05)
    device = torch.device("cuda")
    network = RevisionNetwork(512).to(device)
    reports = []
    # The pinned facts batch has 11 documents; each has the owner's 256-slot capacity.
    for slots in (16, 256, 11 * 256):
        inputs = torch.randn(slots, network.input_width, device=device)
        masks = torch.tensor([[0, 6, 24, 31]], device=device).expand(slots, -1)
        with torch.no_grad():
            network(inputs, masks)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logits = network(inputs, masks)
        torch.cuda.synchronize()
        forward = time.perf_counter() - start
        start = time.perf_counter()
        logits.square().mean().backward()
        torch.cuda.synchronize()
        backward = time.perf_counter() - start
        reports.append(dict(slots=slots, forward_s=forward, backward_s=backward,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        network.zero_grad(set_to_none=True)
    with capsys.disabled():
        print("REVISION_GPU_COST", json.dumps(reports))
