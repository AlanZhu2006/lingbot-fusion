"""Atomic checkpoints contain the complete optimizer boundary and deterministic data cursor."""

from pathlib import Path
import os
import tempfile
import torch


def save_checkpoint(path, model, optimizer, scheduler, step, cursor, config=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
    state = dict(
        weights=trainable,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        step=step,
        cursor=cursor,
        config=config or {},
        arm=model.arm,
        rng=torch.get_rng_state(),
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = f.name
        try:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(tmp)
            raise
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if state["arm"] != model.arm or params.keys() != state["weights"].keys():
        raise ValueError("checkpoint arm or trainable parameter set differs")
    with torch.no_grad():
        for k, p in params.items():
            if p.shape != state["weights"][k].shape:
                raise ValueError(k)
            p.copy_(state["weights"][k])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
    return state
