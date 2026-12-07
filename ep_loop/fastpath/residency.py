"""Move inactive training state to CPU without replacing optimizer parameters."""
import torch

from ep_loop.hf_rollout import move_optimizer_state


def move_training_state(model,optimizer,device):
    """Call only between complete updates, with no live autograd/DDP wrapper."""
    device=torch.device(device)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                raise RuntimeError('Clear accumulated gradients before moving inactive training state')
            parameter.data=parameter.data.to(device)
        for buffer in model.buffers():
            buffer.data=buffer.data.to(device)
        move_optimizer_state(optimizer, device)
