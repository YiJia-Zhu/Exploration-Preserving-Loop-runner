import torch

from rtcore.hf_gen import move_optimizer_state


def move_training_state(model,optimizer,device):

    device=torch.device(device)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                raise RuntimeError('Clear accumulated gradients before moving inactive training state')
            parameter.data=parameter.data.to(device)
        for buffer in model.buffers():
            buffer.data=buffer.data.to(device)
        move_optimizer_state(optimizer, device)
