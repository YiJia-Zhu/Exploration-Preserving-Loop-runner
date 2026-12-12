from .base_arch import load_base_model, tiny_base_model


def load_backend(model_config, directory, device, mixed_precision="bf16",
                 gradient_checkpointing=True, smoke=False):
    family = model_config["family"]
    if family == "ouro":
        load, tiny = load_base_model, tiny_base_model
    elif family == "huginn":
        from .alt_arch import load_alt_model, tiny_alt_model
        load, tiny = load_alt_model, tiny_alt_model
    else:
        raise ValueError(f"Unsupported model family: {family}")
    if smoke:
        return tiny(directory, device), {"scope": "random tiny official architecture; no pretrained weights loaded"}
    return load(directory, device, mixed_precision, gradient_checkpointing)
