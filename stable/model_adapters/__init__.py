def load_model(config, checkpoint=None, device="cuda:0"):
    if config["key"] == "qwen2_vl_7b":
        from .qwen2_vl import Qwen2VL
        return Qwen2VL(config, checkpoint, device)
    if config["key"] == "llava1_5_7b":
        from .llava15 import Llava15
        return Llava15(config, checkpoint, device)
    raise ValueError(config["key"])
