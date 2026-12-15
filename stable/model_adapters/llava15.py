import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration
from .base import Adapter

class Llava15(Adapter):
    def __init__(self, config, checkpoint, device):
        self.device = torch.device(device)
        checkpoint = checkpoint or config["checkpoint"]
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.float16, low_cpu_mem_usage=True,
            attn_implementation="eager").to(self.device).eval()
        self.processor.patch_size = getattr(self.model.config.vision_config, "patch_size", 14)
        self.processor.vision_feature_select_strategy = getattr(self.model.config, "vision_feature_select_strategy", "default")
        self.layers = self.model.language_model.model.layers
        self.image_token_id = self.model.config.image_token_index
        self.finish_setup(config)

    def prepare(self, image, body):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": body}]}]
        rendered = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.move_inputs(self.processor(text=rendered, images=image.convert("RGB"), return_tensors="pt"))
        positions = torch.where(inputs["input_ids"][0] == self.image_token_id)[0]
        if tuple(inputs["pixel_values"].shape[-2:]) != (336, 336) or len(positions) != 576:
            raise RuntimeError("Unexpected LLaVA image preprocessing or image-token count")
        return inputs, rendered, positions, 1
