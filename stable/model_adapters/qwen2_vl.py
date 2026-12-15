import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from .base import Adapter

class Qwen2VL(Adapter):
    def __init__(self, config, checkpoint, device):
        self.device = torch.device(device)
        checkpoint = checkpoint or config["checkpoint"]
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            attn_implementation="eager").to(self.device).eval()
        language = self.model.model
        if hasattr(language, "language_model"):
            language = language.language_model
        self.layers = language.layers
        self.image_token_id = self.model.config.image_token_id
        self.finish_setup(config)

    def prepare(self, image, body):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB"), "max_pixels": self.config["max_pixels"]},
            {"type": "text", "text": body}]}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.move_inputs(self.processor(text=[rendered], images=images, videos=videos,
                                                padding=True, return_tensors="pt"))
        positions = torch.where(inputs["input_ids"][0] == self.image_token_id)[0]
        grid = inputs.get("image_grid_thw")
        if grid is None:
            raise RuntimeError("Missing image_grid_thw")
        expected = int(grid.prod(dim=-1).sum()) // self.processor.image_processor.merge_size ** 2
        if len(positions) != expected or not len(positions):
            raise RuntimeError("Image-token/grid mismatch")
        return inputs, rendered, positions, 1
