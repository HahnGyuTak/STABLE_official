import torch
from ..scoring import exact_answer_id, score_fields

class Adapter:
    def finish_setup(self, config):
        self.config = config
        self.tokenizer = self.processor.tokenizer
        if not self.tokenizer.is_fast:
            raise RuntimeError("The final mapping protocol requires a fast tokenizer")
        self.processor.chat_template = config["chat_template"]
        self.yes_id = exact_answer_id(self.tokenizer, "Yes")
        self.no_id = exact_answer_id(self.tokenizer, "No")
        text_config = getattr(self.model.config, "text_config", self.model.config)
        self.hidden_size = text_config.hidden_size
        expected_layers = text_config.num_hidden_layers
        if len(self.layers) != expected_layers:
            raise RuntimeError(
                f"Decoder layer count mismatch: {len(self.layers)} != {expected_layers}"
            )
        expected = getattr(torch, config["dtype"])
        if next(self.model.parameters()).dtype != expected:
            raise RuntimeError("Model dtype does not match the fixed configuration")

    def move_inputs(self, inputs):
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    def attention(self, layer):
        return layer.self_attn

    def norm(self, layer):
        return layer.post_attention_layernorm

    def score(self, logits, position):
        return score_fields(logits, position, self.yes_id, self.no_id)
