"""Offline pseudo-labelled direction extraction; no steering or baseline cache."""
import torch
from .parser import syntax_pairs
from .token_mapping import map_nodes, parsed_nodes
from .visual_correspondence import normalize, select_objects, binding_sign


def sample_direction(positive, negative):
    if not positive or not negative:
        raise ValueError("Both pseudo classes are required for a sample direction")
    return torch.stack(positive).mean(0) - torch.stack(negative).mean(0)


def global_direction(values):
    if not values:
        raise ValueError("No sample has both positive and negative pseudo-labelled pairs")
    return torch.stack(values).mean(0)


class CalibrationCapture:
    """Full-caption mcBC labels; isolated-pair post-attention representations.

    Shares parser, mapping, preprocessing and correspondence functions with
    evaluation. No forward hook changes hidden states or attention weights.
    """
    def __init__(self, backend, parser, scoring):
        self.backend, self.parser, self.scoring = backend, parser, scoring
        self.window = tuple(backend.config["evidence_window"])
        self.target = backend.config["direction_steering_layer"]
        if (not self.window or tuple(sorted(set(self.window))) != self.window
                or min(self.window) < 1 or self.window[-1] >= self.target
                or self.target > len(backend.layers)):
            raise ValueError("Expected valid one-based evidence layers before the target")
        if (not backend.config["commoncorr"]
                or backend.config["evidence_aggregation"] != "score_mean"
                or backend.config["injection_site"] != "post_attention_residual_pre_mlp_norm"):
            raise ValueError("This public calibration entry point uses the fixed CommonCorr protocol")
        self.active = None
        self.pair_answer = None
        self.pair_feature = None
        self.pair_captures = 0
        self.caption_forwards = 0
        self.pair_forwards = 0
        self.handles = []
        for index, layer in enumerate(backend.layers, 1):
            if index in self.window:
                attention = backend.attention(layer)
                self.handles.append(attention.register_forward_pre_hook(self._pre_attention, with_kwargs=True))
                self.handles.append(attention.register_forward_hook(self._capture_attention(index)))
            if index == self.target:
                self.handles.append(backend.norm(layer).register_forward_pre_hook(self._capture_pair))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _pre_attention(self, module, args, kwargs):
        if self.active is not None:
            kwargs["output_attentions"] = True
        return args, kwargs

    def _capture_attention(self, index):
        def capture(module, args, output):
            state = self.active
            if state is None:
                return
            weights = output[1]
            if weights is None:
                raise RuntimeError("Eager attention weights are required")
            images = state["images"].to(weights.device)
            record = {"a": [], "o": []}
            for role, nodes in (("a", state["attrs"]), ("o", state["objs"])):
                for node in nodes:
                    queries = torch.as_tensor(node["positions"], device=weights.device, dtype=torch.long)
                    values = weights[0].index_select(1, queries).index_select(2, images).mean((0, 1))
                    record[role].append(normalize(values).cpu())
            state["maps"][index] = record
            state["captures"] += 1
        return capture

    def _capture_pair(self, module, args):
        if self.pair_answer is not None:
            self.pair_feature = args[0][0, self.pair_answer].detach().float().cpu()
            self.pair_captures += 1
        return args

    @torch.no_grad()
    def pair_hidden(self, image, attribute, obj):
        phrase = f"{attribute} {obj}".strip()
        article = "an" if phrase[:1].lower() in "aeiou" else "a"
        body = self.scoring["prompt"].format(text=f"{article} {phrase}")
        inputs, _, _, _ = self.backend.prepare(image, body)
        self.pair_answer = len(inputs["input_ids"][0]) - 1
        self.pair_feature, self.pair_captures = None, 0
        try:
            self.pair_forwards += 1
            out = self.backend.model(**inputs, output_attentions=False,
                                     output_hidden_states=False, use_cache=False, return_dict=True)
            del out
        finally:
            self.pair_answer = None
        if self.pair_captures != 1 or self.pair_feature is None:
            raise RuntimeError("Pair representation was not captured exactly once at the target")
        value = self.pair_feature
        self.pair_feature = None
        if value.shape != (self.backend.hidden_size,) or not bool(torch.isfinite(value).all()):
            raise RuntimeError("Invalid pair representation")
        return value

    @torch.no_grad()
    def context(self, image, caption):
        inputs, _, positions, _ = self.backend.prepare(image, self.scoring["prompt"].format(text=caption))
        parsed = self.parser.extract(caption, include_counts=False, include_relations=False)
        attrs = [n for n in map_nodes(self.backend, inputs, caption,
                 parsed_nodes(parsed, ("attributes", "attribute_nodes")), positions) if n["mapped"]]
        objs = [n for n in map_nodes(self.backend, inputs, caption,
                parsed_nodes(parsed, ("objects", "object_nodes")), positions) if n["mapped"]]
        syntax = syntax_pairs(parsed, attrs, objs, caption)
        metadata = {"caption": caption, "attributes": [n["surface"] for n in attrs],
                    "objects": [n["surface"] for n in objs], "syntax_pairs": [list(p) for p in syntax],
                    "caption_label_used": False, "interventions": 0}
        if not attrs or not objs or not syntax:
            return [], {**metadata, "reason": "parser_or_mapping_unavailable", "raw_sign": 0,
                        "visual_objects": {}, "evidence_captures": 0, "forward_calls": 0}
        state = {"images": positions, "attrs": attrs, "objs": objs, "maps": {}, "captures": 0}
        self.active = state
        try:
            self.caption_forwards += 1
            out = self.backend.model(**inputs, output_attentions=True,
                                     output_hidden_states=False, use_cache=False, return_dict=True)
            del out
        finally:
            self.active = None
        if state["captures"] != len(self.window):
            raise RuntimeError("Evidence was not captured exactly once per selected layer")
        selected, _, _ = select_objects(state["maps"], attrs, objs, self.window)
        del inputs, state["maps"]
        cache, rows = {}, []
        pair_start = self.pair_forwards
        for edge_index, (a, o) in enumerate(syntax):
            if a not in selected:
                continue
            attribute, obj = attrs[a]["surface"], objs[o]["surface"]
            key = (attribute.lower().strip(), obj.lower().strip())
            if key not in cache:
                cache[key] = self.pair_hidden(image, attribute, obj)
            rows.append({"edge_index": edge_index, "attribute_index": a, "object_index": o,
                         "selected_object_index": selected[a], "pseudo_label": int(selected[a] == o),
                         "attribute": attribute, "object": obj, "feature": cache[key]})
        return rows, {**metadata, "reason": "eligible", "visual_objects": selected,
                      "raw_sign": binding_sign(attrs, objs, syntax, selected),
                      "evidence_captures": state["captures"],
                      "forward_calls": 1 + self.pair_forwards - pair_start}
