from dataclasses import dataclass, field
import torch
from .parser import syntax_pairs
from .token_mapping import parsed_nodes, map_nodes
from .visual_correspondence import EPS, normalize, select_objects, binding_sign

@dataclass
class State:
    answer: int
    images: torch.Tensor
    attrs: list
    objs: list
    syntax: list
    maps: dict = field(default_factory=dict)
    selected: dict = field(default_factory=dict)
    sign: int = 0
    reason: str = "selector_not_reached"
    injection_norm: float = 0.0
    captures: int = 0
    interventions: int = 0

class STABLE:
    """One image-caption forward, with evidence before residual steering."""
    def __init__(self, backend, parser, direction, scoring):
        self.backend, self.parser, self.scoring = backend, parser, scoring
        self.window = tuple(backend.config["evidence_window"])
        self.target = backend.config["direction_steering_layer"]
        self.strength, = backend.config["strengths"]
        if self.window[-1] >= self.target:
            raise ValueError("Evidence must precede the decision layer")
        self.direction = direction.float().to(backend.device)
        if self.direction.ndim != 1 or len(self.direction) != backend.hidden_size or not torch.isfinite(self.direction).all():
            raise ValueError("Invalid pretrained direction")
        self.active = None
        self.handles = []
        for index, layer in enumerate(backend.layers, 1):
            if index in self.window:
                self.handles.append(backend.attention(layer).register_forward_pre_hook(self._pre_attention, with_kwargs=True))
                self.handles.append(backend.attention(layer).register_forward_hook(self._capture(index)))
            if index == self.target:
                self.handles.append(backend.norm(layer).register_forward_pre_hook(self._intervene))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _pre_attention(self, module, args, kwargs):
        if self.active is not None:
            kwargs["output_attentions"] = True
        return args, kwargs

    def _capture(self, index):
        def capture(module, args, output):
            c = self.active
            if c is None:
                return
            weights = output[1]
            if weights is None:
                raise RuntimeError("Eager attention weights are required")
            images = c.images.to(weights.device)
            record = {"a": [], "o": []}
            for role, nodes in (("a", c.attrs), ("o", c.objs)):
                for node in nodes:
                    queries = torch.as_tensor(node["positions"], device=weights.device, dtype=torch.long)
                    values = weights[0].index_select(1, queries).index_select(2, images).mean((0, 1))
                    record[role].append(normalize(values).cpu())
            c.maps[index] = record
            c.captures += 1
            if index == self.window[-1]:
                c.selected, _, c.scores = select_objects(c.maps, c.attrs, c.objs, self.window)
                c.sign = binding_sign(c.attrs, c.objs, c.syntax, c.selected)
                c.reason = "syntax_agreement" if c.sign == 1 else "syntax_disagreement" if c.sign == -1 else "syntax_unavailable"
        return capture

    def _intervene(self, module, args):
        c = self.active
        if c is None or c.sign != 1:
            return args
        h = args[0]
        d = self.direction.to(h.device, h.dtype)
        hn, dn = h[0, c.answer].float().norm(), d.float().norm()
        if float(dn) <= float(1e-4 * hn + EPS):
            c.reason = "direction_below_norm_guard"
            return args
        injection = self.strength * c.sign * d * (hn.to(d.dtype) / (dn.to(d.dtype) + EPS))
        edited = h.clone()
        edited[0, c.answer] += injection
        c.injection_norm = float(injection.float().norm())
        c.interventions += 1
        return (edited, *args[1:])

    @torch.no_grad()
    def score(self, image, caption):
        inputs, rendered, positions, _ = self.backend.prepare(image, self.scoring["prompt"].format(text=caption))
        parsed = self.parser.extract(caption, include_counts=False, include_relations=False)
        attrs = [n for n in map_nodes(self.backend, inputs, caption, parsed_nodes(parsed, ("attributes", "attribute_nodes")), positions) if n["mapped"]]
        objs = [n for n in map_nodes(self.backend, inputs, caption, parsed_nodes(parsed, ("objects", "object_nodes")), positions) if n["mapped"]]
        syntax = syntax_pairs(parsed, attrs, objs, caption)
        c = State(len(inputs["input_ids"][0]) - 1, positions, attrs, objs, syntax)
        eligible = bool(attrs and objs and syntax)
        if not eligible:
            c.reason = "no_mapped_attributes" if not attrs else "no_mapped_objects" if not objs else "syntax_unavailable"
        self.active = c if eligible else None
        try:
            out = self.backend.model(**inputs, output_attentions=True, output_hidden_states=False,
                                     use_cache=False, return_dict=True)
        finally:
            self.active = None
        if eligible and c.captures != len(self.window):
            raise RuntimeError("Evidence was not captured exactly once per selected layer")
        if c.interventions > 1:
            raise RuntimeError("More than one intervention in a caption forward")
        scores = self.backend.score(out.logits, c.answer)
        return {**scores, "caption": caption, "attributes": [n["surface"] for n in attrs],
                "objects": [n["surface"] for n in objs], "syntax_pairs": [list(p) for p in syntax],
                "visual_objects": c.selected, "raw_sign": c.sign, "gate": int(c.sign == 1),
                "eligible": eligible, "steering_active": c.injection_norm > 0,
                "injection_norm": c.injection_norm, "reason": c.reason,
                "evidence_captures": c.captures, "interventions": c.interventions,
                "forward_calls": 1}
