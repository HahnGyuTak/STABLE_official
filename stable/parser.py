from __future__ import annotations
from ._parser.binding_rules import FinalV5BindingParser
from .token_mapping import map_binding

class BindingParser:
    """Final Stanza rules with sign-active attributes and all object candidates."""
    def __init__(self):
        self.parser = FinalV5BindingParser(use_gpu=False)

    @staticmethod
    def _span(row, role):
        value = row.get(f"{role}_char_span", row.get("char_span"))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return int(value[0]), int(value[1])
        return None

    def extract(self, caption, **kwargs):
        parsed = self.parser.extract(caption, **kwargs)
        active = [dict(row) for row in parsed.get("sign_active_bindings", [])]
        objects = [dict(row) for row in parsed.get("objects", [])]
        by_span = {self._span(row, "attribute"): dict(row)
                   for row in parsed.get("attributes", [])
                   if self._span(row, "attribute") is not None}
        attrs, seen = [], set()
        for edge in active:
            span = self._span(edge, "attribute")
            if span is not None and span not in seen:
                attrs.append(by_span.get(span, {
                    "text": edge.get("attribute", ""), "char_span": list(span),
                    "tokens": [], "source": edge.get("source", "typed_binding")}))
                seen.add(span)
        parsed["attributes"], parsed["objects"], parsed["bindings"] = attrs, objects, active
        return parsed

def syntax_pairs(parsed, attrs, objs, caption):
    pairs = []
    for binding in parsed.get("bindings", []):
        a = map_binding(binding, "attribute", attrs, caption)
        o = map_binding(binding, "object", objs, caption)
        if a is not None and o is not None:
            pairs.append((int(a), int(o)))
    return list(dict.fromkeys(pairs))
