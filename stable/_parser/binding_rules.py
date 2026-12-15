from __future__ import annotations
import re
from copy import deepcopy
from typing import Any
from .binding_base import _BindingParserBase
QUANTIFIER_WORDS = {'no', 'some', 'many', 'few', 'several', 'both', 'all', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'}
VISUAL_PROPERTY_WORDS = {'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'gray', 'grey', 'silver', 'gold', 'golden', 'beige', 'tan', 'wood', 'wooden', 'metal', 'metallic', 'plastic', 'glass', 'stone', 'brick', 'leather', 'paper', 'cloth', 'fabric', 'ceramic', 'rubber', 'concrete', 'marble', 'steel', 'cotton', 'wool', 'denim', 'fur', 'snow', 'water'}
WEARABLE_NOUNS = {'beard', 'glasses', 'goggles', 'hat', 'helmet', 'tie', 'scarf', 'mask', 'necklace', 'earring', 'earrings', 'uniform'}

def _norm(value: Any) -> str:
    return str(value or '').strip().lower()

def _binding_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row.get('type'), row.get('attribute'), row.get('object'), tuple(row.get('attribute_char_span', [])), tuple(row.get('object_char_span', [])), row.get('edge_type'))

class _GeneralizedBindingParser(_BindingParserBase):
    VERSION = 'v5_backward_compatible_with_lexical_compounds'

    def __init__(self, *, version: int=3, use_gpu: bool=False):
        super().__init__(use_gpu=use_gpu)
        if version not in {0, 1, 2, 3}:
            raise ValueError(f'unsupported parser version: {version}')
        self.version = version

    @staticmethod
    def _typed_legacy_binding(row: dict[str, Any]) -> dict[str, Any]:
        out = deepcopy(row)
        rule = _norm(row.get('rule'))
        source = _norm(row.get('source'))
        attr = _norm(row.get('attribute'))
        if 'compound' in rule or 'compound' in source:
            if attr in VISUAL_PROPERTY_WORDS:
                (edge_type, active) = ('material_or_property', True)
            else:
                (edge_type, active) = ('lexical_compound', True)
        elif 'particip' in rule or 'state_action' in rule:
            (edge_type, active) = ('state_or_pose', True)
        else:
            (edge_type, active) = ('visual_attribute', True)
        out.update({'edge_type': edge_type, 'sign_active': active, 'added_by_version': 0})
        return out

    @staticmethod
    def _nearest_following_object(objects: list[dict[str, Any]], start: int, end: int, text: str, max_gap: int=4) -> dict[str, Any] | None:
        candidates = []
        for obj in objects:
            span = obj.get('char_span', [])
            if len(span) != 2 or span[0] < end:
                continue
            gap = text[end:span[0]]
            if len(gap) <= max_gap and (not re.search('[,.!?;:]', gap)):
                candidates.append(obj)
        return min(candidates, key=lambda row: row['char_span'][0]) if candidates else None

    @staticmethod
    def _nearest_preceding_person_object(objects: list[dict[str, Any]], position: int) -> dict[str, Any] | None:
        person_words = {'person', 'people', 'man', 'men', 'woman', 'women', 'boy', 'girl', 'child', 'children'}
        candidates = [obj for obj in objects if len(obj.get('char_span', [])) == 2 and obj['char_span'][1] <= position and (_norm(obj.get('text')) in person_words)]
        return max(candidates, key=lambda row: row['char_span'][1]) if candidates else None

    @staticmethod
    def _new_edge(*, attribute: str, obj: dict[str, Any], attr_span: list[int], edge_type: str, rule: str, sign_active: bool) -> dict[str, Any]:
        return {'type': 'attribute_object', 'attribute': attribute, 'object': obj.get('text', ''), 'attribute_char_span': attr_span, 'object_char_span': list(obj.get('char_span', [])), 'source': 'sugarcrepe_generalized_rules', 'rule': rule, 'edge_origin': 'typed_expansion', 'dependency_path': [], 'edge_confidence_tier': 'C_typed_expansion', 'edge_type': edge_type, 'sign_active': sign_active, 'added_by_version': int(rule.split('_v')[-1][0])}

    def _quantifier_edges(self, text: str, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        words = '|'.join(sorted(QUANTIFIER_WORDS, key=len, reverse=True))
        pattern = re.compile(f'\\b(?:{words}|\\d+)\\b', re.IGNORECASE)
        rows = []
        for match in pattern.finditer(text):
            obj = self._nearest_following_object(objects, match.start(), match.end(), text, max_gap=3)
            if obj is None:
                continue
            rows.append(self._new_edge(attribute=match.group(0).lower(), obj=obj, attr_span=[match.start(), match.end()], edge_type='quantifier', rule='quantifier_v1', sign_active=False))
        return rows

    def _hyphenated_edges(self, text: str, objects: list[dict[str, Any]], legacy_typed: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pattern = re.compile('(?<!\\w)[A-Za-z]+(?:-[A-Za-z]+)+(?!\\w)')
        rows = []
        for match in pattern.finditer(text):
            phrase = match.group(0).lower()
            if phrase in {'t-shirt'}:
                continue
            obj = self._nearest_following_object(objects, match.start(), match.end(), text, max_gap=3)
            if obj is None:
                constituent = []
                for edge in legacy_typed:
                    span = edge.get('attribute_char_span', [])
                    if len(span) == 2 and match.start() <= span[0] and (span[1] <= match.end()):
                        constituent.append(edge)
                if constituent:
                    edge = min(constituent, key=lambda row: row['attribute_char_span'][0])
                    target_span = edge.get('object_char_span', [])
                    obj = next((row for row in objects if row.get('char_span', []) == target_span), None)
            if obj is None:
                continue
            rows.append(self._new_edge(attribute=phrase, obj=obj, attr_span=[match.start(), match.end()], edge_type='compound_visual_attribute', rule='hyphenated_phrase_v2', sign_active=True))
        return rows

    def _contextual_property_edges(self, text: str, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        prop_pattern = re.compile('\\b(?:wearing|dressed\\s+in)\\s+(?P<prop>[A-Za-z-]+)\\b', re.IGNORECASE)
        for match in prop_pattern.finditer(text):
            obj = self._nearest_preceding_person_object(objects, match.start())
            if obj is None:
                continue
            (start, end) = match.span('prop')
            rows.append(self._new_edge(attribute=text[start:end].lower(), obj=obj, attr_span=[start, end], edge_type='wearing_property', rule='wearing_property_v3', sign_active=True))
        wearable_pattern = re.compile(f"\\bwith\\s+(?:a|an)?\\s*(?P<prop>{'|'.join(sorted(WEARABLE_NOUNS))})\\b", re.IGNORECASE)
        for match in wearable_pattern.finditer(text):
            obj = self._nearest_preceding_person_object(objects, match.start())
            if obj is None:
                continue
            (start, end) = match.span('prop')
            rows.append(self._new_edge(attribute=text[start:end].lower(), obj=obj, attr_span=[start, end], edge_type='wearable_property', rule='wearable_property_v3', sign_active=True))
        return rows

    def extract(self, text: str, **kwargs: Any) -> dict[str, Any]:
        result = super().extract(text, **kwargs)
        typed = [self._typed_legacy_binding(row) for row in result.get('bindings', []) if row.get('type') == 'attribute_object']
        objects = result.get('objects', [])
        if self.version >= 1:
            typed.extend(self._quantifier_edges(text, objects))
        if self.version >= 2:
            typed.extend(self._hyphenated_edges(text, objects, typed))
        if self.version >= 3:
            typed.extend(self._contextual_property_edges(text, objects))
        unique: list[dict[str, Any]] = []
        seen = set()
        for row in typed:
            key = _binding_key(row)
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
        result['typed_bindings'] = unique
        result['sign_active_bindings'] = [row for row in unique if row.get('sign_active')]
        result['parser_version'] = f'v{self.version}_backward_compatible_with_lexical_compounds'
        return result

class FinalV5BindingParser(_GeneralizedBindingParser):

    def __init__(self, *, use_gpu: bool=False):
        super().__init__(version=3, use_gpu=use_gpu)
