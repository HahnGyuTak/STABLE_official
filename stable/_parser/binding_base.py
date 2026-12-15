from __future__ import annotations
from collections import defaultdict
from typing import Any
from .compound_heads import CompoundHeadResolvingPromptStructureExtractor

class _BindingParserBase(CompoundHeadResolvingPromptStructureExtractor):
    DIRECT_TIER = 'A_direct'
    RESOLVED_TIER = 'B_resolved'
    EXPANDED_TIER = 'B_subtree_expanded'
    CLAUSAL_RELATIONS = {'acl', 'acl:relcl', 'xcomp'}

    def _extract_objects(self, doc, text, words, word_by_key, children_by_head):
        objects = super()._extract_objects(doc, text, words, word_by_key, children_by_head)
        filtered = []
        for obj in objects:
            word = word_by_key.get(obj.get('_head_key'))
            surface = str(word.get('text', '')).lower() if word is not None else ''
            is_nominalized_participle_modifier = bool(word is not None and word.get('upos') == 'NOUN' and (word.get('deprel') == 'amod') and surface.endswith(('ing', 'ed')) and (word.get('head_key') in word_by_key) and (word_by_key[word['head_key']].get('upos') in {'NOUN', 'PROPN'}))
            if not is_nominalized_participle_modifier:
                filtered.append(obj)
        return filtered

    def extract(self, text: str, **kwargs: Any) -> dict[str, Any]:
        result = super().extract(text, **kwargs)
        grouped: dict[tuple[str, tuple[int, int]], dict[str, Any]] = {}
        for binding in result.get('bindings', []):
            if binding.get('type') != 'attribute_object':
                continue
            obj_span = tuple(binding.get('object_char_span', [-1, -1]))
            key = (str(binding.get('object', '')), obj_span)
            row = grouped.setdefault(key, {'object': binding.get('object', ''), 'object_char_span': list(obj_span), 'modifiers': []})
            row['modifiers'].append({'attribute': binding.get('attribute', ''), 'attribute_char_span': binding.get('attribute_char_span', []), 'source': binding.get('source', ''), 'rule': binding.get('rule', ''), 'edge_origin': binding.get('edge_origin', ''), 'dependency_path': binding.get('dependency_path', []), 'edge_confidence_tier': binding.get('edge_confidence_tier', '')})
        result['modifier_subtrees'] = sorted(grouped.values(), key=lambda row: (row['object_char_span'][0], row['object_char_span'][1]))
        return result

    def _extract_attributes(self, words: list[dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, Any]]:
        attrs = super()._extract_attributes(words, children_by_head, object_by_head)
        word_by_key = {word['key']: word for word in words}
        seen = {(attr.get('_token_key'), attr.get('_object_head_key')) for attr in attrs}
        for attr in attrs:
            origin = str(attr.get('edge_origin', ''))
            attr['edge_confidence_tier'] = self.RESOLVED_TIER if origin.startswith('resolved_') else self.DIRECT_TIER
        for word in words:
            if any((word['key'] == attr.get('_token_key') for attr in attrs)):
                continue
            resolved = self._expanded_attribute_target(word, word_by_key, children_by_head, object_by_head)
            if resolved is None:
                continue
            (object_head_key, attr_kind, path) = resolved
            key = (word['key'], object_head_key)
            if key in seen:
                continue
            seen.add(key)
            row = self._attribute_row(word, attr_kind, object_head_key, source='hybrid_modifier_subtree_expansion')
            if attr_kind == 'participial_fragment_modifier':
                row['text'] = str(word.get('text', row['text'])).lower()
            row['edge_origin'] = 'subtree_expanded_modifier'
            row['dependency_path'] = path
            row['edge_confidence_tier'] = self.EXPANDED_TIER
            attrs.append(row)
        return sorted(attrs, key=lambda row: (row['char_span'][0], row['char_span'][1], row['text']))

    def _expanded_attribute_target(self, word: dict[str, Any], word_by_key: dict[tuple[int, int], dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> tuple[tuple[int, int], str, list[dict[str, str]]] | None:
        if word.get('deprel') == 'conj' and self._is_attribute_like(word, children_by_head):
            anchor = word_by_key.get(word.get('head_key'))
            path = [self._path_hop(word, anchor)]
            visited: set[tuple[int, int]] = set()
            while anchor is not None and anchor['key'] not in visited:
                visited.add(anchor['key'])
                if self._is_attribute_like(anchor, children_by_head):
                    (object_key, hops) = self._resolve_object_head_key(anchor.get('head_key'), word_by_key, object_by_head)
                    if object_key is not None:
                        return (object_key, self._expanded_kind(word, 'conj'), path + hops)
                if anchor.get('deprel') != 'conj':
                    break
                nxt = word_by_key.get(anchor.get('head_key'))
                path.append(self._path_hop(anchor, nxt))
                anchor = nxt
        deprel = str(word.get('deprel', ''))
        if self._is_attribute_like(word, children_by_head) and deprel in self.CLAUSAL_RELATIONS:
            head = word_by_key.get(word.get('head_key'))
            if word.get('head_key') in object_by_head:
                return (word['head_key'], self._expanded_kind(word, 'clausal'), [self._path_hop(word, head)])
        if self._is_attribute_like(word, children_by_head):
            for child in children_by_head.get(word['key'], []):
                if child.get('deprel') not in {'nsubj', 'nsubj:pass'}:
                    continue
                if child['key'] in object_by_head:
                    return (child['key'], self._expanded_kind(word, 'predicate'), [self._path_hop(word, child)])
        surface = str(word.get('text', '')).lower()
        if word.get('key') not in object_by_head and word.get('upos') in {'ADJ', 'VERB', 'AUX', 'NOUN'} and surface.endswith(('ing', 'ed')):
            boundary = max([int(token['end']) for token in word_by_key.values() if int(token['end']) <= int(word['start']) and str(token.get('text', '')).lower() in {'and', ',', ';'}] or [-1])
            left_objects = [obj for obj in object_by_head.values() if boundary <= int(obj['char_span'][0]) and int(obj['char_span'][1]) <= int(word['start'])]
            right_objects = [obj for obj in object_by_head.values() if int(obj['char_span'][0]) >= int(word['end']) and (not any((int(word['end']) <= int(token['start']) < int(obj['char_span'][0]) and str(token.get('text', '')).lower() in {'and', ',', ';'} for token in word_by_key.values())))]
            if not left_objects and right_objects:
                target = min(right_objects, key=lambda obj: int(obj['char_span'][0]))
                return (target['_head_key'], 'participial_fragment_modifier', [{'token': surface, 'deprel': str(word.get('deprel', '')), 'head': str(target.get('text', ''))}])
        return None

    def _is_attribute_like(self, word: dict[str, Any], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> bool:
        if word.get('upos') == 'ADJ':
            return True
        if word.get('upos') == 'NOUN' and self._is_property_noun_modifier(word):
            return True
        return bool(self._is_participle_word(word) and (not self._has_object_dependent(word, children_by_head)))

    def _expanded_kind(self, word: dict[str, Any], route: str) -> str:
        if self._is_participle_word(word):
            return f'participial_{route}_modifier'
        if word.get('upos') == 'NOUN':
            return f'property_noun_{route}_modifier'
        return f'adj_{route}_modifier'

    def _path_hop(self, word: dict[str, Any], head: dict[str, Any] | None) -> dict[str, str]:
        return {'token': self._norm_lemma(word), 'deprel': str(word.get('deprel', '')), 'head': self._norm_lemma(head) if head is not None else ''}

    def _attribute_object_bindings(self, attributes: list[dict[str, Any]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, Any]]:
        bindings: list[dict[str, Any]] = []
        for attr in attributes:
            obj = object_by_head.get(attr.get('_object_head_key'))
            if obj is None:
                continue
            bindings.append({'type': 'attribute_object', 'attribute': attr['text'], 'object': obj['text'], 'attribute_char_span': attr.get('char_span', []), 'object_char_span': obj.get('char_span', []), 'source': attr.get('source', ''), 'rule': attr.get('rule', ''), 'edge_origin': attr.get('edge_origin', ''), 'dependency_path': attr.get('dependency_path', []), 'edge_confidence_tier': attr.get('edge_confidence_tier', self.DIRECT_TIER)})
        return bindings
