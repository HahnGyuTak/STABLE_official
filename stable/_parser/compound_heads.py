from __future__ import annotations
from typing import Any
from .structure import COMPOUND_DEPRELS, OBJECT_UPOS, PhraseUnit, PromptStructureExtractor

class CompoundHeadResolvingPromptStructureExtractor(PromptStructureExtractor):
    STATE_ACTION_LEMMAS = {'play', 'sit', 'stand'}

    def _extract_objects(self, doc, text: str, words: list[dict[str, Any]], word_by_key: dict[tuple[int, int], dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        units: list[PhraseUnit] = []
        for word in words:
            if word['upos'] not in OBJECT_UPOS:
                continue
            if word['deprel'] in COMPOUND_DEPRELS:
                continue
            if self._is_property_noun_modifier(word):
                continue
            units.append(PhraseUnit(text=self._norm_lemma(word), head=self._norm_lemma(word), token_keys=(word['key'],), char_span=(word['start'], word['end']), source='final_nominal_head', unit_type='single_propn' if word['upos'] == 'PROPN' else 'single_noun', head_key=word['key']))
        objects = []
        for unit in sorted(units, key=lambda u: (u.char_span[0], u.char_span[1], u.text)):
            token_rows = [word_by_key[k] for k in unit.token_keys if k in word_by_key]
            objects.append({'text': unit.text, 'head': unit.head, 'tokens': [self._token_payload(w) for w in token_rows], 'char_span': [unit.char_span[0], unit.char_span[1]], 'source': unit.source, 'unit_type': unit.unit_type, '_head_key': unit.head_key, '_token_keys': list(unit.token_keys)})
        return objects

    def _resolve_object_head_key(self, start_key: tuple[int, int] | None, word_by_key: dict[tuple[int, int], dict[str, Any]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> tuple[tuple[int, int] | None, list[dict[str, str]]]:
        current = start_key
        path: list[dict[str, str]] = []
        seen: set[tuple[int, int]] = set()
        while current is not None and current not in seen:
            seen.add(current)
            if current in object_by_head:
                return (current, path)
            word = word_by_key.get(current)
            if word is None or word.get('deprel') not in COMPOUND_DEPRELS:
                return (None, path)
            next_key = word.get('head_key')
            path.append({'token': self._norm_lemma(word), 'deprel': str(word.get('deprel', '')), 'head': self._norm_lemma(word_by_key[next_key]) if next_key in word_by_key else ''})
            current = next_key
        return (None, path)

    def _extract_attributes(self, words: list[dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, Any]]:
        word_by_key = {word['key']: word for word in words}
        attrs: list[dict[str, Any]] = []
        seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for word in words:
            is_universal_compound = word['upos'] in OBJECT_UPOS and word['deprel'] in COMPOUND_DEPRELS
            lemma = self._norm_lemma(word)
            is_state_nominal_amod = word['upos'] in OBJECT_UPOS and word['deprel'] == 'amod' and (lemma in self.STATE_ACTION_LEMMAS)
            is_state_action_fragment = word['upos'] in {'VERB', 'AUX'} and lemma in self.STATE_ACTION_LEMMAS and str(word.get('text', '')).lower().endswith('ing')
            is_universal_state_action = is_state_nominal_amod or is_state_action_fragment
            attr_kind = 'universal_compound_modifier' if is_universal_compound else 'state_action_modifier' if is_universal_state_action else self._modifier_attribute_kind(word, children_by_head)
            if attr_kind is None:
                continue
            if is_state_action_fragment:
                adjacent_objects = [obj for obj in object_by_head.values() if 0 <= obj['char_span'][0] - word['end'] <= 3]
                target = min(adjacent_objects, key=lambda obj: obj['char_span'][0]) if adjacent_objects else None
                object_head_key = target['_head_key'] if target is not None else None
                hops = [{'token': lemma, 'deprel': str(word.get('deprel', '')), 'head': target['text'] if target is not None else ''}]
            else:
                (object_head_key, hops) = self._resolve_object_head_key(word.get('head_key'), word_by_key, object_by_head)
            if object_head_key is None:
                continue
            key = (word['key'], object_head_key)
            if key in seen:
                continue
            seen.add(key)
            resolved = bool(hops)
            row = self._attribute_row(word, attr_kind, object_head_key, source='universal_compound_modifier' if is_universal_compound else 'state_action_modifier' if is_universal_state_action else 'modifier_dependency_compound_head_resolved' if resolved else 'modifier_dependency')
            if is_universal_state_action:
                row['text'] = str(word.get('text', lemma)).lower()
            row['edge_origin'] = 'universal_compound' if is_universal_compound else 'state_action_modifier' if is_universal_state_action else 'resolved_adjective_or_property' if resolved else 'direct_attribute'
            row['dependency_path'] = hops
            attrs.append(row)
        for pred in words:
            attr_kind = self._predicate_attribute_kind(pred, children_by_head)
            if attr_kind is None:
                continue
            subject = None
            for child in children_by_head.get(pred['key'], []):
                if child['deprel'] in {'nsubj', 'nsubj:pass'} and child['key'] in object_by_head:
                    subject = object_by_head[child['key']]
                    break
            if subject is None:
                continue
            key = (pred['key'], subject['_head_key'])
            if key in seen:
                continue
            seen.add(key)
            row = self._attribute_row(pred, attr_kind, subject['_head_key'], source='copular_predicate')
            row['edge_origin'] = 'copular_predicate'
            row['dependency_path'] = []
            attrs.append(row)
        return sorted(attrs, key=lambda row: (row['char_span'][0], row['char_span'][1], row['text']))

    def _attribute_object_bindings(self, attributes: list[dict[str, Any]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, Any]]:
        bindings: list[dict[str, Any]] = []
        for attr in attributes:
            obj = object_by_head.get(attr.get('_object_head_key'))
            if obj is None:
                continue
            bindings.append({'type': 'attribute_object', 'attribute': attr['text'], 'object': obj['text'], 'source': attr.get('source', ''), 'rule': attr.get('rule', ''), 'edge_origin': attr.get('edge_origin', ''), 'dependency_path': attr.get('dependency_path', [])})
        return bindings
