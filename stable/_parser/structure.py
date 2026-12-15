from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Any, Iterable
import stanza
try:
    from stanza.pipeline.core import DownloadMethod
except Exception:
    DownloadMethod = None
COLOR_WORDS = {'black', 'white', 'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'gray', 'grey', 'silver', 'gold', 'golden', 'beige', 'tan', 'cyan', 'magenta', 'violet', 'turquoise', 'maroon', 'navy', 'teal', 'cream', 'blond', 'blonde', 'dark', 'light'}
SIZE_WORDS = {'big', 'large', 'small', 'tiny', 'little', 'huge', 'giant', 'short', 'tall', 'long', 'wide', 'narrow', 'thick', 'thin', 'massive', 'miniature', 'oversized', 'compact'}
SHAPE_WORDS = {'round', 'square', 'rectangular', 'triangular', 'circular', 'oval', 'flat', 'curved', 'straight'}
MATERIAL_WORDS = {'wood', 'wooden', 'metal', 'metallic', 'plastic', 'glass', 'stone', 'brick', 'leather', 'gold', 'silver', 'paper', 'cloth', 'fabric', 'ceramic', 'rubber', 'concrete', 'granite', 'marble', 'steel', 'iron', 'copper', 'cotton', 'wool', 'denim', 'fur', 'snow', 'water'}
PATTERN_WORDS = {'striped', 'dotted', 'spotted', 'checkered', 'plaid', 'patterned', 'plain', 'floral'}
STATE_WORDS = {'open', 'opened', 'closed', 'broken', 'parked', 'standing', 'sitting', 'crouched', 'lying', 'hanging', 'folded', 'bent', 'cut', 'cooked', 'grilled', 'fried', 'painted', 'covered', 'empty', 'full', 'dirty', 'clean', 'wet', 'dry', 'ripe', 'fresh', 'dead', 'alive'}
PROPERTY_NOUN_WORDS = MATERIAL_WORDS | {'color', 'colour'}
ATTRIBUTE_LEXICON = COLOR_WORDS | SIZE_WORDS | SHAPE_WORDS | MATERIAL_WORDS | PATTERN_WORDS | STATE_WORDS
SPATIAL_RELATIONS = {'on', 'in', 'inside', 'outside', 'under', 'below', 'above', 'over', 'behind', 'front', 'near', 'next', 'beside', 'between', 'among', 'around', 'through', 'across', 'against', 'left', 'right', 'top', 'bottom', 'beneath', 'within', 'along', 'by', 'with'}
COUNT_WORDS = {'zero': 0, 'one': 1, 'a': 1, 'an': 1, 'single': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
COMPOUND_DEPRELS = {'compound', 'flat', 'fixed', 'name'}
OBJECT_UPOS = {'NOUN', 'PROPN'}
OBJECT_CHILD_DEPRELS = {'obj', 'iobj'}

@dataclass(frozen=True)
class PhraseUnit:
    text: str
    head: str
    token_keys: tuple[tuple[int, int], ...]
    char_span: tuple[int, int]
    source: str
    unit_type: str
    head_key: tuple[int, int]

class PromptStructureExtractor:

    def __init__(self, *, use_gpu: bool=False):
        kwargs = {'lang': 'en', 'processors': 'tokenize,pos,lemma,depparse,ner', 'use_gpu': use_gpu, 'verbose': False}
        if DownloadMethod is not None:
            kwargs['download_method'] = DownloadMethod.REUSE_RESOURCES
        self.nlp = stanza.Pipeline(**kwargs)

    def extract(self, text: str, *, include_counts: bool=False, include_relations: bool=False, attention_mass: Any | None=None, attention_mass_threshold: float | None=None) -> dict[str, Any]:
        doc = self.nlp(text)
        words = self._collect_words(doc)
        word_by_key = {w['key']: w for w in words}
        children_by_head = self._children_by_head(words)
        objects = self._extract_objects(doc, text, words, word_by_key, children_by_head)
        object_by_head = {obj['_head_key']: obj for obj in objects}
        attributes = self._extract_attributes(words, children_by_head, object_by_head)
        self._attach_attention_mass(objects, attention_mass, attention_mass_threshold)
        self._attach_attention_mass(attributes, attention_mass, attention_mass_threshold)
        bindings = self._attribute_object_bindings(attributes, object_by_head)
        result: dict[str, Any] = {'objects': [self._strip_internal(obj) for obj in objects], 'attributes': [self._strip_internal(attr) for attr in attributes], 'bindings': self._dedupe_bindings(bindings)}
        if include_counts:
            counts = self._extract_counts(words)
            self._attach_attention_mass(counts, attention_mass, attention_mass_threshold)
            result['counts'] = [self._strip_internal(count) for count in counts]
            count_bindings = self._count_object_bindings(counts, words, object_by_head)
            result['bindings'].extend(self._dedupe_bindings(count_bindings))
        if include_relations:
            relations = self._extract_relations(words)
            self._attach_attention_mass(relations, attention_mass, attention_mass_threshold)
            result['relations'] = [self._strip_internal(rel) for rel in relations]
            relation_bindings = self._object_relation_object_bindings(relations, objects, words, word_by_key, object_by_head)
            result['bindings'].extend(self._dedupe_bindings(relation_bindings))
        result['bindings'] = self._dedupe_bindings(result['bindings'])
        return result

    @staticmethod
    def _strip_internal(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for (k, v) in row.items() if not k.startswith('_')}

    @staticmethod
    def _children_by_head(words: list[dict[str, Any]]) -> dict[tuple[int, int], list[dict[str, Any]]]:
        out: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for w in words:
            if w['head_key'] is not None:
                out.setdefault(w['head_key'], []).append(w)
        return out

    @staticmethod
    def _token_payload(w: dict[str, Any]) -> dict[str, Any]:
        return {'sent_id': w['sent_id'], 'id': w['id'], 'text': w['text'], 'lemma': w['lemma'], 'upos': w['upos'], 'xpos': w.get('xpos'), 'feats': w.get('feats'), 'deprel': w['deprel'], 'head': w['head'], 'char_span': [w['start'], w['end']]}

    @staticmethod
    def _norm_lemma(w: dict[str, Any]) -> str:
        lemma = (w.get('lemma') or w.get('text') or '').strip()
        if w.get('upos') == 'PROPN':
            return lemma
        return lemma.lower()

    def _collect_words(self, doc) -> list[dict[str, Any]]:
        words = []
        for (sent_idx, sent) in enumerate(doc.sentences):
            for word in sent.words:
                start = int(word.start_char) if word.start_char is not None else -1
                end = int(word.end_char) if word.end_char is not None else -1
                words.append({'sent_id': sent_idx, 'id': int(word.id), 'key': (sent_idx, int(word.id)), 'text': word.text, 'lemma': word.lemma or word.text, 'upos': word.upos, 'xpos': word.xpos, 'feats': word.feats, 'deprel': word.deprel, 'head': int(word.head), 'head_key': (sent_idx, int(word.head)) if int(word.head) != 0 else None, 'start': start, 'end': end})
        return words

    def _extract_objects(self, doc, text: str, words: list[dict[str, Any]], word_by_key: dict[tuple[int, int], dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        units: list[PhraseUnit] = []
        units.extend(self._ner_object_units(doc, text, words))
        units.extend(self._dependency_compound_units(words, children_by_head))
        units.extend(self._proper_sequence_units(words))
        units.extend(self._single_object_units(words))
        units = self._select_non_overlapping_units(units)
        objects = []
        seen: set[tuple[int, int, str]] = set()
        for unit in sorted(units, key=lambda u: (u.char_span[0], u.char_span[1], u.text)):
            key = (unit.head_key[0], unit.head_key[1], unit.text.lower())
            if key in seen:
                continue
            seen.add(key)
            token_rows = [word_by_key[k] for k in unit.token_keys if k in word_by_key]
            objects.append({'text': unit.text, 'head': unit.head, 'tokens': [self._token_payload(w) for w in token_rows], 'char_span': [unit.char_span[0], unit.char_span[1]], 'source': unit.source, 'unit_type': unit.unit_type, '_head_key': unit.head_key, '_token_keys': list(unit.token_keys)})
        return objects

    def _ner_object_units(self, doc, text: str, words: list[dict[str, Any]]) -> list[PhraseUnit]:
        out = []
        for ent in getattr(doc, 'ents', []) or []:
            start = int(ent.start_char)
            end = int(ent.end_char)
            seq = [w for w in words if w['start'] >= start and w['end'] <= end and (w['upos'] in OBJECT_UPOS)]
            if not seq:
                continue
            head = seq[-1]
            out.append(PhraseUnit(text=text[start:end], head=self._norm_lemma(head), token_keys=tuple((w['key'] for w in seq)), char_span=(start, end), source='stanza_ner', unit_type='named_entity_phrase', head_key=head['key']))
        return out

    def _dependency_compound_units(self, words: list[dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> list[PhraseUnit]:
        out = []
        for head in words:
            if head['upos'] not in OBJECT_UPOS:
                continue
            pieces = [head]
            for child in children_by_head.get(head['key'], []):
                if child['deprel'] not in COMPOUND_DEPRELS or child['upos'] not in OBJECT_UPOS:
                    continue
                if self._is_property_noun_modifier(child):
                    continue
                pieces.append(child)
            if len(pieces) < 2:
                continue
            pieces = sorted(pieces, key=lambda w: (w['start'], w['end']))
            text = ' '.join((self._norm_lemma(w) for w in pieces))
            out.append(PhraseUnit(text=text, head=self._norm_lemma(head), token_keys=tuple((w['key'] for w in pieces)), char_span=(min((w['start'] for w in pieces)), max((w['end'] for w in pieces))), source='stanza_depparse', unit_type='proper_noun_phrase' if all((w['upos'] == 'PROPN' for w in pieces)) else 'compound_noun_phrase', head_key=head['key']))
        return out

    def _proper_sequence_units(self, words: list[dict[str, Any]]) -> list[PhraseUnit]:
        out = []
        i = 0
        while i < len(words):
            if words[i]['upos'] != 'PROPN':
                i += 1
                continue
            seq = [words[i]]
            j = i + 1
            while j < len(words) and words[j]['upos'] == 'PROPN' and (words[j]['sent_id'] == words[i]['sent_id']):
                gap = words[j]['start'] - seq[-1]['end']
                if gap < 0 or gap > 3:
                    break
                seq.append(words[j])
                j += 1
            if len(seq) >= 2:
                head = seq[-1]
                out.append(PhraseUnit(text=' '.join((w['text'] for w in seq)), head=self._norm_lemma(head), token_keys=tuple((w['key'] for w in seq)), char_span=(seq[0]['start'], seq[-1]['end']), source='proper_sequence', unit_type='proper_noun_phrase', head_key=head['key']))
            i = j
        return out

    def _single_object_units(self, words: list[dict[str, Any]]) -> list[PhraseUnit]:
        out = []
        for w in words:
            if w['upos'] not in OBJECT_UPOS:
                continue
            if self._is_property_noun_modifier(w):
                continue
            out.append(PhraseUnit(text=self._norm_lemma(w), head=self._norm_lemma(w), token_keys=(w['key'],), char_span=(w['start'], w['end']), source='single_word_fallback', unit_type='single_propn' if w['upos'] == 'PROPN' else 'single_noun', head_key=w['key']))
        return out

    @staticmethod
    def _select_non_overlapping_units(units: list[PhraseUnit]) -> list[PhraseUnit]:
        priority = {'named_entity_phrase': 0, 'proper_noun_phrase': 1, 'compound_noun_phrase': 2, 'single_propn': 3, 'single_noun': 4}
        selected = []
        occupied: set[tuple[int, int]] = set()
        for unit in sorted(units, key=lambda u: (priority.get(u.unit_type, 99), -len(u.token_keys), u.char_span[0])):
            if any((k in occupied for k in unit.token_keys)):
                continue
            selected.append(unit)
            occupied.update(unit.token_keys)
        return selected

    def _extract_attributes(self, words: list[dict[str, Any]], children_by_head: dict[tuple[int, int], list[dict[str, Any]]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, Any]]:
        attrs = []
        seen: set[tuple[tuple[int, int], tuple[int, int], str]] = set()
        for w in words:
            attr_kind = self._modifier_attribute_kind(w, children_by_head)
            if attr_kind is None:
                continue
            obj = object_by_head.get(w.get('head_key'))
            if obj is None:
                continue
            key = (w['key'], obj['_head_key'], attr_kind)
            if key in seen:
                continue
            seen.add(key)
            attrs.append(self._attribute_row(w, attr_kind, obj['_head_key'], source='modifier_dependency'))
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
            key = (pred['key'], subject['_head_key'], attr_kind)
            if key in seen:
                continue
            seen.add(key)
            attrs.append(self._attribute_row(pred, attr_kind, subject['_head_key'], source='copular_predicate'))
        return sorted(attrs, key=lambda r: (r['char_span'][0], r['char_span'][1], r['text']))

    def _attribute_row(self, w: dict[str, Any], attr_kind: str, object_head_key: tuple[int, int], *, source: str) -> dict[str, Any]:
        text = self._norm_lemma(w)
        return {'text': text, 'subtype': self._attribute_subtype(text, attr_kind), 'tokens': [self._token_payload(w)], 'char_span': [w['start'], w['end']], 'source': source, 'rule': attr_kind, '_token_key': w['key'], '_object_head_key': object_head_key}

    def _modifier_attribute_kind(self, w: dict[str, Any], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> str | None:
        if w['upos'] == 'ADJ' and w['deprel'] == 'amod':
            return 'adj_amod'
        if self._is_property_noun_modifier(w):
            return 'property_noun_modifier'
        if self._is_participial_modifier(w, children_by_head):
            return 'participial_modifier'
        return None

    def _predicate_attribute_kind(self, w: dict[str, Any], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> str | None:
        children = children_by_head.get(w['key'], [])
        if not any((child['deprel'] == 'cop' for child in children)):
            return None
        if not any((child['deprel'] in {'nsubj', 'nsubj:pass'} for child in children)):
            return None
        lemma = self._norm_lemma(w)
        if w['upos'] == 'ADJ':
            return 'adj_copular_predicate'
        if w['upos'] == 'NOUN' and lemma in ATTRIBUTE_LEXICON:
            return 'property_noun_copular_predicate'
        if self._is_participle_word(w) and (not self._has_object_dependent(w, children_by_head)):
            return 'participial_copular_predicate'
        return None

    def _is_property_noun_modifier(self, w: dict[str, Any]) -> bool:
        return w['upos'] == 'NOUN' and w['deprel'] in {'compound', 'nmod'} and (self._norm_lemma(w) in PROPERTY_NOUN_WORDS)

    def _is_participial_modifier(self, w: dict[str, Any], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> bool:
        if w['upos'] != 'VERB':
            return False
        if w['deprel'] not in {'amod', 'acl'}:
            return False
        if not self._is_participle_word(w):
            return False
        if self._has_object_dependent(w, children_by_head):
            return False
        return True

    def _is_participle_word(self, w: dict[str, Any]) -> bool:
        feats = w.get('feats') or ''
        xpos = w.get('xpos') or ''
        lemma = self._norm_lemma(w)
        return 'VerbForm=Part' in feats or xpos in {'VBG', 'VBN'} or lemma in STATE_WORDS

    @staticmethod
    def _has_object_dependent(w: dict[str, Any], children_by_head: dict[tuple[int, int], list[dict[str, Any]]]) -> bool:
        return any((child['deprel'] in OBJECT_CHILD_DEPRELS for child in children_by_head.get(w['key'], [])))

    @staticmethod
    def _attribute_subtype(text: str, attr_kind: str) -> str:
        if text in COLOR_WORDS:
            return 'color'
        if text in SIZE_WORDS:
            return 'size'
        if text in SHAPE_WORDS:
            return 'shape'
        if text in MATERIAL_WORDS:
            return 'material'
        if text in PATTERN_WORDS:
            return 'pattern'
        if attr_kind.startswith('participial') or text in STATE_WORDS:
            return 'state'
        return 'other'

    def _attribute_object_bindings(self, attributes: list[dict[str, Any]], object_by_head: dict[tuple[int, int], dict[str, Any]]) -> list[dict[str, str]]:
        bindings = []
        for attr in attributes:
            obj = object_by_head.get(attr.get('_object_head_key'))
            if obj is None:
                continue
            row: dict[str, Any] = {'type': 'attribute_object', 'attribute': attr['text'], 'object': obj['text']}
            if 'image_attention_mass' in attr:
                row['attribute_image_attention_mass'] = attr['image_attention_mass']
            if 'image_attention_mass' in obj:
                row['object_image_attention_mass'] = obj['image_attention_mass']
            bindings.append(row)
        return bindings

    def _extract_counts(self, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
        counts = []
        seen = set()
        for w in words:
            value = self._count_value(w)
            if value is None:
                continue
            text = self._norm_lemma(w)
            key = (text, w['start'], w['end'])
            if key in seen:
                continue
            seen.add(key)
            counts.append({'text': text, 'value': value, 'tokens': [self._token_payload(w)], 'char_span': [w['start'], w['end']], '_token_key': w['key'], '_head_key': w['head_key']})
        return counts

    @staticmethod
    def _count_value(w: dict[str, Any]) -> int | None:
        text = (w.get('lemma') or w.get('text') or '').lower()
        raw = (w.get('text') or '').lower()
        if raw.isdigit():
            return int(raw)
        if text in COUNT_WORDS and (w['deprel'] == 'nummod' or w['upos'] in {'NUM', 'DET', 'ADJ'}):
            return COUNT_WORDS[text]
        return None

    def _count_object_bindings(self, counts, words, object_by_head) -> list[dict[str, str]]:
        bindings = []
        for count in counts:
            obj = object_by_head.get(count.get('_head_key'))
            if obj is None:
                count_word = self._word_for_key(words, count['_token_key'])
                obj = self._nearest_object_to_right(count_word, list(object_by_head.values()))
            if obj is None:
                continue
            bindings.append({'type': 'count_object', 'count': count['text'], 'object': obj['text']})
        return bindings

    def _extract_relations(self, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rels = []
        seen = set()
        for w in words:
            text = self._norm_lemma(w)
            is_spatial_word = text in SPATIAL_RELATIONS
            is_relation_pos = w['upos'] in {'ADP', 'SCONJ'} and w['deprel'] in {'case', 'mark', 'advmod', 'obl', 'nmod'}
            if not (is_spatial_word or is_relation_pos):
                continue
            key = (text, w['start'], w['end'])
            if key in seen:
                continue
            seen.add(key)
            rels.append({'text': text, 'subtype': 'spatial' if is_spatial_word else 'other', 'tokens': [self._token_payload(w)], 'char_span': [w['start'], w['end']], '_token_key': w['key'], '_head_key': w['head_key']})
        return rels

    def _object_relation_object_bindings(self, relations, objects, words, word_by_key, object_by_head) -> list[dict[str, str]]:
        bindings = []
        for rel in relations:
            rel_word = self._word_for_key(words, rel['_token_key'])
            if rel_word is None:
                continue
            rel_object = object_by_head.get(rel_word.get('head_key')) or self._nearest_object_to_right(rel_word, objects)
            if rel_object is None:
                continue
            rel_obj_head_word = word_by_key.get(rel_object['_head_key'])
            subject = None
            if rel_obj_head_word is not None and rel_obj_head_word.get('head_key') in object_by_head:
                subject = object_by_head[rel_obj_head_word['head_key']]
            if subject is None and rel_obj_head_word is not None:
                governor = word_by_key.get(rel_obj_head_word.get('head_key'))
                if governor is not None:
                    subject = self._nominal_subject_object(governor, words, object_by_head)
            if subject is None:
                subject = self._nearest_object_to_left(rel_word, objects)
            if subject is None or subject['text'] == rel_object['text']:
                continue
            bindings.append({'type': 'object_relation_object', 'subject': subject['text'], 'relation': rel['text'], 'object': rel_object['text']})
        return bindings

    @staticmethod
    def _word_for_key(words: list[dict[str, Any]], key: tuple[int, int] | None) -> dict[str, Any] | None:
        if key is None:
            return None
        for w in words:
            if w['key'] == key:
                return w
        return None

    def _nominal_subject_object(self, governor: dict[str, Any], words: list[dict[str, Any]], object_by_head) -> dict[str, Any] | None:
        for w in words:
            if w.get('head_key') == governor['key'] and w['deprel'] in {'nsubj', 'nsubj:pass', 'csubj'}:
                if w['key'] in object_by_head:
                    return object_by_head[w['key']]
        return object_by_head.get(governor['key'])

    @staticmethod
    def _nearest_object_to_right(word: dict[str, Any] | None, objects: list[dict[str, Any]]) -> dict[str, Any] | None:
        if word is None:
            return None
        candidates = [obj for obj in objects if obj['char_span'][0] >= word['end']]
        return min(candidates, key=lambda obj: obj['char_span'][0] - word['end']) if candidates else None

    @staticmethod
    def _nearest_object_to_left(word: dict[str, Any] | None, objects: list[dict[str, Any]]) -> dict[str, Any] | None:
        if word is None:
            return None
        candidates = [obj for obj in objects if obj['char_span'][1] <= word['start']]
        return max(candidates, key=lambda obj: obj['char_span'][1]) if candidates else None

    @staticmethod
    def _dedupe_bindings(bindings: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        seen = set()
        for row in bindings:
            key = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
        return out

    @staticmethod
    def _attach_attention_mass(rows: list[dict[str, Any]], attention_mass: Any | None, threshold: float | None) -> None:
        if attention_mass is None:
            return
        entries = attention_mass
        if isinstance(attention_mass, dict):
            if 'entries' in attention_mass:
                entries = attention_mass['entries']
            elif 'spans' in attention_mass:
                entries = attention_mass['spans']
            else:
                entries = []
        if not isinstance(entries, list):
            return
        for row in rows:
            span = row.get('char_span') or [-1, -1]
            best = None
            best_overlap = 0
            for item in entries:
                item_span = item.get('char_span') or [item.get('start'), item.get('end')]
                if item_span[0] is None or item_span[1] is None:
                    continue
                overlap = max(0, min(span[1], int(item_span[1])) - max(span[0], int(item_span[0])))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best = item
            if best is not None and best_overlap > 0:
                mass = best.get('mass', best.get('image_attention_mass'))
                if mass is not None:
                    row['image_attention_mass'] = float(mass)
                    if threshold is not None:
                        row['use_for_attention_filtered_method'] = bool(float(mass) >= threshold)
