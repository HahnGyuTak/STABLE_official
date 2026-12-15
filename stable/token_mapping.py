from __future__ import annotations
import re
from typing import Any

def norm_text(x):
    return re.sub('[^a-z0-9]+', ' ', str(x or '').lower()).strip()

def node_layers(node):
    out = [node]
    value = node.get('node') if isinstance(node, dict) else None
    while isinstance(value, dict) and value not in out:
        out.append(value)
        value = value.get('node')
    return out

def valid_span(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        (a, b) = (int(value[0]), int(value[1]))
        return (a, b) if a >= 0 and b > a else None
    return None

def node_span(node):
    for x in node_layers(node):
        s = valid_span(x.get('char_span') or x.get('span'))
        if s:
            return s
    return None

def node_surface(node):
    for x in node_layers(node):
        for key in ('surface_text', 'surface', 'text'):
            if x.get(key):
                return str(x[key])
    return ''

def node_lemma(node):
    for x in reversed(node_layers(node)):
        if x.get('lemma'):
            return str(x['lemma'])
        if x.get('text'):
            return str(x['text'])
    return ''

def parsed_nodes(parsed, names):
    for name in names:
        value = parsed.get(name)
        if isinstance(value, list):
            return value
    return []

def find_hits(full, candidates, lo, hi):
    hits = []
    for candidate in candidates:
        if not candidate:
            continue
        for start in range(lo, hi - len(candidate) + 1):
            if full[start:start + len(candidate)] == candidate:
                hits.append(list(range(start, start + len(candidate))))
    unique = []
    for h in sorted(hits):
        if h not in unique:
            unique.append(h)
    return unique

def map_nodes(backend, inputs, caption, nodes, image_positions):
    full = inputs['input_ids'][0].detach().cpu().tolist()
    lo = int(image_positions.max()) + 1; hi = len(full)
    used = set(); mapped = []
    ordered = sorted(enumerate(nodes), key=lambda x: node_span(x[1]) or (10**9, 10**9))
    occurrence_seen = {}
    for original_index, node in ordered:
        surface, lemma, span = node_surface(node), node_lemma(node), node_span(node)
        original = caption[span[0]:span[1]] if span and span[1] <= len(caption) else ''

        def available_hits(value):
            variants = []
            for candidate in (value, ' ' + value):
                ids = backend.tokenizer.encode(candidate, add_special_tokens=False)
                if ids and ids not in variants: variants.append(ids)
            return [h for h in find_hits(full, variants, lo, hi) if not any(p in used for p in h)]

        positions = None; method = 'no_op'
        if original:
            key = ('span_surface', norm_text(original))
            rank = occurrence_seen.get(key, 0); occurrence_seen[key] = rank + 1
            available = available_hits(original)
            positions = available[rank] if rank < len(available) else (available[0] if len(available) == 1 else None)
            if positions is not None: method = 'exact_char_span_occurrence'
        if positions is None and surface:
            key = ('parser_surface', norm_text(surface))
            rank = occurrence_seen.get(key, 0); occurrence_seen[key] = rank + 1
            available = available_hits(surface)
            positions = available[rank] if rank < len(available) else (available[0] if len(available) == 1 else None)
            if positions is not None: method = 'original_surface'
        if positions is None and lemma and norm_text(lemma) != key:
            available = available_hits(lemma)
            positions = available[0] if len(available) == 1 else None; method = 'unique_lemma'
        if positions: used.update(positions)
        mapped.append((original_index, {'surface': original or surface, 'lemma': lemma, 'char_span': span,
                                        'positions': positions or [], 'mapped': positions is not None,
                                        'mapping_method': method if positions else 'no_op', 'node': node}))
    return [x[1] for x in sorted(mapped)]

def binding_value(binding, role):
    return str(binding.get(role) or binding.get(f'{role}_text') or binding.get(f'{role}_surface') or '')

def map_binding(binding, role, nodes, caption):
    span = valid_span(binding.get(f'{role}_char_span'))
    if span:
        hits = [i for (i, n) in enumerate(nodes) if n['char_span'] == span]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None
    surface = caption[span[0]:span[1]] if span else binding_value(binding, role)
    hits = [i for (i, n) in enumerate(nodes) if norm_text(n['surface']) == norm_text(surface)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return None
    lemma = norm_text(binding_value(binding, role))
    hits = [i for (i, n) in enumerate(nodes) if norm_text(n['lemma']) == lemma]
    return hits[0] if len(hits) == 1 else None
