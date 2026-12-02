import yaml
import csv
import hashlib
import json
import math
import random
import re
import shutil
import statistics
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import soundfile as sf
import pandas as pd
from collections import Counter
from itertools import groupby


# --------------------------------------------------------------------------------------
# Strict config access: every parameter must be present in the config file
# --------------------------------------------------------------------------------------
class Cfg:
    def __init__(self, d, path=''):
        self._d, self._p = d, path

    def __getitem__(self, key):
        if not isinstance(self._d, dict) or key not in self._d:
            raise SystemExit(f'config error: missing parameter {self._p}{key}')
        v = self._d[key]
        return Cfg(v, f'{self._p}{key}.') if isinstance(v, dict) else v


def load_config(path: Path) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    
    return config


NA: set = set()  # filled from config `na_values`
# --------------------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------------------
@dataclass
class SoundRecord:
    id: str
    source: str                      
    audio_path: str
    location: Optional[str] = None
    notes: Optional[str] = None
    reported: dict = field(default_factory=dict)   # peak_freq_hz, freq_min_hz, freq_max_hz, duration_s (Hz / s)
    calls: list = field(default_factory=dict)       
    captions: list = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Small readers
# --------------------------------------------------------------------------------------
def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    s = str(v).strip()
    if s.lower() in NA:
        return None
    try:
        x = float(s.replace(',', '.'))
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _txt(v):
    if v is None:
        return None
    t = str(v).strip()
    return None if t.lower() in NA else t


def _scale(v, k):
    return None if v is None else v * k


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


class AudioIndex:
    '''Find audio files by relative path, file name or stem; `hint` (e.g. call name) breaks ties by folder.'''
    def __init__(self, root: Path, exts: set):
        self.root = root
        self.files = sorted(p for p in root.rglob('*') if p.suffix.lower() in exts)
        self.by = {}
        for p in self.files:
            for k in {p.name.lower(), p.stem.lower(), p.relative_to(root).as_posix().lower()}:
                self.by.setdefault(k, []).append(p)
        self.ambiguous = 0

    def resolve(self, ref, hint=None):
        ref = str(ref).strip().replace('\\', '/')
        cands = []
        for k in (ref.lower(), Path(ref).name.lower(), Path(ref).stem.lower()):
            cands = list(dict.fromkeys(self.by.get(k, [])))
            if cands:
                break
        if not cands:
            return None
        if len(cands) > 1 and hint:
            cands = [p for p in cands if p.parent.name.lower() == hint.lower()] or cands
        if len(cands) > 1:
            self.ambiguous += 1
        return cands[0]


# --------------------------------------------------------------------------------------
# Caption style (all values come from the config)
# --------------------------------------------------------------------------------------
THRESHOLD_KEYS = ['sfm_tonal', 'sfm_noisy', 'q_narrow', 'q_broad', 'kurtosis_impulsive', 'accel',
                  'pitch_ratio', 'band_min_ratio']


class Style:
    def __init__(self, c: Cfg):
        self.n = c['n_captions']
        self.sig = c['sig_figs']
        th = c['thresholds']
        self.th = {k: th[k] for k in THRESHOLD_KEYS}  # fail early if one is missing
        self.flat_key = c['flatness_source']
        self.kurt_key = c['kurtosis_source']
        self.use_notes = c['use_notes']
        self.use_file_duration = c['use_file_duration']
        words = c['words']
        self.freq_words = [(float(x['below_hz']), x['word']) for x in words['frequency']]
        self.dur_words = [(float(x['below_s']), x['word']) for x in words['duration']]
        self.unit_type_names = c['unit_type_names']
        self.unit_nouns = c['unit_nouns']
        self.form_nouns = c['form_nouns']
        self.to_replace = c['to_replace']


def word_for(v, bins):
    for lim, w in bins:
        if v < lim:
            return w
    return bins[-1][1]


def _round_sig(v: float, sig: int) -> float:
    return 0.0 if v == 0 else round(v, -int(math.floor(math.log10(abs(v)))) + (sig - 1))


def fmt_num(v: float, S: Style) -> str:
    v = _round_sig(v, S.sig)
    return str(int(v)) if float(v).is_integer() else str(v)


def fmt_hz(v: float, S: Style) -> str:
    return f'{fmt_num(v / 1000, S)} kHz' if v >= 1000 else f'{fmt_num(v, S)} Hz'


def fmt_time(s: float, S: Style) -> str:
    return f'{fmt_num(s * 1000, S)} ms' if s < 1 else f'{fmt_num(s, S)} s'


def _article(word: str) -> str:
    return 'an' if word[:1].lower() in 'aeiou' else 'a'


def pitch_trend(units: list, ratio: float) -> Optional[str]:
    pk = [u['peak_hz'] for u in units if u.get('peak_hz')]
    if len(pk) < 3:
        return None
    k = max(1, len(pk) // 3)
    r = statistics.mean(pk[-k:]) / statistics.mean(pk[:k])
    return 'rising' if r > ratio else 'falling' if r < 1 / ratio else 'steady'


def join_and(items):
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def plural(word, n):
    if n == 1:
        return word
    return word + ('es' if re.search(r'(s|x|z|ch|sh)$', word) else 's')


def count_of(n, word, S):                       # '1 grunt', '3 grunts'
    return f'{n} {plural(word, n)}'


def value_range(vals, fmt, S):                  # '230 Hz'  or  '150 Hz to 400 Hz'
    a, b = fmt(min(vals), S), fmt(max(vals), S)
    return a if a == b else f'{a} to {b}'


def species_label(c):
    sp, sci = c.get('species_common'), c.get('species_scientific')
    return f'{sp} ({sci})' if sp and sci else (sp or sci)


def call_quality(c, th):
    q = []
    sfm = c.get('sfm')
    if sfm is not None and 0 <= sfm <= 1:
        q += ['tonal'] if sfm < th['sfm_tonal'] else ['noisy'] if sfm > th['sfm_noisy'] else []
    if c.get('q') is not None:
        q += ['narrow-band'] if c['q'] > th['q_narrow'] else ['broadband'] if c['q'] < th['q_broad'] else []
    if c.get('kurtosis') is not None and c['kurtosis'] > th['kurtosis_impulsive']:
        q += ['impulsive']
    return tuple(q)


def call_form(c, S):
    '''Structure of one call from its unit_type code ('train', 'P', 'T', 'NL', 'mixed') and its units.
       -> (kind_name, composition_text_or_None, n_units_or_None, unit_noun_if_only_one_unit_type_or_None),
       or None if the call has no unit_type.
       composition_text e.g. '5 pulses' or '3 pulses and 2 tones' (from c['units'] or c['unit_types']).'''
    kind = S.unit_type_names[c.get('unit_type')] if c.get('unit_type') else None
    if kind is None:
        return None
    names = Counter()
    if c.get('units'):                                       # per-unit table rows, with their own unit_type code
        names = Counter(S.unit_type_names.get(u.get('unit_type')) for u in c['units'])
    elif c.get('unit_types'):                                # {code: count}
        for code, k in c['unit_types'].items():
            names[S.unit_type_names.get(code)] += k
    n = int(c['n_units']) if c.get('n_units') else (sum(names.values()) or None)
    comp = None
    if names and None not in names and (n is None or sum(names.values()) == n):
        comp = join_and([count_of(k, S.unit_nouns[nm], S) for nm, k in names.items()])
    elif n:
        comp = count_of(n, S.unit_nouns['unknown'], S)       # '5 units'
    only = S.unit_nouns[next(iter(names))] if len(names) == 1 and None not in names else None
    return kind, comp, n, only


def get_call_type(c, S): 
    callname = (c.get('callname') or '').lower()
    for str_to_replace in S.to_replace:
        callname = callname.replace(str_to_replace, '')
    return callname


def build_facts(r, S):
    '''r.calls: list of dicts, one per call, e.g.
         {'sound_type': 'grunt', 'species_common': 'Gulf toadfish', 'species_scientific': 'Opsanus beta',
          'n_units': 5, 'peak_hz': 230, 'min_hz': 120, 'max_hz': 380, 'unit_duration_s': 0.04,
          'start_s': 0.2, 'end_s': 1.3, 'sfm': 0.1, 'q': 6.2, 'kurtosis': 3.1}
       Facts are only created when the data supports them. Flag facts (single_type, mixed_species, ...) exist
       only when true, so templates choose their wording by listing the flags they need.'''
    th, F = S.th, {}
    calls = list(r.calls)
    if not calls:
        return F
    if all('start_s' in c and 'end_s' in c for c in calls):         # temporal order only if times are known
        calls.sort(key=lambda c: c['start_s'])
        ordered = True
    else:
        ordered = False
    n = len(calls)
    F['ncalls'] = n
    F['calls_phrase'] = 'a single call' if n == 1 else f'{n} calls'

    types =  [get_call_type(c, S) or None for c in calls]
    specs = [species_label(c) for c in calls]
    type_counts = Counter(t for t in types if t)                   # insertion order = first appearance
    spec_counts = Counter(s for s in specs if s)

    # ---- sound types -------------------------------------------------------------------------
    if type_counts:
        F['types'] = join_and(type_counts)
        F['ntypes'] = len(type_counts)
        F['types_counted'] = join_and([count_of(c, t, S) for t, c in type_counts.items()])
        if len(type_counts) == 1 and all(types):
            F['single_type'], F['type1'] = True, next(iter(type_counts))
        elif len(type_counts) > 1:
            F['mixed_type'] = True
    # ---- species -----------------------------------------------------------------------------
    if spec_counts:
        F['species_list'] = join_and(spec_counts)
        F['nspecies'] = len(spec_counts)
        if len(spec_counts) == 1 and all(specs):
            F['single_species'], F['species1'] = True, next(iter(spec_counts))
        elif len(spec_counts) > 1:
            F['mixed_species'] = True

    # ---- breakdown: '2 grunts from Gulf toadfish and 1 boop from Oyster toadfish' ---------------
    pairs = Counter(zip(types, specs))
    
    def pair_phrase(t, s, k):
        what = count_of(k, t, S) if t else ('a call' if k == 1 else f'{k} calls')
        return what + (f' from {s}' if s else '')
    if len(spec_counts) > 1:                                      # only needed when species differ
        F['multi_group'] = True
        F['breakdown'] = join_and([pair_phrase(t, s, k) for (t, s), k in pairs.items()])

    # ---- sequence in time: '2 grunts followed by 1 boop' (only when 2+ types and times are known) -
    if ordered and len(type_counts) > 1 and all(types):
        runs = [(t, len(list(g))) for t, g in groupby(types)]
        if len(runs) <= S.max_sequence_runs:
            F['sequence'] = ' followed by '.join(count_of(k, t, S) for t, k in runs)

    # ---- call form: 'a train consisting of 5 pulses', 'a tonal sound', '2 non-linear sounds', ... ---
    forms = [call_form(c, S) for c in calls]
    if all(forms):                                            # only claim it when every call has a unit_type
        kinds = list(dict.fromkeys(f[0] for f in forms))
        multi = len(kinds) > 1
        pieces = []
        for kind in kinds:
            fs = [f for f in forms if f[0] == kind]
            k, noun = len(fs), S.form_nouns[kind]
            if kind == 'train':
                comps = {f[1] for f in fs}
                ns = [f[2] for f in fs if f[2]]
                if len(comps) == 1 and None not in comps:
                    comp = comps.pop()                         # all trains have the same composition
                elif len(ns) == k:                             # compositions differ -> only the size range
                    onlys = {f[3] for f in fs}                 # 'pulses' if every unit of every train is a pulse
                    noun_u = onlys.pop() if len(onlys) == 1 and None not in onlys else S.unit_nouns['unknown']
                    comp = (f'{min(ns)} to {max(ns)} {plural(noun_u, 2)}' if min(ns) != max(ns)
                            else count_of(ns[0], noun_u, S))
                else:
                    comp = None
                if comp is None:
                    pieces.append('a train' if k == 1 else f'{k} trains')
                elif not multi:
                    pieces.append(f'a train consisting of {comp}' if k == 1 else f'{k} trains, each consisting of {comp}')
                else:
                    pieces.append(f'a train ({comp})' if k == 1 else f'{k} trains ({comp} each)')
            else:
                pieces.append(f'{_article(noun)} {noun}' if k == 1 else count_of(k, noun, S))
        F['forms_phrase'] = join_and(pieces)
        if multi:
            F['mixed_form'] = True
        else:
            F['single_form'], F['form1'] = True, kinds[0]

    # ---- acoustics over all calls ---------------------------------------------------------------
    peaks = [c['peak_hz'] for c in calls if c.get('peak_hz')]
    if peaks:
        rng = value_range(peaks, fmt_hz, S)
        F['peak_phrase'] = (f'peak frequency near {rng}' if ' to ' not in rng
                            else f'peak frequencies between {rng.replace(' to ', ' and ')}')
    los = [c['min_hz'] for c in calls if c.get('min_hz')]
    his = [c['max_hz'] for c in calls if c.get('max_hz')]
    if los and his and _round_sig(max(his), S.sig) > th['band_min_ratio'] * _round_sig(min(los), S.sig):
        F['band_phrase'] = f'energy spanning {fmt_hz(min(los), S)} to {fmt_hz(max(his), S)}'

    # peak per group, only when the calls are heterogeneous and every group has a value
    if len(pairs) > 1:
        parts, ok = [], True
        for (t, s), _ in pairs.items():
            v = [c['peak_hz'] for c, tt, ss in zip(calls, types, specs) if (tt, ss) == (t, s) and c.get('peak_hz')]
            if not v:
                ok = False
                break
            short = s.split(' (')[0] if s else None
            label = (plural(t, 2) if t else 'calls') + (f' of {short}' if short and len(spec_counts) > 1 else '')
            parts.append(f'about {fmt_hz(statistics.median(v), S)} for the {label}')
        if ok:
            F['per_group_peak'] = join_and(parts)

    # ---- structure: units, durations, gaps -------------------------------------------------------
    nu = [int(c['n_units']) for c in calls if c.get('n_units')]
    if nu and len(nu) == n:
        F['total_units'] = f'{sum(nu)} units in total'
        lo_, hi_ = min(nu), max(nu)
        unit = f'{lo_} unit{'s' if lo_ != 1 else ''}'
        F['units_per_call'] = unit if n == 1 else (f'{unit} per call' if lo_ == hi_ else f'{lo_} to {hi_} units per call')
    durs = [c['end_s'] - c['start_s'] for c in calls if 'start_s' in c and 'end_s' in c] or \
           [c['duration_s'] for c in calls if c.get('duration_s')]
    if durs:
        rng = value_range(durs, fmt_time, S)
        F['call_dur'] = (f'{'each ' if n > 1 else ''}lasting about {rng}' if ' to ' not in rng
                 else f'lasting between {rng.replace(' to ', ' and ')}')
    if ordered and n > 1:
        gaps = [b['start_s'] - a['end_s'] for a, b in zip(calls, calls[1:]) if b['start_s'] >= a['end_s']]
        if gaps:
            F['call_gap'] = f'separated by gaps of about {fmt_time(statistics.median(gaps), S)}'

    # ---- quality words: only if all calls agree --------------------------------------------------
    qs = {call_quality(c, th) for c in calls if call_quality(c, th)}
    if len(qs) == 1 and all(call_quality(c, th) for c in calls):
        q = list(qs.pop())
        F['quality'] = q[0] if len(q) == 1 else ', '.join(q[:-1]) + ' and ' + q[-1]

    # ---- recording context (snippet level) -------------------------------------------------------
    st = {c.get('station') for c in calls if c.get('station')}
    if len(st) == 1 and r.location:
        F['place'] = f'at station {next(iter(st))} ({r.location})'
    elif len(st) == 1:
        F['place'] = f'at station {next(iter(st))}'
    elif r.location:
        F['place'] = f'in {r.location}'
    if r.notes and S.use_notes:
        F['notes'] = r.notes.strip().rstrip('.')
    return F


# (required facts / flags, template, style).  A template is used only if every listed key exists.
# TEMPLATES = [
#     # --- the basic form: homogeneous snippets inclduing type of sounds --------------------------------
#     (['single_type'], '{type1}', 'tag'),
#     (['calls_phrase', 'single_type', 'single_species'],
#      'Sound with {calls_phrase}, from the sound type {type1} and the species {species1}.', 'short'),
#     (['calls_phrase', 'single_type', 'mixed_species'],
#      'Sound with {calls_phrase}, all of the sound type {type1}, from {nspecies} species: {species_list}.', 'short'),
#     (['calls_phrase', 'mixed_type', 'single_species'],
#      'Sound with {calls_phrase} of {ntypes} sound types ({types_counted}), all from the species {species1}.', 'short'),
#     # --- heterogeneous snippets ----------------------------------------------------------------------
#     (['calls_phrase', 'multi_group'], 'Sound with {calls_phrase}: {breakdown}.', 'short'),
#     (['multi_group'], 'A recording containing {breakdown}.', 'short'),
#     (['calls_phrase', 'mixed_type'], 'Sound with {calls_phrase} of {ntypes} different sound types: {types_counted}.', 'short'),
#     (['calls_phrase', 'mixed_species'], 'Sound with {calls_phrase} from {nspecies} different species: {species_list}.', 'short'),
#     (['sequence'], 'A sequence of {sequence}.', 'structure'),
#     (['sequence', 'call_gap'], 'A sequence of {sequence}, {call_gap}.', 'structure'),
#     # --- fewer facts known ---------------------------------------------------------------------------
#     (['calls_phrase', 'single_type'], 'Sound with {calls_phrase} of the sound type {type1}.', 'short'),
#     (['calls_phrase', 'single_species'], 'Sound with {calls_phrase} from the species {species1}.', 'short'),
#     (['types_counted'], '{types_counted}.', 'short'),
#     (['types_counted', 'single_species'], '{types_counted} from {species1}.', 'short'),
#     # --- structure / acoustics -----------------------------------------------------------------------
#     (['types_counted', 'units_per_call'], '{types_counted}, with {units_per_call}.', 'structure'),
#     (['types_counted', 'units_per_call', 'call_gap'], '{types_counted}, with {units_per_call}, {call_gap}.', 'structure'),
#     (['types_counted', 'call_dur'], '{types_counted}, {call_dur}.', 'structure'),
#     (['types_counted', 'peak_phrase'], '{types_counted} with {peak_phrase}.', 'acoustic'),
#     (['types_counted', 'quality'], '{types_counted}, {quality} in character.', 'acoustic'),
#     (['types_counted', 'single_species', 'peak_phrase'], '{types_counted} from {species1}; {peak_phrase}.', 'acoustic'),
#     (['types_counted', 'per_group_peak'], '{types_counted}; peak frequency of {per_group_peak}.', 'acoustic'),
#     (['breakdown', 'per_group_peak'], '{breakdown}; peak frequency of {per_group_peak}.', 'acoustic'),
#     (['calls_phrase', 'peak_phrase', 'band_phrase'], 'Sound with {calls_phrase}, {peak_phrase} and {band_phrase}.', 'acoustic'),
#     # --- detailed (all facts for a homogeneous snippet) ----------------------------------------------
#     (['calls_phrase', 'single_type', 'single_species', 'units_per_call', 'call_dur', 'peak_phrase', 'band_phrase'],
#      'Sound with {calls_phrase}, from the sound type {type1} and the species {species1}: {units_per_call}, '
#      '{call_dur}; {peak_phrase}, {band_phrase}.', 'detailed'),
#     (['calls_phrase', 'mixed_type', 'single_species', 'units_per_call', 'call_gap', 'peak_phrase'],
#      'Sound with {calls_phrase} ({types_counted}) from the species {species1}: {units_per_call}, {call_gap}; '
#      '{peak_phrase}.', 'detailed'),
#     (['breakdown', 'units_per_call', 'call_gap', 'peak_phrase'],
#      'Sound with {calls_phrase}: {breakdown}; {units_per_call}, {call_gap}; {peak_phrase}.', 'detailed'),
#     # --- context -------------------------------------------------------------------------------------
#     (['types_counted', 'place'], '{types_counted} recorded {place}.', 'context'),
#     (['breakdown', 'place'], '{breakdown}, recorded {place}.', 'context'),
#     (['notes', 'types_counted'], '{types_counted}: {notes}.', 'context'),
#     (['notes'], '{notes}.', 'context'),
#      # --- call form (unit_type: train / pulse / tonal / non-linear / mixed) ----------------------------
#     (['forms_phrase'], '{forms_phrase}.', 'form'),
#     (['calls_phrase', 'forms_phrase'], 'Sound with {calls_phrase}: {forms_phrase}.', 'form'),
#     (['forms_phrase', 'single_species'], '{forms_phrase}, from the species {species1}.', 'form'),
#     (['calls_phrase', 'single_type', 'forms_phrase'],
#      'Sound with {calls_phrase} of the sound type {type1}: {forms_phrase}.', 'form'),
#     (['calls_phrase', 'single_type', 'single_species', 'forms_phrase'],
#      'Sound with {calls_phrase}, from the sound type {type1} and the species {species1}: {forms_phrase}.', 'form'),
#     (['calls_phrase', 'mixed_type', 'forms_phrase'],
#      'Sound with {calls_phrase} of {ntypes} sound types ({types_counted}): {forms_phrase}.', 'form'),
#     (['breakdown', 'forms_phrase'], '{breakdown}; {forms_phrase}.', 'form'),
#     (['forms_phrase', 'peak_phrase'], '{forms_phrase}, with {peak_phrase}.', 'form'),
#     (['forms_phrase', 'call_gap'], '{forms_phrase}, {call_gap}.', 'form'),
#     (['forms_phrase', 'quality'], '{forms_phrase}, {quality} in character.', 'form'),
# ]

TEMPLATES = [
    # --- unit_type structure: "Sound with 1 train with 6 pulses", "Sound with 2 trains with 3 tones each" ---
    (["forms_count"], "Sound with {forms_count}.", "form"),
    (["forms_count", "single_species"], "Sound with {forms_count}, from the species {species1}.", "form"),
    (["forms_count", "mixed_species"], "Sound with {forms_count}, from {nspecies} different species: {species_list}.", "form"),
    (["forms_count", "call_dur"], "Sound with {forms_count}, {call_dur}.", "form"),
    (["forms_count", "call_gap"], "Sound with {forms_count}, {call_gap}.", "form"),
    (["forms_count", "peak_phrase"], "Sound with {forms_count} and {peak_phrase}.", "form"),
    (["forms_count", "quality"], "Sound with {forms_count}, {quality} in character.", "form"),
    (["forms_count", "place"], "Sound with {forms_count}, recorded {place}.", "form"),
    (["forms_count", "notes"], "Sound with {forms_count}: {notes}.", "form"),
    (["forms_phrase"], "{forms_phrase}.", "form"),
    (["forms_phrase", "peak_phrase"], "{forms_phrase}, with {peak_phrase}.", "form"),
    (["forms_phrase", "single_species"], "{forms_phrase}, from the species {species1}.", "form"),
    # --- basic: number of calls, species (always available) ------------------------------------------
    (["calls_phrase", "single_species"], "Sound with {calls_phrase} from the species {species1}.", "short"),
    (["calls_phrase", "mixed_species"], "Sound with {calls_phrase} from {nspecies} different species: {species_list}.", "short"),
    (["single_species"], "A recording of the species {species1}.", "short"),
    (["calls_phrase"], "Sound with {calls_phrase}.", "short"),
    # --- structure -----------------------------------------------------------------------------------
    (["calls_phrase", "units_per_call"], "Sound with {calls_phrase}, with {units_per_call}.", "structure"),
    (["calls_phrase", "units_per_call", "call_gap"], "Sound with {calls_phrase}, with {units_per_call}, {call_gap}.", "structure"),
    (["calls_phrase", "call_dur"], "Sound with {calls_phrase}, {call_dur}.", "structure"),
    (["calls_phrase", "call_gap"], "Sound with {calls_phrase}, {call_gap}.", "structure"),
    # --- acoustics -----------------------------------------------------------------------------------
    (["calls_phrase", "peak_phrase"], "Sound with {calls_phrase} and {peak_phrase}.", "acoustic"),
    (["calls_phrase", "quality"], "Sound with {calls_phrase}, {quality} in character.", "acoustic"),
    (["calls_phrase", "single_species", "peak_phrase"], "Sound with {calls_phrase} from {species1}; {peak_phrase}.", "acoustic"),
    (["calls_phrase", "peak_phrase", "band_phrase"], "Sound with {calls_phrase}, {peak_phrase} and {band_phrase}.", "acoustic"),
    # --- context -------------------------------------------------------------------------------------
    (["calls_phrase", "place"], "Sound with {calls_phrase} recorded {place}.", "context"),
    (["notes"], "{notes}.", "context"),
    (["calls_phrase", "notes"], "Sound with {calls_phrase}: {notes}.", "context"),
    # --- detailed ------------------------------------------------------------------------------------
    (["forms_count", "single_species", "call_dur", "peak_phrase", "band_phrase"],
     "Sound with {forms_count}, from the species {species1}, {call_dur}; {peak_phrase}, {band_phrase}.", "detailed"),
    (["forms_count", "call_gap", "peak_phrase"], "Sound with {forms_count}, {call_gap}; {peak_phrase}.", "detailed"),
    (["calls_phrase", "units_per_call", "call_dur", "peak_phrase", "band_phrase"],
     "Sound with {calls_phrase}, with {units_per_call}, {call_dur}; {peak_phrase}, {band_phrase}.", "detailed"),
]

def _render(tpl: str, F: dict) -> str:
    G = dict(F)
    G['species_full_or_name'] = F.get('species_full') or F.get('species', '')
    if 'stype' in F:
        G['a_stype'] = f'{_article(F['stype'])} {F['stype']}'
        G['A_stype'] = G['a_stype'].capitalize()
    if 'freqword' in F:
        G['A_freqword'] = f'{_article(F['freqword'])} {F['freqword']}'.capitalize()
    if 'durword' in F:
        G['A_durword'] = f'{_article(F['durword'])} {F['durword']}'.capitalize()
    text = re.sub(r'\s+', ' ', tpl.format(**G)).strip()
    return text[0].upper() + text[1:] if text else text


def make_captions(r: SoundRecord, S: Style, rng: random.Random) -> list[str]:
    F = build_facts(r, S)
    seen, uniq = set(), []
    for req, tpl, style in TEMPLATES:
        if all(k in F for k in req):
            t = _render(tpl, F)
            if t.lower() not in seen:
                seen.add(t.lower())
                uniq.append((style, t))
    rng.shuffle(uniq)
    by_style = {}
    for style, t in uniq:
        by_style.setdefault(style, []).append(t)
    picked = []  # round-robin over styles so captions differ in level of detail
    while len(picked) < S.n and any(by_style.values()):
        for style in list(by_style):
            if by_style[style] and len(picked) < S.n:
                picked.append(by_style[style].pop())
    return picked


# --------------------------------------------------------------------------------------
# Source 1: local snippets with call-level (+ unit-level) tables
# --------------------------------------------------------------------------------------
def ingest_local(c: Cfg, exts: set, tables: Cfg) -> list[SoundRecord]:
    root = Path(c['audio_dir']).expanduser().resolve()
    fm = {'hz': 1.0, 'khz': 1000.0}[c['freq_unit']]
    tm = {'s': 1.0, 'ms': 0.001}[c['time_unit']]
    use_mean, mean_suffix = c['use_mean_columns'], c['mean_suffix']

    def pick(row, key):  # call tables hold `x` and `x_mean`; prefer the mean when configured and filled
        if use_mean:
            v = _num(row.get(key + mean_suffix))
            if v is not None:
                return v
        return _num(row.get(key))

    calls = pd.read_csv(c['calls_table'])
    calls_folder_names = calls['callname']
    calls = calls.replace(['pistol_continuos', 'pistol_single', 'pistol_multiple_singles', 'pistol_single', 'pistol_double', 'low_knock_train'], 
                          ['pistol', 'pistol', 'pistol', 'pistol', 'pistol', 'pistol'])
    calls['folder_name'] = calls_folder_names

    out = []
    for snippet_path, calls_snippet in calls.groupby('soundfile'):
        calls = []
        for _, row in calls_snippet.iterrows():
            call = _clean({
                'n_units': _num(row.get('n_units')) or None,
                'unit_duration_s': _scale(pick(row, 'unit_duration'), tm),
                'mean_iui_s': _scale(_num(row.get('mean_iui')), tm), 
                'iui_std_s': _scale(_num(row.get('iui_std')), tm),
                'units_rate': _num(row.get('units_rate')), 
                'units_acceleration': _num(row.get('units_acceleration')),
                'peak_hz': _scale(pick(row, 'peakF'), fm), 
                'min_hz': _scale(pick(row, 'minF'), fm),
                'max_hz': _scale(pick(row, 'maxF'), fm),
                'box_min_hz': _scale(_num(row.get('minF_box')), fm), 
                'box_max_hz': _scale(_num(row.get('maxF_box')), fm),
                'rl_db': pick(row, 'RL'), 
                'sfm': pick(row, 'sfm'), 
                'sfm_spec': pick(row, 'sfm_spec'),
                'kurtosis': pick(row, 'kurtosis'), 
                'kurtosis_spec': pick(row, 'kurtosis_spec'),
                'q': pick(row, 'q'), 
                'n_peaks': _num(row.get('n_peaks')),
                'unit_type': _txt(row.get('unit_type')), 
                'station': _txt(row.get('station')),
                'species': _txt(row.get('species')), 
                'callname': _txt(row.get('callname')), 
                'location': _txt(row.get('location')), 
                'notes': _txt(row.get('comment')),})
            calls.append(call)
            rel = root.joinpath(row.folder_name, snippet_path)

        rec = SoundRecord(
            id='local_' + hashlib.sha1(str(rel).encode()).hexdigest()[:12], source='local_northsea', audio_path=str(rel), calls=calls)
        lo, hi = call.get('min_hz') or call.get('box_min_hz'), call.get('max_hz') or call.get('box_max_hz')
        rec.reported = {k: v for k, v in {'peak_freq_hz': call.get('peak_hz'), 'freq_min_hz': lo,
                                        'freq_max_hz': hi}.items() if v}
        out.append(rec)

    print(f'local northsea: {len(out)} sounds from {c['calls_table'] or 'folder scan'}')

    return out


def ingest_local_cefrem(c: Cfg, exts: set, tables: Cfg) -> list[SoundRecord]:
    root = Path(c['audio_dir']).expanduser().resolve()
    fm = {'hz': 1.0, 'khz': 1000.0}[c['freq_unit']]
    tm = {'s': 1.0, 'ms': 0.001}[c['time_unit']]
    use_mean, mean_suffix, possible_mean_types = c['use_mean_columns'], c['mean_suffix'], c['possible_mean_types']

    def pick(row, key):  # call tables hold `x` and `x_mean`; prefer the mean when configured and filled
        if use_mean:
            for p in possible_mean_types:
                v = _num(row.get(key + '_' + p + mean_suffix))
                if v is not None:
                    return v
        return _num(row.get(key))

    def soundtype_to_unit(soundtype): 
        if 'Seq' in soundtype: # sequence
            return 'sequence'
        elif 'T' in soundtype: # train
            return 'train'
        elif 'P' in soundtype: # pulse 
            return 'P'
        elif 'DS' in soundtype: # downsweep
            return 'T'
        return 'unknown'
        

    calls_dict = pd.read_excel(c['excel_path'], sheet_name=None)
    out = []
    for _, callsdf in calls_dict.items():
        for snippet_path, calls_snippet in callsdf.groupby('Begin File'):
            calls = []
            for _, row in calls_snippet.iterrows():
                duration_s = row['End Time (s)'] - row['Begin Time (s)']
                call = _clean({
                    'unit_duration_s': duration_s,
                    'unit_type': soundtype_to_unit(row.get('Sound_Type')), 
                    'peak_hz': _scale(pick(row, 'Peak_Freq_Hz'), fm), 
                    'bandwdith_hz': _scale(pick(row, 'BW_90_Hz'), fm), 
                    'center_hz': _scale(pick(row, 'Center_Freq_Hz'), fm), 
                    'min_hz': _scale(pick(row, 'Low_Freq_Hz'), fm),
                    'max_hz': _scale(pick(row, 'High_Freq_Hz'), fm),
                    'station': _txt(row.get('Site')),
                    'callname': _txt(row.get('Sound_Type')), 
                    'location': _txt(row.get('Habitat')),})
                calls.append(call)
                rel = root.joinpath(row['Sound_Type'], snippet_path)

    
            rec = SoundRecord(
                id='local_' + hashlib.sha1(str(rel).encode()).hexdigest()[:12], source='local_cefrem', audio_path=str(rel), calls=calls)
            lo, hi = call.get('min_hz'), call.get('max_hz')
            rec.reported = {k: v for k, v in {'peak_freq_hz': call.get('peak_hz'), 'freq_min_hz': lo,
                                            'freq_max_hz': hi}.items() if v}
            out.append(rec)

    print(f'local cefrem: {len(out)} sounds from {c['excel_path'] or 'folder scan'}')

    return out


def ingest_local_fishsoundsdb(c: Cfg, exts: set, tables: Cfg) -> list[SoundRecord]:
    root = Path(c['audio_dir']).expanduser().resolve()
    tm = {'s': 1.0, 'ms': 0.001}
    mean_column, measures = c['mean_column'], c['measures']

    callsdf = pd.read_excel(c['excel_path'], sheet_name='All')
    callsdf['measurement'] = callsdf['Measurement Name - Location/Group'].str.split(' - ', expand=True).loc[:, 0]
    callsdf['measurement'] = callsdf['measurement'].str.lower()
    callsdf['measurement'] = callsdf['measurement'].str.strip()
    callsdf = callsdf.dropna(how='any', subset=[mean_column])

    measures_replacement_dict = {}
    for k, v in measures._d.items(): 
        for m in v['names']: 
            measures_replacement_dict[m] = k
    
    def pick(measurement_name): 
        return measures_replacement_dict[measurement_name] if measurement_name in measures_replacement_dict.keys() else None

    def _scale_if_needed(measurement_name, v): 
        if '(ms)' in measurement_name: 
            return v * tm['ms']
        else: 
            return v
    
    out = []
    for (snippet_path, soundname), snippet_measurements in callsdf.groupby(['Recording File Name', 'Sound Name']):
        notes = snippet_measurements.iloc[0]['Measurement Notes'] if not pd.isna(snippet_measurements.iloc[0]['Measurement Notes']) else None
        calls = []
        call_names = soundname.split(',')
        if len(call_names) == 1: 
            call_dict = {pick(row['measurement']): _scale_if_needed(row['measurement'], row[mean_column]) for _, row in snippet_measurements.iterrows()}
            call = _clean(call_dict)
            call['callname'] =  _txt(call_names[0])
            call['species'] = _txt(snippet_measurements.iloc[0]['Species (scientific only)'])
            calls.append(call)
        else:
            unassigned = snippet_measurements.index.copy()
            for callname in call_names:
                callname = callname.lower().strip()
                call_measurements = snippet_measurements.loc[snippet_measurements.measurement.str.contains(callname)]
                unassigned = unassigned.drop(call_measurements.index, errors='ignore')
                call_measurements.loc[:, 'measurement'] = call_measurements['measurement'].str.replace(callname, '')
                call_dict = {pick(row['measurement']): _scale_if_needed(row['measurement'], row[mean_column]) for _, row in call_measurements.iterrows()}
               
                call = _clean(call_dict)
                call['callname'] =  _txt(callname)
                call['species'] = _txt(snippet_measurements.iloc[0]['Species (scientific only)'])
                calls.append(call)

            unassigned_dict = {row['measurement']: row['Mean'] for i, row in snippet_measurements.loc[unassigned].iterrows()}
            call_unassigned = _clean(unassigned_dict)

        rel = root.joinpath(snippet_path)

        rec = SoundRecord(
            id='local_' + hashlib.sha1(str(rel).encode()).hexdigest()[:12], source='local_fishsoundsdb', audio_path=str(rel), calls=calls, notes=notes)
        lo, hi = call.get('min_hz'), call.get('max_hz')
        rec.reported = {k: v for k, v in {'peak_freq_hz': call.get('peak_hz'), 'freq_min_hz': lo,
                                        'freq_max_hz': hi}.items() if v}
        out.append(rec)

    print(f'local fishsounds db: {len(out)} sounds from {c['excel_path'] or 'folder scan'}')

    return out


def ingest_frenchpolynesia(c: Cfg, exts: set, tables: Cfg) -> list[SoundRecord]:
    root = Path(c['audio_dir']).expanduser().resolve()
    fm = {'hz': 1.0, 'khz': 1000.0}[c['freq_unit']]
    tm = {'s': 1.0, 'ms': 0.001}[c['time_unit']]

    call_types_info = pd.read_csv(c['metadata_path'])

    out = []
    for callname_folder in root.glob('*'):
        if callname_folder.is_dir():
            callname_descriptive = callname_folder.stem
            callname_clean = callname_descriptive.split('_')[0]
            callname_info = call_types_info.loc[call_types_info.Sound_type == callname_clean]
            if len(callname_info) == 1:
                for snippet_path in callname_folder.glob('*.wav'): 
                    call = _clean({
                        'n_units': _num(callname_info['Number_of_pulses_mean']) or None,
                        'unit_duration_s': _scale(callname_info['Duration_mean_ms'], tm),
                        'mean_iui_s': _scale(_num(callname_info['Number_of_pulses_mean']), tm), 
                        'iui_std_s': _scale(_num(callname_info['Number_of_pulses_SD']), tm),
                        'units_rate': _num(callname_info['Period_mean_ms']), 
                        'peak_hz': _scale(callname_info['Peak_frequency_mean_Hz'], fm), 
                        'unit_type': _txt(callname_info['Sound_group']), 
                        'callname': _txt(callname_clean)})
                    calls = [call]
                    rel = root.joinpath(snippet_path)

                    rec = SoundRecord(
                        id='local_' + hashlib.sha1(str(rel).encode()).hexdigest()[:12], source='local_french_polynesia', audio_path=str(rel), calls=calls)
                    
                    lo, hi = call.get('min_hz') or call.get('box_min_hz'), call.get('max_hz') or call.get('box_max_hz')
                    rec.reported = {k: v for k, v in {'peak_freq_hz': call.get('peak_hz'), 'freq_min_hz': lo,
                                                    'freq_max_hz': hi}.items() if v}
                    out.append(rec)

    print(f'local french polynesia: {len(out)} sounds from {c['calls_table'] or 'folder scan'}')

    return out

# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return x


def run(config_path: Path):
    raw = load_config(config_path)
    cfg = Cfg(raw)
    NA.clear()
    NA.update(str(s).strip().lower() for s in cfg['na_values'])
    exts = {str(e).lower() for e in cfg['audio_extensions']}
    tables = cfg['tables']
    S = Style(cfg['captions'])
    out = Path(cfg['output_dir']).expanduser().resolve()

    records: list[SoundRecord] = []
    if cfg['local_northsea']['enabled']:
        records += ingest_local(cfg['local_northsea'], exts, tables)

    if cfg['local_fishsoundsdb']['enabled']:
        records += ingest_local_fishsoundsdb(cfg['local_fishsoundsdb'], exts, tables)

    if cfg['local_cefrem']['enabled']:
        records += ingest_local_cefrem(cfg['local_cefrem'], exts, tables)

    if cfg['local_french_polynesia']['enabled']:
        records += ingest_frenchpolynesia(cfg['local_french_polynesia'], exts, tables)

    if cfg['local_reefset']['enabled']:
        records += ingest_reefset(cfg['local_reefset'], exts, tables)

    rng = random.Random(cfg['captions']['seed'])
    for r in records:
        r.captions = make_captions(r, S, rng)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'manifest.jsonl', 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(_jsonable(asdict(r)), ensure_ascii=False) + '\n')
    with open(out / 'captions.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'audio_path', 'caption'])
        for r in records:
            for cap in r.captions:
                w.writerow([r.id, r.audio_path, cap])
    shutil.copyfile(config_path, out / f'config_used{config_path.suffix}')
    info = {'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'n_sounds': len(records), 'n_captions': sum(len(r.captions) for r in records),
            'n_sounds_without_captions': sum(1 for r in records if not r.captions)}
    (out / 'run_info.json').write_text(json.dumps(info, indent=2))
    print(f'\n{info['n_captions']} captions for {info['n_sounds']} sounds '
          f'({info['n_sounds_without_captions']} without any: not enough metadata) -> {out}')


def main():
    run(Path('./config.yaml'))


if __name__ == '__main__':
    main()