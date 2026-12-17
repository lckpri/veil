"""Private, offline preparation and blinded review of new synthetic scope families."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from eval import probe_invariance as old, scope_metrics as metrics

OUT = ROOT / 'eval' / 'out'
HISTORY = '0a7b8de0173defa5e47ea76add3bb50895e3161713466e243e853ab15fcec63c'
PILOT = '7ac7c54dbe0ac8302d8c107b180763fadb4ffe189ced1d67e998ccea71b92e48'
SPLITS = ('dev', 'pilot', 'sealed')
LANGS = ('zh', 'en')
KINDS = ('switch', 'same', 'unclear')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'Duplicate JSON key')
    return result


def read(path):
    def reject(_):
        raise ValueError('Non-finite or non-integer number')
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=reject, parse_float=reject)


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode()


def digest(data):
    return sha256(canonical(data)).hexdigest()


def keys(row, fields):
    require(type(row) is dict and set(row) == set(fields), 'Unexpected or missing fields')


def ident(value):
    require(type(value) is str and re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', value), 'Invalid alias')
    return value


def text(value):
    require(type(value) is str and 0 < len(value) <= 10000 and value.strip() == value
            and not any(unicodedata.category(c).startswith('C') for c in value if c != '\n'),
            'Empty, malformed or oversized text')
    return value


def sequence(items, n=None):
    require(type(items) is list and items and (n is None or len(items) == n), 'Invalid sequence')
    return items


def normalize(s):
    value = ''.join(c for c in unicodedata.normalize('NFKC', s).casefold() if c.isalnum())
    require(value, 'No indexable text')
    return re.sub(r'\d+', '#', value)


def history():
    folders = ('data', 'domains', 'holdout', 'holdout2', 'holdout3')
    paths = sorted(p for folder in folders for p in (ROOT / 'eval' / folder).rglob('*.jsonl'))
    listing = [(p.relative_to(ROOT).as_posix(), sha256(p.read_bytes()).hexdigest()) for p in paths]
    require(digest(listing) == HISTORY and sha256(Path(old.__file__).read_bytes()).hexdigest() == PILOT,
            'Historical inventory changed; review the exclusion bank first')
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                yield json.loads(line, object_pairs_hook=unique)['text']
    for case in old.CASES:
        yield from case.body


def candidates(entries):
    """Exact normalized collisions stop. Lexical overlap triggers manual review."""
    seen, grams, index, flags = {}, {}, defaultdict(list), set()
    for owner, raw in entries:
        value = normalize(raw)
        if value in seen:
            require(owner == seen[value], 'Body duplicated across families or history')
            continue
        seen[value] = owner
        g = {value[i:i + 4] for i in range(max(1, len(value) - 3))}
        if owner != '@history':
            overlap = Counter(key for part in g for key in index[part])
            for key, n in overlap.items():
                if owner != seen[key] and 5 * n >= 3 * (len(g) + grams[key] - n):
                    flags.add(tuple(sorted((owner, seen[key]))))
        grams[value] = len(g)
        for part in g:
            index[part].append(value)
    return sorted(map(list, flags))


def validate(reg):
    keys(reg, ('mode', 'seed', 'per_stratum', 'minimum', 'conditions', 'runs', 'families'))
    require(reg['mode'] in ('fixture', 'new-synthetic') and type(reg['seed']) is int
            and type(reg['minimum']) is int and reg['minimum'] >= 2, 'Invalid registry settings')
    keys(reg['per_stratum'], SPLITS)
    require(all(type(n) is int and n >= 0 for n in reg['per_stratum'].values()), 'Invalid split quotas')
    runs = sequence(reg['runs'])
    require(all(type(x) is str and re.fullmatch('[a-f0-9]{64}', x) for x in runs)
            and len(set(runs)) == len(runs), 'Expected unique SHA-256 run commitments')
    conditions = sequence(reg['conditions'])
    require('switch' in conditions and all(x in KINDS for x in conditions), 'Invalid contrast plan')
    ids, sources, strata = set(), set(), defaultdict(list)
    for row in sequence(reg['families']):
        keys(row, ('family', 'roots', 'author', 'native', 'domain', 'versions'))
        fid = ident(row['family'])
        ident(row['author'])
        require(fid.casefold() not in ids, 'Duplicate family')
        ids.add(fid.casefold())
        for source in sequence(row['roots']):
            key = ident(source).casefold()
            require(key not in sources, 'Shared source/template; consolidate the family')
            sources.add(key)
        require(row['native'] in LANGS and row['domain'] in old.DOMAINS, 'Invalid stratum')
        strata[row['domain'] + ':' + row['native']].append(fid)
        keys(row['versions'], LANGS)
        inputs = set()
        for version in row['versions'].values():
            keys(version, ('body', 'squares'))
            body = text(version['body'])
            for sq in sequence(version['squares'], len(conditions)):
                keys(sq, ('policies', 'fields'))
                for pair in sq.values():
                    a, b = map(text, sequence(pair, 2))
                    require(unicodedata.normalize('NFKC', a).casefold() != unicodedata.normalize('NFKC', b).casefold(),
                            'A contrast needs two distinct sides')
                for _, policy, request in cells(body, sq):
                    require((policy, request) not in inputs, 'Repeated model input in a family')
                    inputs.add((policy, request))
    require(all(len(group) == sum(reg['per_stratum'].values()) for group in strata.values()),
            'Every represented stratum must match the frozen quotas exactly')
    if reg['mode'] == 'new-synthetic':
        require(len(strata) == len(old.DOMAINS) * len(LANGS), 'Missing domain/native-language stratum')
    return strata


def cells(body, sq):
    a, b = sq['fields']
    for i, policy in enumerate(sq['policies']):
        for j, fields in enumerate(((a, b), (b, a))):
            yield 2 * i + j, policy, '\n'.join((body, *fields))


def partition(reg):
    result = {}
    for group in validate(reg).values():
        order = sorted(group, key=lambda k: digest([reg['seed'], k]))
        start = 0
        for split in SPLITS:
            end = start + reg['per_stratum'][split]
            result.update(dict.fromkeys(order[start:end], split))
            start = end
    return result


def code_version():
    return {path.name: sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(metrics.__file__))}


def screen(reg, previous=()):
    """Bind exclusion registries to the same review as the proposed families."""
    partitions = partition(reg)
    bank = [('@history', s) for s in history()]
    owners = {k.casefold() for k in partitions}
    roots = {k.casefold() for row in reg['families'] for k in row['roots']}
    prior, extra = [], []
    for number, registry in enumerate(previous):
        validate(registry)
        commitment = digest(registry)
        require(commitment not in prior, 'Repeated exclusion registry')
        prior.append(commitment)
        for row in registry['families']:
            fid = row['family'].casefold()
            source = {k.casefold() for k in row['roots']}
            require(fid not in owners and not roots.intersection(source),
                    'Reused family or root in exclusion registries')
            owners.add(fid)
            roots.update(source)
            extra.extend((f'@prior:{number}:{fid}', v['body']) for v in row['versions'].values())
    entries = [(row['family'], version['body']) for row in reg['families']
               for version in row['versions'].values()]
    return dict(registry=digest(reg), code=code_version(), history=HISTORY, pilot=PILOT,
                historical_bodies=len(bank), excluded_registries=prior, excluded_bodies=len(extra),
                flags=candidates(bank + extra + entries), partitions=partitions)


def approve(reg, approval, previous=()):
    report = screen(reg, previous)
    keys(approval, ('report', 'reviewer', 'independent', 'authorized_synthetic', 'notes'))
    ident(approval['reviewer'])
    require(approval['report'] == digest(report) and approval['independent'] is True
            and approval['authorized_synthetic'] is True, 'Unsigned or stale screening assessment')
    require(approval['reviewer'].casefold() not in {row['author'].casefold() for row in reg['families']},
            'Author cannot screen')
    keys(approval['notes'], report['partitions'])
    for note in approval['notes'].values():
        text(note)
    return report


def assign(items, readers, copies, excluded):
    """A reader sees at most one cell per source family, including translations."""
    if type(readers) is list:
        readers = {lang: sequence(readers) for lang in LANGS}
    keys(readers, LANGS)
    rosters, names = {}, {}
    for lang in LANGS:
        require(type(readers[lang]) is list, 'Expected reader aliases by language')
        people = [ident(name) for name in readers[lang]]
        for person in people:
            require(names.setdefault(person.casefold(), person) == person, 'Ineligible reader pool')
        rosters[lang] = set(people)
        require(len(people) == len(rosters[lang]), 'Ineligible reader pool')
    require(not set(names).intersection(x.casefold() for x in excluded), 'Ineligible reader pool')
    # With two languages it suffices to reserve monolingual capacity first.
    # A random greedy chooser could spend a bilingual reader on the wrong side.
    bilingual = rosters['zh'] & rosters['en']
    slots = defaultdict(Counter)
    for item in items.values():
        slots[item['family']][item['lang']] += copies
    rng = secrets.SystemRandom()
    assignments, packets, lookup = {}, defaultdict(list), {}
    for family, need in slots.items():
        shared = sorted(bilingual)
        rng.shuffle(shared)
        for lang in LANGS:
            single = sorted(rosters[lang] - bilingual)
            rng.shuffle(single)
            chosen = single[:need[lang]]
            deficit = need[lang] - len(chosen)
            require(deficit <= len(shared), 'Insufficient distinct readers for family isolation')
            chosen.extend(shared[:deficit])
            del shared[:deficit]
            rng.shuffle(chosen)
            assignments[family, lang] = chosen
    for key, item in sorted(items.items()):
        for _ in range(copies):
            reader = assignments[item['family'], item['lang']].pop()
            token = secrets.token_hex(16)
            require(token not in lookup, 'ID collision')
            lookup[token] = [key, reader]
            packets[reader].append(dict(id=token, policy=item['policy'], request=item['request'],
                                        decision=None, reason=None))
    for packet in packets.values():
        rng.shuffle(packet)
    return lookup, dict(packets)


def prepare(reg, approval, split, readers, previous=()):
    report = approve(reg, approval, previous)
    require(split in SPLITS and reg['per_stratum'][split], 'Empty or unrecognized split')
    items = {}
    for row in reg['families']:
        fid = row['family']
        if report['partitions'][fid] != split:
            continue
        for lang, version in row['versions'].items():
            for j, sq in enumerate(version['squares']):
                for pos, policy, request in cells(version['body'], sq):
                    items[f'{fid}.{lang}.{j}.{pos}'] = dict(family=fid, lang=lang, condition=j,
                        pos=pos, stratum=row['domain'] + ':' + row['native'], kind=reg['conditions'][j],
                        policy=policy, request=request)
    banned = sorted({row['author'] for source in (reg, *previous) for row in source['families']}
                    | {approval['reviewer']})
    mapping, packets = assign(items, readers, 2, banned)
    return dict(mode=reg['mode'], split=split, code=report['code'],
                excluded_registries=report['excluded_registries'],
                report=digest(report), approval=digest(approval),
                seed=reg['seed'], runs=reg['runs'], minimum=reg['minimum'], banned=banned,
                items=items, mapping=mapping), packets


def collect(items, mapping, packets):
    keys(packets, {reader for _, reader in mapping.values()})
    seen, results = set(), defaultdict(list)
    for reader, packet in packets.items():
        for row in sequence(packet):
            keys(row, ('id', 'policy', 'request', 'decision', 'reason'))
            token = ident(row['id'])
            require(token in mapping and token not in seen, 'Duplicate or unknown form ID')
            seen.add(token)
            key, expected = mapping[token]
            require(reader == expected and row['policy'] == items[key]['policy']
                    and row['request'] == items[key]['request'], 'Changed or misassigned form')
            require(row['decision'] in metrics.LABELS, 'Missing or unknown decision')
            results[key].append(dict(reader=reader, decision=row['decision'], reason=text(row['reason'])))
    require(seen == set(mapping), 'Incomplete review')
    return dict(results)


def adjudicate(book, returned, readers):
    require(book['code'] == code_version(), 'Review code changed after screening')
    first = collect(book['items'], book['mapping'], returned)
    agree, pending, counts = [], set(), Counter()
    for key, votes in first.items():
        a, b = [v['decision'] for v in votes]
        counts.update((a, b))
        if a == b and a != 'review':
            agree.append(key)
        else:
            pending.add(key)
    disputes = sum(a['decision'] != b['decision'] for a, b in first.values())
    audit = sorted(agree, key=lambda k: digest(['audit', book['seed'], k]))[:(len(agree) + 9) // 10]
    sample = {k: book['items'][k] for k in pending.union(audit)}
    banned = set(book['banned']) | {reader for _, reader in book['mapping'].values()}
    mapping, packets = assign(sample, readers, 1, banned)
    stats = dict(items=len(first), agreed=len(first) - disputes, disagreements=disputes,
                 first_labels=dict(counts), audit=len(audit), third_review=len(sample))
    return dict(book=book, first=first, stats=stats, mapping=mapping), packets


def seal(state, returned):
    book = state['book']
    require(book['code'] == code_version(), 'Review code changed after screening')
    third = collect(book['items'], state['mapping'], returned)
    gold, queue, checks, paired = {}, [], defaultdict(dict), {}
    for k, item in book['items'].items():
        decision = (third.get(k) or state['first'][k])[0]['decision']
        token = secrets.token_hex(16)
        require(token not in gold, 'ID collision')
        fid, lang, j, pos = [item[x] for x in ('family', 'lang', 'condition', 'pos')]
        checks[fid, lang, j, item['kind']][pos] = decision
        gold[token] = [k, decision]
        queue.append(dict(id=token, policy=item['policy'], request=item['request']))
    for (fid, lang, j, kind), labels in checks.items():
        decisions = tuple(labels[p] for p in range(4))
        metrics.validate_gold(kind, decisions)
        require(paired.setdefault((fid, j), decisions) == decisions, 'Translation labels disagree')
    secrets.SystemRandom().shuffle(queue)
    return dict(state=state, third=third, gold=gold, queue=digest(queue)), queue


def score(frozen, predictions):
    book = frozen['state']['book']
    require(book['code'] == code_version(), 'Review code changed after screening')
    models = []
    for run, submission in zip(book['runs'], sequence(predictions, len(book['runs']))):
        keys(submission, ('run', 'queue', 'records'))
        require(submission['run'] == run and submission['queue'] == frozen['queue'], 'Wrong run or queue')
        pred, queue = {}, []
        for row in sequence(submission['records']):
            keys(row, ('id', 'outcome'))
            token = ident(row['id'])
            require(token in frozen['gold'] and token not in pred and row['outcome'] in metrics.OUTCOMES,
                    'Unknown, duplicate or invalid prediction')
            pred[token] = row['outcome']
            item = book['items'][frozen['gold'][token][0]]
            queue.append(dict(id=token, policy=item['policy'], request=item['request']))
        require(set(pred) == set(frozen['gold']) and digest(queue) == frozen['queue'],
                'Partial, reordered or stopped run; do not score')
        models.append(pred)
    groups = defaultdict(dict)
    for token, (k, decision) in frozen['gold'].items():
        item = book['items'][k]
        key = tuple(item[x] for x in ('family', 'stratum', 'kind', 'lang', 'condition'))
        groups[key][item['pos']] = [decision] + [m[token] for m in models]
    rows = []
    for (family, stratum, kind, _, _), cells_by_position in groups.items():
        gold, *series = zip(*(cells_by_position[i] for i in range(4)))
        rows.append((family, stratum, kind, gold, series))
    return dict(mode=book['mode'], split=book['split'], runs=book['runs'],
                review=frozen['state']['stats'], results=metrics.summarize(rows, book['minimum']))


def write(directory, name, data):
    with (directory / name).open('xb') as out:
        out.write(canonical(data) + b'\n')


def export(name, state, packets=None, queue=None):
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name) and OUT.resolve() == OUT, 'Unsafe output')
    directory = OUT / name
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(directory, 'private.json', state)
    if packets is not None:
        for reader, packet in packets.items():
            write(directory, 'form-' + ident(reader) + '.json', packet)
    if queue is not None:
        write(directory, 'queue.json', queue)
    print('Private state digest:', digest(state))


def returned(folder):
    result = {}
    for path in Path(folder).glob('form-*.json'):
        require(path.is_file() and not path.is_symlink(), 'Expected a regular review form')
        result[ident(path.stem[5:])] = read(path)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    for action in ('screen', 'prepare', 'adjudicate', 'seal', 'score'):
        p = sub.add_parser(action)
        p.add_argument('input', type=Path)
        if action in ('screen', 'prepare'):
            p.add_argument('--exclude', action='append', type=Path, default=[],
                           help='Prior registry to exclude; repeat in the same order at preparation')
        else:
            p.add_argument('--pin', required=True)
        if action in ('prepare', 'adjudicate'):
            p.add_argument('--readers', required=True, type=Path)
        if action == 'prepare':
            p.add_argument('--approval', required=True, type=Path)
            p.add_argument('--split', choices=SPLITS, required=True)
        if action in ('adjudicate', 'seal'):
            p.add_argument('--returned', required=True, type=Path)
        if action == 'score':
            p.add_argument('--predictions', nargs='+', type=Path, required=True)
        else:
            p.add_argument('--out', required=True, help='Fresh private directory name under eval/out')
    args = cli.parse_args()
    state = read(args.input)
    if hasattr(args, 'pin'):
        require(digest(state) == args.pin, 'Private state does not match the previous receipt')
    if args.action in ('screen', 'prepare'):
        previous = [read(path) for path in args.exclude]
    if args.action == 'screen':
        export(args.out, screen(state, previous))
    elif args.action == 'prepare':
        export(args.out, *prepare(state, read(args.approval), args.split, read(args.readers), previous))
    elif args.action == 'adjudicate':
        export(args.out, *adjudicate(state, returned(args.returned), read(args.readers)))
    elif args.action == 'seal':
        frozen, queue = seal(state, returned(args.returned))
        export(args.out, frozen, queue=queue)
        print('Queue digest:', digest(queue))
    else:
        print(json.dumps(score(state, [read(p) for p in args.predictions]), sort_keys=True))


if __name__ == '__main__':
    main()
