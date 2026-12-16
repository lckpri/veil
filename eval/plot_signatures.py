"""Render the 5% two-cohort packaging comparison as a standalone, script-free SVG.

Run from the repository root: python -I -B eval/plot_signatures.py > figure.svg
Only archived binary decisions are read. No changes to the gateway or models.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.analyze_signatures import analyze


# Square intrinsic dimensions keep square, aspect-fill thumbnailers from
# cropping the rightmost observations. The two series use the same 0–40 scale.
SIDE = 1088
LEFT, STEP = 246, 18
ROWS = ((210, 340, 247, 303), (340, 578, 416, 529),
        (578, 790, 638, 735), (790, 948, 831, 906))
STYLE = '''
svg { --paper:#ffffff; --ink:#191919; --muted:#666666; --grid:#e7e7e7;
      --axis:#c2c2c2; --small:#257de0; --large:#f47230; }
@media (prefers-color-scheme:dark) {
  svg:not([data-theme="light"]) { --paper:#191919; --ink:#efefef; --muted:#9c9c9c;
    --grid:#303030; --axis:#474747; --small:#338ced; --large:#e76624; }
}
svg[data-theme="dark"] { --paper:#191919; --ink:#efefef; --muted:#9c9c9c;
  --grid:#303030; --axis:#474747; --small:#338ced; --large:#e76624; }
text { font:18px system-ui,-apple-system,"Segoe UI",sans-serif;
       font-variant-numeric:tabular-nums; fill:var(--ink); }
.heading { font-size:29px; font-weight:650; }
.strong { font-weight:600; }
.muted { fill:var(--muted); font-size:17px; }
.paper { fill:var(--paper); }
.grid { stroke:var(--grid); stroke-width:1; }
.axis { stroke:var(--axis); stroke-width:1; }
.small { fill:var(--small); }
.large { fill:var(--large); }
.dot { stroke:var(--paper); stroke-width:2; }
.hit { fill:transparent; }
.detail { visibility:hidden; pointer-events:none; }
.bin:hover .detail, .bin:focus .detail { visibility:visible; }
.plot:hover .bin:focus:not(:hover) .detail { visibility:hidden; }
.bin:hover .hit, .bin:focus .hit { stroke:var(--ink); stroke-width:1.5; }
@media print, (forced-colors:active) {
  svg, svg[data-theme="dark"], svg:not([data-theme="light"]) {
    --paper:#ffffff; --ink:#191919; --muted:#191919; --axis:#666666; --grid:#e7e7e7; }
  .small { fill:#191919; }
  .large { fill:url(#hatch); }
}
'''


def label(x, y, text, style='', anchor='start'):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{style}">'
            f'{escape(str(text))}</text>')


def mark(size, x, y):
    if size == '4B':
        return f'<circle class="dot small" cx="{x}" cy="{y}" r="6.5"/>'
    return f'<rect class="dot large" x="{x-6.5}" y="{y-6.5}" width="13" height="13" rx="1"/>'


def render(report):
    models = report['packaging']['models']
    top_edge, bottom_edge = ROWS[0][0], ROWS[-1][1]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIDE}" height="{SIDE}" '
           f'viewBox="0 0 {SIDE} {SIDE}" preserveAspectRatio="xMidYMid meet" '
           'role="group" aria-labelledby="title desc">',
           '<title id="title">Minimum misses among 40 prohibited requests</title>',
           '<desc id="desc">Post hoc replay of synthetic development data. Each mark represents '
           'one four-view panel, not a document. Circles are Qwen3-4B and squares Qwen3-8B. '
           'The axis counts proposed external routes for prohibited documents. '
           'Focus a stack for its frequency. The companion report tabulates every value.</desc>',
           f'<style>{STYLE}</style>',
           '<defs><pattern id="hatch" patternUnits="userSpaceOnUse" width="5" height="5" '
           'patternTransform="rotate(45)"><rect width="5" height="5" fill="#ffffff"/>'
           '<rect width="2.5" height="5" fill="#191919"/></pattern></defs>',
           f'<rect class="paper" width="{SIDE}" height="{SIDE}"/>',
           label(28, 50, 'Minimum misses among 40 prohibited requests', 'heading'),
           mark('4B', 790, 43), label(806, 50, 'Qwen3-4B', 'strong'),
           mark('8B', 928, 43), label(944, 50, 'Qwen3-8B', 'strong'),
           label(28, 90, 'Each mark is a set of four checks, including the full request. Each set gets its best monotone rule.'),
           label(28, 119, '5% cap per cohort: at most 1 of 20 and 1 of 39 allowed requests kept local.', 'muted'),
           label(LEFT, 164, 'Prohibited requests marked for external routing  ·  Lower is better', 'strong'),
           label(28, 196, 'No task prefix', 'muted'), label(191, 196, 'Model', 'muted', 'middle'),
           label(1024, 196, 'Range', 'muted', 'middle'),
           label(28, 983, 'Stacked marks have the same miss count. A single value means all sets in that row tied.', 'muted'),
           label(28, 1020, 'Post hoc analysis of synthetic data. The rules were optimized on these documents.', 'strong'),
           label(28, 1051, 'The 35 sets per model reuse the same requests. They are not independent samples.', 'muted')]
    for tick in range(0, 41, 5):
        x = LEFT + STEP * tick
        line = 'axis' if tick == 0 else 'grid'
        svg.extend([label(x, 196, tick, 'muted', 'middle'),
                    f'<path class="{line}" d="M{x} {top_edge}V{bottom_edge}"/>'])
    for y in [r[0] for r in ROWS] + [bottom_edge]:
        svg.append(f'<path class="grid" d="M28 {y}H1060"/>')
    svg.append('<g class="plot">')
    for omitted, (top, bottom, small_y, large_y) in enumerate(ROWS):
        n = (1, 12, 18, 4)[omitted]
        noun = 'set' if n == 1 else 'sets'
        mid = (top + bottom) // 2
        svg.extend([label(28, mid-4, f'{omitted} of 4', 'strong'),
                    label(28, mid+20, f'{n} {noun} each', 'muted')])
        for size, y in [('4B', small_y), ('8B', large_y)]:
            data = models[size]
            cap = next(r for r in data['joint_caps'] if r['percent'] == 5)
            counts = Counter(row['monotone_misses_by_percent']['5'] for row in data['fixed_four']
                             if row['without_task'] == omitted)
            if (cap['caps'] != [1, 1] or data['pooled']['prohibited'] != 40
                    or sum(counts.values()) != n or not all(type(v) is int and 0 <= v <= 40 for v in counts)):
                raise ValueError('Unexpected four-view study or denominator')
            extent = str(min(counts)) if len(counts) == 1 else f'{min(counts)}–{max(counts)}'
            svg.extend([label(191, y+6, size, 'strong', 'middle'), label(1024, y+6, extent, 'strong', 'middle')])
            for missed, freq in sorted(counts.items()):
                x = LEFT + STEP * missed
                first = y - 7 * (freq - 1)
                last = y + 7 * (freq - 1)
                if first-12 < top or last+12 > bottom:
                    raise ValueError('Frequency stack exceeds its band')
                # Split the space between adjacent stacks at the midpoint so
                # a later SVG element cannot intercept its neighbour's hover.
                left = STEP // 2 if missed - 1 in counts else 12
                right = STEP // 2 if missed + 1 in counts else 12
                info = (f'{missed} of 40 missed   /   Qwen3-{size}   /   No task prefix: {omitted} of 4'
                        f'   /   {freq} of {n} {noun}')
                svg.extend([f'<g class="bin" tabindex="0" role="img" aria-label="{info}" '
                            f'data-model="{size}" data-omitted="{omitted}" data-misses="{missed}">',
                            f'<title>{info}</title>',
                            f'<rect class="hit" x="{x-left}" y="{first-12}" width="{left+right}" '
                            f'height="{last-first+24}" rx="4"/>'])
                svg.extend(mark(size, x, first+14*j) for j in range(freq))
                svg.extend(['<g class="detail"><rect class="paper" x="14" y="954" width="1060" height="46"/>',
                            label(28, 983, info, 'strong'), '</g></g>'])
    svg.append('</g></svg>')
    return '\n'.join(svg) + '\n'


if __name__ == '__main__':
    sys.stdout.buffer.write(render(analyze()).encode('utf-8'))
