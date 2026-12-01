"""Convert paper/main.tex to a Markdown rendering (paper/main.md)."""
import io
import re
from pathlib import Path

ROOT = Path(r'C:\Users\Azim\Desktop\брифли\baselines\paper')
tex = io.open(ROOT / 'main.tex', encoding='utf-8').read()
aux = io.open(ROOT / 'main.aux', encoding='utf-8', errors='ignore').read()
bbl = io.open(ROOT / 'main.bbl', encoding='utf-8', errors='ignore').read()

labels = dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}', aux))
cite_labels = {}
for m in re.finditer(r'\\bibitem\[([^\]]*)\]\{([^}]+)\}', bbl):
    cite_labels[m.group(2)] = m.group(1)

MATH = {
    '\\rho': 'ρ', '\\Delta': 'Δ', '\\mu': 'μ', '\\pm': '±', '\\rightarrow': '→',
    '\\times': '×', '\\le': '≤', '\\ge': '≥', '\\dots': '…', '\\in': '∈',
    '\\alpha': 'α', '\\beta': 'β', '\\log': 'log', '\\max': 'max', '\\min': 'min',
}


def math_to_text(seg):
    for k, v in MATH.items():
        seg = seg.replace(k, v)
    seg = re.sub(r'\\text\{([^{}]*)\}', r'\1', seg)
    seg = re.sub(r'\\(?:mathrm|mathbf|mathit)\{([^{}]*)\}', r'\1', seg)
    seg = re.sub(r'\\[,;!:]', ' ', seg)
    seg = re.sub(r'\\([a-zA-Z]+)', r'\1', seg)
    seg = seg.replace('{', '').replace('}', '')
    return re.sub(r'\s+', ' ', seg).strip()


def protect_math(s):
    store = []

    def keep(m):
        store.append(math_to_text(m.group(1)))
        return f'\x00{len(store) - 1}\x00'

    return re.sub(r'\$([^$]+)\$', keep, s), store


def restore_math(s, store):
    return re.sub(r'\x00(\d+)\x00', lambda m: store[int(m.group(1))], s)


def cite_to_text(label):
    m = re.match(r'^(.*?)\((\d{4}[a-z]?)\)$', label.strip())
    if not m:
        return label
    return f'{m.group(1).strip()}, {m.group(2)}'


def replace_cites(s):
    def fmt(keys):
        return '; '.join(cite_to_text(cite_labels.get(k.strip(), k)) for k in keys.split(','))

    s = re.sub(r'\\citep\*?\{([^}]*)\}', lambda m: '(' + fmt(m.group(1)) + ')', s)
    s = re.sub(r'\\citet\*?\{([^}]*)\}', lambda m: fmt(m.group(1)), s)
    return s


def clean(s):
    s = replace_cites(s)
    s = re.sub(r'\\ref\{([^}]+)\}', lambda m: labels.get(m.group(1), m.group(1)), s)
    s = re.sub(r'\\label\{[^}]+\}', '', s)
    s, store = protect_math(s)
    s = re.sub(r'\\textbf\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', r'**\1**', s)
    s = re.sub(r'\\emph\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', r'*\1*', s)
    s = re.sub(r'\\texttt\{([^{}]*)\}', r'`\1`', s)
    s = re.sub(r'\\hspace\{[^}]*\}', ' ', s)
    s = s.replace('\\%', '%').replace('\\S', '§').replace('---', '—').replace('--', '–')
    s = s.replace('~', ' ')
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', '', s)
    s = re.sub(r'[{}]', '', s)
    s = restore_math(s, store)
    return re.sub(r'[ \t]+', ' ', s).strip()


def tabular_to_md(block):
    rows = []
    for raw in block.split('\\\\'):
        raw = raw.strip()
        raw = raw.replace('\\toprule', '').replace('\\midrule', '').replace('\\bottomrule', '')
        if '&' not in raw:
            continue
        rows.append([clean(c) for c in raw.split('&')])
    if not rows:
        return ''
    width = max(len(r) for r in rows)
    rows = [r + [''] * (width - len(r)) for r in rows]
    out = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '|'.join([' --- '] * width) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
    return '\n'.join(out)


body = tex[tex.index('\\begin{document}') + len('\\begin{document}'):]
body = body[:body.index('\\bibliographystyle')]
body = re.sub(r'\\maketitle', '', body)
body = re.sub(r'\\title\{.*?\}\s*\\author\{.*?\}\s*\\date\{\}', '', body, flags=re.S)

m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, flags=re.S)
abstract = clean(m.group(1)) if m else ''
body = body[:m.start()] + body[m.end():]


def figure(md):
    block = md.group(0)
    cap = re.search(r'\\caption\{(.*?)\}\s*(?:\\label\{[^}]+\})?\s*\\end\{figure\}', block, flags=re.S)
    img = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', block)
    label = re.search(r'\\label\{([^}]+)\}', block)
    num = labels.get(label.group(1), '?') if label else '?'
    caption = clean(cap.group(1)) if cap else ''
    return f'\n![Figure {num}]({img.group(1) if img else ""})\n\n**Figure {num}.** {caption}\n'


body = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', figure, body, flags=re.S)


def table(md):
    block = md.group(0)
    cap = re.search(r'\\caption\{(.*?)\}\s*\\label\{([^}]+)\}', block, flags=re.S)
    num = labels.get(cap.group(2), '?') if cap else '?'
    caption = clean(cap.group(1)) if cap else ''
    tab = re.search(r'\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}', block, flags=re.S)
    return f'\n**Table {num}.** {caption}\n\n{tabular_to_md(tab.group(1)) if tab else ""}\n'


body = re.sub(r'\\begin\{table\}.*?\\end\{table\}', table, body, flags=re.S)

out = []
sec = sub = 0
for chunk in body.split('\n'):
    s = chunk.strip()
    if not s:
        out.append('')
        continue
    m = re.match(r'\\section\{(.*)\}', s)
    if m:
        sec += 1
        sub = 0
        out.append(f'\n## {sec}. {clean(m.group(1))}\n')
        continue
    m = re.match(r'\\subsection\{(.*)\}', s)
    if m:
        sub += 1
        out.append(f'\n### {sec}.{sub} {clean(m.group(1))}\n')
        continue
    m = re.match(r'\\paragraph\{(.*)\}\s*(.*)', s)
    if m:
        out.append(f'\n**{clean(m.group(1))}** {clean(m.group(2))}\n')
        continue
    if s.startswith('\\begin{enumerate}') or s.startswith('\\end{enumerate}'):
        continue
    if s.startswith('\\item'):
        out.append('- ' + clean(s[len('\\item'):]))
        continue
    if s.startswith(('![', '**Table', '**Figure', '|')):
        out.append(s)
        continue
    out.append(clean(s))

text = re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()

md = f"""# Selection Without a Story: Why Extractive and Abstractive Baselines Fail on Book-Length Russian Fiction, and What to Add

*Anonymous TACL submission — Markdown rendering of `main.pdf` (TACL 2021 v1 submission format, 11 pages).*

**Abstract.** {abstract}

{text}

## References

"""
for m in re.finditer(r'\\bibitem\[([^\]]*)\]\{([^}]+)\}\n(.*?)(?=\\bibitem|\\end\{thebibliography\})', bbl, flags=re.S):
    entry = re.sub(r'\\newblock\s*', ' ', m.group(3)).replace('\n', ' ')
    md += '- ' + clean(entry).strip() + '\n'

io.open(ROOT / 'main.md', 'w', encoding='utf-8', newline='\n').write(md)
print('chars', len(md))
