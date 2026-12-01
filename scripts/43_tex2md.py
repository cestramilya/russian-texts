"""Convert paper/main.tex to a Markdown rendering (paper/main.md).

Uses main.aux for resolved \\ref numbers and main.bbl for citation labels,
so the Markdown matches the compiled PDF numbering.
"""
import io
import re
from pathlib import Path

ROOT = Path(r'C:\Users\Azim\Desktop\брифли\baselines\paper')
tex = io.open(ROOT / 'main.tex', encoding='utf-8').read()
aux = io.open(ROOT / 'main.aux', encoding='utf-8', errors='ignore').read()
bbl = io.open(ROOT / 'main.bbl', encoding='utf-8', errors='ignore').read()

# label -> number
labels = dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}', aux))

# key -> citation label text, e.g. "Barzilay and Lapata(2008)"
cite_labels = {}
for m in re.finditer(r'\\bibitem\[([^\]]*)\]\{([^}]+)\}', bbl):
    label, key = m.group(1), m.group(2)
    cite_labels[key] = label


def cite_to_text(label):
    m = re.match(r'^(.*?)\((\d{4}[a-z]?)\)$', label.strip())
    if not m:
        return label
    authors, year = m.group(1).strip(), m.group(2)
    return f'{authors}, {year}'


def replace_cites(s):
    def fmt(keys):
        parts = []
        for k in [x.strip() for x in keys.split(',')]:
            lab = cite_labels.get(k)
            parts.append(cite_to_text(lab) if lab else k)
        return '; '.join(parts)

    s = re.sub(r'\\citep\*?\{([^}]*)\}', lambda m: '(' + fmt(m.group(1)) + ')', s)
    s = re.sub(r'\\citet\*?\{([^}]*)\}', lambda m: fmt(m.group(1)).replace(', ', ' (', 1) + ')'
               if False else fmt(m.group(1)), s)
    return s


def clean(s):
    s = replace_cites(s)
    s = re.sub(r'\\ref\{([^}]+)\}', lambda m: labels.get(m.group(1), m.group(1)), s)
    s = re.sub(r'\\label\{[^}]+\}', '', s)
    s = re.sub(r'\\textbf\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', r'**\1**', s)
    s = re.sub(r'\\emph\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', r'*\1*', s)
    s = re.sub(r'\\texttt\{([^{}]*)\}', r'`\1`', s)
    s = re.sub(r'\\hspace\{[^}]*\}', ' ', s)
    s = s.replace('\\%', '%').replace('\\S', '§').replace('---', '—').replace('--', '–')
    s = s.replace('~', ' ')
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', '', s)
    s = re.sub(r'[{}]', '', s)
    s = re.sub(r'[ \t]+', ' ', s)
    return s.strip()


def tabular_to_md(block):
    rows = []
    for raw in block.split('\\\\'):
        raw = raw.strip()
        if not raw or '\\toprule' in raw and '&' not in raw:
            continue
        raw = raw.replace('\\toprule', '').replace('\\midrule', '').replace('\\bottomrule', '')
        if '&' not in raw:
            continue
        cells = [clean(c) for c in raw.split('&')]
        rows.append(cells)
    if not rows:
        return ''
    width = max(len(r) for r in rows)
    rows = [r + [''] * (width - len(r)) for r in rows]
    out = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '|'.join([' --- '] * width) + '|']
    for r in rows[1:]:
        out.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(out)


body = tex[tex.index('\\begin{document}') + len('\\begin{document}'):]
body = body[:body.index('\\bibliographystyle')]

body = re.sub(r'\\maketitle', '', body)
body = re.sub(r'\\title\{.*?\}\s*\\author\{.*?\}\s*\\date\{\}', '', body, flags=re.S)

# abstract
m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, flags=re.S)
abstract = clean(m.group(1)) if m else ''
body = body[:m.start()] + body[m.end():]

# floats
def figure(md):
    cap = re.search(r'\\caption\{(.*?)\}\s*(?:\\label\{[^}]+\})?\s*\\end\{figure\}', md.group(0), flags=re.S)
    img = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', md.group(0))
    label = re.search(r'\\label\{([^}]+)\}', md.group(0))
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
    md_tab = tabular_to_md(tab.group(1)) if tab else ''
    return f'\n**Table {num}.** {caption}\n\n{md_tab}\n'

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
    m = re.match(r'\\begin\{enumerate\}(.*)', s)
    if m:
        continue
    if s.startswith('\\item'):
        out.append('- ' + clean(s[len('\\item'):]))
        continue
    if s.startswith('\\end{enumerate}'):
        continue
    if s.startswith('![') or s.startswith('**Table') or s.startswith('**Figure') or s.startswith('|'):
        out.append(s)
        continue
    out.append(clean(s))

text = '\n'.join(out)
text = re.sub(r'\n{3,}', '\n\n', text)

md = f"""# Selection Without a Story: Why Extractive and Abstractive Baselines Fail on Book-Length Russian Fiction, and What to Add

*Anonymous TACL submission. Markdown rendering of `main.pdf` (TACL 2021 v1 format, 10 pages).*

**Abstract.** {abstract}

{text.strip()}

## References

"""
for m in re.finditer(r'\\bibitem\[([^\]]*)\]\{([^}]+)\}\n(.*?)(?=\\bibitem|\\end\{thebibliography\})', bbl, flags=re.S):
    entry = re.sub(r'\\newblock\s*', ' ', m.group(3))
    entry = entry.replace('\n', ' ')
    md += '- ' + clean(entry).strip() + '\n'

io.open(ROOT / 'main.md', 'w', encoding='utf-8', newline='\n').write(md)
print('chars', len(md))
print(md[:1200])
