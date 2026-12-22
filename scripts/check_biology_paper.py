"""Check the active article, aggregate macros and typeset outputs."""
from pathlib import Path
import re
import subprocess

PAPER = Path(__file__).resolve().parents[1] / 'paper'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    bibliography = set(re.findall(r'@\w+\{([^,]+),', (PAPER / 'references.bib').read_text()))
    definitions = {}
    for path in ['generated/quantitative_claims.tex', 'biology_claims.tex']:
        definitions.update(re.findall(r'command\{\\(\w+)\}\{([^{}]+)\}', (PAPER / path).read_text()))
    for doc in ['main','supplementary']:
        tex = (PAPER / (doc + '.tex')).read_text()
        keys = {k for group in re.findall(r'\\cite\{([^}]+)\}', tex) for k in group.split(',')}
        check(keys <= bibliography, sorted(keys - bibliography))
        labels = re.findall(r'\\label\{([^}]+)\}', tex)
        check(len(set(labels)) == len(labels), 'duplicate labels')
        refs = set(re.findall(r'\\(?:ref|pageref|autoref)\*?\{([^}]+)\}', tex))
        check(refs <= set(labels), sorted(refs - set(labels)))
        check(not re.search(r'\b(?:Figs?\.|Figures?)\s*[~ ]?S?\d', tex), 'hard-coded figure reference')
        check(not re.search(r'\\(?:includesvg|includegraphics)(?:\[[^]]*\])?\{figures/figure[0-9S_]', tex),
              'historical figure asset requires review')
        pdf = PAPER / (doc + '.pdf')
        text = subprocess.check_output(['pdftotext', '-raw', str(pdf), '-'], text=True)
        check('??' not in text and not re.search(r'\(\s*\?\s*\)', text), 'unresolved reference')
        for macro in set(re.findall(r'\\(Bio[A-Za-z]+)\{\}', tex)):
            value = definitions[macro].lstrip('-')
            check(value in text, f'{doc} PDF missing {macro} ({value})')
        if doc == 'main':
            for word in ['Introduction', 'Results', 'Discussion', 'Materials and Methods']:
                check(word in text, word)
        else:
            check('Supplementary Methods' in text, 'supplement heading')
            for i in range(tex.count(r'\begin{longtable}')):
                check(f'Table S{i+1}' in text, f'missing table label S{i+1}')
        print(doc, len(keys), 'citations checked, all aggregate commands resolved')


if __name__ == '__main__':
    main()
