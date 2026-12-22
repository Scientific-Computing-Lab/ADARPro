# ADARpro working manuscript

[Main article](main.pdf) · [Supplementary Methods](supplementary.pdf) · [Figure plan](FIGURES.md)

Edit [main.tex](main.tex) and [supplementary.tex](supplementary.tex). The title is a working label. The abstract, significance statement, Discussion, Supplementary Results, figures and author information remain open. The two broad SI pointers in Results will need specific targets when Supplementary Results are in place.

## Numerical sources

[biology_claims.csv](biology_claims.csv) maps the current results to the [experiment tables](../experiments/biology/tables/). Run `python scripts/build_biology_claims.py` from the root to regenerate this ledger and its LaTeX commands. The sampling and local-context comparisons still use previously verified macros in [generated/quantitative_claims.tex](generated/quantitative_claims.tex) and their [earlier ledger](numerical_claim_ledger.csv).

The figure, table and claim generators from the previous version remain available for the historical analyses. The active manuscript build uses the saved aggregate tables. The previous figures and their source files remain separate from the current PDFs.

## Typesetting

Compile the supplement and then the article with the bundled PNAS template, pdfLaTeX and BibTeX. The [template notes](template/README.md) document the template source. Verify the PDFs with `python scripts/check_biology_paper.py` after compiling. This check requires pdftotext from Poppler.
