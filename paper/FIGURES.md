# Figures for the working manuscript

The current PDFs omit figures. The drawings and source tables retained from the previous manuscript describe an earlier analysis. Their numbers and captions do not apply to this draft.

## Evidence to show

| Passage | Proposed visual | Evidence and constraints |
| --- | --- | --- |
| Benchmark and prediction task | An inverted Alu pair, one target adenosine and the grouping of sites by duplex | [Split](../experiments/biology/tables/benchmark.csv). Distinguish sites from tissue observations. |
| Complementary views of the duplex | Align the graph, target-local sequence and fold drawing on the same site. Show where the additional inputs enter. | [Architecture](../experiments/biology/analysis/benchmark/checks/s7_freeze.json). Separate RNAfold and EternaFold. |
| Development comparisons | Show paired changes for each control with its own reference. | [Picture comparisons](../experiments/biology/tables/picture_tissues.csv), [Combined](../experiments/biology/tables/picture_combined.csv) and [distances](../experiments/biology/tables/distances.csv). These increments have different baselines. |
| Human evaluation | Compare AdarEdit, equal-weight averaging and the fitted model by dataset. | [Human estimates](../experiments/biology/tables/human.csv) and [paired intervals](../experiments/biology/tables/human_paired.csv). Keep Combined distinct. |
| Species transfer | Display both references alongside the artery-trained model, with matched coverage and uncertainty. | [Transfer](../experiments/biology/tables/species.csv) and [contrasts](../experiments/biology/tables/species_paired.csv). Preserve the uncertainty for sea urchin. |
| Short windows | Show extraction and refolding, followed by the three matched length conditions. | [Human comparisons](../experiments/biology/tables/human_paired.csv). Use the matched whole-duplex control. These are endogenous sites. |

## Retired callouts

The previous main manuscript used the labels search, overview, scope, evidence, principles and locked. The supplement used s1 through s6, s-nonhuman, s7_context and s8_diagnostics. None is attached to the working text. The former search panel, burden plots, test curves and calibration panels require separate review before reuse. Recomputing curves would require additional data.

## Adding a figure

Choose the panels and their main or supplementary placement first. Supply the plotting code and aggregate sources. Add the caption, a descriptive LaTeX label after the caption and a reference at the relevant claim in the same change. Let LaTeX assign the numbers. Check every reference after the PDFs compile, especially after moving a figure between documents.
