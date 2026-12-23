# ADARpro benchmark experiments

The main comparison combines a graph network, a target-local convolutional network and a convolutional network trained on drawings of RNA folds. Five fits contribute to each network score. A logistic regression combines the three scores with 38 annotations. The transfer and length comparisons use different sets of inputs.

## What runs from a checkout

These checks use aggregate results, fitted coefficients and synthetic inputs. The claims and decomposition scripts use the Python standard library. The other checks need NumPy, pandas, SciPy, scikit-learn and a C compiler named gcc.

```sh
python scripts/build_biology_claims.py --check
python experiments/biology/verify.py
python experiments/biology/analysis/benchmark/final_evaluation/test_evaluation.py
python experiments/biology/analysis/benchmark/within_duplex/test_within_auc.py
python experiments/biology/analysis/benchmark/within_duplex/decompose.py --check
python experiments/biology/analysis/benchmark/within_duplex/test_decompose.py
```

The [claims ledger](../../paper/biology_claims.csv) records the source and calculation for each generated value. The [model inventory](analysis/benchmark/final_evaluation/checked/candidate.json) records coefficient hashes, reader checkpoint identifiers and classification thresholds. [verify.py](verify.py) checks the input counts, model files and thresholds, then compares two calculations of the predicted probabilities on synthetic features. The separate evaluation tests exercise identifier alignment, thresholding, tied ranks and clustered resampling.

## Reading the outputs

- [Human metrics](tables/human.csv) and [paired differences](tables/human_paired.csv) cover the five datasets. The model named `human` is ADARpro. The `equal3` control averages three log odds. The fitted comparison changes both the weights and the annotations. The mean row weights the five datasets equally. Error totals count observations, including overlaps with Combined.
- In the matched length comparison, A trains and scores whole duplexes. B applies the whole-duplex networks to windows and refits the regression. C trains and scores on windows. Each uses 24 annotations. Windows were derived from endogenous duplexes.
- [Transfer metrics](tables/species.csv) and [paired differences](tables/species_paired.csv) use the same eligible sites for all three models within each species. The artery regression uses 31 annotations. The [matched analysis](analysis/benchmark/final_evaluation/species/paired_species.py) uses the complete-case counts and resamples genomic regions. The generic evaluation module retains the original roster sizes for its separate coverage check.
- [Within-duplex AUROC](tables/within_auc.csv) and [coverage](tables/within_duplex_coverage.csv) compare the final human predictors on adenosines sharing a duplex.
- [AUROC decomposition](tables/duplex_decomposition.csv) and [within-minus-between gaps](tables/duplex_gaps.csv) distinguish comparisons within a duplex from those across duplexes.
- The remaining tables summarize development comparisons. The picture, distance and paired tables store differences on the original metric scale. Columns named `pp` are in percentage points. [Training](tables/training.csv) and [benchmark](tables/benchmark.csv) give the observation and distinct-site counts.

## Within-duplex discrimination

Overall AUROC includes comparisons between sites in different duplexes. How often does a model rank a highly edited site above a low-editing site in the **same** duplex? We asked this question after the main evaluation and used the saved ADARpro and AdarEdit scores without refitting either model. The comparison concerns endogenous human RNA. The sites can be far apart, and guide-induced bystander editing remains untested.

For each dataset (`context`), a duplex was eligible if it contained both a high-editing site (≥15%) and a low-editing site (<1%). Ties received half credit. The coverage table gives the total numbers of sites and duplexes, the counts of eligible and single-class duplexes (`high_only`, `low_only`), and the numbers of sites of each class included and excluded. The `comparisons` column sums the number of high sites times the number of low sites in each eligible duplex.

- **Primary estimate.** In `within_auc.csv`, select `weighting=equal_duplex` and `context=mean5`. Each eligible duplex contributed equally within its dataset. Each of the five datasets then contributed equally to the mean.
- **Sensitivity analyses.** The `comparison_weighted` rows give every high–low comparison equal weight within its dataset. The `mean4` rows exclude Combined because its observations overlap the four individual tissues.
- **Units and intervals.** The model columns give AUROCs on the 0–1 scale. The `delta_pp` column gives the difference in percentage points, calculated as 100 × (ADARpro AUROC − AdarEdit AUROC) before rounding. The `lower95_pp` and `upper95_pp` columns give the 2.5th and 97.5th percentiles of paired differences in percentage points. Individual dataset intervals are descriptive.

The [analysis](analysis/benchmark/within_duplex/within_auc.py) uses 5,000 resamples of the sorted union of 179 duplexes with replacement (NumPy `default_rng`, seed 20260821). Each draw is shared across datasets and models. Each sampled copy contributes once under either weighting scheme. The calculation renormalizes over eligible duplexes in each dataset before taking the mean. The separate [genomic distance comparison](tables/distances.csv) evaluates additional annotations during development.

To apply the functions to independently supplied scores, call `validate` for each model using the corresponding row of [human.csv](tables/human.csv) with numeric fields parsed. Supply the columns in `COLUMNS` order. Call `match` with ADARpro first and AdarEdit second, then pass the five matched tables keyed by dataset to `compare(tables, union_size=179)`. The [synthetic tests](analysis/benchmark/within_duplex/test_within_auc.py) demonstrate the calculation without site-level inputs from the benchmark.

The [claims ledger](../../paper/biology_claims.csv) uses `BioDuplexReference`, `BioDuplexFinal` and `BioDuplexGain` for the primary comparison. The suffixes `Low` and `High` on the gain give its interval. The prefixes `BioDuplexWeighted` and `BioDuplexTissues` identify the sensitivity analyses. The earlier `BioWithin` command refers to the development comparison.

## Within, between and pooled AUROC

Across the five human datasets, an average of 99.38% of all high–low comparisons involved sites on different duplexes. This explains why pooled AUROC closely tracks between-duplex AUROC. In every dataset, both models ranked sites more accurately when they shared a duplex. ADARpro improved on AdarEdit in both settings. Its observed gain was larger between duplexes in each dataset.

This secondary analysis is descriptive. The [decomposition script](analysis/benchmark/within_duplex/decompose.py) reproduces both tables from [human.csv](tables/human.csv), [within_duplex_coverage.csv](tables/within_duplex_coverage.csv) and the `comparison_weighted` rows of [within_auc.csv](tables/within_auc.csv). Pooled AUROC gives equal weight to each high–low comparison. The primary equal-duplex estimate above answers a separate question.

For each dataset, let T be the number of high sites times the number of low sites, and W the number of high–low comparisons within a duplex. A duplex containing only one class still contributes to between-duplex comparisons. For each model the calculation uses

```text
between AUROC = (T × pooled AUROC − W × within AUROC) / (T − W)
```

The script recovers integer counts in units of half a win, verifies that the two components sum to the pooled count and checks the reconstructed AUROCs against the source tables. In the decomposition table, divide each model's `twice_wins` by twice the number of comparisons to recover its AUROC. The `share_pct` field gives the percentage of all comparisons in the category. Ranking error is 100 × (1 − AUROC), with a tie counting as half an error. It measures how often the model reverses the order of two sites, distinct from classification at a threshold.

The `gain_pp` column gives ADARpro minus AdarEdit in percentage points. The [gap table](tables/duplex_gaps.csv) gives within minus between in percentage points for each model. The `mean5` and `mean4` rows average the dataset-specific estimates equally after partitioning. Counts are blank for means because Combined overlaps the individual tissues. The aggregate data do not supply paired confidence intervals for the new contrasts.

Run `decompose.py --check` as shown above to verify the published tables, or replace `--check` with `--output-dir <directory>` to write fresh copies. The [claims ledger](../../paper/biology_claims.csv) uses `BioPartition` for the five-dataset summaries and `BioPartitionTissues` for the four individual tissues. The existing `BioDuplex` commands retain their original definitions.

## Research code and external inputs

The files under [analysis/benchmark](analysis/benchmark/) expose the computations used in the study. Start with the [architecture and ordered features](analysis/benchmark/checks/s7_freeze.json). The exported configuration has its own digest because resource paths and source files were adapted for distribution. The original fit files retain the digest of the training record.

| Analysis | Implementation |
| --- | --- |
| Picture controls and Combined training | [Picture comparisons](analysis/benchmark/picture_addin/) and [image network](adarpro/short_context/ideas/I8_fold_accessibility/C_picture_cnn/c_code/src/adarpro/models/multitask_oof.py) |
| Annotation comparisons, error analysis and arm editing | [Second stage](analysis/benchmark/second_stage/) |
| Whole-duplex fits and matched development controls | [Task definitions](analysis/benchmark/checks/s7_batch_proposal.csv), [training](analysis/benchmark/training_batch/scripts/train_v2.py) and [regressions](analysis/benchmark/training_batch/scripts/stages.py) |
| Matched final fits | [Configurations](analysis/benchmark/final_matched_windows/tasks.csv) and [training](analysis/benchmark/final_matched_windows/scripts/train.py) |
| Scores and uncertainty | [Feature and score assembly](analysis/benchmark/final_evaluation/assemble.py), [evaluation](analysis/benchmark/final_evaluation/evaluation.py) and [paired metrics](analysis/benchmark/second_stage/metrics.c) |

Full training and evaluation require external artifacts. A checkout alone cannot replay the GPU runs. In particular the research code expects the archived development predictions and folds, expansion tables, image banks, annotation tracks, trained reader weights, input manifests, and independently supplied reference scores. The package excludes site-level evaluation data, job directories, cluster launchers and authorization records. The configuration lists historical inputs for identification. Some checks require their original receipts.

For the research pipelines, use a separate working copy of this directory. The path `upstream` in that workspace denotes the root of the ADARpro checkout. Add its `src` and `code` directories to PYTHONPATH. Keep the picture implementation and the original sequence implementation in separate Python processes. The picture implementation extends the original package with the modules in `c_code/src`. The additional software includes PyTorch, PyTorch Geometric, PyArrow, ViennaRNA, Pillow, pysam and EternaFold. The annotation and folding scripts accept HG38_FASTA, AEI_POOL, AEI_SOURCE and ETERNAFOLD_PREFIX for external resources. The historical archive layout is retained for code that checks original inputs.

The [Supplementary Methods](../../paper/supplementary.tex) describe sampling, fitting, controls and statistical procedures.
