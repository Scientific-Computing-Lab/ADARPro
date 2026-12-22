# ADARpro benchmark experiments

The main comparison combines a graph network, a target-local convolutional network and a convolutional network trained on drawings of RNA folds. Five fits contribute to each network score. A logistic regression combines the three scores with 38 annotations. The transfer and length comparisons use different sets of inputs.

## What runs from a checkout

These checks use aggregate results, fitted coefficients and synthetic inputs. The claims script uses the Python standard library. The other checks need NumPy, pandas, SciPy, scikit-learn and a C compiler named gcc.

```sh
python scripts/build_biology_claims.py --check
python experiments/biology/verify.py
python experiments/biology/analysis/benchmark/final_evaluation/test_evaluation.py
```

The [claims ledger](../../paper/biology_claims.csv) records the source and calculation for each generated value. The [model inventory](analysis/benchmark/final_evaluation/checked/candidate.json) records coefficient hashes, reader checkpoint identifiers and classification thresholds. [verify.py](verify.py) checks the input counts, model files and thresholds, then compares two calculations of the predicted probabilities on synthetic features. The separate evaluation tests exercise identifier alignment, thresholding, tied ranks and clustered resampling.

## Reading the outputs

- [Human metrics](tables/human.csv) and [paired differences](tables/human_paired.csv) cover the five datasets. The model named `human` is ADARpro. The `equal3` control averages three log odds. The fitted comparison changes both the weights and the annotations. The mean row weights the five datasets equally. Error totals count observations, including overlaps with Combined.
- In the matched length comparison, A trains and scores whole duplexes. B applies the whole-duplex networks to windows and refits the regression. C trains and scores on windows. Each uses 24 annotations. Windows were derived from endogenous duplexes.
- [Transfer metrics](tables/species.csv) and [paired differences](tables/species_paired.csv) use the same eligible sites for all three models within each species. The artery regression uses 31 annotations. The [matched analysis](analysis/benchmark/final_evaluation/species/paired_species.py) uses the complete-case counts and resamples genomic regions. The generic evaluation module retains the original roster sizes for its separate coverage check.
- The remaining tables summarize development comparisons. The picture, distance and paired tables store differences on the original metric scale. Columns named `pp` are in percentage points. [Training](tables/training.csv) and [benchmark](tables/benchmark.csv) give the observation and distinct-site counts.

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
