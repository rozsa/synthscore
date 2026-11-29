# TabGenEval comparison evidence

Recorded outputs for the comparison in
[comparison_with_tabgeneval.md](../../comparison_with_tabgeneval.md):

- `tabgeneval_stats.csv` — every emitted statistic for the recorded run
- `aligned_complements.json` — Shape/Trend components scored on identical rows
- `environment.json` — Python and package versions for that run

To regenerate the full serialized TabGenEval and SynthScore reports, from the
repository root:

```sh
python -m pip install -e .
python -m pip install 'git+https://github.com/granica-ai/tabgen-eval.git@2c66c1f7f2b238bf8a8994f69f83340311b28760'
TABGEN_EVAL_CPU_CACHE=/tmp/tabgeneval-cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/compare_tabgeneval.py /tmp/tabgeneval-comparison-1309
```
