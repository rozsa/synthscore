"""Test how well TabPFN predicts a payout with two point masses from known inputs.

The payout is exactly 0, exactly 1,000, or an ordinary value, with
probabilities that depend on two inputs. Only the payout is generated, so there
is no column generation order to compare. For whole generated tables, see
``tabpfn_order.py``. Run from the repository root, in two steps. The first
needs the models and ``tabpfn`` (tested with 9.2.0):

    python benchmarks/tabpfn_payout.py generate --v2-classifier PATH \
        --v2-regressor PATH --v3-classifier PATH --v3-regressor PATH

It saves the data, the splits, a large true-process sample and one samples file
per series in ``outputs/samples/payout``. A series is a model with a setting:
see ``SETTINGS``. Running it again only generates the files that are missing, on
the same splits and seeds, so a new setting can be added to an earlier run. It
never overwrites a file. Use ``--series`` to choose which to generate.

To check the code, add ``--quick`` to both steps. It uses far less data and its
own folders, ``outputs/samples/payout-quick`` and ``outputs/quick``. Its results
are too noisy to compare models. Changes to report text or layout need no new
samples: run ``report`` again.

The second step reads only the saved files:

    python benchmarks/tabpfn_payout.py report

It needs ``synthscore[reporting]`` and writes in ``outputs``:

* ``tabpfn-v2-v3-automatic.pdf``: v2 and v3 against the true-process sample;
* ``tabpfn-v2-v3-automatic-holdout.pdf``: v2 and v3 against held-out rows
  only (no true-process reference), as one would without a known process;
* ``tabpfn-v2-v3-automatic-settings.pdf``: one comparison per setting, each
  changing one thing, if the files for those settings exist.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import synthscore as ss

SCHEMA = ss.TableSchema(numerical=["payout"])
DRAWS = 48  # generated payouts per held-out input
TARGET_DRAWS = 2000  # true-process payouts per held-out input
RUNS = 3  # seeded runs of each model on each split
# Sizes for checking that the pipeline works. Far too small to compare models.
QUICK = {"folds": 3, "repeats": 1, "runs": 1, "draws": 8, "target_draws": 200}
FULL = {"folds": 5, "repeats": 3, "runs": RUNS, "draws": DRAWS, "target_draws": TARGET_DRAWS}

# The settings a series can change. The default uses the spike indicator.
SETTINGS = {
    "": ("", {}),
    "-no-indicator": (", no indicator", {"indicator": False}),
}
# file name -> (model version, display name, generator options)
SERIES = {
    f"tabpfn-{version}{suffix}": (version, f"TabPFN {version}{words}", options)
    for version in ("v2", "v3")
    for suffix, (words, options) in SETTINGS.items()
}
FILES = {name: stem for stem, (_, name, _) in SERIES.items()} | {"True process": "true-process"}
# Each comparison changes one thing. Its first series is the baseline.
COMPARISONS = {
    f"Is the spike indicator needed, {version}": [f"TabPFN {version}", f"TabPFN {version}, no indicator"]
    for version in ("v2", "v3")
}
BASELINE_STREAM = 1  # keeps the baseline's random draws apart from the models'


def probabilities(inputs: pd.DataFrame) -> np.ndarray:
    """Probability of zero, ordinary and cap for each input row."""
    x1, x2 = inputs["x1"].to_numpy(), inputs["x2"].to_numpy()
    return softmax(np.column_stack((
        -0.3 - 1.5 * x1 + 0.5 * x2, np.zeros(len(x1)), -0.4 + 1.4 * x1 - 0.5 * x2,
    )), axis=1)


def centers(inputs: pd.DataFrame) -> np.ndarray:
    return 480 + 105 * inputs["x1"].to_numpy() + 65 * inputs["x2"].to_numpy()


def sample_process(inputs: pd.DataFrame, seed: int | list[int], draws: int) -> pd.DataFrame:
    """Draw payouts from the true process, ``draws`` per input row.

    Each output row is indexed by the label of its input row.
    """
    rng = np.random.default_rng(seed)
    p = probabilities(inputs)
    uniform = rng.random((draws, len(inputs)))
    ordinary = np.clip(centers(inputs) + rng.normal(0, 65, uniform.shape), 20, 980)
    payout = np.where(uniform < p[:, 0], 0.0, np.where(uniform >= 1 - p[:, 2], 1000.0, ordinary))
    return by_input(payout.ravel(), inputs, draws)


def by_input(payout: np.ndarray, inputs: pd.DataFrame, draws: int) -> pd.DataFrame:
    """Label payouts stored one full pass over the inputs at a time."""
    return pd.DataFrame({"payout": payout}, index=np.tile(inputs.index, draws))


def true_process_generator(
    train: pd.DataFrame, inputs: pd.DataFrame, seed: int, *, draws: int = DRAWS,
) -> pd.DataFrame:
    """The correct generator at the models' sample size, as a baseline."""
    return sample_process(inputs, [seed, BASELINE_STREAM], draws)


def make_data(rng: np.random.Generator, n_rows: int) -> pd.DataFrame:
    data = pd.DataFrame({"x1": rng.uniform(-2, 2, n_rows), "x2": rng.uniform(-1, 1, n_rows)})
    state = (rng.random(n_rows)[:, None] > probabilities(data).cumsum(axis=1)).sum(axis=1)
    payout = np.clip(centers(data) + rng.normal(0, 65, n_rows), 20, 980)
    payout[state == 0], payout[state == 2] = 0.0, 1000.0
    return data.assign(payout=payout)


def tabpfn_generator(
    train: pd.DataFrame, inputs: pd.DataFrame, seed: int, *, classifier: Path, regressor: Path,
    indicator: bool = True, draws: int = DRAWS,
) -> pd.DataFrame:
    """Sample payouts with TabPFN under one setting.

    With ``indicator``, a classifier samples the spike state and a regressor,
    fitted on the other rows, samples ordinary values. Without it, a regressor
    fitted on all rows samples every payout.
    """
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    steps = [ss.preprocessing.ClipBoundsStep()]
    if indicator:
        steps.insert(0, ss.preprocessing.AtomIndicatorStep())
    pipeline = ss.preprocessing.fit_table_pipeline(train[["payout"]], SCHEMA, steps)
    features = train[["x1", "x2"]].to_numpy()
    held_out = inputs[["x1", "x2"]].to_numpy()
    options = dict(device="cpu", n_estimators=1, random_state=seed)
    ordinary = np.ones(len(train), dtype=bool)
    if indicator:
        states = pipeline.training_values["payout_state"].to_numpy().astype(str)
        ordinary = states == "ordinary"
        model = TabPFNClassifier(model_path=classifier, **options)
        model.fit(features, states)
        cdf = model.predict_proba(held_out).cumsum(axis=1)
        cdf[:, -1] = 1.0
        uniform = np.random.default_rng(seed).random((draws, len(inputs)))
        sampled = model.classes_[(uniform[..., None] > cdf[None, ...]).sum(axis=-1)]

    model = TabPFNRegressor(model_path=regressor, **options)
    model.fit(features[ordinary], train["payout"].to_numpy()[ordinary])
    predicted = model.predict(held_out, output_type="full")
    torch.manual_seed(seed)
    values = np.array([
        predicted["criterion"].sample(predicted["logits"]).detach().cpu().numpy() for _ in range(draws)
    ], dtype=float)

    generated = pd.DataFrame({"payout": values.ravel()})
    if indicator:
        generated["payout_state"] = sampled.ravel().astype(str)
    decoded = pipeline.inverse_transform(generated)
    return by_input(decoded["payout"].to_numpy(), inputs, draws)


def seed_for(stream: int, *position: int) -> int:
    """A distinct random seed for each model run and each target sample."""
    state = np.random.SeedSequence([0, stream, *position]).generate_state(1)
    return int(state[0] % 2**31)


def samples_table(sample: pd.DataFrame, **keys: int) -> pd.DataFrame:
    """Add the split and seed columns. The index names each row's input."""
    return pd.DataFrame({**keys, "row": sample.index, "payout": sample["payout"].to_numpy()})


def read_table(path: Path) -> pd.DataFrame:
    # Read back exactly the numbers that were written. pandas 3.1 does so by
    # default and deprecates the option that older versions need.
    old = tuple(int(part) for part in pd.__version__.split(".")[:2]) < (3, 1)
    return pd.read_csv(path, **({"float_precision": "round_trip"} if old else {}))


def prepare_run(args: argparse.Namespace) -> None:
    """Create the data and splits once. Later runs reuse them."""
    folder = args.samples
    if (folder / "splits.csv").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    data = pd.concat([make_data(rng, 256), make_data(rng, 192)], ignore_index=True)
    strata = np.select([data["payout"] == 0, data["payout"] == 1000], ["zero", "cap"], "ordinary")
    data.to_csv(folder / "data.csv", index=False)
    ss.make_splits(
        len(data), folds=args.folds, repeats=args.repeats, stratify=strata,
    ).to_csv(folder / "splits.csv", index=False)


def save_new(table: pd.DataFrame, path: Path) -> None:
    """Write a file only when complete, so an interrupted run leaves nothing partial."""
    partial_path = path.with_name(f"partial-{path.name}")
    table.to_csv(partial_path, index=False)
    partial_path.rename(path)


def run_sizes(args: argparse.Namespace) -> dict[str, int]:
    """The sizes of this run. Later calls must match, so that files stay comparable."""
    sizes = dict(QUICK if args.quick else FULL)
    sizes.update({key: value for key in ("folds", "repeats") if (value := getattr(args, key))})
    path = args.samples / "sizes.json"
    if (args.samples / "splits.csv").exists():
        # A folder from before sizes were recorded holds a full run.
        saved = json.loads(path.read_text()) if path.exists() else FULL
        if saved != sizes:
            raise SystemExit(f"{args.samples} was made with {saved}, not {sizes}. Use another folder.")
    return sizes


def generate(args: argparse.Namespace) -> None:
    sizes = run_sizes(args)
    args.folds, args.repeats = sizes["folds"], sizes["repeats"]
    prepare_run(args)
    folder = args.samples
    if not (folder / "sizes.json").exists():
        (folder / "sizes.json").write_text(json.dumps(sizes) + "\n")
    data, splits = read_table(folder / "data.csv"), read_table(folder / "splits.csv")
    generators = {"true-process": partial(true_process_generator, draws=sizes["draws"])}
    for stem, (version, _, setting) in SERIES.items():
        classifier = getattr(args, f"{version}_classifier")
        regressor = getattr(args, f"{version}_regressor")
        generators[stem] = partial(
            tabpfn_generator, classifier=classifier, regressor=regressor, draws=sizes["draws"],
            **setting,
        )
    wanted = args.series or list(generators)
    if unknown := sorted(set(wanted) - set(generators)):
        raise SystemExit(f"unknown series {unknown}. Choose from {sorted(generators)}.")

    # Every series sees the same splits and seeds, so differences can be paired.
    groups = list(splits.groupby(["repeat", "fold"], sort=False))
    for name in wanted:
        path = folder / f"{name}.csv.gz"
        if path.exists():
            continue
        tables = []
        for (repeat, fold), rows in groups:
            train = data.iloc[rows.loc[rows["part"] == "train", "row"]]
            inputs = data.iloc[rows.loc[rows["part"] == "holdout", "row"]][["x1", "x2"]]
            for run in range(sizes["runs"]):
                drawn = generators[name](train.copy(), inputs.copy(), seed_for(0, repeat, fold, run))
                tables.append(samples_table(drawn, repeat=repeat, fold=fold, seed=run))
            print(f"{name}: sampled repeat {repeat}, fold {fold}", flush=True)
        save_new(pd.concat(tables, ignore_index=True), path)
        record = {
            "model_files": [getattr(args, f"{SERIES[name][0]}_{kind}").name
                            for kind in ("classifier", "regressor")] if name in SERIES else [],
            "setting": {key: str(value) for key, value in SERIES[name][2].items()} if name in SERIES else {},
            "runs": sizes["runs"], "draws_per_input": sizes["draws"],
            "versions": {p: metadata.version(p) for p in ("tabpfn", "torch", "numpy")},
        }
        (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")

    if not (folder / "target.csv.gz").exists():
        tables = []
        for (repeat, fold), rows in groups:
            inputs = data.iloc[rows.loc[rows["part"] == "holdout", "row"]][["x1", "x2"]]
            truth = sample_process(inputs, seed_for(1, repeat, fold), sizes["target_draws"])
            tables.append(samples_table(truth, repeat=repeat, fold=fold))
        save_new(pd.concat(tables, ignore_index=True), folder / "target.csv.gz")


def report(args: argparse.Namespace) -> None:
    folder = args.samples
    data, splits = read_table(folder / "data.csv"), read_table(folder / "splits.csv")
    truth = read_table(folder / "target.csv.gz")
    args.output.mkdir(parents=True, exist_ok=True)

    def load(names: list[str]) -> dict[str, pd.DataFrame]:
        return {name: read_table(folder / f"{FILES[name]}.csv.gz") for name in names}

    def write(
        stem: str, samples: dict, target: pd.DataFrame | None, *,
        references: list[str] | None = None, **options,
    ) -> None:
        # Only name references that are present; the holdout report omits the
        # true process so it cannot be misread as "models beat truth."
        refs = [name for name in (references or []) if name in samples]
        result = ss.evaluate_samples(data, samples, SCHEMA, splits=splits, target=target, per_input=True)
        ss.reporting.write_cross_validation_report(
            result, args.output / f"{stem}.pdf", references=refs, title="TabPFN on payouts",
            skip_perfect=True, preview_path=args.output / f"{stem}.png", **options,
        )
        result.summary.to_csv(args.output / f"{stem}-summary.csv", index=False)
        print(f"wrote {stem}.pdf", flush=True)

    versions = load(["TabPFN v2", "TabPFN v3", "True process"])
    write("tabpfn-v2-v3-automatic", versions, truth, baseline="TabPFN v2",
          references=["True process"])
    # Holdout protocol: models only. A true-process sample can look worse than a
    # model against a small holdout by chance; that is not closer-to-truth evidence.
    write("tabpfn-v2-v3-automatic-holdout", load(["TabPFN v2", "TabPFN v3"]), None,
          baseline="TabPFN v2")

    available = {
        heading: names for heading, names in COMPARISONS.items()
        if all((folder / f"{FILES[name]}.csv.gz").exists() for name in names)
    }
    if available:
        needed = list(dict.fromkeys(name for names in available.values() for name in names))
        write("tabpfn-v2-v3-automatic-settings", load([*needed, "True process"]), truth,
              references=["True process"], comparisons=available)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("generate", help="run the models and save their samples")
    command.set_defaults(run=generate)
    for option in ("v2-classifier", "v2-regressor", "v3-classifier", "v3-regressor"):
        command.add_argument(f"--{option}", type=Path, required=True)
    command.add_argument("--series", nargs="+", help="file names to generate (default: all)")
    command.add_argument("--folds", type=int)
    command.add_argument("--repeats", type=int)
    writer = command
    command = commands.add_parser("report", help="score saved samples and write the PDFs")
    command.set_defaults(run=report)
    command.add_argument("--output", type=Path)
    for each in (writer, command):
        each.add_argument("--samples", type=Path)
        each.add_argument("--quick", action="store_true", help="small run for checking the code")
    args = parser.parse_args()
    # Quick runs have their own folders, so they cannot replace full results.
    if args.samples is None:
        args.samples = Path("outputs/samples/payout-quick" if args.quick else "outputs/samples/payout")
    if getattr(args, "output", None) is None:
        args.output = Path("outputs/quick" if args.quick else "outputs")
    args.run(args)


if __name__ == "__main__":
    main()
