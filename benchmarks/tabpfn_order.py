"""Generate whole tables with TabPFN and test whether the column order matters.

Experimental.

All three columns of the simulated payout table (``x1``, ``x2`` and ``payout``)
are generated, one column at a time, with the unsupervised sampler from
``tabpfn-extensions`` (tested with 0.6.3). It generates columns in table order,
each conditioned on the columns before it. A ``payout_state`` column marks the
exact values 0 and 1,000. It sits immediately before ``payout``, so the payout
value is conditioned on it. The two orders differ only in whether the state and
payout are generated after ``x1`` and ``x2`` or before them.

Run from the repository root, in two steps. The first needs ``tabpfn``,
``tabpfn-extensions`` and the model files:

    python benchmarks/tabpfn_order.py generate --quick --v2-classifier PATH \
        --v2-regressor PATH --v3-classifier PATH --v3-regressor PATH

The second reads only the saved files and needs ``synthscore[reporting]``:

    python benchmarks/tabpfn_order.py report --quick

``--quick`` checks that everything works and how long it takes. Its results are
too noisy to compare orders. Leave it out of both steps for a full run.
Existing sample files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from tabpfn_payout import make_data, read_table, save_new, seed_for

import synthscore as ss

COLUMNS = ["x1", "x2", "payout"]
SCHEMA = ss.TableSchema(numerical=COLUMNS)
STATE = "payout_state"
# name used in the report -> the order in which columns are generated
ORDERS = {
    "payout last": ("x1", "x2", STATE, "payout"),
    "payout first": (STATE, "payout", "x1", "x2"),
}
VERSIONS = ("v2", "v3")
# "samples" is the number of generated rows for each split and run.
QUICK = {"folds": 3, "repeats": 1, "runs": 1, "samples": 200, "target_samples": 5000}
FULL = {"folds": 5, "repeats": 3, "runs": 3, "samples": 2000, "target_samples": 100_000}
N_ROWS = 448


def series_name(version: str, order: str) -> str:
    return f"TabPFN {version}, {order}"


def file_stem(version: str, order: str) -> str:
    return f"tabpfn-{version}-{order.replace(' ', '-')}"


def sample_table(
    train: pd.DataFrame, order: tuple[str, ...], n_samples: int, seed: int, *,
    classifier: Path, regressor: Path,
) -> pd.DataFrame:
    """Generate whole rows, one column at a time in ``order``."""
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn_extensions.unsupervised.unsupervised import TabPFNUnsupervisedModel

    pipeline = ss.preprocessing.fit_table_pipeline(
        train[["payout"]], ss.TableSchema(numerical=["payout"]),
        [ss.preprocessing.AtomIndicatorStep(), ss.preprocessing.ClipBoundsStep()],
    )
    encoded = pipeline.training_values
    states = sorted(encoded[STATE].astype(str).unique())
    fitted = train[["x1", "x2"]].reset_index(drop=True).assign(
        payout=encoded["payout"].to_numpy(),
        **{STATE: pd.Categorical(encoded[STATE].astype(str), categories=states).codes},
    )

    for set_seed in (random.seed, np.random.seed, torch.manual_seed):
        set_seed(seed)
    options = dict(device="cpu", n_estimators=1, random_state=seed)
    model = TabPFNUnsupervisedModel(
        tabpfn_clf=TabPFNClassifier(model_path=classifier, **options),
        tabpfn_reg=TabPFNRegressor(model_path=regressor, **options),
    )
    state_position = order.index(STATE)
    model.set_categorical_features([state_position])
    model.fit(fitted[list(order)].to_numpy(dtype=np.float32))
    if list(model.categorical_features) != [state_position]:
        raise RuntimeError(f"the sampler treats columns {model.categorical_features} as categories")

    # Record what each column is really generated from.
    fits, original = [], model.density_

    def recording(x_predict, x_fit, conditional_idx, column_idx):
        fits.append((sorted(conditional_idx), column_idx))
        return original(x_predict, x_fit, conditional_idx, column_idx)

    model.density_ = recording
    # More "permutations" would repeat the same fit on the same columns.
    values = model.generate_synthetic_data(n_samples=n_samples, t=1.0, n_permutations=1)
    expected = [(list(range(position)), position) for position in range(len(order))]
    if fits != expected:
        raise RuntimeError(f"unexpected generation order: {fits}")

    generated = pd.DataFrame(np.asarray(values, dtype=float), columns=list(order))
    codes = generated[STATE].to_numpy().astype(int)
    decoded = pipeline.inverse_transform(pd.DataFrame({
        "payout": generated["payout"], STATE: np.asarray(states)[codes],
    }))
    return generated[["x1", "x2"]].assign(payout=decoded["payout"].to_numpy())[COLUMNS]


def run_sizes(args: argparse.Namespace) -> dict[str, int]:
    """The sizes of this run. Later calls must match, so that files stay comparable."""
    sizes = QUICK if args.quick else FULL
    path = args.samples / "sizes.json"
    if path.exists() and json.loads(path.read_text()) != sizes:
        raise SystemExit(f"{args.samples} was made with other sizes. Use another folder.")
    args.samples.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sizes) + "\n")
    return sizes


def generate(args: argparse.Namespace) -> None:
    # Keep the models' usage reporting off.
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    sizes, folder = run_sizes(args), args.samples
    if not (folder / "splits.csv").exists():
        data = make_data(np.random.default_rng(0), N_ROWS)
        strata = np.select([data["payout"] == 0, data["payout"] == 1000], ["zero", "cap"], "ordinary")
        data.to_csv(folder / "data.csv", index=False)
        ss.make_splits(
            len(data), folds=sizes["folds"], repeats=sizes["repeats"], stratify=strata,
        ).to_csv(folder / "splits.csv", index=False)
    data, splits = read_table(folder / "data.csv"), read_table(folder / "splits.csv")
    groups = list(splits.groupby(["repeat", "fold"], sort=False))

    def save(stem: str, draw, settings: dict | None = None) -> None:
        """Generate a missing file and record its settings, or check them if it exists."""
        path, record_path = folder / f"{stem}.csv.gz", folder / f"{stem}.json"
        if path.exists():
            if settings is not None:
                saved = json.loads(record_path.read_text()) if record_path.exists() else None
                if saved != settings:
                    raise SystemExit(
                        f"{path} was made with other settings, or none were recorded. Use another folder.")
            return
        tables, started = [], time.monotonic()
        for (repeat, fold), rows in groups:
            train = data.iloc[rows.loc[rows["part"] == "train", "row"]]
            for run in range(sizes["runs"]):
                table = draw(train.copy(), seed_for(0, repeat, fold, run))
                tables.append(table.assign(repeat=repeat, fold=fold, seed=run))
            print(f"{stem}: sampled repeat {repeat}, fold {fold}", flush=True)
        # The record comes first, so a sample file never lacks one.
        if settings is not None:
            record_path.write_text(json.dumps(settings, indent=2) + "\n")
        save_new(pd.concat(tables, ignore_index=True), path)
        seconds = (time.monotonic() - started) / len(tables)
        print(f"{stem}: {seconds:.1f} seconds per table of {sizes['samples']} rows", flush=True)

    # The correct generator at the same sample size, with its own random numbers.
    save("true-process", lambda train, seed: make_data(
        np.random.default_rng([seed, 1]), sizes["samples"]))
    for version in VERSIONS:
        for order_name, order in ORDERS.items():
            files = {kind: getattr(args, f"{version}_{kind}") for kind in ("classifier", "regressor")}
            settings = {
                "order": list(order), "model_files": [path.name for path in files.values()], **sizes,
                "versions": {
                    name: metadata.version(name)
                    for name in ("tabpfn", "tabpfn-extensions", "torch", "numpy")
                },
            }
            save(
                file_stem(version, order_name),
                lambda train, seed, order=order, files=files: sample_table(
                    train, order, sizes["samples"], seed, **files),
                settings,
            )

    if not (folder / "target.csv.gz").exists():
        tables = []
        for repeat, fold in (key for key, _ in groups):
            truth = make_data(np.random.default_rng(seed_for(1, repeat, fold)), sizes["target_samples"])
            tables.append(truth.assign(repeat=repeat, fold=fold))
        save_new(pd.concat(tables, ignore_index=True), folder / "target.csv.gz")


def report(args: argparse.Namespace) -> None:
    folder = args.samples
    data, splits = read_table(folder / "data.csv"), read_table(folder / "splits.csv")
    samples = {
        series_name(version, order): read_table(folder / f"{file_stem(version, order)}.csv.gz")
        for version in VERSIONS for order in ORDERS
    }
    samples["True process"] = read_table(folder / "true-process.csv.gz")
    result = ss.evaluate_samples(
        data, samples, SCHEMA, splits=splits, target=read_table(folder / "target.csv.gz"),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    stem = "tabpfn-generation-order"
    ss.reporting.write_cross_validation_report(
        result, args.output / f"{stem}.pdf", references=["True process"],
        comparisons={
            f"Does generation order matter, {version}": [series_name(version, order) for order in ORDERS]
            for version in VERSIONS
        },
        title="TabPFN generation order", skip_perfect=True, preview_path=args.output / f"{stem}.png",
    )
    result.summary.to_csv(args.output / f"{stem}-summary.csv", index=False)
    print(f"wrote {stem}.pdf", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    writer = commands.add_parser("generate", help="run the models and save their samples")
    writer.set_defaults(run=generate)
    for version in VERSIONS:
        for kind in ("classifier", "regressor"):
            writer.add_argument(f"--{version}-{kind}", type=Path, required=True)
    reader = commands.add_parser("report", help="score saved samples and write the PDF")
    reader.set_defaults(run=report)
    reader.add_argument("--output", type=Path)
    for command in (writer, reader):
        command.add_argument("--samples", type=Path)
        command.add_argument("--quick", action="store_true", help="small run for checking the code")
    args = parser.parse_args()
    # Quick runs have their own folders, so they cannot be mistaken for full results.
    suffix = "-quick" if args.quick else ""
    if args.samples is None:
        args.samples = Path(f"outputs/samples/payout-order{suffix}")
    if getattr(args, "output", None) is None:
        args.output = Path("outputs/quick" if args.quick else "outputs")
    args.run(args)


if __name__ == "__main__":
    main()
