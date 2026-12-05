"""Session-paired macro-F1 for the Hickman natural-scene decoding task.

prepare reads the author's visually responsive cell table and NWB trial onsets.
decode uses the resulting onsets-aligned events, already included in the project.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from directional_noise_experiment import write_csv

OUT = Path("results_ext/hickman_fig6b")
WIDTHS = (1, 5, 10, 20, 50, 100)
CLASSES = 118


def read_timing(timing, name):
    # Local copies of the public NWBs or small column extracts of intervals/trials.
    extract = timing / (name + ".npz")
    if extract.exists():
        with np.load(extract, allow_pickle=False) as z:
            return z["start_time"], z["stimulus_index"]
    import h5py
    with h5py.File(timing / name, "r") as nwb:
        trials = nwb["intervals/trials"]
        scenes = trials["stimulus"].asstr()[:] == "scenes"
        return trials["start_time"][:][scenes], trials["stimulus_index"][:][scenes]


def eligible(starts, indices, name):
    if not len(starts):
        return "no scenes in NWB trials"
    if len(np.unique(indices)) == 20:
        return "20-image protocol"
    ordered = np.arange(len(indices))
    if (len(indices) % CLASSES or np.any(np.diff(starts) <= 0)
            or not np.isclose(np.median(np.diff(starts)), 0.1, atol=0.002)):
        raise ValueError(f"Unexpected scene schedule in {name}")
    # M310008 NWBs number presentations continuously. The authors use position
    # within the fixed sequence of 118 scenes as the class for these files.
    continuous = name.startswith("M310008_") and np.array_equal(indices, ordered)
    if not continuous and not np.array_equal(indices, ordered % CLASSES):
        raise ValueError(f"Unexpected image IDs in {name}")
    return ""


def prepare(source, timing, out):
    events, inventory = {}, {}
    with source.open(encoding="utf-8") as f:
        table = json.load(f)
    for cell, session_path in table["nwb_id"].items():
        name = Path(session_path).name
        if name not in inventory:
            starts, indices = read_timing(timing, name)
            reason = eligible(starts, indices, name)
            inventory[name] = dict(session=name, scene_presentations=len(starts),
                                   status=reason or "included", units_used=0)
            if not reason:
                events[name] = (starts, [], [], [], [])
        if name not in events or table["structure"][cell] not in ("VisP", "LGd"):
            continue
        if not table["zetascore"][cell] < 0.05:
            continue
        starts, samples, units, ms, cell_ids = events[name]
        spikes = np.asarray(table["spike_times"][cell])
        # A spike belongs to the most recent image. Discard times beyond its
        # 100-ms response and do not double-count spikes at fast transitions.
        trial = np.searchsorted(starts, spikes, side="right") - 1
        lag = spikes - starts[trial]
        keep = (trial >= 0) & (lag >= 0) & (lag < 0.1)
        samples.append(trial[keep].astype(np.int32))
        units.append(np.full(keep.sum(), len(cell_ids), dtype=np.int16))
        ms.append(np.floor(lag[keep] * 1000).astype(np.uint8))
        cell_ids.append(int(cell))
        inventory[name]["units_used"] += 1
    directory = out / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (starts, samples, units, ms, cell_ids) in events.items():
        if not units:
            raise ValueError(f"No responsive visual units in {name}")
        np.savez_compressed(directory / (Path(name).stem + ".npz"),
                            presentation=np.concatenate(samples), unit=np.concatenate(units),
                            millisecond=np.concatenate(ms), cell_ids=cell_ids, onsets_s=starts)
    write_csv(out / "session_inventory.csv", list(inventory.values()))


def score(matrix, labels, train, test):
    # A linear-kernel SVC, as in the authors' notebook. Computing the Gram
    # matrix once avoids repeated sparse dot products for the 6,903 class pairs.
    x = matrix[train]
    def gram(y):
        return (y @ x.T).toarray().astype(np.float64)
    svm = SVC(kernel="precomputed", C=1)
    svm.fit(gram(x), labels[train])
    pred = svm.predict(gram(matrix[test]))
    return f1_score(labels[test], pred, average="macro")


def decode_session(path, seed, *, shuffle_seed=None):
    with np.load(path, allow_pickle=False) as z:
        trial, unit, ms = z["presentation"], z["unit"], z["millisecond"]
        n_units, n = len(z["cell_ids"]), len(z["onsets_s"])
    labels = np.arange(n) % CLASSES
    rep_train, rep_test = train_test_split(np.arange(n // CLASSES), test_size=0.15,
                                           random_state=seed)
    train = np.flatnonzero(np.isin(np.arange(n) // CLASSES, rep_train))
    test = np.flatnonzero(np.isin(np.arange(n) // CLASSES, rep_test))
    # Use one whole-sequence permutation per neuron per split, shared across
    # image identities and temporal resolutions. All bins from a trial stay together.
    mappings = np.empty((n_units, n // CLASSES), dtype=int)
    for i in range(n_units):
        rng = np.random.default_rng([seed if shuffle_seed is None else shuffle_seed, i])
        for reps in (rep_train, rep_test):
            mappings[i, reps] = rng.permutation(reps)
    shuffled = mappings[unit, trial // CLASSES] * CLASSES + labels[trial]
    rows = []
    for width in WIDTHS:
        bins = 100 // width
        column = unit.astype(np.int32) * bins + ms // width
        values = np.ones(len(trial), dtype=np.float32)
        def features(index):
            return sparse.csr_matrix((values, (index, column)), shape=(n, n_units * bins))
        native = score(features(trial), labels, train, test)
        shuffled_f1 = score(features(shuffled), labels, train, test)
        rows.append(dict(session=path.stem, bin_ms=width, units=n_units, classes=CLASSES,
                         train_sequences=len(rep_train), test_sequences=len(rep_test),
                         split_seed=seed, native_f1=native, shuffled_f1=shuffled_f1,
                         native_minus_shuffled=native-shuffled_f1))
        print(path.stem, width, f"{native:.4f}", f"{shuffled_f1:.4f}", flush=True)
    return rows


def plot(rows, out):
    groups = [[row["native_minus_shuffled"] for row in rows if row["bin_ms"] == w] for w in WIDTHS]
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    ax.axhline(0, color="#64717c", linestyle="--", linewidth=1)
    ax.boxplot(groups, showfliers=False, widths=0.45,
               medianprops=dict(color="#084c61", linewidth=2))
    for i in range(len(groups[0])):
        ax.plot(np.arange(1, len(WIDTHS)+1), [g[i] for g in groups], "o",
                color="#318982", alpha=0.55, markersize=4)
    ax.set(xticks=range(1, len(WIDTHS)+1), xticklabels=WIDTHS,
           xlabel="Spike-count bin within a 100-ms response (ms)",
           ylabel="Macro-F1 (native minus trial-shuffled)",
           title=f"Image decoding in {len(groups[0])} simultaneous populations")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "paired_f1.png", dpi=180)
    plt.close(fig)


def summarize(rows):
    result = []
    for width in WIDTHS:
        group = [r for r in rows if r["bin_ms"] == width]
        diffs = [r["native_minus_shuffled"] for r in group]
        q1, med, q3 = np.quantile(diffs, [0.25, 0.5, 0.75])
        result.append(dict(bin_ms=width, sessions=len(group),
                           median_native_f1=np.median([r["native_f1"] for r in group]),
                           median_shuffled_f1=np.median([r["shuffled_f1"] for r in group]),
                           q1_paired_delta=q1, median_paired_delta=med, q3_paired_delta=q3,
                           sessions_native_lower=sum(d < 0 for d in diffs)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--visual-json", type=Path, required=True)
    prep.add_argument("--timing-dir", type=Path, required=True)
    run = sub.add_parser("decode")
    run.add_argument("--session", help="Single NWB stem for a pilot")
    run.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.visual_json, args.timing_dir, args.out)
        return
    directory = args.out / "inputs"
    paths = ([directory / (args.session + ".npz")] if args.session
             else sorted(directory.glob("*.npz")))
    if not paths:
        parser.error("No prepared inputs")
    rows = []
    target = args.out / "sessions"
    target.mkdir(parents=True, exist_ok=True)
    for path in paths:
        session_rows = decode_session(path, args.seed)
        write_csv(target / (path.stem + ".csv"), session_rows)
        rows.extend(session_rows)
    if not args.session:
        write_csv(args.out / "scores.csv", rows)
        write_csv(args.out / "by_bin.csv", summarize(rows))
        plot(rows, args.out)


if __name__ == "__main__":
    main()
