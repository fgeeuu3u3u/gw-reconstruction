'''
python glitch_generation.py \
    --base-generator ./generate.py \
    --config ./config.yaml \
    --glitch-csv ./H1_O3b.csv \
    --n-samples 1000
'''
import argparse
import copy
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from gwpy.timeseries import TimeSeries
from tqdm import tqdm


def read_segment(path, n_points, fs):
    with np.load(path) as data:
        strain = data["strain"].copy()
        gravityspy_id = str(data["gravityspy_id"].item())
        gps_start = float(data["gps_start"])
        peak_gps = float(data["peak_gps"])

    if len(strain) != n_points or not np.isfinite(strain).all():
        raise ValueError("Invalid strain segment.")

    peak_time = peak_gps - gps_start
    if abs(peak_time - 1.0) > 1.0 / fs:
        raise ValueError("Glitch peak is not centered.")

    return strain, gravityspy_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-generator", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--glitch-csv", default="H1_O3b.csv")
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--confidence", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_samples <= 0:
        raise ValueError("--n-samples must be positive.")

    # Load generator and configuration
    spec = importlib.util.spec_from_file_location(
        "original_generator", args.base_generator
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Select eligible glitches
    df = pd.read_csv(args.glitch_csv)

    labels = [
        "Blip",
        "Blip_Low_Frequency",
        "Tomte",
        "Koi_Fish",
        "Whistle",
        "Scratchy"
    ]

    df = df[
        (df.ifo == "H1")
        & df.ml_label.isin(labels)
        & (df.ml_confidence >= args.confidence)
    ].dropna(
        subset=["peak_time", "peak_time_ns", "gravityspy_id"]
    )

    df = df.drop_duplicates("gravityspy_id").reset_index(drop=True)

    if len(df) < 100:
        raise RuntimeError("Fewer than 100 eligible glitches.")

    candidates = df.sample(
        frac=1, random_state=args.seed
    ).reset_index(drop=True)

    # Output directories
    output_dir = Path(cfg["output_dir"]) / "train" / "glitch"
    strain_dir = output_dir / "strain_segments"
    strain_dir.mkdir(parents=True, exist_ok=True)

    fs = int(cfg["sample_rate"])
    duration = float(cfg["duration"])
    n_points = int(duration * fs)

    if fs != 4096 or duration != 2.0:
        raise ValueError("Requires 4096 Hz and 2 s data.")

    # Stage 1: Recover existing centered segments
    records = []
    used_ids = set()

    for path in sorted(strain_dir.glob("*.npz")):
        try:
            _, gravityspy_id = read_segment(path, n_points, fs)

            if (
                gravityspy_id in set(df.gravityspy_id.astype(str))
                and gravityspy_id not in used_ids
            ):
                records.append(path)
                used_ids.add(gravityspy_id)

        except Exception:
            print(f"Non-centered or invalid file skipped: {path.name}")

    records = records[:100]
    print(f"Recovered centered segments: {len(records)}/100")

    # Stage 1: Download missing segments
    with tqdm(
        total=100,
        initial=len(records),
        desc="Downloading glitches"
    ) as pbar:

        for i, row in candidates.iterrows():
            if len(records) >= 100:
                break

            gravityspy_id = str(row.gravityspy_id)

            if gravityspy_id in used_ids:
                continue

            peak_gps = float(
                row.peak_time + row.peak_time_ns * 1e-9
            )

            # Fix glitch peak at 1.0 s
            gps_start = peak_gps - 1.0
            path = strain_dir / f"glitch_strain_{len(records):04d}.npz"
            tmp_path = path.with_name(path.stem + ".tmp.npz")

            success = False

            for attempt in range(3):
                try:
                    ts = TimeSeries.fetch_open_data(
                        "H1",
                        gps_start,
                        gps_start + duration,
                        sample_rate=fs,
                        cache=True
                    )

                    strain = np.asarray(ts.value, dtype=np.float64)
                    actual_start = float(ts.t0.value)

                    if (
                        len(strain) != n_points
                        or not np.isfinite(strain).all()
                        or abs(peak_gps - actual_start - 1.0) > 1.0 / fs
                    ):
                        raise ValueError("Invalid or non-centered strain.")

                    np.savez_compressed(
                        tmp_path,
                        strain=strain,
                        fs=fs,
                        gps_start=actual_start,
                        peak_gps=peak_gps,
                        gravityspy_id=gravityspy_id,
                        ml_label=str(row.ml_label)
                    )

                    tmp_path.replace(path)
                    success = True
                    break

                except ValueError as e:
                    if "Cannot find a GWOSC dataset" in str(e):
                        print(f"\nCandidate {i}: no GWOSC data, skipping.")
                        break
                    if attempt < 2:
                        time.sleep(10 * (attempt + 1))
                    else:
                        print(f"\nCandidate {i} failed: {e}")

                except Exception as e:
                    if attempt < 2:
                        time.sleep(10 * (attempt + 1))
                    else:
                        print(f"\nCandidate {i} failed: {e}")

                finally:
                    if tmp_path.exists() and not success:
                        tmp_path.unlink(missing_ok=True)

            if success:
                records.append(path)
                used_ids.add(gravityspy_id)
                pbar.update(1)

    if len(records) < 100:
        raise RuntimeError(f"Only {len(records)} centered segments found.")

    # Final validation
    valid_records = []

    for path in records[:100]:
        try:
            read_segment(path, n_points, fs)
            valid_records.append(path)
        except Exception as e:
            print(f"Invalid file: {path.name}: {e}")

    if len(valid_records) != 100:
        raise RuntimeError(
            f"Only {len(valid_records)} valid centered files."
        )

    print(f"\n100 centered strain segments ready: {strain_dir}")

    # Stage 2: Generate BBH injections
    rng = np.random.default_rng(args.seed + 100000)

    for i in tqdm(range(args.n_samples), desc="Generating BBH"):

        path = valid_records[rng.integers(len(valid_records))]
        o3_strain, _ = read_segment(path, n_points, fs)

        # Glitch peak is fixed at 1.0 s
        glitch_time = 1.0

        # Random time interval before BBH merger
        delta_t = rng.uniform(0.10, 0.25)
        merger_time = glitch_time + delta_t

        sample_cfg = copy.deepcopy(cfg)
        sample_cfg["merger_time_range"] = [
            merger_time,
            merger_time
        ]

        target_snr = original.sample_snr(
            cfg["snr"]["train"],
            rng
        )

        sample = original.generate_one(
            "BBH",
            sample_cfg,
            rng,
            target_snr
        )

        bbh_signal = np.asarray(
            sample["signal"],
            dtype=np.float64
        )

        if (
            len(bbh_signal) != n_points
            or not np.isfinite(bbh_signal).all()
        ):
            raise ValueError("Invalid BBH signal.")

        sample["noise"] = o3_strain
        sample["signal"] = bbh_signal
        sample["strain"] = o3_strain + bbh_signal

        sample["glitch_peak_time"] = glitch_time
        sample["delta_t"] = delta_t

        original.save_sample(
            output_dir / f"train_BBH_glitch_{i:07d}.npz",
            sample
        )

    print(f"Finished: {args.n_samples} BBH samples generated.")


if __name__ == "__main__":
    main()

