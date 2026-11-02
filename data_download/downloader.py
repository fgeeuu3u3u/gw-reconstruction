#!/usr/bin/env python3
"""
Download signals and random noise windows from GWOSC.

python downloader.py --config config.yaml --noise-only
python downloader.py --config config.yaml --signals-only


- Signals: pre-filter events with available HDF5 data, download 32s each.
- Noise: randomly pick 100 HDF5 files (4096s). From each file, randomly sample
  100 non-identical 32s windows. Windows must be fully inside a science-mode
  segment, and must not overlap any known GW event (+/- event_mask).
- Process files sequentially, delete HDF5 after extracting windows.
"""

import json
import time
import random
import logging
from pathlib import Path
from typing import List, Set

import numpy as np
import requests
import yaml
import h5py
from gwosc.datasets import event_gps, find_datasets, run_segment
from gwosc.locate import get_urls
from gwosc.timeline import get_segments
from gwpy.timeseries import TimeSeries

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('download.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config / manifest
# ---------------------------------------------------------------------------
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_manifest(path):
    p = Path(path)
    if p.exists():
        with open(p, 'r') as f:
            return json.load(f)
    return {'signal': {}, 'noise': {}}


def save_manifest(manifest, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w') as f:
        json.dump(manifest, f, indent=2)


# ---------------------------------------------------------------------------
# Signal download
# ---------------------------------------------------------------------------
def download_signals(config, manifest):
    run = config['selected_run']
    det = config['selected_detector']
    catalogs = config['runs'][run]['catalogs']
    duration = config['signal_duration']
    sample_rate = 4096

    data_dir = Path(config['data_dir'])
    signal_dir = data_dir / 'signals'
    signal_dir.mkdir(parents=True, exist_ok=True)

    events = set()
    for cat in catalogs:
        try:
            e = find_datasets(catalog=cat)
            events.update(x for x in e
                          if x.startswith('GW') and not x.startswith('GWTC'))
        except Exception as err:
            logger.warning(f"Failed to get {cat}: {err}")
    events = sorted(events)
    logger.info(f"Events in catalogs: {len(events)}")

    run_start, run_end = run_segment(run)

    # Fetch science-mode segments for this detector
    try:
        sci_segs = get_segments(f"{det}_DATA", run_start, run_end)
        sci_segs = [(float(s), float(e)) for s, e in sci_segs]
    except Exception as e:
        logger.warning(f"Failed to get {det}_DATA: {e}")
        sci_segs = []
    logger.info(f"Science segments ({det}): {len(sci_segs)}")

    n_ok, n_skip = 0, 0
    for event in events:
        try:
            gps = event_gps(event)
        except Exception:
            continue
        if not (run_start <= gps <= run_end):
            continue

        sid = f"{event}_{det}"
        if sid in manifest['signal']:
            continue

        # Window must be fully inside a science-mode segment
        win_start = gps - duration / 2
        win_end = gps + duration / 2
        if not fully_in_science_mode(win_start, win_end, sci_segs):
            logger.info(f"  Skip {event}: not fully in science mode for {det}")
            n_skip += 1
            continue

        # Pre-check HDF5 availability
        try:
            urls = get_urls(det, win_start, win_end,
                            sample_rate=sample_rate, format='hdf5')
        except Exception as e:
            logger.info(f"  Skip {event}: query failed ({e})")
            n_skip += 1
            time.sleep(0.3)
            continue

        if not urls:
            logger.info(f"  Skip {event}: no HDF5 data for {det}")
            n_skip += 1
            time.sleep(0.3)
            continue

        # Download
        try:
            ts = TimeSeries.fetch_open_data(
                det, win_start, win_end,
                sample_rate=sample_rate, cache=True, timeout=300,
            )
            strain = np.asarray(ts.value, dtype=np.float32)
            out_path = signal_dir / f"{sid}.npz"
            np.savez_compressed(
                out_path,
                strain=strain,
                detector=det,
                start_gps=win_start,
                duration=duration,
                sample_rate=sample_rate,
                segment_type='signal',
                event=event,
            )
            manifest['signal'][sid] = {'file': str(out_path)}
            save_manifest(manifest, config['manifest_file'])
            logger.info(f"✓ Signal {sid}")
            n_ok += 1
        except Exception as e:
            logger.warning(f"✗ Signal {sid}: {e}")
            n_skip += 1

        time.sleep(0.3)

    logger.info(f"Signal download: {n_ok} ok, {n_skip} skipped")
    return n_ok


# ---------------------------------------------------------------------------
# Noise extraction helpers
# ---------------------------------------------------------------------------
def fetch_file_list(run, detector, sample_rate=4):
    """Fetch HDF5 file list for the run using the archive links endpoint."""
    run_start, run_end = run_segment(run)
    url = (f"https://gwosc.org/archive/links/"
           f"{run}_{sample_rate}KHZ_R1/{detector}/"
           f"{int(run_start)}/{int(run_end)}/json/")
    logger.info(f"Fetching file list: {url}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    data = r.json()
    files = []
    for item in data.get("strain", []):
        if item.get("format") != "hdf5":
            continue
        files.append({
            'url': item['url'],
            'gps_start': float(item['GPSstart']),
            'duration': float(item['duration']),
            'duty_cycle': float(item.get('duty_cycle', 0)),
        })
    logger.info(f"Total HDF5 files: {len(files)}")
    return files


def download_hdf5(url, output_path, timeout=600):
    """Stream-download an HDF5 file. Ensure parent directory exists."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(output_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        return output_path
    except Exception as e:
        logger.warning(f"Download failed: {e}")
        if output_path.exists():
            output_path.unlink()
        return None


def get_all_event_gps(config):
    """Get GPS times of all known events (confident + marginal) for exclusion."""
    run = config['selected_run']
    catalogs = config['runs'][run]['catalogs']
    gps_list = []
    for cat in catalogs:
        try:
            for e in find_datasets(catalog=cat):
                if e.startswith('GW') and not e.startswith('GWTC'):
                    try:
                        gps_list.append(event_gps(e))
                    except Exception:
                        pass
        except Exception:
            pass
    return gps_list


def overlaps_event(start, duration, event_gps_list, margin=16.0):
    end = start + duration
    for e in event_gps_list:
        if start - margin <= e <= end + margin:
            return True
    return False


def fully_in_science_mode(start, end, science_segments):
    """
    Check if [start, end] is FULLY inside one science-mode segment.
    """
    for s, e in science_segments:
        if s <= start and end <= e:
            return True
    return False


# ---------------------------------------------------------------------------
# Noise extraction
# ---------------------------------------------------------------------------
def extract_noise(config, manifest, n_files=100, n_windows_per_file=100):
    run = config['selected_run']
    det = config['selected_detector']
    window = config['noise_duration']
    event_mask = config['event_mask']
    sample_rate = 4096

    data_dir = Path(config['data_dir'])
    noise_dir = data_dir / 'noise'
    cache_dir = data_dir / 'hdf5_cache'
    noise_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. File list
    files = fetch_file_list(run, det, sample_rate=4)
    # Only files with some data (duty_cycle > 0)
    valid_files = [f for f in files if f['duty_cycle'] > 0]
    logger.info(f"Files with data: {len(valid_files)}")

    # 2. Randomly select files
    if len(valid_files) < n_files:
        selected = valid_files
    else:
        selected = random.sample(valid_files, n_files)
    logger.info(f"Selected {len(selected)} files")

    # 3. Science segments
    run_start, run_end = run_segment(run)
    sci_segs = get_segments(f"{det}_DATA", run_start, run_end)
    sci_segs = [(float(s), float(e)) for s, e in sci_segs]
    logger.info(f"Science segments: {len(sci_segs)}")

    # 4. Events to exclude
    exclude_gps = get_all_event_gps(config)
    logger.info(f"Exclusion events: {len(exclude_gps)}")

    n_total = 0

    for i, f in enumerate(selected):
        url = f['url']
        file_gps = f['gps_start']
        file_dur = f['duration']
        filename = url.split('/')[-1]
        local_path = cache_dir / filename

        logger.info(f"[{i+1}/{len(selected)}] {filename}")

        # Download
        local_path = download_hdf5(url, local_path)
        if local_path is None:
            continue

        # Load strain
        try:
            with h5py.File(local_path, 'r') as hf:
                strain = hf['/strain/Strain'][()].astype(np.float32)
        except Exception as e:
            logger.warning(f"  Read failed: {e}")
            local_path.unlink()
            continue

        n_samples = int(window * sample_rate)
        max_start = file_gps + file_dur - window

        start_times: Set[float] = set()
        attempts = 0
        max_attempts = n_windows_per_file * 200

        while len(start_times) < n_windows_per_file and attempts < max_attempts:
            attempts += 1
            start = round(random.uniform(file_gps, max_start), 3)
            if start in start_times:
                continue
            # Must be FULLY inside one science segment
            if not fully_in_science_mode(start, start + window, sci_segs):
                continue
            # Event exclusion
            if overlaps_event(start, window, exclude_gps, event_mask):
                continue
            start_times.add(start)

        if len(start_times) < n_windows_per_file:
            logger.warning(f"  Only found {len(start_times)} valid windows "
                           f"(target {n_windows_per_file})")

        # Save windows
        for start in start_times:
            i0 = int((start - file_gps) * sample_rate)
            i1 = i0 + n_samples
            w_strain = strain[i0:i1]

            sid = f"{det}_{run}_{int(start * 1000)}"   # millisecond precision
            if sid in manifest['noise']:
                continue
            out_path = noise_dir / f"{sid}.npz"
            np.savez_compressed(
                out_path,
                strain=w_strain,
                detector=det,
                start_gps=start,
                duration=window,
                sample_rate=sample_rate,
                segment_type='noise',
            )
            manifest['noise'][sid] = {'file': str(out_path)}
            n_total += 1

        save_manifest(manifest, config['manifest_file'])
        local_path.unlink()
        logger.info(f"  Saved {len(start_times)} windows, total={n_total}")

    logger.info("=" * 60)
    logger.info(f"Total noise windows saved: {n_total}")
    return n_total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--signals-only', action='store_true')
    ap.add_argument('--noise-only', action='store_true')
    ap.add_argument('--n-files', type=int, default=100,
                    help='Number of random HDF5 files')
    ap.add_argument('--n-windows', type=int, default=100,
                    help='Noise windows per file')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    config = load_config(args.config)
    manifest = load_manifest(config['manifest_file'])

    if not args.noise_only:
        logger.info("=== Downloading signals ===")
        download_signals(config, manifest)

    if not args.signals_only:
        logger.info("=== Extracting noise ===")
        extract_noise(config, manifest,
                      n_files=args.n_files,
                      n_windows_per_file=args.n_windows)

    save_manifest(manifest, config['manifest_file'])
    logger.info("Done.")


if __name__ == '__main__':
    main()
