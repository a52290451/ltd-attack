#!/usr/bin/env python3
"""Read-only Dataset C extractor on Perseo (ZERO writes to /data/):
Reads the 3,132 verified OK PCAPs belonging to the 48 matched frozen-65 sites
from /data/ltd-c-qa-bsierra/C_DIRECT_V1/qa_only/ (Nov 2-8, 2026), applies
the exact original 01_preprocesamiento.py packet parsing + extract_features_from_vector(),
and saves aligned (vectors [N,2,3000], features_311 [N,311], y_cls [N], dates [N], sites [N])
to /tmp/dataset_c_48sites_extracted.npz for blind prospective evaluation on Zeus.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/bsierra/ltd-attack")
SPEC = importlib.util.spec_from_file_location("prep01", "/home/bsierra/ltd-attack/src/data/01_preprocesamiento.py")
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)
from scapy.all import PcapReader, IP, TCP

SEQ_LEN = 3000
ALL311: list[str] = []


def _init_worker(all311_cols: list[str]):
    global ALL311
    ALL311 = all311_cols


def _process_one(task: tuple[str, int, str, str]):
    pcap_path, y_cls, date_str, dom = task
    src_seq, times, sizes = [], [], []
    originator_ip = None
    first_src = None
    try:
        with PcapReader(pcap_path) as rdr:
            for pkt in rdr:
                if IP not in pkt or TCP not in pkt:
                    continue
                src = pkt[IP].src
                if first_src is None:
                    first_src = src
                src_seq.append(src)
                times.append(float(getattr(pkt, "time", 0.0)))
                sizes.append(len(pkt))
                if originator_ip is None:
                    flags = int(pkt[TCP].flags)
                    if (flags & 0x02) and not (flags & 0x10):
                        originator_ip = src
    except Exception:
        return None

    if len(src_seq) < 10:
        return None
    if originator_ip is None:
        originator_ip = first_src

    vec = [1 if s == originator_ip else -1 for s in src_seq]
    t0 = times[0]
    times_rel = [float(t - t0) for t in times]

    # Exact original 311-feature extraction
    try:
        feats = PREP.extract_features_from_vector(vec, times_rel, sizes=sizes, interp_points=100)
    except Exception:
        return None

    f_row = np.zeros(len(ALL311), dtype=np.float32)
    for i, col in enumerate(ALL311):
        val = feats.get(col, 0.0)
        try:
            fv = float(val)
            f_row[i] = fv if np.isfinite(fv) else 0.0
        except Exception:
            f_row[i] = 0.0

    # Exact bounded 2-channel sequence vector [dir, log1p(size)/8] (L=3000)
    v_arr = np.zeros((2, SEQ_LEN), dtype=np.float32)
    n_k = min(len(vec), SEQ_LEN)
    v_arr[0, :n_k] = np.array(vec[:n_k], dtype=np.float32)
    v_arr[1, :n_k] = np.log1p(np.clip(np.array(sizes[:n_k], dtype=np.float32), 0.0, 65535.0)) / 8.0
    return v_arr, f_row, y_cls, date_str, dom


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.load(open("/tmp/canonical_65_and_311.json"))
    site_to_cls = cfg["site_to_cls"]
    all311 = cfg["all311"]

    tasks = []
    date_re = re.compile(r"(\d{4})(\d{2})(\d{2})T")
    for sp in sorted(glob.glob("/data/ltd-c-qa-bsierra/C_DIRECT_V1/diagnostics/direct120_half_*/half60_summary.json")):
        run_id = os.path.basename(os.path.dirname(sp))
        m = date_re.search(run_id)
        date_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "2026-11-00"
        d = json.load(open(sp))
        for rec in d.get("records", d.get("results", [])):
            if not isinstance(rec, dict) or rec.get("status") != "OK":
                continue
            dom = str(rec.get("domain") or rec.get("site") or "").lower().replace("www.", "").strip()
            if dom not in site_to_cls:
                continue
            stem = rec.get("stem", "")
            pcap_p = f"/data/ltd-c-qa-bsierra/C_DIRECT_V1/qa_only/{run_id}/outputs/{stem}.pcap"
            if os.path.exists(pcap_p):
                tasks.append((pcap_p, int(site_to_cls[dom]), date_str, dom))

    print(f"Found {len(tasks)} verified OK PCAPs for matched frozen-65 sites. Extracting with 8 workers...", flush=True)
    vecs, feats, ys, dates, doms = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(all311,)) as ex:
        for res in ex.map(_process_one, tasks, chunksize=16):
            if res is not None:
                v, f, y, dt, dm = res
                vecs.append(v); feats.append(f); ys.append(y); dates.append(dt); doms.append(dm)

    out_path = "/tmp/dataset_c_48sites_extracted.npz"
    np.savez_compressed(
        out_path,
        vectors=np.stack(vecs, axis=0).astype(np.float16),
        features_311=np.stack(feats, axis=0).astype(np.float32),
        y_true=np.array(ys, dtype=np.int32),
        dates=np.array(dates),
        domains=np.array(doms),
    )
    print(json.dumps({
        "extracted_traces": len(ys),
        "unique_sites": len(set(ys)),
        "unique_dates": sorted(set(dates)),
        "out_path": out_path,
        "size_mb": round(os.path.getsize(out_path) / 1e6, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
