"""Loader for the supplied Internship_Spectra_3M dataset (257 channels, 2083-7143 cm-1).
Same functions as the supplied dataset_loader.py. Two fixes: read_shard now returns exactly one column per
target substance (the original returned len(index_of) columns, which is too many when ids are merged),
and a dead line was removed."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

PAD_TO = 272            # 257 is prime; pad to 17 patches of 16


def load_components(path="components.json"):
    return {c["component_id"]: c for c in json.loads(Path(path).read_text())}


def component_key(c):
    """Several ids describe one substance (e.g. Water_H2O is id 62 and 63). Merge on CAS, else name."""
    return c.get("cas") or c["name"]


def verify(root, manifest="manifest.json"):
    bad = []
    for f in json.loads(Path(manifest).read_text())["files"]:
        h = hashlib.sha256()
        with open(Path(root) / f["path"], "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != f["sha256"]:
            bad.append(f["path"])
    return bad


def split_of(group_id, val=0.05, test=0.10, salt=12345):
    """Deterministic split by group: 0=train 1=val 2=test. Same group -> same side, even across shards."""
    x = (np.asarray(group_id, np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    u = ((x >> np.uint64(11)) % np.uint64(10_000)).astype(np.float64) / 10_000
    return np.where(u < test, 2, np.where(u < test + val, 1, 0)).astype(np.int8)


def read_shard(path, index_of=None, duplicates="sum"):
    with h5py.File(path, "r") as f:
        spectra = f["spectra"][:]
        wn = f["wavenumbers"][:]
        valid = f["valid_mask"][:].astype(bool)
        group = f["group_id"][:]
        off = f["component_offsets"][:]
        ids = f["component_ids"][:]
        ppm = f["component_ppm"][:]
    n = len(spectra)
    count = np.diff(off)
    row_of = np.repeat(np.arange(n), count)
    bad = np.concatenate([[0], np.cumsum(np.isnan(ppm))])
    ppm_ok = (bad[off[1:]] - bad[off[:-1]]) == 0      # row usable for regression only if EVERY substance has ppm
    out = dict(spectra=spectra, wavenumbers=wn, valid=valid, group=group,
               ppm_ok=ppm_ok, n_components=count, row_of=row_of, ids=ids, ppm=ppm)
    if index_of is not None:
        k = max(index_of.values()) + 1 if index_of else 0
        col = np.array([index_of.get(int(i), -1) for i in ids])
        keep = col >= 0
        presence = np.zeros((n, k), bool)
        conc = np.zeros((n, k), np.float32)
        presence[row_of[keep], col[keep]] = True
        if duplicates == "sum":                        # two ids of one substance in a row: add their ppm
            np.add.at(conc, (row_of[keep], col[keep]), ppm[keep])   # NaN if any part has no ppm
        else:                                          # "last": old behaviour, keep only one value
            conc[row_of[keep], col[keep]] = ppm[keep]
        out.update(presence=presence, conc=conc)
    return out
