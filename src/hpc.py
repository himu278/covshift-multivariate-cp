"""Running the notebooks in chunks of replications (for example on an HPC cluster) and collecting them.

The notebooks behave exactly as before when no environment variable is set. Three modes, chosen by
scripts/run_notebook.py through environment variables:

  full     (default)  all replications in one go, as before.
  chunk    only replications CP_REP_START, ..., CP_REP_END - 1; every file the notebook writes goes to
           <OUT_DIR>_chunks/reps_<start>_<end>/ instead of OUT_DIR.
  collect  no computation: the raw per-replication files of all chunks are concatenated, checked for
           completeness and saved in OUT_DIR; the rest of the notebook then makes the summaries,
           tables and figures from all replications.

Every replication r uses its own seed (SEED + r, or [SEED, r, ...]), so a replication gives the same
result whichever chunk it runs in.
"""
import glob
import os
import pickle

import pandas as pd

MODE = os.environ.get('CP_MODE', 'full')
if MODE not in ('full', 'chunk', 'collect'):
    raise ValueError(f"CP_MODE must be full, chunk or collect, not {MODE!r}")
START = int(os.environ.get('CP_REP_START', '0'))
END = int(os.environ['CP_REP_END']) if os.environ.get('CP_REP_END') else None
N_REPS = int(os.environ['CP_N_REPS']) if os.environ.get('CP_N_REPS') else None


def configure(cfg):
    """Set the number of replications (CP_N_REPS) and, in chunk mode, the replications to run."""
    cfg = dict(cfg)
    if N_REPS is not None:
        cfg['N_REPS'] = N_REPS
    if MODE == 'chunk':
        end = cfg['N_REPS'] if END is None else min(END, cfg['N_REPS'])
        cfg['REPS'] = list(range(START, end))
    return cfg


def reps(cfg):
    """Replication indices to run: cfg['REPS'] if set (chunk mode), otherwise 0, ..., N_REPS - 1."""
    return list(cfg['REPS']) if cfg.get('REPS') is not None else list(range(cfg['N_REPS']))


def _chunk_name():
    return f"reps_{START:04d}_{END if END is not None else 'end'}"


def out_dir(path):
    """Directory a notebook writes to: OUT_DIR itself, or its chunk folder in chunk mode."""
    if MODE == 'chunk':
        return os.path.join(path + '_chunks', _chunk_name())
    return path


def loading():
    """True in collect mode: the notebook loads the chunks instead of computing."""
    return MODE == 'collect'


def save_extras(path, extras, cfg):
    """Objects kept from replication 0 (used for example figures); saved only by the chunk that ran it."""
    if 0 in reps(cfg):
        with open(os.path.join(path, 'extras_rep0.pkl'), 'wb') as f:
            pickle.dump(extras, f)


def load_extras(path):
    files = glob.glob(os.path.join(path + '_chunks', '*', 'extras_rep0.pkl'))
    if not files:
        raise FileNotFoundError(f"no extras_rep0.pkl in {path}_chunks: the chunk with replication 0 is missing")
    with open(files[0], 'rb') as f:
        return pickle.load(f)


def load(path, filename, cfg, rep_col='rep'):
    """Concatenate <path>_chunks/*/<filename>, check that every replication 0, ..., N_REPS - 1 is there
    exactly once, save the result as <path>/<filename> and return it."""
    files = sorted(glob.glob(os.path.join(path + '_chunks', 'reps_*', filename)))
    if not files:
        raise FileNotFoundError(f"no chunk files {path}_chunks/*/{filename}")
    parts = [pd.read_csv(f) for f in files]
    seen = {}
    for f, p in zip(files, parts):
        for r in p[rep_col].unique():
            if r in seen:
                raise RuntimeError(f"{filename}: replication {r} is in two chunk folders "
                                   f"({seen[r]} and {f}); delete one of them")
            seen[r] = f
    df = pd.concat(parts, ignore_index=True)
    found = sorted(df[rep_col].unique())
    want = list(range(cfg['N_REPS']))
    missing = sorted(set(want) - set(found))
    if missing:
        raise RuntimeError(f"{filename}: {len(missing)} replications missing, e.g. {missing[:10]} "
                           f"(rerun those chunks before collecting)")
    if set(found) - set(want):
        df = df[df[rep_col].isin(want)]
    os.makedirs(path, exist_ok=True)
    # 10 significant digits: the combined files of 2000 replications would otherwise exceed the size
    # that GitHub accepts for one file (100 MB)
    df.to_csv(os.path.join(path, filename), index=False, float_format='%.10g')
    print(f"collected {len(files)} chunk files, {len(found)} replications -> {os.path.join(path, filename)}")
    return df
