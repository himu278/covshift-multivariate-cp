"""Run a notebook without Jupyter, optionally for a chunk of replications (see src/hpc.py).

Examples (from the repository root):
  python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --n-reps 2000 --mode chunk --start 0 --end 10
  python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --n-reps 2000 --mode collect
  python scripts/run_notebook.py notebooks/03_synthetic.ipynb --set RATIO_CLIP=0.99 --n-reps 2000 --mode collect

--set NAME=VALUE replaces the first line 'NAME = ...' of the notebook (for example RATIO_CLIP or GROUPED_CAL).
QUICK is set to False unless --quick is given (smoke test). In chunk mode a finished chunk is
skipped if run again (marker in results/_chunks_done/), so a cancelled job can simply be resubmitted.
"""
import argparse
import json
import os
import re
import sys
import time


def _versions():
    """Software versions, written to the log of every run."""
    import platform
    out = [f"python {sys.version.split()[0]}", platform.machine()]
    for m in ('numpy', 'scipy', 'pandas', 'torch'):
        try:
            out.append(f"{m} {__import__(m).__version__}")
        except Exception:
            out.append(f"{m} not available")
    return ', '.join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('notebook')
    p.add_argument('--mode', choices=['full', 'chunk', 'collect'], default='full')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=None)
    p.add_argument('--n-reps', type=int, default=None)
    p.add_argument('--set', action='append', default=[], metavar='NAME=VALUE')
    p.add_argument('--quick', action='store_true', help='keep QUICK = True (small settings, for a smoke test)')
    a = p.parse_args()

    nb_path = os.path.abspath(a.notebook)
    os.environ['CP_MODE'] = a.mode
    os.environ['CP_REP_START'] = str(a.start)
    if a.end is not None:
        os.environ['CP_REP_END'] = str(a.end)
    if a.n_reps is not None:
        os.environ['CP_N_REPS'] = str(a.n_reps)
    os.environ.setdefault('MPLBACKEND', 'Agg')

    import matplotlib
    matplotlib.use('Agg')

    sets = {'QUICK': 'True' if a.quick else 'False'}
    for s in a.set:
        name, value = s.split('=', 1)
        sets[name.strip()] = value.strip()
    pending = dict(sets)

    cells = [''.join(c['source']) for c in json.load(open(nb_path))['cells'] if c['cell_type'] == 'code']
    for i, src in enumerate(cells):
        for name in list(pending):
            pat = re.compile(rf'^{re.escape(name)} = .*$', flags=re.M)
            if pat.search(src):
                src = pat.sub(f'{name} = {pending.pop(name)}', src, count=1)
        cells[i] = src
    unknown = [n for n in pending if n != 'QUICK']
    if unknown:
        sys.exit(f"--set: no line '{unknown[0]} = ...' in {a.notebook}")

    tag = os.path.splitext(os.path.basename(nb_path))[0] + ''.join(
        f"__{k}={v}" for k, v in sorted(sets.items()) if k != 'QUICK') + ('__quick' if a.quick else '')
    done_file = os.path.join(os.path.dirname(os.path.dirname(nb_path)), 'results', '_chunks_done',
                             f"{tag}__n{a.n_reps}__{a.start}_{a.end}.done")
    if a.mode == 'chunk' and os.path.exists(done_file):
        print(f"[run_notebook] already finished ({done_file}); skipping", flush=True)
        return

    os.chdir(os.path.dirname(nb_path))
    ns = {'__name__': '__main__', 'display': print}
    t0 = time.time()
    print(f"[run_notebook] {os.path.basename(nb_path)} | mode={a.mode} start={a.start} end={a.end} "
          f"n_reps={a.n_reps} sets={sets}", flush=True)
    print(f"[run_notebook] {_versions()}", flush=True)
    for i, src in enumerate(cells):
        code = '\n'.join(l for l in src.split('\n') if not l.lstrip().startswith(('%', '!')))
        exec(compile(code, f"{os.path.basename(nb_path)}[cell {i}]", 'exec'), ns)
    if a.mode == 'chunk':
        os.makedirs(os.path.dirname(done_file), exist_ok=True)
        with open(done_file, 'w') as f:
            f.write(f"finished in {time.time() - t0:.0f} s\n")
    print(f"[run_notebook] finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
