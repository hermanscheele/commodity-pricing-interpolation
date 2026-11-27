"""
Regenerate every figure for every (n, dataset) combination.

    python3 run_all_figures.py              # all n in N_VALUES
    python3 run_all_figures.py 12 36        # only these n

Each n runs in its own process (data.py slices the CSVs at import time,
driven by the N_POINTS env var). Within a process, every kriging.py plot
is produced for both datasets, then sample_illiquid_prices.py is run once
per dataset (DATASET env var). Output lands in
    figures/<plot>/n<n>/<dataset>/<fmt>/<plot>.<fmt>
"""
import os
import sys
import time
import subprocess

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
N_VALUES = [12, 24, 36]
DATASETS = ['historical_futures', 'present_futures']



def run_kriging_plots():
    import logging
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    logging.getLogger('matplotlib').setLevel(logging.ERROR)  # silence eps transparency notices
    import matplotlib.pyplot as plt
    plt.show = lambda: plt.close('all')  # each show() just ends the current figure

    from kriging import Kriging
    import data as d

    configs = {
        'historical_futures': (d.y_mid,  d.y_low,      d.y_high,      d.date_labels,  'Date',           'liquid price-points'),
        'present_futures':    (d.y_last, d.y_last_low, d.y_last_high, d.month_labels, 'Contract Month', 'LAST prices'),
    }

    def plots(k):
        yield 'nelson-siegel',                      lambda: (k.fit_nelson_siegel(), k.plot_nelson_siegel(), k.show(filename='nelson-siegel'))
        yield 'nelson-siegel-constrained',          lambda: (k.fit_constrained_nelson_siegel(), k.plot_nelson_siegel_constrained(), k.show(intervals=True, filename='nelson-siegel-constrained'))
        yield 'nelson-siegel-svensson',             lambda: (k.fit_nelson_siegel_svensson(), k.plot_nelson_siegel_svensson(), k.show(filename='nelson-siegel-svensson'))
        yield 'nelson-siegel-svensson-constrained', lambda: (k.fit_constrained_nelson_siegel_svensson(), k.plot_nelson_siegel_svensson_constrained(), k.show(intervals=True, filename='nelson-siegel-svensson-constrained'))
        yield 'kriging',                            lambda: (k.fit_nelson_siegel(), k.plot_kriging(), k.show(filename='kriging'))
        yield 'kriging-constrained',                lambda: (k.fit_constrained_nelson_siegel(), k.plot_kriging(), k.show(filename='kriging-constrained'))
        yield 'kriging-svensson-constrained',       lambda: (k.fit_constrained_nelson_siegel_svensson(), k.plot_kriging_svensson(), k.show(filename='kriging-svensson-constrained'))
        yield 'arc-length-kriging',                 lambda: (k.fit_nelson_siegel(), k.plot_curve_lenghts(k.kriging, np.linspace(1.0, 3.5, 30)), k.show(curve_length=True, filename='arc-length-kriging'))
        yield 'total-curvature-kriging',            lambda: (k.fit_nelson_siegel(), k.plot_curve_smoothness(k.kriging, np.linspace(0.6, 1.75, 30)), k.show(curve_smooth=True, filename='total-curvature-kriging'))

    for dataset in DATASETS:
        y, lo, hi, labels, title, pts = configs[dataset]
        k = Kriging(d.t, y, lo, hi, labels, title, pts, dataset)
        for name, run in plots(k):
            t0 = time.time()
            try:
                run()
                print(f'OK   {dataset:20s} {name:36s} {time.time() - t0:5.1f}s', flush=True)
            except Exception as e:
                plt.close('all')
                print(f'FAIL {dataset:20s} {name:36s} {type(e).__name__}: {e}', flush=True)


def run_sampling_plots():
    for dataset in DATASETS:
        t0 = time.time()
        env = dict(os.environ, DATASET=dataset, MPLBACKEND='Agg')
        r = subprocess.run([sys.executable, 'sample_illiquid_prices.py'], cwd=CODE_DIR, env=env, capture_output=True, text=True)
        status = 'OK  ' if r.returncode == 0 else 'FAIL'
        print(f'{status} {dataset:20s} {"average_kriging_curve":36s} {time.time() - t0:5.1f}s', flush=True)
        if r.returncode != 0:
            print(r.stderr.strip().splitlines()[-1], flush=True)



if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        run_kriging_plots()
        run_sampling_plots()
        sys.exit(0)

    n_values = [int(a) for a in sys.argv[1:]] or N_VALUES
    for n in n_values:
        print(f'########## n = {n} ##########', flush=True)
        env = dict(os.environ, N_POINTS=str(n), MPLBACKEND='Agg', PYTHONWARNINGS='ignore')
        subprocess.run([sys.executable, __file__, '--worker'], cwd=CODE_DIR, env=env)
    print('########## finished ##########')
