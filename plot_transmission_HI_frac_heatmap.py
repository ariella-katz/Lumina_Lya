"""Heat map of the per-pixel transmission versus HI fraction, one panel per source redshift.

For every pixel of the map, take the transmission T (default: TOTAL transmission over the whole spectrum; or one
band's, see --band) and the neutral hydrogen fraction x_HI = 1 - HII_Fraction at the same pixel in the SOURCE PLANE
(the depth cell that contains the source, recorded in the output files as SourceCell). The pixels are counted in a
2-D histogram (x = transmission, y = x_HI) and coloured by the fraction of pixels in each cell on a logarithmic
scale. All panels share the same bins, axis ranges and colour scale, so redshifts are directly comparable. Each
panel title also gives the slice's mean neutral fraction <x_HI> (volume-weighted).

Total transmission (--band total, the default): the frequency-weighted mean transmission over the whole spectrum
(-2000 to +2000 km/s), built exactly from the five band maps, T_total = sum_b f_b T_b, where f_b is the share of
band b in the total frequency range (from the band edges recorded in the files; for --legacy files, the share of
samples). --band ultrablue|blue|center|red|ultrared selects a single band instead.

Transmission axis (--tscale): linear 0-1 for total, red and ultrared, log10 T from --tmin-exp to 0 for the bluer
bands (as plot_T_maps.py does); override with --tscale linear|log. In log mode, pixels below the lower limit are
counted in the first bin.

HI-fraction axis (--hi-scale): log10 x_HI (default) from --xhi-min-exp (default -7) to 0, which resolves the ionized
(~1e-4) and neutral (~1) populations; or linear 0-1. In log mode, pixels with x_HI below 10^(--xhi-min-exp),
including fully ionized pixels with x_HI = 0, are counted in the first bin and their fraction is printed (the
HII fraction is stored in single precision, so x_HI values below ~1e-7 are not resolved anyway).

Reads   MAPS_DIR/z0=<z>/tau_map_<z>_<suffix>.hdf5   (tau_band_avgs, full map or chunk files)
and     --input (the lightcone file, for HII_Fraction).

Usage:
    python plot_transmission_hi_heatmap.py --maps-dir tau_maps_xcorr --input /scratch/.../All.hdf5 \
        --output transmission_hi.png
"""
import argparse
import math
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

BANDS = {'ultrablue': 0, 'blue': 1, 'center': 2, 'red': 3, 'ultrared': 4}
LOG10_E = np.log10(np.e)
C_CM_S = 2.99792458e10


def z0_folders(data_dir):
    folders = [os.path.join(data_dir, d) for d in sorted(os.listdir(data_dir))
               if d.startswith('z0=') and os.path.isdir(os.path.join(data_dir, d))]
    if not folders:
        raise FileNotFoundError(f'No z0=... folders in {data_dir}')
    return folders


def open_map_files(z0_dir):
    """Open only finished map files (skips .lock folders and .partial files left by a crashed run)."""
    names = sorted(f for f in os.listdir(z0_dir) if f.endswith('.hdf5'))
    if not names:
        raise FileNotFoundError(f'No .hdf5 files in {z0_dir}')
    return [h5py.File(os.path.join(z0_dir, name), 'r') for name in names]


def load_band_tau(files, band):
    """Band optical-depth map [x, y], stitched from one file or from chunk files by their pixel bounds."""
    nx = max(int(s.attrs['X1']) for s in files)
    ny = max(int(s.attrs['Y1']) for s in files)
    tau = np.full((nx, ny), np.nan)
    for s in files:
        x0, x1, y0, y1 = (int(s.attrs[a]) for a in ('X0', 'X1', 'Y0', 'Y1'))
        tau[x0:x1, y0:y1] = s['tau_band_avgs'][band]
    if np.isnan(tau).any():
        raise ValueError('Some pixels are missing: are chunk files absent?')
    return tau


def band_fractions(s):
    """Share of each band in the total spectrum: its frequency width (default mode) or its sample count (--legacy)."""
    if int(s.attrs['Legacy']):
        n = (s['frequency_weights'][:] > 0).sum(axis=1).astype(float)
        return n / n.sum()
    q = 1.0 / (1.0 + s['freq_band_edges'][:] * 1e5 / C_CM_S)          # band edges, km/s -> photon frequency / nu_0
    w = q[:-1] - q[1:]
    return w / w.sum()


def load_total_tau(files):
    """Effective total optical depth -log(sum_b f_b exp(-tau_b)); computed stably (log-sum-exp)."""
    logf = np.log(band_fractions(files[0]))[:, None, None]
    a = -np.stack([load_band_tau(files, b) for b in range(5)]) + logf
    m = a.max(axis=0)
    return -(m + np.log(np.exp(a - m).sum(axis=0)))


def load_tau(files, band):
    return load_total_tau(files) if band == 'total' else load_band_tau(files, band)


class SliceReader:
    """Read single depth slices [x, y] of a cube, caching the stored depth-block (sort cells to reuse it)."""

    def __init__(self, dataset):
        self.ds = dataset
        self.depth = dataset.chunks[2] if dataset.chunks else 64
        self.start, self.block = None, None

    def __getitem__(self, k):
        if self.block is None or not (self.start <= k < self.start + self.block.shape[2]):
            self.start = (k // self.depth) * self.depth
            self.block = self.ds[:, :, self.start:self.start + self.depth]
        return self.block[:, :, k - self.start].astype(np.float64)


def load_pixels(maps_dir, input_path, band, only):
    """[(z0, tau_map, x_HI map)] sorted by redshift; x_HI = 1 - HII_Fraction at the source plane, clipped to [0, 1]."""
    entries = []
    for folder in z0_folders(maps_dir):
        files = open_map_files(folder)
        try:
            z0 = float(np.asarray(files[0].attrs['SourceRedshiftRequested']).squeeze())
            if only is None or any(abs(z0 - t) < 1e-6 for t in only):
                entries.append((z0, int(files[0].attrs['SourceCell']), load_tau(files, band)))
        finally:
            for f in files:
                f.close()
    if not entries:
        raise FileNotFoundError('No matching source redshifts found.')
    entries.sort(key=lambda e: e[1])                             # by cell: reuses cached depth blocks
    out = []
    with h5py.File(input_path, 'r') as f:
        hii = SliceReader(f['HII_Fraction'])
        for z0, cell, tau in entries:
            xhi = np.clip(1.0 - hii[cell], 0.0, 1.0)
            if xhi.shape != tau.shape:
                raise ValueError(f'Map is {tau.shape} but the HII-fraction slice is {xhi.shape}')
            out.append((z0, tau, xhi))
    out.sort(key=lambda e: e[0])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--maps-dir', required=True, help='directory with the z0=... folders (band maps)')
    p.add_argument('--input', required=True, help='lightcone file with HII_Fraction (e.g. All.hdf5)')
    p.add_argument('--output', default='transmission_hi.png')
    p.add_argument('--band', choices=list(BANDS) + ['total'], default='total',
                   help='total transmission over the whole spectrum (default) or a single band')
    p.add_argument('--redshifts', type=float, nargs='+', default=None, help='subset of source redshifts (default: all)')
    p.add_argument('--tscale', choices=['auto', 'linear', 'log'], default='auto')
    p.add_argument('--tmin-exp', type=float, default=-10.0, help='lowest log10(T) bin edge in log mode')
    p.add_argument('--hi-scale', choices=['log', 'linear'], default='log', help='scale of the x_HI axis (default log)')
    p.add_argument('--xhi-min-exp', type=float, default=-7.0, help='lowest log10(x_HI) bin edge in log mode')
    p.add_argument('--bins', type=int, default=60, help='bins along each axis')
    p.add_argument('--cmap', default='viridis')
    args = p.parse_args()

    band = 'total' if args.band == 'total' else BANDS[args.band]
    log_t = args.tscale == 'log' or (args.tscale == 'auto' and band != 'total' and band < 3)
    log_h = args.hi_scale == 'log'
    data = load_pixels(os.path.abspath(args.maps_dir), args.input, band, args.redshifts)

    xe = np.linspace(args.tmin_exp, 0.0, args.bins + 1) if log_t else np.linspace(0.0, 1.0, args.bins + 1)
    ye = np.linspace(args.xhi_min_exp, 0.0, args.bins + 1) if log_h else np.linspace(0.0, 1.0, args.bins + 1)
    floor = 10.0 ** args.xhi_min_exp

    fracs, means = [], []
    for z0, tau, xhi in data:
        x = (np.clip(-tau * LOG10_E, args.tmin_exp, 0.0) if log_t else np.exp(-tau)).ravel()
        y = (np.log10(np.clip(xhi, floor, 1.0)) if log_h else xhi).ravel()
        counts, _, _ = np.histogram2d(x, y, bins=[xe, ye])
        fracs.append(counts / x.size)
        means.append(xhi.mean())
        below = f'; {np.mean(xhi < floor):.2%} of pixels below {floor:g} (in the first bin)' if log_h else ''
        print(f'z0={z0:.3f}: {x.size} pixels, <x_HI> = {xhi.mean():.4g}{below}')
    norm = LogNorm(vmin=min(f[f > 0].min() for f in fracs), vmax=max(f.max() for f in fracs))

    n = len(data)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols + 1.2, 3.3 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    mesh = None
    for ax, (z0, _, _), frac, mean in zip(axes.flat, data, fracs, means):
        mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(frac, 0).T, norm=norm, cmap=args.cmap)
        ax.set_title(rf'$z_0$={z0:.2f},  $\langle x_{{\rm HI}}\rangle$={mean:.3g}', fontsize=10)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    xlabel = (rf'$\log_{{10}}\mathcal{{T}}_{{\rm {args.band}}}$' if log_t else rf'$\mathcal{{T}}_{{\rm {args.band}}}$')
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\log_{10}x_{\rm HI}$' if log_h else r'$x_{\rm HI}$')
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label='fraction of pixels')
    fig.savefig(args.output, dpi=200, bbox_inches='tight')
    print(f'Wrote {args.output} ({n} redshifts)')


if __name__ == '__main__':
    main()
