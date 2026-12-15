"""1-D angular power spectra of the red-band transmission, three panels, one curve per source redshift:

    1) T_red x T_red          (auto-spectrum)
    2) T_red x Density        (cross-spectrum)
    3) T_red x Ionized fraction  (cross-spectrum with HII_Fraction)

For n source redshifts, the n red-band transmission maps are cross-correlated in Fourier space with themselves and
with two 2-D fields taken from the lightcone at the SOURCE PLANE (the depth cell that contains the source). The
estimator is your advisor's smith.radial_power_spectrum (plot_tau_CMB_spectra.py): Tukey-apodized maps, weighted
mean subtraction, division by the mean window overlap <W1 W2>, and radial averaging in log-spaced ell bins. The
plotted quantity is Delta^2_ell = ell (ell + 1) C_ell / (2 pi). Cross-spectra can be negative, so by default (--yscale
auto) a panel whose values are all positive (the auto-spectrum) gets a log axis and a panel with negative values gets
the symlog axis used in plot_T_power_spectra.py. Curves are coloured by z0.

Needs plot_tau_CMB_spectra.py in the same directory (as plot_T_power_spectra.py does).

Reads   MAP_DIRECTORY/z0=<z>/<files>.hdf5   (tau_band_avgs; full-map files or chunk files) and the lightcone file
        (Density, HII_Fraction). Works with the GPU code's output (chunks placed by their pixel bounds X0..Y1;
        source cell from SourceCell) and with the older numba output (chunks placed by Chunk; source cell from the
        Redshifts table exactly as in plot_T_cross.py).

Usage:
    python plot_T_power_spectra_1D.py --map_directory tau_maps_xcorr --lightcone_file ~/scratch/rlc_640/All.hdf5
"""
import argparse
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

try:
    import plot_tau_CMB_spectra as smith
except ImportError as err:
    raise ImportError('plot_tau_CMB_spectra.py (the advisor module) must be in the same directory.') from err

RED = 3                                              # band index: UB, B, C, R, UR
PANEL_LABELS = [r'$\mathcal{T}_\text{int, R}\times\mathcal{T}_\text{int, R}$',
                r'$\mathcal{T}_\text{int, R}\times$ Density',
                r'$\mathcal{T}_\text{int, R}\times$ Ionized Fraction',
                r'$\mathcal{T}_\text{int, R}\times$ HI Density']

# ----------------------------------------------------------------------------- reading
def z0_folders(data_dir):
    folders = [os.path.join(data_dir, d) for d in sorted(os.listdir(data_dir))
               if os.path.isdir(os.path.join(data_dir, d))]
    if not folders:
        raise FileNotFoundError(f'No source-redshift folders in {data_dir}')
    return folders


def open_map_files(z0_dir):
    """Open only finished map files (skips .lock folders and .partial files left by a crashed run)."""
    names = sorted(f for f in os.listdir(z0_dir) if f.endswith('.hdf5'))
    if not names:
        raise FileNotFoundError(f'No .hdf5 files in {z0_dir}')
    return [h5py.File(os.path.join(z0_dir, name), 'r') for name in names]


def source_redshift(s):
    key = 'SourceRedshiftRequested' if 'SourceRedshiftRequested' in s.attrs else 'Redshift'
    return float(np.asarray(s.attrs[key]).squeeze())


def load_red_transmission(files, band=RED):
    """Transmission map [x, y] of one band, stitched from one file or from chunk files."""
    s0 = files[0]
    if 'X0' in s0.attrs:                                         # GPU output: chunks carry their pixel bounds
        nx = max(int(s.attrs['X1']) for s in files)
        ny = max(int(s.attrs['Y1']) for s in files)
        T = np.full((nx, ny), np.nan)
        for s in files:
            x0, x1, y0, y1 = (int(s.attrs[a]) for a in ('X0', 'X1', 'Y0', 'Y1'))
            T[x0:x1, y0:y1] = np.exp(-s['tau_band_avgs'][band])
        if np.isnan(T).any():
            raise ValueError('Some pixels are missing: are chunk files absent?')
        return T
    n_chunks = int(np.sqrt(len(files)))                          # numba output, as in plot_T_cross.py
    size = s0['tau_band_avgs'].shape[1]
    T = np.zeros((n_chunks * size, n_chunks * size))
    for s in files:
        c = int(s.attrs['Chunk'])
        T[size * (c // n_chunks):size * (c // n_chunks + 1), size * (c % n_chunks):size * (c % n_chunks + 1)] = \
            np.exp(-s['tau_band_avgs'][band])
    return T


def source_cell(s, edges, z0):
    """Depth cell of the source: SourceCell when the file records it (GPU output; the cell that contains the exact
    source redshift), otherwise the rule used in plot_T_cross.py (right for numba output, whose source redshift is
    snapped to a cell edge)."""
    if 'SourceCell' in s.attrs:
        return int(s.attrs['SourceCell'])
    return int(np.argmax(edges <= z0))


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


def load_records(map_dir, lightcone_file):
    """One dict per source redshift, sorted by z0: z0, cell, T_r (red transmission), density, x_HII."""
    entries = []
    for folder in z0_folders(map_dir):
        files = open_map_files(folder)
        try:
            z0 = source_redshift(files[0])
            with h5py.File(lightcone_file, 'r') as cone:
                edges = cone['Redshifts'][:]
            entries.append(dict(z0=z0, cell=source_cell(files[0], edges, z0), T_r=load_red_transmission(files)))
        finally:
            for f in files:
                f.close()
    entries.sort(key=lambda e: e['cell'])                        # by cell: reuses cached depth blocks
    with h5py.File(lightcone_file, 'r') as cone:
        dens, hii = SliceReader(cone['Density']), SliceReader(cone['HII_Fraction'])
        for e in entries:
            e['density'], e['x_HII'] = dens[e['cell']], hii[e['cell']]
            e['rho_HI'] = e['density'] * np.clip(1.0 - e['x_HII'], 0.0, 1.0)   # density x neutral fraction
            if e['density'].shape != e['T_r'].shape:
                raise ValueError(f"z0={e['z0']}: map is {e['T_r'].shape} but the lightcone slice is {e['density'].shape}")
    entries.sort(key=lambda e: e['z0'])
    return entries


# ----------------------------------------------------------------------------- power spectra
def compute_curves(records, theta_deg, nbins, apod_frac, apod_kind):
    """curves[panel] = [(z0, ell, Delta^2_ell), ...] using the advisor's smith.radial_power_spectrum."""
    curves = [[] for _ in PANEL_LABELS]
    for r in records:
        for p, map2 in enumerate((r['T_r'], r['density'], r['x_HII'], r['rho_HI'])):
            ell, Cl, *_ = smith.radial_power_spectrum(
                r['T_r'], map2=map2, theta_deg=theta_deg, nbins=nbins, logbins=True,
                apod_frac=apod_frac, apod_kind=apod_kind)
            curves[p].append((r['z0'], ell, ell * (ell + 1.0) / (2.0 * np.pi) * Cl))
    return curves


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--map_directory', '--map-directory', '--directory', dest='map_directory', default='tau_maps',
                   help='directory containing one folder of map files per source redshift')
    p.add_argument('--lightcone_file', '--lightcone-file', dest='lightcone_file', default='All_40.hdf5',
                   help='lightcone file with Density and HII_Fraction')
    p.add_argument('--output', default='cross_pows_1D_3panel.png')
    p.add_argument('--theta-deg', type=float, default=3.6, help='field of view of the maps in degrees')
    p.add_argument('--nbins', type=int, default=40, help='number of log-spaced ell bins')
    p.add_argument('--apod-frac', type=float, default=0.05, help='apodization taper fraction')
    p.add_argument('--apod-kind', choices=['tukey', 'hann'], default='tukey')
    p.add_argument('--yscale', choices=['auto', 'symlog', 'log', 'linear'], default='auto')
    p.add_argument('--cmap', default='inferno_r')
    args = p.parse_args()

    map_dir = os.path.abspath(args.map_directory)
    if not os.path.isdir(map_dir):
        raise FileNotFoundError(f'Could not find map directory: {map_dir}')
    records = load_records(map_dir, args.lightcone_file)
    print(f'{len(records)} source redshifts: ' + ', '.join(f"{r['z0']:.3f} (cell {r['cell']})" for r in records))
    curves = compute_curves(records, args.theta_deg, args.nbins, args.apod_frac, args.apod_kind)

    z0s = [r['z0'] for r in records]
    cmap = plt.get_cmap(args.cmap)
    norm = Normalize(vmin=min(z0s)-1, vmax=max(z0s))
    fig, axes = plt.subplots(1, 4, figsize=(4 * 3.3, 3.0), sharex=True)
    for ax, label, panel in zip(axes, PANEL_LABELS, curves):
        for z0, ell, d2 in reversed(panel):
            ax.plot(ell, d2, color=cmap(norm(z0)), lw=1.5)
        ax.set_xscale('log')
        scale = args.yscale
        if scale == 'auto':
            vals = np.concatenate([d2[np.isfinite(d2)] for _, _, d2 in panel])
            scale = 'log' if vals.size and vals.min() > 0 else 'symlog'
        if scale == 'symlog':
            ymax = np.nanmax([np.nanmax(np.abs(d2)) for _, _, d2 in panel])
            ax.set_yscale('symlog', linthresh=1e-3 * ymax)        # cross-spectra can go negative
        elif scale == 'log':
            ax.set_yscale('log')
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(r'$\ell$', fontsize=9)
        ax.minorticks_on()
    axes[0].set_ylabel(r'$\Delta^2_\ell$', fontsize=10)
    plt.subplots_adjust(wspace=0.3, hspace=0.5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, pad=0.015, aspect=30, fraction=0.02)
    cbar.ax.set_ylim(min(z0s), max(z0s))
    cbar.set_label(r'$z_0$', fontsize=10)
    fig.savefig(args.output, dpi=200, bbox_inches='tight')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()