"""FTIR forward model on a given wavenumber grid: cross-sections -> Beer-Lambert -> ILS -> artifacts."""
from pathlib import Path
import numpy as np
from scipy import fft

HITRAN_ID = {"H2O": 1, "CO2": 2, "O3": 3, "N2O": 4, "CO": 5, "CH4": 6, "NO": 8, "SO2": 9, "NO2": 10, "NH3": 11}
KB = 1.380649e-23

def air_density(T=296.0, p_atm=1.0):
    """Molecules per cm3 of air."""
    return p_atm * 101325.0 / (KB * T) * 1e-6

def _demo_sigma(gas, fine):
    """Invented comb-like bands for an offline smoke test. NOT HITRAN."""
    rng = np.random.default_rng(HITRAN_ID[gas]); s = np.zeros_like(fine)
    for c in rng.uniform(fine[0] + 150, fine[-1] - 150, 3):
        gap, width = rng.uniform(3, 12), rng.uniform(25, 60)
        for j in range(-20, 21):
            s += np.exp(-(j * gap / width) ** 2) * 0.09 / ((fine - (c + j * gap)) ** 2 + 0.09)
    return 1e-19 * s / s.max()                      # peak cross-section 1e-19 cm2/molecule (demo value)

def _hitran_sigma(gas, fine, cache):
    import hapi
    hapi.db_begin(str(cache / "hitran"))
    if gas not in hapi.getTableList():
        hapi.fetch(gas, HITRAN_ID[gas], 1, float(fine[0]), float(fine[-1]))      # main isotopologue
    _, k = hapi.absorptionCoefficient_Voigt(SourceTables=gas, WavenumberGrid=fine,
        Environment={"T": 296.0, "p": 1.0}, Diluent={"air": 1.0}, HITRAN_units=True)     # cm2/molecule
    return k

def ils(T, resolution, step):
    """Sinc instrument line shape = truncating the interferogram at max OPD L (FWHM ~ 0.603 / L)."""
    L = 0.603 / resolution
    F = fft.rfft(T - 1.0, axis=-1)
    F[..., fft.rfftfreq(T.shape[-1], d=step) > L] = 0
    return fft.irfft(F, n=T.shape[-1], axis=-1) + 1.0

class Simulator:
    def __init__(self, grid, gases, source="demo", resolution=40.0, path_cm=100.0, step=0.2, margin=100.0, cache="outputs/bonus_cache"):
        self.grid, self.gases, self.res, self.path, self.step = np.asarray(grid, float), list(gases), resolution, path_cm, step
        self.fine = np.arange(self.grid[0] - margin, self.grid[-1] + margin + step, step)
        cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
        f = cache / f"sigma_{source}_{len(self.gases)}g_{step}_{int(self.grid[0])}_{int(self.grid[-1])}.npy"
        if f.exists():
            self.sigma = np.load(f)
        else:
            self.sigma = np.stack([(_hitran_sigma(g, self.fine, cache) if source == "hitran" else _demo_sigma(g, self.fine))
                                   for g in self.gases]).astype(np.float32)
            np.save(f, self.sigma)
        self.per_ppm = 1e-6 * air_density() * self.path      # tau per (ppm * cross-section)

    def mixtures(self, n, rng, ppm_range=(10, 10000)):
        G = len(self.gases)
        count = rng.integers(0, G + 1, n)
        order = rng.random((n, G)).argsort(1).argsort(1)
        ppm = np.exp(rng.uniform(np.log(ppm_range[0]), np.log(ppm_range[1]), (n, G)))
        return ((order < count[:, None]) * ppm).astype(np.float32)

    def simulate(self, ppm, seed=0, snr=(500, 3000), drift=0.02, shift=2.0, chunk=64):
        """Returns dict(transmittance, absorbance), both (n, len(grid)) float32."""
        rng = np.random.default_rng(seed); n, C = len(ppm), len(self.grid)
        Tout = np.empty((n, C), np.float32); Aout = np.empty((n, C), np.float32)
        u = np.linspace(-1, 1, C)
        for i in range(0, n, chunk):
            tau = (ppm[i:i + chunk] * self.per_ppm) @ self.sigma
            T = ils(np.exp(-tau), self.res, self.step); m = len(T); row = np.arange(m)[:, None]
            pos = (self.grid[None] + rng.uniform(-shift, shift, (m, 1)) - self.fine[0]) / self.step     # x-axis shift
            j = np.clip(pos.astype(int), 0, len(self.fine) - 2); w = pos - j
            I = T[row, j] * (1 - w) + T[row, j + 1] * w
            s = 1 / rng.uniform(*snr, (m, 1))
            I = I * (1 + s * rng.standard_normal(I.shape)) + s * rng.standard_normal(I.shape)
            a = rng.uniform(-drift, drift, (m, 4))
            base = a[:, :1] + a[:, 1:2] * u + a[:, 2:3] * u ** 2 + a[:, 3:4] * np.sin(
                np.pi * rng.uniform(0.5, 3, (m, 1)) * u + rng.uniform(0, 2 * np.pi, (m, 1)))
            A = -np.log(np.clip(I, 1e-3, None)) + base
            Aout[i:i + chunk], Tout[i:i + chunk] = A, np.exp(-A)
        return dict(transmittance=Tout, absorbance=Aout)
