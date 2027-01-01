"""Zero-boilerplate, 100% real-data catalog & LIGO HDF5 loader for ScienceBot experiments.

Loads authentic scientific catalogs and 4096 Hz gravitational-wave strain waveforms directly from
local manifest files (`OPEN_CATALOGS_MANIFEST`, `GWOSC_STRAIN_MANIFEST`, `GWTC_CATALOG_PATH`)
with automatic sparse-field filtering, finite-value enforcement, and ergonomic slicing/indexing
(`cat['cols'][c]`, `cat[c]`, `cat[::2]`, `cat[1::2]`, `for row in cat`, `cat['discovery']`,
`gw['h1']`, `gw['H1']['strain']`) — eliminating boilerplate TypeError/KeyError failures without
ever mocking or synthesizing data.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OPEN_MANIFEST = BASE_DIR / "memory" / "open_catalogs" / "manifest.json"
DEFAULT_GWOSC_MANIFEST = BASE_DIR / "memory" / "gwosc_strain" / "manifest.json"
DEFAULT_GWTC_PATH = BASE_DIR / "memory" / "gwtc_catalog.json"


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


class CatalogResult(dict):
    """Ergonomic real-data container supporting dict, column-array, slice, and row-list idioms."""

    def __init__(self, name: str, rows: List[Dict[str, Any]], req_cols: Sequence[str], *, make_splits: bool = True):
        col_list = list(req_cols)
        if not col_list and rows:
            col_list = [k for k in rows[0].keys() if any(_is_finite_num(r.get(k)) for r in rows[:50])]
        col_arrays: Dict[str, np.ndarray] = {}
        for c in col_list:
            vals = [float(r[c]) if _is_finite_num(r.get(c)) else float("nan") for r in rows]
            col_arrays[c] = np.array(vals, dtype=np.float64)

        super().__init__(
            name=name,
            rows=rows,
            events=rows,
            n=len(rows),
            cols=col_arrays,
        )
        self._name = name
        self._rows = rows
        self._req_cols = col_list
        self._col_arrays = col_arrays
        if make_splits:
            self["discovery"] = CatalogResult(f"{name}:discovery", rows[0::2], col_list, make_splits=False)
            self["holdout"] = CatalogResult(f"{name}:holdout", rows[1::2], col_list, make_splits=False)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            return CatalogResult(self._name, self._rows[key], self._req_cols, make_splits=False)
        if isinstance(key, (int, np.integer)):
            return self._rows[int(key)]
        if isinstance(key, np.ndarray) and key.dtype == bool and len(key) == len(self._rows):
            sub_rows = [r for r, flag in zip(self._rows, key) if bool(flag)]
            return CatalogResult(self._name, sub_rows, self._req_cols, make_splits=False)
        if isinstance(key, str):
            if super().__contains__(key):
                return super().__getitem__(key)
            k_low = key.lower()
            if k_low in ("discovery", "even", "even_rows", "even_split", "train") and super().__contains__("discovery"):
                return super().__getitem__("discovery")
            if k_low in ("holdout", "odd", "odd_rows", "odd_split", "test") and super().__contains__("holdout"):
                return super().__getitem__("holdout")
            if key in self._col_arrays:
                return self._col_arrays[key]
            if key in ("index", "row_idx"):
                return np.arange(len(self._rows), dtype=np.int64)
            if key == "split":
                return np.array(["Discovery" if i % 2 == 0 else "Holdout" for i in range(len(self._rows))])
            if self._rows and any(key in r for r in self._rows[:20]):
                vals = [float(r[key]) if _is_finite_num(r.get(key)) else float("nan") for r in self._rows]
                arr = np.array(vals, dtype=np.float64)
                self._col_arrays[key] = arr
                return arr
        return super().__getitem__(key)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)


class StrainResult(dict):
    """Ergonomic real-strain container supporting `gw['h1']`, `gw['H1']`, and `gw['H1']['strain']`."""

    def __init__(self, event: str, h1: np.ndarray, l1: np.ndarray, fs: float, gps: float):
        super().__init__(
            event=event,
            h1=h1,
            l1=l1,
            H1={"strain": h1, "fs": fs, "gps": gps},
            L1={"strain": l1, "fs": fs, "gps": gps},
            n=int(len(h1)),
            fs=float(fs),
            sample_rate=float(fs),
            gps=float(gps),
        )


def list_open_catalogs() -> List[str]:
    """Return sorted keys of all locally installed real open scientific catalogs."""
    man_path = Path(os.environ.get("OPEN_CATALOGS_MANIFEST") or DEFAULT_OPEN_MANIFEST)
    if not man_path.is_file():
        return []
    data = json.loads(man_path.read_text(encoding="utf-8"))
    return sorted((data.get("catalogs") or {}).keys())


_CATALOG_ALIASES: Dict[str, str] = {
    "solar_indices": "noaa_solar",
    "solar": "noaa_solar",
    "solar_cycle": "noaa_solar",
    "sunspots": "noaa_solar",
    "sunspot": "noaa_solar",
    "f107": "noaa_solar",
    "fireball": "nasa_fireballs",
    "fireballs": "nasa_fireballs",
    "cneos": "nasa_fireballs",
    "cneos_fireballs": "nasa_fireballs",
    "neo": "nasa_neos",
    "neos": "nasa_neos",
    "asteroids": "nasa_neos",
    "sbdb": "nasa_neos",
    "exoplanet": "exoplanets",
    "nasa_exoplanets": "exoplanets",
    "planets": "exoplanets",
    "pantheon": "pantheon_sne",
    "pantheon_shoes": "pantheon_sne",
    "supernovae": "pantheon_sne",
    "supernova": "pantheon_sne",
    "gaia": "gaia_stars",
    "gaia_dr3": "gaia_stars",
    "stars": "gaia_stars",
    "chime": "chime_frb",
    "frb": "chime_frb",
    "frbs": "chime_frb",
    "elements": "chem_elements",
    "pubchem": "chem_elements",
    "periodic_table": "chem_elements",
    "quake": "earthquakes",
    "quakes": "earthquakes",
    "usgs": "earthquakes",
    "usgs_earthquakes": "earthquakes",
    "cern": "cern_dimuon",
    "dimuon": "cern_dimuon",
    "lhc": "cern_dimuon",
    "iaea": "iaea_nuclides",
    "nuclides": "iaea_nuclides",
    "isotopes": "iaea_nuclides",
    "ame2020": "iaea_nuclides",
    "supercon": "superconductors",
    "superconductor": "superconductors",
    "uci_supercon": "superconductors",
    "climate": "climate_co2_enso",
    "co2": "climate_co2_enso",
    "enso": "climate_co2_enso",
    "gistemp": "climate_co2_enso",
    "mauna_loa": "climate_co2_enso",
    "quasars": "smbh_quasars",
    "sdss": "smbh_quasars",
    "sdss_quasars": "smbh_quasars",
    "msigma": "smbh_msigma",
    "smbh": "smbh_msigma",
    "xrb": "xray_binary_bhs",
    "blackcat": "xray_binary_bhs",
    "xray_binaries": "xray_binary_bhs",
    "pdb": "pdb_proteins",
    "proteins": "pdb_proteins",
    "rcsb": "pdb_proteins",
    "buoy": "ocean_buoys",
    "buoys": "ocean_buoys",
    "ndbc": "ocean_buoys",
    "ocean": "ocean_buoys",
    "fermi": "fermi_4fgl",
    "4fgl": "fermi_4fgl",
    "fermi_lat": "fermi_4fgl",
    "fermilpsc": "fermi_4fgl",
    "gamma_rays": "fermi_4fgl",
    "atnf": "atnf_pulsars",
    "pulsar": "atnf_pulsars",
    "pulsars": "atnf_pulsars",
    "neutron_stars": "atnf_pulsars",
    "grb": "fermi_grbs",
    "grbs": "fermi_grbs",
    "gbm": "fermi_grbs",
    "fermi_gbm": "fermi_grbs",
    "gamma_ray_bursts": "fermi_grbs",
    "galaxies": "sdss_galaxies",
    "galaxy": "sdss_galaxies",
    "sdss_galaxy": "sdss_galaxies",
    "sdss_dr17": "sdss_galaxies",
}


def load_catalog(
    name: str,
    cols: Optional[Sequence[str]] = None,
    *,
    positive_cols: Optional[Sequence[str]] = None,
    split: Optional[str] = None,
) -> CatalogResult:
    """Load a real open catalog by manifest key (or common alias, including GWTC) with sparse-None filtering."""
    norm = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("gwtc", "gwtc_catalog", "gwtc3", "gwtc4", "ligo", "ligo_gwtc", "gravitational_waves"):
        return load_gwtc_events(cols, split=split)

    man_path = Path(os.environ.get("OPEN_CATALOGS_MANIFEST") or DEFAULT_OPEN_MANIFEST)
    man = json.loads(man_path.read_text(encoding="utf-8")).get("catalogs") or {}
    if name not in man:
        resolved = _CATALOG_ALIASES.get(norm)
        if resolved and resolved in man:
            name = resolved
        else:
            # Fuzzy fallback: match case-insensitively or by shared token against manifest keys
            toks = [t for t in norm.split("_") if len(t) >= 3]
            cand = next((k for k in man if k.lower() == norm), None)
            if cand is None and toks:
                cand = next((k for k in man if any(t in k.lower() for t in toks)), None)
            if cand is not None:
                name = cand
            else:
                raise KeyError(f"Unknown catalog '{name}'. Available: {sorted(man.keys())}")
    cat_file = Path(man[name]["file"])
    raw_rows = json.loads(cat_file.read_text(encoding="utf-8"))
    if isinstance(raw_rows, dict) and "rows" in raw_rows:
        raw_rows = raw_rows["rows"]

    req_cols = list(cols or [])
    pos_set = set(positive_cols or [])
    kept: List[Dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, dict):
            continue
        ok = True
        for c in req_cols:
            v = r.get(c)
            if not _is_finite_num(v):
                ok = False
                break
            if c in pos_set and float(v) <= 0.0:
                ok = False
                break
        if ok:
            kept.append(r)
    res = CatalogResult(name, kept, req_cols, make_splits=True)
    if split:
        sp = str(split).strip().lower()
        if sp in ("discovery", "even", "even_rows", "even_split", "train"):
            return res["discovery"]
        if sp in ("holdout", "odd", "odd_rows", "odd_split", "test"):
            return res["holdout"]
    return res


def list_gwosc_events() -> List[str]:
    """Return sorted event names available in `GWOSC_STRAIN_MANIFEST`."""
    man_path = Path(os.environ.get("GWOSC_STRAIN_MANIFEST") or DEFAULT_GWOSC_MANIFEST)
    if not man_path.is_file():
        return []
    return sorted((json.loads(man_path.read_text(encoding="utf-8")).get("events") or {}).keys())


def load_gwosc_strain(event: str) -> StrainResult:
    """Load real 4096 Hz H1 & L1 gravitational-wave strain arrays for a GWOSC event in one call."""
    import h5py

    man_path = Path(os.environ.get("GWOSC_STRAIN_MANIFEST") or DEFAULT_GWOSC_MANIFEST)
    events = json.loads(man_path.read_text(encoding="utf-8")).get("events") or {}
    if event not in events:
        raise KeyError(f"Unknown GWOSC event '{event}'. Available: {sorted(events.keys())}")
    ev_info = events[event]
    dets = ev_info.get("detectors") or {}
    with h5py.File(dets["H1"]["file"], "r") as fh:
        h1 = np.asarray(fh["strain"]["Strain"][()], dtype=np.float64)
    with h5py.File(dets["L1"]["file"], "r") as fl:
        l1 = np.asarray(fl["strain"]["Strain"][()], dtype=np.float64)
    n = min(len(h1), len(l1))
    h1 = np.nan_to_num(h1[:n], nan=0.0, posinf=0.0, neginf=0.0)
    l1 = np.nan_to_num(l1[:n], nan=0.0, posinf=0.0, neginf=0.0)
    return StrainResult(
        event=event,
        h1=h1,
        l1=l1,
        fs=float(ev_info.get("sample_rate") or 4096.0),
        gps=float(ev_info.get("gps") or 0.0),
    )


def load_gwtc_events(cols: Optional[Sequence[str]] = None, *, split: Optional[str] = None) -> CatalogResult:
    """Load real LIGO/Virgo/KAGRA GWTC compact-binary merger events from `GWTC_CATALOG_PATH`."""
    cat_path = Path(os.environ.get("GWTC_CATALOG_PATH") or DEFAULT_GWTC_PATH)
    data = json.loads(cat_path.read_text(encoding="utf-8"))
    raw_events = data.get("events", data) if isinstance(data, dict) else data
    req_cols = list(cols or [])
    kept = [
        e for e in raw_events
        if isinstance(e, dict) and all(_is_finite_num(e.get(c)) for c in req_cols)
    ]
    res = CatalogResult("gwtc", kept, req_cols, make_splits=True)
    if split:
        sp = str(split).strip().lower()
        if sp in ("discovery", "even", "even_rows", "even_split", "train"):
            return res["discovery"]
        if sp in ("holdout", "odd", "odd_rows", "odd_split", "test"):
            return res["holdout"]
    return res


def split_discovery_holdout(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic even/odd split (`arr[0::2], arr[1::2]`) for zero-leakage holdout testing."""
    a = np.asarray(arr)
    return a[0::2], a[1::2]


_STATS_KIT_EXPORTS = frozenset({
    "partial_ols_test",
    "partial_correlation_test",
    "power_law_test",
    "spearman_holdout_test",
    "spearman_rank_correlation",
    "sign_asymmetry_test",
    "group_comparison_test",
    "autocorrelation_adjusted_test",
    "finite_arrays",
})


def __getattr__(name: str) -> Any:
    """Ergonomic lazy re-export of `sci_stats_kit` helpers so combined imports never fail."""
    if name in _STATS_KIT_EXPORTS:
        import sci_stats_kit
        return getattr(sci_stats_kit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
