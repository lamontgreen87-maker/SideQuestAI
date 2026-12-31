"""Fetch real public multi-domain scientific catalogs into memory/open_catalogs/ for Data-First science.

Domains covered (12 open authoritative archives):
  - Astrophysics & Cosmology: NASA Exoplanet Archive (all confirmed), Pantheon+SH0ES SNe Ia,
    ESA Gaia DR3 stars, CHIME/FRB Catalog 2, NOAA SWPC Solar Cycle
  - Planetary Science: NASA/JPL CNEOS Fireballs, NASA/JPL SBDB Near-Earth Asteroids
  - Particle Physics: CERN CMS Open Data LHC Dimuon Collisions (pp -> mu+ mu-)
  - Nuclear Physics: IAEA LiveChart / AME2020 Nuclide Ground States
  - Condensed Matter / Materials Science: UCI SuperCon Superconductors (Tc)
  - Chemistry: NCBI PubChem Periodic Table Elements
  - Earth & Climate Science: Merged NOAA Mauna Loa CO2 + NASA GISTEMP + NOAA ENSO ONI, USGS Earthquakes
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import zipfile
from pathlib import Path
import requests

OUT_DIR = Path(__file__).resolve().parent / "memory" / "open_catalogs"
MANIFEST_PATH = OUT_DIR / "manifest.json"
UA = {"User-Agent": "SideQuestAI-ScienceBot/2.0"}


def _safe_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "inf", "-inf", "none", "null", "***", "****"):
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def fetch_exoplanets() -> dict:
    url = (
        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
        "query=select+pl_name,pl_orbper,pl_rade,pl_bmasse,pl_dens,pl_orbsmax,pl_eqt,pl_insol,pl_orbeccen,"
        "st_teff,st_rad,st_mass,st_met,st_logg,st_age,st_lum,sy_dist,sy_pnum+"
        "from+pscomppars+where+pl_bmasse+is+not+null+and+pl_rade+is+not+null+and+pl_orbper+is+not+null"
        "&format=json"
    )
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    rows = resp.json()
    out = OUT_DIR / "exoplanets.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NASA Exoplanet Archive (pscomppars — full confirmed mass+radius+period catalog)",
        "fields": [
            "pl_name", "pl_orbper", "pl_rade", "pl_bmasse", "pl_dens", "pl_orbsmax",
            "pl_eqt", "pl_insol", "pl_orbeccen", "st_teff", "st_rad", "st_mass",
            "st_met", "st_logg", "st_age", "st_lum", "sy_dist", "sy_pnum",
        ],
    }


def fetch_pantheon_sne() -> dict:
    url = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
    resp = requests.get(url, headers=UA, timeout=30)
    resp.raise_for_status()
    lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    header = lines[0].split()
    idx = {k: i for i, k in enumerate(header)}
    rows = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < len(header):
            continue
        try:
            rows.append({
                "cid": parts[idx["CID"]],
                "zhd": float(parts[idx["zHD"]]),
                "zhel": float(parts[idx["zHEL"]]),
                "m_b_corr": float(parts[idx["m_b_corr"]]),
                "mu_sh0es": float(parts[idx["MU_SH0ES"]]),
                "mu_err": float(parts[idx["MU_SH0ES_ERR_DIAG"]]),
            })
        except Exception:
            continue
    out = OUT_DIR / "pantheon_sne.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "Pantheon+SH0ES Type Ia Supernovae",
        "fields": ["cid", "zhd", "zhel", "m_b_corr", "mu_sh0es", "mu_err"],
    }


def fetch_usgs_earthquakes() -> dict:
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&minmagnitude=4.5&limit=2000"
    resp = requests.get(url, headers=UA, timeout=45)
    resp.raise_for_status()
    feats = resp.json().get("features", [])
    rows = []
    for f in feats:
        p = f.get("properties") or {}
        coords = (f.get("geometry") or {}).get("coordinates") or [None, None, None]
        mag = _safe_float(p.get("mag"))
        depth = _safe_float(coords[2]) if len(coords) >= 3 else None
        if mag is None or depth is None:
            continue
        rows.append({
            "id": f.get("id"),
            "mag": mag,
            "time_ms": p.get("time"),
            "lon": _safe_float(coords[0]),
            "lat": _safe_float(coords[1]),
            "depth_km": depth,
            "rms": _safe_float(p.get("rms")),
            "gap": _safe_float(p.get("gap")),
            "sig": _safe_float(p.get("sig")),
            "tsunami": int(bool(p.get("tsunami"))),
            "place": p.get("place"),
        })
    out = OUT_DIR / "earthquakes.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "USGS ComCat M4.5+ Global Earthquakes",
        "fields": ["id", "mag", "time_ms", "lon", "lat", "depth_km", "rms", "gap", "sig", "tsunami", "place"],
    }


def fetch_gaia_stars() -> dict:
    url = (
        "https://gea.esac.esa.int/tap-server/tap/sync?"
        "REQUEST=doQuery&LANG=ADQL&FORMAT=json&QUERY="
        "SELECT+TOP+3500+source_id,ra,dec,parallax,pmra,pmdec,phot_g_mean_mag,bp_rp,"
        "radial_velocity,teff_gspphot,logg_gspphot,mh_gspphot,ruwe+"
        "FROM+gaiadr3.gaia_source+WHERE+parallax>10+AND+radial_velocity+IS+NOT+NULL+"
        "AND+teff_gspphot+IS+NOT+NULL+ORDER+BY+parallax+DESC"
    )
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    cols = [m["name"] for m in payload.get("metadata", [])]
    rows = []
    for raw in payload.get("data", []):
        row = dict(zip(cols, raw))
        plx = _safe_float(row.get("parallax"))
        g_mag = _safe_float(row.get("phot_g_mean_mag"))
        pmra = _safe_float(row.get("pmra"))
        pmdec = _safe_float(row.get("pmdec"))
        rv = _safe_float(row.get("radial_velocity"))
        if not plx or plx <= 0 or g_mag is None or pmra is None or pmdec is None or rv is None:
            continue
        dist_pc = 1000.0 / plx
        abs_mg = g_mag - 5.0 * (math.log10(dist_pc) - 1.0)
        v_tan = 4.74047 * ((pmra ** 2 + pmdec ** 2) ** 0.5) / plx
        rows.append({
            "source_id": str(row.get("source_id")),
            "parallax_mas": plx,
            "dist_pc": round(dist_pc, 4),
            "phot_g_mean_mag": g_mag,
            "abs_mg": round(abs_mg, 4),
            "bp_rp": _safe_float(row.get("bp_rp")),
            "radial_velocity": rv,
            "v_tan_kms": round(v_tan, 4),
            "teff_gspphot": _safe_float(row.get("teff_gspphot")),
            "logg_gspphot": _safe_float(row.get("logg_gspphot")),
            "mh_gspphot": _safe_float(row.get("mh_gspphot")),
            "ruwe": _safe_float(row.get("ruwe")),
        })
    out = OUT_DIR / "gaia_stars.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "ESA Gaia DR3 Nearby Stars (parallax > 10 mas, with RUWE)",
        "fields": [
            "source_id", "parallax_mas", "dist_pc", "phot_g_mean_mag", "abs_mg",
            "bp_rp", "radial_velocity", "v_tan_kms", "teff_gspphot", "logg_gspphot", "mh_gspphot", "ruwe",
        ],
    }


def fetch_chime_frb() -> dict:
    rows = []
    for page in range(1, 7):
        url = f"https://chime-frb.ca/api/v1/catalogs/catalog2/bursts?per_page=100&page={page}"
        resp = requests.get(url, headers=UA, timeout=30)
        resp.raise_for_status()
        batch = resp.json().get("rows") or []
        if not batch:
            break
        for b in batch:
            if b.get("excluded_flag") or b.get("sidelobe_flag"):
                continue
            dm = _safe_float(b.get("dm_fitb")) or _safe_float(b.get("bonsai_dm"))
            snr = _safe_float(b.get("snr_fitb")) or _safe_float(b.get("bonsai_snr"))
            if dm is None or snr is None:
                continue
            rows.append({
                "tns_name": b.get("tns_name"),
                "is_repeater": 1 if str(b.get("repeater_name") or "").strip() else 0,
                "gl": _safe_float(b.get("gl")),
                "gb": _safe_float(b.get("gb")),
                "snr_fitb": snr,
                "dm_fitb": dm,
                "dm_exc_ne2001": _safe_float(b.get("dm_exc_ne2001")),
                "fluence": _safe_float(b.get("fluence")),
                "flux": _safe_float(b.get("flux")),
                "width_fitb": _safe_float(b.get("width_fitb")),
                "scat_time": _safe_float(b.get("scat_time")),
                "sp_idx": _safe_float(b.get("sp_idx")),
                "peak_freq": _safe_float(b.get("peak_freq")),
            })
    out = OUT_DIR / "chime_frb.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "CHIME/FRB Catalog 2 Real Fast Radio Bursts",
        "fields": [
            "tns_name", "is_repeater", "gl", "gb", "snr_fitb", "dm_fitb",
            "dm_exc_ne2001", "fluence", "flux", "width_fitb", "scat_time", "sp_idx", "peak_freq",
        ],
    }


def fetch_pubchem_elements() -> dict:
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON"
    resp = requests.get(url, headers=UA, timeout=30)
    resp.raise_for_status()
    tbl = resp.json().get("Table") or {}
    cols = tbl.get("Columns", {}).get("Column", [])
    rows = []
    for raw in tbl.get("Row", []):
        cell = raw.get("Cell") or []
        d = dict(zip(cols, cell))
        z = _safe_float(d.get("AtomicNumber"))
        if z is None:
            continue
        rows.append({
            "atomic_number": int(z),
            "symbol": d.get("Symbol"),
            "name": d.get("Name"),
            "atomic_weight": _safe_float(d.get("AtomicWeight")),
            "electronegativity": _safe_float(d.get("Electronegativity")),
            "atomic_radius": _safe_float(d.get("AtomicRadius")),
            "ionization_energy": _safe_float(d.get("IonizationEnergy")),
            "electron_affinity": _safe_float(d.get("ElectronAffinity")),
            "melting_point": _safe_float(d.get("MeltingPoint")),
            "boiling_point": _safe_float(d.get("BoilingPoint")),
            "density": _safe_float(d.get("Density")),
            "group_block": d.get("GroupBlock"),
        })
    out = OUT_DIR / "chem_elements.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NCBI PubChem Periodic Table Elements",
        "fields": [
            "atomic_number", "symbol", "name", "atomic_weight", "electronegativity",
            "atomic_radius", "ionization_energy", "electron_affinity",
            "melting_point", "boiling_point", "density", "group_block",
        ],
    }


def fetch_noaa_solar() -> dict:
    sc = requests.get("https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json", headers=UA, timeout=30)
    sc.raise_for_status()
    rows = []
    for item in sc.json():
        if not isinstance(item, dict):
            continue
        tag = str(item.get("time-tag") or item.get("time_tag") or "")
        ssn = _safe_float(item.get("ssn"))
        f107 = _safe_float(item.get("f10.7"))
        if not tag or ssn is None or ssn < 0:
            continue
        sm_ssn = _safe_float(item.get("smoothed_ssn"))
        sm_f107 = _safe_float(item.get("smoothed_f10.7"))
        rows.append({
            "time_tag": tag,
            "ssn": ssn,
            "smoothed_ssn": sm_ssn if (sm_ssn is not None and sm_ssn >= 0) else None,
            "f107_flux": f107 if (f107 is not None and f107 >= 0) else None,
            "smoothed_f107": sm_f107 if (sm_f107 is not None and sm_f107 >= 0) else None,
        })
    out = OUT_DIR / "noaa_solar.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NOAA SWPC Observed Solar Cycle Indices (Sunspot Number & F10.7)",
        "fields": ["time_tag", "ssn", "smoothed_ssn", "f107_flux", "smoothed_f107"],
    }


def fetch_cern_dimuon() -> dict:
    """CERN CMS Open Data (Record 545): Real LHC 7 TeV pp -> mu+ mu- collision events (deterministic 8,000-row sample)."""
    url = "https://opendata.cern.ch/record/545/files/Dimuon_DoubleMu.csv"
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    all_rows = []
    for idx_r, r in enumerate(reader):
        # Deterministic 1-in-12 stride across the 100k dataset -> ~8,333 unbiased events spanning J/psi, Upsilon, Z
        if idx_r % 12 != 0:
            continue
        m = _safe_float(r.get("M"))
        e1, pt1, eta1, phi1, q1 = (
            _safe_float(r.get("E1")), _safe_float(r.get("pt1")),
            _safe_float(r.get("eta1")), _safe_float(r.get("phi1")), _safe_float(r.get("Q1")),
        )
        e2, pt2, eta2, phi2, q2 = (
            _safe_float(r.get("E2")), _safe_float(r.get("pt2")),
            _safe_float(r.get("eta2")), _safe_float(r.get("phi2")), _safe_float(r.get("Q2")),
        )
        px1, py1, px2, py2 = (
            _safe_float(r.get("px1")), _safe_float(r.get("py1")),
            _safe_float(r.get("px2")), _safe_float(r.get("py2")),
        )
        if None in (m, e1, pt1, eta1, phi1, q1, e2, pt2, eta2, phi2, q2, px1, py1, px2, py2):
            continue
        dphi = abs(phi1 - phi2)
        if dphi > math.pi:
            dphi = 2.0 * math.pi - dphi
        delta_r = math.hypot(eta1 - eta2, dphi)
        dimuon_pt = math.hypot(px1 + px2, py1 + py2)
        all_rows.append({
            "invariant_mass_gev": round(m, 4),
            "dimuon_pt_gev": round(dimuon_pt, 4),
            "delta_r": round(delta_r, 4),
            "opp_sign": 1 if (q1 * q2) < 0 else 0,
            "pt1": round(pt1, 4),
            "eta1": round(eta1, 4),
            "phi1": round(phi1, 4),
            "e1": round(e1, 4),
            "pt2": round(pt2, 4),
            "eta2": round(eta2, 4),
            "phi2": round(phi2, 4),
            "e2": round(e2, 4),
        })
    out = OUT_DIR / "cern_dimuon.json"
    out.write_text(json.dumps(all_rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(all_rows),
        "source": "CERN CMS Open Data (Record 545) Real LHC pp -> mu+ mu- Collisions",
        "fields": [
            "invariant_mass_gev", "dimuon_pt_gev", "delta_r", "opp_sign",
            "pt1", "eta1", "phi1", "e1", "pt2", "eta2", "phi2", "e2",
        ],
    }


def fetch_iaea_nuclides() -> dict:
    """IAEA LiveChart / AME2020 Real Nuclear Ground-State Properties (~3,387 isotopes)."""
    url = "https://nds.iaea.org/relnsd/v1/data?fields=ground_states&nuclides=all"
    resp = requests.get(url, headers=UA, timeout=45)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    rows = []
    for r in reader:
        z = _safe_float(r.get("z"))
        n = _safe_float(r.get("n"))
        if z is None or n is None:
            continue
        zi, ni = int(z), int(n)
        ai = zi + ni
        if ai <= 0:
            continue
        am_micro = _safe_float(r.get("atomic_mass"))
        hl = _safe_float(r.get("half_life_sec"))
        rows.append({
            "z": zi,
            "n": ni,
            "a": ai,
            "symbol": (r.get("symbol") or "").strip(),
            "n_over_z": round(ni / zi, 5) if zi > 0 else None,
            "is_even_z": 1 if zi % 2 == 0 else 0,
            "is_even_n": 1 if ni % 2 == 0 else 0,
            "binding_per_a_kev": _safe_float(r.get("binding")),
            "atomic_mass_u": round(am_micro / 1e6, 7) if am_micro is not None else None,
            "mass_excess_kev": _safe_float(r.get("massexcess")),
            "charge_radius_fm": _safe_float(r.get("radius")),
            "half_life_sec": hl if (hl is not None and hl > 0) else None,
            "sn_kev": _safe_float(r.get("sn")),
            "sp_kev": _safe_float(r.get("sp")),
            "q_beta_kev": _safe_float(r.get("qbm")),
            "q_alpha_kev": _safe_float(r.get("qa")),
        })
    out = OUT_DIR / "iaea_nuclides.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "IAEA LiveChart / AME2020 Atomic Mass & Nuclear Binding Energy Catalog",
        "fields": [
            "z", "n", "a", "symbol", "n_over_z", "is_even_z", "is_even_n",
            "binding_per_a_kev", "atomic_mass_u", "mass_excess_kev", "charge_radius_fm",
            "half_life_sec", "sn_kev", "sp_kev", "q_beta_kev", "q_alpha_kev",
        ],
    }


def fetch_superconductors() -> dict:
    """UCI / SuperCon Real Superconductor Critical Temperatures (Tc) & Elemental Descriptors (deterministic 5,316-row sample)."""
    url = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    rows = []
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("train.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for idx_r, r in enumerate(reader):
                # Deterministic 1-in-4 stride across 21,263 superconductors -> ~5,316 rows spanning all Tc regimes
                if idx_r % 4 != 0:
                    continue
                tc = _safe_float(r.get("critical_temp"))
                if tc is None:
                    continue
                rows.append({
                    "critical_temp": round(tc, 4),
                    "number_of_elements": int(float(r["number_of_elements"])),
                    "mean_atomic_mass": round(float(r["mean_atomic_mass"]), 4),
                    "wtd_mean_atomic_mass": round(float(r["wtd_mean_atomic_mass"]), 4),
                    "entropy_atomic_mass": round(float(r["entropy_atomic_mass"]), 4),
                    "mean_fie": round(float(r["mean_fie"]), 4),
                    "wtd_mean_fie": round(float(r["wtd_mean_fie"]), 4),
                    "mean_atomic_radius": round(float(r["mean_atomic_radius"]), 4),
                    "wtd_mean_atomic_radius": round(float(r["wtd_mean_atomic_radius"]), 4),
                    "mean_density": round(float(r["mean_Density"]), 4),
                    "wtd_mean_density": round(float(r["wtd_mean_Density"]), 4),
                    "mean_electron_affinity": round(float(r["mean_ElectronAffinity"]), 4),
                    "mean_fusion_heat": round(float(r["mean_FusionHeat"]), 4),
                    "mean_thermal_conductivity": round(float(r["mean_ThermalConductivity"]), 4),
                    "wtd_mean_thermal_conductivity": round(float(r["wtd_mean_ThermalConductivity"]), 4),
                    "mean_valence": round(float(r["mean_Valence"]), 4),
                    "wtd_mean_valence": round(float(r["wtd_mean_Valence"]), 4),
                    "entropy_valence": round(float(r["entropy_Valence"]), 4),
                    "std_atomic_mass": round(float(r["std_atomic_mass"]), 4),
                    "std_thermal_conductivity": round(float(r["std_ThermalConductivity"]), 4),
                })
    out = OUT_DIR / "superconductors.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "UCI / SuperCon Real Superconductors Critical Temperature (Tc) Dataset",
        "fields": [
            "critical_temp", "number_of_elements", "mean_atomic_mass", "wtd_mean_atomic_mass",
            "entropy_atomic_mass", "mean_fie", "wtd_mean_fie", "mean_atomic_radius",
            "wtd_mean_atomic_radius", "mean_density", "wtd_mean_density",
            "mean_electron_affinity", "mean_fusion_heat", "mean_thermal_conductivity",
            "wtd_mean_thermal_conductivity", "mean_valence", "wtd_mean_valence",
            "entropy_valence", "std_atomic_mass", "std_thermal_conductivity",
        ],
    }


def fetch_climate_co2_enso() -> dict:
    """Merged monthly 1958-present NOAA Mauna Loa CO2 + NASA GISTEMP Global Temp Anomaly + NOAA ENSO ONI."""
    # 1. NOAA Mauna Loa monthly CO2
    co2_resp = requests.get("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv", headers=UA, timeout=30)
    co2_resp.raise_for_status()
    co2_lines = [ln for ln in co2_resp.text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    co2_map: dict[tuple[int, int], dict] = {}
    for r in csv.DictReader(co2_lines):
        yr = _safe_float(r.get("year"))
        mo = _safe_float(r.get("month"))
        avg = _safe_float(r.get("average"))
        deseas = _safe_float(r.get("deseasonalized"))
        dec = _safe_float(r.get("decimal date"))
        if yr is None or mo is None or avg is None or avg < 0:
            continue
        co2_map[(int(yr), int(mo))] = {
            "decimal_year": round(dec, 4) if dec is not None else round(int(yr) + (int(mo) - 0.5) / 12.0, 4),
            "co2_ppm": avg,
            "co2_deseasonalized": deseas if (deseas is not None and deseas > 0) else None,
        }

    # 2. NASA GISS GISTEMP v4 monthly global land-ocean temperature anomaly
    gt_resp = requests.get("https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv", headers=UA, timeout=30)
    gt_resp.raise_for_status()
    gt_lines = [ln for ln in gt_resp.text.splitlines() if ln.strip()]
    # Skip title line "Land-Ocean: Global Means"
    hdr_idx = next(i for i, ln in enumerate(gt_lines) if ln.startswith("Year,"))
    months_col = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    temp_map: dict[tuple[int, int], float] = {}
    for r in csv.DictReader(gt_lines[hdr_idx:]):
        yr = _safe_float(r.get("Year"))
        if yr is None:
            continue
        for mi, mname in enumerate(months_col, start=1):
            val = _safe_float(r.get(mname))
            if val is not None:
                temp_map[(int(yr), mi)] = val

    # 3. NOAA CPC Oceanic Nino Index (ONI 3-month running mean centered on month)
    oni_resp = requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", headers=UA, timeout=30)
    oni_resp.raise_for_status()
    seas_to_mo = {
        "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
    }
    oni_map: dict[tuple[int, int], float] = {}
    for ln in oni_resp.text.splitlines()[1:]:
        parts = ln.split()
        if len(parts) < 4:
            continue
        mo = seas_to_mo.get(parts[0].upper())
        yr = _safe_float(parts[1])
        anom = _safe_float(parts[3])
        if mo and yr is not None and anom is not None:
            oni_map[(int(yr), mo)] = anom

    rows = []
    for (yr, mo) in sorted(co2_map.keys()):
        c = co2_map[(yr, mo)]
        prev_c = co2_map.get((yr - 1, mo))
        yoy = None
        if prev_c and c["co2_deseasonalized"] is not None and prev_c["co2_deseasonalized"] is not None:
            yoy = round(c["co2_deseasonalized"] - prev_c["co2_deseasonalized"], 4)
        rows.append({
            "year": yr,
            "month": mo,
            "decimal_year": c["decimal_year"],
            "co2_ppm": c["co2_ppm"],
            "co2_deseasonalized": c["co2_deseasonalized"],
            "co2_yoy_growth": yoy,
            "temp_anomaly_c": temp_map.get((yr, mo)),
            "oni_enso_c": oni_map.get((yr, mo)),
        })
    out = OUT_DIR / "climate_co2_enso.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NOAA GML Mauna Loa CO2 + NASA GISTEMP v4 Global Temp Anomaly + NOAA ENSO ONI (Monthly)",
        "fields": [
            "year", "month", "decimal_year", "co2_ppm", "co2_deseasonalized",
            "co2_yoy_growth", "temp_anomaly_c", "oni_enso_c",
        ],
    }


def fetch_nasa_fireballs() -> dict:
    """NASA/JPL CNEOS Real Atmospheric Fireball & Bolide Impacts."""
    url = "https://ssd-api.jpl.nasa.gov/fireball.api"
    resp = requests.get(url, headers=UA, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    fields = payload.get("fields") or []
    rows = []
    for raw in payload.get("data") or []:
        d = dict(zip(fields, raw))
        energy = _safe_float(d.get("energy"))
        impact_e = _safe_float(d.get("impact-e"))
        if energy is None or impact_e is None:
            continue
        lat = _safe_float(d.get("lat"))
        if lat is not None and str(d.get("lat-dir") or "").upper() == "S":
            lat = -lat
        lon = _safe_float(d.get("lon"))
        if lon is not None and str(d.get("lon-dir") or "").upper() == "W":
            lon = -lon
        rows.append({
            "date": d.get("date"),
            "energy_1e10j": energy,
            "impact_e_kt": impact_e,
            "alt_km": _safe_float(d.get("alt")),
            "vel_kms": _safe_float(d.get("vel")),
            "lat": lat,
            "lon": lon,
        })
    out = OUT_DIR / "nasa_fireballs.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NASA/JPL CNEOS Fireball & Bolide Atmospheric Impact Catalog",
        "fields": ["date", "energy_1e10j", "impact_e_kt", "alt_km", "vel_kms", "lat", "lon"],
    }


def fetch_nasa_neos() -> dict:
    """NASA/JPL Small-Body Database (SBDB) Diameter-Measured Near-Earth Asteroids."""
    url = (
        "https://ssd-api.jpl.nasa.gov/sbdb_query.api?"
        "fields=full_name,a,e,i,q,moid,H,diameter,albedo,rot_per&"
        "sb-class=AMO,APO,ATE,IEO&"
        "sb-cdata=%7B%22AND%22%3A%5B%22diameter%7CDF%22%5D%7D"
    )
    resp = requests.get(url, headers=UA, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    fields = payload.get("fields") or []
    rows = []
    for raw in payload.get("data") or []:
        d = dict(zip(fields, raw))
        a = _safe_float(d.get("a"))
        e = _safe_float(d.get("e"))
        diam = _safe_float(d.get("diameter"))
        if a is None or e is None or diam is None:
            continue
        rows.append({
            "full_name": str(d.get("full_name") or "").strip(),
            "a_au": a,
            "ecc": e,
            "inc_deg": _safe_float(d.get("i")),
            "q_au": _safe_float(d.get("q")),
            "moid_au": _safe_float(d.get("moid")),
            "h_mag": _safe_float(d.get("H")),
            "diameter_km": diam,
            "albedo": _safe_float(d.get("albedo")),
            "rot_per_h": _safe_float(d.get("rot_per")),
        })
    out = OUT_DIR / "nasa_neos.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NASA/JPL SBDB Near-Earth Asteroids (Measured Diameter & Physical Properties)",
        "fields": ["full_name", "a_au", "ecc", "inc_deg", "q_au", "moid_au", "h_mag", "diameter_km", "albedo", "rot_per_h"],
    }


def fetch_smbh_quasars() -> dict:
    """Shen+ 2011 SDSS DR7 Quasar Supermassive Black Hole Catalog via Harvard VizieR CfA (5,000 SMBHs)."""
    url = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
        "-source=J/ApJS/194/45/catalog"
        "&-out=SDSS,z,iMAG,logLbol,logBH,e_logBH,logEdd,gmag,imag"
        "&logBH=>5&logLbol=>40&-out.max=5000"
    )
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    lines = [ln for ln in resp.text.splitlines() if ln.strip() and not ln.startswith("#")]
    # Skip header, units, dashed separator
    hdr = [c.strip() for c in lines[0].split("\t")]
    rows = []
    for ln in lines[3:]:
        parts = ln.split("\t")
        if len(parts) < len(hdr):
            continue
        d = dict(zip(hdr, parts))
        z = _safe_float(d.get("z"))
        log_bh = _safe_float(d.get("logBH"))
        log_lbol = _safe_float(d.get("logLbol"))
        log_edd = _safe_float(d.get("logEdd"))
        if None in (z, log_bh, log_lbol, log_edd) or log_bh <= 0 or log_lbol <= 0:
            continue
        gmag = _safe_float(d.get("gmag"))
        imag = _safe_float(d.get("imag"))
        rows.append({
            "sdss": d.get("SDSS", "").strip(),
            "z": round(z, 5),
            "log_bh_msun": round(log_bh, 4),
            "log_bh_err": _safe_float(d.get("e_logBH")),
            "log_lbol": round(log_lbol, 4),
            "log_edd_ratio": round(log_edd, 4),
            "i_mag": _safe_float(d.get("iMAG")),
            "g_minus_i": round(gmag - imag, 4) if (gmag is not None and imag is not None) else None,
        })
    out = OUT_DIR / "smbh_quasars.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "Shen+ (2011) SDSS DR7 Quasar Supermassive Black Hole Catalog (VizieR J/ApJS/194/45)",
        "fields": ["sdss", "z", "log_bh_msun", "log_bh_err", "log_lbol", "log_edd_ratio", "i_mag", "g_minus_i"],
    }


def fetch_smbh_msigma() -> dict:
    """van den Bosch (2016) Dynamically-Measured Supermassive Black Holes & Host Galaxies (M_BH - sigma)."""
    url = (
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
        "-source=J/ApJ/831/134/table2"
        "&-out=Name,Dist,logBHMass,E_logBHMass,logsigma,logLk,logRe,C28,logAGN,Meth"
        "&-out.max=500"
    )
    resp = requests.get(url, headers=UA, timeout=45)
    resp.raise_for_status()
    lines = [ln for ln in resp.text.splitlines() if ln.strip() and not ln.startswith("#")]
    hdr = [c.strip() for c in lines[0].split("\t")]
    rows = []
    for ln in lines[3:]:
        parts = ln.split("\t")
        if len(parts) < len(hdr):
            continue
        d = dict(zip(hdr, parts))
        log_bh = _safe_float(d.get("logBHMass"))
        log_sig = _safe_float(d.get("logsigma"))
        if log_bh is None or log_sig is None:
            continue
        rows.append({
            "name": d.get("Name", "").strip(),
            "method": d.get("Meth", "").strip(),
            "dist_mpc": _safe_float(d.get("Dist")),
            "log_bh_msun": round(log_bh, 4),
            "log_bh_err": _safe_float(d.get("E_logBHMass")),
            "log_sigma_kms": round(log_sig, 4),
            "log_lk_lsun": _safe_float(d.get("logLk")),
            "log_re_kpc": _safe_float(d.get("logRe")),
            "c28_conc": _safe_float(d.get("C28")),
            "log_agn_lsun": _safe_float(d.get("logAGN")),
        })
    out = OUT_DIR / "smbh_msigma.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "van den Bosch (2016) Dynamically-Measured SMBH M_BH-sigma Host Galaxy Catalog (VizieR J/ApJ/831/134)",
        "fields": [
            "name", "method", "dist_mpc", "log_bh_msun", "log_bh_err",
            "log_sigma_kms", "log_lk_lsun", "log_re_kpc", "c28_conc", "log_agn_lsun",
        ],
    }


def fetch_xray_binary_bhs() -> dict:
    """BlackCAT Catalog of Galactic Stellar-Mass Black Hole X-ray Transients (Corral-Santana+ PUC)."""
    import re as _re

    url = "https://www.astro.puc.cl/BlackCAT/transients.php"
    resp = requests.get(url, headers=UA, timeout=30)
    resp.raise_for_status()
    rows = []
    trs = _re.findall(r"<tr[^>]*>(.*?)</tr>", resp.text, flags=_re.S | _re.I)

    def _first_num(cell: str):
        txt = _re.sub(r"<[^>]+>", " ", cell)
        txt = txt.replace("&nbsp;", " ").replace("×", "e").replace("x10", "e").replace("×10", "e")
        # Handle scientific notation like 1.5e-8 or plain floats
        m = _re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", txt)
        return _safe_float(m.group(0)) if m else None

    for tr in trs[1:]:
        tds = _re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=_re.S | _re.I)
        if len(tds) < 11:
            continue
        name = _re.sub(r"<[^>]+>", " ", tds[1]).strip()
        name = " ".join(name.split())
        if not name:
            continue
        gl = _first_num(tds[4])
        gb = _first_num(tds[5])
        mag_out = _first_num(tds[6])
        mag_q = _first_num(tds[7])
        dist_kpc = _first_num(tds[8])
        # Flux column may use HTML <sup> for exponents like 2.1 x 10<sup>-8</sup>
        fx_raw = _re.sub(r"\s*(?:x|×|\*)\s*10\s*<sup>\s*([-+]?\d+)\s*</sup>", r"e\1", tds[9], flags=_re.I)
        fx_peak = _first_num(fx_raw)
        porb_h = _first_num(tds[10])
        log_lx = None
        if dist_kpc is not None and dist_kpc > 0 and fx_peak is not None and fx_peak > 0:
            # L_x = 4 * pi * d^2 * F_x (1 kpc = 3.08567758e21 cm)
            d_cm = dist_kpc * 3.08567758e21
            log_lx = round(math.log10(4.0 * math.pi * d_cm * d_cm * fx_peak), 4)
        rows.append({
            "name": name,
            "gl_deg": gl,
            "gb_deg": gb,
            "mag_outburst": mag_out,
            "mag_quiescent": mag_q,
            "dist_kpc": dist_kpc,
            "fx_peak_cgs": fx_peak,
            "porb_h": porb_h,
            "log10_lx_peak": log_lx,
        })
    out = OUT_DIR / "xray_binary_bhs.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "BlackCAT Galactic Black Hole X-ray Transients Catalog (Corral-Santana+ PUC)",
        "fields": [
            "name", "gl_deg", "gb_deg", "mag_outburst", "mag_quiescent",
            "dist_kpc", "fx_peak_cgs", "porb_h", "log10_lx_peak",
        ],
    }


def _fetch_heasarc_text(adql: str, timeout: int = 45) -> list[dict]:
    """Fetch rows from NASA HEASARC Xamin TAP in fast pipe-delimited `text` format."""
    url = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
    resp = requests.get(
        url,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "text", "QUERY": adql},
        headers=UA,
        timeout=timeout,
    )
    resp.raise_for_status()
    lines = resp.text.splitlines()
    if not lines or "|" not in lines[0]:
        raise RuntimeError(f"Unexpected HEASARC response: {resp.text[:200]}")
    cols = [c.strip() for c in lines[0].split("|")]
    rows: list[dict] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s or s.startswith("Number of "):
            break
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < len(cols):
            continue
        rows.append(dict(zip(cols, parts)))
    return rows


def fetch_fermi_4fgl() -> dict:
    adql = (
        "SELECT TOP 4000 name, lii, bii, detection_significance, pivot_energy, "
        "flux_1_100_gev, energy_flux, pl_index, lp_beta, variability_index, frac_variability "
        "FROM fermilpsc WHERE energy_flux IS NOT NULL AND pl_index IS NOT NULL "
        "AND detection_significance IS NOT NULL ORDER BY detection_significance DESC"
    )
    raw = _fetch_heasarc_text(adql, timeout=60)
    rows = []
    for r in raw:
        ef = _safe_float(r.get("energy_flux"))
        pi = _safe_float(r.get("pl_index"))
        if ef is None or ef <= 0 or pi is None:
            continue
        rows.append({
            "name": r.get("name", ""),
            "lii": _safe_float(r.get("lii")),
            "bii": _safe_float(r.get("bii")),
            "abs_bii": abs(_safe_float(r.get("bii"))) if _safe_float(r.get("bii")) is not None else None,
            "detection_significance": _safe_float(r.get("detection_significance")),
            "pivot_energy": _safe_float(r.get("pivot_energy")),
            "flux_1_100_gev": _safe_float(r.get("flux_1_100_gev")),
            "energy_flux": ef,
            "log10_energy_flux": round(math.log10(ef), 5),
            "pl_index": pi,
            "lp_beta": _safe_float(r.get("lp_beta")),
            "variability_index": _safe_float(r.get("variability_index")),
            "frac_variability": _safe_float(r.get("frac_variability")),
        })
    out = OUT_DIR / "fermi_4fgl.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NASA HEASARC Fermi-LAT 4FGL Gamma-Ray Point Source Catalog (fermilpsc)",
        "fields": [
            "name", "lii", "bii", "abs_bii", "detection_significance", "pivot_energy",
            "flux_1_100_gev", "energy_flux", "log10_energy_flux", "pl_index",
            "lp_beta", "variability_index", "frac_variability",
        ],
    }


def fetch_atnf_pulsars() -> dict:
    adql = (
        "SELECT TOP 3500 name, lii, bii, period, period_dot, dm, flux_400_mhz, flux_1400_mhz "
        "FROM atnfpulsar WHERE period IS NOT NULL AND dm IS NOT NULL"
    )
    raw = _fetch_heasarc_text(adql, timeout=60)
    rows = []
    for r in raw:
        p = _safe_float(r.get("period"))
        pdot = _safe_float(r.get("period_dot"))
        dm = _safe_float(r.get("dm"))
        s400 = _safe_float(r.get("flux_400_mhz"))
        s1400 = _safe_float(r.get("flux_1400_mhz"))
        bii = _safe_float(r.get("bii"))
        if p is None or p <= 0 or dm is None:
            continue
        log10_bsurf = None
        log10_edot = None
        if pdot is not None and pdot > 0:
            # Canonical dipole surface B-field (Gauss) & spin-down power Edot (erg/s)
            bsurf = 3.2e19 * math.sqrt(p * pdot)
            edot = 3.95e46 * pdot / (p ** 3)
            if bsurf > 0 and math.isfinite(bsurf):
                log10_bsurf = round(math.log10(bsurf), 5)
            if edot > 0 and math.isfinite(edot):
                log10_edot = round(math.log10(edot), 5)
        sp_idx = None
        if s400 is not None and s400 > 0 and s1400 is not None and s1400 > 0:
            sp_idx = round(math.log10(s1400 / s400) / math.log10(1400.0 / 400.0), 4)
        rows.append({
            "name": r.get("name", ""),
            "lii": _safe_float(r.get("lii")),
            "bii": bii,
            "abs_bii": abs(bii) if bii is not None else None,
            "period": p,
            "log10_period": round(math.log10(p), 5),
            "period_dot": pdot,
            "dm": dm,
            "flux_400_mhz": s400,
            "flux_1400_mhz": s1400,
            "radio_sp_idx": sp_idx,
            "log10_b_surf": log10_bsurf,
            "log10_edot": log10_edot,
            "is_msp": 1 if p < 0.03 else 0,
        })
    out = OUT_DIR / "atnf_pulsars.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "ATNF Radio Pulsar Catalog via NASA HEASARC (atnfpulsar)",
        "fields": [
            "name", "lii", "bii", "abs_bii", "period", "log10_period", "period_dot",
            "dm", "flux_400_mhz", "flux_1400_mhz", "radio_sp_idx",
            "log10_b_surf", "log10_edot", "is_msp",
        ],
    }


def fetch_fermi_grbs() -> dict:
    adql = (
        "SELECT TOP 3500 name, lii, bii, t50, t90, fluence, flux_64, flux_1024, "
        "pflx_comp_epeak, pflx_band_epeak, pflx_band_alpha "
        "FROM fermigbrst WHERE t90 IS NOT NULL AND fluence IS NOT NULL"
    )
    raw = _fetch_heasarc_text(adql, timeout=60)
    rows = []
    for r in raw:
        t90 = _safe_float(r.get("t90"))
        fl = _safe_float(r.get("fluence"))
        if t90 is None or t90 <= 0 or fl is None or fl <= 0:
            continue
        epeak = _safe_float(r.get("pflx_comp_epeak")) or _safe_float(r.get("pflx_band_epeak"))
        if epeak is not None and (epeak <= 0 or epeak > 50000):
            epeak = None
        rows.append({
            "name": r.get("name", ""),
            "lii": _safe_float(r.get("lii")),
            "bii": _safe_float(r.get("bii")),
            "t50": _safe_float(r.get("t50")),
            "t90": t90,
            "log10_t90": round(math.log10(t90), 5),
            "fluence": fl,
            "log10_fluence": round(math.log10(fl), 5),
            "flux_64": _safe_float(r.get("flux_64")),
            "flux_1024": _safe_float(r.get("flux_1024")),
            "epeak_kev": epeak,
            "log10_epeak": round(math.log10(epeak), 5) if epeak and epeak > 0 else None,
            "band_alpha": _safe_float(r.get("pflx_band_alpha")),
            "is_short_grb": 1 if t90 < 2.0 else 0,
        })
    out = OUT_DIR / "fermi_grbs.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "NASA HEASARC Fermi-GBM Gamma-Ray Burst Catalog (fermigbrst)",
        "fields": [
            "name", "lii", "bii", "t50", "t90", "log10_t90", "fluence", "log10_fluence",
            "flux_64", "flux_1024", "epeak_kev", "log10_epeak", "band_alpha", "is_short_grb",
        ],
    }


def fetch_sdss_galaxies() -> dict:
    sql = (
        "SELECT TOP 3000 s.specObjID, s.z, g.petroMag_u, g.petroMag_g, g.petroMag_r, g.petroMag_i, "
        "g.petroR50_r, g.petroR90_r, s.velDisp "
        "FROM SpecObj AS s JOIN PhotoObj AS g ON s.bestObjID = g.objID "
        "WHERE s.class = 'GALAXY' AND s.zWarning = 0 AND s.z BETWEEN 0.02 AND 0.25 "
        "AND s.velDisp BETWEEN 35 AND 450 AND g.petroR50_r > 0.5 AND g.petroR90_r > 0.5 "
        "AND g.petroMag_u BETWEEN 12 AND 23 AND g.petroMag_r BETWEEN 12 AND 20"
    )
    resp = requests.get(
        "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
        params={"cmd": sql, "format": "json"},
        headers=UA,
        timeout=60,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw = payload[0].get("Rows", []) if isinstance(payload, list) and payload else []
    rows = []
    for r in raw:
        z = _safe_float(r.get("z"))
        mu = _safe_float(r.get("petroMag_u"))
        mg = _safe_float(r.get("petroMag_g"))
        mr = _safe_float(r.get("petroMag_r"))
        mi = _safe_float(r.get("petroMag_i"))
        r50 = _safe_float(r.get("petroR50_r"))
        r90 = _safe_float(r.get("petroR90_r"))
        vd = _safe_float(r.get("velDisp"))
        if None in (z, mu, mg, mr, mi, r50, r90, vd) or r50 <= 0:
            continue
        conc = r90 / r50
        if not (1.0 <= conc <= 6.0):
            continue
        # Approximate flat-LCDM luminosity distance modulus for absolute r-band magnitude
        d_mpc = (299792.458 / 70.0) * z * (1.0 + 0.225 * z)
        abs_mr = mr - (5.0 * math.log10(max(d_mpc, 1e-3)) + 25.0)
        rows.append({
            "spec_id": str(r.get("specObjID", "")),
            "z": round(z, 6),
            "mag_r": round(mr, 4),
            "abs_mag_r": round(abs_mr, 4),
            "u_r_color": round(mu - mr, 4),
            "g_r_color": round(mg - mr, 4),
            "r_i_color": round(mr - mi, 4),
            "petro_r50_r": round(r50, 4),
            "petro_r90_r": round(r90, 4),
            "concentration": round(conc, 4),
            "vel_disp": round(vd, 3),
            "log10_vel_disp": round(math.log10(vd), 5),
        })
    out = OUT_DIR / "sdss_galaxies.json"
    out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    return {
        "file": str(out),
        "count": len(rows),
        "source": "SDSS DR17 SkyServer Spectroscopic Galaxy Catalog (SpecObj + PhotoObj)",
        "fields": [
            "spec_id", "z", "mag_r", "abs_mag_r", "u_r_color", "g_r_color",
            "r_i_color", "petro_r50_r", "petro_r90_r", "concentration",
            "vel_disp", "log10_vel_disp",
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetchers = [
        ("exoplanets", fetch_exoplanets),
        ("pantheon_sne", fetch_pantheon_sne),
        ("gaia_stars", fetch_gaia_stars),
        ("chime_frb", fetch_chime_frb),
        ("chem_elements", fetch_pubchem_elements),
        ("noaa_solar", fetch_noaa_solar),
        ("cern_dimuon", fetch_cern_dimuon),
        ("iaea_nuclides", fetch_iaea_nuclides),
        ("superconductors", fetch_superconductors),
        ("climate_co2_enso", fetch_climate_co2_enso),
        ("nasa_fireballs", fetch_nasa_fireballs),
        ("nasa_neos", fetch_nasa_neos),
        ("smbh_quasars", fetch_smbh_quasars),
        ("smbh_msigma", fetch_smbh_msigma),
        ("xray_binary_bhs", fetch_xray_binary_bhs),
        ("fermi_4fgl", fetch_fermi_4fgl),
        ("atnf_pulsars", fetch_atnf_pulsars),
        ("fermi_grbs", fetch_fermi_grbs),
        ("sdss_galaxies", fetch_sdss_galaxies),
    ]
    if os.getenv("SCIENCE_ENABLE_EARTHQUAKES", "1") == "1":
        fetchers.append(("earthquakes", fetch_usgs_earthquakes))

    existing_cats = {}
    if MANIFEST_PATH.exists():
        try:
            existing_cats = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("catalogs", {})
        except Exception:
            existing_cats = {}

    catalogs = dict(existing_cats)
    total_rows = 0
    for name, fn in fetchers:
        try:
            catalogs[name] = fn()
            cnt = catalogs[name]["count"]
            total_rows += cnt
            print(f"[OK] {name:18s}: {cnt:6d} rows  ({catalogs[name]['source']})")
        except Exception as exc:
            print(f"[WARN] {name}: {exc}")
    MANIFEST_PATH.write_text(json.dumps({"catalogs": catalogs}, indent=2), encoding="utf-8")
    print(f"\nManifest written: {MANIFEST_PATH} ({len(catalogs)} catalogs, {total_rows:,} rows fetched)")


if __name__ == "__main__":
    main()
