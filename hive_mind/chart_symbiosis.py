"""Astronomical ecliptic-longitude calculator and circular angular correlation (synastry geometry)."""

from __future__ import annotations

import math
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

CHARTS_DB = Path(__file__).resolve().parent / "memory" / "shaman_journal.db"

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

ASPECTS = [
    ("Conjunction", 0.0, 7.0, "1st harmonic (unity)"),
    ("Sextile", 60.0, 5.0, "6th harmonic (hexagon)"),
    ("Square", 90.0, 6.0, "4th harmonic (tension/cross)"),
    ("Trine", 120.0, 6.0, "3rd harmonic (triangle)"),
    ("Opposition", 180.0, 7.0, "2nd harmonic (polarity)"),
]


def _julian_day(dt_utc: datetime) -> float:
    y, m = dt_utc.year, dt_utc.month
    d = dt_utc.day + (dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + (a // 4)
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def _norm_deg(deg: float) -> float:
    return deg % 360.0


def _fmt_sign(lon: float) -> str:
    lon = _norm_deg(lon)
    idx = int(lon // 30) % 12
    deg_in_sign = lon % 30.0
    return f"{deg_in_sign:.1f}° {SIGNS[idx]}"


def compute_ecliptic_longitudes(dt_str: str, tz_offset_hours: float = -8.0) -> Dict[str, Any]:
    """Compute approximate geocentric ecliptic longitudes (Meeus low-precision) for Sun, Moon, and classical planets."""
    dt_local = datetime.fromisoformat(dt_str.strip().replace(" ", "T"))
    dt_utc = (dt_local - timedelta(hours=tz_offset_hours)).replace(tzinfo=timezone.utc)
    jd = _julian_day(dt_utc)
    d = jd - 2451545.0  # days since J2000.0
    T = d / 36525.0

    # Sun (geocentric)
    M_sun = math.radians(_norm_deg(357.5291 + 0.98560028 * d))
    L0_sun = _norm_deg(280.4665 + 0.98564736 * d)
    sun_lon = _norm_deg(L0_sun + 1.9148 * math.sin(M_sun) + 0.0200 * math.sin(2 * M_sun))

    # Moon (geocentric)
    L_moon = _norm_deg(218.3165 + 13.17639648 * d)
    M_moon = math.radians(_norm_deg(134.9634 + 13.06499295 * d))
    F_moon = math.radians(_norm_deg(93.2721 + 13.22935024 * d))
    D_moon = math.radians(_norm_deg(297.8502 + 12.19074912 * d))
    moon_lon = _norm_deg(
        L_moon
        + 6.2886 * math.sin(M_moon)
        + 1.2740 * math.sin(2 * D_moon - M_moon)
        + 0.6583 * math.sin(2 * D_moon)
        - 0.1856 * math.sin(M_sun)
        - 0.1143 * math.sin(2 * F_moon)
    )

    # Heliocentric -> geocentric helper for Mercury, Venus, Mars, Jupiter, Saturn
    # Earth heliocentric coords
    earth_L = math.radians(_norm_deg(100.46435 + 0.98560910 * d))
    earth_r = 1.00014 - 0.01671 * math.cos(M_sun)
    ex = earth_r * math.cos(earth_L)
    ey = earth_r * math.sin(earth_L)

    planet_params = {
        "Mercury": (252.2509, 4.09233445, 0.387098, 0.205630, 77.4561),
        "Venus":   (181.9798, 1.60213034, 0.723332, 0.006773, 131.5637),
        "Mars":    (355.4330, 0.52402068, 1.523679, 0.093405, 336.0602),
        "Jupiter": (34.3515,  0.08308529, 5.202603, 0.048498, 14.3312),
        "Saturn":  (50.0774,  0.03344414, 9.554909, 0.055546, 93.0572),
        "Uranus":  (314.0550, 0.01176904, 19.21845, 0.046381, 173.0052),
        "Neptune": (304.3487, 0.00598103, 30.11039, 0.009456, 48.1203),
        "Pluto":   (238.9581, 0.00397557, 39.48169, 0.248808, 224.0668),
    }

    bodies: Dict[str, float] = {"Sun": sun_lon, "Moon": moon_lon}
    for name, (L0, n_rate, a, e, w_bar) in planet_params.items():
        L = _norm_deg(L0 + n_rate * d)
        M = math.radians(_norm_deg(L - w_bar))
        # Equation of center (2 terms)
        v = M + 2 * e * math.sin(M) + 1.25 * (e ** 2) * math.sin(2 * M)
        r = a * (1 - e ** 2) / (1 + e * math.cos(v))
        helio_lon = math.radians(w_bar) + v
        gx = r * math.cos(helio_lon) - ex
        gy = r * math.sin(helio_lon) - ey
        bodies[name] = _norm_deg(math.degrees(math.atan2(gy, gx)))

    return {
        "datetime_local": dt_str,
        "tz_offset_hours": tz_offset_hours,
        "julian_day": round(jd, 4),
        "bodies": {
            k: {"longitude_deg": round(v, 2), "zodiac": _fmt_sign(v)}
            for k, v in bodies.items()
        },
        "_raw": bodies,
    }


def _angular_diff(a: float, b: float) -> float:
    d = abs(_norm_deg(a) - _norm_deg(b))
    return 360.0 - d if d > 180.0 else d


def _circular_midpoint(a: float, b: float) -> float:
    x = math.cos(math.radians(a)) + math.cos(math.radians(b))
    y = math.sin(math.radians(a)) + math.sin(math.radians(b))
    return _norm_deg(math.degrees(math.atan2(y, x)))


def compare_charts(
    dt_a: str,
    dt_b: str,
    tz_a: float = -8.0,
    tz_b: float = -8.0,
) -> Dict[str, Any]:
    """Compare two charts via circular geometry, angular aspects, and harmonic alignment."""
    chart_a = compute_ecliptic_longitudes(dt_a, tz_a)
    chart_b = compute_ecliptic_longitudes(dt_b, tz_b)
    raw_a = chart_a.pop("_raw")
    raw_b = chart_b.pop("_raw")

    aspects_found: List[Dict[str, Any]] = []
    harmonic_sum = 0.0
    total_pairs = 0

    for b1, lon1 in raw_a.items():
        for b2, lon2 in raw_b.items():
            total_pairs += 1
            diff = _angular_diff(lon1, lon2)
            # Cosine harmonic resonance across k=1,2,3,4,6
            harm = sum(math.cos(math.radians(k * diff)) for k in (1, 2, 3, 4, 6)) / 5.0
            harmonic_sum += harm
            for asp_name, target, orb, desc in ASPECTS:
                delta = abs(diff - target)
                if delta <= orb:
                    aspects_found.append({
                        "body_a": b1,
                        "body_b": b2,
                        "aspect": asp_name,
                        "angle_deg": round(diff, 2),
                        "orb_deg": round(delta, 2),
                        "harmonic": desc,
                    })
                    break

    aspects_found.sort(key=lambda x: x["orb_deg"])
    midpoints = {
        body: {
            "longitude_deg": round(_circular_midpoint(raw_a[body], raw_b[body]), 2),
            "zodiac": _fmt_sign(_circular_midpoint(raw_a[body], raw_b[body])),
        }
        for body in raw_a
    }

    # Normalize harmonic correlation to a 0-100 angular alignment index
    avg_harm = harmonic_sum / max(1, total_pairs)
    alignment_index = round(max(0.0, min(100.0, (avg_harm + 0.35) * 100.0)), 1)

    notes: List[str] = []
    if aspects_found:
        top = aspects_found[0]
        notes.append(
            f"Tightest geometric alignment: {top['body_a']} ↔ {top['body_b']} ({top['aspect']}, {top['orb_deg']}° orb)."
        )
    n_trine = sum(1 for a in aspects_found if a["aspect"] == "Trine")
    n_sext = sum(1 for a in aspects_found if a["aspect"] == "Sextile")
    n_opp = sum(1 for a in aspects_found if a["aspect"] == "Opposition")
    n_sq = sum(1 for a in aspects_found if a["aspect"] == "Square")
    n_conj = sum(1 for a in aspects_found if a["aspect"] == "Conjunction")
    if n_trine >= 3 and (n_sext >= 2 or n_opp >= 1):
        notes.append(
            f"Hexagram / 6-fold symmetry: {n_trine} trines, {n_sext} sextiles, and {n_opp} oppositions form overlapping triangles."
        )
    elif n_conj >= 3:
        notes.append(f"Strong clustering: {n_conj} conjunctions (0° overlap) between the two charts.")
    if n_sq >= 3:
        notes.append(f"Dynamic 90° tension: {n_sq} square aspects (4th-harmonic cross geometry).")

    pair_meanings = {
        frozenset(("Sun", "Moon")): "Sun–Moon: classic polarity of conscious identity & emotional rhythm.",
        frozenset(("Sun", "Venus")): "Sun–Venus: warmth, shared aesthetics, and creative harmony.",
        frozenset(("Venus", "Mars")): "Venus–Mars: traditional archetype of attraction & creative drive.",
        frozenset(("Mercury", "Mercury")): "Mercury–Mercury: how the two communication styles align.",
        frozenset(("Moon", "Moon")): "Moon–Moon: shared mood, intuition, and emotional pacing.",
        frozenset(("Sun", "Jupiter")): "Sun–Jupiter: mutual optimism, curiosity, and big-picture growth.",
        frozenset(("Moon", "Saturn")): "Moon–Saturn: grounding/seriousness vs. emotional restraint.",
    }
    seen_pairs = set()
    for a in aspects_found:
        key = frozenset((a["body_a"], a["body_b"]))
        if key in pair_meanings and key not in seen_pairs:
            seen_pairs.add(key)
            notes.append(f"{pair_meanings[key]} ({a['aspect']}, {a['orb_deg']}° orb)")
        if len(notes) >= 7:
            break

    return {
        "chart_a": chart_a,
        "chart_b": chart_b,
        "alignment_index": alignment_index,
        "aspect_count": len(aspects_found),
        "aspects": aspects_found,
        "composite_midpoints": midpoints,
        "notes": notes,
    }


def _init_charts_db() -> None:
    CHARTS_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(CHARTS_DB) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_charts (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                dt_local TEXT NOT NULL,
                tz_offset REAL DEFAULT -8.0,
                created_at TEXT NOT NULL
            )
            """
        )
        cnt = conn.execute("SELECT COUNT(*) FROM saved_charts").fetchone()[0]
        if cnt == 0:
            conn.execute(
                "INSERT INTO saved_charts (id, name, dt_local, tz_offset, created_at) VALUES (?, ?, ?, ?, ?)",
                ("mychart1", "My Chart (Nov 9, 1987)", "1987-11-09T17:04", -8.0, datetime.now(timezone.utc).isoformat()),
            )
        conn.commit()


def inspect_single_chart(dt_local: str, tz_offset: float = -8.0) -> Dict[str, Any]:
    """Compute planetary longitudes, internal aspects, and element balance for one chart."""
    chart = compute_ecliptic_longitudes(dt_local, tz_offset)
    raw = chart.pop("_raw")
    names = list(raw.keys())
    internal_aspects: List[Dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            b1, b2 = names[i], names[j]
            diff = _angular_diff(raw[b1], raw[b2])
            for asp_name, target, orb, desc in ASPECTS:
                delta = abs(diff - target)
                if delta <= orb:
                    internal_aspects.append({
                        "body_a": b1,
                        "body_b": b2,
                        "aspect": asp_name,
                        "angle_deg": round(diff, 2),
                        "orb_deg": round(delta, 2),
                        "harmonic": desc,
                    })
                    break
    internal_aspects.sort(key=lambda x: x["orb_deg"])

    elem_map = ["Fire", "Earth", "Air", "Water"]
    elements = {"Fire": 0, "Earth": 0, "Air": 0, "Water": 0}
    for lon in raw.values():
        sign_idx = int(_norm_deg(lon) // 30) % 12
        elements[elem_map[sign_idx % 4]] += 1

    return {
        "chart": chart,
        "elements": elements,
        "aspect_count": len(internal_aspects),
        "aspects": internal_aspects,
    }


def list_saved_charts() -> List[Dict[str, Any]]:
    _init_charts_db()
    with sqlite3.connect(CHARTS_DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM saved_charts ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def save_chart(name: str, dt_local: str, tz_offset: float = -8.0) -> Dict[str, Any]:
    _init_charts_db()
    cid = str(uuid.uuid4())[:8]
    created_at = datetime.now(timezone.utc).isoformat()
    clean_name = (name or "").strip() or dt_local
    with sqlite3.connect(CHARTS_DB) as conn:
        conn.execute(
            "INSERT INTO saved_charts (id, name, dt_local, tz_offset, created_at) VALUES (?, ?, ?, ?, ?)",
            (cid, clean_name, dt_local.strip(), float(tz_offset), created_at),
        )
        conn.commit()
    return {"id": cid, "name": clean_name, "dt_local": dt_local.strip(), "tz_offset": float(tz_offset), "created_at": created_at}


def delete_saved_chart(chart_id: str) -> bool:
    _init_charts_db()
    with sqlite3.connect(CHARTS_DB) as conn:
        cur = conn.execute("DELETE FROM saved_charts WHERE id = ?", (chart_id,))
        conn.commit()
        return cur.rowcount > 0

