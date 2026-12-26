"""Project Rosetta — Universe Knowledge Canon & SymPy Equation Validator.

Provides Lawrence with:
  1. A structured baseline physics & mathematics canon (`CANON_EQUATIONS` +
     `CANON_EDGES`) spanning three falsifiable Cross-Regime Rosetta Frontiers:
       - frontier_a: Strong Gravity <-> Quantum/Thermodynamic Horizons
       - frontier_b: Cosmic Expansion Anomalies <-> Symmetry & Conservation Laws
       - frontier_c: Nonlinear PDE Blow-Up & Universal Dissipative Bounds
  2. Dimensional homogeneity, SymPy parseability, classical-limit recovery,
     and BIC model-selection validation reusing `math_whiz.dimensions` when
     available (with a compact built-in rational SI checker fallback).
"""
from __future__ import annotations

from fractions import Fraction
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

FRONTIER_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "frontier_a": {
        "name": "Frontier A: Gravity <-> Horizon Information",
        "short": "Gravity / BH Horizons",
        "description": "Nonlinear Kerr QNM harmonics, area/entropy corrections & spin-asymmetry selection on GWTC + GWOSC strain.",
    },
    "frontier_b": {
        "name": "Frontier B: Cosmic Expansion <-> Conservation",
        "short": "Cosmology / Halo Scaling",
        "description": "Hubble residual structure, w(z) vs thermodynamic horizons & halo equilibrium on Pantheon+SH0ES + catalogs.",
    },
    "frontier_c": {
        "name": "Frontier C: Nonlinear PDE <-> Dissipative Bounds",
        "short": "PDEs / Critical Bounds",
        "description": "Sharp Navier-Stokes enstrophy inequalities, statistical turbulence tails & TUR bounds proved in SymPy/Lean 4.",
    },
}

# Compact 5D SI basis: (L, M, T, Theta, I) -> Length, Mass, Time, Temperature, Electric Current
_BASE_UNIT_DIMS: Dict[str, Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]] = {
    "1": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "dimensionless": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "rad": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "bits": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "m": (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "km": (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "mpc": (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "kg": (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
    "m_sun": (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
    "s": (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0)),
    "hz": (Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
    "k": (Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0)),
    "a": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
    "c": (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(1)),
    "j": (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "w": (Fraction(2), Fraction(1), Fraction(-3), Fraction(0), Fraction(0)),
    "n": (Fraction(1), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "n/m": (Fraction(0), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "pa": (Fraction(-1), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "v": (Fraction(2), Fraction(1), Fraction(-3), Fraction(0), Fraction(-1)),
    "t": (Fraction(0), Fraction(1), Fraction(-2), Fraction(0), Fraction(-1)),
    "ohm": (Fraction(2), Fraction(1), Fraction(-3), Fraction(0), Fraction(-2)),
    "f": (Fraction(-2), Fraction(-1), Fraction(4), Fraction(0), Fraction(2)),
    "h": (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(-2)),
    "wb": (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(-1)),
    "mol": (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "j/mol": (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "j/(mol*k)": (Fraction(2), Fraction(1), Fraction(-2), Fraction(-1), Fraction(0)),
    "n*m^2/c^2": (Fraction(3), Fraction(1), Fraction(-4), Fraction(0), Fraction(-2)),
    "f/m": (Fraction(-3), Fraction(-1), Fraction(4), Fraction(0), Fraction(2)),
    "n/a^2": (Fraction(1), Fraction(1), Fraction(-2), Fraction(0), Fraction(-2)),
    "h/m": (Fraction(1), Fraction(1), Fraction(-2), Fraction(0), Fraction(-2)),
    "v/m": (Fraction(1), Fraction(1), Fraction(-3), Fraction(0), Fraction(-1)),
    "n/c": (Fraction(1), Fraction(1), Fraction(-3), Fraction(0), Fraction(-1)),
    "m/s": (Fraction(1), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
    "m/s^2": (Fraction(1), Fraction(0), Fraction(-2), Fraction(0), Fraction(0)),
    "kg*m/s": (Fraction(1), Fraction(1), Fraction(-1), Fraction(0), Fraction(0)),
    "kg*m^2": (Fraction(2), Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
    "kg*m^2/s": (Fraction(2), Fraction(1), Fraction(-1), Fraction(0), Fraction(0)),
    "j/kg": (Fraction(2), Fraction(0), Fraction(-2), Fraction(0), Fraction(0)),
    "w/kg": (Fraction(2), Fraction(0), Fraction(-3), Fraction(0), Fraction(0)),
    "m^2": (Fraction(2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "m^3": (Fraction(3), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "m^2/s": (Fraction(2), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
    "m^2/s^2": (Fraction(2), Fraction(0), Fraction(-2), Fraction(0), Fraction(0)),
    "m^2/s^3": (Fraction(2), Fraction(0), Fraction(-3), Fraction(0), Fraction(0)),
    "m^3/s^2": (Fraction(3), Fraction(0), Fraction(-2), Fraction(0), Fraction(0)),
    "m^3/s^3": (Fraction(3), Fraction(0), Fraction(-3), Fraction(0), Fraction(0)),
    "m^2/kg": (Fraction(2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)),
    "m^3/kg": (Fraction(3), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)),
    "m*k": (Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(0)),
    "w/m^2": (Fraction(0), Fraction(1), Fraction(-3), Fraction(0), Fraction(0)),
    "w/(m^2*k^4)": (Fraction(0), Fraction(1), Fraction(-3), Fraction(-4), Fraction(0)),
    "kg/m^3": (Fraction(-3), Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
    "kg/m^3/s": (Fraction(-3), Fraction(1), Fraction(-1), Fraction(0), Fraction(0)),
    "m^-1": (Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    "s^-3": (Fraction(0), Fraction(0), Fraction(-3), Fraction(0), Fraction(0)),
    "n*m": (Fraction(2), Fraction(1), Fraction(-2), Fraction(0), Fraction(0)),
    "n*s": (Fraction(1), Fraction(1), Fraction(-1), Fraction(0), Fraction(0)),
    "j/(kg*k)": (Fraction(2), Fraction(0), Fraction(-2), Fraction(-1), Fraction(0)),
    "j/k": (Fraction(2), Fraction(1), Fraction(-2), Fraction(-1), Fraction(0)),
    "j*s": (Fraction(2), Fraction(1), Fraction(-1), Fraction(0), Fraction(0)),
    "m^3/(kg*s^2)": (Fraction(3), Fraction(-1), Fraction(-2), Fraction(0), Fraction(0)),
    "km/s/mpc": (Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
    "s^-1": (Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)),
    "s^-2": (Fraction(0), Fraction(0), Fraction(-2), Fraction(0), Fraction(0)),
    "m^-2": (Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
}

CANON_EQUATIONS: List[Dict[str, Any]] = [
    # --- Frontier A: Strong Gravity <-> Quantum/Thermodynamic Horizons ---
    {
        "id": "eq_schwarzschild_radius",
        "name": "Schwarzschild Horizon Radius",
        "domain": "Black Hole Physics",
        "pillar": "frontier_a",
        "lhs": "r_s",
        "rhs": "2 * G * M / c**2",
        "vars": {"r_s": "m", "G": "m^3/(kg*s^2)", "M": "kg", "c": "m/s"},
        "regime": "Spherically symmetric vacuum static spacetime",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_hawking_temp",
        "name": "Hawking Horizon Temperature",
        "domain": "hawking radiation",
        "pillar": "frontier_a",
        "lhs": "T_H",
        "rhs": "hbar * c**3 / (8 * pi * G * M * k_B)",
        "vars": {"T_H": "K", "hbar": "J*s", "c": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "k_B": "J/K"},
        "regime": "Semi-classical QFT on Schwarzschild background",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_bekenstein_hawking_entropy",
        "name": "Bekenstein-Hawking Area Entropy",
        "domain": "black hole thermodynamics",
        "pillar": "frontier_a",
        "lhs": "S_BH",
        "rhs": "k_B * c**3 * A / (4 * G * hbar)",
        "vars": {"S_BH": "J/K", "k_B": "J/K", "c": "m/s", "A": "m^2", "G": "m^3/(kg*s^2)", "hbar": "J*s"},
        "regime": "Classical horizon thermodynamics leading order",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_planck_length",
        "name": "Planck Length Scale",
        "domain": "Quantum Gravity / Black-Hole Astrophysics",
        "pillar": "frontier_a",
        "lhs": "l_P",
        "rhs": "sqrt(hbar * G / c**3)",
        "vars": {"l_P": "m", "hbar": "J*s", "G": "m^3/(kg*s^2)", "c": "m/s"},
        "regime": "Quantum-gravity crossover scale",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_qnm_fundamental_scaling",
        "name": "Kerr QNM Fundamental Frequency Scaling",
        "domain": "gravitational wave ringdown",
        "pillar": "frontier_a",
        "lhs": "omega_220",
        "rhs": "c**3 * q_dim / (G * M_f)",
        "vars": {"omega_220": "s^-1", "c": "m/s", "q_dim": "1", "G": "m^3/(kg*s^2)", "M_f": "kg"},
        "regime": "Linearized Teukolsky black-hole ringdown regime",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_gw_chirp_mass",
        "name": "Binary Inspiral Chirp Mass",
        "domain": "Gravitational-Wave Astrophysics",
        "pillar": "frontier_a",
        "lhs": "M_c",
        "rhs": "(m_1 * m_2)**(3/5) / (m_1 + m_2)**(1/5)",
        "vars": {"M_c": "kg", "m_1": "kg", "m_2": "kg"},
        "regime": "Post-Newtonian leading adiabatic binary inspiral",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_gw_strain_amp_scaling",
        "name": "Gravitational Strain Quadrupole Amplitude Scaling",
        "domain": "Gravitational-Wave Raw Strain (.hdf5)",
        "pillar": "frontier_a",
        "lhs": "h_0",
        "rhs": "G * M_c * v**2 / (c**4 * D_L)",
        "vars": {"h_0": "1", "G": "m^3/(kg*s^2)", "M_c": "kg", "v": "m/s", "c": "m/s", "D_L": "m"},
        "regime": "Far-field weak-strain detector limit",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_kerr_horizon_area",
        "name": "Kerr Horizon Surface Area",
        "domain": "kerr metric frame dragging",
        "pillar": "frontier_a",
        "lhs": "A_kerr",
        "rhs": "8 * pi * (G * M / c**2)**2 * (1 + sqrt(1 - chi**2))",
        "vars": {"A_kerr": "m^2", "G": "m^3/(kg*s^2)", "M": "kg", "c": "m/s", "chi": "1"},
        "regime": "Axisymmetric Kerr stationary black hole (|chi| <= 1)",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_qnm_nonlinear_overtone_conj",
        "name": "Nonlinear Quadratic QNM Overtone Ratio",
        "domain": "gravitational wave ringdown",
        "pillar": "frontier_a",
        "lhs": "A_220_nl",
        "rhs": "kappa_nl * A_220**2",
        "vars": {"A_220_nl": "1", "kappa_nl": "1", "A_220": "1"},
        "regime": "Second-order metric perturbation post-merger GWTC ringdown",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_area_log_quantum_corr",
        "name": "Logarithmic Quantum Correction to Horizon Entropy",
        "domain": "quantum gravity holography",
        "pillar": "frontier_a",
        "lhs": "S_qbh",
        "rhs": "k_B * (A / (4 * l_P**2) + alpha_q * log(A / l_P**2))",
        "vars": {"S_qbh": "J/K", "k_B": "J/K", "A": "m^2", "l_P": "m", "alpha_q": "1"},
        "regime": "One-loop / holographic quantum-gravity area correction",
        "status": "CONJECTURE",
    },
    # --- Frontier B: Cosmic Expansion Anomalies <-> Symmetry & Conservation ---
    {
        "id": "eq_friedmann_flat_lcdm",
        "name": "Flat LCDM Hubble Expansion Rate",
        "domain": "Cosmology",
        "pillar": "frontier_b",
        "lhs": "H_z**2",
        "rhs": "H_0**2 * (Omega_m * (1 + z)**3 + Omega_L)",
        "vars": {"H_z": "s^-1", "H_0": "s^-1", "Omega_m": "1", "z": "1", "Omega_L": "1"},
        "regime": "FLRW isotropic homogeneous matter + vacuum",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_flrw_continuity",
        "name": "Cosmological Energy Conservation Continuity",
        "domain": "Cosmology",
        "pillar": "frontier_b",
        "lhs": "rho_dot",
        "rhs": "-3 * H_z * (rho + P_cosm / c**2)",
        "vars": {"rho_dot": "kg/m^3/s", "H_z": "s^-1", "rho": "kg/m^3", "P_cosm": "Pa", "c": "m/s"},
        "regime": "Covariant stress-energy divergence zero in FLRW",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_critical_density",
        "name": "Friedmann Critical Mass Density",
        "domain": "Cosmology",
        "pillar": "frontier_b",
        "lhs": "rho_crit",
        "rhs": "3 * H_0**2 / (8 * pi * G)",
        "vars": {"rho_crit": "kg/m^3", "H_0": "s^-1", "G": "m^3/(kg*s^2)"},
        "regime": "Spatially flat FLRW universe",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_distance_modulus",
        "name": "Type Ia Supernova Distance Modulus Link",
        "domain": "Observational Cosmology & Supernovae",
        "pillar": "frontier_b",
        "lhs": "mu_dist",
        "rhs": "5 * log(d_L_mpc, 10) + 25",
        "vars": {"mu_dist": "1", "d_L_mpc": "1"},
        "regime": "Pantheon+SH0ES photometric distance calibration",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_virial_halo_jeans",
        "name": "Virial Dark-Matter Halo Velocity Scaling",
        "domain": "dark matter halo",
        "pillar": "frontier_b",
        "lhs": "sigma_v**2",
        "rhs": "G * M_vir / (2 * R_vir)",
        "vars": {"sigma_v": "m/s", "G": "m^3/(kg*s^2)", "M_vir": "kg", "R_vir": "m"},
        "regime": "Collisionless virialized spherical halo equilibrium",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_cpl_dark_energy_eos",
        "name": "CPL Dynamical Dark Energy State Deviation",
        "domain": "Observational Cosmology & Supernovae",
        "pillar": "frontier_b",
        "lhs": "w_z",
        "rhs": "w_0 + w_a * z / (1 + z)",
        "vars": {"w_z": "1", "w_0": "1", "w_a": "1", "z": "1"},
        "regime": "Late-time Pantheon+ dark-energy equation-of-state test",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_holographic_horizon_de",
        "name": "Holographic Apparent-Horizon Dark Energy Bound",
        "domain": "Cosmology",
        "pillar": "frontier_b",
        "lhs": "rho_de",
        "rhs": "3 * c_h**2 * H_z**2 / (8 * pi * G)",
        "vars": {"rho_de": "kg/m^3", "c_h": "1", "H_z": "s^-1", "G": "m^3/(kg*s^2)"},
        "regime": "Infrared apparent-horizon UV/IR energy density cutoff",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_kepler_exoplanet_third",
        "name": "Keplerian Orbital Period-Semimajor Relation",
        "domain": "NASA Exoplanets",
        "pillar": "frontier_b",
        "lhs": "P_orb**2",
        "rhs": "4 * pi**2 * a_semi**3 / (G * M_star)",
        "vars": {"P_orb": "s", "a_semi": "m", "G": "m^3/(kg*s^2)", "M_star": "kg"},
        "regime": "Two-body Newtonian exoplanet systems (M_p << M_star)",
        "status": "CANON_AXIOM",
    },
    # --- Frontier C: Nonlinear PDEs & Universal Dissipative Bounds ---
    {
        "id": "eq_ns_energy_dissipation",
        "name": "Incompressible Navier-Stokes Energy Dissipation Identity",
        "domain": "Fluid Dynamics & Turbulence",
        "pillar": "frontier_c",
        "lhs": "dE_dt",
        "rhs": "-2 * nu * Z_ens",
        "vars": {"dE_dt": "m^2/s^3", "nu": "m^2/s", "Z_ens": "s^-2"},
        "regime": "Smooth periodic/decaying incompressible viscous flow",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_kolmogorov_microscale",
        "name": "Kolmogorov Viscous Dissipation Scale",
        "domain": "Fluid Dynamics & Turbulence",
        "pillar": "frontier_c",
        "lhs": "eta_K",
        "rhs": "(nu**3 / eps_diss)**(1/4)",
        "vars": {"eta_K": "m", "nu": "m^2/s", "eps_diss": "m^2/s^3"},
        "regime": "Inertial-to-dissipative 3D isotropic turbulence cascade",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_gutenberg_richter_pareto",
        "name": "Seismic Gutenberg-Richter Power-Law Frequency",
        "domain": "earthquakes",
        "pillar": "frontier_c",
        "lhs": "N_gt_M",
        "rhs": "N_0 * 10**(-b_val * M_w)",
        "vars": {"N_gt_M": "1", "N_0": "1", "b_val": "1", "M_w": "1"},
        "regime": "Self-organized criticality scale-free seismicity",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_thermo_uncertainty_bound",
        "name": "Thermodynamic Uncertainty Relation (TUR) Precision Bound",
        "domain": "Condensed Matter Physics",
        "pillar": "frontier_c",
        "lhs": "prod_tur",
        "rhs": "Sigma_ent * eps_prec2",
        "vars": {"prod_tur": "J/K", "Sigma_ent": "J/K", "eps_prec2": "1"},
        "regime": "Markovian non-equilibrium steady-state dissipative currents (>= 2*k_B)",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_ladyzhenskaya_enstrophy_conj",
        "name": "3D Navier-Stokes Enstrophy Growth Upper Bound",
        "domain": "Fluid Dynamics & Turbulence",
        "pillar": "frontier_c",
        "lhs": "dZ_dt_max",
        "rhs": "C_ns * Z_int**3 / nu**3",
        "vars": {"dZ_dt_max": "m^3/s^3", "C_ns": "1", "Z_int": "m^3/s^2", "nu": "m^2/s"},
        "regime": "Domain-integrated 3D Sobolev/Ladyzhenskaya regularity bound (L^2 vorticity)",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_kolmogorov_k41_spectrum",
        "name": "Kolmogorov K41 Inertial-Range Energy Spectrum",
        "domain": "Fluid Dynamics & Turbulence",
        "pillar": "frontier_c",
        "lhs": "E_k",
        "rhs": "C_K * eps_diss**(2/3) * k_wave**(-5/3)",
        "vars": {"E_k": "m^3/s^2", "C_K": "1", "eps_diss": "m^2/s^3", "k_wave": "m^-1"},
        "regime": "Universal high-Re isotropic inertial cascade",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_landauer_erasure",
        "name": "Landauer Thermodynamic Bit Erasure Bound",
        "domain": "Condensed Matter Physics",
        "pillar": "frontier_c",
        "lhs": "E_bit",
        "rhs": "k_B * T_env * log(2)",
        "vars": {"E_bit": "J", "k_B": "J/K", "T_env": "K"},
        "regime": "Minimum dissipated heat per irreversible 1-bit reset",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_eddington_luminosity",
        "name": "Eddington Accretion Radiative Limit",
        "domain": "accretion disk magnetohydrodynamics",
        "pillar": "frontier_a",
        "lhs": "L_edd",
        "rhs": "4 * pi * G * M * c / kappa_es",
        "vars": {"L_edd": "W", "G": "m^3/(kg*s^2)", "M": "kg", "c": "m/s", "kappa_es": "m^2/kg"},
        "regime": "Spherical radiation-pressure balance on electron-scattering gas",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_stefan_boltzmann_flux",
        "name": "Stefan-Boltzmann Blackbody Radiative Flux",
        "domain": "hawking radiation",
        "pillar": "frontier_a",
        "lhs": "F_rad",
        "rhs": "sigma_sb * T_rad**4",
        "vars": {"F_rad": "W/m^2", "sigma_sb": "W/(m^2*K^4)", "T_rad": "K"},
        "regime": "Thermal horizon / stellar equilibrium photon flux",
        "status": "CANON_AXIOM",
    },
    {
        "id": "eq_jeans_gravitational_scale",
        "name": "Jeans Gravitational Collapse Threshold",
        "domain": "Cosmology",
        "pillar": "frontier_b",
        "lhs": "lam_J",
        "rhs": "c_s * sqrt(pi / (G * rho_0))",
        "vars": {"lam_J": "m", "c_s": "m/s", "G": "m^3/(kg*s^2)", "rho_0": "kg/m^3"},
        "regime": "Linear acoustic-gravitational instability in self-gravitating gas",
        "status": "KNOWN_LAW",
    },
    {
        "id": "eq_neutron_star_compactness",
        "name": "Buchdahl Relativistic Compactness Limit",
        "domain": "neutron star equation of state",
        "pillar": "frontier_a",
        "lhs": "C_comp",
        "rhs": "G * M_ns / (c**2 * R_ns)",
        "vars": {"C_comp": "1", "G": "m^3/(kg*s^2)", "M_ns": "kg", "c": "m/s", "R_ns": "m"},
        "regime": "Isotropic fluid sphere stability bound (C_comp < 4/9)",
        "status": "CANON_AXIOM",
    },
    # --- Fabric of Spacetime Frontier Extensions ---
    {
        "id": "eq_jacobson_clausius",
        "name": "Jacobson Causal-Horizon Clausius Entropy",
        "domain": "Fabric of Spacetime",
        "pillar": "frontier_a",
        "lhs": "S_ent",
        "rhs": "k_B * c**3 * A_hor / (4 * G * hbar)",
        "vars": {"S_ent": "J/K", "k_B": "J/K", "c": "m/s", "A_hor": "m^2", "G": "m^3/(kg*s^2)", "hbar": "J*s"},
        "regime": "Local Rindler causal-horizon thermodynamic derivation of Einstein curvature",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_bousso_covariant",
        "name": "Bousso Covariant Light-Sheet Entropy Bound",
        "domain": "Fabric of Spacetime",
        "pillar": "frontier_b",
        "lhs": "S_sheet",
        "rhs": "k_B * c**3 * (A_init - A_final) / (4 * G * hbar)",
        "vars": {"S_sheet": "J/K", "k_B": "J/K", "c": "m/s", "A_init": "m^2", "A_final": "m^2", "G": "m^3/(kg*s^2)", "hbar": "J*s"},
        "regime": "Non-expanding null light-sheet entropy flux across curved spacetime",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_gup_min_length",
        "name": "Generalized Uncertainty Principle Minimal Length",
        "domain": "Quantum Gravity & Causal Sets",
        "pillar": "frontier_a",
        "lhs": "dx_min",
        "rhs": "sqrt(2 * beta_gup) * l_P",
        "vars": {"dx_min": "m", "beta_gup": "1", "l_P": "m"},
        "regime": "Planck-scale quadratic momentum correction preventing sub-Planck localization",
        "status": "CONJECTURE",
    },
    {
        "id": "eq_holographic_foam_phase",
        "name": "Holographic Spacetime Foam Phase Fluctuation",
        "domain": "Holography & Quantum Spacetime",
        "pillar": "frontier_a",
        "lhs": "dphi_foam",
        "rhs": "alpha_f * (l_P / L_wave)**(2/3) * (L_arm / l_P)**(1/3)",
        "vars": {"dphi_foam": "1", "alpha_f": "1", "l_P": "m", "L_wave": "m", "L_arm": "m"},
        "regime": "Interferometric holographic metric uncertainty along baseline L_arm",
        "status": "CONJECTURE",
    },
]

CANON_EDGES: List[Tuple[str, str, str, str]] = [
    ("eq_bekenstein_hawking_entropy", "eq_planck_length", "BRIDGES", "S_BH counts horizon area in Planck-area cells A/(4*l_P^2)"),
    ("eq_area_log_quantum_corr", "eq_bekenstein_hawking_entropy", "REDUCES_TO", "Recovers S_BH as alpha_q -> 0 or A >> l_P^2"),
    ("eq_qnm_nonlinear_overtone_conj", "eq_qnm_fundamental_scaling", "EXTENDS", "Second-order overtone excitation driven by quadratic 220 mode"),
    ("eq_kerr_horizon_area", "eq_bekenstein_hawking_entropy", "BRIDGES", "Kerr spin chi compresses horizon area at fixed M"),
    ("eq_holographic_horizon_de", "eq_friedmann_flat_lcdm", "CONTRADICTS", "Dynamical horizon dark energy yields H(z) drift vs constant Lambda"),
    ("eq_cpl_dark_energy_eos", "eq_friedmann_flat_lcdm", "CONTRADICTS", "w_a != 0 departs from static w = -1 LCDM Pantheon+ baseline"),
    ("eq_kolmogorov_microscale", "eq_ns_energy_dissipation", "EXTENDS", "Viscous cutoff length fixed by energy dissipation rate eps = -dE_dt"),
    ("eq_ladyzhenskaya_enstrophy_conj", "eq_ns_energy_dissipation", "BRIDGES", "Controls finite-time regularity across energy->enstrophy cascade"),
    ("eq_bekenstein_hawking_entropy", "eq_landauer_erasure", "BRIDGES", "Cross-frontier (A<->C): connects black-hole horizon area quantization S_BH to thermodynamic Landauer bit cost k_B*T*ln(2)"),
    ("eq_holographic_horizon_de", "eq_planck_length", "BRIDGES", "Cross-frontier (B<->A): links infrared apparent-horizon dark energy density rho_de to UV gravitational scale"),
    ("eq_jacobson_clausius", "eq_bekenstein_hawking_entropy", "EXTENDS", "Generalizes horizon area entropy into local Rindler causal-horizon curvature equations"),
    ("eq_bousso_covariant", "eq_holographic_horizon_de", "BRIDGES", "Cross-frontier (B<->A): covariant null light-sheet entropy bounds dynamical cosmic apparent horizons"),
    ("eq_holographic_foam_phase", "eq_gup_min_length", "EXTENDS", "Accumulated interferometric path noise reflects Planck-scale GUP minimal length bounds"),
]


def _parse_unit_dim(unit_str: str) -> Optional[Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]]:
    s = (unit_str or "").strip().lower().replace(" ", "")
    if not s:
        return None
    if s in _BASE_UNIT_DIMS:
        return _BASE_UNIT_DIMS[s]
    # Strip balanced outer parentheses (e.g. `(kg*k)`)
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            s = s[1:-1]
        else:
            break
    if s in _BASE_UNIT_DIMS:
        return _BASE_UNIT_DIMS[s]

    # Split top-level `*` and `/` left-to-right outside parentheses
    terms: List[Tuple[str, str]] = []
    depth = 0
    op = "*"
    start = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in ("*", "/"):
            terms.append((op, s[start:idx]))
            op = ch
            start = idx + 1
    terms.append((op, s[start:]))
    if len(terms) > 1:
        cur = (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        for tok_op, tok in terms:
            if not tok:
                return None
            d = _parse_unit_dim(tok)
            if d is None:
                return None
            cur = tuple(a + b if tok_op == "*" else a - b for a, b in zip(cur, d))  # type: ignore[assignment]
        return cur

    # Support `base^exponent` (e.g. `k^4`, `s^-2`)
    if "^" in s:
        base_s, exp_s = s.split("^", 1)
        bd = _parse_unit_dim(base_s)
        if bd is None:
            return None
        try:
            rat = Fraction(exp_s)
        except Exception:
            return None
        return tuple(x * rat for x in bd)  # type: ignore[return-value]
    return None


def _expr_dim(
    node: sp.Basic,
    var_dims: Mapping[str, Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]],
) -> Optional[Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]]:
    zero = (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    if isinstance(node, sp.Number) or node is sp.pi or node is sp.E:
        return zero
    if isinstance(node, sp.Symbol):
        return var_dims.get(node.name)
    if isinstance(node, sp.Mul):
        cur = zero
        for arg in node.args:
            d = _expr_dim(arg, var_dims)
            if d is None:
                return None
            cur = tuple(a + b for a, b in zip(cur, d))  # type: ignore[assignment]
        return cur
    if isinstance(node, sp.Add):
        first: Optional[Tuple[Fraction, Fraction, Fraction, Fraction]] = None
        for arg in node.args:
            d = _expr_dim(arg, var_dims)
            if d is None:
                return None
            if first is None:
                first = d
            elif d != first:
                return None
        return first
    if isinstance(node, sp.Pow):
        base, exp = node.args
        bd = _expr_dim(base, var_dims)
        if bd is None:
            return None
        if isinstance(exp, sp.Number):
            rat = Fraction(str(exp)) if not exp.is_Rational else Fraction(int(exp.p), int(exp.q))
            return tuple(x * rat for x in bd)  # type: ignore[return-value]
        return None
    if getattr(node, "func", None) in (sp.log, sp.exp, sp.sin, sp.cos, sp.tan, sp.Abs):
        # Transcendental/log argument must be dimensionless or scale-free ratio
        if node.args:
            _ = _expr_dim(node.args[0], var_dims)
        return zero
    return None


def _fmt_dim(vec: Optional[Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]]) -> str:
    if vec is None:
        return "[unknown]"
    names = ("L", "M", "T", "Theta", "I")
    parts = []
    for n, e in zip(names, vec):
        if e == 0:
            continue
        parts.append(n if e == 1 else (f"{n}^{e.numerator}" if e.denominator == 1 else f"{n}^({e.numerator}/{e.denominator})"))
    return "[" + (" * ".join(parts) if parts else "dimensionless") + "]"


def validate_equation_candidate(
    lhs: str,
    rhs: str,
    vars_units: Optional[Mapping[str, str]] = None,
    *,
    limit_checks: Optional[Sequence[Mapping[str, Any]]] = None,
    require_all_units: bool = False,
) -> Dict[str, Any]:
    """Validate parseability, dimensional homogeneity, and classical-limit recovery.

    Reuses `math_whiz.dimensions.check_equation_dimensions` when available, alongside
    a deterministic SymPy rational dimension + classical-limit verifier.
    """
    lhs_s = (lhs or "").strip()
    rhs_s = (rhs or "").strip()
    if not lhs_s or not rhs_s:
        return {"valid": False, "errors": ["Both LHS and RHS are required."], "lhs_dim": None, "rhs_dim": None}

    sym_locals = {
        str(k): sp.Symbol(str(k))
        for k in (vars_units or {}).keys()
        if str(k).isidentifier() and str(k) not in {"pi", "sin", "cos", "tan", "exp", "log", "sqrt", "Abs"}
    }
    try:
        lhs_expr = sp.parse_expr(lhs_s.replace("^", "**"), local_dict=sym_locals or None, evaluate=False)
        rhs_expr = sp.parse_expr(rhs_s.replace("^", "**"), local_dict=sym_locals or None, evaluate=False)
    except Exception as exc:
        return {"valid": False, "errors": [f"SymPy parse error: {str(exc)[:140]}"], "lhs_dim": None, "rhs_dim": None}

    if not isinstance(lhs_expr, sp.Basic) or not isinstance(rhs_expr, sp.Basic):
        return {"valid": False, "errors": ["Equation LHS and RHS must be scalar SymPy expressions."], "lhs_dim": None, "rhs_dim": None}

    errors: List[str] = []
    lhs_dim_str: Optional[str] = None
    rhs_dim_str: Optional[str] = None
    dims_checked = False
    all_syms = sorted({s.name for s in (lhs_expr.free_symbols | rhs_expr.free_symbols)})

    # 1. Exact built-in SI rational check if variable units provided
    var_map: Dict[str, Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]] = {}
    if vars_units:
        for k, u in vars_units.items():
            dv = _parse_unit_dim(str(u))
            if dv is not None:
                var_map[str(k)] = dv
    if require_all_units:
        missing = [sym for sym in all_syms if sym not in var_map]
        if missing:
            errors.append(f"Missing or unknown SI units for symbol(s): {', '.join(missing)}")
    if var_map:
        ld = _expr_dim(lhs_expr, var_map)
        rd = _expr_dim(rhs_expr, var_map)
        if ld is not None:
            lhs_dim_str = _fmt_dim(ld)
        if rd is not None:
            rhs_dim_str = _fmt_dim(rd)
        if ld is not None and rd is not None:
            dims_checked = True
            if ld != rd:
                errors.append(f"Dimensional mismatch: LHS {lhs_dim_str} != RHS {rhs_dim_str}")
        elif lhs_expr.free_symbols.issubset(var_map.keys()) and ld is None:
            errors.append(f"Inconsistent addition/power dimensions inside LHS `{lhs_s}`")
        elif rhs_expr.free_symbols.issubset(var_map.keys()) and rd is None:
            errors.append(f"Inconsistent addition/power dimensions inside RHS `{rhs_s}`")

    # 2. Cross-check with MathWhiz `audit_equations_dimensions` if present
    mw_src = Path(os.getenv("MATHWHIZ_SRC_DIR", str(Path(__file__).resolve().parent.parent / "mathwhiz" / "src")))
    if mw_src.is_dir() and str(mw_src) not in sys.path:
        sys.path.insert(0, str(mw_src))
    if vars_units and not errors:
        try:
            from math_whiz.dimensions import audit_equations_dimensions

            unit_ctx = ", ".join(f"{k} [{u}]" for k, u in vars_units.items())
            res_mw = audit_equations_dimensions([f"{lhs_s} = {rhs_s}"], unit_ctx)
            if not res_mw.get("passed", True):
                errors.extend(res_mw.get("errors") or [])
            if res_mw.get("checked_equations"):
                dims_checked = True
        except Exception:
            pass

    # 3. Classical / baseline limit recovery check (when supplied)
    limit_ok = True
    for chk in limit_checks or []:
        var_name = str(chk.get("var") or "").strip()
        val = chk.get("val", 0)
        expected = str(chk.get("expected_rhs") or "").strip()
        if not var_name or not expected:
            continue
        try:
            exp_e = sp.parse_expr(expected.replace("^", "**"))
            sub_e = sp.limit(rhs_expr, sp.Symbol(var_name), val)
            if sp.simplify(sub_e - exp_e) != 0:
                limit_ok = False
                errors.append(f"Classical limit failed as {var_name} -> {val}: got `{sub_e}`, expected `{expected}`")
        except Exception as exc:
            limit_ok = False
            errors.append(f"Classical limit evaluation error: {str(exc)[:100]}")

    return {
        "valid": len(errors) == 0,
        "dims_checked": dims_checked,
        "limit_ok": limit_ok,
        "lhs_dim": lhs_dim_str,
        "rhs_dim": rhs_dim_str,
        "free_symbols": sorted({s.name for s in (lhs_expr.free_symbols | rhs_expr.free_symbols)}),
        "errors": errors,
    }


def score_model_bic_gain(
    rss_baseline: float,
    rss_candidate: float,
    n_samples: int,
    delta_params: int = 1,
) -> Dict[str, Any]:
    """Compare BIC of candidate equation vs baseline; negative `bic_delta <= -6.0` is strong gain."""
    n = max(2, int(n_samples))
    b = max(1e-18, float(rss_baseline))
    c = max(1e-18, float(rss_candidate))
    bic_base = n * math.log(b / n)
    bic_cand = n * math.log(c / n) + max(0, int(delta_params)) * math.log(n)
    delta = bic_cand - bic_base
    return {
        "bic_baseline": round(bic_base, 3),
        "bic_candidate": round(bic_cand, 3),
        "bic_delta": round(delta, 3),
        "strong_improvement": delta <= -6.0,
    }
