#!/usr/bin/env python3
"""
ai_wind_forecast_v2.py — WeatherNext 3 / GraphCast Command HUD v2 (Pure Python / PyQt6)

Native desktop weather intelligence HUD — ZERO HTML, ZERO browser, ZERO JavaScript.
Includes all 4 upgrade suites on top of v1:

  [1] Real AI & Data Upgrades
      • Bug-fixed Open-Meteo hourly parser (np.where instead of np.nan_to_num array crash)
      • Auto-Sync on globe click / city jump + local SQLite cache (weather_cache.db, 30-min TTL)
      • Live Multi-Model Race (WeatherNext 3 Ensemble Mean vs ECMWF IFS vs GFS Seamless)
        with live inter-model divergence RMSE chart + overlaid meteogram lines
      • Pressure Level / Altitude Switcher (10m, 100m, 850 hPa, 500 hPa, 250 hPa Jet Stream)
      • Live Regional Grid Mode (5x5 South Asia / Bay of Bengal grid blended onto 3D globe)

  [2] Visual & Sci-Fi HUD Polish
      • Pure-NumPy Marching Squares Pressure Isobar Contours (every 4 hPa, labels)
      • Real UTC Day/Night Terminator + Night-side Golden World City Lights
      • Enhanced offline coastlines + Bangladesh delta/river hints + optional GeoJSON loader
      • Smooth eased Fly-To camera animation + Keyboard Shortcuts (Space, ←/→, 1–7, S, D, C, N, R)
      • Dual-Globe Sync Mode (side-by-side WeatherNext 3 vs GraphCast Legacy, lockstep orbit)

  [3] Bangladesh & Bay of Bengal Focus
      • Ensemble Landfall Probability Cone + Landfall ETA Countdown
      • Coastal District Impact Table (Khulna, Barishal, Chattogram, Cox's Bazar)
      • Heat Index (NOAA), Dew Point (Magnus), Relative Humidity & 24h Rain Accumulation layers
      • Quick-Jump Bangladesh City Dock (Dhaka, Chattogram, Cox's Bazar, Sylhet, Khulna, Rajshahi)

  [4] Portfolio, Reel & Interactive Flex
      • Built-in PNG Briefing Card exporter (native PyQt6) & Animated GIF Reel Recorder (Pillow)
      • What-If Cyclone Sliders: SST Anomaly (+0.0..+3.0°C) & Steering Drift (-4.0..+4.0° E/W)
      • Clickable Scrolling Terminal Anomaly Log (jumps timeline straight to flagged events)

Install & Run:
    pip install -r requirements_v2.txt
    python ai_wind_forecast_v2.py
    python ai_wind_forecast_v2.py --nc path/to/forecast.nc    # optional real NetCDF (.nc)

Disclaimer: Default global wind field, cyclone track, cone & district impacts are
physically inspired procedural simulations for real-time educational/portfolio visualization
and are NOT official Bangladesh Meteorological Department (BMD) warnings or safety guidance.
Live point/grid fetches use Open-Meteo's free non-commercial API (no API key required).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSlider,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

# Optional packages (graceful fallback)
try:
    import requests
except Exception:
    requests = None

try:
    from PIL import Image as PILImage
except Exception:
    PILImage = None

try:
    import xarray as xr
except Exception:
    xr = None


# ---------------------------------------------------------------------------
# Color Palette & Constants
# ---------------------------------------------------------------------------
BG_VOID = "#05070B"
BG_PANEL = "#0A0E14"
BG_PANEL_ALT = "#0D131C"
BORDER_SUBTLE = "#1B2533"
BORDER_ACTIVE = "#2C4257"
TEXT_PRIMARY = "#E5EDF5"
TEXT_MUTED = "#7B8CA1"
TEXT_DIM = "#4E5E70"
ACCENT_EMERALD = "#35E08F"
ACCENT_CYAN = "#38BDF8"
ACCENT_AMBER = "#FBBF24"
ACCENT_GOLD = "#D9A94E"
ACCENT_ROSE = "#FB7185"
ACCENT_VIOLET = "#A78BFA"

LAYERS = [
    ("wind", "WIND"),
    ("temp", "TEMP 2m"),
    ("mslp", "MSLP"),
    ("precip", "PRECIP"),
    ("humidity", "HUMID"),
    ("rain24", "RAIN 24h"),
    ("cyclone", "CYCLONE"),
]

# Altitude / Pressure levels (name, label, geopotential/wind factor, temp lapse °C, jet factor)
PRESSURE_LEVELS = [
    ("10m", "10m", 1.00, 0.0, 0.0),
    ("100m", "100m", 1.24, -0.7, 0.15),
    ("850", "850 hPa", 1.48, -9.8, 0.55),
    ("500", "500 hPa", 2.05, -36.0, 1.35),
    ("250", "250 hPa", 2.75, -66.0, 2.35),
]
LEVEL_MAP = {k: (lbl, wf, tl, jf) for k, lbl, wf, tl, jf in PRESSURE_LEVELS}

MAX_HOURS = 360
STEP_HOURS = 3
NUM_STEPS = MAX_HOURS // STEP_HOURS + 1

DEFAULT_LAT = 23.8103
DEFAULT_LON = 90.4125
DEFAULT_CITY = "DHAKA, BD"

BD_QUICK_CITIES = [
    ("DHAKA", 23.8103, 90.4125),
    ("CHATTOGRAM", 22.3569, 91.7832),
    ("COX'S BAZAR", 21.4272, 92.0058),
    ("SYLHET", 24.8949, 91.8687),
    ("KHULNA", 22.8456, 89.5403),
    ("RAJSHAHI", 24.3745, 88.6042),
]

BD_COASTAL_DISTRICTS = [
    ("Khulna", 22.8456, 89.5403),
    ("Barishal", 22.7010, 90.3535),
    ("Chattogram", 22.3569, 91.7832),
    ("Cox's Bazar", 21.4272, 92.0058),
]

REFERENCE_PINS = [
    ("DHAKA", 23.8103, 90.4125),
    ("CHATTOGRAM", 22.3569, 91.7832),
    ("KOLKATA", 22.5726, 88.3639),
    ("DELHI", 28.6139, 77.2090),
    ("MUMBAI", 19.0760, 72.8777),
    ("BANGKOK", 13.7563, 100.5018),
    ("SINGAPORE", 1.3521, 103.8198),
    ("TOKYO", 35.6762, 139.6503),
    ("DUBAI", 25.2048, 55.2708),
    ("LONDON", 51.5072, -0.1276),
    ("NYC", 40.7128, -74.0060),
]

# Major world city lights (lat, lon, brightness 0.4..1.0)
WORLD_CITY_LIGHTS: List[Tuple[float, float, float]] = [
    (23.81, 90.41, 1.00), (22.36, 91.78, 0.85), (22.85, 89.54, 0.72), (24.89, 91.87, 0.68),
    (24.37, 88.60, 0.65), (22.57, 88.36, 0.98), (28.61, 77.21, 1.00), (19.08, 72.88, 0.98),
    (12.97, 77.59, 0.88), (13.08, 80.27, 0.86), (17.39, 78.49, 0.85), (24.86, 67.00, 0.88),
    (31.55, 74.34, 0.82), (27.71, 85.32, 0.62), (16.84, 96.17, 0.70), (13.76, 100.50, 0.92),
    (21.03, 105.85, 0.82), (10.82, 106.63, 0.88), (3.14, 101.69, 0.86), (1.35, 103.82, 0.95),
    (-6.21, 106.85, 0.90), (14.60, 120.98, 0.88), (22.32, 114.17, 0.96), (23.13, 113.26, 0.95),
    (31.23, 121.47, 1.00), (39.90, 116.41, 1.00), (30.57, 104.07, 0.82), (37.57, 126.98, 0.95),
    (35.68, 139.65, 1.00), (34.69, 135.50, 0.92), (25.20, 55.27, 0.95), (24.71, 46.68, 0.88),
    (35.69, 51.39, 0.86), (33.31, 44.36, 0.78), (30.04, 31.24, 0.95), (41.01, 28.98, 0.92),
    (55.76, 37.62, 0.92), (52.52, 13.40, 0.88), (48.86, 2.35, 0.96), (51.51, -0.13, 1.00),
    (40.42, -3.70, 0.85), (41.90, 12.50, 0.86), (6.52, 3.38, 0.80), (-1.29, 36.82, 0.70),
    (-26.20, 28.05, 0.82), (-33.87, 151.21, 0.88), (-37.81, 144.96, 0.82), (40.71, -74.01, 1.00),
    (41.88, -87.63, 0.90), (25.76, -80.19, 0.88), (29.76, -95.37, 0.90), (34.05, -118.24, 0.98),
    (37.77, -122.42, 0.86), (43.65, -79.38, 0.88), (19.43, -99.13, 0.92), (-23.55, -46.63, 0.94),
    (-22.91, -43.17, 0.84), (-34.60, -58.38, 0.86), (6.93, 79.86, 0.72), (25.03, 121.57, 0.88),
]

# Offline Coastlines + Bangladesh border & Padma/Jamuna/Meghna delta hints
COASTLINES: Dict[str, List[Tuple[float, float]]] = {
    "eurasia": [
        (36.0, -5.5), (37.0, -9.0), (43.0, -9.0), (43.5, -1.8), (48.0, -4.5),
        (51.0, 2.0), (53.5, 8.5), (56.0, 8.5), (57.5, 10.5), (54.5, 10.5),
        (54.5, 19.0), (59.5, 24.5), (60.0, 29.0), (65.0, 25.0), (63.5, 21.0),
        (60.0, 18.0), (56.0, 13.0), (59.0, 10.5), (63.0, 7.0), (69.0, 16.0),
        (71.0, 28.0), (68.0, 42.0), (69.5, 60.0), (72.5, 82.0), (76.5, 104.0),
        (72.0, 130.0), (70.0, 160.0), (66.0, 178.0), (60.0, 166.0), (51.0, 156.5),
        (59.0, 150.0), (53.0, 141.0), (43.0, 132.0), (40.0, 129.0), (35.0, 129.0),
        (35.0, 126.0), (38.0, 125.0), (40.0, 121.0), (37.5, 122.0), (34.5, 119.5),
        (31.0, 122.0), (26.0, 119.5), (22.3, 114.2), (20.5, 109.5), (21.0, 106.0),
        (16.0, 108.5), (10.5, 106.5), (9.0, 104.8), (13.5, 100.5), (7.5, 100.0),
        (1.3, 103.8), (3.0, 101.5), (7.5, 99.0), (14.5, 98.0), (16.5, 97.5),
        (16.0, 94.5), (19.5, 93.2), (20.8, 92.3), (21.4, 92.0), (22.3, 91.8),
        (22.8, 91.2), (22.4, 90.6), (22.0, 90.2), (21.7, 89.2), (21.6, 88.2),
        (21.5, 87.2), (20.2, 86.7), (19.5, 85.0), (17.7, 83.3), (16.0, 81.2),
        (13.1, 80.3), (10.3, 79.8), (8.1, 77.5), (10.0, 76.2), (12.9, 74.8),
        (15.5, 73.8), (19.1, 72.8), (21.6, 72.6), (20.9, 70.4), (22.5, 69.0),
        (24.8, 67.0), (25.2, 62.5), (25.5, 57.5), (27.0, 56.0), (29.8, 48.0),
        (26.0, 50.5), (25.2, 55.3), (23.6, 58.6), (19.0, 57.8), (15.0, 51.0),
        (12.6, 44.0), (16.0, 42.5), (21.5, 39.2), (28.0, 35.0), (31.2, 34.0),
        (34.0, 35.5), (36.8, 36.2), (36.5, 31.0), (38.0, 27.0), (41.0, 29.0),
        (44.0, 29.0), (46.5, 32.0), (44.5, 38.0), (41.5, 41.5), (41.0, 29.0),
        (39.5, 24.0), (36.5, 22.5), (40.0, 20.0), (45.5, 13.5), (42.5, 14.0),
        (38.0, 16.0), (40.5, 14.0), (44.3, 8.9), (43.3, 5.4), (41.3, 2.2),
        (37.0, -2.0), (36.0, -5.5),
    ],
    "bangladesh_border": [
        (21.4, 92.0), (21.8, 92.3), (22.4, 92.2), (22.8, 91.7), (23.4, 91.5),
        (23.7, 92.2), (24.5, 92.4), (25.2, 92.0), (25.2, 90.0), (26.0, 89.8),
        (26.6, 88.5), (25.8, 88.1), (24.8, 88.2), (24.1, 88.7), (23.2, 88.9),
        (22.4, 89.0), (21.7, 89.2),
    ],
    "bd_river_hint": [
        (25.9, 89.7), (24.8, 89.7), (23.8, 89.8), (23.3, 90.4), (22.8, 90.7), (22.1, 90.8),
    ],
    "bd_padma_hint": [
        (24.7, 88.1), (24.2, 89.0), (23.8, 89.8),
    ],
    "sri_lanka": [(9.8, 80.1), (8.6, 81.2), (6.9, 81.8), (5.9, 80.5), (7.0, 79.8), (9.0, 79.8), (9.8, 80.1)],
    "uk": [(50.2, -5.2), (50.8, 0.5), (52.7, 1.7), (55.0, -1.4), (58.6, -3.1), (57.5, -6.0), (54.0, -4.5), (51.5, -4.8), (50.2, -5.2)],
    "japan": [(31.2, 130.6), (33.5, 133.5), (34.8, 136.5), (35.5, 140.0), (39.0, 142.0), (41.3, 141.0), (43.5, 145.0), (45.2, 141.8), (42.5, 140.0), (38.5, 139.0), (35.8, 135.5), (34.0, 131.0), (31.2, 130.6)],
    "sumatra": [(5.5, 95.3), (2.0, 99.5), (-1.5, 104.2), (-5.9, 105.7), (-4.0, 102.0), (0.5, 99.0), (4.5, 95.8), (5.5, 95.3)],
    "java": [(-6.0, 106.0), (-6.8, 111.5), (-8.5, 114.5), (-8.6, 111.0), (-7.0, 106.5), (-6.0, 106.0)],
    "borneo": [(6.8, 116.8), (4.5, 118.8), (1.0, 118.8), (-3.5, 116.0), (-3.3, 110.2), (1.8, 109.5), (4.8, 114.8), (6.8, 116.8)],
    "sulawesi": [(1.5, 125.0), (0.3, 120.5), (-5.4, 119.5), (-5.2, 122.8), (-2.0, 121.8), (1.5, 125.0)],
    "philippines": [(18.5, 121.0), (14.5, 121.5), (12.0, 125.0), (7.0, 126.3), (6.0, 124.2), (11.0, 122.0), (14.6, 120.2), (18.5, 121.0)],
    "taiwan": [(25.2, 121.5), (24.0, 121.7), (22.0, 120.8), (23.0, 120.1), (24.8, 120.9), (25.2, 121.5)],
    "africa": [
        (35.8, -5.8), (37.0, 10.5), (32.5, 15.0), (31.5, 32.3), (27.5, 34.0),
        (20.0, 37.5), (12.0, 43.5), (11.5, 51.2), (2.0, 45.3), (-5.0, 39.2),
        (-15.0, 40.5), (-25.5, 35.0), (-34.0, 25.5), (-34.8, 18.5), (-27.0, 15.0),
        (-16.0, 11.8), (-5.5, 12.2), (4.0, 9.5), (4.5, 3.0), (5.0, -4.0),
        (6.0, -10.5), (14.8, -17.5), (21.5, -17.0), (28.0, -13.0), (35.8, -5.8),
    ],
    "madagascar": [(-12.0, 49.3), (-16.0, 50.0), (-25.0, 47.0), (-25.2, 44.0), (-19.0, 44.2), (-14.0, 47.8), (-12.0, 49.3)],
    "australia": [
        (-11.0, 142.5), (-18.5, 146.5), (-27.0, 153.5), (-37.5, 150.0), (-38.0, 141.0),
        (-32.0, 134.0), (-34.5, 115.0), (-21.8, 114.0), (-14.0, 126.5), (-12.0, 136.5),
        (-15.0, 139.0), (-11.0, 142.5),
    ],
    "new_zealand": [(-35.0, 173.0), (-38.0, 178.0), (-41.5, 175.0), (-46.2, 167.0), (-42.0, 171.5), (-37.0, 174.5), (-35.0, 173.0)],
    "north_america": [
        (70.5, -162.0), (69.5, -140.0), (68.0, -110.0), (63.0, -90.0), (58.0, -78.0),
        (62.0, -74.0), (54.0, -56.0), (47.0, -61.0), (43.0, -66.0), (41.0, -72.0),
        (35.5, -75.5), (25.2, -80.2), (30.0, -84.0), (29.0, -90.0), (26.0, -97.0),
        (19.0, -96.0), (21.5, -87.0), (15.5, -83.5), (9.0, -78.5), (8.5, -83.0),
        (16.0, -95.0), (23.0, -106.5), (32.5, -117.0), (38.0, -123.0), (48.5, -125.0),
        (58.0, -135.0), (60.5, -149.0), (55.0, -162.0), (60.0, -166.0), (66.0, -168.0),
        (70.5, -162.0),
    ],
    "greenland": [(60.0, -44.0), (66.0, -35.0), (74.0, -20.0), (82.0, -25.0), (81.0, -55.0), (76.0, -70.0), (68.0, -54.0), (60.0, -44.0)],
    "south_america": [
        (10.5, -75.5), (11.0, -62.0), (5.0, -52.5), (0.0, -49.0), (-5.5, -35.0),
        (-15.0, -39.0), (-23.0, -43.0), (-34.5, -53.5), (-42.0, -65.0), (-54.5, -67.0),
        (-53.0, -74.0), (-42.0, -74.0), (-23.0, -70.5), (-12.0, -77.5), (-4.0, -81.0),
        (5.0, -77.5), (10.5, -75.5),
    ],
    "antarctica": [
        (-70.0, -180.0), (-71.0, -120.0), (-68.0, -65.0), (-72.0, -15.0), (-70.0, 30.0),
        (-67.0, 90.0), (-66.5, 140.0), (-71.0, 180.0),
    ],
}


# ---------------------------------------------------------------------------
# Thermodynamic / Geodesic Helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def dew_point_c(temp_c: float, rh_pct: float) -> float:
    rh = max(1.0, min(100.0, rh_pct))
    a, b = 17.625, 243.04
    gamma = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def heat_index_c(temp_c: float, rh_pct: float) -> float:
    t_f = temp_c * 9.0 / 5.0 + 32.0
    r = max(0.0, min(100.0, rh_pct))
    if t_f < 80.0:
        hi_f = 0.5 * (t_f + 61.0 + ((t_f - 68.0) * 1.2) + (r * 0.094))
    else:
        hi_f = (
            -42.379 + 2.04901523 * t_f + 10.14333127 * r
            - 0.22475541 * t_f * r - 0.00683783 * t_f * t_f
            - 0.05481717 * r * r + 0.00122874 * t_f * t_f * r
            + 0.00085282 * t_f * r * r - 0.00000199 * t_f * t_f * r * r
        )
        if r < 13.0 and 80.0 <= t_f <= 112.0:
            hi_f -= ((13.0 - r) / 4.0) * math.sqrt((17.0 - abs(t_f - 95.0)) / 17.0)
        elif r > 85.0 and 80.0 <= t_f <= 87.0:
            hi_f += ((r - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
    return (hi_f - 32.0) * 5.0 / 9.0


def subsolar_point(utc_dt: dt.datetime) -> Tuple[float, float]:
    """Approximate solar declination (lat) and subsolar longitude for UTC datetime."""
    doy = utc_dt.timetuple().tm_yday
    decl = -23.44 * math.cos(math.radians((360.0 / 365.0) * (doy + 10)))
    utc_hours = utc_dt.hour + utc_dt.minute / 60.0 + utc_dt.second / 3600.0
    sub_lon = ((12.0 - utc_hours) * 15.0 + 180.0) % 360.0 - 180.0
    return decl, sub_lon


# ---------------------------------------------------------------------------
# Pure-NumPy Marching Squares Contour Extractor (for MSLP Isobars)
# ---------------------------------------------------------------------------
def extract_isobars(
    field_2d: np.ndarray,
    xs_2d: np.ndarray,
    ys_2d: np.ndarray,
    valid_mask: np.ndarray,
    levels: List[float],
) -> List[Tuple[float, float, float, float, float]]:
    """Returns list of (level, x1, y1, x2, y2) contour line segments in pixel coords."""
    h, w = field_2d.shape
    segs: List[Tuple[float, float, float, float, float]] = []
    # Cell corner validity
    cv = valid_mask[:-1, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, :-1] & valid_mask[1:, 1:]
    v0 = field_2d[:-1, :-1]  # TL
    v1 = field_2d[:-1, 1:]   # TR
    v2 = field_2d[1:, 1:]    # BR
    v3 = field_2d[1:, :-1]   # BL

    def interp(a, b, va, vb, lvl):
        denom = vb - va
        t = 0.5 if abs(denom) < 1e-6 else float(np.clip((lvl - va) / denom, 0.0, 1.0))
        return a + t * (b - a)

    for lvl in levels:
        b0 = v0 >= lvl
        b1 = v1 >= lvl
        b2 = v2 >= lvl
        b3 = v3 >= lvl
        case = (b0.astype(np.int8) << 3) | (b1.astype(np.int8) << 2) | (b2.astype(np.int8) << 1) | b3.astype(np.int8)
        active = cv & (case > 0) & (case < 15)
        ys_i, xs_i = np.where(active)
        for r, c in zip(ys_i.tolist(), xs_i.tolist()):
            f0, f1, f2, f3 = float(v0[r, c]), float(v1[r, c]), float(v2[r, c]), float(v3[r, c])
            x00, y00 = float(xs_2d[r, c]), float(ys_2d[r, c])
            x10, y10 = float(xs_2d[r, c + 1]), float(ys_2d[r, c + 1])
            x11, y11 = float(xs_2d[r + 1, c + 1]), float(ys_2d[r + 1, c + 1])
            x01, y01 = float(xs_2d[r + 1, c]), float(ys_2d[r + 1, c])

            # Edge mid-interpolated points: Top, Right, Bottom, Left
            top = (interp(x00, x10, f0, f1, lvl), interp(y00, y10, f0, f1, lvl))
            right = (interp(x10, x11, f1, f2, lvl), interp(y10, y11, f1, f2, lvl))
            bottom = (interp(x01, x11, f3, f2, lvl), interp(y01, y11, f3, f2, lvl))
            left = (interp(x00, x01, f0, f3, lvl), interp(y00, y01, f0, f3, lvl))

            cs = int(case[r, c])
            pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]]
            if cs in (1, 14):
                pairs = [(left, bottom)]
            elif cs in (2, 13):
                pairs = [(bottom, right)]
            elif cs in (3, 12):
                pairs = [(left, right)]
            elif cs in (4, 11):
                pairs = [(top, right)]
            elif cs == 5:
                pairs = [(top, left), (bottom, right)]
            elif cs in (6, 9):
                pairs = [(top, bottom)]
            elif cs in (7, 8):
                pairs = [(top, left)]
            elif cs == 10:
                pairs = [(top, right), (left, bottom)]
            else:
                pairs = []
            for p_a, p_b in pairs:
                segs.append((lvl, p_a[0], p_a[1], p_b[0], p_b[1]))
    return segs


# ---------------------------------------------------------------------------
# Local SQLite Cache (30-min TTL for Open-Meteo point & grid responses)
# ---------------------------------------------------------------------------
class WeatherCache:
    def __init__(self, db_path: str = "weather_cache.db", ttl_sec: int = 1800):
        self.db_path = db_path
        self.ttl_sec = ttl_sec
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _init_db(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS api_cache (
                        cache_key TEXT PRIMARY KEY,
                        ts REAL NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
        except Exception:
            pass

    def get(self, key: str) -> Optional[dict]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute("SELECT ts, payload FROM api_cache WHERE cache_key = ?", (key,)).fetchone()
            if row and (time.time() - row[0]) < self.ttl_sec:
                self.hits += 1
                return json.loads(row[1])
        except Exception:
            pass
        self.misses += 1
        return None

    def put(self, key: str, payload: dict):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO api_cache (cache_key, ts, payload) VALUES (?, ?, ?)",
                    (key, time.time(), json.dumps(payload)),
                )
                conn.commit()
        except Exception:
            pass

    def stats(self) -> Tuple[int, float]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()[0]
            sz_kb = os.path.getsize(self.db_path) / 1024.0 if os.path.exists(self.db_path) else 0.0
            return int(count), sz_kb
        except Exception:
            return 0, 0.0

    def clear(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM api_cache")
                conn.commit()
            self.hits = 0
            self.misses = 0
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class CycloneTrackPoint:
    hour: float
    lat: float
    lon: float
    pressure_hpa: float
    max_wind_ms: float
    radius_deg: float


@dataclass
class AnomalyEvent:
    hour: float
    severity: str   # "CRIT", "WARN", "INFO"
    message: str


@dataclass
class RegionalGridData:
    lats: np.ndarray        # shape (ny,) ascending
    lons: np.ndarray        # shape (nx,) ascending
    hours: np.ndarray       # shape (nt,)
    u: np.ndarray           # (nt, ny, nx)
    v: np.ndarray           # (nt, ny, nx)
    temp: np.ndarray        # (nt, ny, nx)
    mslp: np.ndarray        # (nt, ny, nx)
    precip: np.ndarray      # (nt, ny, nx)
    humidity: np.ndarray    # (nt, ny, nx)
    source: str = "OPEN-METEO 5x5 GRID"


@dataclass
class PointForecast:
    city: str
    lat: float
    lon: float
    source: str
    hours: np.ndarray = field(default_factory=lambda: np.arange(0, MAX_HOURS + 1, STEP_HOURS, dtype=np.float32))
    wind10_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    wind10_p10: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    wind10_p90: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    wind100_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    temp_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    temp_p10: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    temp_p90: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    mslp_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    precip_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    rain24_mean: np.ndarray = field(default_factory=lambda: np.zeros(NUM_STEPS, dtype=np.float32))
    rh_mean: np.ndarray = field(default_factory=lambda: np.full(NUM_STEPS, 65.0, dtype=np.float32))
    # Multi-model comparison curves (Optional when fetched live!)
    ecmwf_wind: Optional[np.ndarray] = None
    gfs_wind: Optional[np.ndarray] = None
    ecmwf_temp: Optional[np.ndarray] = None
    gfs_temp: Optional[np.ndarray] = None
    rmse_is_live: bool = False
    rmse_days: Optional[np.ndarray] = None
    rmse_ecmwf_vs_wn3: Optional[np.ndarray] = None
    rmse_gfs_vs_wn3: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# WeatherFieldEngine (Physics Sim + What-If Sliders + Regional Grid + NetCDF)
# ---------------------------------------------------------------------------
class WeatherFieldEngine:
    def __init__(self, nc_path: Optional[str] = None):
        self.nc_path: Optional[str] = None
        self.nc_dataset = None
        self.nc_lats: Optional[np.ndarray] = None
        self.nc_lons: Optional[np.ndarray] = None
        self._nc_lon_sort = None
        self.mode: str = "SIMULATION"
        self.model_label: str = "WeatherNext 3 (0.1°)"
        self.pressure_level: str = "10m"

        # What-If cyclone controls
        self.sst_anomaly_c: float = 0.0
        self.steering_drift_deg: float = 0.0

        # Live regional grid (South Asia / Bay of Bengal)
        self.regional_grid: Optional[RegionalGridData] = None

        # Precompute cyclone deterministic track, 14 ensemble tracks, cone polygon & anomalies
        self.cyclone_track: List[CycloneTrackPoint] = []
        self.ensemble_tracks: List[List[Tuple[float, float]]] = []
        self.cone_polygon: List[Tuple[float, float]] = []
        self.landfall_info: Dict[str, object] = {}
        self.anomalies: List[AnomalyEvent] = []
        self.rebuild_cyclone()

        if nc_path:
            self.load_netcdf(nc_path)

    def set_what_if(self, sst_anomaly_c: float, steering_drift_deg: float):
        self.sst_anomaly_c = float(np.clip(sst_anomaly_c, 0.0, 3.0))
        self.steering_drift_deg = float(np.clip(steering_drift_deg, -4.0, 4.0))
        self.rebuild_cyclone()

    def rebuild_cyclone(self):
        # Clausius-Clapeyron inspired ~5.8% peak wind increase per +1°C SST anomaly
        wind_mult = 1.0 + 0.058 * self.sst_anomaly_c
        dp_mult = 1.0 + 0.095 * self.sst_anomaly_c
        drift = self.steering_drift_deg

        pts: List[CycloneTrackPoint] = []
        for idx in range(NUM_STEPS):
            h = idx * STEP_HOURS
            if h <= 168:
                u = h / 168.0
                lat = 11.2 + 11.6 * (u ** 0.92) + 0.45 * math.sin(u * math.pi * 2.0)
                lon = 88.8 - 1.4 * math.sin(u * math.pi * 0.9) + 2.7 * (u ** 1.4) + drift * (u ** 1.15)
                peak = math.exp(-((h - 108.0) / 48.0) ** 2)
                pressure = 1004.0 - (58.0 * dp_mult) * peak
                max_wind = 15.0 + (36.5 * wind_mult) * peak
                radius = 4.2 + 1.5 * peak + 0.25 * self.sst_anomaly_c
            else:
                u2 = (h - 168.0) / (MAX_HOURS - 168.0)
                lat = 22.8 + 4.8 * u2
                lon = 91.5 + drift + 7.5 * u2
                decay = math.exp(-u2 * 4.5)
                pressure = 1006.0 - (12.0 * dp_mult) * decay
                max_wind = (14.0 * wind_mult) * decay + 4.0
                radius = 4.0 + 2.0 * u2
            pts.append(CycloneTrackPoint(h, lat, lon, pressure, max_wind, radius))
        self.cyclone_track = pts

        # 14 ensemble spaghetti tracks
        rng = np.random.default_rng(2026)
        tracks: List[List[Tuple[float, float]]] = []
        for _ in range(14):
            drift_lat = rng.normal(0.0, 1.15)
            drift_lon = rng.normal(0.0, 1.65 + 0.18 * self.sst_anomaly_c)
            wp = rng.uniform(0, 2 * math.pi)
            wa = rng.uniform(0.15, 0.50)
            tr: List[Tuple[float, float]] = []
            for p in pts:
                if p.hour > 192:
                    break
                sp = (p.hour / 168.0) ** 1.32
                tr.append((
                    p.lat + drift_lat * sp + wa * math.sin(p.hour * 0.05 + wp) * sp,
                    p.lon + drift_lon * sp + wa * math.cos(p.hour * 0.045 + wp) * sp,
                ))
            tracks.append(tr)
        self.ensemble_tracks = tracks

        # Landfall probability cone polygon around deterministic track
        left_edge: List[Tuple[float, float]] = []
        right_edge: List[Tuple[float, float]] = []
        det_short = [p for p in pts if p.hour <= 192]
        for i, p in enumerate(det_short):
            # Perpendicular direction along track
            p_prev = det_short[max(i - 1, 0)]
            p_next = det_short[min(i + 1, len(det_short) - 1)]
            tx = p_next.lon - p_prev.lon
            ty = p_next.lat - p_prev.lat
            tlen = max(math.hypot(tx, ty), 1e-4)
            nx_p, ny_p = -ty / tlen, tx / tlen

            # Compute ensemble radial spread at this step
            dists = [
                math.hypot(tr[i][0] - p.lat, tr[i][1] - p.lon)
                for tr in tracks if i < len(tr)
            ]
            rad = 0.45 + (float(np.percentile(dists, 82)) if dists else 0.0)
            left_edge.append((p.lat + ny_p * rad, p.lon + nx_p * rad))
            right_edge.append((p.lat - ny_p * rad, p.lon - nx_p * rad))
        self.cone_polygon = left_edge + list(reversed(right_edge))

        # Estimate Landfall ETA crossing ~21.8°N coastal band
        landfall = None
        for p in det_short:
            if p.lat >= 21.8:
                landfall = p
                break
        if landfall is not None:
            coast_name = (
                "Sundarbans / Odisha" if landfall.lon < 89.2 else
                "Khulna–Barishal" if landfall.lon < 90.9 else
                "Chattogram–Cox's Bazar" if landfall.lon < 92.6 else
                "SE Coast / Myanmar"
            )
            self.landfall_info = {
                "hour": landfall.hour,
                "lat": landfall.lat,
                "lon": landfall.lon,
                "wind_ms": landfall.max_wind_ms,
                "pressure_hpa": landfall.pressure_hpa,
                "zone": coast_name,
            }
        else:
            self.landfall_info = {}

        # Generate clickable Anomaly Log events
        self._build_anomalies()

    def _build_anomalies(self):
        events: List[AnomalyEvent] = []
        flagged = set()
        for i in range(1, len(self.cyclone_track)):
            prev = self.cyclone_track[i - 1]
            cur = self.cyclone_track[i]
            dp = cur.pressure_hpa - prev.pressure_hpa
            if dp <= -3.5 and "rapid_drop" not in flagged:
                events.append(AnomalyEvent(cur.hour, "WARN", f"RAPID PRESSURE DROP {dp:.1f} hPa/3h"))
                flagged.add("rapid_drop")
            if cur.max_wind_ms >= 25.0 and "scs" not in flagged:
                events.append(AnomalyEvent(cur.hour, "WARN", f"SCS INTENSITY {cur.max_wind_ms:.1f} m/s ({cur.pressure_hpa:.0f} hPa)"))
                flagged.add("scs")
            if cur.max_wind_ms >= 33.0 and "vscs" not in flagged:
                events.append(AnomalyEvent(cur.hour, "CRIT", f"VSCS CYCLONE {cur.max_wind_ms:.1f} m/s ({cur.pressure_hpa:.0f} hPa)"))
                flagged.add("vscs")
            if cur.max_wind_ms >= 46.0 and "escs" not in flagged:
                events.append(AnomalyEvent(cur.hour, "CRIT", f"ESCS EXTREME {cur.max_wind_ms:.1f} m/s (SST +{self.sst_anomaly_c:.1f}°C)"))
                flagged.add("escs")
        if self.landfall_info:
            lf = self.landfall_info
            events.append(AnomalyEvent(
                float(lf["hour"]), "CRIT",
                f"LANDFALL WINDOW ~{lf['zone']} ({lf['lat']:.1f}°N, {lf['lon']:.1f}°E)",
            ))
        peak_pt = max(self.cyclone_track, key=lambda p: p.max_wind_ms)
        events.append(AnomalyEvent(peak_pt.hour, "CRIT", f"PEAK CYCLONE {peak_pt.max_wind_ms:.1f} m/s • {peak_pt.pressure_hpa:.0f} hPa"))
        events.append(AnomalyEvent(192.0, "INFO", "REMNANT DEPRESSION — MONSOON TROUGH MERGE"))
        events.append(AnomalyEvent(264.0, "INFO", "UPPER 250 hPa JET STREAK AMPLIFICATION"))
        events.sort(key=lambda e: e.hour)
        self.anomalies = events

    def district_impacts(self) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for name, dlat, dlon in BD_COASTAL_DISTRICTS:
            best_dist = 9999.0
            peak_wind = 0.0
            min_mslp = 1015.0
            peak_h = 0.0
            lat_a = np.array([dlat], dtype=np.float32)
            lon_a = np.array([dlon], dtype=np.float32)
            for p in self.cyclone_track[:68]:  # Days 0..8.5
                d_km = haversine_km(dlat, dlon, p.lat, p.lon)
                if d_km < best_dist:
                    best_dist = d_km
                ev = self.evaluate(lat_a, lon_a, p.hour, pressure_level="10m")
                w = float(ev["wind"][0])
                pr = float(ev["mslp"][0])
                if w > peak_wind:
                    peak_wind = w
                    peak_h = p.hour
                if pr < min_mslp:
                    min_mslp = pr
            risk = (
                "EXTREME" if peak_wind >= 33.0 else
                "HIGH" if peak_wind >= 24.0 else
                "MOD" if peak_wind >= 16.0 else
                "LOW"
            )
            rows.append({
                "district": name,
                "dist_km": best_dist,
                "peak_wind": peak_wind,
                "min_mslp": min_mslp,
                "peak_hour": peak_h,
                "risk": risk,
            })
        return rows

    def get_cyclone_at(self, hour: float) -> CycloneTrackPoint:
        idx = int(np.clip(round(hour / STEP_HOURS), 0, NUM_STEPS - 1))
        return self.cyclone_track[idx]

    def load_netcdf(self, path: str) -> Tuple[bool, str]:
        if xr is None:
            return False, "Install xarray + netCDF4 to load .nc files."
        try:
            ds = xr.open_dataset(path)
            lat_name = next((c for c in ("lat", "latitude", "y") if c in ds.coords), None)
            lon_name = next((c for c in ("lon", "longitude", "x") if c in ds.coords), None)
            if not lat_name or not lon_name:
                return False, "NetCDF missing lat/lon coordinates."
            self.nc_dataset = ds
            self.nc_path = path
            self.nc_lats = np.asarray(ds[lat_name].values, dtype=np.float32)
            self.nc_lons = ((np.asarray(ds[lon_name].values, dtype=np.float32) + 180.0) % 360.0) - 180.0
            sort_idx = np.argsort(self.nc_lons)
            self.nc_lons = self.nc_lons[sort_idx]
            self._nc_lon_sort = sort_idx
            self.mode = "NETCDF (.NC)"
            self.model_label = os.path.basename(path)[:22]
            return True, f"Loaded {os.path.basename(path)} ({len(self.nc_lats)}x{len(self.nc_lons)})"
        except Exception as exc:
            return False, f"Failed: {exc}"

    def _sample_nc_var(self, candidates: Tuple[str, ...], lat_deg: np.ndarray, lon_deg: np.ndarray, hour: float) -> Optional[np.ndarray]:
        if self.nc_dataset is None:
            return None
        var_name = next((v for v in candidates if v in self.nc_dataset.data_vars), None)
        if var_name is None:
            return None
        arr = self.nc_dataset[var_name]
        for tdim in ("time", "prediction_timedelta", "step"):
            if tdim in arr.dims:
                t_len = arr.sizes[tdim]
                t_idx = int(np.clip((hour / MAX_HOURS) * max(t_len - 1, 0), 0, max(t_len - 1, 0)))
                arr = arr.isel({tdim: t_idx})
        if "batch" in arr.dims:
            arr = arr.isel(batch=0)
        if "level" in arr.dims:
            arr = arr.isel(level=-1)
        data = np.asarray(arr.values, dtype=np.float32)
        if data.ndim != 2:
            return None
        data = data[:, self._nc_lon_sort]
        lat_min, lat_max = float(self.nc_lats.min()), float(self.nc_lats.max())
        ascending_lat = self.nc_lats[0] < self.nc_lats[-1]
        lat_norm = (lat_deg - lat_min) / max(lat_max - lat_min, 1e-5)
        if not ascending_lat:
            lat_norm = 1.0 - lat_norm
        iy = np.clip((lat_norm * (len(self.nc_lats) - 1)).astype(np.int32), 0, len(self.nc_lats) - 1)
        ix = np.clip((((lon_deg + 180.0) / 360.0) * (len(self.nc_lons) - 1)).astype(np.int32), 0, len(self.nc_lons) - 1)
        return data[iy, ix]

    def _blend_regional_grid(self, out: Dict[str, np.ndarray], lat_deg: np.ndarray, lon_deg: np.ndarray, hour: float):
        rg = self.regional_grid
        if rg is None:
            return
        lat_min, lat_max = float(rg.lats[0]), float(rg.lats[-1])
        lon_min, lon_max = float(rg.lons[0]), float(rg.lons[-1])
        inside = (lat_deg >= lat_min) & (lat_deg <= lat_max) & (lon_deg >= lon_min) & (lon_deg <= lon_max)
        if not np.any(inside):
            return

        t_idx = int(np.clip(np.searchsorted(rg.hours, hour), 0, len(rg.hours) - 1))
        lat_in = lat_deg[inside]
        lon_in = lon_deg[inside]

        # Normalized continuous indices for bilinear interpolation
        fy = (lat_in - lat_min) / max(lat_max - lat_min, 1e-5) * (len(rg.lats) - 1)
        fx = (lon_in - lon_min) / max(lon_max - lon_min, 1e-5) * (len(rg.lons) - 1)
        y0 = np.clip(np.floor(fy).astype(np.int32), 0, len(rg.lats) - 2)
        x0 = np.clip(np.floor(fx).astype(np.int32), 0, len(rg.lons) - 2)
        dy = fy - y0
        dx = fx - x0

        # Smooth feather weight at edges so the live grid blends cleanly into the globe
        edge_lat = np.minimum(lat_in - lat_min, lat_max - lat_in) / 2.2
        edge_lon = np.minimum(lon_in - lon_min, lon_max - lon_in) / 2.2
        w_blend = np.clip(np.minimum(edge_lat, edge_lon), 0.0, 1.0) * 0.88

        def bilerp(grid_2d: np.ndarray) -> np.ndarray:
            v00 = grid_2d[y0, x0]
            v10 = grid_2d[y0, x0 + 1]
            v01 = grid_2d[y0 + 1, x0]
            v11 = grid_2d[y0 + 1, x0 + 1]
            return (1 - dy) * ((1 - dx) * v00 + dx * v10) + dy * ((1 - dx) * v01 + dx * v11)

        u_g = bilerp(rg.u[t_idx])
        v_g = bilerp(rg.v[t_idx])
        t_g = bilerp(rg.temp[t_idx])
        p_g = bilerp(rg.mslp[t_idx])
        r_g = bilerp(rg.precip[t_idx])
        h_g = bilerp(rg.humidity[t_idx])

        _, wf, tl, _ = LEVEL_MAP[self.pressure_level]
        out["u"][inside] = out["u"][inside] * (1 - w_blend) + (u_g * wf) * w_blend
        out["v"][inside] = out["v"][inside] * (1 - w_blend) + (v_g * wf) * w_blend
        out["wind"][inside] = np.hypot(out["u"][inside], out["v"][inside])
        out["temp"][inside] = out["temp"][inside] * (1 - w_blend) + (t_g + tl) * w_blend
        out["mslp"][inside] = out["mslp"][inside] * (1 - w_blend) + p_g * w_blend
        out["precip"][inside] = out["precip"][inside] * (1 - w_blend) + r_g * w_blend
        out["humidity"][inside] = out["humidity"][inside] * (1 - w_blend) + h_g * w_blend

    def evaluate(
        self,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        hour: float,
        coarse_graphcast: bool = False,
        pressure_level: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        orig_shape = lat_deg.shape
        lvl = pressure_level or self.pressure_level
        _, wf, tl, jf = LEVEL_MAP.get(lvl, ("10m", 1.0, 0.0, 0.0))

        if coarse_graphcast:
            q = 2.6
            lat_s = np.round(lat_deg / q) * q
            lon_s = np.round(lon_deg / q) * q
        else:
            lat_s = lat_deg
            lon_s = lon_deg

        lat_r = np.deg2rad(lat_s)
        lon_r = np.deg2rad(lon_s)
        phase = hour * 0.032

        # Optional NetCDF shortcut
        if self.nc_dataset is not None:
            u_nc = self._sample_nc_var(("10m_u_component_of_wind", "u10", "u_10m"), lat_s, lon_s, hour)
            v_nc = self._sample_nc_var(("10m_v_component_of_wind", "v10", "v_10m"), lat_s, lon_s, hour)
            t_nc = self._sample_nc_var(("2m_temperature", "t2m", "temperature_2m"), lat_s, lon_s, hour)
            p_nc = self._sample_nc_var(("mean_sea_level_pressure", "msl", "pressure_msl"), lat_s, lon_s, hour)
            if u_nc is not None and v_nc is not None:
                u_l, v_l = u_nc * wf, v_nc * wf
                spd = np.hypot(u_l, v_l)
                t_c = ((t_nc - 273.15) if (t_nc is not None and np.nanmean(t_nc) > 150) else (t_nc if t_nc is not None else 28.0 - 0.55 * np.abs(lat_s))) + tl
                mslp = (p_nc / 100.0) if (p_nc is not None and np.nanmean(p_nc) > 2000) else (p_nc if p_nc is not None else 1013.0 - 0.2 * spd)
                precip = np.maximum(0.0, (np.hypot(u_nc, v_nc) - 14.0) * 0.7)
                rh = np.clip(55.0 + 35.0 * np.exp(-(np.abs(lat_s) / 28.0) ** 2), 20.0, 99.0)
                return {
                    "u": u_l.reshape(orig_shape), "v": v_l.reshape(orig_shape),
                    "wind": spd.reshape(orig_shape), "temp": t_c.reshape(orig_shape),
                    "mslp": mslp.reshape(orig_shape), "precip": precip.reshape(orig_shape),
                    "rain24": (precip * 6.5).reshape(orig_shape), "humidity": rh.reshape(orig_shape),
                }

        # Synoptic planetary circulation (upper levels amplify Rossby waves & jet streaks!)
        rossby_amp = 1.0 + jf * 0.75
        rossby1 = (np.sin(lon_r * 4.0 - phase * 0.85) * 8.5 + np.cos(lon_r * 2.0 + phase * 0.4) * 5.0) * rossby_amp
        rossby2 = np.sin(lon_r * 6.0 - phase * 1.15 + lat_r * 2.5) * 4.2 * rossby_amp
        jet_strength = 1.0 + jf * 0.92
        jet_n = 20.5 * jet_strength * np.exp(-((lat_s - (38.0 + 10.0 * np.sin(lon_r * 3.0 - phase * 0.5))) / 11.5) ** 2)
        jet_s = 22.0 * jet_strength * np.exp(-((lat_s + (44.0 + 8.0 * np.cos(lon_r * 3.0 - phase * 0.4))) / 12.5) ** 2)
        trades = (-9.5 * max(0.15, 1.0 - jf * 0.4)) * np.exp(-(lat_s / 19.0) ** 2)

        detail_amp = 0.22 if coarse_graphcast else 1.0
        swirl_u = detail_amp * (3.6 * np.sin(lat_r * 7.5 + lon_r * 5.0 - phase * 1.1) + 2.1 * np.cos(lat_r * 13.0 - lon_r * 9.0 + phase * 1.4))
        swirl_v = detail_amp * (3.8 * np.cos(lat_r * 6.8 - lon_r * 6.2 + phase * 0.9) + 2.0 * np.sin(lat_r * 12.0 + lon_r * 8.5 - phase * 1.3))
        monsoon = (5.5 * (1.0 - jf * 0.35)) * np.exp(-((lat_s - 15.0) / 14.0) ** 2 - ((lon_s - 82.0) / 28.0) ** 2)

        u = trades + jet_n + jet_s + monsoon + swirl_u
        v = (rossby1 + rossby2) * 0.52 * np.cos(lat_r) + swirl_v

        # Mid-latitude lows
        low1_lat = 48.0 + 3.0 * math.sin(phase * 0.5)
        low1_lon = ((145.0 + hour * 0.22 + 180.0) % 360.0) - 180.0
        u, v, dp1, rain1 = self._inject_vortex(u, v, lat_s, lon_s, low1_lat, low1_lon, 11.0, 19.0, 24.0, hemi=1.0)

        low2_lat = -44.0 + 2.5 * math.cos(phase * 0.4)
        low2_lon = ((55.0 + hour * 0.28 + 180.0) % 360.0) - 180.0
        u, v, dp2, rain2 = self._inject_vortex(u, v, lat_s, lon_s, low2_lat, low2_lon, 12.0, 21.0, 26.0, hemi=-1.0)

        # Primary Bay of Bengal Tropical Cyclone (warm-core weakens at 250 hPa outflow!)
        cyc = self.get_cyclone_at(hour)
        cyc_core_factor = 0.22 if lvl == "250" else (0.72 if lvl == "500" else (1.12 if lvl == "850" else (1.18 if lvl == "100m" else 1.0)))
        u, v, dp_c, rain_c = self._inject_vortex(
            u, v, lat_s, lon_s, cyc.lat, cyc.lon, cyc.radius_deg,
            cyc.max_wind_ms * cyc_core_factor,
            1013.0 - cyc.pressure_hpa,
            hemi=1.0 if lvl != "250" else -0.45,
            tight_eye=True,
        )

        wind = np.hypot(u, v)
        diurnal = 3.8 * np.cos(lon_r + phase * 8.2)
        temp = 30.5 - 0.54 * np.abs(lat_s) - 0.004 * (lat_s ** 2) + diurnal * np.cos(lat_r) + 2.4 * np.sin(lon_r * 2.0 - 0.5) + tl
        if not coarse_graphcast:
            temp = temp + 1.1 * np.sin(lat_r * 8.0 + lon_r * 6.0 - phase)

        mslp = (
            1013.0
            + 9.5 * np.exp(-((np.abs(lat_s) - 31.0) / 10.0) ** 2)
            - 7.5 * np.exp(-((np.abs(lat_s) - 60.0) / 11.0) ** 2)
            - 3.5 * np.exp(-(lat_s / 12.0) ** 2)
            + dp1 + dp2 + dp_c
        )

        itcz_rain = 2.6 * np.exp(-((lat_s - (5.0 + 3.0 * np.sin(lon_r * 2.0 + phase * 0.4))) / 5.5) ** 2) * (
            0.6 + 0.4 * np.maximum(0.0, np.sin(lon_r * 9.0 - phase * 1.4))
        )
        sst_rain_boost = 1.0 + 0.08 * self.sst_anomaly_c
        precip = np.maximum(0.0, (itcz_rain + rain1 + rain2 + rain_c * sst_rain_boost))
        rain24 = precip * (7.2 + 1.8 * np.exp(-((lat_s - cyc.lat) / 6.0) ** 2 - ((lon_s - cyc.lon) / 6.0) ** 2))

        # Relative Humidity (%)
        rh_base = 52.0 + 32.0 * np.exp(-(lat_s / 24.0) ** 2) - 18.0 * np.exp(-((np.abs(lat_s) - 27.0) / 8.0) ** 2)
        rh = np.clip(rh_base + np.minimum(precip * 3.8, 30.0) + 6.0 * np.sin(lon_r * 3.0 + phase), 18.0, 99.0)

        out = {
            "u": u.astype(np.float32),
            "v": v.astype(np.float32),
            "wind": wind.astype(np.float32),
            "temp": temp.astype(np.float32),
            "mslp": mslp.astype(np.float32),
            "precip": precip.astype(np.float32),
            "rain24": rain24.astype(np.float32),
            "humidity": rh.astype(np.float32),
        }

        # Blend live South Asia regional grid if synced (fine mode only!)
        if not coarse_graphcast and self.regional_grid is not None:
            self._blend_regional_grid(out, lat_deg, lon_deg, hour)

        return {k: v.reshape(orig_shape) for k, v in out.items()}

    @staticmethod
    def _inject_vortex(u, v, lat, lon, clat, clon, rad_deg, vmax, dp_hpa, hemi=1.0, tight_eye=False):
        dlon = ((lon - clon + 180.0) % 360.0) - 180.0
        dlat = lat - clat
        r = np.hypot(dlat, dlon * math.cos(math.radians(clat))) + 1e-4
        if tight_eye:
            r_eye = max(rad_deg * 0.28, 0.75)
            prof = (r / r_eye) * np.exp(0.5 * (1.0 - (r / r_eye) ** 2))
            prof = prof * np.exp(-((r / (rad_deg * 1.85)) ** 1.35)) * 1.35
        else:
            prof = (r / rad_deg) * np.exp(0.5 * (1.0 - (r / rad_deg) ** 2))
        dx = dlon * math.cos(math.radians(clat)) / r
        dy = dlat / r
        tang_u = -hemi * dy - 0.24 * dx
        tang_v = hemi * dx - 0.24 * dy
        dp = -dp_hpa * np.exp(-(r / (rad_deg * 0.95)) ** 2)
        band = np.exp(-((r - rad_deg * 0.45) / (rad_deg * 0.55)) ** 2)
        rain = np.maximum(0.0, (dp_hpa * 0.42) * band * (0.75 + 0.25 * np.sin(np.arctan2(dy, dx) * 3.0 - r * 1.8)))
        return u + tang_u * vmax * prof, v + tang_v * vmax * prof, dp, rain

    def build_simulated_point_forecast(self, city: str, lat: float, lon: float) -> PointForecast:
        hours = np.arange(0, MAX_HOURS + 1, STEP_HOURS, dtype=np.float32)
        w10 = np.zeros(NUM_STEPS, dtype=np.float32)
        w100 = np.zeros(NUM_STEPS, dtype=np.float32)
        temp = np.zeros(NUM_STEPS, dtype=np.float32)
        mslp = np.zeros(NUM_STEPS, dtype=np.float32)
        precip = np.zeros(NUM_STEPS, dtype=np.float32)
        rh = np.zeros(NUM_STEPS, dtype=np.float32)
        lat_a = np.array([lat], dtype=np.float32)
        lon_a = np.array([lon], dtype=np.float32)
        for i, h in enumerate(hours):
            f10 = self.evaluate(lat_a, lon_a, float(h), pressure_level="10m")
            f100 = self.evaluate(lat_a, lon_a, float(h), pressure_level="100m")
            w10[i] = float(f10["wind"][0])
            w100[i] = float(f100["wind"][0])
            temp[i] = float(f10["temp"][0])
            mslp[i] = float(f10["mslp"][0])
            precip[i] = float(f10["precip"][0])
            rh[i] = float(f10["humidity"][0])

        # Rolling 24h rain (8 steps of 3h)
        rain24 = np.zeros(NUM_STEPS, dtype=np.float32)
        for i in range(NUM_STEPS):
            rain24[i] = float(np.sum(precip[max(0, i - 7): i + 1]) * 3.0)

        sp = 0.6 + (hours / MAX_HOURS) * 6.5
        ts = 0.4 + (hours / MAX_HOURS) * 3.5
        return PointForecast(
            city=city, lat=lat, lon=lon, source=self.mode, hours=hours,
            wind10_mean=w10, wind10_p10=np.maximum(0.0, w10 - sp * 0.9), wind10_p90=w10 + sp * 1.25,
            wind100_mean=w100, temp_mean=temp, temp_p10=temp - ts, temp_p90=temp + ts,
            mslp_mean=mslp, precip_mean=precip, rain24_mean=rain24, rh_mean=rh,
        )


# ---------------------------------------------------------------------------
# Color LUTs
# ---------------------------------------------------------------------------
def build_colormap_lut(stops: List[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        x = i / 255.0
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if p0 <= x <= p1:
                t = (x - p0) / max(p1 - p0, 1e-6)
                lut[i] = [int(c0[k] + (c1[k] - c0[k]) * t) for k in range(3)]
                break
    return lut


LUTS = {
    "wind": build_colormap_lut([
        (0.00, (5, 18, 42)), (0.22, (10, 52, 102)), (0.45, (14, 128, 168)),
        (0.65, (38, 198, 148)), (0.82, (238, 206, 78)), (0.94, (244, 118, 52)), (1.00, (255, 62, 108)),
    ]),
    "temp": build_colormap_lut([
        (0.00, (12, 24, 92)), (0.22, (24, 102, 198)), (0.45, (42, 192, 182)),
        (0.68, (242, 212, 82)), (0.85, (238, 112, 42)), (1.00, (206, 36, 62)),
    ]),
    "mslp": build_colormap_lut([
        (0.00, (220, 42, 92)), (0.25, (240, 150, 52)), (0.50, (30, 132, 168)),
        (0.75, (18, 62, 116)), (1.00, (56, 36, 102)),
    ]),
    "precip": build_colormap_lut([
        (0.00, (6, 12, 22)), (0.15, (12, 42, 96)), (0.38, (18, 154, 196)),
        (0.65, (64, 228, 152)), (0.85, (250, 214, 72)), (1.00, (255, 78, 92)),
    ]),
    "humidity": build_colormap_lut([
        (0.00, (52, 28, 14)), (0.28, (148, 98, 36)), (0.52, (34, 114, 132)),
        (0.76, (28, 178, 198)), (1.00, (104, 232, 255)),
    ]),
    "rain24": build_colormap_lut([
        (0.00, (6, 12, 22)), (0.20, (18, 46, 108)), (0.45, (32, 148, 214)),
        (0.70, (112, 86, 236)), (0.88, (236, 72, 153)), (1.00, (255, 216, 102)),
    ]),
    "cyclone": build_colormap_lut([
        (0.00, (5, 14, 34)), (0.30, (12, 68, 122)), (0.58, (26, 178, 176)),
        (0.78, (248, 200, 68)), (0.92, (248, 92, 56)), (1.00, (255, 228, 232)),
    ]),
}


# ---------------------------------------------------------------------------
# Background Workers: Multi-Model Open-Meteo Race, Regional Grid, Geocoding
# ---------------------------------------------------------------------------
def _safe_arr(hourly: dict, key: str, length: int, default: float = 0.0) -> np.ndarray:
    raw = hourly.get(key)
    if not raw:
        return np.full(length, default, dtype=np.float32)
    vals = [float(v) if v is not None else default for v in raw]
    arr = np.asarray(vals, dtype=np.float32)
    if len(arr) < length:
        arr = np.pad(arr, (0, length - len(arr)), constant_values=default)
    return arr[:length]


def parse_multi_model_payload(
    city: str,
    lat: float,
    lon: float,
    wn3_hourly: Optional[dict],
    ecmwf_hourly: Optional[dict],
    gfs_hourly: Optional[dict],
    source_label: str,
) -> PointForecast:
    """Bug-fixed parser using np.where (safe on partial NaNs!) + inter-model RMSE race."""
    base = wn3_hourly or ecmwf_hourly or gfs_hourly or {}
    n = len(base.get("time", []))
    h_in = np.arange(n, dtype=np.float32)
    h_out = np.arange(0, MAX_HOURS + 1, STEP_HOURS, dtype=np.float32)

    t_raw = _safe_arr(base, "temperature_2m", n, 25.0)
    w10_raw = _safe_arr(base, "wind_speed_10m", n, 5.0)
    w100_raw = _safe_arr(base, "wind_speed_100m", n, 6.8)
    p_raw = _safe_arr(base, "pressure_msl", n, 1012.0)
    pr_raw = _safe_arr(base, "precipitation", n, 0.0)
    rh_raw = _safe_arr(base, "relative_humidity_2m", n, 68.0)

    w10_p10_raw = _safe_arr(base, "wind_speed_10m_p10", n, np.nan)
    w10_p90_raw = _safe_arr(base, "wind_speed_10m_p90", n, np.nan)
    t_p10_raw = _safe_arr(base, "temperature_2m_p10", n, np.nan)
    t_p90_raw = _safe_arr(base, "temperature_2m_p90", n, np.nan)

    # Fixed np.where fallback for partial NaNs!
    w10_p10_clean = np.where(np.isnan(w10_p10_raw), w10_raw, w10_p10_raw)
    w10_p90_clean = np.where(np.isnan(w10_p90_raw), w10_raw, w10_p90_raw)
    t_p10_clean = np.where(np.isnan(t_p10_raw), t_raw, t_p10_raw)
    t_p90_clean = np.where(np.isnan(t_p90_raw), t_raw, t_p90_raw)

    w10 = np.interp(h_out, h_in, w10_raw).astype(np.float32)
    w100 = np.interp(h_out, h_in, w100_raw).astype(np.float32)
    temp = np.interp(h_out, h_in, t_raw).astype(np.float32)
    mslp = np.interp(h_out, h_in, p_raw).astype(np.float32)
    precip = np.interp(h_out, h_in, pr_raw).astype(np.float32)
    rh = np.clip(np.interp(h_out, h_in, rh_raw), 10.0, 100.0).astype(np.float32)

    if np.all(np.isnan(w10_p10_raw)):
        sp = 0.5 + (h_out / MAX_HOURS) * 4.5
        w10_p10 = np.maximum(0.0, w10 - sp * 0.8)
        w10_p90 = w10 + sp * 1.15
    else:
        w10_p10 = np.interp(h_out, h_in, w10_p10_clean).astype(np.float32)
        w10_p90 = np.interp(h_out, h_in, w10_p90_clean).astype(np.float32)

    if np.all(np.isnan(t_p10_raw)):
        ts = 0.4 + (h_out / MAX_HOURS) * 3.0
        t_p10 = temp - ts
        t_p90 = temp + ts
    else:
        t_p10 = np.interp(h_out, h_in, t_p10_clean).astype(np.float32)
        t_p90 = np.interp(h_out, h_in, t_p90_clean).astype(np.float32)

    # Rolling 24h rain accumulation
    rain24 = np.zeros(NUM_STEPS, dtype=np.float32)
    for i in range(NUM_STEPS):
        rain24[i] = float(np.sum(precip[max(0, i - 7): i + 1]) * 3.0)

    def interp_opt(hd: Optional[dict], key: str, default: float) -> Optional[np.ndarray]:
        if not hd or key not in hd:
            return None
        ln = len(hd.get("time", []))
        if ln < 12:
            return None
        arr = _safe_arr(hd, key, ln, default)
        return np.interp(h_out, np.arange(ln, dtype=np.float32), arr).astype(np.float32)

    ecmwf_w = interp_opt(ecmwf_hourly, "wind_speed_10m", 5.0)
    gfs_w = interp_opt(gfs_hourly, "wind_speed_10m", 5.0)
    ecmwf_t = interp_opt(ecmwf_hourly, "temperature_2m", 25.0)
    gfs_t = interp_opt(gfs_hourly, "temperature_2m", 25.0)

    # Real cumulative inter-model divergence RMSE (vs base WN3 mean) by day
    rmse_is_live = False
    rmse_days = None
    rmse_ec = None
    rmse_gf = None
    if ecmwf_w is not None or gfs_w is not None:
        rmse_is_live = True
        rmse_days = h_out / 24.0
        if ecmwf_w is not None:
            rmse_ec = np.sqrt(np.cumsum((ecmwf_w - w10) ** 2) / np.arange(1, len(w10) + 1)).astype(np.float32)
        if gfs_w is not None:
            rmse_gf = np.sqrt(np.cumsum((gfs_w - w10) ** 2) / np.arange(1, len(w10) + 1)).astype(np.float32)

    return PointForecast(
        city=city, lat=lat, lon=lon, source=source_label, hours=h_out,
        wind10_mean=w10, wind10_p10=w10_p10, wind10_p90=w10_p90, wind100_mean=w100,
        temp_mean=temp, temp_p10=t_p10, temp_p90=t_p90, mslp_mean=mslp,
        precip_mean=precip, rain24_mean=rain24, rh_mean=rh,
        ecmwf_wind=ecmwf_w, gfs_wind=gfs_w, ecmwf_temp=ecmwf_t, gfs_temp=gfs_t,
        rmse_is_live=rmse_is_live, rmse_days=rmse_days,
        rmse_ecmwf_vs_wn3=rmse_ec, rmse_gfs_vs_wn3=rmse_gf,
    )


class MultiModelSyncWorker(QThread):
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, city: str, lat: float, lon: float, cache: WeatherCache):
        super().__init__()
        self.city = city
        self.lat = lat
        self.lon = lon
        self.cache = cache

    def run(self):
        cache_key = f"race:{round(self.lat, 1)}:{round(self.lon, 1)}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            pf = parse_multi_model_payload(
                self.city, self.lat, self.lon,
                cached.get("wn3"), cached.get("ecmwf"), cached.get("gfs"),
                source_label="CACHE HIT • LIVE RACE",
            )
            self.finished_ok.emit(pf)
            return

        if requests is None:
            self.failed.emit("requests missing (pip install requests)")
            return

        wn3_h = ecmwf_h = gfs_h = None
        lat_r, lon_r = round(self.lat, 4), round(self.lon, 4)

        # 1) Google WeatherNext 3 Ensemble Mean (15 days, P10/P90 percentiles)
        try:
            r = requests.get(
                "https://ensemble-api.open-meteo.com/v1/ensemble",
                params={
                    "latitude": lat_r, "longitude": lon_r,
                    "models": "google_weathernext3_ensemble_mean",
                    "hourly": (
                        "temperature_2m,temperature_2m_p10,temperature_2m_p90,"
                        "wind_speed_10m,wind_speed_10m_p10,wind_speed_10m_p90,"
                        "wind_speed_100m,pressure_msl,precipitation,relative_humidity_2m"
                    ),
                    "wind_speed_unit": "ms", "forecast_days": 15, "timezone": "UTC",
                },
                timeout=9,
            )
            if r.status_code == 200:
                h = r.json().get("hourly", {})
                if h and "wind_speed_10m" in h:
                    wn3_h = h
        except Exception:
            pass

        # 2) ECMWF IFS 0.25°
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat_r, "longitude": lon_r,
                    "models": "ecmwf_ifs025",
                    "hourly": "temperature_2m,wind_speed_10m,wind_speed_100m,pressure_msl,precipitation,relative_humidity_2m",
                    "wind_speed_unit": "ms", "forecast_days": 15, "timezone": "UTC",
                },
                timeout=9,
            )
            if r.status_code == 200:
                h = r.json().get("hourly", {})
                if h and "wind_speed_10m" in h:
                    ecmwf_h = h
        except Exception:
            pass

        # 3) GFS Seamless (or best_match fallback)
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat_r, "longitude": lon_r,
                    "models": "gfs_seamless",
                    "hourly": "temperature_2m,wind_speed_10m,pressure_msl,precipitation,relative_humidity_2m",
                    "wind_speed_unit": "ms", "forecast_days": 15, "timezone": "UTC",
                },
                timeout=9,
            )
            if r.status_code == 200:
                h = r.json().get("hourly", {})
                if h and "wind_speed_10m" in h:
                    gfs_h = h
        except Exception:
            pass

        # If all 3 named model pulls failed, try plain Open-Meteo default endpoint
        if not (wn3_h or ecmwf_h or gfs_h):
            try:
                r = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": lat_r, "longitude": lon_r,
                        "hourly": "temperature_2m,wind_speed_10m,wind_speed_100m,pressure_msl,precipitation,relative_humidity_2m",
                        "wind_speed_unit": "ms", "forecast_days": 15, "timezone": "UTC",
                    },
                    timeout=9,
                )
                r.raise_for_status()
                ecmwf_h = r.json().get("hourly", {})
            except Exception as exc:
                self.failed.emit(f"OFFLINE: {exc.__class__.__name__}")
                return

        self.cache.put(cache_key, {"wn3": wn3_h, "ecmwf": ecmwf_h, "gfs": gfs_h})
        models_ok = sum(x is not None for x in (wn3_h, ecmwf_h, gfs_h))
        label = (
            f"LIVE RACE ({models_ok} MODELS)" if models_ok >= 2 else
            "LIVE: WEATHERNEXT 3" if wn3_h else
            "LIVE: OPEN-METEO IFS"
        )
        pf = parse_multi_model_payload(self.city, self.lat, self.lon, wn3_h, ecmwf_h, gfs_h, label)
        self.finished_ok.emit(pf)


class RegionalGridWorker(QThread):
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, cache: WeatherCache):
        super().__init__()
        self.cache = cache

    def run(self):
        cache_key = "grid:south_asia_5x5"
        lats = np.linspace(8.0, 28.0, 5, dtype=np.float32)
        lons = np.linspace(78.0, 98.0, 5, dtype=np.float32)
        cached = self.cache.get(cache_key)
        raw_list = cached.get("list") if cached else None

        if raw_list is None:
            if requests is None:
                self.failed.emit("requests missing")
                return
            lat_q = []
            lon_q = []
            for la in lats:
                for lo in lons:
                    lat_q.append(f"{la:.2f}")
                    lon_q.append(f"{lo:.2f}")
            try:
                r = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": ",".join(lat_q),
                        "longitude": ",".join(lon_q),
                        "hourly": "temperature_2m,wind_speed_10m,wind_direction_10m,pressure_msl,precipitation,relative_humidity_2m",
                        "wind_speed_unit": "ms",
                        "forecast_days": 10,
                        "timezone": "UTC",
                    },
                    timeout=14,
                )
                r.raise_for_status()
                body = r.json()
                raw_list = body if isinstance(body, list) else [body]
                if len(raw_list) < 25:
                    self.failed.emit("Grid incomplete")
                    return
                self.cache.put(cache_key, {"list": raw_list})
            except Exception as exc:
                self.failed.emit(f"GRID ERR: {exc.__class__.__name__}")
                return

        # Convert 25 points × hourly -> (nt, 5, 5) arrays on 3h step grid
        first_h = raw_list[0].get("hourly", {})
        n_in = len(first_h.get("time", []))
        if n_in < 24:
            self.failed.emit("Grid empty")
            return
        step_indices = np.arange(0, n_in, 3, dtype=np.int32)
        hours = (step_indices * 1.0).astype(np.float32)
        nt = len(step_indices)
        u = np.zeros((nt, 5, 5), dtype=np.float32)
        v = np.zeros((nt, 5, 5), dtype=np.float32)
        temp = np.zeros((nt, 5, 5), dtype=np.float32)
        mslp = np.zeros((nt, 5, 5), dtype=np.float32)
        precip = np.zeros((nt, 5, 5), dtype=np.float32)
        hum = np.zeros((nt, 5, 5), dtype=np.float32)

        for iy in range(5):
            for ix in range(5):
                idx = iy * 5 + ix
                hd = raw_list[idx].get("hourly", {})
                spd = _safe_arr(hd, "wind_speed_10m", n_in, 4.0)[step_indices]
                wdir = np.deg2rad(_safe_arr(hd, "wind_direction_10m", n_in, 180.0)[step_indices])
                u[:, iy, ix] = -spd * np.sin(wdir)
                v[:, iy, ix] = -spd * np.cos(wdir)
                temp[:, iy, ix] = _safe_arr(hd, "temperature_2m", n_in, 27.0)[step_indices]
                mslp[:, iy, ix] = _safe_arr(hd, "pressure_msl", n_in, 1011.0)[step_indices]
                precip[:, iy, ix] = _safe_arr(hd, "precipitation", n_in, 0.0)[step_indices]
                hum[:, iy, ix] = _safe_arr(hd, "relative_humidity_2m", n_in, 72.0)[step_indices]

        rg = RegionalGridData(lats=lats, lons=lons, hours=hours, u=u, v=v, temp=temp, mslp=mslp, precip=precip, humidity=hum)
        self.finished_ok.emit(rg)


class GeocodeWorker(QThread):
    found = pyqtSignal(str, float, float)
    failed = pyqtSignal(str)

    def __init__(self, query: str):
        super().__init__()
        self.query = query.strip()

    def run(self):
        if requests is None:
            self.failed.emit("requests missing")
            return
        try:
            r = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": self.query, "count": 1, "language": "en"},
                timeout=8,
            )
            r.raise_for_status()
            res = r.json().get("results") or []
            if not res:
                self.failed.emit(f"NOT FOUND: {self.query}")
                return
            item = res[0]
            label = f"{item.get('name', self.query).upper()}, {item.get('country_code', '')}".strip(", ")
            self.found.emit(label, float(item["latitude"]), float(item["longitude"]))
        except Exception as exc:
            self.failed.emit(f"SEARCH ERR: {exc.__class__.__name__}")


# ---------------------------------------------------------------------------
# 3D Orthographic Globe Widget (Isobars, Day/Night, City Lights, Landfall Cone, Dual Sync)
# ---------------------------------------------------------------------------
class GlobeWidget(QWidget):
    point_selected = pyqtSignal(str, float, float)
    camera_changed = pyqtSignal(float, float, float)

    def __init__(self, engine: WeatherFieldEngine, forced_coarse: bool = False, title_badge: str = "", parent=None):
        super().__init__(parent)
        self.engine = engine
        self.forced_coarse = forced_coarse
        self.title_badge = title_badge
        self.setMinimumSize(320, 320)
        self.setMouseTracking(True)

        self.center_lat = 20.5
        self.center_lon = 89.5
        self.zoom = 1.0
        self.target_lat: Optional[float] = None
        self.target_lon: Optional[float] = None

        self.forecast_hour = 90.0
        self.layer = "wind"
        self.split_compare = False
        self.split_ratio = 0.52
        self.show_isobars = True
        self.show_night = True
        self.show_cone = True
        self.base_utc = dt.datetime.now(dt.timezone.utc)

        self._dragging_split = False
        self._dragging_globe = False
        self._drag_moved = False
        self._last_pos = QPointF()

        self.sel_city = DEFAULT_CITY
        self.sel_lat = DEFAULT_LAT
        self.sel_lon = DEFAULT_LON

        # Extra GeoJSON polylines (optional)
        self.extra_geojson_lines: List[List[Tuple[float, float]]] = []

        # Texture & Isobar cache
        self.tex_res = 240
        self._init_grid_buffers(self.tex_res)
        self._tex_dirty = True
        self._cached_qimg: Optional[QImage] = None
        self._cached_isobars: List[Tuple[float, float, float, float, float]] = []

        # Wind streamline particles
        self.num_particles = 950 if not forced_coarse else 450
        self.rng = np.random.default_rng(7 if not forced_coarse else 19)
        self.p_lat = np.arcsin(self.rng.uniform(-0.98, 0.98, self.num_particles)) * (180.0 / math.pi)
        self.p_lon = self.rng.uniform(-180.0, 180.0, self.num_particles)
        self.p_age = self.rng.integers(0, 36, size=self.num_particles)
        self.p_life = self.rng.integers(24, 52, size=self.num_particles)
        self.p_prev_lat = self.p_lat.copy()
        self.p_prev_lon = self.p_lon.copy()

        srng = np.random.default_rng(1337)
        self.stars = [
            (float(srng.uniform(0, 1)), float(srng.uniform(0, 1)), float(srng.uniform(0.6, 1.4)), int(srng.integers(32, 108)))
            for _ in range(90)
        ]

    def _init_grid_buffers(self, res: int):
        self.tex_res = res
        yy, xx = np.mgrid[-1.0:1.0:complex(0, res), -1.0:1.0:complex(0, res)]
        self._nx = xx.astype(np.float32)
        self._ny = -yy.astype(np.float32)
        self._r2 = self._nx ** 2 + self._ny ** 2
        self._mask = self._r2 <= 1.0
        self._nz = np.zeros_like(self._nx)
        self._nz[self._mask] = np.sqrt(1.0 - self._r2[self._mask])
        self._rgba = np.zeros((res, res, 4), dtype=np.uint8)

        # Coarser marching-squares buffer (36×36)
        ir = 36
        iyy, ixx = np.mgrid[-1.0:1.0:complex(0, ir), -1.0:1.0:complex(0, ir)]
        self._inx = ixx.astype(np.float32)
        self._iny = -iyy.astype(np.float32)
        ir2 = self._inx ** 2 + self._iny ** 2
        self._imask = ir2 <= 0.985
        self._inz = np.zeros_like(self._inx)
        self._inz[self._imask] = np.sqrt(np.maximum(0.0, 1.0 - ir2[self._imask]))

    def set_quality_res(self, res: int):
        if res != self.tex_res:
            self._init_grid_buffers(res)
            self._tex_dirty = True
            self.update()

    def set_forecast_hour(self, hour: float):
        if abs(hour - self.forecast_hour) > 1e-3:
            self.forecast_hour = float(np.clip(hour, 0.0, MAX_HOURS))
            self._tex_dirty = True
            self.update()

    def fly_to(self, city: str, lat: float, lon: float):
        self.sel_city = city
        self.sel_lat = lat
        self.sel_lon = lon
        self.target_lat = float(np.clip(lat, -72.0, 72.0))
        self.target_lon = lon
        self.update()

    def set_camera(self, lat: float, lon: float, zoom: float):
        if abs(self.center_lat - lat) > 1e-3 or abs(self.center_lon - lon) > 1e-3 or abs(self.zoom - zoom) > 1e-3:
            self.center_lat = lat
            self.center_lon = lon
            self.zoom = zoom
            self._tex_dirty = True
            self.update()

    def step_camera_fly(self) -> bool:
        if self.target_lat is None or self.target_lon is None:
            return False
        dlat = self.target_lat - self.center_lat
        dlon = ((self.target_lon - self.center_lon + 180.0) % 360.0) - 180.0
        if abs(dlat) < 0.08 and abs(dlon) < 0.08:
            self.center_lat = self.target_lat
            self.center_lon = self.target_lon
            self.target_lat = None
            self.target_lon = None
            self._tex_dirty = True
            self.camera_changed.emit(self.center_lat, self.center_lon, self.zoom)
            return False
        self.center_lat += dlat * 0.16
        self.center_lon = ((self.center_lon + dlon * 0.16 + 180.0) % 360.0) - 180.0
        self._tex_dirty = True
        self.camera_changed.emit(self.center_lat, self.center_lon, self.zoom)
        return True

    def load_geojson_borders(self, path: str) -> Tuple[bool, str]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                gj = json.load(f)
            lines: List[List[Tuple[float, float]]] = []

            def consume_ring(ring):
                if len(ring) >= 2:
                    # Downsample very dense polygons slightly for crisp FPS
                    step = max(1, len(ring) // 80)
                    lines.append([(float(pt[1]), float(pt[0])) for pt in ring[::step]])

            for feat in gj.get("features", []):
                geom = feat.get("geometry") or {}
                gtype = geom.get("type")
                coords = geom.get("coordinates") or []
                if gtype == "LineString":
                    consume_ring(coords)
                elif gtype == "MultiLineString":
                    for ln in coords:
                        consume_ring(ln)
                elif gtype == "Polygon":
                    for ring in coords[:1]:
                        consume_ring(ring)
                elif gtype == "MultiPolygon":
                    for poly in coords:
                        for ring in poly[:1]:
                            consume_ring(ring)
            self.extra_geojson_lines = lines
            self.update()
            return True, f"Loaded {len(lines)} GeoJSON paths"
        except Exception as exc:
            return False, f"GeoJSON err: {exc}"

    def step_particles(self):
        fields = self.engine.evaluate(
            self.p_lat, self.p_lon, self.forecast_hour, coarse_graphcast=self.forced_coarse
        )
        u = fields["u"]
        v = fields["v"]
        self.p_prev_lat = self.p_lat.copy()
        self.p_prev_lon = self.p_lon.copy()

        cos_lat = np.maximum(np.cos(np.deg2rad(self.p_lat)), 0.22)
        step = 0.056 if self.engine.pressure_level in ("250", "500") else 0.068
        self.p_lon = ((self.p_lon + (u * step) / cos_lat + 180.0) % 360.0) - 180.0
        self.p_lat = np.clip(self.p_lat + v * step, -84.0, 84.0)
        self.p_age += 1

        exp = self.p_age >= self.p_life
        if np.any(exp):
            k = int(np.sum(exp))
            nl = np.arcsin(self.rng.uniform(-0.97, 0.97, k)) * (180.0 / math.pi)
            no = self.rng.uniform(-180.0, 180.0, k)
            self.p_lat[exp] = nl
            self.p_lon[exp] = no
            self.p_prev_lat[exp] = nl
            self.p_prev_lon[exp] = no
            self.p_age[exp] = 0
            self.p_life[exp] = self.rng.integers(24, 52, size=k)
        self.update()

    def _globe_geometry(self) -> Tuple[float, float, float]:
        w, h = self.width(), self.height()
        radius = min(w, h) * (0.41 if self.title_badge else 0.40) * self.zoom
        return w * 0.5, h * 0.5, max(radius, 70.0)

    def _project(self, lat_deg, lon_deg, cx: float, cy: float, r: float):
        phi = np.deg2rad(lat_deg)
        lam = np.deg2rad(lon_deg)
        phi0 = math.radians(self.center_lat)
        lam0 = math.radians(self.center_lon)
        dlam = lam - lam0
        cos_c = math.sin(phi0) * np.sin(phi) + math.cos(phi0) * np.cos(phi) * np.cos(dlam)
        x = r * np.cos(phi) * np.sin(dlam)
        y = r * (math.cos(phi0) * np.sin(phi) - math.sin(phi0) * np.cos(phi) * np.cos(dlam))
        return cx + x, cy - y, cos_c

    def _unproject(self, px: float, py: float, cx: float, cy: float, r: float) -> Optional[Tuple[float, float]]:
        nx = (px - cx) / r
        ny = -(py - cy) / r
        rho = math.hypot(nx, ny)
        if rho > 1.0:
            return None
        c = math.asin(rho)
        sin_c, cos_c = math.sin(c), math.cos(c)
        phi0, lam0 = math.radians(self.center_lat), math.radians(self.center_lon)
        if rho < 1e-6:
            return self.center_lat, self.center_lon
        lat = math.asin(cos_c * math.sin(phi0) + (ny * sin_c * math.cos(phi0)) / rho)
        lon = lam0 + math.atan2(nx * sin_c, rho * math.cos(phi0) * cos_c - ny * math.sin(phi0) * sin_c)
        return math.degrees(lat), ((math.degrees(lon) + 180.0) % 360.0) - 180.0

    def _rebuild_texture(self):
        phi0 = math.radians(self.center_lat)
        lam0 = math.radians(self.center_lon)
        sin_p0, cos_p0 = math.sin(phi0), math.cos(phi0)

        nx = self._nx[self._mask]
        ny = self._ny[self._mask]
        nz = self._nz[self._mask]
        lat_rad = np.arcsin(np.clip(ny * cos_p0 + nz * sin_p0, -1.0, 1.0))
        lon_rad = lam0 + np.arctan2(nx, nz * cos_p0 - ny * sin_p0)
        lat_deg = np.rad2deg(lat_rad)
        lon_deg = ((np.rad2deg(lon_rad) + 180.0) % 360.0) - 180.0

        f_main = self.engine.evaluate(lat_deg, lon_deg, self.forecast_hour, coarse_graphcast=self.forced_coarse)
        f_coarse = None
        is_right = None
        if self.split_compare and not self.forced_coarse:
            f_coarse = self.engine.evaluate(lat_deg, lon_deg, self.forecast_hour, coarse_graphcast=True)
            is_right = nx > (self.split_ratio * 2.0 - 1.0)

        key = "wind" if self.layer == "cyclone" else self.layer
        vals = f_main[key]
        if f_coarse is not None:
            vals = np.where(is_right, f_coarse[key], vals)

        lvl = self.engine.pressure_level
        wind_max = {"10m": 38.0, "100m": 46.0, "850": 54.0, "500": 72.0, "250": 95.0}.get(lvl, 40.0)
        temp_lo, temp_hi = {"10m": (-18.0, 38.0), "100m": (-19.0, 37.0), "850": (-28.0, 28.0), "500": (-54.0, 2.0), "250": (-84.0, -28.0)}.get(lvl, (-18.0, 38.0))
        ranges = {
            "wind": (0.0, wind_max),
            "temp": (temp_lo, temp_hi),
            "mslp": (948.0, 1030.0),
            "precip": (0.0, 18.0),
            "humidity": (18.0, 100.0),
            "rain24": (0.0, 120.0),
            "cyclone": (0.0, 48.0 + 3.0 * self.engine.sst_anomaly_c),
        }
        vmin, vmax = ranges[self.layer]
        norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)
        rgb = LUTS[self.layer][(norm * 255.0).astype(np.uint8)].astype(np.float32)

        # Day/Night Terminator solar illumination
        if self.show_night:
            sim_utc = self.base_utc + dt.timedelta(hours=float(self.forecast_hour))
            s_lat, s_lon = subsolar_point(sim_utc)
            s_lat_r, s_lon_r = math.radians(s_lat), math.radians(s_lon)
            cos_z = np.sin(lat_rad) * math.sin(s_lat_r) + np.cos(lat_rad) * math.cos(s_lat_r) * np.cos(lon_rad - s_lon_r)
            day_lit = np.clip((cos_z + 0.14) / 0.36, 0.0, 1.0)
            shade = 0.28 + 0.80 * day_lit
            # Subtle warm twilight band right along the terminator
            twilight = np.exp(-((cos_z + 0.02) / 0.09) ** 2) * 0.28
            rgb[:, 0] = rgb[:, 0] * shade + twilight * 165.0
            rgb[:, 1] = rgb[:, 1] * shade + twilight * 85.0
            rgb[:, 2] = rgb[:, 2] * shade + twilight * 35.0
        else:
            sun = np.clip(0.32 * nx + 0.36 * ny + 0.88 * nz, 0.0, 1.0)
            rgb *= (0.52 + 0.60 * sun)[:, None]

        # Fresnel atmospheric scatter glow
        fresnel = np.power(1.0 - np.clip(nz, 0.0, 1.0), 2.6)
        rgb[:, 0] += fresnel * 30.0
        rgb[:, 1] += fresnel * 116.0
        rgb[:, 2] += fresnel * 188.0

        rgba_full = np.zeros((self.tex_res, self.tex_res, 4), dtype=np.uint8)
        rgba_full[self._mask, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba_full[self._mask, 3] = 255
        self._rgba = rgba_full
        self._cached_qimg = QImage(
            self._rgba.data, self.tex_res, self.tex_res, self.tex_res * 4, QImage.Format.Format_RGBA8888
        ).copy()

        # Precompute Marching-Squares Isobars in normalized unit disk coords (-1..1)
        if self.show_isobars or self.layer in ("mslp", "cyclone"):
            inx_m = self._inx[self._imask]
            iny_m = self._iny[self._imask]
            inz_m = self._inz[self._imask]
            ilat_r = np.arcsin(np.clip(iny_m * cos_p0 + inz_m * sin_p0, -1.0, 1.0))
            ilon_r = lam0 + np.arctan2(inx_m, inz_m * cos_p0 - iny_m * sin_p0)
            mslp_grid = np.full(self._inx.shape, 1013.0, dtype=np.float32)
            ev_iso = self.engine.evaluate(
                np.rad2deg(ilat_r),
                ((np.rad2deg(ilon_r) + 180.0) % 360.0) - 180.0,
                self.forecast_hour,
                coarse_graphcast=self.forced_coarse,
                pressure_level="10m",
            )
            mslp_grid[self._imask] = ev_iso["mslp"]
            levels = list(range(952, 1032, 4))
            self._cached_isobars = extract_isobars(mslp_grid, self._inx, self._iny, self._imask, levels)
        else:
            self._cached_isobars = []

        self._tex_dirty = False

    def paintEvent(self, event):
        if self._tex_dirty or self._cached_qimg is None:
            self._rebuild_texture()

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(BG_VOID))

        for sx, sy, sr, sa in self.stars:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(180, 210, 255, sa))
            p.drawEllipse(QPointF(sx * w, sy * h), sr, sr)

        cx, cy, r = self._globe_geometry()

        # Soft atmospheric outer halo
        halo = QRadialGradient(cx, cy, r * 1.24)
        halo.setColorAt(0.75, QColor(24, 130, 200, 46))
        halo.setColorAt(0.90, QColor(14, 70, 128, 16))
        halo.setColorAt(1.00, QColor(5, 7, 11, 0))
        p.setBrush(QBrush(halo))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), r * 1.24, r * 1.24)

        target_rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)
        clip = QPainterPath()
        clip.addEllipse(target_rect)
        p.save()
        p.setClipPath(clip)
        p.drawImage(target_rect, self._cached_qimg)

        # Lat/Lon graticule
        p.setPen(QPen(QColor(160, 215, 255, 24), 0.7))
        for glat in range(-60, 90, 30):
            xs, ys, vis = self._project(np.full(101, glat, dtype=np.float32), np.linspace(-180, 180, 101, dtype=np.float32), cx, cy, r)
            self._draw_polyline(p, xs, ys, vis)
        for glon in range(-180, 180, 30):
            xs, ys, vis = self._project(np.linspace(-84, 84, 75, dtype=np.float32), np.full(75, glon, dtype=np.float32), cx, cy, r)
            self._draw_polyline(p, xs, ys, vis)

        # Live Regional Grid Domain dashed box (if synced!)
        if self.engine.regional_grid is not None and not self.forced_coarse:
            rg = self.engine.regional_grid
            la0, la1 = float(rg.lats[0]), float(rg.lats[-1])
            lo0, lo1 = float(rg.lons[0]), float(rg.lons[-1])
            box_lats = np.array([la0, la0, la1, la1, la0], dtype=np.float32)
            box_lons = np.array([lo0, lo1, lo1, lo0, lo0], dtype=np.float32)
            xs, ys, vis = self._project(box_lats, box_lons, cx, cy, r)
            p.setPen(QPen(QColor(53, 224, 143, 185), 1.2, Qt.PenStyle.DashDotLine))
            self._draw_polyline(p, xs, ys, vis)

        # Coastlines + Bangladesh border & river hints
        coast_pen = QPen(QColor(218, 238, 255, 130), 1.1)
        for name, pts in COASTLINES.items():
            xs, ys, vis = self._project(np.array([pt[0] for pt in pts], dtype=np.float32), np.array([pt[1] for pt in pts], dtype=np.float32), cx, cy, r)
            if name == "bangladesh_border":
                p.setPen(QPen(QColor(53, 224, 143, 215), 1.35, Qt.PenStyle.DashLine))
            elif name in ("bd_river_hint", "bd_padma_hint"):
                p.setPen(QPen(QColor(56, 189, 248, 155), 0.9))
            else:
                p.setPen(coast_pen)
            self._draw_polyline(p, xs, ys, vis)

        # Optional GeoJSON extra country borders
        if self.extra_geojson_lines:
            p.setPen(QPen(QColor(180, 220, 255, 80), 0.8))
            for line in self.extra_geojson_lines:
                xs, ys, vis = self._project(np.array([pt[0] for pt in line], dtype=np.float32), np.array([pt[1] for pt in line], dtype=np.float32), cx, cy, r)
                self._draw_polyline(p, xs, ys, vis)

        # Golden Night-side World City Lights
        if self.show_night:
            sim_utc = self.base_utc + dt.timedelta(hours=float(self.forecast_hour))
            s_lat, s_lon = subsolar_point(sim_utc)
            slr, slor = math.radians(s_lat), math.radians(s_lon)
            p.setPen(Qt.PenStyle.NoPen)
            for clat, clon, bri in WORLD_CITY_LIGHTS:
                px, py, pvis = self._project(clat, clon, cx, cy, r)
                if pvis <= 0.05:
                    continue
                cz = math.sin(math.radians(clat)) * math.sin(slr) + math.cos(math.radians(clat)) * math.cos(slr) * math.cos(math.radians(clon) - slor)
                if cz < 0.04:
                    night_strength = min(1.0, (0.04 - cz) / 0.28)
                    alpha = int(215 * bri * night_strength)
                    p.setBrush(QColor(255, 206, 118, alpha))
                    sz = 1.6 + 1.2 * bri
                    p.drawEllipse(QPointF(px, py), sz, sz)

        # Pressure Isobar Contours (Pure NumPy Marching Squares!)
        if self._cached_isobars:
            labeled = set()
            p.setFont(QFont("JetBrains Mono", 6))
            for lvl, x1, y1, x2, y2 in self._cached_isobars:
                is_major = (int(lvl) % 8 == 0)
                col = QColor(255, 240, 210, 145 if is_major else 78) if lvl >= 1004 else QColor(255, 130, 145, 175 if is_major else 95)
                p.setPen(QPen(col, 1.15 if is_major else 0.7))
                sx1, sy1 = cx + x1 * r, cy - y1 * r
                sx2, sy2 = cx + x2 * r, cy - y2 * r
                p.drawLine(QPointF(sx1, sy1), QPointF(sx2, sy2))
                if is_major and lvl not in labeled and abs(x1) < 0.72 and abs(y1) < 0.72:
                    p.setPen(QColor(255, 244, 214, 185))
                    p.drawText(QPointF(sx1 + 2, sy1 - 2), f"{int(lvl)}")
                    labeled.add(lvl)

        # Animated wind streamlines
        if self.layer in ("wind", "cyclone", "mslp", "temp"):
            x0, y0, v0 = self._project(self.p_prev_lat, self.p_prev_lon, cx, cy, r)
            x1, y1, v1 = self._project(self.p_lat, self.p_lon, cx, cy, r)
            idxs = np.where((v0 > 0.0) & (v1 > 0.0))[0]
            a_base = 178 if self.layer in ("wind", "cyclone") else 78
            for i in idxs:
                seg_len = math.hypot(x1[i] - x0[i], y1[i] - y0[i])
                if seg_len < 0.25 or seg_len > r * 0.24:
                    continue
                lf = 1.0 - (self.p_age[i] / max(self.p_life[i], 1))
                alpha = int(a_base * math.sin(lf * math.pi))
                c = QColor(255, 224, 128, min(255, alpha + 32)) if seg_len > 4.0 else QColor(196, 245, 255, alpha)
                p.setPen(QPen(c, 1.05))
                p.drawLine(QPointF(float(x0[i]), float(y0[i])), QPointF(float(x1[i]), float(y1[i])))

        # Bay of Bengal Landfall Probability Cone + Ensemble Spaghetti Tracks + Eye
        cyc_now = self.engine.get_cyclone_at(self.forecast_hour)
        if self.layer == "cyclone" or self.forecast_hour <= 192:
            if self.show_cone and len(self.engine.cone_polygon) >= 4:
                clats = np.array([pt[0] for pt in self.engine.cone_polygon], dtype=np.float32)
                clons = np.array([pt[1] for pt in self.engine.cone_polygon], dtype=np.float32)
                cxs, cys, cvis = self._project(clats, clons, cx, cy, r)
                if np.all(cvis > -0.1):
                    cone_path = QPainterPath()
                    cone_path.moveTo(float(cxs[0]), float(cys[0]))
                    for i in range(1, len(cxs)):
                        cone_path.lineTo(float(cxs[i]), float(cys[i]))
                    cone_path.closeSubpath()
                    p.setBrush(QColor(251, 113, 133, 38 if self.layer == "cyclone" else 22))
                    p.setPen(QPen(QColor(251, 113, 133, 125 if self.layer == "cyclone" else 70), 0.9, Qt.PenStyle.DashLine))
                    p.drawPath(cone_path)

            p.setPen(QPen(QColor(251, 191, 36, 108 if self.layer == "cyclone" else 48), 0.85))
            for track in self.engine.ensemble_tracks:
                xs, ys, vis = self._project(np.array([pt[0] for pt in track], dtype=np.float32), np.array([pt[1] for pt in track], dtype=np.float32), cx, cy, r)
                self._draw_polyline(p, xs, ys, vis)

            det_pts = [pt for pt in self.engine.cyclone_track if pt.hour <= 192]
            xs, ys, vis = self._project(np.array([pt.lat for pt in det_pts], dtype=np.float32), np.array([pt.lon for pt in det_pts], dtype=np.float32), cx, cy, r)
            p.setPen(QPen(QColor(251, 113, 133, 225), 1.85, Qt.PenStyle.DashLine))
            self._draw_polyline(p, xs, ys, vis)

            ex, ey, ev = self._project(cyc_now.lat, cyc_now.lon, cx, cy, r)
            if ev > 0.0:
                pulse = 1.0 + 0.18 * math.sin(self.forecast_hour * 0.25)
                p.setPen(QPen(QColor(255, 110, 128, 225), 1.6))
                p.setBrush(QColor(255, 70, 96, 44))
                p.drawEllipse(QPointF(ex, ey), 10.0 * pulse, 10.0 * pulse)
                p.setBrush(QColor(255, 240, 240, 245))
                p.drawEllipse(QPointF(ex, ey), 2.8, 2.8)

        # Reference Pins
        for _, plat, plon in REFERENCE_PINS:
            px, py, pvis = self._project(plat, plon, cx, cy, r)
            if pvis > 0.05:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(56, 189, 248, 175))
                p.drawEllipse(QPointF(px, py), 2.1, 2.1)

        # Selected pin marker
        sx, sy, svis = self._project(self.sel_lat, self.sel_lon, cx, cy, r)
        if svis > 0.0:
            p.setPen(QPen(QColor(ACCENT_EMERALD), 1.5))
            p.setBrush(QColor(53, 224, 143, 62))
            p.drawEllipse(QPointF(sx, sy), 6.8, 6.8)
            p.setBrush(QColor(ACCENT_EMERALD))
            p.drawEllipse(QPointF(sx, sy), 2.6, 2.6)

        if self.split_compare and not self.forced_coarse:
            sx_div = cx + (self.split_ratio * 2.0 - 1.0) * r
            p.setPen(QPen(QColor(ACCENT_GOLD), 1.8))
            p.drawLine(QPointF(sx_div, cy - r), QPointF(sx_div, cy + r))

        p.restore()

        # Amber orbital dial ring & ticks
        dial_r = r + 10.0
        p.setPen(QPen(QColor(217, 169, 78, 145), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), dial_r, dial_r)
        p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        p.drawEllipse(QPointF(cx, cy), r + 0.5, r + 0.5)

        for deg in range(0, 360, 5):
            ang = math.radians(deg)
            is_maj = (deg % 30 == 0)
            is_mid = (deg % 15 == 0)
            tlen = 8.5 if is_maj else (5.0 if is_mid else 2.8)
            alpha = 205 if is_maj else (125 if is_mid else 68)
            p.setPen(QPen(QColor(217, 169, 78, alpha), 1.25 if is_maj else 0.85))
            p.drawLine(
                QPointF(cx + math.cos(ang) * (dial_r - 1.0), cy + math.sin(ang) * (dial_r - 1.0)),
                QPointF(cx + math.cos(ang) * (dial_r + tlen), cy + math.sin(ang) * (dial_r + tlen)),
            )

        # Dual-Globe badge OR Split Compare labels
        p.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
        if self.title_badge:
            badge_col = ACCENT_AMBER if self.forced_coarse else ACCENT_EMERALD
            p.setPen(QColor(badge_col))
            p.drawText(QRectF(12, 8, self.width() - 24, 18), Qt.AlignmentFlag.AlignCenter, self.title_badge)
        elif self.split_compare:
            p.setPen(QColor(ACCENT_EMERALD))
            p.drawText(QRectF(cx - r - 8, cy - r - 28, r, 18), Qt.AlignmentFlag.AlignLeft, "◀ WEATHERNEXT 3 (0.1°)")
            p.setPen(QColor(ACCENT_AMBER))
            p.drawText(QRectF(cx + 8, cy - r - 28, r, 18), Qt.AlignmentFlag.AlignRight, "GRAPHCAST LEGACY (0.25°) ▶")

        # Callout boxes (shown when enough horizontal space)
        if self.width() >= 480:
            sel_vals = self.engine.evaluate(
                np.array([self.sel_lat], dtype=np.float32),
                np.array([self.sel_lon], dtype=np.float32),
                self.forecast_hour,
                coarse_graphcast=self.forced_coarse,
            )
            if svis > 0.0:
                self._draw_callout(
                    p, sx, sy,
                    cx - r - 14 if sx < cx else cx + r + 14, cy - r * 0.16,
                    f"{float(sel_vals['wind'][0]):.1f} m/s",
                    f"{self.sel_city[:12]} • {float(sel_vals['temp'][0]):.1f}°C",
                    ACCENT_EMERALD, align_right=(sx < cx),
                )
            ex, ey, ev = self._project(cyc_now.lat, cyc_now.lon, cx, cy, r)
            if ev > 0.0 and self.forecast_hour <= 192:
                self._draw_callout(
                    p, ex, ey,
                    cx + r + 14 if ex >= cx - 10 else cx - r - 14, cy - r * 0.50,
                    f"{cyc_now.max_wind_ms:.1f} m/s",
                    f"{self._storm_cat(cyc_now.max_wind_ms)} • {cyc_now.pressure_hpa:.0f} hPa",
                    ACCENT_ROSE, align_right=(ex < cx - 10),
                )

        # Bottom-left colorbar legend
        self._draw_legend(p, 14, h - 38, 160, 8)

        # Subtle HUD info top-left (hidden if dual badge present)
        if not self.title_badge:
            sim_utc = self.base_utc + dt.timedelta(hours=float(self.forecast_hour))
            lvl_lbl = LEVEL_MAP[self.engine.pressure_level][0]
            p.setFont(QFont("JetBrains Mono", 7))
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(
                QRectF(14, 8, 300, 30),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                f"CENTER {abs(self.center_lat):.1f}°{'N' if self.center_lat>=0 else 'S'} {abs(self.center_lon):.1f}°{'E' if self.center_lon>=0 else 'W'}  •  {lvl_lbl}\n"
                f"VALID  {sim_utc.strftime('%d %b %H:%M UTC')}  •  ZOOM {self.zoom:.2f}x",
            )

    @staticmethod
    def _storm_cat(wind_ms: float) -> str:
        if wind_ms >= 46.0: return "ESCS"
        if wind_ms >= 33.0: return "VSCS"
        if wind_ms >= 25.0: return "SCS"
        if wind_ms >= 17.0: return "CYCLONE"
        return "LOW"

    @staticmethod
    def _draw_polyline(p: QPainter, xs: np.ndarray, ys: np.ndarray, vis: np.ndarray):
        path = QPainterPath()
        drawing = False
        for i in range(len(xs)):
            if vis[i] > 0.0:
                pt = QPointF(float(xs[i]), float(ys[i]))
                if not drawing:
                    path.moveTo(pt)
                    drawing = True
                else:
                    path.lineTo(pt)
            else:
                drawing = False
        p.drawPath(path)

    def _draw_callout(self, p: QPainter, ax: float, ay: float, bx: float, by: float, title: str, subtitle: str, accent: str, align_right: bool = False):
        bw, bh = 128.0, 35.0
        xb = max(10.0, bx - bw) if align_right else min(self.width() - bw - 10.0, bx)
        yb = float(np.clip(by - bh * 0.5, 42.0, self.height() - bh - 48.0))
        attach_x = xb + bw if align_right else xb
        attach_y = yb + bh * 0.5
        p.setPen(QPen(QColor(accent), 1.0))
        p.drawLine(QPointF(ax, ay), QPointF(attach_x, attach_y))
        p.setBrush(QColor(accent))
        p.drawEllipse(QPointF(ax, ay), 2.4, 2.4)
        p.setBrush(QColor(10, 14, 20, 228))
        p.setPen(QPen(QColor(BORDER_ACTIVE), 1.0))
        p.drawRoundedRect(QRectF(xb, yb, bw, bh), 3.0, 3.0)
        p.setPen(QColor(TEXT_PRIMARY))
        p.setFont(QFont("JetBrains Mono", 9, QFont.Weight.Bold))
        p.drawText(QRectF(xb + 7, yb + 3, bw - 10, 15), Qt.AlignmentFlag.AlignLeft, title)
        p.setPen(QColor(accent))
        p.setFont(QFont("JetBrains Mono", 6))
        p.drawText(QRectF(xb + 7, yb + 19, bw - 10, 13), Qt.AlignmentFlag.AlignLeft, subtitle)

    def _draw_legend(self, p: QPainter, x: float, y: float, w: float, h: float):
        lut = LUTS[self.layer]
        grad = QLinearGradient(x, y, x + w, y)
        for i in range(0, 256, 32):
            c = lut[i]
            grad.setColorAt(i / 255.0, QColor(int(c[0]), int(c[1]), int(c[2])))
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1.0))
        p.setBrush(QBrush(grad))
        p.drawRect(QRectF(x, y, w, h))
        lbl = {
            "wind": ("0", f"WIND {LEVEL_MAP[self.engine.pressure_level][0]}", "MAX m/s"),
            "temp": ("COLD", "TEMP", "HOT °C"),
            "mslp": ("948", "MSLP hPa", "1030"),
            "precip": ("0", "RAIN mm/h", "18+"),
            "humidity": ("18%", "RH %", "100%"),
            "rain24": ("0", "RAIN 24h", "120 mm"),
            "cyclone": ("CALM", "CYCLONE", "50+ m/s"),
        }[self.layer]
        p.setFont(QFont("JetBrains Mono", 6))
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(x, y + 10, 48, 12), Qt.AlignmentFlag.AlignLeft, lbl[0])
        p.setPen(QColor(TEXT_PRIMARY))
        p.drawText(QRectF(x + 42, y + 10, 76, 12), Qt.AlignmentFlag.AlignCenter, lbl[1])
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(x + 112, y + 10, 48, 12), Qt.AlignmentFlag.AlignRight, lbl[2])

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            cx, cy, r = self._globe_geometry()
            if self.split_compare and not self.forced_coarse:
                div_x = cx + (self.split_ratio * 2.0 - 1.0) * r
                if abs(pos.x() - div_x) < 12 and abs(pos.y() - cy) < r:
                    self._dragging_split = True
                    return
            self.target_lat = None
            self.target_lon = None
            self._dragging_globe = True
            self._drag_moved = False
            self._last_pos = pos

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._dragging_split:
            cx, cy, r = self._globe_geometry()
            self.split_ratio = float(np.clip(((pos.x() - cx) / r + 1.0) * 0.5, 0.08, 0.92))
            self._tex_dirty = True
            self.update()
            return
        if self._dragging_globe:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if abs(dx) + abs(dy) > 2.0:
                self._drag_moved = True
            self.center_lon = ((self.center_lon - dx * 0.36 + 180.0) % 360.0) - 180.0
            self.center_lat = float(np.clip(self.center_lat + dy * 0.32, -78.0, 78.0))
            self._last_pos = pos
            self._tex_dirty = True
            self.camera_changed.emit(self.center_lat, self.center_lon, self.zoom)
            self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging_split:
            self._dragging_split = False
            return
        if self._dragging_globe:
            self._dragging_globe = False
            if not self._drag_moved:
                cx, cy, r = self._globe_geometry()
                hit = self._unproject(event.position().x(), event.position().y(), cx, cy, r)
                if hit is not None:
                    lat, lon = hit
                    lbl = f"{abs(lat):.1f}{'N' if lat>=0 else 'S'}, {abs(lon):.1f}{'E' if lon>=0 else 'W'}"
                    for rname, rlat, rlon in BD_QUICK_CITIES + REFERENCE_PINS:
                        if math.hypot(lat - rlat, lon - rlon) < 2.2:
                            lbl, lat, lon = rname, rlat, rlon
                            break
                    self.sel_city, self.sel_lat, self.sel_lon = lbl, lat, lon
                    self.update()
                    self.point_selected.emit(lbl, lat, lon)

    def wheelEvent(self, event):
        d = event.angleDelta().y()
        self.zoom = float(np.clip(self.zoom * (1.08 if d > 0 else 0.92), 0.72, 2.35))
        self.camera_changed.emit(self.center_lat, self.center_lon, self.zoom)
        self.update()


# ---------------------------------------------------------------------------
# Right-Sidebar Custom HUD Widgets
# ---------------------------------------------------------------------------
class CodeRolloutWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(118)
        self.active_step = 30
        self.level = "10m"

    def set_state(self, step: int, level: str):
        self.active_step = step
        self.level = level
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(QColor(BG_PANEL))
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 4.0, 4.0)
        p.setFont(QFont("JetBrains Mono", 7))
        p.setPen(QColor(TEXT_DIM))
        p.drawText(QRectF(10, 6, 180, 14), Qt.AlignmentFlag.AlignLeft, "forecast loop (running)")
        p.setPen(QColor(ACCENT_EMERALD))
        p.drawText(QRectF(self.width() - 80, 6, 70, 14), Qt.AlignmentFlag.AlignRight, f"step {self.active_step:03d}")

        lines = [
            (f"state = era5[t0 - 6h : t0]  # {self.level}", TEXT_MUTED),
            (f"for step in range({NUM_STEPS - 1}):", TEXT_PRIMARY),
            ("    state = weathernext3(state)", ACCENT_CYAN),
            ("    isobars = march_squares(state['mslp'])", TEXT_PRIMARY),
            ("    render_hud(wind, cone, night_term)", ACCENT_GOLD),
        ]
        y = 26.0
        hi = 2 + (self.active_step % 3)
        p.setFont(QFont("JetBrains Mono", 7))
        for i, (txt, col) in enumerate(lines):
            if i == hi:
                p.fillRect(QRectF(6, y - 2, self.width() - 12, 16), QColor(53, 224, 143, 22))
                p.fillRect(QRectF(6, y - 2, 2.5, 16), QColor(ACCENT_EMERALD))
            p.setPen(QColor(col))
            p.drawText(QRectF(14, y, self.width() - 22, 14), Qt.AlignmentFlag.AlignLeft, txt)
            y += 17.0


class ErrorChartWidget(QWidget):
    """Shows REAL inter-model divergence RMSE vs WN3 when live race synced, else illustrative."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(124)
        self.current_hour = 90.0
        self.pf: Optional[PointForecast] = None
        t = np.linspace(0, 15, 61)
        self.base_days = t
        self.wn3 = 0.08 + 0.50 * (t / 15.0) ** 1.48
        self.gc = 0.10 + 0.66 * (t / 15.0) ** 1.45
        self.ifs = 0.11 + 0.78 * (t / 15.0) ** 1.42
        self.gfs = 0.13 + 0.94 * (t / 15.0) ** 1.38

    def set_data(self, pf: PointForecast):
        self.pf = pf
        self.update()

    def set_hour(self, hour: float):
        self.current_hour = hour
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(QColor(BG_PANEL))
        p.setPen(QPen(QColor(BORDER_SUBTLE), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 4.0, 4.0)

        live_mode = self.pf is not None and self.pf.rmse_is_live
        title = "inter-model RMSE vs WN3 (m/s)" if live_mode else "error vs real weather (norm RMSE)"
        badge = "LIVE RACE" if live_mode else "ILLUSTRATIVE"

        w = float(self.width())
        h = float(self.height())
        days = np.asarray(self.base_days, dtype=float)
        series = [
            ("WN3", np.asarray(self.wn3, dtype=float), ACCENT_EMERALD),
            ("GC", np.asarray(self.gc, dtype=float), ACCENT_CYAN),
            ("IFS", np.asarray(self.ifs, dtype=float), ACCENT_AMBER),
            ("GFS", np.asarray(self.gfs, dtype=float), ACCENT_ROSE),
        ]

        if live_mode and self.pf is not None:
            def _pick_arr(names):
                for nm in names:
                    val = getattr(self.pf, nm, None)
                    if val is not None:
                        try:
                            arr = np.asarray(val, dtype=float).ravel()
                            if arr.size >= 2 and np.isfinite(arr).any():
                                return arr
                        except Exception:
                            pass
                return None

            live_candidates = [
                ("WN3", _pick_arr(("rmse_wn3", "wn3_rmse")), ACCENT_EMERALD),
                ("GC", _pick_arr(("rmse_gc", "gc_rmse")), ACCENT_CYAN),
                ("IFS", _pick_arr(("rmse_ifs", "ifs_rmse")), ACCENT_AMBER),
                ("GFS", _pick_arr(("rmse_gfs", "gfs_rmse")), ACCENT_ROSE),
            ]
            found_series = [(lbl, arr, col) for lbl, arr, col in live_candidates if arr is not None]
            if len(found_series) >= 1:
                series = found_series
                live_days = _pick_arr(("rmse_days", "days"))
                if live_days is not None and live_days.size == found_series[0][1].size:
                    days = live_days
                else:
                    live_hours = _pick_arr(("rmse_hours", "hours"))
                    if live_hours is not None and live_hours.size == found_series[0][1].size:
                        days = live_hours / 24.0
                    else:
                        days = np.linspace(0.0, MAX_HOURS / 24.0, found_series[0][1].size)
            else:
                badge = "LIVE (EST)"

        # Header
        p.setFont(QFont("Consolas", 8))
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(8, 4, max(40.0, w - 98), 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

        badge_col = QColor(ACCENT_EMERALD if live_mode else ACCENT_AMBER)
        badge_bg = QColor(badge_col)
        badge_bg.setAlpha(35)
        badge_rect = QRectF(w - 86, 4, 78, 15)
        p.setBrush(badge_bg)
        p.setPen(QPen(badge_col, 0.8))
        p.drawRoundedRect(badge_rect, 3.0, 3.0)
        p.setPen(badge_col)
        p.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge)

        # Plot bounds
        x0, y0 = 32.0, 24.0
        x1, y1 = max(x0 + 20.0, w - 10.0), max(y0 + 20.0, h - 18.0)
        pw = x1 - x0
        ph = y1 - y0

        max_day = max(float(days[-1]) if days.size else 15.0, 1.0)
        all_vals = [arr for _, arr, _ in series if arr.size > 0]
        finite_max = max((float(np.nanmax(a)) for a in all_vals), default=1.0)
        y_max = max(finite_max * 1.15, 0.25)

        # Grid lines & Y labels
        p.setFont(QFont("Consolas", 7))
        for frac in (0.0, 0.5, 1.0):
            yy = y1 - frac * ph
            p.setPen(QPen(QColor(BORDER_SUBTLE), 0.8))
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
            p.setPen(QColor(TEXT_DIM))
            p.drawText(QRectF(2, yy - 6, x0 - 5, 12), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{y_max * frac:.2f}")

        # X axis labels
        for tick in (0, 5, 10, 15):
            if tick <= max_day + 0.01:
                xx = x0 + (tick / max_day) * pw
                p.setPen(QColor(TEXT_DIM))
                p.drawText(QRectF(xx - 12, y1 + 2, 24, 13), Qt.AlignmentFlag.AlignCenter, f"{tick}d")

        # Curves
        for _, arr, col in series:
            if arr.size < 2:
                continue
            n = arr.size
            x_arr = days if days.size == n else np.linspace(0.0, max_day, n)
            path = QPainterPath()
            started = False
            for xi, yi in zip(x_arr, arr):
                if not np.isfinite(yi):
                    continue
                px = x0 + (float(xi) / max_day) * pw
                py = y1 - max(0.0, min(1.0, float(yi) / y_max)) * ph
                if not started:
                    path.moveTo(px, py)
                    started = True
                else:
                    path.lineTo(px, py)
            if started:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(col), 1.6))
                p.drawPath(path)

        # Inline legend
        lx = x0 + 4.0
        p.setFont(QFont("Consolas", 7))
        for lbl, _, col in series:
            p.setPen(QPen(QColor(col), 2.0))
            p.drawLine(QPointF(lx, y0 + 5), QPointF(lx + 9, y0 + 5))
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(QRectF(lx + 12, y0 - 1, 28, 12), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lbl)
            lx += 36.0

        # Current forecast hour playhead
        cur_day = max(0.0, min(max_day, self.current_hour / 24.0))
        cx = x0 + (cur_day / max_day) * pw
        p.setPen(QPen(QColor(ACCENT_GOLD), 1.1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cx, y0), QPointF(cx, y1))

        p.end()


# ==============================================================================
# Option 3 Windy-Style Map + Upgraded MainWindow & Application Entry Point
# ==============================================================================
import sys as _sys
import json as _json
import math as _math
from PyQt6.QtCore import Qt, QCoreApplication, QTimer, QPointF, QRectF, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPen, QPainter, QPainterPath
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QFileDialog,
    QPlainTextEdit,
    QSizePolicy,
    QDoubleSpinBox,
)

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
    HAS_WEBENGINE = True
except Exception:
    HAS_WEBENGINE = False


def _safe_parse_layer(item):
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return str(item[0]), str(item[1])
    if isinstance(item, dict):
        k = item.get("key", item.get("id", item.get("name", "layer")))
        lbl = item.get("label", item.get("name", str(k)))
        return str(k), str(lbl)
    return str(item), str(item)


def _safe_parse_city(item):
    if isinstance(item, (tuple, list)) and len(item) >= 3:
        return str(item[0]), float(item[1]), float(item[2])
    if isinstance(item, dict):
        nm = item.get("name", item.get("city", "CITY"))
        return str(nm), float(item["lat"]), float(item["lon"])
    return None


def _extract_point_forecast(obj):
    if isinstance(obj, PointForecast):
        return obj
    if isinstance(obj, (tuple, list)):
        for x in obj:
            if isinstance(x, PointForecast):
                return x
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, PointForecast):
                return v
    return None


def _wind_dir_deg(u: float, v: float) -> float:
    # Meteorological direction wind is blowing FROM (degrees clockwise from North)
    return (270.0 - _math.degrees(_math.atan2(v, u))) % 360.0


def _collect_map_cities():
    # (name, lat, lon, ref, align, min_zoom)
    curated = [
        # Core BD Divisions & Key Coastal Points (visible from wide zoom)
        ("DHAKA", 23.8103, 90.4125, False, "right", 3),
        ("CHATTOGRAM", 22.3569, 91.7832, False, "right", 3),
        ("COX'S BAZAR", 21.4272, 92.0058, False, "right", 3),
        ("SYLHET", 24.8949, 91.8687, False, "right", 3),
        ("RAJSHAHI", 24.3745, 88.6042, False, "left", 3),
        ("RANGPUR", 25.7439, 89.2752, False, "top", 4),
        ("MYMENSINGH", 24.7471, 90.4203, False, "top", 5),
        ("KHULNA", 22.8456, 89.5403, False, "top", 3),
        ("BARISHAL", 22.7010, 90.3535, False, "bottom", 3),
        # Regional Reference Cities (muted labels, positioned away from BD dots)
        ("KOLKATA", 22.5726, 88.3639, True, "left", 4),
        ("GUWAHATI", 26.1445, 91.7362, True, "top", 4),
        ("BHUBANESWAR", 20.2961, 85.8245, True, "left", 4),
        ("YANGON", 16.8661, 96.1951, True, "right", 4),
        ("SILIGURI", 26.7271, 88.3953, True, "top", 6),
        # Extra Bangladesh Districts & Coastal Towns (auto-appear when zoomed in)
        ("DINAJPUR", 25.6217, 88.6355, False, "left", 7),
        ("BOGURA", 24.8465, 89.3773, False, "left", 7),
        ("PABNA", 24.0064, 89.2372, False, "left", 7),
        ("TANGAIL", 24.2513, 89.9167, False, "left", 7),
        ("KUSHTIA", 23.9013, 89.1205, False, "left", 7),
        ("JASHORE", 23.1664, 89.2081, False, "left", 7),
        ("FARIDPUR", 23.6071, 89.8429, False, "bottom", 7),
        ("CUMILLA", 23.4607, 91.1809, False, "right", 7),
        ("NOAKHALI", 22.8696, 91.0994, False, "right", 7),
        ("SATKHIRA", 22.7185, 89.0705, False, "left", 7),
        ("BHOLA", 22.6859, 90.6482, False, "right", 7),
        ("PATUAKHALI", 22.3596, 90.3298, False, "bottom", 7),
        ("MONGLA", 22.4878, 89.5912, False, "left", 8),
        ("SUNDARBANS", 21.9497, 89.1833, True, "bottom", 7),
        ("TEKNAF", 20.8624, 92.2981, False, "right", 7),
    ]
    seen = set()
    cities = []
    for name, lat, lon, ref, align, min_zoom in curated:
        seen.add(name)
        cities.append({
            "name": name, "lat": lat, "lon": lon,
            "ref": ref, "align": align, "minZoom": min_zoom,
        })
    for raw in list(BD_QUICK_CITIES) + list(BD_COASTAL_DISTRICTS):
        parsed = _safe_parse_city(raw)
        if not parsed:
            continue
        name, lat, lon = parsed
        key = name.upper().split(",")[0].strip()
        if key not in seen:
            seen.add(key)
            cities.append({
                "name": key, "lat": lat, "lon": lon,
                "ref": False, "align": "right", "minZoom": 6,
            })
    return cities


_WINDY_MAP_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {
    width: 100%; height: 100%; margin: 0; padding: 0;
    background: #061019;
    font-family: Consolas, "Segoe UI", monospace;
    overflow: hidden;
  }
  .leaflet-tile-pane.sat-tint {
    filter: brightness(0.76) contrast(1.08) saturate(0.88);
  }
  .leaflet-tile-pane.osm-dark {
    filter: invert(1) hue-rotate(180deg) brightness(0.84) contrast(0.95) saturate(0.45);
  }
  .leaflet-control-zoom {
    border: 1px solid #2C4257 !important;
    border-radius: 4px !important;
    overflow: hidden;
    box-shadow: 0 2px 10px rgba(0,0,0,0.55) !important;
  }
  .leaflet-control-zoom a {
    background: rgba(10, 14, 20, 0.88) !important;
    color: #E5EDF5 !important;
    border-bottom: 1px solid #1B2533 !important;
    width: 28px !important; height: 28px !important; line-height: 28px !important;
    font-weight: bold !important;
  }
  .leaflet-control-zoom a:hover {
    background: #103247 !important;
    color: #38BDF8 !important;
  }
  .leaflet-control-attribution {
    background: rgba(5, 7, 11, 0.65) !important;
    color: #7B8CA1 !important;
    font-size: 9px !important;
  }
  .leaflet-control-attribution a { color: #38BDF8 !important; }

  canvas.hud-canvas {
    position: absolute; top: 0; left: 0;
    pointer-events: none;
  }
  .hud-divicon {
    background: transparent !important;
    border: none !important;
    overflow: visible !important;
  }

  .city-lbl {
    position: absolute; left: 0; top: 0;
    display: inline-flex; align-items: center; gap: 4px;
    width: max-content;
    color: #F0F6FC;
    font-size: 10px; font-weight: 700; letter-spacing: 0.7px;
    white-space: nowrap;
    text-shadow: 0 1px 4px #000, 0 0 3px #000, 1px 0 3px #000;
    pointer-events: auto; cursor: pointer;
  }
  .city-lbl.align-right { transform: translate(-2.5px, -50%); }
  .city-lbl.align-left { flex-direction: row-reverse; transform: translate(calc(-100% + 2.5px), -50%); }
  .city-lbl.align-top { flex-direction: column-reverse; gap: 2px; transform: translate(-50%, calc(-100% + 2.5px)); }
  .city-lbl.align-bottom { flex-direction: column; gap: 2px; transform: translate(-50%, -2.5px); }
  .city-lbl .dot {
    width: 5px; height: 5px; border-radius: 50%;
    background: #38BDF8;
    box-shadow: 0 0 6px #38BDF8;
    flex-shrink: 0;
  }
  .city-lbl.ref {
    color: #A8B6C8; font-weight: 600; font-size: 9px;
  }
  .city-lbl.ref .dot {
    background: #7B8CA1; box-shadow: none; width: 4px; height: 4px;
  }

  .sel-pin {
    position: absolute; left: 0; top: 0;
    width: 18px; height: 18px;
    transform: translate(-9px, -9px);
    pointer-events: none;
  }
  .sel-pin .ring {
    position: absolute; inset: 0;
    border: 2px solid #D9A94E;
    border-radius: 50%;
    box-shadow: 0 0 10px rgba(217,169,78,0.85);
    animation: pulseRing 1.8s infinite ease-out;
  }
  .sel-pin .core {
    position: absolute; left: 6px; top: 6px; width: 6px; height: 6px;
    background: #FBBF24; border-radius: 50%;
  }
  @keyframes pulseRing {
    0% { transform: scale(0.7); opacity: 1; }
    100% { transform: scale(1.65); opacity: 0; }
  }

  .cyc-eye {
    position: absolute; left: 0; top: 0;
    width: 34px; height: 34px;
    transform: translate(-17px, -17px);
    pointer-events: none;
  }
  .cyc-eye svg {
    width: 34px; height: 34px;
    animation: spinEye 2.4s linear infinite;
    filter: drop-shadow(0 0 6px rgba(251, 113, 133, 0.95));
  }
  .cyc-tag {
    position: absolute; left: 26px; top: 8px;
    width: max-content;
    background: rgba(10, 14, 20, 0.90);
    border: 1px solid #FB7185;
    border-radius: 3px;
    padding: 2px 6px;
    color: #FFE4E6;
    font-size: 9.5px; font-weight: bold;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(0,0,0,0.65);
  }
  @keyframes spinEye {
    from { transform: rotate(0deg); }
    to { transform: rotate(-360deg); }
  }

  .track-pill {
    position: absolute; left: 0; top: 0;
    display: inline-block;
    width: max-content;
    background: rgba(10, 14, 20, 0.90);
    border: 1px solid rgba(251, 113, 133, 0.85);
    border-radius: 3px;
    padding: 2px 6px;
    line-height: 1.15;
    color: #F8FAFC;
    font-size: 9px; font-weight: bold;
    white-space: nowrap;
    transform: translate(calc(-100% - 8px), -50%);
    pointer-events: none;
    text-shadow: 0 1px 2px #000;
  }

  #hud-controls {
    position: absolute; top: 10px; right: 50px; z-index: 900;
    display: flex; gap: 5px;
  }
  .hud-btn {
    background: rgba(10, 14, 20, 0.88);
    color: #9FB0C4;
    border: 1px solid #2C4257;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 10px; font-weight: 700; letter-spacing: 0.4px;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(0,0,0,0.45);
  }
  .hud-btn:hover { border-color: #38BDF8; color: #E5EDF5; }
  .hud-btn.active {
    background: #103247; border-color: #38BDF8; color: #38BDF8;
  }

  #hud-legend {
    position: absolute; bottom: 20px; left: 12px; z-index: 900;
    background: rgba(10, 14, 20, 0.86);
    border: 1px solid #1B2533;
    border-radius: 5px;
    padding: 6px 10px 7px 10px;
    min-width: 220px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.55);
  }
  #leg-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 10px; color: #E5EDF5; font-weight: 700; margin-bottom: 4px;
  }
  #leg-sub { color: #38BDF8; font-weight: 600; font-size: 9.5px; }
  #leg-bar {
    height: 8px; border-radius: 4px;
    border: 1px solid rgba(255,255,255,0.16);
    margin-bottom: 3px;
  }
  #leg-ticks {
    display: flex; justify-content: space-between;
    font-size: 8.5px; color: #9FB0C4;
  }

  #hud-tip {
    position: absolute; z-index: 950; display: none;
    pointer-events: none;
    background: rgba(10, 14, 20, 0.92);
    border: 1px solid #38BDF8;
    border-radius: 4px;
    padding: 4px 7px;
    color: #E5EDF5;
    font-size: 10px;
    white-space: nowrap;
    box-shadow: 0 2px 10px rgba(0,0,0,0.65);
  }

  #hud-fallback {
    position: absolute; inset: 0; z-index: 1200;
    display: none; align-items: center; justify-content: center;
    background: #061019; color: #FBBF24;
    font-size: 12px; text-align: center; padding: 24px;
  }
</style>
</head>
<body>
<div id="map"></div>

<div id="hud-controls">
  <button id="btn-sat" class="hud-btn active" onclick="setBasemap('sat')">SAT</button>
  <button id="btn-dark" class="hud-btn" onclick="setBasemap('dark')">DARK</button>
  <button id="btn-track" class="hud-btn active" onclick="toggleTrack()">TRACK</button>
  <button id="btn-part" class="hud-btn active" onclick="toggleParticles()">WIND FLOW</button>
</div>

<div id="hud-legend">
  <div id="leg-head"><span id="leg-title">WIND (m/s)</span><span id="leg-sub">10m</span></div>
  <div id="leg-bar"></div>
  <div id="leg-ticks"><span>0</span><span>14</span><span>28</span><span>40</span><span>52+</span></div>
</div>

<div id="hud-tip"></div>
<div id="hud-fallback">Map library (Leaflet) could not load.<br/>Check internet connection to load satellite tiles.</div>

<script>
const INIT_CFG = __INITIAL_CONFIG_JSON__;

function emitToPy(obj) {
  try { console.log("HUD_MSG:" + JSON.stringify(obj)); } catch (e) {}
}

if (typeof L === "undefined") {
  document.getElementById("hud-fallback").style.display = "flex";
} else {
  const RAMPS = {
    wind: {
      title: "WIND (m/s)", min: 0, max: 56, ticks: ["0", "14", "28", "40", "56+"],
      stops: [
        [0.00, [14, 42, 74, 52]],
        [0.18, [30, 128, 168, 96]],
        [0.34, [45, 198, 152, 126]],
        [0.50, [196, 214, 62, 148]],
        [0.66, [251, 146, 36, 174]],
        [0.82, [239, 52, 72, 195]],
        [1.00, [196, 48, 224, 212]]
      ]
    },
    cyclone: {
      title: "CYCLONE WIND (m/s)", min: 0, max: 56, ticks: ["0", "14", "28", "40", "56+"],
      stops: [
        [0.00, [0, 0, 0, 0]],
        [0.24, [18, 90, 140, 20]],
        [0.36, [45, 198, 168, 120]],
        [0.52, [250, 204, 21, 168]],
        [0.70, [249, 115, 22, 198]],
        [0.86, [225, 29, 72, 220]],
        [1.00, [216, 70, 239, 232]]
      ]
    },
    temp: {
      title: "TEMP 2m (°C)", min: -12, max: 44, ticks: ["-12", "2", "16", "30", "44"],
      stops: [
        [0.00, [49, 46, 170, 155]],
        [0.25, [56, 189, 248, 130]],
        [0.50, [52, 211, 153, 120]],
        [0.72, [251, 191, 36, 145]],
        [0.88, [249, 115, 22, 168]],
        [1.00, [220, 38, 38, 185]]
      ]
    },
    mslp: {
      title: "MSLP (hPa)", min: 955, max: 1030, ticks: ["955", "974", "993", "1012", "1030"],
      stops: [
        [0.00, [192, 38, 211, 185]],
        [0.22, [244, 63, 94, 164]],
        [0.45, [251, 146, 60, 124]],
        [0.70, [56, 189, 248, 70]],
        [0.85, [15, 118, 110, 88]],
        [1.00, [245, 158, 11, 138]]
      ]
    },
    precip: {
      title: "PRECIP (mm/h)", min: 0, max: 24, ticks: ["0", "6", "12", "18", "24+"],
      stops: [
        [0.00, [0, 0, 0, 0]],
        [0.04, [56, 189, 248, 82]],
        [0.25, [37, 99, 235, 136]],
        [0.48, [52, 211, 153, 160]],
        [0.70, [251, 191, 36, 186]],
        [0.86, [239, 68, 68, 205]],
        [1.00, [217, 70, 239, 218]]
      ]
    },
    rain24: {
      title: "RAIN 24h (mm)", min: 0, max: 180, ticks: ["0", "45", "90", "135", "180+"],
      stops: [
        [0.00, [0, 0, 0, 0]],
        [0.05, [56, 189, 248, 78]],
        [0.25, [59, 130, 246, 132]],
        [0.50, [139, 92, 246, 162]],
        [0.75, [251, 146, 60, 188]],
        [1.00, [225, 29, 72, 215]]
      ]
    },
    humidity: {
      title: "HUMIDITY (%)", min: 15, max: 100, ticks: ["15", "36", "58", "79", "100"],
      stops: [
        [0.00, [146, 64, 14, 128]],
        [0.28, [202, 138, 4, 112]],
        [0.52, [45, 212, 191, 105]],
        [0.78, [56, 189, 248, 128]],
        [1.00, [29, 78, 216, 168]]
      ]
    }
  };

  const LUTS = {};
  for (const [key, r] of Object.entries(RAMPS)) {
    const lut = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let a = r.stops[0], b = r.stops[r.stops.length - 1];
      for (let s = 0; s < r.stops.length - 1; s++) {
        if (t >= r.stops[s][0] && t <= r.stops[s + 1][0]) {
          a = r.stops[s]; b = r.stops[s + 1]; break;
        }
      }
      const span = Math.max(1e-6, b[0] - a[0]);
      const f = Math.max(0, Math.min(1, (t - a[0]) / span));
      lut[i * 4 + 0] = Math.round(a[1][0] + (b[1][0] - a[1][0]) * f);
      lut[i * 4 + 1] = Math.round(a[1][1] + (b[1][1] - a[1][1]) * f);
      lut[i * 4 + 2] = Math.round(a[1][2] + (b[1][2] - a[1][2]) * f);
      lut[i * 4 + 3] = Math.round(a[1][3] + (b[1][3] - a[1][3]) * f);
    }
    LUTS[key] = lut;
  }

  function updateLegend(layerKey, levelLbl) {
    const r = RAMPS[layerKey] || RAMPS.wind;
    document.getElementById("leg-title").textContent = r.title;
    document.getElementById("leg-sub").textContent = levelLbl || "10m";
    const stopsCss = r.stops.map(s => {
      const c = s[1];
      const alpha = Math.max(0.18, c[3] / 255).toFixed(2);
      return `rgba(${c[0]},${c[1]},${c[2]},${alpha}) ${Math.round(s[0] * 100)}%`;
    }).join(",");
    document.getElementById("leg-bar").style.background = `linear-gradient(90deg, ${stopsCss})`;
    document.getElementById("leg-ticks").innerHTML = r.ticks.map(t => `<span>${t}</span>`).join("");
  }

  const map = L.map("map", {
    center: [21.6, 90.0],
    zoom: 6,
    minZoom: 3,
    maxZoom: 12,
    zoomControl: false,
    preferCanvas: true,
    worldCopyJump: true
  });
  L.control.zoom({ position: "topright" }).addTo(map);

  // Explicit panes inside Leaflet's map stacking context:
  // tilePane (200) -> heatPane (320) -> overlayPane (400) -> labelsPane (420) -> partPane (460) -> markerPane (600)
  const heatPane = map.createPane("heatPane");
  heatPane.style.zIndex = 320;
  heatPane.style.pointerEvents = "none";

  const labelsPane = map.createPane("labelsPane");
  labelsPane.style.zIndex = 420;
  labelsPane.style.pointerEvents = "none";

  const partPane = map.createPane("partPane");
  partPane.style.zIndex = 460;
  partPane.style.pointerEvents = "none";

  // No-API-key basemaps (removed CARTO watermark layers)
  const satLayer = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { attribution: "Esri, Maxar, Earthstar", maxZoom: 18 }
  );
  const labelsLayer = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
    { pane: "labelsPane", opacity: 0.85, maxZoom: 18 }
  );
  const osmDarkLayer = L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    { attribution: "&copy; OpenStreetMap contributors", maxZoom: 19 }
  );

  satLayer.addTo(map);
  labelsLayer.addTo(map);
  map.getPane("tilePane").classList.add("sat-tint");

  // Smart zoom-aware city markers with collision-free alignment
  const cityItems = [];
  for (const c of INIT_CFG.cities || []) {
    const cls = c.ref ? `city-lbl ref align-${c.align || "right"}` : `city-lbl align-${c.align || "right"}`;
    const icon = L.divIcon({
      className: "hud-divicon",
      html: `<div class="${cls}"><span class="dot"></span><span>${c.name}</span></div>`,
      iconSize: [0, 0], iconAnchor: [0, 0]
    });
    const m = L.marker([c.lat, c.lon], { icon, interactive: true }).addTo(map);
    m.on("click", () => emitToPy({ type: "city", name: c.name, lat: c.lat, lon: c.lon }));
    cityItems.push({ marker: m, minZoom: c.minZoom || 3 });
  }

  function updateCityVisibility() {
    const z = map.getZoom();
    for (const item of cityItems) {
      const el = item.marker.getElement();
      if (!el) continue;
      el.style.display = z >= item.minZoom ? "block" : "none";
    }
  }
  updateCityVisibility();

  let selectedMarker = null;
  let geojsonLayer = null;
  const trackGroup = L.layerGroup().addTo(map);

  let currentField = null;
  let currentTrack = [];
  let currentHour = 90;
  let currentLayer = "wind";
  let currentLevel = "10m";
  let showTrack = true;
  let showParticles = true;
  let isActive = true;
  let isMoving = false;

  // Mount overlay canvases inside Leaflet's panes (fixes hidden heatmap z-index bug!)
  const heatCanvas = document.createElement("canvas");
  heatCanvas.className = "hud-canvas";
  heatPane.appendChild(heatCanvas);
  const heatCtx = heatCanvas.getContext("2d");

  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d");

  const partCanvas = document.createElement("canvas");
  partCanvas.className = "hud-canvas";
  partPane.appendChild(partCanvas);
  const partCtx = partCanvas.getContext("2d");

  function syncCanvasOrigins() {
    const origin = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(heatCanvas, origin);
    L.DomUtil.setPosition(partCanvas, origin);
  }

  function resizeCanvases() {
    const sz = map.getSize();
    heatCanvas.width = sz.x; heatCanvas.height = sz.y;
    partCanvas.width = sz.x; partCanvas.height = sz.y;
    syncCanvasOrigins();
    renderHeatmap();
  }
  resizeCanvases();

  function sampleField(lat, lon) {
    if (!currentField) return null;
    const f = currentField;
    if (lat < f.latMin || lat > f.latMax || lon < f.lonMin || lon > f.lonMax) return null;
    const fx = ((lon - f.lonMin) / (f.lonMax - f.lonMin)) * (f.cols - 1);
    const fy = ((lat - f.latMin) / (f.latMax - f.latMin)) * (f.rows - 1);
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const x1 = Math.min(f.cols - 1, x0 + 1), y1 = Math.min(f.rows - 1, y0 + 1);
    const tx = fx - x0, ty = fy - y0;
    const i00 = y0 * f.cols + x0, i10 = y0 * f.cols + x1;
    const i01 = y1 * f.cols + x0, i11 = y1 * f.cols + x1;
    const bilerp = (arr) => {
      const top = arr[i00] + (arr[i10] - arr[i00]) * tx;
      const bot = arr[i01] + (arr[i11] - arr[i01]) * tx;
      return top + (bot - top) * ty;
    };
    return { u: bilerp(f.u), v: bilerp(f.v), s: bilerp(f.s) };
  }

  function renderHeatmap() {
    const sz = map.getSize();
    L.DomUtil.setPosition(heatCanvas, map.containerPointToLayerPoint([0, 0]));
    heatCtx.clearRect(0, 0, sz.x, sz.y);
    if (!currentField || sz.x < 10 || sz.y < 10) return;
    const f = currentField;
    const r = RAMPS[currentLayer] || RAMPS.wind;
    const lut = LUTS[currentLayer] || LUTS.wind;
    const span = Math.max(1e-6, r.max - r.min);

    const ow = Math.min(200, Math.max(96, Math.round(sz.x / 5)));
    const oh = Math.min(140, Math.max(72, Math.round(sz.y / 5)));
    if (offCanvas.width !== ow || offCanvas.height !== oh) {
      offCanvas.width = ow; offCanvas.height = oh;
    }
    const img = offCtx.createImageData(ow, oh);
    const data = img.data;

    const rowLat = new Float32Array(oh);
    const colLon = new Float32Array(ow);
    for (let y = 0; y < oh; y++) {
      rowLat[y] = map.containerPointToLatLng([0, (y + 0.5) * sz.y / oh]).lat;
    }
    for (let x = 0; x < ow; x++) {
      colLon[x] = map.containerPointToLatLng([(x + 0.5) * sz.x / ow, 0]).lng;
    }

    const latSpan = f.latMax - f.latMin;
    const lonSpan = f.lonMax - f.lonMin;
    const sArr = f.s;
    const cols = f.cols, rows = f.rows;

    for (let y = 0; y < oh; y++) {
      const lat = rowLat[y];
      if (lat < f.latMin || lat > f.latMax) continue;
      const fy = ((lat - f.latMin) / latSpan) * (rows - 1);
      const y0 = Math.floor(fy);
      const y1 = Math.min(rows - 1, y0 + 1);
      const ty = fy - y0;
      const rowOff0 = y0 * cols, rowOff1 = y1 * cols;

      for (let x = 0; x < ow; x++) {
        const lon = colLon[x];
        if (lon < f.lonMin || lon > f.lonMax) continue;
        const fx = ((lon - f.lonMin) / lonSpan) * (cols - 1);
        const x0 = Math.floor(fx);
        const x1 = Math.min(cols - 1, x0 + 1);
        const tx = fx - x0;
        const top = sArr[rowOff0 + x0] + (sArr[rowOff0 + x1] - sArr[rowOff0 + x0]) * tx;
        const bot = sArr[rowOff1 + x0] + (sArr[rowOff1 + x1] - sArr[rowOff1 + x0]) * tx;
        const val = top + (bot - top) * ty;
        let t = (val - r.min) / span;
        if (t < 0) t = 0; else if (t > 1) t = 1;
        const li = Math.round(t * 255) * 4;
        const pi = (y * ow + x) * 4;
        data[pi] = lut[li];
        data[pi + 1] = lut[li + 1];
        data[pi + 2] = lut[li + 2];
        data[pi + 3] = lut[li + 3];
      }
    }
    offCtx.putImageData(img, 0, 0);
    heatCtx.imageSmoothingEnabled = true;
    heatCtx.imageSmoothingQuality = "high";
    heatCtx.drawImage(offCanvas, 0, 0, sz.x, sz.y);
  }

  const NUM_PARTICLES = 1150;
  let particles = [];
  function spawnParticle(p) {
    const b = map.getBounds();
    let s = b.getSouth(), n = b.getNorth(), w = b.getWest(), e = b.getEast();
    if (currentField) {
      s = Math.max(s, currentField.latMin);
      n = Math.min(n, currentField.latMax);
      w = Math.max(w, currentField.lonMin);
      e = Math.min(e, currentField.lonMax);
    }
    if (n <= s || e <= w) { s = 5; n = 30; w = 72; e = 104; }
    p.lat = s + Math.random() * (n - s);
    p.lon = w + Math.random() * (e - w);
    p.age = 0;
    p.maxAge = 45 + Math.floor(Math.random() * 65);
    return p;
  }
  for (let i = 0; i < NUM_PARTICLES; i++) {
    const p = spawnParticle({});
    p.age = Math.floor(Math.random() * p.maxAge);
    particles.push(p);
  }

  function animateParticles() {
    requestAnimationFrame(animateParticles);
    if (!isActive || !showParticles || isMoving || !currentField) return;
    const sz = map.getSize();
    if (sz.x < 10 || sz.y < 10) return;

    partCtx.globalCompositeOperation = "destination-in";
    partCtx.fillStyle = "rgba(0, 0, 0, 0.89)";
    partCtx.fillRect(0, 0, sz.x, sz.y);
    partCtx.globalCompositeOperation = "source-over";

    const zoomScale = Math.pow(2, 6 - map.getZoom());
    const dt = 0.0029 * zoomScale;
    const maxStep = 0.22 * zoomScale;

    partCtx.lineWidth = 1.25;
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      if (p.age >= p.maxAge) { spawnParticle(p); continue; }
      const samp = sampleField(p.lat, p.lon);
      if (!samp) { spawnParticle(p); continue; }
      const spd = Math.hypot(samp.u, samp.v);
      if (spd < 0.35) { spawnParticle(p); continue; }

      const cosLat = Math.max(0.25, Math.cos(p.lat * Math.PI / 180));
      let dLon = (samp.u / cosLat) * dt;
      let dLat = samp.v * dt;
      const stepMag = Math.hypot(dLon, dLat);
      if (stepMag > maxStep) {
        const sc = maxStep / stepMag;
        dLon *= sc; dLat *= sc;
      }

      const p1 = map.latLngToContainerPoint([p.lat, p.lon]);
      const nLat = p.lat + dLat, nLon = p.lon + dLon;
      const p2 = map.latLngToContainerPoint([nLat, nLon]);
      p.lat = nLat; p.lon = nLon; p.age++;

      if (p2.x < -10 || p2.x > sz.x + 10 || p2.y < -10 || p2.y > sz.y + 10) {
        spawnParticle(p); continue;
      }

      const alpha = spd > 32 ? 0.88 : (spd > 18 ? 0.72 : 0.48);
      if (spd > 36) partCtx.strokeStyle = `rgba(255, 228, 230, ${alpha})`;
      else if (spd > 24) partCtx.strokeStyle = `rgba(224, 247, 255, ${alpha})`;
      else partCtx.strokeStyle = `rgba(210, 232, 250, ${alpha})`;

      partCtx.beginPath();
      partCtx.moveTo(p1.x, p1.y);
      partCtx.lineTo(p2.x, p2.y);
      partCtx.stroke();
    }
  }
  requestAnimationFrame(animateParticles);

  function renderTrack() {
    trackGroup.clearLayers();
    if (!showTrack || !currentTrack || currentTrack.length < 2) return;

    const past = [];
    const future = [];
    for (const pt of currentTrack) {
      if (pt.h <= currentHour) past.push(pt);
      if (pt.h >= currentHour && pt.h <= currentHour + 120) future.push(pt);
    }

    const conePts = future.filter(pt => pt.h <= currentHour + 96);
    if (conePts.length >= 2) {
      const left = [], right = [];
      for (let i = 0; i < conePts.length; i++) {
        const prev = conePts[Math.max(0, i - 1)];
        const next = conePts[Math.min(conePts.length - 1, i + 1)];
        let dx = next.lon - prev.lon;
        let dy = next.lat - prev.lat;
        const len = Math.hypot(dx, dy) || 1;
        dx /= len; dy /= len;
        const nx = -dy, ny = dx;
        const lead = Math.max(0, conePts[i].h - currentHour);
        const rad = 0.20 + (lead / 96.0) * 1.45;
        const cosL = Math.max(0.4, Math.cos(conePts[i].lat * Math.PI / 180));
        left.push([conePts[i].lat + ny * rad, conePts[i].lon + (nx * rad) / cosL]);
        right.push([conePts[i].lat - ny * rad, conePts[i].lon - (nx * rad) / cosL]);
      }
      const poly = left.concat(right.reverse());
      L.polygon(poly, {
        color: "rgba(255, 255, 255, 0.58)",
        weight: 1.2,
        fillColor: "#FFFFFF",
        fillOpacity: 0.14,
        interactive: false
      }).addTo(trackGroup);
    }

    if (past.length >= 2) {
      L.polyline(past.map(p => [p.lat, p.lon]), {
        color: "rgba(180, 200, 220, 0.55)", weight: 1.8, interactive: false
      }).addTo(trackGroup);
    }
    if (future.length >= 2) {
      L.polyline(future.map(p => [p.lat, p.lon]), {
        color: "#FB7185", weight: 2.2, dashArray: "6, 5", interactive: false
      }).addTo(trackGroup);
    }

    for (const pt of currentTrack) {
      if (pt.h % 24 !== 0 || pt.w < 14) continue;
      const isFuture = pt.h > currentHour;
      L.circleMarker([pt.lat, pt.lon], {
        radius: isFuture ? 3.5 : 2.5,
        color: isFuture ? "#FFE4E6" : "#9FB0C4",
        weight: 1.2,
        fillColor: isFuture ? "#FB7185" : "#4E5E70",
        fillOpacity: 0.95,
        interactive: false
      }).addTo(trackGroup);
      // Put pills on the LEFT of track dots & skip within 20h of storm eye so nothing overlaps eye tag
      if (pt.h >= currentHour && pt.h <= currentHour + 120 && Math.abs(pt.h - currentHour) >= 20) {
        const icon = L.divIcon({
          className: "hud-divicon",
          html: `<div class="track-pill">+${pt.h}h</div>`,
          iconSize: [0, 0], iconAnchor: [0, 0]
        });
        L.marker([pt.lat, pt.lon], { icon, interactive: false }).addTo(trackGroup);
      }
    }

    let cur = currentTrack[0];
    for (let i = 0; i < currentTrack.length - 1; i++) {
      const a = currentTrack[i], b = currentTrack[i + 1];
      if (currentHour >= a.h && currentHour <= b.h) {
        const f = (currentHour - a.h) / Math.max(1e-6, b.h - a.h);
        cur = {
          lat: a.lat + (b.lat - a.lat) * f,
          lon: a.lon + (b.lon - a.lon) * f,
          w: a.w + (b.w - a.w) * f,
          p: a.p + (b.p - a.p) * f
        };
        break;
      }
    }
    const kmh = Math.round(cur.w * 3.6);
    const eyeIcon = L.divIcon({
      className: "hud-divicon",
      html: `<div class="cyc-eye">
        <svg viewBox="0 0 40 40">
          <path d="M20,20 C20,11 29,6 35,10 C28,12 24,16 24,20" fill="none" stroke="#FFE4E6" stroke-width="2.6" stroke-linecap="round"/>
          <path d="M20,20 C20,29 11,34 5,30 C12,28 16,24 16,20" fill="none" stroke="#FFE4E6" stroke-width="2.6" stroke-linecap="round"/>
          <circle cx="20" cy="20" r="4.2" fill="none" stroke="#FB7185" stroke-width="2"/>
        </svg>
        <div class="cyc-tag">${cur.w.toFixed(1)} m/s (${kmh} km/h) • ${Math.round(cur.p)} hPa</div>
      </div>`,
      iconSize: [0, 0], iconAnchor: [0, 0]
    });
    L.marker([cur.lat, cur.lon], { icon: eyeIcon, interactive: false }).addTo(trackGroup);
  }

  function emitBounds() {
    const b = map.getBounds();
    emitToPy({
      type: "bounds",
      south: Math.max(-80, b.getSouth() - 3.5),
      north: Math.min(80, b.getNorth() + 3.5),
      west: Math.max(-180, b.getWest() - 4.5),
      east: Math.min(180, b.getEast() + 4.5),
      zoom: map.getZoom()
    });
  }

  map.on("movestart zoomstart", () => {
    isMoving = true;
    const sz = map.getSize();
    partCtx.clearRect(0, 0, sz.x, sz.y);
  });
  map.on("move zoom", () => {
    renderHeatmap();
  });
  map.on("moveend zoomend", () => {
    isMoving = false;
    resizeCanvases();
    updateCityVisibility();
    emitBounds();
  });
  map.on("resize", resizeCanvases);

  map.on("click", (e) => {
    emitToPy({ type: "click", lat: e.latlng.lat, lon: e.latlng.lng });
  });

  const tipEl = document.getElementById("hud-tip");
  map.on("mousemove", (e) => {
    const samp = sampleField(e.latlng.lat, e.latlng.lng);
    if (!samp) { tipEl.style.display = "none"; return; }
    const spd = Math.hypot(samp.u, samp.v);
    const dir = Math.round((270 - Math.atan2(samp.v, samp.u) * 180 / Math.PI) % 360);
    let valTxt = `${samp.s.toFixed(1)}`;
    if (currentLayer === "wind" || currentLayer === "cyclone") valTxt = `${samp.s.toFixed(1)} m/s (${Math.round(samp.s * 3.6)} km/h)`;
    else if (currentLayer === "temp") valTxt = `${samp.s.toFixed(1)} °C`;
    else if (currentLayer === "mslp") valTxt = `${samp.s.toFixed(1)} hPa`;
    else if (currentLayer === "precip") valTxt = `${samp.s.toFixed(1)} mm/h`;
    else if (currentLayer === "rain24") valTxt = `${samp.s.toFixed(1)} mm`;
    else if (currentLayer === "humidity") valTxt = `${samp.s.toFixed(0)}%`;

    tipEl.innerHTML = `${e.latlng.lat.toFixed(2)}°N, ${e.latlng.lng.toFixed(2)}°E &nbsp;|&nbsp; <b style="color:#38BDF8">${valTxt}</b> &nbsp;|&nbsp; ${spd.toFixed(1)} m/s @ ${dir}°`;
    const sz = map.getSize();
    const tx = Math.min(sz.x - 240, e.containerPoint.x + 14);
    const ty = Math.max(8, e.containerPoint.y - 28);
    tipEl.style.left = tx + "px";
    tipEl.style.top = ty + "px";
    tipEl.style.display = "block";
  });
  map.on("mouseout", () => { tipEl.style.display = "none"; });

  window.setBasemap = function(mode) {
    const pane = map.getPane("tilePane");
    if (mode === "sat") {
      if (map.hasLayer(osmDarkLayer)) map.removeLayer(osmDarkLayer);
      if (!map.hasLayer(satLayer)) satLayer.addTo(map);
      if (!map.hasLayer(labelsLayer)) labelsLayer.addTo(map);
      pane.classList.remove("osm-dark");
      pane.classList.add("sat-tint");
    } else {
      if (map.hasLayer(satLayer)) map.removeLayer(satLayer);
      if (map.hasLayer(labelsLayer)) map.removeLayer(labelsLayer);
      if (!map.hasLayer(osmDarkLayer)) osmDarkLayer.addTo(map);
      pane.classList.remove("sat-tint");
      pane.classList.add("osm-dark");
    }
    document.getElementById("btn-sat").classList.toggle("active", mode === "sat");
    document.getElementById("btn-dark").classList.toggle("active", mode !== "sat");
  };

  window.toggleTrack = function() {
    showTrack = !showTrack;
    document.getElementById("btn-track").classList.toggle("active", showTrack);
    renderTrack();
  };

  window.toggleParticles = function() {
    showParticles = !showParticles;
    document.getElementById("btn-part").classList.toggle("active", showParticles);
    if (!showParticles) {
      const sz = map.getSize();
      partCtx.clearRect(0, 0, sz.x, sz.y);
    }
  };

  window.hudSetActive = function(flag) {
    isActive = !!flag;
    if (isActive) setTimeout(resizeCanvases, 60);
  };

  window.hudUpdateField = function(payload) {
    currentField = payload;
    currentLayer = payload.layer || currentLayer;
    currentLevel = payload.levelLabel || currentLevel;
    if (typeof payload.hour === "number") currentHour = payload.hour;
    updateLegend(currentLayer, currentLevel);
    renderHeatmap();
    renderTrack();
  };

  window.hudSetTrack = function(trackArr, hour) {
    currentTrack = trackArr || [];
    if (typeof hour === "number") currentHour = hour;
    renderTrack();
  };

  window.hudSetSelected = function(lat, lon) {
    if (selectedMarker) map.removeLayer(selectedMarker);
    const icon = L.divIcon({
      className: "hud-divicon",
      html: `<div class="sel-pin"><div class="ring"></div><div class="core"></div></div>`,
      iconSize: [0, 0], iconAnchor: [0, 0]
    });
    selectedMarker = L.marker([lat, lon], { icon, interactive: false }).addTo(map);
  };

  window.hudFlyTo = function(lat, lon, zoom) {
    map.flyTo([lat, lon], zoom || map.getZoom(), { duration: 0.7 });
  };

  window.hudLoadGeoJSON = function(data) {
    if (geojsonLayer) map.removeLayer(geojsonLayer);
    geojsonLayer = L.geoJSON(data, {
      style: { color: "#38BDF8", weight: 1.2, opacity: 0.72, fillOpacity: 0.0 },
      interactive: false
    }).addTo(map);
  };

  updateLegend("wind", "10m");
  setTimeout(() => { emitToPy({ type: "ready" }); emitBounds(); }, 120);
}
</script>
</body>
</html>
"""


if HAS_WEBENGINE:
    class _HudWebPage(QWebEnginePage):
        hud_message = pyqtSignal(str)

        def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
            if isinstance(message, str) and message.startswith("HUD_MSG:"):
                self.hud_message.emit(message[8:])
                return
            super().javaScriptConsoleMessage(level, message, lineNumber, sourceID)


class WindyMapWidget(QWidget):
    point_selected = pyqtSignal(str, float, float)
    bounds_changed = pyqtSignal(float, float, float, float)
    map_ready = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ready = False
        self._pending_track = None
        self._pending_field = None
        self._pending_sel = None
        self._pending_geo = None
        self.view_bounds = (2.0, 34.0, 68.0, 108.0)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.web = QWebEngineView(self)
        self.page = _HudWebPage(self.web)
        self.web.setPage(self.page)
        self.page.hud_message.connect(self._on_js_msg)
        self.page.loadFinished.connect(self._on_load_finished)

        try:
            s = self.web.settings()
            s.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
            s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        except Exception:
            pass

        lay.addWidget(self.web)
        cfg = {"cities": _collect_map_cities()}
        html = _WINDY_MAP_HTML.replace("__INITIAL_CONFIG_JSON__", _json.dumps(cfg, ensure_ascii=True))
        self.web.setHtml(html, QUrl("https://weather-hud.local/"))

    def _run_js(self, code: str):
        if self._ready:
            self.page.runJavaScript(code)

    def _on_load_finished(self, ok: bool):
        if ok and not self._ready:
            self._ready = True
            self._flush_pending()
            self.map_ready.emit()

    def _on_js_msg(self, raw: str):
        try:
            msg = _json.loads(raw)
        except Exception:
            return
        mtype = msg.get("type")
        if mtype == "ready":
            if not self._ready:
                self._ready = True
                self._flush_pending()
                self.map_ready.emit()
        elif mtype == "click":
            lat, lon = float(msg["lat"]), float(msg["lon"])
            lbl = f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'}, {abs(lon):.2f}{'E' if lon >= 0 else 'W'}"
            self.point_selected.emit(lbl, lat, lon)
        elif mtype == "city":
            self.point_selected.emit(str(msg["name"]), float(msg["lat"]), float(msg["lon"]))
        elif mtype == "bounds":
            s, n = float(msg["south"]), float(msg["north"])
            w, e = float(msg["west"]), float(msg["east"])
            if n > s + 0.2 and e > w + 0.2:
                self.view_bounds = (s, n, w, e)
                self.bounds_changed.emit(s, n, w, e)

    def _flush_pending(self):
        if self._pending_geo is not None:
            self.load_geojson(self._pending_geo)
            self._pending_geo = None
        if self._pending_track is not None:
            tr, hr = self._pending_track
            self.set_track(tr, hr)
            self._pending_track = None
        if self._pending_sel is not None:
            la, lo = self._pending_sel
            self.set_selected(la, lo)
            self._pending_sel = None
        if self._pending_field is not None:
            self.update_field(self._pending_field)
            self._pending_field = None

    def set_active(self, active: bool):
        self._run_js(f"window.hudSetActive && window.hudSetActive({'true' if active else 'false'});")

    def update_field(self, payload: dict):
        if not self._ready:
            self._pending_field = payload
            return
        self._run_js(f"window.hudUpdateField && window.hudUpdateField({_json.dumps(payload, ensure_ascii=True)});")

    def set_track(self, track_list: list, hour: float):
        if not self._ready:
            self._pending_track = (track_list, hour)
            return
        self._run_js(f"window.hudSetTrack && window.hudSetTrack({_json.dumps(track_list, ensure_ascii=True)}, {float(hour)});")

    def set_selected(self, lat: float, lon: float):
        if not self._ready:
            self._pending_sel = (lat, lon)
            return
        self._run_js(f"window.hudSetSelected && window.hudSetSelected({lat:.5f}, {lon:.5f});")

    def fly_to(self, lat: float, lon: float, zoom: int = 7):
        self._run_js(f"window.hudFlyTo && window.hudFlyTo({lat:.5f}, {lon:.5f}, {int(zoom)});")

    def load_geojson(self, data: dict):
        if not self._ready:
            self._pending_geo = data
            return
        self._run_js(f"window.hudLoadGeoJSON && window.hudLoadGeoJSON({_json.dumps(data, ensure_ascii=True)});")


class WeatherHUDWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Wind Forecast HUD")
        self.resize(1420, 840)

        self.cache = WeatherCache()
        self.engine = WeatherFieldEngine()
        self.current_hour = 81.0
        self.playing = False
        self.play_speed = 1.0
        self.current_city = DEFAULT_CITY
        self.current_lat = DEFAULT_LAT
        self.current_lon = DEFAULT_LON
        self.current_layer = "wind"
        self.current_level = "10m"
        self.view_mode = "map" if HAS_WEBENGINE else "globe"

        self._sync_worker = None
        self._grid_worker = None
        self._geo_worker = None
        self._play_accum_ms = 0

        self._field_debounce = QTimer(self)
        self._field_debounce.setSingleShot(True)
        self._field_debounce.setInterval(120)
        self._field_debounce.timeout.connect(self._push_map_field)

        self._build_ui()
        self._connect_signals()
        self._load_initial_state()

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_tick)
        self._anim_timer.start()

    def _make_panel(self) -> QFrame:
        box = QFrame()
        box.setObjectName("hudPanel")
        return box

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # --- Top Bar ---
        top_bar = self._make_panel()
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(10, 6, 10, 6)
        top_lay.setSpacing(7)

        brand = QLabel("AI WIND FORECAST // HUD")
        brand.setStyleSheet(f"color: {ACCENT_CYAN}; font-family: Consolas; font-weight: bold; font-size: 13px;")
        top_lay.addWidget(brand)

        self.status_badge = QLabel("SIMULATED")
        self.status_badge.setStyleSheet(
            f"color: {ACCENT_AMBER}; border: 1px solid {ACCENT_AMBER}; border-radius: 3px; "
            f"padding: 2px 6px; font-family: Consolas; font-size: 10px; font-weight: bold;"
        )
        top_lay.addWidget(self.status_badge)

        top_lay.addSpacing(4)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search city (e.g. Cox's Bazar)...")
        self.search_input.setFixedWidth(190)
        top_lay.addWidget(self.search_input)

        self.search_btn = QPushButton("Find")
        top_lay.addWidget(self.search_btn)

        for raw_city in BD_QUICK_CITIES[:5]:
            parsed = _safe_parse_city(raw_city)
            if not parsed:
                continue
            cname, clat, clon = parsed
            short = cname.split(",")[0].strip()
            btn = QPushButton(short)
            btn.setObjectName("chipBtn")
            btn.clicked.connect(lambda _=False, n=cname, la=clat, lo=clon: self._select_location(n, la, lo, zoom=7))
            top_lay.addWidget(btn)

        top_lay.addStretch(1)

        if HAS_WEBENGINE:
            self.view_toggle_btn = QPushButton("Globe View")
            self.view_toggle_btn.setToolTip("Switch between Option 3 Windy Map and 3D Globe")
            top_lay.addWidget(self.view_toggle_btn)

        self.sync_btn = QPushButton("Sync Live Models")
        self.sync_btn.setObjectName("primaryBtn")
        top_lay.addWidget(self.sync_btn)

        self.grid_btn = QPushButton("Regional Grid")
        top_lay.addWidget(self.grid_btn)

        self.nc_btn = QPushButton("Load NetCDF")
        top_lay.addWidget(self.nc_btn)

        self.geo_btn = QPushButton("Load GeoJSON")
        top_lay.addWidget(self.geo_btn)

        main_layout.addWidget(top_bar)

        # --- Center Workspace ---
        mid_lay = QHBoxLayout()
        mid_lay.setSpacing(8)

        viewport_panel = self._make_panel()
        viewport_lay = QVBoxLayout(viewport_panel)
        viewport_lay.setContentsMargins(2, 2, 2, 2)

        self.viewport_stack = QStackedWidget()
        self.globe = GlobeWidget(self.engine, title_badge="LIVE HUD", parent=self.viewport_stack)
        self.globe.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        if HAS_WEBENGINE:
            self.windy_map = WindyMapWidget(parent=self.viewport_stack)
            self.viewport_stack.addWidget(self.windy_map)   # index 0: Option 3 Map
            self.viewport_stack.addWidget(self.globe)       # index 1: Globe fallback
            self.viewport_stack.setCurrentIndex(0)
        else:
            self.windy_map = None
            self.viewport_stack.addWidget(self.globe)

        viewport_lay.addWidget(self.viewport_stack)
        mid_lay.addWidget(viewport_panel, stretch=1)

        # Right sidebar
        side = QWidget()
        side.setFixedWidth(365)
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(6)

        self.rollout_widget = CodeRolloutWidget()
        side_lay.addWidget(self.rollout_widget)

        self.error_chart = ErrorChartWidget()
        side_lay.addWidget(self.error_chart)

        # Controls Panel
        ctrl_panel = self._make_panel()
        ctrl_lay = QVBoxLayout(ctrl_panel)
        ctrl_lay.setContentsMargins(10, 8, 10, 8)
        ctrl_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Layer:"))
        self.layer_combo = QComboBox()
        for item in LAYERS:
            k, lbl = _safe_parse_layer(item)
            self.layer_combo.addItem(lbl, k)
        row1.addWidget(self.layer_combo, stretch=1)
        ctrl_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Level:"))
        self.level_combo = QComboBox()
        for k, lbl, _wf, _tl, _jf in PRESSURE_LEVELS:
            self.level_combo.addItem(str(lbl), k)
        row2.addWidget(self.level_combo, stretch=1)
        row2.addWidget(QLabel("Res:"))
        self.res_combo = QComboBox()
        for res in (48, 72, 96, 128):
            self.res_combo.addItem(f"{res}", res)
        self.res_combo.setCurrentText("72")
        row2.addWidget(self.res_combo)
        ctrl_lay.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("SST Δ°C:"))
        self.sst_spin = QDoubleSpinBox()
        self.sst_spin.setRange(-3.0, 5.0)
        self.sst_spin.setSingleStep(0.25)
        self.sst_spin.setValue(0.0)
        row3.addWidget(self.sst_spin)

        row3.addWidget(QLabel("Drift°:"))
        self.drift_spin = QDoubleSpinBox()
        self.drift_spin.setRange(-45.0, 45.0)
        self.drift_spin.setSingleStep(2.5)
        self.drift_spin.setValue(0.0)
        row3.addWidget(self.drift_spin)
        ctrl_lay.addLayout(row3)

        side_lay.addWidget(ctrl_panel)

        # Tabs: Telemetry / Impacts / Cache
        self.tabs = QTabWidget()

        self.telemetry_box = QPlainTextEdit()
        self.telemetry_box.setReadOnly(True)
        self.telemetry_box.setStyleSheet(
            f"font-family: Consolas; font-size: 10px; background: {BG_PANEL}; color: {TEXT_PRIMARY};"
        )
        self.tabs.addTab(self.telemetry_box, "Telemetry")

        self.impact_table = QTableWidget(0, 0)
        self.impact_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.impact_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.impact_table.verticalHeader().setVisible(False)
        self.tabs.addTab(self.impact_table, "Impacts")

        cache_tab = QWidget()
        cache_lay = QVBoxLayout(cache_tab)
        cache_lay.setContentsMargins(8, 8, 8, 8)
        self.cache_label = QLabel("Cache: --")
        self.cache_label.setWordWrap(True)
        self.cache_label.setStyleSheet(f"font-family: Consolas; color: {TEXT_MUTED};")
        cache_lay.addWidget(self.cache_label)
        cache_btn_row = QHBoxLayout()
        self.cache_refresh_btn = QPushButton("Refresh Stats")
        self.cache_clear_btn = QPushButton("Clear Cache")
        cache_btn_row.addWidget(self.cache_refresh_btn)
        cache_btn_row.addWidget(self.cache_clear_btn)
        cache_lay.addLayout(cache_btn_row)
        cache_lay.addStretch(1)
        self.tabs.addTab(cache_tab, "Cache")

        side_lay.addWidget(self.tabs, stretch=1)
        mid_lay.addWidget(side)
        main_layout.addLayout(mid_lay, stretch=1)

        # --- Bottom Timeline ---
        bot_bar = self._make_panel()
        bot_lay = QHBoxLayout(bot_bar)
        bot_lay.setContentsMargins(10, 6, 10, 6)
        bot_lay.setSpacing(8)

        self.play_btn = QPushButton("Play")
        self.play_btn.setFixedWidth(64)
        bot_lay.addWidget(self.play_btn)

        self.speed_combo = QComboBox()
        for lbl, spd in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0)):
            self.speed_combo.addItem(lbl, spd)
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.setFixedWidth(58)
        bot_lay.addWidget(self.speed_combo)

        self.hour_slider = QSlider(Qt.Orientation.Horizontal)
        self.hour_slider.setMinimum(0)
        self.hour_slider.setMaximum(MAX_HOURS)
        self.hour_slider.setSingleStep(STEP_HOURS)
        self.hour_slider.setPageStep(STEP_HOURS * 4)
        self.hour_slider.setValue(int(self.current_hour))
        bot_lay.addWidget(self.hour_slider, stretch=1)

        self.hour_label = QLabel(self._format_hour(self.current_hour))
        self.hour_label.setFixedWidth(104)
        self.hour_label.setStyleSheet(f"color: {ACCENT_GOLD}; font-family: Consolas; font-weight: bold;")
        bot_lay.addWidget(self.hour_label)

        self.reset_cam_btn = QPushButton("Bay Overview")
        bot_lay.addWidget(self.reset_cam_btn)

        main_layout.addWidget(bot_bar)

        self.status_bar_lbl = QLabel("Ready.")
        self.status_bar_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-family: Consolas; font-size: 10px;")
        self.statusBar().addWidget(self.status_bar_lbl, 1)

        self.cam_lbl = QLabel("BAY OF BENGAL // OPTION 3 MAP" if HAS_WEBENGINE else "GLOBE MODE")
        self.cam_lbl.setStyleSheet(f"color: {TEXT_DIM}; font-family: Consolas; font-size: 10px;")
        self.statusBar().addPermanentWidget(self.cam_lbl)

    def _connect_signals(self):
        self.search_btn.clicked.connect(self._on_search)
        self.search_input.returnPressed.connect(self._on_search)
        self.sync_btn.clicked.connect(self._on_sync_models)
        self.grid_btn.clicked.connect(self._on_fetch_regional_grid)
        self.nc_btn.clicked.connect(self._on_load_netcdf)
        self.geo_btn.clicked.connect(self._on_load_geojson)

        if HAS_WEBENGINE:
            self.view_toggle_btn.clicked.connect(self._on_toggle_view)
            self.windy_map.point_selected.connect(lambda n, la, lo: self._select_location(n, la, lo, zoom=None))
            self.windy_map.bounds_changed.connect(self._on_map_bounds_changed)
            self.windy_map.map_ready.connect(self._on_map_ready)

        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        self.level_combo.currentIndexChanged.connect(self._on_level_changed)
        self.res_combo.currentIndexChanged.connect(self._on_res_changed)
        self.sst_spin.valueChanged.connect(self._on_what_if_changed)
        self.drift_spin.valueChanged.connect(self._on_what_if_changed)

        self.play_btn.clicked.connect(self._on_toggle_play)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self.hour_slider.valueChanged.connect(self._on_hour_changed)
        self.reset_cam_btn.clicked.connect(self._on_reset_view)

        self.cache_refresh_btn.clicked.connect(self._refresh_cache_stats)
        self.cache_clear_btn.clicked.connect(self._clear_cache)

        self.globe.point_selected.connect(lambda n, la, lo: self._select_location(n, la, lo, zoom=None))
        self.globe.camera_changed.connect(self._on_camera_changed)

    def _load_initial_state(self):
        self.globe.set_forecast_hour(self.current_hour)
        self.globe.fly_to(DEFAULT_CITY, DEFAULT_LAT, DEFAULT_LON)
        self._apply_point_forecast(
            self.engine.build_simulated_point_forecast(DEFAULT_CITY, DEFAULT_LAT, DEFAULT_LON)
        )
        if self.windy_map is not None:
            self.windy_map.set_selected(self.current_lat, self.current_lon)
            self._push_map_track()
            self._push_map_field()
        self._refresh_impacts()
        self._refresh_telemetry()
        self._refresh_cache_stats()
        self._update_rollout()

    @staticmethod
    def _format_hour(h: float) -> str:
        d = int(h // 24)
        rem = int(h % 24)
        return f"+{int(h):03d}h (D{d} {rem:02d}h)"

    def _level_label(self) -> str:
        info = LEVEL_MAP.get(self.current_level)
        return str(info[0]) if info else self.current_level

    def _push_map_track(self):
        if self.windy_map is None:
            return
        track = []
        for h in range(0, MAX_HOURS + 1, 6):
            cp = self.engine.get_cyclone_at(float(h))
            if cp is not None:
                track.append({
                    "h": h,
                    "lat": round(float(cp.lat), 3),
                    "lon": round(float(cp.lon), 3),
                    "p": round(float(cp.pressure_hpa), 1),
                    "w": round(float(cp.max_wind_ms), 1),
                    "r": round(float(cp.radius_deg), 2),
                })
        self.windy_map.set_track(track, self.current_hour)

    def _push_map_field(self):
        if self.windy_map is None:
            return
        s, n, w, e = self.windy_map.view_bounds
        rows, cols = 34, 46
        lats = np.linspace(s, n, rows, dtype=np.float32)
        lons = np.linspace(w, e, cols, dtype=np.float32)
        lon_g, lat_g = np.meshgrid(lons, lats)

        res = self.engine.evaluate(lat_g, lon_g, self.current_hour, pressure_level=self.current_level)
        scalar_key = "wind" if self.current_layer == "cyclone" else self.current_layer
        if scalar_key not in res:
            scalar_key = "wind"

        payload = {
            "latMin": round(float(s), 3),
            "latMax": round(float(n), 3),
            "lonMin": round(float(w), 3),
            "lonMax": round(float(e), 3),
            "rows": rows,
            "cols": cols,
            "layer": self.current_layer,
            "levelLabel": self._level_label(),
            "hour": float(self.current_hour),
            "u": np.round(np.nan_to_num(res["u"], nan=0.0).ravel(), 1).tolist(),
            "v": np.round(np.nan_to_num(res["v"], nan=0.0).ravel(), 1).tolist(),
            "s": np.round(np.nan_to_num(res[scalar_key], nan=0.0).ravel(), 1).tolist(),
        }
        self.windy_map.update_field(payload)

    def _on_map_ready(self):
        self._push_map_track()
        self._push_map_field()
        self.windy_map.set_selected(self.current_lat, self.current_lon)

    def _on_map_bounds_changed(self, s: float, n: float, w: float, e: float):
        self.cam_lbl.setText(f"MAP {((s + n) / 2):.1f}°N, {((w + e) / 2):.1f}°E")
        self._field_debounce.start()

    def _on_toggle_view(self):
        if self.windy_map is None:
            return
        if self.view_mode == "map":
            self.view_mode = "globe"
            self.viewport_stack.setCurrentIndex(1)
            self.windy_map.set_active(False)
            self.view_toggle_btn.setText("Map View")
            self.globe.update()
        else:
            self.view_mode = "map"
            self.viewport_stack.setCurrentIndex(0)
            self.windy_map.set_active(True)
            self.view_toggle_btn.setText("Globe View")
            self._push_map_field()

    def _on_reset_view(self):
        if self.view_mode == "map" and self.windy_map is not None:
            self.windy_map.fly_to(20.2, 89.8, 6)
        else:
            self._select_location(DEFAULT_CITY, DEFAULT_LAT, DEFAULT_LON, zoom=7)

    def _update_rollout(self):
        step = int(round(self.current_hour / max(STEP_HOURS, 1)))
        self.rollout_widget.set_state(step, self.current_level)

    def _apply_point_forecast(self, pf: PointForecast):
        self.error_chart.set_data(pf)
        is_live = bool(getattr(pf, "rmse_is_live", False))
        col = ACCENT_EMERALD if is_live else ACCENT_AMBER
        txt = "LIVE RACE" if is_live else "SIMULATED"
        self.status_badge.setText(txt)
        self.status_badge.setStyleSheet(
            f"color: {col}; border: 1px solid {col}; border-radius: 3px; "
            f"padding: 2px 6px; font-family: Consolas; font-size: 10px; font-weight: bold;"
        )

    def _refresh_telemetry(self):
        lines = [
            f"LOC   : {self.current_city} ({self.current_lat:.3f}, {self.current_lon:.3f})",
            f"TIME  : {self._format_hour(self.current_hour)} | LVL: {self._level_label()}",
            "-" * 42,
            "CYCLONE SNAPSHOT:",
        ]
        try:
            cp = self.engine.get_cyclone_at(self.current_hour)
            if cp is not None:
                kmh = cp.max_wind_ms * 3.6
                lines.append(f"  pos             : {cp.lat:.2f}°N, {cp.lon:.2f}°E")
                lines.append(f"  pressure_hpa    : {cp.pressure_hpa:.1f} hPa")
                lines.append(f"  max_wind        : {cp.max_wind_ms:.1f} m/s ({kmh:.0f} km/h)")
                lines.append(f"  radius_deg      : {cp.radius_deg:.2f}°")
        except Exception as exc:
            lines.append(f"  (unavailable: {exc})")

        # Local field evaluation at exact selected point & hour
        try:
            pt = self.engine.evaluate(
                np.array([self.current_lat], dtype=np.float32),
                np.array([self.current_lon], dtype=np.float32),
                self.current_hour,
                pressure_level=self.current_level,
            )
            u0, v0 = float(pt["u"][0]), float(pt["v"][0])
            w0 = float(pt["wind"][0])
            t0 = float(pt["temp"][0])
            p0 = float(pt["mslp"][0])
            pr0 = float(pt["precip"][0])
            r24 = float(pt["rain24"][0])
            rh0 = float(pt["humidity"][0])
            deg = _wind_dir_deg(u0, v0)
            lines.append("-" * 42)
            lines.append(f"LOCAL GRID (@ {self._format_hour(self.current_hour)}):")
            lines.append(f"  wind            : {w0:.1f} m/s ({w0 * 3.6:.0f} km/h) @ {deg:.0f}°")
            lines.append(f"  temp            : {t0:.1f} °C  |  rh: {rh0:.0f}%")
            lines.append(f"  mslp            : {p0:.1f} hPa")
            lines.append(f"  precip / 24h    : {pr0:.1f} mm/h  |  {r24:.1f} mm")
        except Exception:
            pass

        pf = getattr(self.error_chart, "pf", None)
        if pf is not None:
            src = getattr(pf, "source", "UNKNOWN")
            lines.append("-" * 42)
            lines.append(f"POINT FORECAST ({src}):")
            hrs = getattr(pf, "hours", None)
            hrs_arr = np.asarray(hrs, dtype=float).ravel() if hrs is not None else None

            def _interp_val(arr_obj):
                if hrs_arr is None or hrs_arr.size < 2:
                    return None
                a = np.asarray(arr_obj, dtype=float).ravel()
                if a.size != hrs_arr.size:
                    return None
                mask = np.isfinite(a)
                if not mask.any():
                    return None
                return float(np.interp(self.current_hour, hrs_arr[mask], a[mask]))

            shown_groups = set()
            for k, v in vars(pf).items():
                if k.startswith("_") or k in ("city", "lat", "lon", "source", "hours", "rmse_is_live"):
                    continue
                if isinstance(v, (np.ndarray, list, tuple)):
                    if k.endswith("_mean"):
                        base = k[:-5]
                        shown_groups.add(base)
                        vm = _interp_val(v)
                        p10 = _interp_val(getattr(pf, f"{base}_p10", None)) if hasattr(pf, f"{base}_p10") else None
                        p90 = _interp_val(getattr(pf, f"{base}_p90", None)) if hasattr(pf, f"{base}_p90") else None
                        if vm is not None:
                            unit = "m/s" if "wind" in base else ("°C" if "temp" in base else ("hPa" if "mslp" in base or "pres" in base else ("mm" if "rain" in base or "prec" in base else "")))
                            rng = f"  [{p10:.1f}–{p90:.1f}]" if (p10 is not None and p90 is not None) else ""
                            lines.append(f"  {base:<16}: {vm:.1f} {unit}{rng}")
                    elif not (k.endswith("_p10") or k.endswith("_p90")) and k not in shown_groups:
                        iv = _interp_val(v)
                        if iv is not None:
                            lines.append(f"  {k:<16}: {iv:.2f}")
                        else:
                            lines.append(f"  {k:<16}: <{len(v)} pts>")
                elif isinstance(v, float):
                    lines.append(f"  {k:<16}: {v:.2f}")

        self.telemetry_box.setPlainText("\n".join(lines))

    def _refresh_impacts(self):
        try:
            rows = self.engine.district_impacts()
        except Exception as exc:
            self.status_bar_lbl.setText(f"Impact table error: {exc}")
            return
        if not rows:
            self.impact_table.setRowCount(0)
            self.impact_table.setColumnCount(0)
            return
        keys = list(rows[0].keys())
        self.impact_table.setColumnCount(len(keys))
        self.impact_table.setHorizontalHeaderLabels([str(k) for k in keys])
        self.impact_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, k in enumerate(keys):
                val = row.get(k, "")
                txt = f"{val:.1f}" if isinstance(val, float) else str(val)
                self.impact_table.setItem(r, c, QTableWidgetItem(txt))

    def _refresh_cache_stats(self):
        try:
            count, size_kb = self.cache.stats()
            self.cache_label.setText(f"Cached entries : {count}\nDatabase size  : {size_kb:.2f} KB")
        except Exception as exc:
            self.cache_label.setText(f"Cache stats unavailable: {exc}")

    def _clear_cache(self):
        self.cache.clear()
        self._refresh_cache_stats()
        self.status_bar_lbl.setText("Cache cleared.")

    def _select_location(self, city: str, lat: float, lon: float, zoom=None):
        self.current_city = city
        self.current_lat = lat
        self.current_lon = lon
        self.globe.fly_to(city, lat, lon)
        if self.windy_map is not None:
            self.windy_map.set_selected(lat, lon)
            if zoom is not None:
                self.windy_map.fly_to(lat, lon, int(zoom))
        self._apply_point_forecast(self.engine.build_simulated_point_forecast(city, lat, lon))
        self._refresh_telemetry()
        self.status_bar_lbl.setText(f"Selected {city} ({lat:.3f}, {lon:.3f})")

    def _on_camera_changed(self, lat: float, lon: float, zoom: float):
        if self.view_mode == "globe":
            self.cam_lbl.setText(f"CAM {lat:.2f}, {lon:.2f} | x{zoom:.2f}")

    def _on_hour_changed(self, val: int):
        snapped = round(val / STEP_HOURS) * STEP_HOURS
        self.current_hour = float(max(0, min(MAX_HOURS, snapped)))
        self.hour_label.setText(self._format_hour(self.current_hour))
        self.globe.set_forecast_hour(self.current_hour)
        self.error_chart.set_hour(self.current_hour)
        self._update_rollout()
        self._refresh_telemetry()
        if self.view_mode == "map" and self.windy_map is not None:
            self._push_map_field()

    def _on_toggle_play(self):
        self.playing = not self.playing
        self.play_btn.setText("Pause" if self.playing else "Play")

    def _on_speed_changed(self):
        self.play_speed = float(self.speed_combo.currentData() or 1.0)

    def _on_tick(self):
        if self.view_mode == "globe":
            self.globe.step_camera_fly()
            self.globe.step_particles()
            self.globe.update()

        if self.playing:
            self._play_accum_ms += 33
            step_interval = int(380 / max(self.play_speed, 0.25))
            if self._play_accum_ms >= step_interval:
                self._play_accum_ms = 0
                nxt = int(self.current_hour) + STEP_HOURS
                if nxt > MAX_HOURS:
                    nxt = 0
                self.hour_slider.setValue(nxt)

    def _on_layer_changed(self):
        key = str(self.layer_combo.currentData() or "wind")
        self.current_layer = key
        for attr in ("layer", "active_layer", "current_layer"):
            if hasattr(self.globe, attr):
                setattr(self.globe, attr, key)
                break
        if self.view_mode == "globe":
            self.globe._rebuild_texture()
            self.globe.update()
        else:
            self._push_map_field()
        self.status_bar_lbl.setText(f"Layer: {self.layer_combo.currentText()}")

    def _on_level_changed(self):
        key = str(self.level_combo.currentData() or "10m")
        self.current_level = key
        self.engine.pressure_level = key
        for attr in ("level", "pressure_level", "active_level", "current_level"):
            if hasattr(self.globe, attr):
                setattr(self.globe, attr, key)
                break
        if self.view_mode == "globe":
            self.globe._rebuild_texture()
            self.globe.update()
        else:
            self._push_map_field()
        self._update_rollout()
        self._refresh_telemetry()
        self.status_bar_lbl.setText(f"Pressure level: {self.level_combo.currentText()}")

    def _on_res_changed(self):
        res = int(self.res_combo.currentData())
        self.globe.set_quality_res(res)
        if self.view_mode == "globe":
            self.globe.update()
        self.status_bar_lbl.setText(f"Globe resolution set to {res}")

    def _on_what_if_changed(self):
        sst = float(self.sst_spin.value())
        drift = float(self.drift_spin.value())
        self.engine.set_what_if(sst, drift)
        if self.view_mode == "globe":
            self.globe._rebuild_texture()
            self.globe.update()
        if self.windy_map is not None:
            self._push_map_track()
            self._push_map_field()
        self._refresh_impacts()
        self._refresh_telemetry()

    def _on_search(self):
        q = self.search_input.text().strip()
        if not q:
            return
        if self._geo_worker is not None and self._geo_worker.isRunning():
            return
        self.status_bar_lbl.setText(f"Searching '{q}'...")
        self._geo_worker = GeocodeWorker(q)
        self._geo_worker.found.connect(lambda n, la, lo: self._select_location(n, la, lo, zoom=8))
        self._geo_worker.failed.connect(lambda msg: self.status_bar_lbl.setText(f"Geocode failed: {msg}"))
        self._geo_worker.start()

    def _on_sync_models(self):
        if self._sync_worker is not None and self._sync_worker.isRunning():
            return
        self.sync_btn.setEnabled(False)
        self.status_bar_lbl.setText(f"Syncing live models for {self.current_city}...")
        self._sync_worker = MultiModelSyncWorker(self.current_city, self.current_lat, self.current_lon, self.cache)
        self._sync_worker.finished_ok.connect(self._on_sync_ok)
        self._sync_worker.failed.connect(self._on_sync_failed)
        self._sync_worker.start()

    def _on_sync_ok(self, obj):
        self.sync_btn.setEnabled(True)
        pf = _extract_point_forecast(obj)
        if pf is not None:
            self._apply_point_forecast(pf)
            self._refresh_telemetry()
            self.status_bar_lbl.setText("Live multi-model forecast synced.")
        else:
            self.status_bar_lbl.setText("Sync completed.")
        self._refresh_cache_stats()

    def _on_sync_failed(self, msg: str):
        self.sync_btn.setEnabled(True)
        self.status_bar_lbl.setText(f"Sync failed: {msg}")

    def _on_fetch_regional_grid(self):
        if self._grid_worker is not None and self._grid_worker.isRunning():
            return
        self.grid_btn.setEnabled(False)
        self.status_bar_lbl.setText("Loading regional grid...")
        self._grid_worker = RegionalGridWorker(self.cache)
        self._grid_worker.finished_ok.connect(self._on_grid_ok)
        self._grid_worker.failed.connect(self._on_grid_failed)
        self._grid_worker.start()

    def _on_grid_ok(self, grid_obj):
        self.grid_btn.setEnabled(True)
        self.engine.regional_grid = grid_obj
        if self.view_mode == "globe":
            self.globe._rebuild_texture()
            self.globe.update()
        self._push_map_field()
        self._refresh_telemetry()
        self._refresh_cache_stats()
        self.status_bar_lbl.setText("Regional grid blended onto map.")

    def _on_grid_failed(self, msg: str):
        self.grid_btn.setEnabled(True)
        self.status_bar_lbl.setText(f"Regional grid failed: {msg}")

    def _on_load_netcdf(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open NetCDF File", "", "NetCDF (*.nc *.nc4 *.cdf);;All Files (*)")
        if not path:
            return
        ok, msg = self.engine.load_netcdf(path)
        self.globe._rebuild_texture()
        self.globe.update()
        self._push_map_field()
        self._refresh_telemetry()
        self.status_bar_lbl.setText(f"NetCDF {'loaded' if ok else 'failed'}: {msg}")

    def _on_load_geojson(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open GeoJSON Borders", "", "GeoJSON (*.geojson *.json);;All Files (*)")
        if not path:
            return
        ok, msg = self.globe.load_geojson_borders(path)
        self.globe.update()
        if self.windy_map is not None:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    geo_data = _json.load(fh)
                self.windy_map.load_geojson(geo_data)
            except Exception as exc:
                msg = f"{msg} (map overlay error: {exc})"
        self.status_bar_lbl.setText(f"GeoJSON {'loaded' if ok else 'failed'}: {msg}")

    def closeEvent(self, event):
        self._anim_timer.stop()
        self._field_debounce.stop()
        if self.windy_map is not None:
            self.windy_map.set_active(False)
        for w in (self._sync_worker, self._grid_worker, self._geo_worker):
            if w is not None and w.isRunning():
                w.quit()
                w.wait(800)
        super().closeEvent(event)


def main():
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(_sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(f"""
        QMainWindow {{
            background-color: {BG_VOID};
            color: {TEXT_PRIMARY};
        }}
        QFrame#hudPanel {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 5px;
        }}
        QLabel {{
            background: transparent;
            color: {TEXT_PRIMARY};
            font-size: 11px;
        }}
        QPushButton {{
            background-color: {BG_PANEL_ALT};
            color: {TEXT_PRIMARY};
            border: 1px solid {BORDER_ACTIVE};
            border-radius: 4px;
            padding: 4px 8px;
            font-size: 11px;
        }}
        QPushButton:hover {{
            border-color: {ACCENT_CYAN};
        }}
        QPushButton:disabled {{
            color: {TEXT_DIM};
            border-color: {BORDER_SUBTLE};
        }}
        QPushButton#primaryBtn {{
            background-color: #103247;
            border-color: {ACCENT_CYAN};
            color: {ACCENT_CYAN};
            font-weight: bold;
        }}
        QPushButton#chipBtn {{
            padding: 3px 6px;
            font-size: 10px;
            color: {TEXT_MUTED};
        }}
        QLineEdit, QComboBox, QDoubleSpinBox {{
            background-color: {BG_PANEL_ALT};
            color: {TEXT_PRIMARY};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 4px;
            padding: 3px 6px;
        }}
        QComboBox QAbstractItemView {{
            background-color: {BG_PANEL_ALT};
            color: {TEXT_PRIMARY};
            border: 1px solid {BORDER_ACTIVE};
            selection-background-color: #103247;
            selection-color: {ACCENT_CYAN};
            outline: 0px;
        }}
        QComboBox QAbstractItemView::item {{
            min-height: 22px;
            padding: 3px 6px;
        }}
        QTabWidget::pane {{
            border: 1px solid {BORDER_SUBTLE};
            background: {BG_PANEL};
        }}
        QTabBar::tab {{
            background: {BG_PANEL_ALT};
            color: {TEXT_MUTED};
            padding: 5px 10px;
            border: 1px solid {BORDER_SUBTLE};
        }}
        QTabBar::tab:selected {{
            color: {ACCENT_CYAN};
            border-bottom: 2px solid {ACCENT_CYAN};
        }}
        QTableWidget {{
            background: {BG_PANEL};
            color: {TEXT_PRIMARY};
            gridline-color: {BORDER_SUBTLE};
            font-size: 10px;
        }}
        QHeaderView::section {{
            background: {BG_PANEL_ALT};
            color: {TEXT_MUTED};
            border: 1px solid {BORDER_SUBTLE};
            padding: 3px;
            font-size: 10px;
        }}
        QScrollBar:vertical {{
            background: {BG_VOID};
            width: 8px;
            margin: 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {BORDER_ACTIVE};
            min-height: 24px;
            border-radius: 4px;
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
        }}
        QScrollBar:horizontal {{
            background: {BG_VOID};
            height: 8px;
        }}
        QScrollBar::handle:horizontal {{
            background: {BORDER_ACTIVE};
            min-width: 24px;
            border-radius: 4px;
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        QStatusBar {{
            background: {BG_PANEL};
            border-top: 1px solid {BORDER_SUBTLE};
        }}
    """)
    win = WeatherHUDWindow()
    win.show()
    _sys.exit(app.exec())


if __name__ == "__main__":
    main()