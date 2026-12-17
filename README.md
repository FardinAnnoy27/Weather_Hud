# AI Wind Forecast & Cyclone Tracking HUD

Desktop weather visualization and cyclone-tracking HUD built with **Python**, **PyQt6**, and a Windy-style interactive **Leaflet** map focused on Bangladesh and the Bay of Bengal.

## Features

- **Interactive Windy-Style Map:** Esri World Imagery satellite basemap with dark OSM toggle, zoom-aware Bangladesh city/district labels, and Mercator-aligned HTML5 Canvas heatmaps.
- **7 Weather Layers & 5 Pressure Levels:** Wind, 2m Temp, MSLP, Precip, Humidity, 24h Rain, and Cyclone Wind across 10m, 100m, 850 hPa, 500 hPa, and 250 hPa.
- **Animated Wind Streamlines:** ~1,150 canvas particles with live hover tooltips.
- **Cyclone Track & Cone of Uncertainty:** Dynamic storm eye tracking, dashed forecast track, milestone pills, and expanding uncertainty cone.
- **What-If Controls:** Live SST anomaly (-3.0 to +5.0 C) and steering drift (-45 to +45 deg) sliders.
- **Data & Diagnostics:** Multi-model sync with SQLite caching, regional grid blending, NetCDF (.nc) & GeoJSON loading, Telemetry tab, coastal Impacts table, timeline playback (0.5x-4x), and switchable 3D Globe view.

> **Note:** Default cyclone track and wind field run in simulated scenario mode alongside the live multi-model sync pipeline.

## Setup & Run (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ai_wind_forecast.py
```

*(On Windows, keep PyQt6 and PyQt6-WebEngine on matching 6.8.x versions to avoid QtCore DLL load mismatches.)*

## Optional Overlays

- **GeoJSON Borders:** Use **Load GeoJSON** to overlay custom country/district boundaries.
- **NetCDF Data:** Use **Load NetCDF** to load local .nc / .nc4 / .cdf forecast files.

## License

MIT
