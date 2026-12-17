# Repository map

## Current release

The latest repository release is **v9.1.0**. The project is a collection of
standalone modules with independent version numbers; the repository release
number does not replace each module's own version.

## Module catalog

| Module | Version | Role |
| --- | --- | --- |
| `tsunami_gear.py` | 9.1.0 | Tsunami and coastal alert fusion |
| `horolog_monolith.py` | 7.3.0 | Fused, high-throughput Horolog engine |
| `escapement_command.py`, `escapement_v6.py` | 6.9.0 | Command hierarchy and vectorized army |
| `escapement_one.py` | 6.2.0 | Self-contained single-file army |
| `compound_flood_gear.py` | 1.2.0 | Nonlinear compound-flood coupling |
| `cross_channel_gear.py` | 1.0.0 | Cross-channel diagnostics |
| `level_ramp_gear.py` | 1.0.2 | Level and flash-flood detection |
| `seasonal_river_gear.py` | 1.0.0 | Seasonal river monitoring |
| `tornado_vortex_gear.py` | 1.3.0 | Tornado-vortex monitoring |
| `nexrad_pure.py` | — | Pure-Python NEXRAD support |
| `horolog_escapement.py` | 5.1.0 | Original standalone signal-connection engine |

## Validation and notes

- `tests/test_certification.py` is the certification/self-test entry point.
- `docs/GAUNTLET_NOTES.md` records validation notes.
- `README.md` is the overview and benchmark narrative; check module source headers
  for module-specific versions and the GitHub Releases page for repository releases.

Modules are intentionally kept at the repository root because they are imported
directly by one another and by the certification script.
