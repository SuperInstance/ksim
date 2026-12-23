# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-24

### Added

- Initial release.
- 1D Kuramoto-Sivashinsky spectral simulator with dealiased ETDRK4
  (Kassam & Trefethen 2005 contour-integral coefficients).
- Quench protocol: mid-flight viscosity changes via `set_nu`.
- Branch-restore snapshotting: `snapshot()` / `restore()` bitwise round-trip.
- Three hardened invariants from the relam research program:
  solution-spectrum dealiasing (2/3 rule), per-step Hermitian projection,
  real-field-only diagnostics.
- Python parity fixture test (<1e-9 relative energy agreement, t = 10).
- Linear-theory validation of ETDRK4 coefficients (1e-9).

[0.1.0]: https://github.com/SuperInstance/ksim/releases/tag/v0.1.0
