# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0]

### Fixed

- The 2/3 mask was applied only at the end of each `advance` call, so the result depended on how a run was split. It now holds at every step.
- Non-finite or negative `nu`, non-finite spectra, snapshots of another size and very large `n` are errors instead of NaN or a panic.
- `fft` returns `false` for a length that is not a power of two.

### Changed

- `set_nu` and `restore` return `Result`. `l`, `n`, `h`, `nu`, `t` are read through methods.
- `from_spectrum` removes the mean, Nyquist mode and non-Hermitian part at once rather than on the first step.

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
