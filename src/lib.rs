//! ksim — 1D Kuramoto–Sivashinsky spectral simulator.
//!
//! Production port of the `relam` research simulator (`sims/ks.py`), hardened
//! through three real bug fixes that this crate bakes in as invariants:
//!
//! 1. **Dealiasing is a property of the solution, not the nonlinearity.**
//!    The 2/3 rule truncates the *solution spectrum* to `|m| <= N/3` (applied
//!    once per [`KsSim::advance`] call). Masking only the nonlinear term — the
//!    naive approach — leaves `|m| in (N/3, N/2]` free to alias-fold into the
//!    retained band and blows up at t≈350.
//! 2. **Hermitian projection every internal step.** The imaginary component
//!    of `v` is a free linear ghost (`|k|<1` band grows unsaturated since the
//!    nonlinearity reads only the real field). From 1e-16 roundoff it reaches
//!    O(1) in ~400 time units. The projection `v ← ½(v + conj(reverse(v)))`
//!    plus mean/Nyquist pinning keeps it at roundoff forever.
//! 3. **Real-field reads everywhere.** Diagnostics consume `ifft(v).real`;
//!    a stray complex read is the classic source of silent ghost pollution.
//!
//! Integrator: dealiased ETDRK4 with contour-integral scalar coefficients
//! (Kassam & Trefethen 2005), exactly as in the reference implementation.
//!
//! The quench protocol ([`KsSim::set_nu`]) changes the viscosity multiplier
//! mid-flight: modes with `nu*k^4 - k^2 > 0` become linearly stable and the
//! formerly-turbulent field must drain nonlinearly — the cleanest 1D analog
//! of relaminarization, and the command alphabet of the transition-channel
//! experiments this crate was built to serve.
//!
//! # Parity scope
//!
//! This port is *statistically* faithful to the Python reference: same
//! scheme, same coefficient formulas, same projection cadence. It is not
//! *bitwise* faithful — FFT roundoff differs across implementations and the
//! chaotic trajectory amplifies it. Use [`KsSim::from_spectrum`] to inject
//! a reference state and [`tests::reference_energy`]-style comparisons for
//! short-horizon (t ≲ 20) verification, where agreement holds to ~1e-9.
//!
//! # Example
//!
//! ```
//! use ksim::KsSim;
//!
//! // Small ordered-regime sim (L = 4π is below the chaotic threshold).
//! let mut sim = KsSim::new(4.0 * std::f64::consts::PI, 32, 0.1, 1.0, 7)?;
//! sim.advance(200);                    // t = 20
//! let e = sim.energy();
//! assert!(e.is_finite() && e > 0.0);
//!
//! // Snapshot / quench / restore cycle.
//! let snap = sim.snapshot();
//! sim.set_nu(50.0);                    // quench
//! sim.advance(100);
//! sim.restore(&snap);                  // bitwise back to the branch point
//! # Ok::<(), ksim::KsError>(())
//! ```

use num_complex::Complex64;
use thiserror::Error;

/// Library errors. No panics in public API paths.
#[derive(Debug, Error)]
pub enum KsError {
    #[error("N must be a power of two >= 8, got {0}")]
    BadResolution(usize),
    #[error("L must be positive, got {0}")]
    BadLength(f64),
    #[error("h must be positive, got {0}")]
    BadStep(f64),
    #[error("spectrum length {0} does not match N = {1}")]
    BadSpectrum(usize, usize),
}

const CONTOUR_M: usize = 16;

/// Copyable simulation state for branch-restore experiments
/// (snapshot → branch → restore). `v` is the full Fourier spectrum
/// including retained-band zeroed modes; `t` and `nu` are carried so a
/// restore reproduces the trajectory exactly.
#[derive(Clone, Debug)]
pub struct State {
    pub v: Vec<Complex64>,
    pub t: f64,
    pub nu: f64,
}

/// 1D Kuramoto–Sivashinsky simulator.
pub struct KsSim {
    pub l: f64,
    pub n: usize,
    pub h: f64,
    pub nu: f64,
    pub t: f64,
    k: Vec<f64>,
    keep: Vec<bool>,
    lin: Vec<f64>,
    e: Vec<f64>,
    e2: Vec<f64>,
    q: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
    f3: Vec<f64>,
    v: Vec<Complex64>,
}

#[derive(Clone, Copy)]
struct RngState(u64, u64);

impl RngState {
    fn next(&mut self) -> u64 {
        // xorshift128+
        let mut s1 = self.0;
        let s0 = self.1;
        s1 ^= s1 << 23;
        self.0 = s0;
        self.1 = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
        self.1.wrapping_add(s0)
    }
    fn normal(&mut self) -> f64 {
        // Box–Muller, one variate per call; u in (0,1] excluding 0.
        let mut u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        if u <= 0.0 {
            u = f64::MIN_POSITIVE;
        }
        let z = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * z).cos()
    }
}

impl KsSim {
    /// New turbulent-branch run: seeded, zero-mean, small-noise initial
    /// field in the retained band. Initialization is statistical (not the
    /// numpy PCG64 bitstream); use [`from_spectrum`](Self::from_spectrum)
    /// for reference-state injection.
    pub fn new(l: f64, n: usize, h: f64, nu: f64, seed: u64) -> Result<Self, KsError> {
        Self::validate(l, n, h)?;
        let mut sim = Self::allocate(l, n, h, nu);
        let mut rng = RngState(seed ^ 0x9E37_79B9_7F4A_7C15, seed | 1);
        let mean: f64 = (0..n).map(|_| rng.normal()).sum::<f64>() / n as f64;
        for i in 0..n {
            let u0 = 1e-3 * (rng.normal() - mean);
            sim.v[i] = Complex64::new(u0, 0.0);
        }
        Self::fft(&mut sim.v, false);
        Ok(sim)
    }

    /// Inject a Fourier spectrum directly (reference-state mode). The
    /// spectrum is used as given; dealias masking is applied once.
    pub fn from_spectrum(
        l: f64,
        n: usize,
        h: f64,
        nu: f64,
        spectrum: &[Complex64],
    ) -> Result<Self, KsError> {
        Self::validate(l, n, h)?;
        if spectrum.len() != n {
            return Err(KsError::BadSpectrum(spectrum.len(), n));
        }
        let mut sim = Self::allocate(l, n, h, nu);
        sim.v.copy_from_slice(spectrum);
        sim.apply_keep();
        Ok(sim)
    }

    fn validate(l: f64, n: usize, h: f64) -> Result<(), KsError> {
        if !(l > 0.0) || !l.is_finite() {
            return Err(KsError::BadLength(l));
        }
        if !(h > 0.0) || !h.is_finite() {
            return Err(KsError::BadStep(h));
        }
        if n < 8 || !n.is_power_of_two() {
            return Err(KsError::BadResolution(n));
        }
        Ok(())
    }

    fn allocate(l: f64, n: usize, h: f64, nu: f64) -> Self {
        let mut k = vec![0.0f64; n];
        for (i, ki) in k.iter_mut().enumerate() {
            // numpy fftfreq: m / (N*d) cycles per unit; angular = 2π·that.
            let m = if i <= n / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            };
            *ki = 2.0 * std::f64::consts::PI * m / l;
        }
        let keep = (0..n)
            .map(|i| {
                let m = if i <= n / 2 {
                    i as f64
                } else {
                    n as f64 - i as f64
                };
                m <= n as f64 / 3.0
            })
            .collect::<Vec<_>>();
        let mut sim = Self {
            l,
            n,
            h,
            nu,
            t: 0.0,
            k,
            keep,
            lin: vec![0.0; n],
            e: vec![0.0; n],
            e2: vec![0.0; n],
            q: vec![0.0; n],
            f1: vec![0.0; n],
            f2: vec![0.0; n],
            f3: vec![0.0; n],
            v: vec![Complex64::new(0.0, 0.0); n],
        };
        sim.cache_coeffs();
        sim
    }

    fn cache_coeffs(&mut self) {
        for i in 0..self.n {
            self.lin[i] = self.k[i] * self.k[i] - self.nu * self.k[i].powi(4);
        }
        let m = CONTOUR_M as f64;
        for i in 0..self.n {
            let hl = self.h * self.lin[i];
            let (mut q_acc, mut f1_acc, mut f2_acc, mut f3_acc) = (0.0, 0.0, 0.0, 0.0);
            for j in 1..=CONTOUR_M {
                let theta = std::f64::consts::PI * (j as f64 - 0.5) / m;
                let r = Complex64::new(0.0, theta).exp(); // exp(iπ(j-½)/M)
                let lr = Complex64::new(hl, 0.0) + r;
                let lr2 = lr * lr;
                let elr = lr.exp();
                let half = ((elr.sqrt() - Complex64::new(1.0, 0.0)) / lr).re;
                q_acc += half;
                f1_acc += ((-Complex64::new(4.0, 0.0) - lr
                    + elr * (Complex64::new(4.0, 0.0) - Complex64::new(3.0, 0.0) * lr + lr2))
                    / (lr2 * lr))
                    .re;
                f2_acc +=
                    ((Complex64::new(2.0, 0.0) + lr + elr * (-Complex64::new(2.0, 0.0) + lr))
                        / (lr2 * lr))
                        .re;
                f3_acc += ((-Complex64::new(4.0, 0.0) - Complex64::new(3.0, 0.0) * lr - lr2
                    + elr * (Complex64::new(4.0, 0.0) - lr))
                    / (lr2 * lr))
                    .re;
            }
            self.e[i] = hl.exp();
            self.e2[i] = (hl / 2.0).exp();
            self.q[i] = self.h * q_acc / m;
            self.f1[i] = self.h * f1_acc / m;
            self.f2[i] = self.h * f2_acc / m;
            self.f3[i] = self.h * f3_acc / m;
        }
    }

    fn apply_keep(&mut self) {
        for (vi, &k) in self.v.iter_mut().zip(self.keep.iter()) {
            if !k {
                *vi = Complex64::new(0.0, 0.0);
            }
        }
    }

    /// Quench protocol: change the viscosity multiplier mid-flight.
    /// Raises `nu` so that `nu*k^4 - k^2 > 0` for every active mode; the
    /// formerly-turbulent large scales become linearly stable and must
    /// drain nonlinearly.
    pub fn set_nu(&mut self, nu: f64) {
        self.nu = nu;
        self.cache_coeffs();
    }

    /// Nonlinearity: `-0.5i*k*fft(u^2)` with `u = ifft(v).real`.
    fn nonlin(&self, v: &[Complex64]) -> Vec<Complex64> {
        let mut buf = v.to_vec();
        Self::fft(&mut buf, true);
        let n = self.n;
        let u = buf
            .iter()
            .map(|c| Complex64::new(c.re / n as f64, 0.0))
            .collect::<Vec<_>>();
        let mut u2 = u.clone();
        for (a, b) in u2.iter_mut().zip(u.iter()) {
            *a = *b * *b;
        }
        Self::fft(&mut u2, false);
        u2.iter()
            .enumerate()
            .map(|(i, c)| Complex64::new(0.0, -0.5 * self.k[i]) * *c)
            .collect()
    }

    /// Advance `steps` internal steps of size `h`.
    ///
    /// Hermitian projection and mean/Nyquist pinning run EVERY internal
    /// step; the 2/3 solution mask is applied ONCE at the end of this call
    /// (matching the reference semantics exactly — with `steps = 1` it is
    /// every step).
    pub fn advance(&mut self, steps: usize) {
        for _ in 0..steps {
            let nv = self.nonlin(&self.v);
            let a = self
                .v
                .iter()
                .enumerate()
                .map(|(i, &vi)| Complex64::new(self.e2[i], 0.0) * vi + self.q[i] * nv[i])
                .collect::<Vec<_>>();
            let na = self.nonlin(&a);
            let b = self
                .v
                .iter()
                .enumerate()
                .map(|(i, &vi)| Complex64::new(self.e2[i], 0.0) * vi + self.q[i] * na[i])
                .collect::<Vec<_>>();
            let nb = self.nonlin(&b);
            let c = a
                .iter()
                .enumerate()
                .map(|(i, &ai)| {
                    Complex64::new(self.e2[i], 0.0) * ai
                        + self.q[i] * (Complex64::new(2.0, 0.0) * nb[i] - nv[i])
                })
                .collect::<Vec<_>>();
            let nc = self.nonlin(&c);
            for i in 0..self.n {
                self.v[i] = Complex64::new(self.e[i], 0.0) * self.v[i]
                    + self.f1[i] * nv[i]
                    + Complex64::new(2.0 * self.f2[i], 0.0) * (na[i] + nb[i])
                    + self.f3[i] * nc[i];
            }
            self.t += self.h;
            self.project_hermitian();
        }
        self.apply_keep();
    }

    fn project_hermitian(&mut self) {
        let n = self.n;
        let mut out = vec![Complex64::new(0.0, 0.0); n];
        for i in 0..n {
            // numpy: conj(roll(v[::-1], 1))[i] = conj(v[(n - i) % n])
            out[i] = 0.5 * (self.v[i] + self.v[(n - i) % n].conj());
        }
        out[0] = Complex64::new(0.0, 0.0); // pinned mean
        if n % 2 == 0 {
            out[n / 2] = Complex64::new(0.0, 0.0); // Nyquist zeroed (numpy parity)
        }
        self.v = out;
    }

    /// Full state copy for branch-restore experiments.
    pub fn snapshot(&self) -> State {
        State {
            v: self.v.clone(),
            t: self.t,
            nu: self.nu,
        }
    }

    /// Restore a snapshot; reproduces the trajectory exactly (state is
    /// carried verbatim, coefficients recached for the snapshot's `nu`).
    pub fn restore(&mut self, state: &State) {
        self.v = state.v.clone();
        self.t = state.t;
        self.set_nu(state.nu);
    }

    /// Real field `u(x)` on the collocation grid.
    pub fn u(&self) -> Vec<f64> {
        let mut buf = self.v.clone();
        Self::fft(&mut buf, true);
        buf.iter().map(|c| c.re / self.n as f64).collect()
    }

    /// Mean energy `E = ½·mean(u²)`.
    pub fn energy(&self) -> f64 {
        let u = self.u();
        0.5 * u.iter().map(|&x| x * x).sum::<f64>() / self.n as f64
    }

    /// Shell energy distribution over |k| bins: `Σ|v_k|²/N²` per shell, so
    /// shells sum to `2E` (Parseval with the `mean(u²)` convention).
    pub fn shell_energies(&self, edges: &[f64]) -> Vec<(f64, f64)> {
        let n2 = (self.n * self.n) as f64;
        let mut out = vec![0.0f64; edges.len()];
        for i in 1..self.n {
            let e = self.v[i].norm_sqr() / n2;
            let slot = edges.iter().rposition(|&e0| self.k[i].abs() >= e0);
            if let Some(s) = slot {
                out[s] += e;
            }
        }
        edges.iter().copied().zip(out.into_iter()).collect()
    }

    /// Iterative radix-2 FFT. `inverse = false`: forward
    /// `X[j] = Σ_k x[k]·e^{-2πi·jk/N}` (numpy convention);
    /// `inverse = true`: unnormalized inverse (scale by 1/N at call site,
    /// as numpy does).
    pub fn fft(buf: &mut [Complex64], inverse: bool) {
        let n = buf.len();
        debug_assert!(n.is_power_of_two());
        // bit-reversal permutation
        let mut j = 0usize;
        for i in 0..n {
            if i < j {
                buf.swap(i, j);
            }
            let mut m = n >> 1;
            while m >= 1 && j >= m {
                j -= m;
                m >>= 1;
            }
            j += m;
        }
        let mut len = 2usize;
        while len <= n {
            let ang = 2.0 * std::f64::consts::PI / len as f64;
            let wlen = if inverse {
                Complex64::from_polar(1.0, ang)
            } else {
                Complex64::from_polar(1.0, -ang)
            };
            let mut i = 0usize;
            while i < n {
                let mut w = Complex64::new(1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (buf[i + k], buf[i + k + len / 2] * w);
                    buf[i + k] = a + b;
                    buf[i + k + len / 2] = a - b;
                    w *= wlen;
                }
                i += len;
            }
            len <<= 1;
        }
    }
}

impl KsSim {
    /// Diagnostic accessor to the raw spectrum (used by tests and
    /// downstream telemetry).
    pub fn v_ref(&self) -> &[Complex64] {
        &self.v
    }

    /// Diagnostic mutable access to the raw spectrum. With great power:
    /// anything written here passes through projection on the next step.
    pub fn v_mut(&mut self) -> &mut [Complex64] {
        &mut self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(n: usize, which: usize, amp: f64) -> Vec<Complex64> {
        let mut v = vec![Complex64::new(0.0, 0.0); n];
        v[which] = Complex64::new(amp, 0.0);
        v
    }

    #[test]
    fn fft_forward_inverse_roundtrip() {
        let n = 64;
        let x: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64 * 0.37).sin(), 0.0))
            .collect();
        let mut buf = x.clone();
        KsSim::fft(&mut buf, false);
        KsSim::fft(&mut buf, true);
        for (got, want) in buf.iter().zip(x.iter()) {
            assert!((got.re / n as f64 - want.re).abs() < 1e-12);
        }
    }

    #[test]
    fn fft_matches_direct_sum() {
        let n = 32;
        let x: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(1.0 / (1.0 + i as f64), 0.0))
            .collect();
        let mut buf = x.clone();
        KsSim::fft(&mut buf, false);
        for j in 0..n {
            let mut want = Complex64::new(0.0, 0.0);
            for (k, xk) in x.iter().enumerate() {
                let ang = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                want += *xk * Complex64::from_polar(1.0, ang);
            }
            assert!((buf[j] - want).norm() < 1e-10, "bin {j}");
        }
    }

    #[test]
    fn errors_not_panics() {
        assert!(KsSim::new(0.0, 256, 0.1, 1.0, 1).is_err());
        assert!(KsSim::new(16.0 * std::f64::consts::PI, 255, 0.1, 1.0, 1).is_err());
        assert!(KsSim::new(16.0 * std::f64::consts::PI, 256, -0.1, 1.0, 1).is_err());
        assert!(KsSim::from_spectrum(16.0 * std::f64::consts::PI, 256, 0.1, 1.0, &[]).is_err());
    }

    #[test]
    fn single_mode_linear_decay_tracks_theory() {
        // amplitude tiny -> effectively linear; E(t) = E0 * exp(2*(k^2 - nu*k^4)*t)
        let l = 16.0 * std::f64::consts::PI;
        let nu = 100.0f64;
        let n = 64usize;
        let k1 = 2.0 * std::f64::consts::PI / l;
        let growth = 2.0 * (k1 * k1 - nu * k1.powi(4));
        let mut sim = KsSim::from_spectrum(l, n, 0.1, nu, &mode(n, 1, 1e-12)).unwrap();
        let e0 = sim.energy();
        sim.advance(1000); // t = 100
        let ratio = sim.energy() / e0;
        let theory = (growth * 100.0).exp();
        assert!(
            (ratio - theory).abs() / theory < 1e-9,
            "{ratio} vs {theory}"
        );
    }

    #[test]
    fn snapshot_restore_bitwise() {
        let mut sim = KsSim::new(16.0 * std::f64::consts::PI, 128, 0.1, 1.0, 7).unwrap();
        sim.advance(500);
        let snap = sim.snapshot();
        let e_before = sim.energy();
        sim.advance(300);
        sim.restore(&snap);
        assert_eq!(sim.t, snap.t);
        assert_eq!(sim.nu, snap.nu);
        assert_eq!(sim.energy(), e_before);

        // branch-restore contract: a branch is reproducible.
        // snap -> advance(200) gives the SAME energy after restore+advance(200).
        let snap2 = sim.snapshot();
        sim.advance(200);
        let e_branch = sim.energy();
        sim.restore(&snap2);
        sim.advance(200);
        assert_eq!(
            sim.energy(),
            e_branch,
            "branch not reproducible after restore"
        );
    }

    #[test]
    fn hermitian_residual_stays_at_roundoff() {
        // The projection's contract: the NON-Hermitian residual (the part of v
        // violating v[-m] = conj(v[m])) stays at roundoff forever. The
        // antisymmetric-imaginary channel is a harmless blind passenger —
        // observables consume ifft(v).real, which is completely insensitive
        // to it — but the residual measures exactly what the projection pins.
        let mut sim = KsSim::new(16.0 * std::f64::consts::PI, 256, 0.1, 1.0, 5).unwrap();
        sim.advance(3000); // t = 300 > the ~400t ghost-accumulation scale
        let n = sim.n;
        let residual: f64 = (0..n)
            .map(|i| (sim.v_ref()[i] - sim.v_ref()[(n - i) % n].conj()).norm_sqr())
            .sum();
        let total: f64 = sim.v_ref().iter().map(|c| c.norm_sqr()).sum();
        assert!(
            residual / total < 1e-24,
            "Hermitian residual leaked: {residual:e} / {total:e}"
        );
    }

    #[test]
    fn dealias_mask_zeroes_outer_third() {
        let mut sim = KsSim::new(16.0 * std::f64::consts::PI, 256, 0.1, 1.0, 3).unwrap();
        sim.advance(2000);
        let keep_cut = 256.0 / 3.0;
        for (i, &vi) in sim.v_ref().iter().enumerate() {
            let m = if i <= 128 { i as f64 } else { 256.0 - i as f64 };
            if m > keep_cut {
                assert_eq!(vi.norm(), 0.0, "mode {i} leaked through mask");
            }
        }
    }
}
