use ksim::KsSim;
use num_complex::Complex64;

const L: f64 = 16.0 * std::f64::consts::PI;

#[test]
fn splitting_a_run_changes_nothing() {
    let mut whole = KsSim::new(L, 64, 0.1, 1.0, 9).unwrap();
    let mut parts = KsSim::new(L, 64, 0.1, 1.0, 9).unwrap();
    whole.advance(600);
    for _ in 0..600 {
        parts.advance(1);
    }
    assert_eq!(whole.v_ref(), parts.v_ref());
}

/// u_t = -u u_x - u_xx - u_xxxx by direct Fourier sums and classical RK4.
fn slow(n: usize, length: f64, mut c: Vec<Complex64>, dt: f64, steps: usize) -> Vec<Complex64> {
    let cut = (n / 3) as i64;
    let k = 2.0 * std::f64::consts::PI / length;
    let rhs = |c: &[Complex64]| -> Vec<Complex64> {
        (-cut..=cut)
            .map(|m| {
                let w = m as f64 * k;
                let mut sum = Complex64::new(0.0, 0.0);
                for p in -cut..=cut {
                    let q = m - p;
                    if q.abs() <= cut {
                        sum += c[(p + cut) as usize] * c[(q + cut) as usize];
                    }
                }
                c[(m + cut) as usize] * (w * w - w.powi(4)) - Complex64::new(0.0, 0.5 * w) * sum
            })
            .collect()
    };
    let add = |a: &[Complex64], b: &[Complex64], s: f64| -> Vec<Complex64> {
        a.iter().zip(b).map(|(x, y)| x + y * s).collect()
    };
    for _ in 0..steps {
        let a = rhs(&c);
        let b = rhs(&add(&c, &a, dt / 2.0));
        let d = rhs(&add(&c, &b, dt / 2.0));
        let e = rhs(&add(&c, &d, dt));
        for i in 0..c.len() {
            c[i] += (a[i] + b[i] * 2.0 + d[i] * 2.0 + e[i]) * (dt / 6.0);
        }
    }
    c
}

#[test]
fn matches_a_slow_direct_solver() {
    let (n, length) = (32usize, 8.0 * std::f64::consts::PI);
    let mut spectrum = vec![Complex64::new(0.0, 0.0); n];
    let cut = n / 3;
    let mut start = vec![Complex64::new(0.0, 0.0); 2 * cut + 1];
    for m in 1..=3 {
        let c = Complex64::from_polar(0.3 / m as f64, 1.3 * m as f64);
        spectrum[m] = c * n as f64;
        spectrum[n - m] = c.conj() * n as f64;
        start[cut + m] = c;
        start[cut - m] = c.conj();
    }
    let mut sim = KsSim::from_spectrum(length, n, 0.01, 1.0, &spectrum).unwrap();
    sim.advance(200);
    let want = slow(n, length, start, 0.001, 2000);
    for m in 0..=cut {
        let got = sim.v_ref()[m] / n as f64;
        assert!(
            (got - want[cut + m]).norm() < 1e-7,
            "mode {m}: {got} {}",
            want[cut + m]
        );
    }
}
