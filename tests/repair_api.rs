use ksim::KsSim;
use num_complex::Complex64;

#[test]
fn bad_values_are_errors() {
    assert!(KsSim::new(10.0, 64, 0.1, f64::NAN, 1).is_err());
    assert!(KsSim::new(10.0, 1 << 40, 0.1, 1.0, 1).is_err());
    assert!(KsSim::new(1e-200, 64, 0.1, 1.0, 1).is_err());
    let bad = vec![Complex64::new(f64::NAN, 0.0); 64];
    assert!(KsSim::from_spectrum(10.0, 64, 0.1, 1.0, &bad).is_err());
    let mut sim = KsSim::new(10.0, 64, 0.1, 1.0, 1).unwrap();
    assert!(sim.set_nu(-1.0).is_err());
    assert_eq!(sim.nu(), 1.0);
    let other = KsSim::new(10.0, 32, 0.1, 1.0, 1).unwrap().snapshot();
    assert!(sim.restore(&other).is_err());
    assert!(!KsSim::fft(&mut bad[..6].to_vec(), false));
}
