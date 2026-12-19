"""Signal-processing regression tests with known ground truth (CPU, seconds)."""
import numpy as np


def _hum(seconds=120, fs=8000, f0=50.0, seed=0, noise=0.3, splice_at=None):
    rng = np.random.default_rng(seed)
    n = seconds * fs
    # slowly wandering grid frequency (random walk, +-~30 mHz)
    steps = np.cumsum(rng.normal(0, 0.002, seconds))
    enf = f0 + np.clip(steps - steps.mean(), -0.05, 0.05)
    inst = np.repeat(enf, fs)[:n]
    phase = 2 * np.pi * np.cumsum(inst) / fs
    if splice_at is not None:  # cut-and-paste: phase discontinuity
        phase[splice_at * fs:] += 2.0
    x = 0.05 * np.sin(phase) + 0.02 * np.sin(2 * phase) + noise * rng.normal(0, 0.1, n)
    return x, fs, enf


def test_enf_trace_recovered():
    from dfdetect.backends.enf import ENFAnalyzer

    x, fs, enf = _hum()
    r = ENFAnalyzer(nominal=50.0).analyze(x, fs)
    assert r["status"] == "ok" and r["snr_db"] > 10
    tr = np.asarray(r["trace_hz"])
    ref = np.array([enf[int(i + 4)] for i in range(len(tr))])  # trace frame i covers seconds i..i+8
    assert np.corrcoef(tr, ref)[0, 1] > 0.8
    assert np.sqrt(np.mean((tr - ref) ** 2)) < 0.01  # < 10 mHz


def test_enf_absent_in_noise():
    from dfdetect.backends.enf import ENFAnalyzer

    rng = np.random.default_rng(1)
    r = ENFAnalyzer(nominal=50.0).analyze(rng.normal(0, 0.1, 120 * 8000), 8000)
    assert r["snr_db"] < 8


def test_enf_splice_phase_jump():
    from dfdetect.backends.enf import ENFAnalyzer

    clean = ENFAnalyzer(nominal=50.0).analyze(*_hum(seed=3)[:2])
    spliced = ENFAnalyzer(nominal=50.0).analyze(*_hum(seed=3, splice_at=60)[:2])
    assert spliced["phase_jump_z"] > 2 * clean["phase_jump_z"]


def test_enf_reference_match():
    from dfdetect.backends.enf import ENFAnalyzer

    rng = np.random.default_rng(5)
    ref = 50 + np.cumsum(rng.normal(0, 0.002, 3600))
    seg = ref[1234:1234 + 300] + rng.normal(0, 0.002, 300)
    m = ENFAnalyzer.match_reference(seg, ref)
    assert m["offset_s"] == 1234 and m["rho"] > 0.8


def test_pos_recovers_hr():
    from dfdetect.backends.rppg import bandpass, pos, snr_db

    fs, hr = 30.0, 78.0
    t = np.arange(int(20 * fs)) / fs
    rng = np.random.default_rng(0)
    skin = np.array([180.0, 130.0, 110.0])
    pulse = np.outer(np.sin(2 * np.pi * hr / 60 * t), [0.33, 0.77, 0.53]) * 0.8
    light = np.outer(1 + 0.02 * np.sin(2 * np.pi * 0.2 * t), skin)  # slow illumination change
    rgb = light + pulse + rng.normal(0, 0.3, (len(t), 3))
    s, est = snr_db(bandpass(pos(rgb, fs), fs), fs)
    assert abs(est - hr) < 3 and s > 3


def test_audio_conditions_flags_phone_and_noise():
    from dfdetect.analyze import audio_conditions

    rng = np.random.default_rng(0)
    sr = 16000
    t = np.arange(5 * sr) / sr
    # speech-like: bursts of broadband harmonic signal separated by near-silence
    env = (np.sin(2 * np.pi * 2 * t) > 0).astype(float)
    clean = env * sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate([150, 600, 1500, 3000, 5000, 6500], 1)) + 1e-4 * rng.normal(size=len(t))
    c = audio_conditions(clean)
    assert not c["telephone_band"] and not c["noisy"]
    noisy = clean + 0.2 * rng.normal(size=len(t))
    assert audio_conditions(noisy)["noisy"]
    from scipy.signal import butter, sosfiltfilt
    phone = sosfiltfilt(butter(10, 3400 / (sr / 2), output="sos"), clean)
    assert audio_conditions(phone)["telephone_band"]
