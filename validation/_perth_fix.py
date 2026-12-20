"""Chatterbox needs resemble-perth's watermarker, which imports pkg_resources.
Fresh uv venvs (Colab) lack setuptools, so perth silently sets the class to None.
Install setuptools<81 into the running interpreter's env if needed; fall back to no watermark."""
import importlib, shutil, subprocess, sys


def ensure_perth():
    import perth
    if perth.PerthImplicitWatermarker is not None:
        return
    uv = shutil.which("uv")
    cmd = [uv, "pip", "install", "-q", "--python", sys.executable, "setuptools<81", "pyyaml"] if uv else \
          [sys.executable, "-m", "pip", "install", "-q", "setuptools<81", "pyyaml"]
    subprocess.run(cmd, check=False)
    importlib.invalidate_caches()
    for k in [k for k in sys.modules if k == "perth" or k.startswith("perth.")]:
        del sys.modules[k]
    import perth
    if perth.PerthImplicitWatermarker is None:
        print("WARNING: Perth watermarker unavailable; Chatterbox output is not watermarked", flush=True)
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
