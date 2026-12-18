"""Detector backends.

Convention for EVERY backend: a score is a real-valued *logit* where
higher = more likely manipulated / synthetic. Backends that natively output
P(bona fide) are converted so that the fusion and calibration layers never
have to know about sign conventions.
"""
from .base import Detector, file_sha256  # noqa: F401
