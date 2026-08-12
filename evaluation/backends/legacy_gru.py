"""Offline controls for deployed consecutive-frame and resampled GRU behavior."""
from __future__ import annotations

from src.detector.backend import LegacyGRUBackend


class LegacyDeployedBackend(LegacyGRUBackend):
    backend_name = "legacy_deployed"


class LegacyResampledBackend(LegacyGRUBackend):
    backend_name = "legacy_resampled"
