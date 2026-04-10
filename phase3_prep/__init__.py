"""Pipeline modular para CRISP-DM Fase 3."""

from .config import PrepConfig
from .pipeline import run_data_preparation

__all__ = ["PrepConfig", "run_data_preparation"]
