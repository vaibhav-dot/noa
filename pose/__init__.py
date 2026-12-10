"""Pose-based fatigue analysis for stationary cycling. Run with `python3 -m pose`."""
from .analyzer import KinematicAnalyzer
from .profiles import PROFILES

__all__ = ["KinematicAnalyzer", "PROFILES"]
