"""DriftGuard: Zero-Downtime Database Schema Migration & Simulation Engine.

Provides a self-contained, offline multi-dialect SQL AST parser, cost-based
query execution planner, DDL lock & table-rewrite estimator, schema drift &
data-loss analyzer, constraint-aware synthetic data generator, and shadow-database
replay simulator.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
