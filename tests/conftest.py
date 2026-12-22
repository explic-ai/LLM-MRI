"""Shared pytest configuration for the llm_mri test suite."""

import matplotlib

# Use a non-interactive backend so plotting code runs headless (e.g. on CI).
matplotlib.use("Agg")
