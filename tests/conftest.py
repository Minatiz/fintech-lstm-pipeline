"""Shared test fixtures and configuration."""

import sys
import os
import matplotlib

# Set matplotlib to non-interactive backend so plt.show() doesn't block tests
matplotlib.use('Agg')

# Ensure project root is importable regardless of how pytest is invoked.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
