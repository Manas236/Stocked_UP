"""Shared pytest setup.

Disables the instrument-master network download for the whole suite so tests
stay fast and fully offline. Tests that need a universe inject one explicitly
via ``instrument_master.set_records_for_testing``.
"""

from __future__ import annotations

import os

os.environ["UPSTOX_INSTRUMENTS_DISABLE"] = "1"
