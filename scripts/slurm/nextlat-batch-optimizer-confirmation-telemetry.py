#!/usr/bin/env python3
"""Compatibility entry point for the shared paired NextLat telemetry worker."""

from nextlat_paired_telemetry import main

if __name__ == "__main__":
    main(default_campaign="batch-confirmation")
