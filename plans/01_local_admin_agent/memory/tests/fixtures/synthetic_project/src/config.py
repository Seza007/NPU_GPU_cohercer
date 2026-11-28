"""Configuration for Aether Logistics."""

import os

DATABASE_URL = os.environ.get("AETHER_DATABASE_URL", "sqlite:///aether.db")
LOG_LEVEL = os.environ.get("AETHER_LOG_LEVEL", "info")
