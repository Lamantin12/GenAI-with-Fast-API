# settings.py reads APP_SECRET at import, before any fixture runs; a test-only value goes in here.
import os

os.environ.setdefault("APP_SECRET", "test-secret-that-is-at-least-32-characters-long")
