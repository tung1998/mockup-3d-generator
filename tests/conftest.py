import os

# the local SAM 2 / depth models are slow to load; tests use the pixel fallback
os.environ.setdefault("MOCKGEN_VISION", "off")
