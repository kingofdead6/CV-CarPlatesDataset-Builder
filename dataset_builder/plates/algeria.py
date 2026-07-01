"""Simplified model of the modern Algerian civilian licence-plate format.

Real plates read as three groups, e.g.  04821 323 19:
    SSSSS  serial number          (1..99999)
    C      vehicle category       (1..9)
    YY     registration year      (last two digits)
    WW     wilaya / province code (01..58)

We store the middle group as the 3 digits C+YY and render the plate as
"SSSSS-CYY-WW" (e.g. 04821-323-19). This is a deliberate simplification for
synthetic data generation, not an authoritative spec.
"""
from __future__ import annotations
import re, random

WILAYA_MIN, WILAYA_MAX = 1, 58
PLATE_RE = re.compile(r"^\d{1,5}-\d{3}-\d{2}$")


def random_plate(rng: random.Random) -> str:
    serial = rng.randint(1, 99999)
    category = rng.randint(1, 9)
    year = rng.randint(0, 25)          # 2000..2025
    wilaya = rng.randint(WILAYA_MIN, WILAYA_MAX)
    return f"{serial:05d}-{category}{year:02d}-{wilaya:02d}"


def digits_only(plate: str) -> str:
    return plate.replace("-", "")


def is_valid_format(text: str) -> bool:
    """Used by the validation stage to flag malformed OCR output."""
    if not PLATE_RE.match(text):
        return False
    wilaya = int(text.split("-")[-1])
    return WILAYA_MIN <= wilaya <= WILAYA_MAX
