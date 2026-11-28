"""Replay the degree-64 terminal support certificate in decisions/wasm-classical-security.md."""

import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIMES = (2305843009213689601, 2305843009213689089, 2305843009213687297, 2305843009213663489)


def check(checkout):
    revision = json.loads((ROOT / "vendor/akita/pins.json").read_text())["verifier"]["base"]
    generator = subprocess.check_output(
        ["git", "-C", checkout, "show", revision + ":scripts/operator_norm/d64/moments_mod.cpp"]
    )
    positions = math.comb(64, 26) * math.comb(38, 26)
    mean = 130
    central = Fraction(1371267715376, 651)
    moment_sum = positions * central
    upper = positions * (78**2 - mean)**4
    if moment_sum.denominator != 1 or not 0 <= moment_sum <= upper < math.prod(PRIMES[:-1]):
        raise ValueError("moduli must uniquely determine the nonnegative fourth central moment sum")

    with tempfile.TemporaryDirectory() as temp:
        source, binary = Path(temp) / "moments.cpp", Path(temp) / "moments"
        source.write_bytes(generator)
        subprocess.run(["c++", "-O2", "-std=c++17", source, "-o", binary], check=True)
        for prime in PRIMES:
            nonresidue = next(g for g in range(2, 100) if pow(g, (prime - 1) // 2, prime) == prime - 1)
            lines = subprocess.check_output(
                [binary, str(prime), str(nonresidue), "4", "64", "26", "26"], text=True
            ).splitlines()
            moments = dict(tuple(map(int, line.split())) for line in lines[1:])
            centered = sum(math.comb(4, i) * (-mean)**(4 - i) * moments[i] for i in range(5))
            if (moments[0] - positions) % prime or (moments[1] - mean * positions) % prime:
                raise ValueError(f"position count or mean differs modulo {prime}")
            if (centered - int(moment_sum)) % prime:
                raise ValueError(f"fourth central moment differs modulo {prime}")

    margin = math.isqrt(8 * (4 * 78)**2) + 1
    cutoff = 26 - Fraction(margin, 2**48)
    if cutoff**2 <= mean:
        raise ValueError("the spectral tail must start above the mean")
    accepted = 1 - 32 * central / (cutoff**2 - mean)**4
    support = positions * 2**52 * accepted
    if margin != 883 or support < 2**140:
        raise ValueError("terminal support falls below the 140-bit allocation")
    rate = Fraction(1589, 10000)
    if support / 2**143 < rate or (1 - rate)**1000 * 2**249 > 1:
        raise ValueError("the terminal pool sizing rates exceed the certificate")
    pool, required = 812, 5
    short = sum(math.comb(pool, i) * rate**i * (1 - rate)**(pool - i) for i in range(required))
    if short * 2**178 >= 1 or 4096 * short * 2**166 >= 1:
        raise ValueError("the five-coordinate terminal pool exceeds its shortfall budget")
    print(f"Degree 64, (26, 26), strict threshold 26: at least {math.floor(support)} accepted challenges.")
    print(f"Uniform {pool}-candidate pool: probability of fewer than {required} accepts is below 2^-178.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 scripts/check_akita_terminal_support.py <Akita git checkout>")
    check(sys.argv[1])
