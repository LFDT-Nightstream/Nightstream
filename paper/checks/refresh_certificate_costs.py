#!/usr/bin/env python3
"""refresh_certificate_costs.py -- the counts behind DR-041 (refresh certificate).

Every figure the record marks "computed" is asserted or printed here. A printed figure that Lean
proves carries the theorem's name in square brackets, and the script asserts that its own
arithmetic gives the same number. A figure with no name beside it is this script's arithmetic
alone: no Lean theorem covers it.

The Lean instance is at column exponent 19: message length 2^19, code length 2^23, trees of
arity 3 and height 15, 132 opened positions, and 8 public elements a step (two state hashes of 4).
Its files are formal/tests/V1/AccumulationStepError.lean, AccumulationSound.lean,
AccumulationCompiledV1.lean, AccumulationCompiledSound.lean, TwoSlotStepCount.lean,
TwoSlotCertificate.lean, TwoSlotCertificateRun.lean and TwoSlotCertificateFirstFail.lean.
sound_rate, cert_first_error and cert_error are the Lean definitions v1SoundRate,
v1CertFirstError and v1CertError in exact rationals. The long-run bound that Lean proves of the
final verifier is v1CertFirstError. v1CertError adds over the certificates and is printed for
comparison.

The other inputs are the measured sizes of the two-slot step circuits at K = 9
(formal/ProtogaLattice/Claims/README.md, "Step circuits at v1"), DR-026's Poseidon2 (width 16,
rate 12, capacity 4, 150 S-boxes a call), v1's step tree size and proof size
(vectors/params/v1.json), the schedule of formal/ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean,
the Module-SIS model of msis_cost.py and ePrint 2025/753: the query rule of Theorem 9.1,
equation (13), t >= lambda / -log2(1 - delta), and the verifier's operation count of
Theorem 10.3.

Variant R has two blocks of rows. The block marked ESTIMATES evaluates the formula of
CompiledStep.verifyCalls (formal/ProtogaLattice/Proofs/Accumulation/Hash/Compiled/QueryBound.lean)
with one guessed input, and was written before Lean had an instance of R. The block after it is
the Lean instance of R: message length 2^21, code length 2^25, trees of height 16, 2^26 equations,
a key of 2^20 ring elements. Its files are formal/tests/V1R/AccumulationStepR.lean,
AccumulationCompiledR.lean, AccVerifierCount.lean, RStepCount.lean, RStepCountTen.lean,
TwoSlotRRun.lean, TwoSlotRIdeal.lean, TwoSlotRVerifier.lean, TwoSlotRProverExplicit.lean and
TwoSlotRHonest.lean, and formal/tests/V1RIdeal/RStepIdealCount.lean.
r_ideal_calls and r_ideal_error are the Lean definitions rIdealCalls and rIdealError in exact
rationals.

The last block is the count of the final output of the direct close (DR-045 section 9, DR-051):
the elements outside Akita's commitments and opening, as CompactShape.elements counts them in
formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean, and with cube
members as TwoSlotRDirectCloseCubedOutput.lean and TwoSlotRDirectClosePastRefreshOutput.lean count
them. frame_bytes counts the wire items outside the game's messages, as
CompactShape.frameBytes in TwoSlotRDirectCloseWireOutput.lean. AKITA_MEASURED are the smallest and
largest of Akita's part (its commitments with their lengths, and its opening) that a probe measured
on synthetic tables (DR-051 section 5, the probe at commit d82969ba) and are inputs: the theorems state the
totals for every Akita's part in these ranges and do not state that a real table gives one.

Two timings are inputs and not results: PERMUTATION_SECONDS and NTT_2_22_SECONDS. They come from a
single-thread C micro-benchmark that is not in this repository (three runs on an Apple M5 Max,
1.983 to 1.990 microseconds and 0.086 to 0.092 seconds). It timed a permutation of Poseidon2's
shape over q with random constants, and a radix-2 transform of 2^22 points over a 62-bit prime.
The prover section scales them. It measures no implementation of the certificate.

Run: python3 paper/checks/refresh_certificate_costs.py
"""
import json
import math
from fractions import Fraction
from pathlib import Path

from msis_cost import sis_l2, v1_instance

V1 = json.loads((Path(__file__).resolve().parents[2] / "vectors" / "params" / "v1.json").read_text())
Q = 2**64 - 59
RATE, CAPACITY, DIGEST = 12, 4, 4
ARITY = RATE // DIGEST
PER_CALL = 150
LIGHT, REFRESH = 118_864, 285_568
K = 9
CAP = 64
KEY_LOG2 = 19
LANES_PER_ELEMENT = 64
DIGITS = 41
INTERVAL = 65
PADDED_INSTANCES = 128
RATE_LOG2 = 4
COLUMN_EXPONENT = 19
CODE_LOG2 = COLUMN_EXPONENT + RATE_LOG2
QUERIES = 132
EXTENSION_BYTES = 32
EXTENSION_DEGREE = 4
ARITHMETIC_GUESS = 90_000
COLUMNS_PER_PRODUCT = 4
PUBLIC_INPUT_ELEMENTS = 8
CCS_DEGREE = 7
ROWS_LOG2 = 25
CLAIMS_LOG2 = 7
OLD_ACCUMULATORS = 1
CHAIN_BOUND = 16_132
LONG_BOUND = 2**30
LARGEST_BOUND = 2**49
REFRESH_NODE_NORM = 18_465_792
PERMUTATION_SECONDS = 2.0e-6
NTT_2_22_SECONDS = 0.088
UNIQUE = (1 - 1 / 16) / 2
JOHNSON = 1 - 1 / 4 - 1 / 64


def lean(*names):
    return " [Lean: " + ", ".join(names) + "]"


def factor(n):
    out, p = [], 2
    while p * p <= n and p < 10**6:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out + ([n] if n > 1 else [])


def sponge_calls(absorbed):
    """Calls of the duplex as a hash: one before each full block after the first, one to squeeze."""
    return max(0, (absorbed - 1) // RATE) + 1


def levels(leaves, arity=ARITY):
    return math.ceil(math.log(leaves, arity) - 1e-9)


def queries(bits, delta):
    return math.ceil(bits / -math.log2(1 - delta))


def columns_log2(columns):
    return math.ceil(math.log2(columns))


def calls_per_query(code):
    """One opening of the interleaved tree of 65 witnesses and one of the old accumulator's."""
    return sponge_calls(INTERVAL) + sponge_calls(DIGEST) + 2 * levels(2**code)


def pair_calls(absorbed, squeezed):
    """Calls of one absorb followed by one squeeze (pairCalls)."""
    return (absorbed - 1) // RATE + (squeezed + RATE - 1) // RATE


def first_degree(code, rows_log2=ROWS_LOG2):
    """Degree of a round of the first sum-check (firstDegree)."""
    return 1 + max(code + 1, rows_log2 + CCS_DEGREE)


def evaluation_claims_log2(t):
    """rho, with 1 + s + t = 2^rho and s dummy claims."""
    return math.ceil(math.log2(1 + t))


def head_elements(rows_log2=ROWS_LOG2):
    """The first squeeze: 65 zero-check points of one coordinate a row variable, tau and omega."""
    return (INTERVAL * rows_log2 + CLAIMS_LOG2 + 1) * EXTENSION_DEGREE


def mid_elements(t):
    """The squeeze after the first sum-check: t positions and the rho coordinates of xi."""
    return t + evaluation_claims_log2(t) * EXTENSION_DEGREE


def transcript_calls(t, code, rows_log2=ROWS_LOG2, public=PUBLIC_INPUT_ELEMENTS):
    """CompiledStep.transcriptCalls: the head, the rounds of the first sum-check, the mid, and the
    rounds of the second sum-check, each an absorb and a squeeze."""
    claim = (code + 1 + rows_log2 + public + 1) * EXTENSION_DEGREE
    head_absorb = (INTERVAL * public + DIGEST + OLD_ACCUMULATORS * (DIGEST + claim)
                   + INTERVAL * EXTENSION_DEGREE)
    round_message = (first_degree(code, rows_log2) + 1) * EXTENSION_DEGREE
    return (pair_calls(head_absorb, head_elements(rows_log2))
            + CLAIMS_LOG2 * pair_calls(round_message, EXTENSION_DEGREE)
            + pair_calls(DIGEST + 2 * EXTENSION_DEGREE, mid_elements(t))
            + code * pair_calls(3 * EXTENSION_DEGREE, EXTENSION_DEGREE))


def verifier_calls(t, code, rows_log2=ROWS_LOG2, public=PUBLIC_INPUT_ELEMENTS):
    """CompiledStep.verifyCalls at one old accumulator."""
    return transcript_calls(t, code, rows_log2, public) + t * calls_per_query(code)


def root_calls(height, leaf_width):
    """SpongeTree.rootCalls: a leaf hash for each of the arity^height leaves, the zero rows past
    the word's end among them, and a node hash for each node above."""
    return ARITY**height * sponge_calls(leaf_width) + (ARITY**height - 1) // (ARITY - 1)


def root_calls_skipping_padding(leaves, leaf_width):
    """An estimate, not a Lean definition: hash the word's leaves and the nodes above at least one
    of them, and compute the root of an all-zero subtree once for each height."""
    height = levels(leaves)
    above = sum(math.ceil(leaves / ARITY**level) for level in range(1, height + 1))
    return leaves * sponge_calls(leaf_width) + above + sponge_calls(leaf_width) + height


def step_kinds(cap, steps):
    """stepKind: light at step 0, and at step j + 1 the kind Schedule.advance selects after j
    folds from base."""
    previous, depth, kinds = "light", {"light": 0, "refresh": 0}, ["light"]
    while len(kinds) < steps:
        current = "light" if depth[previous] < cap else "refresh"
        depth[previous] = depth[previous] + 1 if current == "light" else 0
        previous = current
        kinds.append(current)
    return kinds


def refresh_steps(n):
    """v1RefreshSteps: the refresh steps among the first n at a cap of 64."""
    return 0 if n < 66 else 1 + 65 * ((n - 66) // 4_225) + (n - 66) % 4_225 // 66


def cert_count(steps):
    """certCount at 65 places a certificate."""
    return (steps + INTERVAL - 1) // INTERVAL


def chain_certificates(n):
    """The certificates of the light chain and of the refresh chain after n steps."""
    return cert_count(n - refresh_steps(n)), cert_count(refresh_steps(n))


def squeeze_blocks(elements):
    return (elements + RATE - 1) // RATE


def collide(blocks, n):
    """v1Collide: the collisions' rate per query of a draw of `blocks` blocks at n queries."""
    return Fraction(blocks * (2 * (n + blocks) + 1) * Q**RATE, Q**(RATE + CAPACITY) - n - blocks + 1)


def squeeze_rate(elements, density, bound):
    """squeezeRate at v1's sponge."""
    b = squeeze_blocks(elements)
    return collide(b, bound) + density / (1 - Fraction(b * (bound + b), Q**(RATE + CAPACITY)))


def mid_density():
    """v1MidDensity: the miss of 132 positions at the unique decoding radius, the bias of a
    position drawn as a field element, and the 8 coordinates of xi."""
    n = 2**CODE_LOG2
    radius = (n - 2**COLUMN_EXPONENT) // 2
    return (Fraction(n - radius - 1, n)**QUERIES * (1 + Fraction(n, Q))**QUERIES
            + Fraction(8, Q**4))


def esc_rate(bound):
    """v1EscRate."""
    return (Fraction(bound + 5, Q**4 - 1) + Fraction(5 * bound + 8, Q**4)
            + Fraction(6 * bound + 10, Q**4))


HEAD_DENSITY = Fraction(1_633, Q**4)
ROUND_DENSITY = Fraction(33 + 2**29, Q**4)


def sound_rate(bound):
    """v1SoundRate: the error of one certificate at N <= bound queries is at most N times this."""
    return (esc_rate(bound) + squeeze_rate(6_532, HEAD_DENSITY, bound)
            + squeeze_rate(4, ROUND_DENSITY, bound) + squeeze_rate(164, mid_density(), bound))


def cert_calls(bound, per_certificate, decider):
    """v1CertCalls: both chains at `bound` certificates and a decider each."""
    return 2 * (bound * per_certificate + decider)


def cert_run(bound):
    """v1CertRun: the longest run whose chains have at most `bound` certificates each. Lean's
    subtraction on the naturals stops at zero."""
    return 66 * bound + max(bound - 1, 0) // 64


def cert_first_error(bound, n, per_certificate):
    """v1CertFirstError: the long-run error of variant L at n queries in all, with each kind's
    step error once."""
    return (2 * Fraction(n + bound * per_certificate + per_certificate, 2**120)
            + 4 * (Fraction(n**2 + 8 * n, Q**4 - 1) + Fraction(n * (n - 1), Q**4)))


def cert_error(bound, n, per_certificate):
    """v1CertError: the error at n queries in all that adds the step error over the
    certificates."""
    return (2 * bound * Fraction(n + per_certificate, 2**120)
            + 4 * (Fraction(n**2 + 8 * n, Q**4 - 1) + Fraction(n * (n - 1), Q**4)))


def r_ideal_calls(light, refresh, per_certificate, decider):
    """rIdealCalls: for each kind, the compiled verifier on each exported certificate and on the
    tail certificate, and one decider."""
    return ((light + 1) * per_certificate + decider) + ((refresh + 1) * per_certificate + decider)


def r_ideal_error(light, refresh, n, per_certificate):
    """rIdealError: the error of the ideal scheme of variant R at n queries in all, with each
    kind's step error once."""
    return (Fraction(n + (light + 1) * per_certificate + per_certificate, 2**120)
            + Fraction(n + (refresh + 1) * per_certificate + per_certificate, 2**120)
            + 4 * (Fraction(n**2 + 8 * n, Q**4 - 1) + Fraction(n * (n - 1), Q**4)))


def log2_fraction(x):
    return math.log2(x.numerator) - math.log2(x.denominator)


def proof_messages(code):
    """Elements of the challenge field in CompiledStep.Proof outside its openings, with eta and mu
    of the new accumulator: 65 targets, the rounds of both sum-checks, and nu_0."""
    return INTERVAL + CLAIMS_LOG2 * (first_degree(code) + 1) + 1 + 3 * code + 2


def verifier_products(instances, n_log2, rows_log2, t, s):
    """The verifier's field operations of 2025/753, Theorem 10.3, with the constant of its O() taken
    as 1 and kappa as the width of one public input."""
    return (instances * (n_log2 + rows_log2 + PUBLIC_INPUT_ELEMENTS + t)
            + math.log2(PADDED_INSTANCES) * CCS_DEGREE + (t + s) * n_log2)


def arithmetic_range(t, n_log2):
    """A low and a high count of the guessed arithmetic. Low: 66 instances and no dummy evaluation
    claims. High: 128 instances and 1 + s + t a power of two."""
    s_high = 2**evaluation_claims_log2(t) - 1 - t
    low = COLUMNS_PER_PRODUCT * verifier_products(INTERVAL + 1, n_log2, ROWS_LOG2, t, 0)
    high = COLUMNS_PER_PRODUCT * verifier_products(PADDED_INSTANCES, n_log2, ROWS_LOG2, t, s_high)
    return round(low), round(high)


def proof_bytes(t, code):
    """The openings of one accumulation proof: 65 symbols and an old symbol a query, and two paths
    of two siblings a level."""
    return t * (INTERVAL * 8 + 2 * levels(2**code) * 2 * DIGEST * 8 + EXTENSION_BYTES)


def ntt_seconds(size_log2):
    return NTT_2_22_SECONDS * 2**(size_log2 - 22) * size_log2 / 22


def r_instance(room_at_2_19):
    """The Lean instance of variant R. Every asserted number is this script's arithmetic and the
    named theorem's. A size with no arithmetic here is quoted from its theorem."""
    print("\nR. the Lean instance: key 2^20, 2^26 equations, message 2^21, code 2^25, t = 132")
    n, k = 2**25, 2**21
    distance = n - k + 1
    radius = (distance - 1) // 2
    assert (distance, radius) == (31_457_281, 15_728_640)
    assert 2 * radius < distance <= 2 * (radius + 1)
    miss = Fraction(n - radius - 1, n)
    assert miss**132 <= Fraction(1, 2**120) < miss**131
    assert (Q - 1) % 8 == 4 and (Q - 1) % n != 0
    print(f"  distance {distance:,}, unique decoding radius {radius:,}, t = 132 the least"
          + lean("rStepRadii", "rShiftHalf")
          + "; q - 1 = 4 mod 8, so the 2^25 points are the powers of 2 and not a subgroup"
          + lean("rModulus_twoAdicity"))
    height = levels(n)
    assert height == 16 and 3**16 >= n > 3**15
    per_certificate = verifier_calls(QUERIES, 25, 26)
    assert per_certificate == (69 * 8 + 479) // 12 + 5_837 == 5_922
    assert first_degree(25, 26) == 34 and head_elements(26) == 6_792
    assert squeeze_blocks(6_792) == 566
    decider = root_calls(height, DIGEST)
    assert decider == 3**16 + (3**16 - 1) // 2 == 64_570_081 and 2**25 < decider < 2**26
    final = 2 * (per_certificate + decider)
    assert final == 129_152_006
    print(f"  compiled verifier {per_certificate:,} calls" + lean("rVerifyCalls_state")
          + f", decider {decider:,}" + lean("rCompiled_decideCalls")
          + f"; the compiled verifiers and the deciders of the deployed final verifier at most "
          f"{final:,} calls on every claim" + lean("rFinalCalls_deployed", "rClaimCalls"))
    lattice_acc, state, pending_input, hash_acc = 1_980, 54, 1 + DIGEST + 8, 248
    assert hash_acc == DIGEST + (25 + 1 + 26 + 8 + 1) * EXTENSION_DEGREE
    state_calls = 2 * sponge_calls(lattice_acc) + sponge_calls(state)
    pending_calls = (CAP + 1) * sponge_calls(pending_input)
    digests = state_calls + 2 * pending_calls + 2 * sponge_calls(hash_acc)
    assert (state_calls, pending_calls, sponge_calls(hash_acc), digests) == (335, 130, 21, 637)
    fold_nine, fold_ten, fold_light = 1_093, 1_195, 180
    assert final + digests + fold_nine == 129_153_736
    assert final + digests + fold_ten == 129_153_838
    assert fold_light <= fold_nine <= fold_ten
    print(f"  the digests of the deployed final verifier on the fixed sponge at most {digests} "
          f"calls: {state_calls} for the state hash with both lattice accumulators' digests, "
          f"{pending_calls} a kind for a pending chain within the cap, {sponge_calls(hash_acc)} "
          "a kind for a hash accumulator's digest" + lean("rDigestCalls", "queryBound_digestsM")
          + "; the verifier reads the fixed sponge through them and the last fold's verifier "
          "alone" + lean("rAccepts_iff_with"))
    print(f"  one deployed final verification at most {final + digests + fold_nine:,} calls "
          f"with 9 children and {final + digests + fold_ten:,} with 10"
          + lean("V1RVerifierCalls", "V1RVerifierCallsTen", "rVerifierCalls_values")
          + ", a query bound of the whole verifier as one computation that agrees with the "
          "final verifier on every claim" + lean("rAccepts_iff_verifierM",
                                                 "queryBound_verifierM")
          + f"; the last fold's verifier at most {fold_nine:,} or {fold_ten:,} calls on every "
          f"fold proof, the refresh fold's transcript, against {fold_light} for a light fold"
          + lean("queryBound_foldM", "rFoldCalls", "refreshStepCalls_r", "rRefreshCalls_ten",
                 "laneStepCalls_r")
          + "; with the key computed and not given, the same totals and (n - 1) // 12 + 1 "
          "calls a kind for the parameter digest of n elements, 10 and the kind's constraint "
          "system's words and its layout words"
          + lean("V1RKeyedVerifierCalls", "V1RKeyedVerifierCallsTen",
                 "queryBound_keyedVerifierM")
          + "; the constraint system's words are at most 170 and three for each term of the "
          "kind's rows and of the block's, one term for each constant of a row's four forms, "
          "so a kind's digest is at most (179 + 3 T + layout words) // 12 + 1 calls for T such "
          "terms, and T has no number because no theorem counts the terms of a step circuit's "
          "rows" + lean("length_ccsWords_rStepIVC_le", "V1RKeyedVerifierTerms",
                        "V1RKeyedVerifierTermsTen")
          + "; the bound counts calls and not the work between them: it leaves out the key's "
          "derivation with SHAKE128, the lattice deciders on both slot witnesses, the tags' "
          "derivation with SHAKE256, the fold verifier's sum-check and recombination checks, "
          "the algebra between calls and the final comparisons")
    print("  the five capacities of a kind's certificate hashes differ from each other and from "
          "the capacity of every hash that starts from a tag of two elements, by the hash's "
          "index in the third capacity element, and each kind's transcript starts from its own "
          "capacity, with the kind in the fourth; this is of the first state of each hash, the "
          "tree capacities are shared by both kinds, and no row or column is added"
          + lean("V1RTagSeparation", "rRefresh_sized"))
    print("  one certificate fails on at most (N + 5,922) * 2^-120 of the permutations at N "
          "queries" + lean("rCompiled_sound") + ", linear up to 2^123 queries"
          + lean("rSoundError_le_work", "rSoundError_exceeds"))

    capacity = 2**20 * LANES_PER_ELEMENT // DIGITS
    assert capacity == 1_636_801 and room_at_2_19 < 1_445_848
    verifier_columns, verifier_rows = 1_053_694, 1_059_742
    ideal_columns, ideal_rows, ideal_end = 312_999, 314_301, 330_801
    columns, rows, end = 1_366_693, 1_374_043, 1_445_839
    assert ideal_columns + verifier_columns == columns and ideal_rows + verifier_rows == rows
    assert end + 9 == 1_445_848 and capacity - (end + 9) == 190_953 and end + 9 <= 2**21
    assert rows + 8 == 1_374_051 and 2**26 - (rows + 8) == 65_734_813
    assert ideal_end + 9 == 330_810 and capacity - (ideal_end + 9) == 1_305_991
    assert ideal_rows + 8 == 314_309 and 2**26 - (ideal_rows + 8) == 66_794_555
    print(f"  deployed refresh circuit, 9 children: {columns:,} columns and {rows:,} rows"
          + lean("rRefresh_sized") + f", last column {end:,}" + lean("rRefresh_end")
          + f"; with the 9 constant and public columns {end + 9:,}, {capacity - end - 9:,} "
          f"below the lane capacity {capacity:,}" + lean("rRefresh_fits", "laneCapacity_r"))
    print(f"  of which the verifier block {verifier_columns:,} columns and {verifier_rows:,} rows"
          + lean("rAccVerifier_sized", "idealRefresh_saves"))
    print(f"  ideal refresh circuit, 9 children: {ideal_columns:,} columns and {ideal_rows:,} "
          f"rows, last column {ideal_end:,}" + lean("idealRefresh_sized", "idealRefresh_end")
          + f"; {capacity - ideal_end - 9:,} below the capacity" + lean("idealRefresh_fits"))
    print("  light circuit, deployed and ideal: 120,188 columns and 120,270 rows, last column "
          "126,062" + lean("rLight_sized", "rLight_end", "idealSides_light"))
    assert 1_465_645 + 9 == 1_465_654 and capacity - 1_465_654 == 171_147
    assert 1_392_635 + 8 == 1_392_643 and 2**26 - 1_392_643 == 65_716_221
    print("  10 children: deployed last column 1,465,645 and 1,392,635 rows, 171,147 below the "
          "capacity; ideal 350,607 and 332,893"
          + lean("rRefresh_end_ten", "idealRefresh_end_ten", "rRefresh_fits_ten")
          + "; the scheme targets are stated with 10 children too"
          + lean("V1RIdealSoundTen", "V1RCompleteTen", "V1RBridgeTen", "RDeployedSoundTen"))

    certificate, ideal_opening = 62_360, 1_016
    deployed_inputs, ideal_inputs = 79_146, 17_802
    assert deployed_inputs - ideal_inputs == certificate - ideal_opening == 61_344
    print(f"  the ideal refresh circuit has {deployed_inputs - ideal_inputs:,} fewer input columns: "
          f"the certificate's {certificate:,} less the {ideal_opening:,} of the exported "
          "statement's opening"
          + lean("rCert_width", "idealOpen_width", "rRefresh_inputs", "idealRefresh_inputs"))
    whole = sponge_calls(certificate)
    assert whole == 5_197 and whole * PER_CALL == 779_550 > capacity - end - 9
    print(f"  a certificate is {certificate:,} input columns" + lean("rCert_width")
          + f"; hashing it whole at rate {RATE} would take {whole:,} calls, "
          f"{whole * PER_CALL:,} columns, against a room of {capacity - end - 9:,} "
          "(this script's arithmetic, no Lean theorem), so a refresh exports three digests")

    word = (2**25 + 2**21) * EXTENSION_DEGREE
    assert word == 142_606_336 and 2 * word == 285_212_672
    assert (2**21 * EXTENSION_BYTES, 2**25 * EXTENSION_BYTES) == (64 * 2**20, 2**30)
    assert 2**25 == 33_554_432 <= ARITY**16 == 43_046_721
    print("  variant R's decider witness for each chain: a message of 2^21 entries over F_q^4, "
          f"{2**21 * EXTENSION_BYTES // 2**20} MiB, and a word of 2^25, "
          f"{2**25 * EXTENSION_BYTES // 2**30} GiB, in a tree of 3^16 = {ARITY**16:,} leaves")
    paths = QUERIES * ((INTERVAL + height * ARITY * DIGEST)
                       + OLD_ACCUMULATORS * (EXTENSION_DEGREE + height * ARITY * DIGEST))
    assert certificate == (INTERVAL * 8 + DIGEST + OLD_ACCUMULATORS * hash_acc + hash_acc
                           + (INTERVAL + CLAIMS_LOG2 * (first_degree(25, 26) + 1) + 1 + 25 * 3)
                           * EXTENSION_DEGREE + paths)
    kind_elements = CAP * 8 + certificate + hash_acc + word
    assert kind_elements == 142_669_456 and 2 * kind_elements == 285_338_912
    lattice = 2 * lattice_acc + 3 + (1 + 17 * 64 + 8) + 2 * 2**20 * 64 + (26 + 12)
    assert lattice == 134_222_826 and 2 * 2**20 * 64 == 134_217_728
    fold_words_nine, fold_words_ten = 11_672, 12_900
    proof_nine = lattice + fold_words_nine + 2 * kind_elements
    proof_ten = lattice + fold_words_ten + 2 * kind_elements
    assert (proof_nine, proof_ten) == (419_573_410, 419_574_638)
    assert f"{proof_nine * 8 / 2**30:.3f}" == f"{proof_ten * 8 / 2**30:.3f}" == "3.126"
    print(f"  the certificate part of an accepted deployed final proof at most "
          f"{2 * kind_elements:,} field elements" + lean("rFinalElems")
          + f": for each kind {CAP} pending public inputs of 8, one tail certificate of "
          f"{certificate:,}, and an accumulator of {hash_acc} with its witness of {word:,}; the "
          f"two deciders' witnesses are {2 * word:,} of it" + lean("rWordElements"))
    print(f"  an accepted deployed final proof at most {proof_nine:,} field elements with 9 "
          f"children and {proof_ten:,} with 10, at any number of steps"
          + lean("V1RProofSize", "V1RProofSizeTen", "rProofBound_values")
          + f": {lattice:,} for the lattice part and the side state, the refresh fold proof's "
          f"{fold_words_nine:,} or {fold_words_ten:,} 8-byte words, quoted from the theorem, and "
          f"the certificate part; computed, no Lean theorem: {proof_nine * 8 / 2**30:.3f} GiB at "
          f"8 bytes an element, of which the certificate part is "
          f"{2 * kind_elements * 8 / 2**30:.3f} GiB; a count of elements, since Lean gives no "
          "encoding of the whole proof")
    fresh = root_calls(height, INTERVAL)
    honest = fresh + decider
    assert (fresh, honest) == (279_803_686, 344_373_767)
    assert 2**35 * honest <= 2**64 < 2**36 * honest
    assert 2**37 * (2 * decider) <= 2**64 < 2**38 * (2 * decider)
    print(f"  the two commitments of one certificate, every leaf and every node hashed once: "
          f"{fresh:,} and {decider:,} calls, {honest:,} together" + lean("rCommitCalls")
          + "; at that count 2^64 calls hold 2^35 such pairs and not 2^36 (this script's "
          "arithmetic); the figure counts this prover's commitM alone and is no lower bound")
    leaf_hash_fresh, leaf_hash_acc, node_hash = (sponge_calls(INTERVAL), sponge_calls(DIGEST),
                                                 sponge_calls(ARITY * DIGEST))
    zero_fresh = leaf_hash_fresh + height * node_hash
    zero_acc = leaf_hash_acc + height * node_hash
    assert (leaf_hash_fresh, leaf_hash_acc, node_hash) == (6, 1, 1)
    assert (zero_fresh, zero_acc) == (22, 17)
    word_rows = 2**25
    assert word_rows <= ARITY**height and word_rows == 33_554_432
    reach = 2**64 // word_rows

    def nodes_above(rows):
        return sum(-(-rows // ARITY**(level + 1)) for level in range(height))

    all_fresh = leaf_hash_fresh * word_rows + nodes_above(word_rows)
    all_acc = leaf_hash_acc * word_rows + nodes_above(word_rows)
    all_fresh_full = leaf_hash_fresh * ARITY**height + nodes_above(ARITY**height)
    all_acc_full = leaf_hash_acc * ARITY**height + nodes_above(ARITY**height)
    assert (all_fresh, all_acc) == (218_103_818, 50_331_658)
    assert (all_fresh_full, all_acc_full) == (fresh, decider)
    assert 2**200 * ((ARITY**(height + 1) - 1) // (ARITY - 1)) * (leaf_hash_fresh + 1) + 3 <= Q**4
    assert reach == 2**39 and (reach + 1) * word_rows > 2**64
    assert word_rows < decider < honest
    print(f"  the commitment to the zero word of any length within {zero_fresh} calls in the "
          f"fresh tree and {zero_acc} in an accumulator's tree" + lean("V1RCommitZero")
          + "; a computation that returns, on every function and with forward queries only, "
          "the commitments to k words of n rows that all differ in their "
          f"first {RATE} elements makes at least k * n calls at the deployed tags, where a "
          "tree's leaf and node tags differ" + lean("V1RCommitLower", "le_of_computes_commits")
          + ", so 2^64 calls of such a computation return at most 2^39 such commitments of "
          "2^25 rows" + lean("rCommitReach")
          + f"; when the rows also differ from the zero row in their first {RATE} elements "
          "and k <= 2^200 it makes every call of every row's hash and one call for every "
          f"node above a row, {all_fresh_full:,} and {all_acc_full:,} a word of 3^16 rows, "
          f"the counts of commitM, and {all_fresh:,} and {all_acc:,} a word of 2^25 rows"
          + lean("V1RCommitLowerAll", "rCommitLowerAll_values", "le_of_computes_commits_all")
          + "; this is not a bound on the adversaries of the ideal bound, which query a "
          "permutation in both directions and need a share of the permutations only; no "
          "theorem bounds the certificates of an accepted claim, and the 2^49 a kind of "
          "the ideal bound is a bound on adversaries")
    transcript = 774
    messages = (2 * CLAIMS_LOG2 + 1) * transcript + (2 * 25 + 1) * (decider + transcript)
    challenges = (CLAIMS_LOG2 + 1) * transcript + (25 + 1) * (decider + transcript)
    prove = (fresh + messages + challenges + decider
             + QUERIES * (2 * fresh + OLD_ACCUMULATORS * 2 * decider))
    assert (messages, challenges) == (3_293_125_215, 1_678_848_422)
    assert prove == 96_231_021_892
    adversary = (66 + 3) * (decider + prove)
    assert adversary == 6_644_395_846_137 < 2**43 and decider + prove == 96_295_591_973
    print(f"  the output of the honest prover of one certificate is computed within {prove:,} "
          "calls, recomputing a commitment for each challenge and each path"
          + lean("rProveCalls") + f"; the honest ideal claim of a run of 66 steps within "
          f"{adversary:,} queries, {66 + 3} * {decider + prove:,}, one starting accumulator and "
          "one certificate charged to each step, to the final proof and to each kind's default "
          "certificate" + lean("rComputes_proveIdeal")
          + ", below 2^43, by an adversary that the ideal final verifier "
          "accepts on every permutation, with one exported certificate of the light kind and "
          "none of the refresh kind" + lean("V1RIdealHonest", "V1RIdealHonestExtracts")
          + "; an upper bound for one computation that is shown to exist, not an efficient "
          "prover's cost")
    print("  with 9 and with 10 children the honest prover is a function that picks no "
          "certificate among those that exist"
          + lean("V1RCompleteExplicit", "V1RIdealCompleteExplicit", "V1RCompleteExplicitTen",
                 "V1RIdealCompleteExplicitTen")
          + ", the audit of its data walks Mathlib and the toolchain, exempts no definition of "
          "this package, and finds classical decisions inside three Mathlib definitions of "
          "finitely supported functions alone" + lean("extendOnCube")
          + ", the honest adversary's count is the same with 10 children"
          + lean("V1RIdealHonestTen", "V1RIdealHonestExtractsTen")
          + ", and the non-vacuity targets name the run and the honest claim"
          + lean("V1RIdealNonVacuous", "V1RCompleteNonVacuous", "V1RIdealExplicitNonVacuous",
                 "V1RCompleteExplicitNonVacuous", "V1RIdealExplicitNonVacuousTen",
                 "V1RCompleteExplicitNonVacuousTen"))

    bound = LARGEST_BOUND
    calls = r_ideal_calls(bound, bound, per_certificate, decider)
    assert calls == 6_667_579_248_451_171_334 and 2**62 < calls < 2**63
    error = r_ideal_error(bound, bound, 2**64 + calls, per_certificate)
    over = r_ideal_error(2 * bound, 2 * bound,
                         2**64 + r_ideal_calls(2 * bound, 2 * bound, per_certificate, decider),
                         per_certificate)
    floor = r_ideal_error(0, 0, 2**64, per_certificate)
    assert Fraction(1, 2**55) < floor and error < Fraction(1, 2**54) < over
    print(f"  ideal scheme at 2^64 adversary queries and 2^49 exported certificates a kind: the "
          f"ideal final verifier calls the permutation {calls:,} times, between 2^62 and 2^63, "
          f"and the extractor fails on at most 2^{log2_fraction(error):.3f} of the "
          f"permutations, below 2^-54; above 2^-55 at every bound; above 2^-54 at 2^50"
          + lean("rIdealError_values", "V1RIdealSound"))
    assert CAP + 1 == INTERVAL
    print(f"  2^49 exported certificates a kind cover the runs of at most {INTERVAL} * 2^49 = "
          f"{INTERVAL * bound:,} steps, about 2^{math.log2(INTERVAL * bound):.2f}, not every "
          "run below q" + lean("refreshCount_run", "V1RIdealNonVacuous"))
    print("  no probability is proved for the deployed scheme; its knowledge soundness up to "
          "sponge collisions is the open proposition" + lean("two_slot_recursion_transfer")
          + ", which states it outright over a sampled seed and inherits nothing from the ideal "
          "bound; its hypotheses hold together at the deployed instance, whose "
          "parameter words end with the seed, which is non-vacuity and no proof of it" + lean("V1RTransferPremises"))


AKITA_MEASURED = {"before the first refresh, 2^28 cells": (75_258 + 479, 75_326 + 479),
                  "before the first refresh, 2^29 cells": (74_368 + 479, 74_438 + 479),
                  "past the first refresh": (74_438 + 2 * 479, 74_570 + 2 * 479)}
AKITA_MEDIAN = 74_507 + 2 * 479
AKITA_OTHER_SHAPES = {"a precommitted table of 2^26 cells": (75_612, 75_675, 75_741, 0),
                      "one group of two tables of 2^25": (75_585, 75_664, 75_704, 16),
                      "a second group of 2^11": (75_898, 75_946, 76_000, 16)}
VERIFIER_OPENING_BOUND = 77_479
OUTPUT_LIMIT_BYTES = 80_000


def compact_elements(state, shown, accumulators, acc_shown, sum_rounds, round_elements, named,
                     main_rounds):
    """CompactShape.elements: elements of Z_q outside the commitments and the opening."""
    return (1 + 2 * state + shown + accumulators * acc_shown
            + 2 * (sum_rounds * round_elements + named + main_rounds * 2))


def compact_before_refresh(index, main):
    return compact_elements(4, 2, 0, 208, 26 + index, 7, 8, main)


def acc_register(a):
    return compact_elements(4, 2, a, 208, 33, 8, 14 + 8 * a, 29)


def cubed_before_refresh(index, main):
    return compact_elements(4, 2, 0, 208, 26 + index, 3, 2 * 4 + 3, main)


def cubed_both_kinds(index, main):
    return compact_elements(4, 2, 0, 208, 26 + index, 3, 3 * 4 + 3, main)


def cubed_past_refresh(a):
    return compact_elements(4, 2, a, 208, 33, 4, 3 * 4 + 3 + (4 + 1) * 2 * a, 29)


def acc_cubed_register(a):
    return compact_elements(4, 2, a, 208, 33, 4, 14 + 8 * a + 3 + 4 * a, 29)


def frame_bytes(commitments):
    """CompactShape.frameBytes: the header, each committed table's value, two lengths."""
    return 5 + 16 * commitments + 8 + 8


def shared_points(a):
    """sharedPointsShape: each accumulator's D named once."""
    return compact_elements(4, 2, a, 4, 33, 4, 14 + 8 * a + 3 + 2 * a + 2 * 4 + 3 * 4 * a, 29)


def split_elements(state, shown, accumulators, acc_shown, head_rounds, head_elements,
                   tail_rounds, tail_elements, named, main_rounds):
    """SplitShape.elements: the rounds past the sums' rounds send fewer elements after one."""
    return (1 + 2 * state + shown + accumulators * acc_shown
            + 2 * (head_rounds * head_elements + 1 + tail_rounds * tail_elements + named
                   + main_rounds * 2))


def split_points(a):
    """splitPointsShape: each mu named with its word, three elements in the 7 later rounds."""
    return split_elements(4, 2, a, 4, 26, 4, 7, 3,
                          14 + 8 * a + 3 + 2 * a + 2 * 4 + (2 * 4 + 2) * a, 29)


def solved_points(a):
    """solvedPointsShape: without the values that the last check is affine in."""
    return split_elements(4, 2, a, 4, 26, 4, 7, 3,
                          14 + 8 * a + 3 + 2 * a + 2 * 4 + (2 + 4) * a, 29)


def hidden_points(a):
    return compact_elements(4, 2, a, 4, 33, 4, 17 + 12 * a + 2 * 4 + 3 * 4 * a, 29)


def direct_close_output():
    print("\nFinal output of the direct close outside Akita's commitments and opening, in bytes "
          "at 8 an element (DR-045 section 9, DR-051)")
    for index, main in ((0, 22), (3, 24), (7, 28), (7, 29)):
        assert compact_before_refresh(index, main) == 391 + 14 * index + 4 * main
        assert cubed_before_refresh(index, main) == 189 + 6 * index + 4 * main
        assert cubed_both_kinds(index, main) == 197 + 6 * index + 4 * main
        assert (cubed_before_refresh(index, main) + 202 + 8 * index
                == compact_before_refresh(index, main))
    for a in (1, 2):
        assert acc_register(a) == 683 + 224 * a
        assert cubed_past_refresh(a) == 421 + 228 * a
        assert cubed_past_refresh(a) + 262 == acc_register(a) + 4 * a
    degree_eight = [compact_before_refresh(0, 22), compact_before_refresh(3, 24),
                    compact_before_refresh(7, 28), compact_before_refresh(7, 29),
                    acc_register(1), acc_register(2)]
    cubed = [cubed_before_refresh(0, 22), cubed_before_refresh(3, 24),
             cubed_before_refresh(7, 28), cubed_before_refresh(7, 29),
             cubed_past_refresh(1), cubed_past_refresh(2)]
    assert [8 * e for e in degree_eight] == [3832, 4232, 4808, 4840, 7256, 9048]
    assert [8 * e for e in cubed] == [2216, 2424, 2744, 2776, 5192, 7016]
    assert (72, 16, 3328, 2 * 33 * 4 * 8, 2 * (15 + 20) * 8, 928) == (72, 16, 3328, 2112, 560, 928)
    assert 72 + 16 + 3328 + 2112 + 560 + 928 == 8 * cubed_past_refresh(2)
    names = ["one step", "up to 7 steps", "before the first refresh, 2^28 cells",
             "before the first refresh, 2^29 cells", "past the first refresh, one accumulator",
             "past the first refresh, both accumulators"]
    for name, old, new in zip(names, degree_eight, cubed):
        print(f"  {name}: degree 8 {8 * old:,}, with cube members {8 * new:,}, "
              f"{8 * (old - new):,} fewer")
    print("  [compactOutput_bytes, accRegisterShape_elements, compactCubed_elements, "
          "compactCubed_bytes, compactCubed_breakdown, compactCubed_saving]")
    print("  the rows past the first refresh with cube members count the first design; the "
          "constructed register's count is below")
    assert (frame_bytes(1), frame_bytes(2)) == (37, 53)
    assert AKITA_MEASURED == {"before the first refresh, 2^28 cells": (75_737, 75_805),
                              "before the first refresh, 2^29 cells": (74_847, 74_917),
                              "past the first refresh": (75_396, 75_528)}
    assert AKITA_MEDIAN == 75_465
    before = [8 * cubed_before_refresh(7, main) + frame_bytes(1) for main in (28, 29)]
    past = [8 * cubed_past_refresh(a) + frame_bytes(2) for a in (1, 2)]
    assert (before, past) == ([2781, 2813], [5245, 7069])
    assert [OUTPUT_LIMIT_BYTES - b for b in before + past] == [77_219, 77_187, 74_755, 72_931]
    before_28 = [before[0] + m for m in AKITA_MEASURED["before the first refresh, 2^28 cells"]]
    before_29 = [before[1] + m for m in AKITA_MEASURED["before the first refresh, 2^29 cells"]]
    assert (before_28, before_29) == ([78_518, 78_586], [77_660, 77_730])
    akita_low, akita_high = AKITA_MEASURED["past the first refresh"]
    assert all(total + akita_low > OUTPUT_LIMIT_BYTES for total in past)
    room = (OUTPUT_LIMIT_BYTES - akita_low) // 8
    assert room == 575 and cubed_past_refresh(1) > room and 75_400 < AKITA_MEDIAN
    print(f"  on the wire, with the frame of {frame_bytes(1)} bytes for one committed group and "
          f"{frame_bytes(2)} for two [frameBytes_one, frameBytes_two, wireBytes_eq]")
    print(f"  before the first refresh: {before[0]:,} + Akita's part at 2^28 cells and "
          f"{before[1]:,} + Akita's part at 2^29, at most {OUTPUT_LIMIT_BYTES:,} for Akita's part "
          f"up to {OUTPUT_LIMIT_BYTES - before[0]:,} and {OUTPUT_LIMIT_BYTES - before[1]:,} "
          f"[compactCubed_against_limit]")
    print(f"  at the measured Akita's part (an input): {before_28[0]:,} to {before_28[1]:,} at "
          f"2^28 cells and {before_29[0]:,} to {before_29[1]:,} at 2^29 "
          f"[compactCubed_at_measurement]")
    print(f"  past the first refresh, the first design with cube members: {past[0]:,} and "
          f"{past[1]:,} + Akita's part, over {OUTPUT_LIMIT_BYTES:,} at the measured "
          f"{akita_low:,} to {akita_high:,} [compactCubed_against_limit, pastRefresh_measured]")
    print(f"  room outside an Akita's part of {akita_low:,} bytes or more, before the frame: at most "
          f"{room} elements; the count with cube members is {cubed_past_refresh(1)} and "
          f"{cubed_past_refresh(2)}")
    for a in (1, 2):
        assert acc_cubed_register(a) == 425 + 232 * a
        assert acc_cubed_register(a) == cubed_past_refresh(a) + 4 + 4 * a
        assert acc_cubed_register(a) + 258 == acc_register(a) + 8 * a
        assert hidden_points(a) == 441 + 52 * a
        assert hidden_points(a) + 180 * a == acc_cubed_register(a) + 16
    constructed = [8 * acc_cubed_register(a) for a in (1, 2)]
    hidden = [8 * hidden_points(a) for a in (1, 2)]
    assert constructed == [5256, 7112] and hidden == [3944, 4360]
    constructed_wire = [c + frame_bytes(2) for c in constructed]
    hidden_wire = [h + frame_bytes(2) for h in hidden]
    assert (constructed_wire, hidden_wire) == ([5309, 7165], [3997, 4413])
    assert [OUTPUT_LIMIT_BYTES - w for w in constructed_wire + hidden_wire] == [
        74_691, 72_835, 76_003, 75_587]
    assert all(c + akita_low > OUTPUT_LIMIT_BYTES for c in constructed_wire)
    hidden_totals = [(h + akita_low, h + akita_high) for h in hidden_wire]
    assert hidden_totals == [(79_393, 79_525), (79_809, 79_941)]
    assert [OUTPUT_LIMIT_BYTES - t for t in reversed(hidden_totals[1])] == [59, 191]
    assert [h + AKITA_MEDIAN for h in hidden_wire] == [79_462, 79_878]
    other = {name: [(h + extra + low, h + extra + high) for h in hidden_wire]
             for name, (low, _, high, extra) in AKITA_OTHER_SHAPES.items()}
    assert other == {"a precommitted table of 2^26 cells": [(79_609, 79_738), (80_025, 80_154)],
                     "one group of two tables of 2^25": [(79_598, 79_717), (80_014, 80_133)],
                     "a second group of 2^11": [(79_911, 80_013), (80_327, 80_429)]}
    assert all(both_totals[0] > OUTPUT_LIMIT_BYTES for _, both_totals in other.values())
    assert hidden_wire[1] + VERIFIER_OPENING_BOUND + 2 * 479 == 82_850
    for a in (1, 2):
        assert shared_points(a) == 441 + 48 * a == hidden_points(a) - 4 * a
    shared = [8 * shared_points(a) for a in (1, 2)]
    shared_wire = [b + frame_bytes(2) for b in shared]
    assert (shared, shared_wire) == ([3912, 4296], [3965, 4349])
    assert [OUTPUT_LIMIT_BYTES - w for w in shared_wire] == [76_035, 75_651]
    shared_totals = [(w + akita_low, w + akita_high) for w in shared_wire]
    assert shared_totals == [(79_361, 79_493), (79_745, 79_877)]
    assert [OUTPUT_LIMIT_BYTES - t for t in reversed(shared_totals[1])] == [123, 255]
    shared_medians = [shared_wire[1] + extra + median
                      for _, median, _, extra in AKITA_OTHER_SHAPES.values()]
    assert shared_medians == [80_024, 80_029, 80_311]
    for a in (1, 2):
        assert split_points(a) == 429 + 44 * a == shared_points(a) - (12 + 4 * a)
        assert solved_points(a) == 429 + 36 * a == split_points(a) - 8 * a
    split_wire = [8 * split_points(a) + frame_bytes(2) for a in (1, 2)]
    solved_wire = [8 * solved_points(a) + frame_bytes(2) for a in (1, 2)]
    assert (split_wire, solved_wire) == ([3837, 4189], [3773, 4061])
    assert [OUTPUT_LIMIT_BYTES - w for w in solved_wire] == [76_227, 75_939]
    solved_totals = [(w + akita_low, w + akita_high) for w in solved_wire]
    assert solved_totals == [(79_169, 79_301), (79_457, 79_589)]
    assert [OUTPUT_LIMIT_BYTES - t for t in reversed(solved_totals[1])] == [411, 543]
    wide_low, wide_median, wide_high, _ = AKITA_OTHER_SHAPES["a precommitted table of 2^26 cells"]
    solved_wide = [(w + wide_low, w + wide_high) for w in solved_wire]
    assert solved_wide == [(79_385, 79_514), (79_673, 79_802)]
    assert [OUTPUT_LIMIT_BYTES - t for t in reversed(solved_wide[1])] == [198, 327]
    assert (solved_wire[1] + AKITA_MEDIAN, solved_wire[1] + wide_median) == (79_526, 79_736)
    split_wide = (split_wire[1] + wide_low, split_wire[1] + wide_high)
    assert split_wide == (79_801, 79_930)
    solved_other = {name: (solved_wire[1] + extra + low, solved_wire[1] + extra + high)
                    for name, (low, _, high, extra) in AKITA_OTHER_SHAPES.items()}
    assert solved_other["one group of two tables of 2^25"] == (79_662, 79_781)
    assert solved_other["a second group of 2^11"] == (79_975, 80_077)
    assert solved_wire[1] + VERIFIER_OPENING_BOUND + 2 * 479 == 82_498
    assert (solved_wire[1] - 48, solved_wire[0] - 16) == (4013, 3757)
    assert [(2 * a + 8) * 16 for a in (1, 2)] == [160, 192]
    assert 96 + 64 + 64 + 128 == 352 and 352 + 48 + (2 * 2 + 8) * 16 + 14 + 32 == 638
    aligned_wire = {"two tables of 2^25": 8 * solved_points(2) + frame_bytes(3),
                    "one table of 2^26": 8 * solved_points(2) + frame_bytes(2),
                    "one accumulator": 8 * solved_points(1) + frame_bytes(2)}
    assert list(aligned_wire.values()) == [4077, 4061, 3773]
    assert [OUTPUT_LIMIT_BYTES - w for w in aligned_wire.values()] == [75_923, 75_939, 76_227]
    pair_low, _, pair_high, _ = AKITA_OTHER_SHAPES["one group of two tables of 2^25"]
    aligned_measured = {"two tables of 2^25": (pair_low, pair_high),
                        "one table of 2^26": (wide_low, wide_high),
                        "one accumulator": (akita_low, akita_high)}
    aligned_totals = [(aligned_wire[m] + low, aligned_wire[m] + high)
                      for m, (low, high) in aligned_measured.items()]
    assert aligned_totals == [(79_662, 79_781), (79_673, 79_802), (79_169, 79_301)]
    assert [(OUTPUT_LIMIT_BYTES - high, OUTPUT_LIMIT_BYTES - low)
            for low, high in aligned_totals] == [(219, 338), (198, 327), (699, 831)]
    index_rounds, named_once, merged, eta, linear = (7 * 2 - 2) * 8, (64, 32), (64, 32), (48, 16), 80
    both = index_rounds + named_once[0] + merged[0] + eta[0] + linear
    one = index_rounds + named_once[1] + merged[1] + eta[1] + linear
    assert (both, one, both + 14 + 32, both + 14 + 32 + 72) == (352, 256, 398, 470)
    assert both + 14 + 32 + 72 < 600
    assert (hidden_wire[1] - 398, OUTPUT_LIMIT_BYTES - (hidden_wire[1] - 398)) == (4015, 75_985)
    assert 2**29 - 310_902_784 == 225_968_128 < 3 * 103_974_891
    designed = hidden_wire[1] - both
    assert (designed, designed + akita_high, designed + 75_741, designed + 16 + 75_704) == (
        4061, 79_589, 79_802, 79_781)
    assert designed + 16 + 75_898 <= OUTPUT_LIMIT_BYTES < designed + 16 + 76_000
    assert shared_wire[1] - index_rounds + 75_741 == 79_994
    assert all(hidden_points(a) == acc_cubed_register(a) - 204 * a + 2 * (8 + 12 * a)
               for a in (0, 1, 2))
    mix_draw, shared_draw, main_draw = 4 * 2, 26 + 7 + 4 + 17, 21 + 4 + 2
    assert max(2 * 21, 134 + 134 + 2, mix_draw, shared_draw, main_draw) == 270 <= 300
    point_cells = 2 * 4 * (25 + 26)
    tree_cells = 4 * 8 * 2 ** 14
    first_end = 131 * 2**21 + 2 * 2 * (4 * 2**21) + 2 * 2 * 64
    trees_end = 148 * 2**21 + tree_cells
    assert (point_cells, tree_cells) == (408, 2**19)
    assert 57_768 + point_cells == 58_176 <= 131 * 2**21
    assert first_end <= 148 * 2**21 and trees_end == 310_902_784 <= 2**29
    assert point_cells + tree_cells == 524_696 == 2 * 262_348
    assert (72, 16, 64, 2112, 2 * (17 + 24 + 8 + 24) * 8, 928) == (72, 16, 64, 2112, 1168, 928)
    assert 72 + 16 + 64 + 2112 + 1168 + 928 == hidden[1]
    assert 1 + 2 * 4 + 2 + 2 * 204 + 2 * (29 * 2) == 535 and room - 535 < 2 * 33
    assert 1 + 2 * 4 + 2 + 2 * 104 + 2 * (29 * 2) == 335 and 335 + 2 * (33 * 4) > room
    print(f"  past the first refresh, the constructed register with cube and tower members: "
          f"{constructed[0]:,} and {constructed[1]:,} in the game's messages, "
          f"{constructed_wire[0]:,} and {constructed_wire[1]:,} + Akita's part on the wire, over "
          f"{OUTPUT_LIMIT_BYTES:,} at the measured Akita's part "
          f"[accCubedRegisterShape_elements, pastRefresh_against_limit, "
          f"pastRefresh_at_measurement]")
    print(f"  past the first refresh, the constructed register with the points committed: "
          f"{hidden[0]:,} and {hidden[1]:,} in the game's messages, {hidden_wire[0]:,} and "
          f"{hidden_wire[1]:,} + Akita's part on the wire, at most {OUTPUT_LIMIT_BYTES:,} for "
          f"Akita's part up to {OUTPUT_LIMIT_BYTES - hidden_wire[0]:,} and "
          f"{OUTPUT_LIMIT_BYTES - hidden_wire[1]:,} [rHidden_shape, hiddenPointsShape_elements, "
          f"hiddenPointsShape_breakdown, pastRefresh_against_limit, pastRefresh_room]")
    print(f"  at the measured Akita's part: {hidden_totals[0][0]:,} to {hidden_totals[0][1]:,} "
          f"with one accumulator and {hidden_totals[1][0]:,} to {hidden_totals[1][1]:,} with "
          f"both, 59 to 191 inside [pastRefresh_at_measurement, pastRefresh_at_median]")
    for name, (one_totals, both_totals) in other.items():
        print(f"  with {name}: {one_totals[0]:,} to {one_totals[1]:,} with one accumulator and "
              f"{both_totals[0]:,} to {both_totals[1]:,} with both, the second over {OUTPUT_LIMIT_BYTES:,} "
              f"[pastRefresh_other_shapes]")
    print(f"  at the verifier's bound on the opening, {VERIFIER_OPENING_BOUND:,}: 82,850 with both "
          f"accumulators [pastRefresh_format_bound]")
    print(f"  with each accumulator's D named once: {shared[0]:,} and {shared[1]:,} in the game's "
          f"messages, {shared_wire[0]:,} and {shared_wire[1]:,} + Akita's part on the wire, at "
          f"most {OUTPUT_LIMIT_BYTES:,} for Akita's part up to "
          f"{OUTPUT_LIMIT_BYTES - shared_wire[0]:,} and {OUTPUT_LIMIT_BYTES - shared_wire[1]:,}; "
          f"at the measured Akita's part {shared_totals[0][0]:,} to {shared_totals[0][1]:,} and "
          f"{shared_totals[1][0]:,} to {shared_totals[1][1]:,}, 123 to 255 inside; at the medians of "
          f"the other shapes {shared_medians[0]:,}, {shared_medians[1]:,} and "
          f"{shared_medians[2]:,}, over "
          f"[rHiddenShared_shape, sharedPointsShape_elements, sharedPoints_against_limit, "
          f"sharedPoints_at_measurement, sharedPoints_other_shapes]")
    print(f"  the further reductions evaluated add to at most {both} bytes with both accumulators "
          f"and {one} with one, {both + 46} with the encoding and {both + 118} without the "
          f"statement, under 600; with the {both} the count with both accumulators would be "
          f"{designed:,} + Akita's part [furtherReductions_count, furtherReductions_at_shapes, "
          f"degreeTwo_rows_overflow]")
    print(f"  constructed, with each mu named with its word and three elements in the 7 later "
          f"rounds: {split_wire[0]:,} and {split_wire[1]:,} + Akita's part; without the values "
          f"that the last check is affine in: {solved_wire[0]:,} and {solved_wire[1]:,} + Akita's "
          f"part, at most {OUTPUT_LIMIT_BYTES:,} for Akita's part up to "
          f"{OUTPUT_LIMIT_BYTES - solved_wire[0]:,} and {OUTPUT_LIMIT_BYTES - solved_wire[1]:,}; "
          f"with both accumulators {solved_totals[1][0]:,} to {solved_totals[1][1]:,} at the "
          f"measured Akita's part with a precommitted table of 2^25 cells and "
          f"{solved_wide[1][0]:,} to {solved_wide[1][1]:,} with 2^26, by count "
          f"[rHiddenSplit_shape, splitPoints_against_limit, rHiddenSolved_shape, "
          f"solvedPointsShape_elements, solvedPoints_against_limit, solvedPoints_at_measurement, "
          f"solvedPoints_at_wider_table, solvedPoints_other_shapes, solvedPoints_format_bound, "
          f"solvedPoints_designs]")
    print(f"  its largest draw has size 270 against the bound 300 [rHidden_fits]; it adds "
          f"{point_cells + tree_cells:,} cells to the main table, the last at cell "
          f"{trees_end:,} of 2^29 = {2**29:,} [rHidden_cells]")


def main():
    assert factor(Q - 1) == [2, 2, 11, 137, 547, 5594472617641]
    assert factor(Q + 1) == [2, 3, 7, 439208192231179799]
    print("2-adicity of q - 1: 2; of q^2 - 1: 3")

    assert sponge_calls(8) == 1 and sponge_calls(12) == 1 and sponge_calls(65) == 6
    column_room = 2**KEY_LOG2 * LANES_PER_ELEMENT // DIGITS
    assert column_room == 818_400
    print(f"field columns a key of 2^19 elements holds at 41 lanes a column: {column_room:,}")
    print(f"Poseidon2 calls that fit beside the refresh circuit: {(column_room - REFRESH) // PER_CALL:,}")

    print("\nColumn exponent")
    assert 2**18 < REFRESH <= 2**19 and columns_log2(REFRESH) == COLUMN_EXPONENT
    assert 2**16 < LIGHT <= 2**17
    print(f"  2^18 = {2**18:,} < {REFRESH:,} <= 2^19 = {2**19:,}: 19 is the least exponent that "
          f"holds the refresh circuit's columns" + lean("TwoAccumulator.refresh_step_size_nine"))
    print(f"  the light circuit's {LIGHT:,} columns" + lean("TwoAccumulator.light_step_size")
          + " would fit 2^17; Lean commits both kinds at 2^19" + lean("v1Compilers"))

    print("\nA. hash the K children inside the circuit")
    assert 3**40 < Q < 3**41
    trits = K * 2**KEY_LOG2 * LANES_PER_ELEMENT
    packed = math.ceil(trits / 40)
    calls = math.ceil(packed / RATE)
    print(f"  {trits:,} digits, {packed:,} field elements at 40 digits each, "
          f"{calls:,} calls, {calls * PER_CALL:,} columns")
    assert calls * PER_CALL > 100 * column_room

    print("\nB. open every Ajtai witness of an interval by hash")
    digits = (INTERVAL - 1 + K) * 2**KEY_LOG2 * LANES_PER_ELEMENT
    elements = math.ceil(digits / 40)
    print(f"  {digits:,} ternary digits, {elements:,} field elements at 40 digits each, "
          f"{elements * 8 / 2**30:.2f} GiB; codeword {2 * elements * 8 / 2**30:.2f} GiB at rate 1/2, "
          f"{16 * elements * 8 / 2**30:.2f} GiB at rate 1/16")
    assert elements == 61_236_839

    print("\nRewinding")
    tree = math.log2(int(V1["knowledge_errors"]["step_tree_size"]))
    assert int(V1["knowledge_errors"]["step_tree_size"]) == 2**38 * 3 * 9**25
    print(f"  one step's tree (v1.json, /knowledge_errors/step_tree_size): 2^{tree:.2f} leaves")
    print(f"  two folds: 2^{2 * tree:.1f}; an interval of {INTERVAL} folds: 2^{INTERVAL * tree:,.0f}; "
          f"a cap of 8, 9 folds: 2^{9 * tree:,.0f}")
    assert 118.8 < tree < 118.9 and round(INTERVAL * tree) == 7_724

    print("\nSchedule and certificates (Schedule.advance at a cap of 64)")
    run = 1_064_964
    kinds = step_kinds(CAP, run + 2)
    refresh_at = [j for j, kind in enumerate(kinds) if kind == "refresh"]
    assert all((kind == "refresh") == (j >= 65 and (j - 65) % 4_225 % 66 == 0)
               for j, kind in enumerate(kinds))
    assert refresh_at[0] == 65 and refresh_at[65] - refresh_at[0] == 4_225
    counted = 0
    for n, kind in enumerate(kinds):
        assert counted == refresh_steps(n)
        counted += kind == "refresh"
    print("  step j, counted from 0, runs the refresh circuit exactly when j >= 65 and "
          "(j - 65) mod 4225 is a multiple of 66; the period is 4,225 = 65^2 steps, 4,160 light "
          "and 65 refresh" + lean("stepKind_v1", "kindCount_refresh_v1"))
    assert 2**20 <= CHAIN_BOUND * INTERVAL and (CHAIN_BOUND - 1) * INTERVAL < 2**20
    print(f"  {CHAIN_BOUND:,} certificates of {INTERVAL} steps hold 2^20 steps and "
          f"{CHAIN_BOUND - 1:,} do not" + lean("v1RunCertificates"))
    assert max(chain_certificates(run)) == CHAIN_BOUND < max(chain_certificates(run + 1))
    light_steps, refresh_count = run - refresh_steps(run), refresh_steps(run)
    light_certs, refresh_certs = chain_certificates(run)
    assert (light_steps, refresh_count, light_certs, refresh_certs) == (1_048_580, 16_384, 16_132, 253)
    print(f"  both chains have at most {CHAIN_BOUND:,} certificates exactly in the runs of at most "
          f"{run:,} steps" + lean("v1_certCounts_le_iff", "v1CertRun_values")
          + f": {light_steps:,} light steps in "
          f"{light_certs:,} certificates, and {refresh_count:,} refresh steps in {refresh_certs}")
    for bound in list(range(0, 200)) + [4_095, 4_096, 4_097, CHAIN_BOUND]:
        longest = cert_run(bound)
        assert max(chain_certificates(longest)) <= bound < max(chain_certificates(longest + 1))
    long_run = cert_run(LONG_BOUND)
    assert cert_run(CHAIN_BOUND) == run and long_run == 70_883_737_599
    assert cert_run(LARGEST_BOUND) == 37_163_493_018_828_799 < Q
    assert max(chain_certificates(long_run)) == LONG_BOUND < max(chain_certificates(long_run + 1))
    print(f"  at every bound, both chains have at most `bound` certificates exactly in the runs of "
          f"at most 66 * bound + floor((bound - 1) / 64) steps" + lean("v1CertRun",
                                                                         "v1_certCounts_le_iff")
          + f": {long_run:,} steps at 2^30 and {cert_run(LARGEST_BOUND):,} at 2^49"
          + lean("v1CertRun_values"))
    kinds_run = 1_064_959
    assert kinds_run - refresh_steps(kinds_run) == 2**20 and refresh_steps(kinds_run) == 16_383
    assert kinds_run + 1 - refresh_steps(kinds_run + 1) == 2**20 + 1
    print(f"  both kinds have at most 2^20 steps exactly in the runs of at most {kinds_run:,} "
          f"steps: 2^20 light and 16,383 refresh" + lean("v1_kindSteps_le_iff"))

    print("\nThe compiled step as Lean defines it, at k = 2^19, n = 2^23, t = 132, 8 public elements")
    n, k = 2**CODE_LOG2, 2**COLUMN_EXPONENT
    distance = n - k + 1
    radius = (distance - 1) // 2
    miss = Fraction(n - radius - 1, n)
    assert (distance, radius) == (7_864_321, 3_932_160)
    assert 2 * radius < distance <= 2 * (radius + 1)
    assert (distance - 1) // 3 == 2_621_440
    assert miss**132 <= Fraction(1, 2**120) < miss**131
    bias = 1 + Fraction(n, Q)
    assert miss**132 * bias**132 <= Fraction(1, 2**120) < miss**131 * bias**131
    third = Fraction(n - (distance - 1) // 3 - 1, n)
    assert third**222 <= Fraction(1, 2**120) < third**221
    assert Fraction(1, 2**121) < mid_density() < Fraction(3, 4 * 2**120)
    t = queries(120, UNIQUE)
    rho = evaluation_claims_log2(t)
    assert (t, rho, 2**rho - 1 - t) == (QUERIES, 8, 123)
    height = levels(n)
    assert height == 15 and 3**15 >= n > 3**14
    assert first_degree(CODE_LOG2) == 33 and first_degree(CODE_LOG2, 21) == 29
    head, mid = head_elements(), mid_elements(t)
    assert (head, squeeze_blocks(head), mid, squeeze_blocks(mid)) == (6_532, 545, 164, 14)
    assert all(verifier_calls(t, CODE_LOG2, public=kappa) == (69 * kappa + 467) // 12 + 5_550
               for kappa in range(1, 200))
    fresh_path = sponge_calls(INTERVAL) + height
    old_path = sponge_calls(DIGEST) + height
    assert (fresh_path, old_path, calls_per_query(CODE_LOG2)) == (21, 16, 37)
    per_certificate = verifier_calls(t, CODE_LOG2)
    assert per_certificate == 5_634 and verifier_calls(t, CODE_LOG2, public=17) == 5_686
    assert transcript_calls(t, CODE_LOG2) == 750
    print(f"  message length 2^{COLUMN_EXPONENT}, code length 2^{CODE_LOG2}, rate 1/16, distance "
          f"{distance:,}, unique decoding radius {radius:,}" + lean("v1StepCode", "v1StepRadii"))
    print(f"  t = {t} is the least t with ((n - e - 1) / n)^t <= 2^-120, with or without the bias "
          f"of a position drawn as a field element" + lean("v1ShiftHalf", "v1ShiftBiased")
          + f"; s = {2**rho - 1 - t} dummy claims, rho = {rho}" + lean("v1ShiftPadding"))
    print(f"  at a third of the distance, radius {(distance - 1) // 3:,}, the least t is 222"
          + lean("v1ShiftThird"))
    print(f"  trees of arity {ARITY} and height {height}, the least with 3^h >= 2^23"
          + lean("v1Compiled_freshLeaves", "v1TreeHeight_least"))
    print(f"  first sum-check rounds of degree {first_degree(CODE_LOG2)}"
          + lean("v1SumCheckTerms", "v1FirstRoundDegree"))
    print(f"  first squeeze {head:,} field elements over {squeeze_blocks(head)} blocks, mid squeeze "
          f"{mid} over {squeeze_blocks(mid)}"
          + lean("v1Compiled_headSize", "v1Compiled_midSize", "v1Blocks"))
    print(f"  a path of the fresh tree costs {fresh_path} calls and a path of the accumulator's "
          f"tree {old_path}" + lean("v1Compiled_pathCalls"))
    print(f"  verifier: {transcript_calls(t, CODE_LOG2)} transcript calls and {t} * "
          f"{calls_per_query(CODE_LOG2)} path calls, {per_certificate:,} together at 8 public "
          f"elements, on every proof" + lean("v1Compiled_verify_queryBound", "v1VerifyCalls_state"))
    print(f"  the same count at kappa public elements is (69 kappa + 467) / 12 + 5550 rounded "
          f"down; {verifier_calls(t, CODE_LOG2, public=17):,} at 17"
          + lean("v1Compiled_verifyCalls", "v1VerifyCalls_rank"))

    print("\nOne certificate, work over advantage")
    work = 2**123
    assert sound_rate(work) < Fraction(1, 2**120)
    print("  the error at N queries is at most N * 2^-120 for N <= 2^123"
          + lean("v1SoundRate_lt", "v1SoundError_le_work"))
    over = 2**124
    floor = over * (collide(545, over) + collide(1, over) + collide(14, over)
                    + mid_density() - Fraction(1, Q**164))
    assert floor > Fraction(over, 2**120)
    print("  and above N * 2^-120 at N = 2^124" + lean("v1SoundError_ge", "v1SoundError_exceeds"))
    for queries_log2, bits in ((56, 64), (64, 56), (80, 40)):
        bound = 2**queries_log2
        error = bound * sound_rate(bound)
        assert error < Fraction(1, 2**bits)
        print(f"  N = 2^{queries_log2}: below 2^-{bits}, about 2^{log2_fraction(error):.2f}"
              + lean("v1SoundError_tolerates"))
    at = 2**64
    escapes = at * esc_rate(at)
    head_term = at * squeeze_rate(6_532, HEAD_DENSITY, at)
    round_term = at * squeeze_rate(4, ROUND_DENSITY, at)
    mid_term = at * squeeze_rate(164, mid_density(), at)
    assert escapes < Fraction(1, 2**124) and head_term < Fraction(1, 2**117)
    assert round_term < Fraction(1, 2**126)
    assert Fraction(1, 2**57) < mid_term < Fraction(3, 4 * 2**56)
    print(f"  the terms at 2^64 queries: escapes 2^{log2_fraction(escapes):.1f}" + lean("v1EscTerm")
          + f", head squeeze 2^{log2_fraction(head_term):.1f}, a round's "
          f"2^{log2_fraction(round_term):.1f}, mid squeeze 2^{log2_fraction(mid_term):.2f}"
          + lean("v1SqueezeTerms"))
    print(f"  with the verifier's calls counted, an adversary of N queries fails one certificate "
          f"on at most (N + {per_certificate:,}) * 2^-120 of the permutations"
          + lean("v1Compilers_sound"))

    print("\nL. the final verifier checks every certificate")
    decider = root_calls(height, DIGEST)
    assert decider == 3**15 + (3**15 - 1) // 2 == 21_523_360 and 2**24 < decider < 2**25
    print(f"  the decider recomputes the root of a tree of 3^15 = {3**15:,} leaves, the zero rows "
          f"past the word's 2^23 symbols among them: {decider:,} calls a chain"
          + lean("v1Compilers_decideCalls"))
    skipped = root_calls_skipping_padding(n, DIGEST)
    print(f"  ESTIMATE, no Lean definition: a root computation that skips the all-zero subtrees "
          f"would take about {skipped:,} calls a chain, {decider - skipped:,} fewer")
    final_calls = cert_calls(CHAIN_BOUND, per_certificate, decider)
    assert final_calls == 224_822_096 and 2**27 < final_calls < 2**28
    print(f"  final verifier at the bound {CHAIN_BOUND:,}: at most 2 * ({CHAIN_BOUND:,} * "
          f"{per_certificate:,} + {decider:,}) = {final_calls:,} calls"
          + lean("v1CertCalls", "v1CertError_run"))
    honest_calls = (light_certs + refresh_certs) * per_certificate + 2 * decider
    print(f"  on the honest log of a run of {run:,} steps, {light_certs:,} + {refresh_certs} "
          f"certificates: {honest_calls:,} calls")
    first = cert_first_error(CHAIN_BOUND, 2**64 + final_calls, per_certificate)
    assert Fraction(1, 2**55) < first < Fraction(1, 2**55) + Fraction(1, 2**90)
    print(f"  long-run error at 2^64 adversary queries and the bound {CHAIN_BOUND:,}: "
          f"2^{log2_fraction(first):.6f}, above 2^-55 and below 2^-55 + 2^-90"
          + lean("v1CertFirstError_run", "certified_knowledgeSound_trace_firstFail"))
    long_calls = cert_calls(LONG_BOUND, per_certificate, decider)
    assert long_calls == 12_098_965_919_552 and 2**43 < long_calls < 2**44
    long_error = cert_first_error(LONG_BOUND, 2**64 + long_calls, per_certificate)
    assert Fraction(1, 2**55) < long_error < Fraction(1, 2**55) + Fraction(1, 2**74)
    steps_part = 2 * Fraction(2**64 + long_calls + LONG_BOUND * per_certificate + per_certificate,
                              2**120)
    print(f"  at the bound 2^30: final verifier at most {long_calls:,} calls, between 2^43 and "
          f"2^44; long-run error 2^{log2_fraction(long_error):.6f}, below 2^-55 + 2^-74"
          + lean("v1CertFirstError_headline", "V1CertifiedRunFirstFail"))
    print(f"    of which the two step errors 2^{log2_fraction(steps_part):.6f} and the four trees' "
          f"escapes 2^{log2_fraction(long_error - steps_part):.1f}" + lean("v1CertFirstError"))
    print(f"    as work over advantage at 2^64 adversary queries: N * "
          f"2^{log2_fraction(long_error) - 64:.4f}, against N * 2^-120 for one certificate")
    largest_calls = cert_calls(LARGEST_BOUND, per_certificate, decider)
    assert largest_calls == 6_343_320_075_194_390_336 and 2**62 < largest_calls < 2**63
    largest = cert_first_error(LARGEST_BOUND, 2**64 + largest_calls, per_certificate)
    above = cert_first_error(2 * LARGEST_BOUND, 2**64 + cert_calls(2 * LARGEST_BOUND,
                                                                  per_certificate, decider),
                             per_certificate)
    assert Fraction(1, 2**55) < largest < Fraction(1, 2**54) < above
    print(f"  the error does not add over the certificates; their number enters through the "
          f"query count: at 2^49 certificates a kind the final verifier makes "
          f"{largest_calls:,} calls, between 2^62 and 2^63, and the error is "
          f"2^{log2_fraction(largest):.3f}, below 2^-54; at 2^50 it is "
          f"2^{log2_fraction(above):.3f}, above 2^-54"
          + lean("v1CertFirstError_long", "v1CertFirstError_headline"))
    union = cert_error(CHAIN_BOUND, 2**64 + final_calls, per_certificate)
    assert Fraction(1, 2**42) < union < Fraction(1, 2**41)
    assert all(cert_first_error(b, n, per_certificate) <= cert_error(b, n, per_certificate)
               for b in (2, 3, CHAIN_BOUND, LONG_BOUND) for n in (per_certificate, 2**64))
    assert all(cert_error(b, n, per_certificate) < cert_first_error(b, n, per_certificate)
               for b in (0, 1) for n in (0, per_certificate, 2**64))
    charged = 2 * CHAIN_BOUND
    print(f"  for comparison, the sum of the step error over the {charged:,} certificates of both "
          f"chains, a factor of 2^{math.log2(charged):.2f} and N * "
          f"2^-{120 - math.log2(charged):.2f} as work over advantage, "
          f"would give 2^{log2_fraction(union):.3f} at that bound, between 2^-42 and 2^-41"
          + lean("v1CertError_run") + "; the proved bound is at most that sum from two "
          "certificates a chain on" + lean("v1CertFirstError_le_certError")
          + " and above it at a bound of zero or one" + lean("v1CertError_lt_certFirstError"))
    v1_proof = int(V1["sizes"]["proof_bytes"])
    assert v1_proof == 5_952
    openings = proof_bytes(t, CODE_LOG2)
    assert openings == 326_304
    messages = proof_messages(CODE_LOG2)
    print(f"  openings of one certificate: {openings:,} bytes, {openings / INTERVAL / 1e3:.2f} kB "
          f"a step, {openings / INTERVAL / v1_proof:.2f} of v1's step proof of {v1_proof:,} bytes")
    print(f"  messages outside the openings: {messages} elements of F_q^4 a certificate, "
          f"{messages * EXTENSION_BYTES / 1e3:.1f} kB")
    log_bytes = (light_certs + refresh_certs) * (openings + messages * EXTENSION_BYTES)
    public_bytes = run * PUBLIC_INPUT_ELEMENTS * 8
    print(f"  a run of {run:,} steps: {log_bytes / 1e9:.2f} GB of certificates and "
          f"{public_bytes / 1e6:.0f} MB of public inputs")
    print(f"  the decider's witness for each chain: a message of 2^{COLUMN_EXPONENT} elements of "
          f"F_q^4, {2**COLUMN_EXPONENT * EXTENSION_BYTES / 2**20:.0f} MiB, and its word of "
          f"2^{CODE_LOG2}, {2**CODE_LOG2 * EXTENSION_BYTES / 2**20:.0f} MiB")

    print("\nR. ESTIMATES made before the Lean instance, no Lean theorem: verify the accumulation "
          "in the refresh circuit")
    rows = [("unique decoding, rate 1/16", 120, UNIQUE, 4),
            ("unique decoding, rate 1/16", 100, UNIQUE, 4),
            ("unique decoding, rate 1/4", 120, (1 - 1 / 4) / 2, 2),
            ("Johnson radius less 1/64, rate 1/16", 120, JOHNSON, 4)]
    totals = {}
    for name, bits, delta, rate_log2 in rows:
        t_row = queries(bits, delta)
        code = 24
        for _ in range(4):
            calls = verifier_calls(t_row, code)
            total = REFRESH + calls * PER_CALL + ARITHMETIC_GUESS
            code = columns_log2(total) + rate_log2
        assert calls == verifier_calls(t_row, code)
        totals[name, bits] = total
        fits = "fits 2^19 elements" if total <= column_room else "needs 2^20 elements"
        low_columns, high_columns = arithmetic_range(t_row, code)
        low = REFRESH + calls * PER_CALL + low_columns
        high = REFRESH + calls * PER_CALL + high_columns
        print(f"  {name}, {bits} bits: t = {t_row}, code 2^{code}, {calls_per_query(code)} calls a "
              f"query, {transcript_calls(t_row, code)} transcript calls, {calls:,} calls, "
              f"{calls * PER_CALL:,} columns, circuit about {total:,} columns, "
              f"exponent {columns_log2(total)}, {fits}")
        print(f"    arithmetic {low_columns:,} to {high_columns:,} columns at constant 1 against "
              f"the guess of {ARITHMETIC_GUESS:,}; circuit {low:,} to {high:,}")
    print("  no row adds bits for the run: L's proved long-run bound does not add over the "
          "certificates" + lean("certified_knowledgeSound_trace_firstFail")
          + ", so the earlier row at 135 bits and t = 148 is dropped; no theorem states this of R")
    assert queries(120, JOHNSON) == 63
    assert queries(100, UNIQUE) == 110 and queries(120, (1 - 1 / 4) / 2) == 177
    proved = totals["unique decoding, rate 1/16", 120]
    johnson = totals["Johnson radius less 1/64, rate 1/16", 120]
    ceiling = column_room - REFRESH - verifier_calls(63, 24) * PER_CALL
    low_columns, _ = arithmetic_range(63, 24)
    print(f"  the Johnson row is {johnson - column_room:,} columns over the limit of {column_room:,}; "
          f"it fits only while the arithmetic stays under {ceiling:,} columns, against the low "
          f"count of {low_columns:,} at constant 1 and the guess of {ARITHMETIC_GUESS:,}")
    assert column_room < johnson and low_columns < ceiling < ARITHMETIC_GUESS
    assert columns_log2(proved) == 21 and columns_log2(johnson) == 20
    print(f"  at 2^26 equations instead of 2^25, first row: "
          f"{verifier_calls(QUERIES, 25, 26):,} calls, rounds of degree {first_degree(25, 26)}")

    r_instance(column_room)

    print("\nCommitted codewords and accumulated witnesses")
    slots = [("L, either kind, the Lean instance", 2**COLUMN_EXPONENT),
             ("ESTIMATE: R at the Johnson row", johnson),
             ("ESTIMATE: R at unique decoding, 120 bits", proved)]
    sizes = {}
    for name, columns in slots:
        code = columns_log2(columns) + RATE_LOG2
        sizes[name] = code
        print(f"  {name}: 2^{columns_log2(columns)} columns, {INTERVAL} codewords of 2^{code}, "
              f"{INTERVAL * 2**code * 8 / 2**30:.2f} GiB; accumulated message over F_q^4 "
              f"{2**columns_log2(columns) * EXTENSION_BYTES / 2**20:.0f} MiB")
    assert list(sizes.values()) == [23, 24, 25]

    print("\nField size (2025/753, equation (12), unique decoding): |F| >= 2^lambda * l * n / 2")
    assert 2**math.ceil(math.log2(INTERVAL + 1)) == PADDED_INSTANCES
    for name, field_bits in [("F_q^2", 128), ("F_q^4", 256)]:
        print(f"  {name}: lambda <= {field_bits - math.log2(PADDED_INSTANCES * n / 2):.0f} with "
              f"{INTERVAL + 1} instances padded to {PADDED_INSTANCES} and n = 2^{CODE_LOG2}")

    print("\nModule-SIS at the refresh node's norm, rank 17, for R's doubled key (msis_cost.sis_l2)")
    model_bits = {}
    for key_log2 in (19, 20):
        r = sis_l2(*v1_instance(17, REFRESH_NODE_NORM, 2**key_log2))
        assert r["applies"]
        model_bits[key_log2] = {model: float(b) for model, b in r["bits"].items()}
        print(f"  key 2^{key_log2}: " + ", ".join(f"{m} {b:.2f}" for m, b in model_bits[key_log2].items()))
    lost = {m: model_bits[19][m] - model_bits[20][m] for m in model_bits[19]}
    print("  lost by doubling the key: " + ", ".join(f"{m} {b:.2f}" for m, b in lost.items()))
    assert all(5.0 < b < 5.6 for b in lost.values()) and min(model_bits[20].values()) > 130

    print("\nProver, ESTIMATE: single thread, scaled from the micro-benchmark, not measured on an "
          "implementation")
    fresh_tree = root_calls(height, INTERVAL)
    hashing = (fresh_tree + decider) * PERMUTATION_SECONDS
    encoding = INTERVAL * 6 * ntt_seconds(CODE_LOG2 + 1)
    print(f"  one certificate of L: the tree of the fresh words {fresh_tree:,} calls and the tree "
          f"of the new accumulator {decider:,}, as SpongeTree.rootCalls counts them; hashing "
          f"{hashing:,.0f} s, encoding {encoding:,.0f} s at six transforms of 2^{CODE_LOG2 + 1} a "
          f"codeword, together {hashing + encoding:,.0f} s")
    fresh_skipped = root_calls_skipping_padding(n, INTERVAL)
    hashing_skipped = (fresh_skipped + skipped) * PERMUTATION_SECONDS
    print(f"  with the all-zero subtrees skipped: {fresh_skipped:,} and {skipped:,} calls, hashing "
          f"{hashing_skipped:,.0f} s, together {hashing_skipped + encoding:,.0f} s")
    print(f"  a step, one certificate in {INTERVAL} steps of its kind: "
          f"{(hashing + encoding) / INTERVAL:.1f} s, or {(hashing_skipped + encoding) / INTERVAL:.1f} s "
          f"with the skip")
    print(f"  final verifier of L at the bound {CHAIN_BOUND:,}: "
          f"{final_calls * PERMUTATION_SECONDS:,.0f} s of hashing; on the honest log of "
          f"{run:,} steps: {honest_calls * PERMUTATION_SECONDS:,.0f} s")
    long_seconds = long_calls * PERMUTATION_SECONDS
    print(f"  final verifier of L at the bound 2^30: {long_seconds:,.0f} s of hashing, "
          f"{long_seconds / 86_400:,.0f} days; the honest prover of a run of {long_run:,} steps "
          f"at {(hashing + encoding) / INTERVAL:.1f} s a step: "
          f"{long_run * (hashing + encoding) / INTERVAL / (365.25 * 86_400):,.0f} years")


if __name__ == "__main__":
    main()
    direct_close_output()
