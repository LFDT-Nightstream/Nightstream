# DR-036. An affine batch proof for registered v1 histories

**Research protocol, 2026-12-13.** Keep the shipped v1 formats unchanged.
This experiment asks whether one can obtain a ten-bit bound on joint
false acceptance from a single Module-SIS assumption and an ideal public
oracle. It retains the v1 augmented circuit, the registered application,
the Ajtai commitments, the existing fold verifier and the two terminal
opening relations. It gives up succinctness. It has no wire kind.

[Public statements](../../formal/ProtogaLattice/Claims/Compression/History/Affine.lean) ·
[Evidence and hypotheses](../../formal/ProtogaLattice/Claims/README.md#affine-batch-experiment) ·
[Trust boundary](../../TRUST.md#affine-batch-assumption)

## Security question

Can a producer submit a single accepted batch containing a false
application history? For any lane, false means that **no** sequence
of valid application witnesses of the submitted length takes the
submitted initial state to the submitted final state. A second theorem
asks the reader to recover such witnesses for every lane of the original
submission, along with the openings. Rejection contributes zero to false
acceptance. Recovery loss counts every budget overrun, even on rejection.
Otherwise it counts acceptance with missing openings or histories.
Neither bound divides by the probability of acceptance.

A profile fixes between one and 32 v1 blocks with their layouts,
the pinned inner seed and the payload layout below. Draw a finite
private tape, a uniform rank-17 matrix M and an independent uniform
function O. The tape selects a nonuniform circuit fixed before setup.
The circuit sees M and can query O adaptively. Its advice can depend
on the profile. All uses of M and O in producing the proof, including
preprocessing, must fit in that circuit. A separate caller may choose
the public header and file length for free given the tape, M and all of
O. The producer receives no input from that caller. On every draw the
circuit must produce the [body projection](../../formal/ProtogaLattice/Proofs/Compression/Batch/Packet.lean)
of the submitted file, even if malformed. That projection zero-fills
missing bits and ignores excess bits for cost accounting.

The [verifier](../../formal/ProtogaLattice/Proofs/Compression/Batch/File.lean)
requires the exact length and canonical encoding. It compares every
supplied count and both endpoints with the decoded paths.
Applications and layouts are fixed before setup. The application
registration and the independent sampling of M and O are part of the
experiment. No adversarial choice of those parameters is covered.

## What the verifier checks

For each lane the proof payload contains a public path with 1–64 active
steps. Adjacent steps use the same boundary record, including its
state, running instance and fresh instance. The running instance output
by the first step must equal the v1 default. Every subsequent step checks the previous
fold with the v1 verifier and the proof in the path. These checks use
the actual deterministic inner transcript.

Let W contain one fresh witness row per step, with zeroes after the
active prefix. Each row has 2¹⁹ entries in the v1 ring
F_q[X]/(X⁶⁴ + 1), where q = 2⁶⁴ − 59. The vector of equations P(H,W)
checks the inner Ajtai openings, ternary coefficients, augmented CCS
constraints, input slots, application outputs, running openings and
padding. The running witness is the prescribed linear combination of
the preceding fresh rows with coefficients from the v1 challenges.
[The lane equations](../../formal/ProtogaLattice/Proofs/Compression/Batch/Lane.lean)
have degree at most seven on every line in W when the public path H
is fixed.

1. The prover chooses nine arrays of masks Rᵢ. For each row it sends
   D = MW and Uᵢ = MRᵢ under the fresh outer matrix. It sends the
   coefficients of P(H,W + tRᵢ) for every equation. Each polynomial
   has degree at most seven and constant term zero.
2. The oracle address is the entire encoded path and polynomial
   payload together with every D and Uᵢ. O maps the address to nine
   independent scalars xᵢ in 1,…,128. There is no challenge decoding bias.
3. The response is Yᵢ = Rᵢ + xᵢW. For every row the verifier checks
   coefficient norm at most 2¹⁴ and MYᵢ = Uᵢ + xᵢD. It evaluates every
   published polynomial at 1/xᵢ and compares the result with
   P(H,Yᵢ/xᵢ). See [Check](../../formal/ProtogaLattice/Proofs/Compression/Batch/Check.lean).

The honest masks have norm at most 2¹⁴ − 128. The extraction guarantee
on the original response gives mask norm at most 2¹⁴ + 128. No
privacy claim is made. In particular the reference masks are public.

## Why the reduction works

Keep the original matrix, oracle, private tape and submission. Rerun
private copies with new values at the original address only. For
probability accounting count reruns that return the exact address and
verify. Eight distinct values in any one coordinate suffice for all
rows. The proof charges the original address even when the producer
never queried it.

The priced circuit scans all responses against the original tags
without evaluating the whole verifier. Two short responses at distinct
points determine a candidate slope. A third inconsistent response, or
inconsistent slopes under different masks for the same D, gives a
nonzero kernel vector by clearing denominators. Its norm is at most
8 × 128 × 2¹⁴ = 2²⁴. The [reporter](../../formal/ProtogaLattice/Proofs/Compression/Batch/Protocol.lean)
tests its candidates and returns one vector. This is one Module-SIS
game across the batch.

The matrix hardness game supplies only M. To simulate the oracle, a
[local circuit](../../formal/ProtogaLattice/Proofs/Compression/Batch/Memory.lean)
caches the first response at each address in scratch memory. Its gates
have independently chosen default words. [The simulation law](../../formal/ProtogaLattice/Proofs/Compression/Batch/Compile.lean)
equates the output distributions at each M. Fixing the defaults gives
a deterministic solver to which the hardness premise applies. A memory
access costs 2⁵³ in this simulation. On the producer side
[Meter](../../formal/ProtogaLattice/Proofs/Compression/Batch/Meter.lean)
counts local gates and oracle queries separately. A query adds one call
and no local gate units.

The [replay budget](../../formal/ProtogaLattice/Proofs/Compression/Batch/Allowance.lean)
depends only on the circuit's upper bounds for that tape. Write
n = local units + 2⁵³ × calls. The reduction runs 2⁴² private copies
if n ≤ 2⁷² and 2³⁸ copies if 2⁷² < n ≤ 2⁷⁶. It counts larger tapes
as failures. Both schedules fit the same solver budget. The second
schedule has a higher replay error, charged to the frequency of expensive
tapes. [The whole-file theorem](../../formal/ProtogaLattice/Proofs/Compression/Batch/WholeFile.lean)
bounds both joint false acceptance and recovery loss below 2⁻¹⁰ at
means of at most 2⁶³ local units and 1,024 calls. The
[numerical proof](../../formal/ProtogaLattice/Proofs/Compression/Batch/Separate.lean)
uses the explicit matrix assumption in the trust document.

In the absence of that report, the reader agrees with the eight
accepted evaluations. A univariate polynomial of degree at most seven
that vanishes there vanishes at zero. Thus P(H,W) = 0. The proof
uses [circuit soundness at each shared boundary](../../formal/ProtogaLattice/Proofs/Compression/Batch/Trace.lean)
and [both final relations](../../formal/ProtogaLattice/Proofs/Compression/Batch/Terminal.lean).
It never infers equality of hidden histories from equality of their
digests. There is no independent replay assumption for each predecessor.

The recovered rows also determine the witness slices used by the v1
terminal verifier. [RegisteredTables](../../formal/ProtogaLattice/Proofs/Compression/Batch/LinkedTables.lean)
establishes a common witness table with honest counts and a family of
inverse tables. For safe lookup and regular key challenges, the
[ideal opening checks](../../formal/ProtogaLattice/Proofs/Compression/Batch/IdealOpenings.lean)
hold for the resulting key, witness and inverse values. This is an
existence result. It does not price a converter or identify values in
an independently submitted Akita file.

## Encoding and size

[The public statement decoder](../../formal/ProtogaLattice/Proofs/Compression/Batch/StatementBytes.lean)
uses the existing registered format. Each lane contributes nine canonical
eight-byte words, one count and two four-word states. The public record
occupies exactly 72 bytes per lane. In the [complete file](../../formal/ProtogaLattice/Proofs/Compression/Batch/File.lean)
the proof body follows immediately. The [serializer](../../formal/ProtogaLattice/Proofs/Compression/Batch/Packet.lean)
groups consecutive bits into bytes, least significant bit first.

The [payload layout](../../formal/ProtogaLattice/Proofs/Compression/Batch/Boundaries.lean)
uses 2⁴⁹ bits. All residues are canonical little-endian 64-bit words.
[The path codec](../../formal/ProtogaLattice/Proofs/Compression/Batch/PathCodec.lean)
writes each lane's last index in a byte, followed by 65 boundary records
and 64 fold proofs. A boundary contains the state, running instance and
fresh instance in that order. Arrays use increasing indices.

All paths precede the nine sets of polynomial checks. Within each set,
order by lane, step, then fresh, link and running equations. The
[coefficient codec](../../formal/ProtogaLattice/Proofs/Compression/Batch/Coefficients.lean)
stores degrees one through seven. The constant term is zero. Unused
payload bits must be zero. The address includes this payload, the
mask tags in mask order and the witness tags. Each group of tags
uses lane order then step order. A tag contains 17 ring elements with
64 coefficient words each. The [responses](../../formal/ProtogaLattice/Proofs/Compression/Batch/ResponseBits.lean)
use mask, lane and step order with 2¹⁹ ring elements per row. Both
tags and responses must round-trip bit for bit. A noncanonical string
can be queried even though it will fail verification.

At 32 lanes the equations have 137,451,411,456 coordinates. These
are the sizes in [Packet.size](../../formal/ProtogaLattice/Proofs/Compression/Batch/File.lean),
excluding setup.

| Component | Bytes |
| --- | ---: |
| Paths | 63,407,648 |
| Polynomial coefficients | 69,275,511,373,824 |
| Payload zero padding | 1,093,169,396,192 |
| Ten tags per row | 178,257,920 |
| Nine responses per row | 4,947,802,324,992 |
| Proof body | 75,316,724,760,576 |
| Public statement | 2,304 |
| Complete file | 75,316,724,762,880 |

This is about 75 TB per full batch. No file of this size was produced.
[The reference tests](../../formal/tests/Meta/AffineBatch.lean) check
the file length and prove acceptance for 32 runs of 64 steps. No
kind-15 row fits that batch. Its ideal layout uses fallback dimensions.
The second test uses 1, 2 and 64 steps. That batch fits kind-15 row
(28, 29). Both tests use the affine verifier.

Verification and proof production touch the full trace. The Lean model
specifies the bit layout and round trips. There is no Rust implementation,
assigned v1 wire kind, privacy claim or succinct final opening here.
The registered kind-15 theorem still requires its original Akita,
transcript and history reductions. This protocol gives no transfer to
a fixed outer hash or to a matrix derived from a public seed.

## How the paper definitions shaped the experiment

- [ProtogaLattice, Definition 1](https://eprint.iacr.org/2026/1317.pdf#page=7)
  separates completeness from knowledge extraction with rewinding.
  [Theorem 2](https://eprint.iacr.org/2026/1317.pdf#page=19) concerns a
  fold. This experiment proves a finite batch result with explicit
  circuit sizes and a fixed replay limit for each budget.
- [Cyclo, Theorem 3](https://eprint.iacr.asia/2026/359.pdf#page=21)
  motivates distinguishing witness recovery from a short kernel
  report. The slope comparison and its cost are proved here.
- [HyperNova, Definition 11](https://eprint.iacr.asia/2023/573.pdf#page=23)
  motivates retaining the original statement and randomness. Its
  succinctness requirement is separate. Registration here precedes
  setup and the length can vary within the fixed maximum.
- [Nebula, Definition 4](https://eprint.iacr.asia/2024/1605.pdf#page=5)
  also binds a carried commitment. This result covers the registered
  block transition. An application still needs a proof that those
  transitions express its intended memory or ledger semantics.
