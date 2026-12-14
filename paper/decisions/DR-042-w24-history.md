# DR-042. Verify a registered history with one W24 proof per packet

This Lean experiment extends [DR-034](DR-034-direct-fresh-compression.md).
[AkitaHistory.small_history_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaHistory.lean)
covers **one to eight packets** for the measured Small profile. The generic
`history_ten` permits up to 64, subject to a registration for that length.
There is no Rust bundle parser or new wire kind.

## Statement

A [registration](../../formal/akita296/W24HistoryRows.lean) fixes three circuits
for the coordinator, UTXO and interleaving runs. For each circuit it supplies
a checked claim for n packets, n + 1 state digests and each packet's inputs.
The endpoints must match the claim. The verifier fixes the registry, schedule
and session function before sampling the prover tape and both oracle tables.

The [Small registration](../../formal/akita296/W24HistorySmall.lean) takes
its circuit geometry from a one-step fixture. It checks new claims for
the requested length. [Wire.segments](../../formal/akita296/W24HistoryProfile.lean)
shows that each claim consumes exactly n segments when the plan and run
have the same block length. The segment caps are 19, 19 and 8. The
interleaving lane therefore limits the whole bundle to eight packets.
[Template.wire_iff](../../formal/akita296/W24HistoryLength.lean) constructs
checked headers for every allowed length and excludes all others, including
9 and 64. A checked header alone gives no accepted proof.

A [bundle](../../formal/akita296/W24HistoryBundle.lean) selects one entry
and provides n kind-17 byte strings. Packet i always uses that entry,
inputs i and the boundary pair (i, i + 1). Each proof opens one shared
table for the three compact lanes at that packet. It retains the direct
fresh assignment checks and Akita opening from DR-034. The verifier
computes the packet index itself. The prover can select the entry after
making queries.

Proof size and verification time grow with the number of packets.
There is no recursive fold between packets. The theorem does not cover
a single kind-15 proof of the same history.

## What recovery means

[History.Opened](../../formal/akita296/W24HistoryRecovery.lean) ties each
returned root opening to the original bytes, packet identifier and commitment.
The decoded table must satisfy the registered rows. The [whole-run
check](../../formal/akita296/W24HistoryMemory.lean) decodes three lists
of witnesses from those tables. Each list must give a valid run from the
registered initial digest to the final digest. The first input must match
the initial state and memory words, every adjacent carry must match and
the final output must match the claim.

`Registered.attests` gives a memory attestation for n times the registered
block length of each circuit. At eight Small packets this gives 8 coordinator,
8 UTXO and 64 interleaving steps. The theorem assumes the registry represents
the intended application. Proving correspondence with a specific Starstream
capture or ledger transaction is separate.

## Reduction

1. [Producer.charged](../../formal/akita296/W24QueryLedger.lean) charges
   one prover ledger for the entire bundle. Every executed branch gets a
   combined budget of at most 1,023 calls. [History.check_counts](../../formal/akita296/W24HistoryBundle.lean)
   adds at most 568 challenge queries and two terminal digest queries per
   packet. The separate caps including verification are 5,567 and 1,039
   for eight packets, or 37,375 and 1,151 at the generic ceiling.
2. [History.recording_loss](../../formal/akita296/W24HistoryProbability.lean)
   bounds collisions and guesses for the whole trace by 2⁻²⁰⁰. The
   reduction reuses the original probability distribution and the same
   answers to repeated queries.
3. [History.classification](../../formal/akita296/W24HistoryComposition.lean)
   applies the Akita extractor to each projection of this single experiment.
   Each projection must open its own commitment. When all open but memory
   fails, the [joint reporter](../../formal/akita296/W24HistoryGlobal.lean)
   extracts evidence from the n actual outputs. Its sampler uses a common
   lookup cache. [HistoryCost.together](../../formal/akita296/W24HistoryCost.lean)
   proves the timeout bound for n extractions at the registered length.
4. [HistoryLoss.combine](../../formal/akita296/W24HistoryUnion.lean)
   adds the losses. The argument allows arbitrary correlation among packets.
   See the [primitive assumptions and costs](../../TRUST.md#registered-w24-histories).

[AkitaBytes.byte_history_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaBytes.lean)
also covers arbitrary digest queries. [History.byte_bad_iff](../../formal/akita296/W24ByteHistory.lean)
relates false acceptance to replay of the original submitted bytes with
the same digest answers. Each accepted packet contributes exactly 570
oracle calls. With eight packets the prover ledger and these calls total
at most 5,583.

[AkitaCreate.create_history_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
checks one create across the whole registered history. It reads initial
states before the first packet and final states after the last. The
[recovered openings](../../formal/akita296/W24CreateOpening.lean) supply
the same run witnesses that carry the transaction endpoints. Under the
[history assumptions](../../TRUST.md#registered-w24-histories), the
transaction check adds no probability loss.

[History.acceptance_pos](../../formal/akita296/W24HistorySupport.lean)
constructs a shared challenge table from matching accepted readings and
consistent digest replies. It does not construct those readings.
[History.check_sha_iff](../../formal/akita296/W24HistoryDigest.lean)
identifies the verification predicate with the SHA3 terminal checks for
the supplied challenge table. The probability theorem uses ideal oracles.
