# DR-038. Verify a registered history with 64 W24 proofs

This Lean experiment extends [DR-034](DR-034-direct-fresh-compression.md).
The public target is [AkitaHistory.history_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaHistory.lean).
It has no Rust bundle parser or new wire kind.

## Statement

A [registration](../../formal/akita296/W24HistoryRows.lean) fixes a
coordinator, UTXO and interleaving circuit that fit the Small layout.
For each circuit it provides one checked 64-step claim, 65 state digests
and the inputs of every step. The first and last digests must match the
claim. The verifier fixes the registration map, schedule and session
function before sampling the prover tape and the two oracle tables.

A [bundle](../../formal/akita296/W24HistoryBundle.lean) selects one entry
and provides 64 kind-17 byte strings. Step i always uses that entry,
inputs i and the boundary pair (i, i + 1). Each proof opens one shared
table for the three compact lanes at that step. It retains the direct
fresh assignment checks and Akita opening from DR-034. The verifier
computes the step index itself. The prover can select the entry after
making queries.

This design trades proof size and verification time for a direct
extraction argument. Both grow with the number of steps. There is no
recursive fold between packets. The theorem does not cover a single
kind-15 proof of the same history.

## What recovery means

[History.Opened](../../formal/akita296/W24HistoryRecovery.lean) ties each
returned root opening to the original bytes, step identifier and commitment.
The decoded table must satisfy the registered rows. The [whole-run
check](../../formal/akita296/W24HistoryMemory.lean) decodes the three lists
of witnesses from those same tables. Each list must give a valid run from
the registered initial digest to the final digest. The first input must
match the initial state and memory words, all 63 adjacent carries must
match and the final output must match the claim.

`Registered.attests` gives the memory attestation for 64 times the
registered block length of each circuit. The theorem assumes the registry
correctly represents the intended application. Proving correspondence
with a specific Starstream capture or ledger transaction is separate.

## Reduction

1. [History.check_bound](../../formal/akita296/W24HistoryBundle.lean) and
   [Producer.charged](../../formal/akita296/W24HistoryProgram.lean) charge
   one prover ledger for the entire bundle. Each parsed step adds 568
   challenge queries and two terminal digest queries. The caps including
   verification are 37,375 and 1,151 respectively.
2. [History.recording_loss](../../formal/akita296/W24HistoryProbability.lean)
   bounds collisions and guesses for the whole trace by 2⁻²⁰⁰. The
   reduction reuses the original probability distribution and the same
   answers to repeated queries.
3. [History.classification](../../formal/akita296/W24HistoryComposition.lean)
   applies the Akita extractor to each projection of this single experiment.
   Each projection must open the commitment for its own step. When all open
   but memory fails, the [joint reporter](../../formal/akita296/W24HistoryGlobal.lean)
   extracts evidence from the 64 actual outputs. Its sampler uses a common
   lookup cache and fuel allowance.
4. [HistoryLoss.combine](../../formal/akita296/W24HistoryUnion.lean)
   adds the losses. The argument allows arbitrary correlation among steps.
   See the [primitive assumptions and costs](../../TRUST.md#64-step-w24-history).

[History.acceptance_pos](../../formal/akita296/W24HistorySupport.lean)
constructs a shared challenge table from matching accepted readings and
consistent digest replies. It does not construct those readings.
[History.check_sha_iff](../../formal/akita296/W24HistoryDigest.lean)
identifies the verification predicate with the SHA3 terminal checks for
the supplied challenge table. The probability theorem uses ideal oracles.
