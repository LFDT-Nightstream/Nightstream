import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.CompleteCount
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Works
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Terminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Levels
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Range
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Root
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30
import NightstreamFPrime.Spec.Compression.Akita.Replay.CompletePlaced
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Placed
import NightstreamFPrime.Claims.AkitaComplete30

/-! Axiom audits for the byte-level completeness of the byte verifier of `key30.aks`: the counter
of the replay and the messages that it reads from the bytes of honest data
(`Replay/CompleteCount.lean`), and theorem B "←" at the works (`Replay/Complete30Works.lean`), at the terminal
(`Replay/Complete30Terminal.lean`), at the levels 1 to 6 (`Replay/Complete30Levels.lean`), at
the range checks and `stage3.end` (`Replay/Complete30Range.lean`) and at the root fold
(`Replay/Complete30Root.lean`), and its assembly with the acceptance of the bytes of placed data
by `verifyOpen` (`Replay/Complete30.lean`), the placed data of the decoded messages
(`Replay/CompletePlaced.lean`) and the hypotheses of this acceptance for each accepted proof
(`Replay/Complete30Placed.lean`), and their claims in `Claims.AkitaComplete30`. -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reads_take_zipIdx
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_next
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.reads_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.reads_fun
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.readers_at
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.place_data
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.honest_read
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_honest
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Pools
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pools_of_accept
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.index30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.mem30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_length
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.works30_of_stepOk
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stepOk30_of_accepts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.works30_of_accepts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Payload30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.payload30_guard
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Digests30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Last30.digests
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.digests30_of_accept
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.drawn30_before
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.last30_of_passed
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.terminal30_of_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Tier.runs_of_shows
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.levels30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openingShape30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.opening30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level1
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level2
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level3
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level4
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level5
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level6
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.level30_ok₁₂
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stepOk_of_model
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.level30_ok₃₆
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.levelCap30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.levelCap30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rangeFrees30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rangeFrees30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.checks30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.checks30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.range30_facts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.checks30_lists
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.range30_ok
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_draws6
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.early30_ok
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offloadRun_foldRun
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offloadRunIn_foldRunIn
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offload_ok_of_runs
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level0
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.level30_ok₀
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.checks30_of_accepts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_accept_of_tower30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_iff_tower30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_accept_of_tower30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.nonceOk
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.NoncesOk
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.lebLength_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.messageOf_of_fits
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.place_of_fitsFrom
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.readers_index
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.step_nonceOk
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.noncesOk_of_replay
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.placed_of_decode
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.placed_of_replay
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.PlacedAccepts30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_placed30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_accept_iff_placed30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.placedAccepts30_iff
#audit_axioms NightstreamFPrime.Claims.AkitaComplete30.key30_verify_complete_bytes
#audit_axioms NightstreamFPrime.Claims.AkitaComplete30.key30_verify_iff_placed
