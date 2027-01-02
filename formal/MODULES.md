# Lean modules

Every Lean module of the package by folder, with the title of its module docstring.
`python3 scripts/module_index.py` generates this file, so do not edit it by hand.

`ProtogaLattice/`

* [Claims.lean](ProtogaLattice/Claims.lean): Public protocol claims
* [Foundations.lean](ProtogaLattice/Foundations.lean): Algebraic foundations
* [Implementation.lean](ProtogaLattice/Implementation.lean): Executable constructions
* [Proofs.lean](ProtogaLattice/Proofs.lean): Correctness and security proofs
* [Spec.lean](ProtogaLattice/Spec.lean): Protocol specifications and parameters

`ProtogaLattice/Claims/`

* [CCS.lean](ProtogaLattice/Claims/CCS.lean): Cyclo-style CCS linearization
* [Compiler.lean](ProtogaLattice/Claims/Compiler.lean): Compiler compatibility
* [Compression.lean](ProtogaLattice/Claims/Compression.lean): Compressed history and terminal verification
* [Cost.lean](ProtogaLattice/Claims/Cost.lean): Resource bounds
* [FPrime.lean](ProtogaLattice/Claims/FPrime.lean): The augmented step F′ on the lane cube (DR-018 and DR-030)
* [Fold.lean](ProtogaLattice/Claims/Fold.lean): PGL-Fold and the DR-001 repair
* [History.lean](ProtogaLattice/Claims/History.lean): History extraction and replay
* [IVC.lean](ProtogaLattice/Claims/IVC.lean): IVC for one step function
* [Nebula.lean](ProtogaLattice/Claims/Nebula.lean): Nebula memory checking
* [Security.lean](ProtogaLattice/Claims/Security.lean): Deployed security, reductions and open obligations
* [TwoAccumulator.lean](ProtogaLattice/Claims/TwoAccumulator.lean): Two-accumulator refresh: step, run, scheme, instance, one fold, long runs, the certificate log, variant R, step circuits and the earlier reader

`ProtogaLattice/Claims/CCS/`

* [Encoding.lean](ProtogaLattice/Claims/CCS/Encoding.lean): Encoding satisfying assignments
* [Linearization.lean](ProtogaLattice/Claims/CCS/Linearization.lean): Linearization on the field and the Boolean cube
* [MergedStep.lean](ProtogaLattice/Claims/CCS/MergedStep.lean): Acceptance and extraction for the merged step

`ProtogaLattice/Claims/Compiler/`

* [Compatibility.lean](ProtogaLattice/Claims/Compiler/Compatibility.lean): HyperNova Definitions 12 and 29 for the uniform clear-witness lane

`ProtogaLattice/Claims/Compression/`

* [History.lean](ProtogaLattice/Claims/Compression/History.lean): Compressed reference-verifier histories under admitted opening transfer
* [TerminalCubic.lean](ProtogaLattice/Claims/Compression/TerminalCubic.lean): Raw terminal cubic guarantees for the deployed kind-15 verifier

`ProtogaLattice/Claims/Cost/`

* [Bounds.lean](ProtogaLattice/Claims/Cost/Bounds.lean): HyperNova Definitions 7–8 and preprocessing the serialized v1 key

`ProtogaLattice/Claims/FPrime/`

* [Transition.lean](ProtogaLattice/Claims/FPrime/Transition.lean): Soundness and completeness of the augmented transition
* [V1.lean](ProtogaLattice/Claims/FPrime/V1.lean): The augmented step at the v1 parameters

`ProtogaLattice/Claims/Fold/`

* [Paper.lean](ProtogaLattice/Claims/Fold/Paper.lean): The Figure 2 fold and its opening extractor
* [Repaired.lean](ProtogaLattice/Claims/Fold/Repaired.lean): The DR-001 fold and its witness extractor
* [Retry.lean](ProtogaLattice/Claims/Fold/Retry.lean): Extractor retry cost and success

`ProtogaLattice/Claims/History/`

* [BaseOpening.lean](ProtogaLattice/Claims/History/BaseOpening.lean): Direct history recovery from a clear base fold
* [CheckpointLookup.lean](ProtogaLattice/Claims/History/CheckpointLookup.lean): Lookup and replay at a recorded checkpoint
* [ClearFile.lean](ProtogaLattice/Claims/History/ClearFile.lean): Kind-14 clear proof files
* [Extraction.lean](ProtogaLattice/Claims/History/Extraction.lean): History extraction on the original claim and nested finite coin tapes
* [FinalFork.lean](ProtogaLattice/Claims/History/FinalFork.lean): Extracting checked final challenge pairs from a prover run
* [FoldRows.lean](ProtogaLattice/Claims/History/FoldRows.lean): Predecessor rows, terminal readings, and the starting sum of the accepted fold
* [PhysicalFold.lean](ProtogaLattice/Claims/History/PhysicalFold.lean): Extracting both predecessors from one accepted v1 fold under a uniform permutation
* [PhysicalReplay.lean](ProtogaLattice/Claims/History/PhysicalReplay.lean): History recovery under a shared uniform permutation and the cost of recursive replay
* [Replay.lean](ProtogaLattice/Claims/History/Replay.lean): Transcript replay and checked submissions
* [TerminalRecovery.lean](ProtogaLattice/Claims/History/TerminalRecovery.lean): Terminal reports and nested extractor tapes

`ProtogaLattice/Claims/History/Extraction/`

* [CheckpointPayload.lean](ProtogaLattice/Claims/History/Extraction/CheckpointPayload.lean): Checkpoint payloads, rows and addresses
* [ChosenFile.lean](ProtogaLattice/Claims/History/Extraction/ChosenFile.lean): Replay of a chosen file
* [FinalEntry.lean](ProtogaLattice/Claims/History/Extraction/FinalEntry.lean): Final entries and commitment equations
* [FoldOpenings.lean](ProtogaLattice/Claims/History/Extraction/FoldOpenings.lean): Forks, openings and commitment breaks
* [FoldRecovery.lean](ProtogaLattice/Claims/History/Extraction/FoldRecovery.lean): Deployed fold acceptance and recovery from forked files
* [GammaFork.lean](ProtogaLattice/Claims/History/Extraction/GammaFork.lean): Gamma branches and their replay
* [GammaSubmission.lean](ProtogaLattice/Claims/History/Extraction/GammaSubmission.lean): Fixed and sampled gamma submissions
* [Kind14.lean](ProtogaLattice/Claims/History/Extraction/Kind14.lean): Kind-14 extraction and work
* [ProgrammedReplay.lean](ProtogaLattice/Claims/History/Extraction/ProgrammedReplay.lean): Programmed queries and gamma replay
* [RawReplay.lean](ProtogaLattice/Claims/History/Extraction/RawReplay.lean): Raw replay tapes and retry costs
* [RoundTree.lean](ProtogaLattice/Claims/History/Extraction/RoundTree.lean): Round prefixes, retries and readback
* [StageRetry.lean](ProtogaLattice/Claims/History/Extraction/StageRetry.lean): Stage support and adaptive retries
* [Submission.lean](ProtogaLattice/Claims/History/Extraction/Submission.lean): Extraction from submitted bytes

`ProtogaLattice/Claims/History/FinalFork/`

* [Extraction.lean](ProtogaLattice/Claims/History/FinalFork/Extraction.lean): One-fold extraction and its cost
* [FinalRows.lean](ProtogaLattice/Claims/History/FinalFork/FinalRows.lean): Final challenge rows and round trees
* [InitialSum.lean](ProtogaLattice/Claims/History/FinalFork/InitialSum.lean): Initial sums, stacking and row loss
* [Permutation.lean](ProtogaLattice/Claims/History/FinalFork/Permutation.lean): Final replies on the deployed permutation
* [Predecessor.lean](ProtogaLattice/Claims/History/FinalFork/Predecessor.lean): Predecessor recovery and evidence
* [Retry.lean](ProtogaLattice/Claims/History/FinalFork/Retry.lean): Fixed-block retries and adaptive openings
* [RoundStrategy.lean](ProtogaLattice/Claims/History/FinalFork/RoundStrategy.lean): Round strategies and adaptive roots

`ProtogaLattice/Claims/IVC/`

* [AdaptiveChoice.lean](ProtogaLattice/Claims/IVC/AdaptiveChoice.lean): Adaptive choice after setup
* [Completeness.lean](ProtogaLattice/Claims/IVC/Completeness.lean): Completeness and nonvacuity at v1
* [KnowledgeSoundness.lean](ProtogaLattice/Claims/IVC/KnowledgeSoundness.lean): Reverse extraction for the single-function IVC
* [RecursiveUpdate.lean](ProtogaLattice/Claims/IVC/RecursiveUpdate.lean): Running time of the recursive update in HyperNova Appendix H.3
* [V1KnowledgeSoundness.lean](ProtogaLattice/Claims/IVC/V1KnowledgeSoundness.lean): Reverse extraction at the v1 parameters

`ProtogaLattice/Claims/Nebula/`

* [EventBinding.lean](ProtogaLattice/Claims/Nebula/EventBinding.lean): Binding memory accesses to catalog events

`ProtogaLattice/Claims/Security/`

* [Deployed.lean](ProtogaLattice/Claims/Security/Deployed.lean): Executable lane verifier, interactive fold and compressed final proof
* [KeyOracle.lean](ProtogaLattice/Claims/Security/KeyOracle.lean): Public-seed DR-011 games in VCVio
* [Open.lean](ProtogaLattice/Claims/Security/Open.lean): Open security, compiler and cost propositions
* [Primitives.lean](ProtogaLattice/Claims/Security/Primitives.lean): DR-018 A2 and A3 at the primitive boundary
* [Reductions.lean](ProtogaLattice/Claims/Security/Reductions.lean): Witness-only extraction bounds

`ProtogaLattice/Claims/Security/Deployed/`

* [CompressedHistory.lean](ProtogaLattice/Claims/Security/Deployed/CompressedHistory.lean): Compressed verification and history extraction
* [Verifier.lean](ProtogaLattice/Claims/Security/Deployed/Verifier.lean): Deployed verifier and fold bindings

`ProtogaLattice/Claims/Security/Deployed/Akita/`

* [Child.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Child.lean): Child openings and their reduction
* [Extension.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Extension.lean): Extension handoff and reduction
* [Folding.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Folding.lean): Opening and folding the fixed file
* [Setup.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Setup.lean): Registered setup and matrix binding

`ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/`

* [Nonce.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Nonce.lean): Receipt counts and nonce selection
* [Opening.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Opening.lean): Terminal suffixes, opening and extraction
* [Recovery.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Recovery.lean): File search, recovery and binding evidence

`ProtogaLattice/Claims/Security/Open/`

* [Compiler.lean](ProtogaLattice/Claims/Security/Open/Compiler.lean): Cost propositions for the single-function compiler
* [Cost.lean](ProtogaLattice/Claims/Security/Open/Cost.lean): Cost propositions for the single-function v1 lane and for the extractors of variants L and R
* [Security.lean](ProtogaLattice/Claims/Security/Open/Security.lean): Open computational security obligations for the v1 fold

`ProtogaLattice/Claims/Security/Reductions/`

* [AdaptiveFold.lean](ProtogaLattice/Claims/Security/Reductions/AdaptiveFold.lean): From stage extraction to adaptive folding
* [ChainMachines.lean](ProtogaLattice/Claims/Security/Reductions/ChainMachines.lean): Recursive closure and physical chain machines
* [ClearHistory.lean](ProtogaLattice/Claims/Security/Reductions/ClearHistory.lean): Clear history and fixed-setup evidence
* [CompressedTransfer.lean](ProtogaLattice/Claims/Security/Reductions/CompressedTransfer.lean): Transfer to compressed verification
* [Evidence.lean](ProtogaLattice/Claims/Security/Reductions/Evidence.lean): Adaptive extraction and its evidence
* [InteractiveFold.lean](ProtogaLattice/Claims/Security/Reductions/InteractiveFold.lean): Rewinding and interactive fold extraction
* [KeyedHistory.lean](ProtogaLattice/Claims/Security/Reductions/KeyedHistory.lean): Keyed extraction and history budgets
* [Kind15.lean](ProtogaLattice/Claims/Security/Reductions/Kind15.lean): Kind-15 file budgets and history loss
* [QueryTransfer.lean](ProtogaLattice/Claims/Security/Reductions/QueryTransfer.lean): Sampling and query transfer
* [RecursiveUpdate.lean](ProtogaLattice/Claims/Security/Reductions/RecursiveUpdate.lean): Recursive record updates and closure

`ProtogaLattice/Claims/TwoAccumulator/`

* [AccumulationStep.lean](ProtogaLattice/Claims/TwoAccumulator/AccumulationStep.lean): Hash accumulation step: knowledge soundness as a game and compiled over one permutation
* [Certificate.lean](ProtogaLattice/Claims/TwoAccumulator/Certificate.lean): Two-slot IVC with a hash certificate log, variant L: long runs, the final check's calls and completeness
* [Chain.lean](ProtogaLattice/Claims/TwoAccumulator/Chain.lean): The two-slot run on the lane cube: extraction over light and refresh folds, and the honest tree
* [Classes.lean](ProtogaLattice/Claims/TwoAccumulator/Classes.lean): Machine classes at which the class hypotheses of the two-slot knowledge claims hold
* [CompressionRuns.lean](ProtogaLattice/Claims/TwoAccumulator/CompressionRuns.lean): Two-slot IVC, variant R: the compression games as runs, with the oracle sampled
* [Coverage.lean](ProtogaLattice/Claims/TwoAccumulator/Coverage.lean): Trace coverage: its two limits and the reverse walk's loss under it
* [DirectClose.lean](ProtogaLattice/Claims/TwoAccumulator/DirectClose.lean): Two-slot IVC, variant R: the direct close, a final proof with no tail certificate and no lattice witness
* [DirectCloseAccHonest.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseAccHonest.lean): Two-slot IVC, variant R: the honest prover of the direct close past the first refresh
* [DirectCloseAccSetup.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseAccSetup.lean): Two-slot IVC, variant R: the constructed setup of the direct close past the first refresh
* [DirectCloseCoin.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCoin.lean): Two-slot IVC, variant R: the compact game of the direct close with drawn positions
* [DirectCloseCoinEvery.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCoinEvery.lean): Two-slot IVC, variant R: the game of the direct close with drawn positions, for every prover
* [DirectCloseCompact.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCompact.lean): Two-slot IVC, variant R: the compact compression game of the direct close
* [DirectCloseCompression.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCompression.lean): Two-slot IVC, variant R: the compression game of the direct close
* [DirectCloseSetup.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseSetup.lean): Two-slot IVC, variant R: the constructed setup of the direct close with drawn positions
* [FoldKnowledge.lean](ProtogaLattice/Claims/TwoAccumulator/FoldKnowledge.lean): One fold of the two-slot IVC: extraction from trees and the open step to `Assumption1`
* [Instance.lean](ProtogaLattice/Claims/TwoAccumulator/Instance.lean): The two-slot IVC over the lane steps: state hash, knowledge soundness and completeness
* [LongRun.lean](ProtogaLattice/Claims/TwoAccumulator/LongRun.lean): Long runs of the two-slot IVC from the additive knowledge assumption on one fold
* [OpenLimits.lean](ProtogaLattice/Claims/TwoAccumulator/OpenLimits.lean): The open propositions of variant R and of the fixed sponges: where each holds trivially and what refutes it
* [Parameters.lean](ProtogaLattice/Claims/TwoAccumulator/Parameters.lean): Norm bounds of the two-slot schedule at `T = 128` and cap `64`
* [Reader.lean](ProtogaLattice/Claims/TwoAccumulator/Reader.lean): Two-slot reader: inversion, acceptance, round trip and the light lane step
* [Refresh.lean](ProtogaLattice/Claims/TwoAccumulator/Refresh.lean): The refresh step on the lane cube: counting, completeness and extraction from a tree
* [RefreshVerifier.lean](ProtogaLattice/Claims/TwoAccumulator/RefreshVerifier.lean): The executable refresh verifier: its specification, the honest step and proofs of the other kind
* [ReverseWalk.lean](ProtogaLattice/Claims/TwoAccumulator/ReverseWalk.lean): Reverse walk: read cost, loss, stage comparison and predecessor openings
* [Schedule.lean](ProtogaLattice/Claims/TwoAccumulator/Schedule.lean): Two-slot schedule: depth bounds and the refresh of the refresh slot
* [Scheme.lean](ProtogaLattice/Claims/TwoAccumulator/Scheme.lean): The two-slot IVC scheme: what its fold verifier accepts and the schedule it enforces
* [SlotCompression.lean](ProtogaLattice/Claims/TwoAccumulator/SlotCompression.lean): Two-slot IVC, variant R: the compression argument in place of the two lattice slot witnesses
* [StepCircuit.lean](ProtogaLattice/Claims/TwoAccumulator/StepCircuit.lean): The two step circuits of the two-slot IVC at v1: soundness, completeness and sizes
* [VariantR.lean](ProtogaLattice/Claims/TwoAccumulator/VariantR.lean): Two-slot IVC with a certificate at each refresh, variant R: the ideal scheme's knowledge soundness, and what is proved of the deployed scheme
* [Work.lean](ProtogaLattice/Claims/TwoAccumulator/Work.lean): Two-slot reader and recorder: linear work bounds

`ProtogaLattice/Foundations/Commitments/`

* [Ajtai.lean](ProtogaLattice/Foundations/Commitments/Ajtai.lean): Ajtai commitments, binding and relaxed binding
* [ConstantColumnSIS.lean](ProtogaLattice/Foundations/Commitments/ConstantColumnSIS.lean): Embedding scalar SIS solutions as constant module columns
* [Defs.lean](ProtogaLattice/Foundations/Commitments/Defs.lean): The relations of Definitions 4, 5 and 6
* [Homog.lean](ProtogaLattice/Foundations/Commitments/Homog.lean): The homogenized accumulator relation of DR-001

`ProtogaLattice/Foundations/Field/Fq2/`

* [Basic.lean](ProtogaLattice/Foundations/Field/Fq2/Basic.lean): The executable field `F_{q^2} = ℤ_q[u]/(u^2 − r)`
* [Field.lean](ProtogaLattice/Foundations/Field/Fq2/Field.lean): The executable field computes `F_{q^2}`
* [Wide.lean](ProtogaLattice/Foundations/Field/Fq2/Wide.lean): Wide reduction and carries for extension-field products

`ProtogaLattice/Foundations/Field/Fq4/`

* [Basic.lean](ProtogaLattice/Foundations/Field/Fq4/Basic.lean): The executable field `F_{q^4} = F_{q^2}[v]/(v^2 − u)`
* [Field.lean](ProtogaLattice/Foundations/Field/Fq4/Field.lean): The executable field computes `F_{q^4}`
* [Tower.lean](ProtogaLattice/Foundations/Field/Fq4/Tower.lean): `F_{q^4}` as a quadratic extension of `F_{q^2}`

`ProtogaLattice/Foundations/Norms/`

* [BasisDigits.lean](ProtogaLattice/Foundations/Norms/BasisDigits.lean): Signed and balanced digits in a ring with a coefficient basis
* [BasisNorm.lean](ProtogaLattice/Foundations/Norms/BasisNorm.lean): The centred norms of a `ℤ_q`-algebra with a coefficient basis: a `NormModel`
* [Norm.lean](ProtogaLattice/Foundations/Norms/Norm.lean): The norm model of Sections 2.1, 2.4 and 2.7

`ProtogaLattice/Foundations/Polynomials/`

* [Division.lean](ProtogaLattice/Foundations/Polynomials/Division.lean): Division by the generators `Z_rs` with a degree bound
* [Homog.lean](ProtogaLattice/Foundations/Polynomials/Homog.lean): Homogenization and affine substitution
* [Ideal.lean](ProtogaLattice/Foundations/Polynomials/Ideal.lean): The vanishing ideal of Definition 9
* [Interpolation.lean](ProtogaLattice/Foundations/Polynomials/Interpolation.lean): Theorem 1: polynomial maps are linear modulo the vanishing ideal
* [Lemma4.lean](ProtogaLattice/Foundations/Polynomials/Lemma4.lean): Lemma 4: the recursive accumulator and its closed form
* [NormalForm.lean](ProtogaLattice/Foundations/Polynomials/NormalForm.lean): Normal forms modulo the vanishing ideal (Proposition 1 without Gröbner theory)
* [Slice.lean](ProtogaLattice/Foundations/Polynomials/Slice.lean): The slice `Y_0 = 1`: decomposition of polynomials that vanish at `(1, …, 1)`
* [SliceBasis.lean](ProtogaLattice/Foundations/Polynomials/SliceBasis.lean): A basis of the polynomials that vanish at `(1, …, 1)`

`ProtogaLattice/Foundations/Polynomials/Computation/`

* [MPoly.lean](ProtogaLattice/Foundations/Polynomials/Computation/MPoly.lean): Multivariate polynomials in few variables
* [Tabulate.lean](ProtogaLattice/Foundations/Polynomials/Computation/Tabulate.lean): Sharing a vector's values in compiled code
* [UPoly.lean](ProtogaLattice/Foundations/Polynomials/Computation/UPoly.lean): Dense univariate polynomials as coefficient lists

`ProtogaLattice/Foundations/Ring/Nega/`

* [Challenges.lean](ProtogaLattice/Foundations/Ring/Nega/Challenges.lean): The challenge set `[−a, a]^N` in `ℤ_q[X]/(X^N + 1)`
* [Norm.lean](ProtogaLattice/Foundations/Ring/Nega/Norm.lean): The centred norms of `ℤ_q[X]/(X^N + 1)`, and its expansion factor
* [Ring.lean](ProtogaLattice/Foundations/Ring/Nega/Ring.lean): The ring `K[X]/(X^N + 1)` in coefficients
* [Twist.lean](ProtogaLattice/Foundations/Ring/Nega/Twist.lean): The constant-term identity in `E[X]/(X^N + 1)`
* [Units.lean](ProtogaLattice/Foundations/Ring/Nega/Units.lean): Short elements of `ℤ_q[X]/(X^N + 1)` are units when `X^N + 1` has two factors

`ProtogaLattice/Foundations/Ring/Rq/`

* [Ajtai.lean](ProtogaLattice/Foundations/Ring/Rq/Ajtai.lean): Ajtai commitments over the executable ring
* [Basic.lean](ProtogaLattice/Foundations/Ring/Rq/Basic.lean): The executable ring `R_q = ℤ_q[X]/(X^N + 1)`
* [Batch8.lean](ProtogaLattice/Foundations/Ring/Rq/Batch8.lean): Eight-column prepared evaluation batches
* [Crt.lean](ProtogaLattice/Foundations/Ring/Rq/Crt.lean): The ring product through the two factors of `X^64 + 1`, with Karatsuba on each half
* [Digits.lean](ProtogaLattice/Foundations/Ring/Rq/Digits.lean): Signed and balanced digits of the executable ring
* [Evaluations.lean](ProtogaLattice/Foundations/Ring/Rq/Evaluations.lean): Prepared evaluations for the masked Ajtai dot product
* [Native.lean](ProtogaLattice/Foundations/Ring/Rq/Native.lean): Arithmetic modulo `2^64 − 59` on 64-bit words
* [Norm.lean](ProtogaLattice/Foundations/Ring/Rq/Norm.lean): Norms and challenges of the executable ring
* [Orbit63.lean](ProtogaLattice/Foundations/Ring/Rq/Orbit63.lean): Scaled dyadic evaluation orbits for prepared commitments
* [Ring.lean](ProtogaLattice/Foundations/Ring/Rq/Ring.lean): The executable ring computes `R_q`
* [Setup.lean](ProtogaLattice/Foundations/Ring/Rq/Setup.lean): The setup: the commitment key from a seed, and the public-parameter digest
* [SharedKey.lean](ProtogaLattice/Foundations/Ring/Rq/SharedKey.lean): Seed-derived commitment key reads from shared storage

`ProtogaLattice/Foundations/Sumcheck/`

* [Count.lean](ProtogaLattice/Foundations/Sumcheck/Count.lean): The sumcheck on a fixed claim, counted
* [Protocol.lean](ProtogaLattice/Foundations/Sumcheck/Protocol.lean): The sumcheck protocol over a commutative ring
* [Rounds.lean](ProtogaLattice/Foundations/Sumcheck/Rounds.lean): The sumcheck with a degree bound per round
* [Tree.lean](ProtogaLattice/Foundations/Sumcheck/Tree.lean): Trees of challenges for many rounds, and the sumcheck on a tree

`ProtogaLattice/Foundations/Sumcheck/Computation/`

* [SumCheck.lean](ProtogaLattice/Foundations/Sumcheck/Computation/SumCheck.lean): The sumcheck protocol, executable
* [SumCheckTab.lean](ProtogaLattice/Foundations/Sumcheck/Computation/SumCheckTab.lean): The sum-check prover on stored tables

`ProtogaLattice/Implementation/CCS/Computation/`

* [Field.lean](ProtogaLattice/Implementation/CCS/Computation/Field.lean): A CCS over `ℤ_q` and DR-010's digit encoding, executable
* [Poseidon2.lean](ProtogaLattice/Implementation/CCS/Computation/Poseidon2.lean): Poseidon2 as a CCS over `ℤ_q`
* [Prover.lean](ProtogaLattice/Implementation/CCS/Computation/Prover.lean): A CCS over `ℤ_q`, executable: its tables, the claims' values and the public term

`ProtogaLattice/Implementation/Circuits/Assembly/`

* [Assembly.lean](ProtogaLattice/Implementation/Circuits/Assembly/Assembly.lean): Rust's assembly on cells
* [Block.lean](ProtogaLattice/Implementation/Circuits/Assembly/Block.lean): An application as a block of rows
* [Canonical.lean](ProtogaLattice/Implementation/Circuits/Assembly/Canonical.lean): The canonical 64-bit decomposition of an element of `F_q`, `q = 2^64 − 59`

`ProtogaLattice/Implementation/Circuits/Gadgets/`

* [CompactAssembly.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactAssembly.lean): Soundness and completeness of the assembled compact verifier
* [CompactComplete.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactComplete.lean): Witness completeness for the compact fold circuit
* [CompactDigest.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactDigest.lean): Poseidon2 binding and circuit projection for the compact accumulator
* [CompactFPrime.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactFPrime.lean): The compact recursive fold verifier
* [CompactLayout.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactLayout.lean): Input slots and CCS geometry for the compact fold verifier
* [CompactPackage.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactPackage.lean): Sparse package assembly for the compact lane
* [CompactSampler.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactSampler.lean): Seventh-power digit checks for the compact recursive verifier
* [Ext.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Ext.lean): Arithmetic in `E = F_q[u]/(u² − r)` as a formal circuit
* [Field.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Field.lean): Field gadgets: a bit, an equality, a zero test, a nonzero test and a selection
* [Gadgets.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Gadgets.lean): One circuit per index, and scaling by a bit
* [KExpr.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KExpr.lean): Formulas over `K` as formal circuits
* [KaratsubaBasis.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaBasis.lean): Change of basis for Karatsuba witness coordinates
* [KaratsubaFill.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaFill.lean): Witness construction in Karatsuba coordinates
* [LaneBaseDot.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LaneBaseDot.lean): Inner products of extension-field and base-field coordinates
* [LanePublic.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LanePublic.lean): The public matrix evaluations on the lane cube
* [Poseidon2.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Poseidon2.lean): Poseidon2's permutation as a formal circuit over rows `a · b + s⁷ = c`
* [Range.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Range.lean): A range check over v1's prime
* [RingMul.lean](ProtogaLattice/Implementation/Circuits/Gadgets/RingMul.lean): Products in `R_q = F_q[X]/(X^N + 1)` as a formal circuit
* [Sampler.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sampler.lean): The sampler of `C`: SuperNeo's wide reduction
* [Sponge.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sponge.lean): DR-008's duplex sponge as a formal circuit
* [SpongeGen.lean](ProtogaLattice/Implementation/Circuits/Gadgets/SpongeGen.lean): The duplex sponge's gadgets against the specification's sponge on Poseidon2
* [SumCheck.lean](ProtogaLattice/Implementation/Circuits/Gadgets/SumCheck.lean): The sum-check verifier over `E` as formal circuits
* [Ternary.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Ternary.lean): A squeezed element as a position of a hash tree
* [Tower4.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Tower4.lean): Arithmetic in `K = F_{q^2}[v]/(v² − u)` as formal circuits
* [TreePath.lean](ProtogaLattice/Implementation/Circuits/Gadgets/TreePath.lean): An authentication path of a sponge tree as a formal circuit

`ProtogaLattice/Implementation/Circuits/Lane/`

* [Final.lean](ProtogaLattice/Implementation/Circuits/Lane/Final.lean): DR-030's checks over `E` on the lane cube, as a formal circuit
* [OutputColumns.lean](ProtogaLattice/Implementation/Circuits/Lane/OutputColumns.lean): The output columns holding the recursive successor accumulator
* [Package.lean](ProtogaLattice/Implementation/Circuits/Lane/Package.lean): `F'`'s package on the lane cube: its CCS and `pp` from the rows' own terms
* [Transcript.lean](ProtogaLattice/Implementation/Circuits/Lane/Transcript.lean): DR-030's step's transcript on the lane cube, as a formal circuit
* [Verifier.lean](ProtogaLattice/Implementation/Circuits/Lane/Verifier.lean): The step on the lane cube: its verifier as a formal circuit
* [Weights.lean](ProtogaLattice/Implementation/Circuits/Lane/Weights.lean): DR-030: the accumulator's multipliers on the lane cube, as formal circuits

`ProtogaLattice/Implementation/Circuits/Rows/`

* [Basic.lean](ProtogaLattice/Implementation/Circuits/Rows/Basic.lean): Circuits with proved meanings, over rows `a · b + s⁷ = c`
* [Cells.lean](ProtogaLattice/Implementation/Circuits/Rows/Cells.lean): A compiled CCS's cells from the forms' own terms
* [Columns.lean](ProtogaLattice/Implementation/Circuits/Rows/Columns.lean): Values on columns, and the link rows' public cells
* [FinalParts.lean](ProtogaLattice/Implementation/Circuits/Rows/FinalParts.lean): The final check's circuit: the parts that do not depend on the claims
* [FoldParts.lean](ProtogaLattice/Implementation/Circuits/Rows/FoldParts.lean): DR-001's fold at `d = 1` as a formal circuit
* [Rows.lean](ProtogaLattice/Implementation/Circuits/Rows/Rows.lean): The rows the gadgets write
* [TranscriptParts.lean](ProtogaLattice/Implementation/Circuits/Rows/TranscriptParts.lean): The step's transcript as a formal circuit: the parts that do not depend on the step

`ProtogaLattice/Implementation/Circuits/Stack/`

* [Final.lean](ProtogaLattice/Implementation/Circuits/Stack/Final.lean): Agreement of forms below a column, and the product in `E`
* [Transcript.lean](ProtogaLattice/Implementation/Circuits/Stack/Transcript.lean): The step's transcript pieces as formal circuits
* [Weights.lean](ProtogaLattice/Implementation/Circuits/Stack/Weights.lean): The multipliers' twist and the output's weights, as formal circuits

`ProtogaLattice/Implementation/Compression/Akita/Cubic/`

* [CompressionLinear.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/CompressionLinear.lean): Linear compression term of the quotient-lift root
* [EvaluationCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/EvaluationCubic.lean): Evaluation-trace cubic verification for the key30 middle folds
* [FifthCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/FifthCubic.lean): Linking the fifth raw fold to the terminal cubic
* [MiddleCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/MiddleCubic.lean): Middle cubics for the two coefficient-packed third-fold schedules
* [MiddlePhysicalRange.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/MiddlePhysicalRange.lean): Physical response checks in the middle folds of key30 v29
* [V29MiddleCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/V29MiddleCubic.lean): Evaluation-trace cubics in the two key30 v29 schedules

`ProtogaLattice/Implementation/Compression/Akita/Digits/`

* [Binding.lean](ProtogaLattice/Implementation/Compression/Akita/Digits/Binding.lean): Soundness of the two root digit checks with a bound witness opening
* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Digits/Range.lean): The balanced base-eight digit check in Akita Stage 1

`ProtogaLattice/Implementation/Compression/Akita/Fold/`

* [ChallengeVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/Fold/ChallengeVerifier.lean): Standard Akita verification through the root's three sparse fold challenges
* [Response.lean](ProtogaLattice/Implementation/Compression/Akita/Fold/Response.lean): Akita's root fold response, proof of work and three sparse challenge messages

`ProtogaLattice/Implementation/Compression/Akita/Frequency/`

* [Table.lean](ProtogaLattice/Implementation/Compression/Akita/Frequency/Table.lean): Finite certificates for Akita's 48-bit frequency table at dimension 64

`ProtogaLattice/Implementation/Compression/Akita/Fresh/`

* [Instances.lean](ProtogaLattice/Implementation/Compression/Akita/Fresh/Instances.lean): Module-SIS parameters of the registered key30 direct-fresh schedules

`ProtogaLattice/Implementation/Compression/Akita/Ordinary/`

* [Child.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Child.lean): First recursive child of the ordinary key30 root
* [Root.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Root.lean): Ordinary root verification through the recursive setup sumcheck
* [Setup.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Setup.lean): Registered setup query and recursive child opening

`ProtogaLattice/Implementation/Compression/Akita/Packing/`

* [BinaryWeight.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/BinaryWeight.lean): The root Stage 2 negative-binary selector
* [CoefficientPacking.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/CoefficientPacking.lean): Akita's root coefficient-packing scalar opening
* [PackedOpening.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/PackedOpening.lean): From Akita's packed root relation to the three kind-15 table evaluations
* [PackingShapes.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/PackingShapes.lean): Coefficient-packing axes on the six standard key30 rows

`ProtogaLattice/Implementation/Compression/Akita/Physical/`

* [RoundRoots.lean](ProtogaLattice/Implementation/Compression/Akita/Physical/RoundRoots.lean): Permutation output targets for false norms on the terminal trace

`ProtogaLattice/Implementation/Compression/Akita/Pool/`

* [Candidate.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Candidate.lean): Recovering the code of a signed sparse challenge
* [Count.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Count.lean): Counting the fibres of Akita's three-coefficient challenge codec

`ProtogaLattice/Implementation/Compression/Akita/Pool/Shared/`

* [Reader.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Shared/Reader.lean): The native group reader selects the first matching codes

`ProtogaLattice/Implementation/Compression/Akita/Recursive/`

* [Compression.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Compression.lean): Quotient-lift compression at the first recursive cubic endpoint
* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Cubic.lean): The first recursive child's cubic sumcheck and endpoint
* [Extension.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Extension.lean): The (30,30) evaluation-trace opening at the second recursive fold
* [Fold.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Fold.lean): Fold response and sparse draws at the registered recursive levels
* [Groups.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Groups.lean): Sparse group messages at the recursive Akita folds
* [Linear.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Linear.lean): The fixed linear table for the first child's cubic sumcheck
* [Norm.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Norm.lean): Fixed-point rejection in Akita's recursive sparse challenge pools
* [Opening.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Opening.lean): First recursive fold response after the ordinary root
* [Packing.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Packing.lean): First recursive child's coefficient-packing weight
* [Scan.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Scan.lean): Direct public matrix scan at the first recursive cubic endpoint
* [Switch.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Switch.lean): Successor payload and ring-switch draws at the recursive key30 folds

`ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/`

* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Cubic.lean): Public input and transcript of the second recursive cubic sumcheck
* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Range.lean): Checking the second recursive fold's range subproof
* [Switch.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Switch.lean): Replaying the second recursive fold through its ring switch

`ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/`

* [StageOne.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/StageOne.lean): Level-one digit-range replay at the six key30 registrations
* [StageTwo.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/StageTwo.lean): First recursive child's public cubic sumcheck input

`ProtogaLattice/Implementation/Compression/Akita/Registered/`

* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Registered/Cubic.lean): Complete kind-15 opening replay for the six registered key30 schedules
* [Weights.lean](ProtogaLattice/Implementation/Compression/Akita/Registered/Weights.lean): Registered compression and packing weights at Akita's root endpoint

`ProtogaLattice/Implementation/Compression/Akita/Relation/`

* [Images.lean](ProtogaLattice/Implementation/Compression/Akita/Relation/Images.lean): Public terminal images in the standard Akita root relation
* [Matrix.lean](ProtogaLattice/Implementation/Compression/Akita/Relation/Matrix.lean): Quotient-lift relation-matrix weight for the ordinary Akita root

`ProtogaLattice/Implementation/Compression/Akita/RingSwitch/`

* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/RingSwitch/Verifier.lean): Standard opening verifier through the root ring-switch points

`ProtogaLattice/Implementation/Compression/Akita/Root/`

* [Descriptor.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Descriptor.lean): Pinned Akita root instance descriptor for each of the six key30 opening schedules
* [Key30Instances.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Key30Instances.lean): Registered Module-SIS instances across the six Akita key30 schedules
* [KeyView.lean](ProtogaLattice/Implementation/Compression/Akita/Root/KeyView.lean): Reading the three opening points and values from an Akita root query
* [Queries.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Queries.lean): Adaptive queries for the root check word and the eight candidate words
* [ReplayedRoot.lean](ProtogaLattice/Implementation/Compression/Akita/Root/ReplayedRoot.lean): Replay through Akita's root evaluation batch for a standard kind-15 file
* [ScalarTree.lean](ProtogaLattice/Implementation/Compression/Akita/Root/ScalarTree.lean): Quadratic sumcheck messages from a causal strategy
* [Sponge.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Sponge.lean): Akita's first root evaluation-batch draw
* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Verifier.lean): Kind-15 verification through the first Akita proof message

`ProtogaLattice/Implementation/Compression/Akita/Setup/`

* [Key30Bytes.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Key30Bytes.lean): Pinned bytes of the registered v1 verification key
* [Page.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Page.lean): Akita's paged public matrix
* [PrefixTable.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/PrefixTable.lean): The public setup table opened at Akita Stage 3
* [Query.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Query.lean): Ordinary Akita Stage 3 setup-query weight
* [QueryPlan.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/QueryPlan.lean): Registered ordinary Akita Stage 3 setup layout

`ProtogaLattice/Implementation/Compression/Akita/StageOne/`

* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageOne/Rounds.lean): Root Stage 1 round messages
* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageOne/Verifier.lean): Standard opening verifier through Stage 1

`ProtogaLattice/Implementation/Compression/Akita/StageThree/`

* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageThree/Rounds.lean): Root setup-product sumcheck rounds
* [Slot.lean](ProtogaLattice/Implementation/Compression/Akita/StageThree/Slot.lean): Registered Stage 3 setup-prefix slots in the key30 verification key

`ProtogaLattice/Implementation/Compression/Akita/StageTwo/`

* [Input.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Input.lean): Public root Stage 2 sumcheck input
* [InputDraws.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/InputDraws.lean): Root compression and Stage 2 mixing challenges
* [InputVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/InputVerifier.lean): Standard verifier through the public Stage 2 input
* [Packing.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Packing.lean): Stage 2 coefficient-packing linear weight
* [PackingLayout.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/PackingLayout.lean): Registered key30 Stage 2 packing layouts
* [Replay.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Replay.lean): Parsing the root Stage 2 sumcheck and its late witness evaluation
* [ReplayVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/ReplayVerifier.lean): Standard opening verifier through the late Stage 2 witness evaluation
* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Rounds.lean): Cubic messages in Akita Stage 2
* [Validator.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Validator.lean): Checking the replayed cubic endpoint

`ProtogaLattice/Implementation/Compression/Akita/Successor/`

* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/Successor/Verifier.lean): Standard Akita verification through the first ring-switch challenge

`ProtogaLattice/Implementation/Compression/Akita/Tensor/`

* [Sources.lean](ProtogaLattice/Implementation/Compression/Akita/Tensor/Sources.lean): Agreement of terminal source blocks across tensor-reduction leaves

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/`

* [Family.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Family.lean): Terminal continuations indexed by one reference permutation and the five challenge symbols
* [Replay.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Replay.lean): Akita level-seven EOR replay and registered grinding suffix
* [Trials.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Trials.lean): Capped single-coordinate retries in the ideal terminal permutation game

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/`

* [CubicOutput.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/CubicOutput.lean): Raw level-six Stage 2 output check
* [Predecessor.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/Predecessor.lean): Level-six cubic replay and the terminal predecessor
* [Witness.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/Witness.lean): The carried T witness at the level-six ring-switch alpha input

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Nonce/`

* [Inputs.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Nonce/Inputs.lean): Cardinality of the permutation inputs allowed by the terminal work nonce

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Observation/`

* [Group.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Observation/Group.lean): Failure mass for five terminal coordinate forks from one accepted permutation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Openings/`

* [Check.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Openings/Check.lean): Akita's registered level-seven terminal response and direct checks

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Physical/`

* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Physical/Range.lean): Direct physical-L2 range check at the last recursive fold

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/`

* [AdaptivePool.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/AdaptivePool.lean): Terminal nonce grinding after adaptive queries to the ideal permutation
* [ChallengeLaw.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/ChallengeLaw.lean): Conditional law of the registered five terminal ring challenges
* [Fields.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Fields.lean): Reading work, pool and remaining bytes from one permutation trajectory
* [Orbit.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Orbit.lean): Ideal permutation completions for the 38 terminal squeeze blocks
* [Patch.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Patch.lean): Replacing terminal rate bytes while preserving every earlier permutation pair
* [Simulation.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Simulation.lean): Simulating both directions of a retargeted terminal permutation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Range/`

* [Integer.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Range/Integer.lean): Classification of the reported integer norm on the terminal radix-64 path

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/`

* [Matrix.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/Matrix.lean): Reduced relation-matrix evaluation of the raw terminal cubic
* [Sources.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/Sources.lean): The five terminal source blocks and the checked trace equation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/`

* [FixedKeccak.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/FixedKeccak.lean): A public fixed Keccak permutation and a uniformly sampled permutation
* [SuffixOracle.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/SuffixOracle.lean): Running the terminal direct-opening equations on the group drawn from the queried permutation
* [WorldMap.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/WorldMap.lean): A bijection on full permutation completions for any two admissible terminal tuples

`ProtogaLattice/Implementation/Compression/Akita/Transcript/`

* [CommitmentDigest.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/CommitmentDigest.lean): SHA3-256 of an Akita group's canonical commitment bytes
* [GrindingSchedule.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/GrindingSchedule.lean): Grinding requests for the six registered Akita key30 rows
* [SumcheckWire.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/SumcheckWire.lean): Canonical root sumcheck message and challenge replay

`ProtogaLattice/Implementation/Compression/Algebra/`

* [Key.lean](ProtogaLattice/Implementation/Compression/Algebra/Key.lean): The committed Ajtai key and the key reduction

`ProtogaLattice/Implementation/Compression/Argument/`

* [Clear.lean](ProtogaLattice/Implementation/Compression/Argument/Clear.lean): Witnesses for the registered runs in a decoded kind-15 argument
* [Codec.lean](ProtogaLattice/Implementation/Compression/Argument/Codec.lean): Canonical length-prefixed fields in the kind-15 aggregate argument
* [Final.lean](ProtogaLattice/Implementation/Compression/Argument/Final.lean): Kind-15 terminal evaluations and the joint opening
* [Fresh.lean](ProtogaLattice/Implementation/Compression/Argument/Fresh.lean): Fresh kind-15 sum-checks at their replayed challenges

`ProtogaLattice/Implementation/Compression/Files/`

* [Direct.lean](ProtogaLattice/Implementation/Compression/Files/Direct.lean): Canonical kind-17 v1 files for one-step joint lanes
* [DirectReplay.lean](ProtogaLattice/Implementation/Compression/Files/DirectReplay.lean): Poseidon2 replay of the DR-034 factored one-step sum-checks
* [ScheduledFile.lean](ProtogaLattice/Implementation/Compression/Files/ScheduledFile.lean): Kind-15 files under the registered v1 key30 schedule
* [VerifiedFile.lean](ProtogaLattice/Implementation/Compression/Files/VerifiedFile.lean): From the registered kind-15 file to its running and fresh witnesses

`ProtogaLattice/Implementation/Compression/Game/`

* [CheckpointOpening.lean](ProtogaLattice/Implementation/Compression/Game/CheckpointOpening.lean): Opening knowledge under a checkpoint coupling

`ProtogaLattice/Implementation/Compression/Piecewise/`

* [Inner.lean](ProtogaLattice/Implementation/Compression/Piecewise/Inner.lean): Concrete inner fields of the experimental piecewise envelope
* [Metadata.lean](ProtogaLattice/Implementation/Compression/Piecewise/Metadata.lean): Canonical create metadata for the piecewise envelope
* [RunWire.lean](ProtogaLattice/Implementation/Compression/Piecewise/RunWire.lean): The whole-run claim on the wire
* [Wire.lean](ProtogaLattice/Implementation/Compression/Piecewise/Wire.lean): The linked create's proof envelope

`ProtogaLattice/Implementation/Compression/Run/`

* [Prefix.lean](ProtogaLattice/Implementation/Compression/Run/Prefix.lean): Kind-15 run parts before the aggregate argument

`ProtogaLattice/Implementation/Compression/Transcript/`

* [Draws.lean](ProtogaLattice/Implementation/Compression/Transcript/Draws.lean): Reading the challenges and opening session of a kind-15 transcript
* [Ops.lean](ProtogaLattice/Implementation/Compression/Transcript/Ops.lean): The standard kind-15 compression transcript on the v1 Poseidon2 duplex
* [Replay.lean](ProtogaLattice/Implementation/Compression/Transcript/Replay.lean): Fixed Poseidon2 replay of the kind-15 verifier

`ProtogaLattice/Implementation/Compression/Verifier/`

* [Matrices.lean](ProtogaLattice/Implementation/Compression/Verifier/Matrices.lean): The CCS matrices of a relation and the matrix weights they give
* [Pass.lean](ProtogaLattice/Implementation/Compression/Verifier/Pass.lean): The verifier's one pass over the rows of each relation
* [Slice.lean](ProtogaLattice/Implementation/Compression/Verifier/Slice.lean): Slices of a committed table
* [Weights.lean](ProtogaLattice/Implementation/Compression/Verifier/Weights.lean): The values of the public tables at the point of the first sum-check

`ProtogaLattice/Implementation/Export/Circuits/`

* [BlockPackage.lean](ProtogaLattice/Implementation/Export/Circuits/BlockPackage.lean): A memory block's package files
* [CircuitVectors.lean](ProtogaLattice/Implementation/Export/Circuits/CircuitVectors.lean): `vectors/circuit/`: one vector per gadget of DR-018's circuits
* [CircuitVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/CircuitVectorsMain.lean): `pgl-circuit-vectors`
* [LanePackageVectors.lean](ProtogaLattice/Implementation/Export/Circuits/LanePackageVectors.lean): `vectors/lane_package/`: `F'` on the lane cube and its golden base step at v1
* [LanePackageVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/LanePackageVectorsMain.lean): `pgl-lane-package`
* [PackageCommon.lean](ProtogaLattice/Implementation/Export/Circuits/PackageCommon.lean): The package exporter's generic parts: the golden seed and start, words, `pp` folded and the rendering

`ProtogaLattice/Implementation/Export/Parameters/`

* [Vectors.lean](ProtogaLattice/Implementation/Export/Parameters/Vectors.lean): v1's parameters as data, for the Python checks

`ProtogaLattice/Implementation/Export/Vectors/`

* [Common.lean](ProtogaLattice/Implementation/Export/Vectors/Common.lean): What the exporters share: v1's applications, a step's inputs and the JSON rendering
* [Fill.lean](ProtogaLattice/Implementation/Export/Vectors/Fill.lean): The prover's assignment as an array
* [GoldenVectors.lean](ProtogaLattice/Implementation/Export/Vectors/GoldenVectors.lean): The Poseidon2 golden circuit and its setup
* [LaneFsVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneFsVectors.lean): Test vectors for DR-030's step on the lane cube
* [LaneFsVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneFsVectorsMain.lean): `pgl-lane-fs-vectors`
* [LaneGoldenVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneGoldenVectors.lean): The Poseidon2 golden vector on DR-030's step on the lane cube
* [LaneGoldenVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneGoldenVectorsMain.lean): `pgl-lane-golden`
* [LaneRunVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneRunVectors.lean): Test vectors for honest runs of DR-030's step on the lane cube and its final check
* [LaneRunVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneRunVectorsMain.lean): `pgl-lane-run-vectors`
* [Vectors.lean](ProtogaLattice/Implementation/Export/Vectors/Vectors.lean): Test vectors for `R_q` at v1
* [VectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/VectorsMain.lean): `pgl-vectors`
* [VectorsSpec.lean](ProtogaLattice/Implementation/Export/Vectors/VectorsSpec.lean): The vector emitter's constants are v1's

`ProtogaLattice/Implementation/FPrime/`

* [CCS.lean](ProtogaLattice/Implementation/FPrime/CCS.lean): `F'`'s CCS on the lane cube and its layout
* [Transition.lean](ProtogaLattice/Implementation/FPrime/Transition.lean): `F'` over the step on the lane cube in one slot, as a formal circuit

`ProtogaLattice/Implementation/FPrime/Stack/`

* [Transition.lean](ProtogaLattice/Implementation/FPrime/Stack/Transition.lean): `F'`'s scalings, its guard and its state forms

`ProtogaLattice/Implementation/FPrime/TwoSlot/`

* [AccVerifier.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/AccVerifier.lean): The compiled accumulation verifier as a formal circuit
* [CCS.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/CCS.lean): The two-slot step circuits' CCS reads through its link rows
* [CloseLane.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/CloseLane.lean): The closing lane of variant R, as a formal circuit
* [Layout.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Layout.lean): The two-slot step circuits as CCS data, and their layouts
* [Light.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Light.lean): The light fold verifier of the two-slot step circuit
* [RLayout.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RLayout.lean): The step circuits of variant R as CCS data, and their layouts
* [RStep.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RStep.lean): The step circuit of variant R over a fold verifier of its kind, as a formal circuit
* [RStepIdeal.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RStepIdeal.lean): The refresh kind's update of the ideal step circuit of variant R
* [RefreshCheck.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshCheck.lean): The refresh step's checks on the lane cube, as formal circuits
* [RefreshFold.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshFold.lean): The refresh step's fold of `K + 1` instances, as a formal circuit
* [RefreshGadget.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshGadget.lean): The refresh fold verifier of the two-slot step circuit
* [RefreshTranscript.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshTranscript.lean): The refresh step's transcript on the lane cube, as a formal circuit
* [RefreshVerifier.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshVerifier.lean): The refresh step on the lane cube: its verifier as a formal circuit
* [Transition.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Transition.lean): The two-slot step circuit over a fold verifier of its kind, as a formal circuit

`ProtogaLattice/Implementation/Folding/Boot/Computation/`

* [Basic.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Basic.lean): PGL-Boot on the homogenized accumulator, executable
* [Divide.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Divide.lean): Division by the generators `Z_rs`, executable
* [Repair.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Repair.lean): DR-004's repaired boot, executable

`ProtogaLattice/Implementation/Folding/Lane/Computation/`

* [ChunkDigits.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ChunkDigits.lean): Chunked balanced-ternary digits
* [Claims.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Claims.lean): DR-030: the claims and the twisted reads on the lane cube, by element
* [Compact.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Compact.lean): The lane accumulator projected onto its folded constant term
* [Compress.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Compress.lean): The claims of the compression argument on the lane cube
* [CompressError.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/CompressError.lean): The compression argument's error at v1's shapes on the lane cube
* [Decide.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Decide.lean): DR-030: the accumulator's relation on the lane cube, decided
* [Encode.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Encode.lean): DR-030: Rust's encoding on the lane cube, its digits and its count
* [Extend.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Extend.lean): DR-030: the range term extended, and `F` on the elements with a row
* [FinalFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/FinalFork.lean): Replaying a v1 lane transcript with one programmed final request
* [Fresh.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Fresh.lean): Π_CCS on a run's last fresh instance, on the lane cube, as a public-coin game
* [GammaFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/GammaFork.lean): Programming the pre-message gamma at its exact verifier address
* [Gate.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Gate.lean): Four-point recovery for sparse seventh-power gates
* [Layout.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Layout.lean): DR-030: the layout, its decoding and encoding, and the ring entries, executable
* [Prover.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Prover.lean): DR-030: the honest prover on the lane cube, executable
* [RefreshStep.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RefreshStep.lean): The refresh step on the lane cube, non-interactive: the transcript, the proof and the verifier
* [RefreshStepSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RefreshStepSpec.lean): The refresh step on the lane cube, non-interactive: what its verifier accepts, and its prover
* [ReplyFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ReplyFork.lean): Prefix-consistent byte replies at one lane transcript request
* [Rounds.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Rounds.lean): DR-030: the accumulator's term on the lane cube, in the coefficient and the position rounds
* [Run.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Run.lean): DR-030: the honest run on the lane cube, steps through DR-008's transcript
* [RunSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RunSpec.lean): DR-030: the honest run on the lane cube is accepted and passes the final check
* [Step.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Step.lean): DR-030: the step on the lane cube, non-interactive: the transcript, the proof and the verifier
* [StepSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/StepSpec.lean): DR-030: the step on the lane cube, non-interactive: what its verifier accepts, and its prover
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Verifier.lean): DR-030: the accumulator, the readings and the verifier on the lane cube, executable
* [ZeroFresh.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ZeroFresh.lean): Lane claims for a zero witness

`ProtogaLattice/Implementation/Folding/Lane/Prover/`

* [BodyTable.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/BodyTable.lean): Finite-table implementation of the normalized honest prover for the fixed v1 parameters
* [Machine.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Machine.lean): Polynomial-time existence of an honest fold prover on the original compact request

`ProtogaLattice/Implementation/Folding/Lane/Prover/Context/`

* [Codec.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Context/Codec.lean): Recovering the normalized circuit and layout from their framed words
* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Context/Encoding.lean): Uniform size and polynomial-time construction of the normalized fold circuit and layout

`ProtogaLattice/Implementation/Folding/Lane/Prover/Input/`

* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/Encoding.lean): Separating the setup request from the honest prover state
* [Index.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/Index.lean): Reading the run index and writing its full successor
* [IndexBytes.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/IndexBytes.lean): Serializing the honest fold index for the Fiat–Shamir transcript
* [IndexSemantics.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/IndexSemantics.lean): How the run index determines the honest fold output

`ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/`

* [Claims.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Claims.lean): Honest claim polynomials under zero padding of the circuit columns
* [ClaimsBody.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/ClaimsBody.lean): Agreement of the full honest prover body on normalized snapshots
* [Clip.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Clip.lean): The original and normalized circuits produce the same honest claims
* [Digest.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Digest.lean): Computing the honest fold's public parameters from its original binary request
* [Layout.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Layout.lean): Preservation of column reads across v1 span layouts
* [Preparation.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Preparation.lean): The sparse CCS used by an honest fold at an arbitrary v1 column exponent

`ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/`

* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/Encoding.lean): A bounded input for the fixed part of the honest prover output
* [Read.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/Read.lean): Recovering the bounded data that determine an honest fold

`ProtogaLattice/Implementation/Folding/Lane/Verifier/`

* [Prefix.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Prefix.lean): Bounded reads of adversarial v1 fold messages (HyperNova Definition 8)
* [PrefixTable.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/PrefixTable.lean): Cost of evaluating a verifier determined by a bounded wire prefix
* [SuccinctFold.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/SuccinctFold.lean): Succinct online verification with polynomial digest preprocessing for the fixed v1 lane
* [SuccinctFoldCost.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/SuccinctFoldCost.lean): Preprocessing, proof size and online work for HyperNova Definition 8
* [TableCost.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/TableCost.lean): Charging the finite verifier table and all excess proof bytes
* [WireSize.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/WireSize.lean): Header length of the online v1 verifier with a digest verification key

`ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/`

* [Codec.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Codec.lean): Injectivity of the typed v1 verifier fields
* [Prefix.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Prefix.lean): Agreement of the v1 verifier on the first 31,048 wire bytes
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Verifier.lean): The online fold verifier on a fixed CCS and the original parameter digest

`ProtogaLattice/Implementation/Folding/Merged/Computation/`

* [BindLinear.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/BindLinear.lean): DR-015's merged sum-check: the ring tables bound to `E` through the matrices
* [CoeffRounds.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/CoeffRounds.lean): DR-015's merged sum-check: the coefficient rounds from the accumulator's claims
* [ColumnPrefix.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/ColumnPrefix.lean): Column weights from the populated row prefix
* [Columns.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Columns.lean): DR-015's claims at a point, summed by column
* [NextWitness.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/NextWitness.lean): DR-027's fold: the next witness's product in small integers
* [PositionRound.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/PositionRound.lean): DR-015's merged sum-check: the position rounds, stepped and factored
* [Prover.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Prover.lean): DR-015's merged front end: the executable prover
* [RoundZero.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/RoundZero.lean): DR-015's merged sum-check: round 0's range term in small integers
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Verifier.lean): DR-015's merged verifier, executable: the final check by its closed forms

`ProtogaLattice/Implementation/Folding/Range/Computation/`

* [NC.lean](ProtogaLattice/Implementation/Folding/Range/Computation/NC.lean): Π_NC's sumcheck polynomial and verifier, executable
* [Rq.lean](ProtogaLattice/Implementation/Folding/Range/Computation/Rq.lean): DR-003's range proof over `R_q`, executable

`ProtogaLattice/Implementation/Folding/SlackFold/Computation/`

* [Basic.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Basic.lean): DR-001's fold at `k = 1`, executable
* [CCS.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/CCS.lean): Constraint systems in CCS form
* [Rows.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Rows.lean): Executable constraint rows for the fold
* [Transcript.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Transcript.lean): The transcript order of v1's fold

`ProtogaLattice/Implementation/Folding/Stack/`

* [Nega.lean](ProtogaLattice/Implementation/Folding/Stack/Nega.lean): The ring twist of `ℤ_q[X]/(X^N + 1)`
* [Twist.lean](ProtogaLattice/Implementation/Folding/Stack/Twist.lean): The ring twist: a multiplier in `R ⊗ E` whose constant term is a coefficient functional

`ProtogaLattice/Implementation/Folding/Stack/Computation/`

* [Acc.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Acc.lean): The coefficients of a twisted product
* [Prover.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Prover.lean): A prover of the step's front end, executable
* [Reads.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Reads.lean): The step's readings and stacked claims, executable
* [Step.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Step.lean): The step's proof, its bytes and its pattern
* [StepSpec.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/StepSpec.lean): The step's proof decodes from its encoding, and the prover it denotes
* [Twist.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Twist.lean): The stacked step's ring twist, executable

`ProtogaLattice/Implementation/Folding/TwoSlot/`

* [Blocks.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Blocks.lean): Materialized v1 openings and balanced reset of the selected slot
* [Capture.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Capture.lean): Recording post-fold openings and recovering every honest input
* [History.lean](ProtogaLattice/Implementation/Folding/TwoSlot/History.lean): Forward extraction from private mixed openings and separate public frames
* [Inverse.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Inverse.lean): Executable inversion of nonzero v1 challenges
* [Step.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Step.lean): Recovering and checking an opening from one mixed output

`ProtogaLattice/Implementation/Folding/V1/`

* [RepairedSchedule.lean](ProtogaLattice/Implementation/Folding/V1/RepairedSchedule.lean): Schedules with DR-004's repaired boot

`ProtogaLattice/Implementation/IVC/Compiler/`

* [Cutoff.lean](ProtogaLattice/Implementation/IVC/Compiler/Cutoff.lean): Computing the metadata row cutoff from the binary CCS row count
* [RegisterProgram.lean](ProtogaLattice/Implementation/IVC/Compiler/RegisterProgram.lean): Straight-line byte-register assignments on a finite stack machine

`ProtogaLattice/Implementation/IVC/Compiler/Assignment/`

* [Time.lean](ProtogaLattice/Implementation/IVC/Compiler/Assignment/Time.lean): Polynomial-time evaluation and serialization of the complete v1 assignment

`ProtogaLattice/Implementation/IVC/Compiler/Cells/`

* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Cells/Writer.lean): Writing the binary column and coefficient of one recovered metadata cell

`ProtogaLattice/Implementation/IVC/Compiler/Dimensions/`

* [Equations.lean](ProtogaLattice/Implementation/IVC/Compiler/Dimensions/Equations.lean): Checking the binary row and column equations of the reversible CCS compiler
* [Reader.lean](ProtogaLattice/Implementation/IVC/Compiler/Dimensions/Reader.lean): Reading and validating the four binary dimension fields of a CCS source

`ProtogaLattice/Implementation/IVC/Compiler/Field/`

* [Arithmetic.lean](ProtogaLattice/Implementation/IVC/Compiler/Field/Arithmetic.lean): Source-gate field arithmetic on the compiler's canonical wire encoding
* [Circuit.lean](ProtogaLattice/Implementation/IVC/Compiler/Field/Circuit.lean): Bit circuits for the source compiler's v1 field addition and multiplication

`ProtogaLattice/Implementation/IVC/Compiler/Framing/`

* [WriterHeader.lean](ProtogaLattice/Implementation/IVC/Compiler/Framing/WriterHeader.lean): Deriving metadata dimensions and rows from a serialized source program

`ProtogaLattice/Implementation/IVC/Compiler/Gates/`

* [AigMachine.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/AigMachine.lean): Executing a bitblasted circuit on a byte-stack machine
* [Loop.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Loop.lean): Sequential source-gate evaluation on the serialized wire table
* [Operands.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Operands.lean): Resolving both absolute wire indices of a source gate on the current assignment
* [PrepareGates.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/PrepareGates.lean): Preparing a dimension-checked source for the gate and output scanner
* [Step.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Step.lean): Evaluating a source gate against the current wire table on a finite byte machine

`ProtogaLattice/Implementation/IVC/Compiler/Rows/`

* [Compare.lean](ProtogaLattice/Implementation/IVC/Compiler/Rows/Compare.lean): Comparing binary row indices for the source metadata of HyperNova Definition 12
* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Rows/Writer.lean): Serializing the ordered coefficients of a single arithmetic row

`ProtogaLattice/Implementation/IVC/Compiler/Shape/`

* [Matrix.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/Matrix.lean): Isolating the first CCS matrix from a binary shape tape
* [ReadShape.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/ReadShape.lean): Applying source validation to CCS metadata and returning the decoded source
* [SortWords.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/SortWords.lean): Sorting binary word operands with an equality tag
* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/Writer.lean): Serializing the v1 compiler's four sparse matrices and shape header

`ProtogaLattice/Implementation/IVC/Compiler/Structure/`

* [Time.lean](ProtogaLattice/Implementation/IVC/Compiler/Structure/Time.lean): Polynomial-time structure decoding for the reversible v1 CCS compiler

`ProtogaLattice/Implementation/IVC/Compiler/Wires/`

* [Column.lean](ProtogaLattice/Implementation/IVC/Compiler/Wires/Column.lean): Converting a source wire index to its CCS column

`ProtogaLattice/Implementation/IVC/Compiler/Writers/`

* [AdviceCarry.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/AdviceCarry.lean): Adding the four state wires to the source advice count
* [FactorWriter.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/FactorWriter.lean): Writing both sparse factor matrices from program bytes
* [OutputReader.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/OutputReader.lean): Checking recovered program operands and outputs against their wire bound

`ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/`

* [Expand.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Expand.lean): Building the checkpoint address table from successive encoded transcript segments
* [Match.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Match.lean): Fixed-checkpoint transcript comparison and reply selection
* [Observed.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Observed.lean): Reconstructing the replay oracle from the observed final challenge request
* [Parser.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Parser.lean): Serving a checkpoint lookup directly from encoded transcript operations
* [Payload.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Payload.lean): Machine costs for writing and reading a fixed checkpoint’s raw reply payload
* [RawRoute.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/RawRoute.lean): Selecting a checkpoint reply by transcript depth and exact address
* [RawRow.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/RawRow.lean): A single byte machine for indexed reads of checkpoint reply rows
* [Scan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Scan.lean): Scanning prepared checkpoint addresses on one finite byte machine
* [Uniform.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Uniform.lean): One lookup machine for every complete 33-read checkpoint

`ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/`

* [ArgumentKeyRequest.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/ArgumentKeyRequest.lean): Computing the deployed key-request bytes from the seed and kind-14 arguments
* [Cell.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Cell.lean): Serializing a kind-14 sparse cell on its requested row
* [Cursor.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Cursor.lean): Reading a sparse matrix cursor on the kind-14 argument tape
* [Descriptor.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Descriptor.lean): Reading the application descriptor from kind-14 experiment arguments
* [Exponent.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Exponent.lean): Encoding the kind-14 key-request header
* [FourForms.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/FourForms.lean): Serializing all four forms at the current matrix row
* [KeyBytes.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/KeyBytes.lean): Reassembling the deployed key request from its checked argument fields
* [MatrixMachine.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixMachine.lean): Iterating the sparse matrices on the physical verifier tape
* [MatrixScan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixScan.lean): Assembling the verifier key bytes by scanning the four encoded matrices
* [MatrixTime.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixTime.lean): Bounding the four-matrix traversal from its initial cursor
* [ReverseWriter.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/ReverseWriter.lean): Writing one fixed bit string per symbol in reverse input order
* [RowMachine.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/RowMachine.lean): Running the sparse-row cursor on a single bit-tape machine
* [RowScan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/RowScan.lean): Reading a complete sparse row by inspecting the encoded matrix suffix
* [Rows.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Rows.lean): Serializing ordered sparse matrices for the kind-14 key request
* [Spans.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Spans.lean): Serializing the full span layout from kind-14 verifier arguments
* [Word.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Word.lean): Streaming canonical argument words onto the key-request tape

`ProtogaLattice/Implementation/IVC/Scheme/`

* [FoldProjectionMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/FoldProjectionMachine.lean): Removing a framed stage prefix after a DR-018 stage machine halts

`ProtogaLattice/Implementation/IVC/Scheme/Update/`

* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Machine.lean): One affine-time machine for the complete accepted v1 update
* [PriorVerifier.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/PriorVerifier.lean): Replay of the prior clear fold at the original update configuration
* [Seeded.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Seeded.lean): Running the recursive successor from the public 32-byte setup seed
* [SnapshotMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/SnapshotMachine.lean): The affine lookup machine on bounded update snapshots

`ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/`

* [Fields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Fields.lean): Shared F′ field readers for applications selected after setup
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Machine.lean): Computing a recursive successor from one setup request, parent stage and opening
* [Stage.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Stage.lean): Expected time for a recursive update after a finite-tape record producer

`ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/`

* [Input.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/Input.lean): Locating row records on the accepted update wire
* [Select.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/Select.lean): Selecting a linear form from an accepted update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/`

* [AccumulatorBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/AccumulatorBytes.lean): Canonical decoder for the running accumulator in v1 fold and update requests
* [OpeningBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/OpeningBytes.lean): Canonical machine encodings for lane openings and Module-SIS evidence

`ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/`

* [Branches.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/Branches.lean): Case analysis of the accepted clear-prefix update on its original prior proof
* [Output.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/Output.lean): The tagged clear update at the final fold
* [State.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/State.lean): The base and resumed prover states consumed by a clear-prefix update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/`

* [CoefficientRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/CoefficientRead.lean): Reading a DR-033 digit directly from a serialized recursive opening
* [ColumnBatch.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnBatch.lean): Reading a list of recursive field columns from a successful opening
* [ColumnMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnMachine.lean): Computing one recursive column from a canonical successful opening
* [ColumnRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnRead.lean): Single-scan DR-033 column input for the recursive update
* [Counter.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/Counter.lean): Canonical iteration counters from recursive field words
* [DigitArithmetic.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/DigitArithmetic.lean): Horner evaluation of little-endian DR-033 column digits
* [HashInput.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/HashInput.lean): The next recursive hash input from the canonical opening
* [PriorFields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/PriorFields.lean): The predecessor proof from recursive CCS columns and the inherited decider witness
* [SpanPrefix.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/SpanPrefix.lean): Fresh witness elements used by the v1 recursive update
* [StateWitness.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/StateWitness.lean): Canonical state and application witness fields in the recursive successor

`ProtogaLattice/Implementation/IVC/Scheme/Update/Input/`

* [Dynamic.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Dynamic.lean): Removing the counted span list from an update request
* [Encoding.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Encoding.lean): Recovering the canonical key request and dynamic update fields
* [Layout.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Layout.lean): Equality of packed update witnesses across column exponents
* [Prior.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Prior.lean): Scanning the update wire for its tagged prior proof
* [Seed.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Seed.lean): Reformatting the seed on the original update wire
* [Snapshot.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Snapshot.lean): Bounds and canonical readback for dynamic update fields

`ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/`

* [Fill.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Fill.lean): Public columns and the fresh opening after writing the update
* [Ops.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Ops.lean): The fixed F′ operation sequence across accepted v1 setups
* [Prior.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Prior.lean): Canonical components of the prior clear proof
* [State.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/State.lean): Agreement of the base and resumed fresh prover states

`ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/`

* [CanonicalUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/CanonicalUpdate.lean): Affine-time advancement of the canonical v1 extraction record
* [Fields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Fields.lean): Bounded field extraction for the physical pending-stage update
* [FreshRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/FreshRead.lean): Reading fresh openings into bounded canonical stage fields
* [InheritedUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/InheritedUpdate.lean): Updating the canonical recursive record while forwarding its inherited witness
* [OpeningParts.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/OpeningParts.lean): Splitting the canonical opening and copying the inherited witness bits
* [PendingUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/PendingUpdate.lean): Computing the successor of a physical extraction stage
* [Prefix.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Prefix.lean): Reading the running accumulator prefix for the recursive successor
* [PriorBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/PriorBytes.lean): Reattaching the inherited witness to the predecessor proof
* [SpanUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/SpanUpdate.lean): Recursive successor using the occupied part of the fresh opening
* [Tape.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Tape.lean): Composing a stage machine with a linear-time record update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/`

* [Driver.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Driver.lean): A byte machine for a linked sequence of registered updates
* [Header.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Header.lean): Computing the next recursive request header from the serialized fields
* [Sequence.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Sequence.lean): Total transitions for successive registered recursive updates

`ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/`

* [CanonicalWitness.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/CanonicalWitness.lean): Computing every canonical F′ witness field from the opening and setup request
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Machine.lean): Computing application witness fields from the opening and DR-011 request
* [RecordAssembly.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/RecordAssembly.lean): Assembling a recursive record from a derived key, canonical witness, parent stage and opening
* [Stream.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Stream.lean): Reading the recursive application witness from the DR-033 spans in order

`ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/`

* [Decode.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Decode.lean): Matching serialized DR-033 slices to the canonical F′ witness fields
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Machine.lean): Decoding either DR-033 span with a single tagged byte machine
* [Stream.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Stream.lean): A common machine for a stream of variable-width F′ fields
* [Tape.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Tape.lean): Reading serialized DR-033 tags and taking the associated coefficient bytes

`ProtogaLattice/Implementation/IVC/Verifier/`

* [Final.lean](ProtogaLattice/Implementation/IVC/Verifier/Final.lean): The compressed final verifier for the runs of a transaction on the lane cube

`ProtogaLattice/Implementation/IVC/Verifier/Clear/`

* [HistoryBudget.lean](ProtogaLattice/Implementation/IVC/Verifier/Clear/HistoryBudget.lean): Witness extraction at budgets below the clear proof length
* [ProofBytes.lean](ProtogaLattice/Implementation/IVC/Verifier/Clear/ProofBytes.lean): Reading the prior clear proof in the ordinary v1 update request

`ProtogaLattice/Implementation/IVC/Verifier/ClearFile/`

* [Arguments.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Arguments.lean): Encoding caller-supplied clear verifier arguments in the history experiment
* [File.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/File.lean): Canonical kind-14 clear proof files
* [Submission.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Submission.lean): Reading the arguments to the clear v1 verifier
* [Verifier.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Verifier.lean): Acceptance of a kind-14 submission under its supplied application key

`ProtogaLattice/Implementation/IVC/Verifier/Key/`

* [DeciderKey.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/DeciderKey.lean): DR-014's decider key
* [FieldProgram.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/FieldProgram.lean): Compiling arithmetic on the 16 v1 digest lanes to a finite bit-circuit machine
* [Sampler.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Sampler.lean): DR-011 key coefficient rejection on a finite byte machine

`ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/`

* [Assembly.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Assembly.lean): Sparse assembly of the v1 decider CCS for arbitrary selected application blocks
* [Header.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Header.lean): Writing the actual v1 decider CCS dimensions and term list from the key request
* [Writer.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Writer.lean): Framing the pinned package and the selected application's sparse cells into a full key

`ProtogaLattice/Implementation/IVC/Verifier/Key/Cells/`

* [Output.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Cells/Output.lean): Emission of nonzero sparse cells in the v1 key

`ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/`

* [Coefficient.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/Coefficient.lean): Selecting a coefficient from a serialized sparse matrix term by its column
* [ColumnTerms.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/ColumnTerms.lean): Streaming every coefficient on one sparse column into the field adder
* [TermHeader.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/TermHeader.lean): Replacing a linear form's term count with a column-zero term for its constant

`ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/`

* [Chunks.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Chunks.lean): Chunking the DR-011 digest preimage into Poseidon2's 12-element rate
* [Hash.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Hash.lean): Hashing the tagged rate blocks to the actual DR-011 parameter digest
* [Prepared.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Prepared.lean): Computing DR-011's tag and digest together from counts and padded field words
* [Rate.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Rate.lean): Absorbing a 12-element DR-011 rate block before the Poseidon2 permutation
* [Wire.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Wire.lean): Converting little-endian preimage bytes to fixed-rate Poseidon2 input bits

`ProtogaLattice/Implementation/IVC/Verifier/Key/Input/`

* [Column.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Input/Column.lean): Checking the application's declared column width from the original v1 setup request

`ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/`

* [Dimension.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/Dimension.lean): Reading a deployed CCS column exponent
* [LayoutReader.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/LayoutReader.lean): Reading the v1 layout from the serialized application

`ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/`

* [Solution.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/Solution.lean): Module-SIS evidence after adaptive DR-011 matrix queries
* [WordSolver.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/WordSolver.lean): Public-seed Module-SIS solvers with access to raw DR-011 words

`ProtogaLattice/Implementation/IVC/Verifier/Key/Poseidon/`

* [Round.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Poseidon/Round.lean): Arithmetic circuits for the Poseidon2 layer used by the DR-011 public-parameter digest

`ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/`

* [At.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/At.lean): Selecting a fixed row or the zero form from a serialized v1 setup request
* [Parser.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/Parser.lean): Reading the selected matrix forms from a serialized v1 setup request

`ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/`

* [Frames.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/Frames.lean): The two framed and padded SHAKE256 blocks of the DR-011 parameter-set tag
* [Keccak.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/Keccak.lean): Absorbing a SHAKE256 rate block into a 25-lane Keccak state

`ProtogaLattice/Implementation/IVC/Verifier/Key/Words/`

* [Count.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Words/Count.lean): Computing the DR-007 length field from a stream of comma-terminated binary words
* [Stream.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Words/Stream.lean): Transcoding comma-delimited field words into the canonical DR-011 preimage

`ProtogaLattice/Implementation/Machines/Bits/`

* [AffineProgram.lean](ProtogaLattice/Implementation/Machines/Bits/AffineProgram.lean): Pointwise affine composition on canonical bit strings
* [Filter.lean](ProtogaLattice/Implementation/Machines/Bits/Filter.lean): Scanning canonical records with a finite bit transducer
* [Polynomial.lean](ProtogaLattice/Implementation/Machines/Bits/Polynomial.lean): Polynomial-time composition on the canonical physical bit tapes
* [Program.lean](ProtogaLattice/Implementation/Machines/Bits/Program.lean): Affine programs on framed bit strings
* [Select.lean](ProtogaLattice/Implementation/Machines/Bits/Select.lean): Selecting one of two canonical record fields on a physical tape

`ProtogaLattice/Implementation/Machines/Bytecode/`

* [AfterBytePrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/AfterBytePrefix.lean): Running a byte machine on the suffix after a fixed-width prefix
* [BitByteCall.lean](ProtogaLattice/Implementation/Machines/Bytecode/BitByteCall.lean): Calling a byte program on a canonical bit tape
* [ByteAppend.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteAppend.lean): Concatenating the outputs of two finite byte programs on a common input
* [ByteBlockFold.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteBlockFold.lean): Iterating a finite byte routine over fixed-width blocks with a persistent accumulator
* [ByteBlockMap.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteBlockMap.lean): Reusing one finite byte program on a stream of fixed-size blocks
* [ByteChoice.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteChoice.lean): Choosing between two finite byte machines using a leading flag byte
* [ByteChoiceCost.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteChoiceCost.lean): Finite control of a byte-flag branch
* [ByteFixedPrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteFixedPrefix.lean): Transforming one fixed-size prefix while preserving an arbitrary byte suffix
* [BytePipeline.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePipeline.lean): Sequential composition of finite machines sharing their byte input and output stack
* [BytePolynomial.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePolynomial.lean): Composing polynomial-time byte encoders with explicit finite control
* [BytePrefixMap.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePrefixMap.lean): Mapping variable-size input records with a prefix-preserving child machine
* [ByteReplyCall.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteReplyCall.lean): Linking a stateful raw reply routine to a stateful programmed reply routine
* [ByteSegments.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteSegments.lean): Streaming delimited byte segments into fixed slots and emitting them in a new order
* [ByteSubroutine.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteSubroutine.lean): Calling a finite byte-stack machine inside another TM2 computation
* [ByteTime.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTime.lean): Input-dependent running times for finite byte programs in the v1 cost model
* [ByteTransducer.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTransducer.lean): Time bounds for finite transducers that emit byte lists
* [ByteTransfer.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTransfer.lean): Fixed-length transfers between two stacks in a finite byte program
* [ByteWindow.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteWindow.lean): Copying fixed byte ranges in finite key-preparation pipelines
* [ClockedOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/ClockedOutput.lean): Total binary output under a physical transition cutoff
* [CompiledByteProgram.lean](ProtogaLattice/Implementation/Machines/Bytecode/CompiledByteProgram.lean): Packaging the finite types of a compiled byte program for use inside other machines
* [CountedWindow.lean](ProtogaLattice/Implementation/Machines/Bytecode/CountedWindow.lean): Reading a fixed byte window in blocks of 1,024
* [DropSeparator.lean](ProtogaLattice/Implementation/Machines/Bytecode/DropSeparator.lean): Removing a delimiter between two finite byte-machine outputs
* [FanoutScan.lean](ProtogaLattice/Implementation/Machines/Bytecode/FanoutScan.lean): Copying and framing finite stack inputs
* [KeepHeader.lean](ProtogaLattice/Implementation/Machines/Bytecode/KeepHeader.lean): Preserving a delimited byte prefix through a finite machine call
* [MachineOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/MachineOutput.lean): Output length for the finite-control machine of DR-018
* [MapBytePrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/MapBytePrefix.lean): Mapping the prefix of a delimited byte tape and preserving the entire suffix
* [OutputCleanup.lean](ProtogaLattice/Implementation/Machines/Bytecode/OutputCleanup.lean): Clearing auxiliary stacks after a returning finite-machine computation
* [OutputStatus.lean](ProtogaLattice/Implementation/Machines/Bytecode/OutputStatus.lean): Recording terminal status on the output stack before canonical cleanup
* [PrefixOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/PrefixOutput.lean): Charging a fixed binary prefix on a machine's canonical output
* [PrivateInput.lean](ProtogaLattice/Implementation/Machines/Bytecode/PrivateInput.lean): Passing a public bit string and a private tape to a producer machine
* [ReadPrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/ReadPrefix.lean): Reading a bounded message prefix on the DR-018 finite machine
* [RetainByteRecords.lean](ProtogaLattice/Implementation/Machines/Bytecode/RetainByteRecords.lean): Calling a byte program on fixed-width records while retaining their framed encoding
* [StackRouting.lean](ProtogaLattice/Implementation/Machines/Bytecode/StackRouting.lean): Executing a TM2 subroutine on renamed physical stacks
* [TabulatedControl.lean](ProtogaLattice/Implementation/Machines/Bytecode/TabulatedControl.lean): Finite control with explicit instruction tables
* [TransitionClock.lean](ProtogaLattice/Implementation/Machines/Bytecode/TransitionClock.lean): Enforcing a parameterized physical-transition limit on a finite machine
* [TypedControl.lean](ProtogaLattice/Implementation/Machines/Bytecode/TypedControl.lean): Finite-control cost of a TM2 statement under a change of stack indices
* [TypedSubroutine.lean](ProtogaLattice/Implementation/Machines/Bytecode/TypedSubroutine.lean): Calling a TM2 computation with dependent stack alphabets
* [ValidatePayload.lean](ProtogaLattice/Implementation/Machines/Bytecode/ValidatePayload.lean): Returning the original payload when the byte validator accepts

`ProtogaLattice/Implementation/Machines/Cost/`

* [BytePipelineCost.lean](ProtogaLattice/Implementation/Machines/Cost/BytePipelineCost.lean): Resource bounds for composing finite byte-stack programs
* [Lane.lean](ProtogaLattice/Implementation/Machines/Cost/Lane.lean): Machine inputs and cost bounds for the v1 lane
* [MapBytePrefixTime.lean](ProtogaLattice/Implementation/Machines/Cost/MapBytePrefixTime.lean): Polynomial running time for transforming a delimited byte prefix
* [ProfileSequence.lean](ProtogaLattice/Implementation/Machines/Cost/ProfileSequence.lean): Sequential composition and pairing of machines within profiles
* [RandomizedTime.lean](ProtogaLattice/Implementation/Machines/Cost/RandomizedTime.lean): Expected Turing-machine time on finite random tapes
* [TM2Trace.lean](ProtogaLattice/Implementation/Machines/Cost/TM2Trace.lean): Compositional `StateTransition.EvalsToInTime` trace helpers for `FinTM2`

`ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/`

* [BytePlanes.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/BytePlanes.lean): Translating finite-alphabet TM2 instructions to the oracle driver's byte stacks
* [Cutoff.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Cutoff.lean): Finite cutoffs for every profile-admitted attacker on the deployed seed distribution
* [Driver.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Driver.lean): An oracle driver for the complete execution of a seeded machine
* [IdealMatrix.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/IdealMatrix.lean): Ideal matrix success for a seeded driver that makes no oracle queries
* [Input.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Input.lean): Loading a public seed and random bits into the simulated attacker's input stack
* [Output.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Output.lean): Exporting a simulated machine's output bits from a distinguishing byte plane
* [Profile.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Profile.lean): Seeded Module-SIS reduction for every profile-admitted machine

`ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/`

* [IdealKeySampler.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/IdealKeySampler.lean): Ideal-word padding bound for DR-011
* [KeyOracleSimulator.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/KeyOracleSimulator.lean): Answering DR-011 programmed word queries from a supplied matrix

`ProtogaLattice/Implementation/Machines/Security/StateHash/`

* [Machine.lean](ProtogaLattice/Implementation/Machines/Security/StateHash/Machine.lean): Computing both fixed DR-008 hashes from canonical little-endian field bytes

`ProtogaLattice/Implementation/Machines/Tapes/`

* [ConstantOutput.lean](ProtogaLattice/Implementation/Machines/Tapes/ConstantOutput.lean): Finite-control and transition costs of a constant binary output
* [FanoutCost.lean](ProtogaLattice/Implementation/Machines/Tapes/FanoutCost.lean): Expected cost of two computations on the same tape
* [FramedEqual.lean](ProtogaLattice/Implementation/Machines/Tapes/FramedEqual.lean): Comparing two framed bit strings on a finite machine
* [PhysicalTapeFanout.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeFanout.lean): Running two machines on one tape and framing their outputs
* [PhysicalTapeLoop.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeLoop.lean): Repeating a bit-tape subroutine until its output tag signals completion
* [PhysicalTapeSequence.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeSequence.lean): Running a second machine on the first output
* [TapeTable.lean](ProtogaLattice/Implementation/Machines/Tapes/TapeTable.lean): A bounded table over binary inputs and fixed-width random tapes

`ProtogaLattice/Implementation/Nebula/Circuit/`

* [Basic.lean](ProtogaLattice/Implementation/Nebula/Circuit/Basic.lean): The memory circuit's field, sponge and constraint language
* [BlockCells.lean](ProtogaLattice/Implementation/Nebula/Circuit/BlockCells.lean): The cells of a block
* [BlockProgram.lean](ProtogaLattice/Implementation/Nebula/Circuit/BlockProgram.lean): The memory blocks' word expressions and their checks' lemmas
* [CellJoin.lean](ProtogaLattice/Implementation/Nebula/Circuit/CellJoin.lean): Cells joined to a block, and copies of an application's cells
* [Compile.lean](ProtogaLattice/Implementation/Nebula/Circuit/Compile.lean): The memory rows on rows `a · b + s⁷ = c`
* [FactorWords.lean](ProtogaLattice/Implementation/Nebula/Circuit/FactorWords.lean): The auxiliary words of a memory step
* [Field.lean](ProtogaLattice/Implementation/Nebula/Circuit/Field.lean): The memory fingerprint bound at v1's field
* [FirstPlan.lean](ProtogaLattice/Implementation/Nebula/Circuit/FirstPlan.lean): The first test geometry and its program
* [FixedColumn.lean](ProtogaLattice/Implementation/Nebula/Circuit/FixedColumn.lean): Pinning an application column to a constant
* [Framing.lean](ProtogaLattice/Implementation/Nebula/Circuit/Framing.lean): The memory phase's Poseidon2 framing
* [FreeApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/FreeApp.lean): The application with no rows
* [HashChecks.lean](ProtogaLattice/Implementation/Nebula/Circuit/HashChecks.lean): The memory circuit's hash checks
* [Joint.lean](ProtogaLattice/Implementation/Nebula/Circuit/Joint.lean): DR-041. Domain-separated digests for joint memory
* [JointBlock.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBlock.lean): DR-041. Application states and memory words at each step boundary
* [JointBundle.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBundle.lean): A block of joint memory equations and authenticated openings
* [JointColumns.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointColumns.lean): Encoding the joint witness prefix
* [JointCommitted.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointCommitted.lean): DR-040. Joint memory with committed RAM at both boundaries
* [JointDigest.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointDigest.lean): Domain-separated opening checks for the joint state
* [JointEncoding.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointEncoding.lean): From a joint memory step to circuit inputs
* [JointEndpoints.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointEndpoints.lean): DR-038. Extending the joint memory witness with digest words
* [JointImage.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointImage.lean): Joint memory rows and exact routing
* [JointInputs.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointInputs.lean): Application inputs and memory columns
* [JointLayout.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointLayout.lean): Witness layout of the DR-038 routing network
* [JointMask.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointMask.lean): Live outputs of a Waksman merge
* [JointOperations.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointOperations.lean): Ordered ports and packed records
* [JointOrdered.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointOrdered.lean): DR-041. Ordered execution links over committed memory
* [JointOrderedLink.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointOrderedLink.lean): DR-041. Six-bit step offsets and the two ordered links
* [JointPrune.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointPrune.lean): Joint routing with discarded terminal ROM outputs
* [JointRom.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointRom.lean): Compiling a fixed ROM into the joint witness layout
* [JointRouting.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointRouting.lean): Circuit equations for recursive Waksman routing
* [JointSlots.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointSlots.lean): Joint memory slot equations
* [Machine.lean](ProtogaLattice/Implementation/Nebula/Circuit/Machine.lean): A two-word machine as a memory application
* [MachineApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/MachineApp.lean): The two-word machine as a port application
* [MemorySize.lean](ProtogaLattice/Implementation/Nebula/Circuit/MemorySize.lean): The memory block's size
* [PaddingZero.lean](ProtogaLattice/Implementation/Nebula/Circuit/PaddingZero.lean): Row O7: the padding rows of an inactive slot
* [PortApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/PortApp.lean): A memory application's rows and what they must mean
* [RowExprs.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowExprs.lean): The symbolic step witness over the witness words
* [RowList.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowList.lean): The memory application's polynomial rows
* [RowMeaning.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowMeaning.lean): What the polynomial rows of a memory step mean
* [SpongeCircuit.lean](ProtogaLattice/Implementation/Nebula/Circuit/SpongeCircuit.lean): The memory transcript as a formal circuit
* [StepDecode.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepDecode.lean): Decoding a step's field bits into the model's records
* [StepRefinement.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepRefinement.lean): The refinement of one memory step's rows to the model
* [StepRows.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepRows.lean): One memory step's witness and the field equations its rows check
* [WitnessEncoding.lean](ProtogaLattice/Implementation/Nebula/Circuit/WitnessEncoding.lean): The word vector of a memory step witness
* [WitnessWords.lean](ProtogaLattice/Implementation/Nebula/Circuit/WitnessWords.lean): The word layout of one memory step's witness

`ProtogaLattice/Implementation/Transcript/`

* [HashTree.lean](ProtogaLattice/Implementation/Transcript/HashTree.lean): The hash tree's tags on DR-008's sponge over `F_q`

`ProtogaLattice/Implementation/Transcript/Encoding/`

* [Bytes.lean](ProtogaLattice/Implementation/Transcript/Encoding/Bytes.lean): Byte interfaces of the executable ring: codecs and challenges from field elements

`ProtogaLattice/Implementation/Transcript/FiatShamir/`

* [Duplex.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Duplex.lean): DR-008's duplex sponge over `F_q`, executable
* [Rounds.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Rounds.lean): The step's hashes and sum-check rounds in the transcript
* [Seeded.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Seeded.lean): DR-011's setup: `pgl/pp` binds the seed and the CCS
* [StepParts.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/StepParts.lean): The non-interactive step's parts that do not depend on its claims

`ProtogaLattice/Implementation/Transcript/Hash/`

* [Keccak.lean](ProtogaLattice/Implementation/Transcript/Hash/Keccak.lean): SHAKE128 and SHAKE256 (FIPS 202), executable
* [Poseidon2.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2.lean): Poseidon2 over a prime field, executable
* [Poseidon2Fast.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2Fast.lean): Poseidon2 over `2^64 − 59` on machine words
* [Poseidon2Rounds.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2Rounds.lean): Poseidon2's rounds over any scalar action, and the run that records each S-box's input

`ProtogaLattice/Implementation/Transcript/Keccak/Machine/`

* [ByteMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/ByteMachine.lean): Finite byte-register programs for the DR-011 Keccak permutation
* [Chi.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/Chi.lean): The nonlinear layer of the DR-011 SHAKE128 permutation
* [KeyPadding.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/KeyPadding.lean): Absorbing the single SHAKE128 input block in DR-011
* [PermutationMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/PermutationMachine.lean): Finite byte machine for the SHAKE128 permutation
* [Rotation.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/Rotation.lean): Rotating a Keccak lane with eight byte registers (FIPS 202 Algorithms 1–2)
* [RoundMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/RoundMachine.lean): Byte machine for Keccak-f[1600] rounds

`ProtogaLattice/Proofs/Accumulation/Hash/`

* [Agreement.lean](ProtogaLattice/Proofs/Accumulation/Hash/Agreement.lean): Mutual correlated agreement for the accumulation step's fold
* [AgreementInstance.lean](ProtogaLattice/Proofs/Accumulation/Hash/AgreementInstance.lean): The v1 agreement hypothesis for the accumulation relation's code
* [BaseWord.lean](ProtogaLattice/Proofs/Accumulation/Hash/BaseWord.lean): The base-word lemma on the cube
* [BundleRounds.lean](ProtogaLattice/Proofs/Accumulation/Hash/BundleRounds.lean): The true rounds of a bundled system's sum
* [CCS.lean](ProtogaLattice/Proofs/Accumulation/Hash/CCS.lean): A CCS holds exactly when its system of polynomial equations does
* [CloseConsistency.lean](ProtogaLattice/Proofs/Accumulation/Hash/CloseConsistency.lean): The claims on an accumulator as one linear form in its coefficients and one opening of its message
* [CloseConsistencyV1.lean](ProtogaLattice/Proofs/Accumulation/Hash/CloseConsistencyV1.lean): The check on the two tables at v1
* [Code.lean](ProtogaLattice/Proofs/Accumulation/Hash/Code.lean): Reading a code on the cube keeps its words and its distance
* [Decider.lean](ProtogaLattice/Proofs/Accumulation/Hash/Decider.lean): The decider accepts exactly the accumulation relation
* [Degree.lean](ProtogaLattice/Proofs/Accumulation/Hash/Degree.lean): The degree of a CCS's system of polynomial equations
* [EncodeWeights.lean](ProtogaLattice/Proofs/Accumulation/Hash/EncodeWeights.lean): The claims on a codeword as linear forms in its message
* [EquationSystem.lean](ProtogaLattice/Proofs/Accumulation/Hash/EquationSystem.lean): Polynomial equation systems: the bundled form
* [Family.lean](ProtogaLattice/Proofs/Accumulation/Hash/Family.lean): Padded families of instances
* [Fields.lean](ProtogaLattice/Proofs/Accumulation/Hash/Fields.lean): The two-field accumulation relation and the base code
* [FirstRound.lean](ProtogaLattice/Proofs/Accumulation/Hash/FirstRound.lean): The true rounds of the first sum-check and their degree
* [Game.lean](ProtogaLattice/Proofs/Accumulation/Hash/Game.lean): The accumulation step's game: its bad sets, its verifier and its honest prover
* [Instance.lean](ProtogaLattice/Proofs/Accumulation/Hash/Instance.lean): The instantiated accumulation relation, unfolded
* [PartialFold.lean](ProtogaLattice/Proofs/Accumulation/Hash/PartialFold.lean): Partial folds: one challenge at a time
* [PartialSum.lean](ProtogaLattice/Proofs/Accumulation/Hash/PartialSum.lean): Partial sums over the cube and their round functions
* [PolyFn.lean](ProtogaLattice/Proofs/Accumulation/Hash/PolyFn.lean): Polynomial functions of bounded degree: closure and the root count
* [Prover.lean](ProtogaLattice/Proofs/Accumulation/Hash/Prover.lean): The honest prover of one accumulation step passes the decision
* [Relation.lean](ProtogaLattice/Proofs/Accumulation/Hash/Relation.lean): The accumulation relation: its claims and the claims that enter it
* [RoundSound.lean](ProtogaLattice/Proofs/Accumulation/Hash/RoundSound.lean): One round of each sum-check, without probability
* [SecondRound.lean](ProtogaLattice/Proofs/Accumulation/Hash/SecondRound.lean): The true rounds of the second sum-check and their degree
* [Step.lean](ProtogaLattice/Proofs/Accumulation/Hash/Step.lean): Completeness of the algebra of one accumulation step
* [SystematicConsistency.lean](ProtogaLattice/Proofs/Accumulation/Hash/SystematicConsistency.lean): A message and its interpolant's coefficients, tied at one random point
* [WeightStructure.lean](ProtogaLattice/Proofs/Accumulation/Hash/WeightStructure.lean): The structure of the weight tables: which of them a sum-check can replace
* [WeightTableCost.lean](ProtogaLattice/Proofs/Accumulation/Hash/WeightTableCost.lean): The verifier's cost of the weight tables, in multiplications

`ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/`

* [Bound.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Bound.lean): A chain of certificates is sound within the step's bound a certificate
* [Chain.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Chain.lean): The chain of certificates: the calls of its check, and extraction along it
* [Complete.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Complete.lean): Completeness of the chain of certificates
* [FirstFail.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/FirstFail.lean): One adversary for the first failing certificate: no factor in the number of certificates
* [Trace.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Trace.lean): Repeating known queries changes neither the escapes nor the words read

`ProtogaLattice/Proofs/Accumulation/Hash/Compiled/`

* [Bridge.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Bridge.lean): A failure of the compiled step is a squeeze event of the run
* [Complete.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Complete.lean): Completeness of the compiled step
* [Count.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Count.lean): Counting the squeezed lists that decode to a bad draw
* [Event.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Event.lean): A stage's bad squeeze is a squeeze event of the run
* [Fixed.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Fixed.lean): The bad set of a squeeze is fixed when the squeeze is made
* [Link.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Link.lean): An accepted proof of the compiled step is a play of the step's game
* [OnSystem.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/OnSystem.lean): The compiled verifier reads the equation system through the dummy claim alone
* [Parse.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Parse.lean): The absorbed blocks name one stage of the compiled transcript
* [Path.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Path.lean): The path of the step's game that an accepting transcript follows
* [Play.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Play.lean): Playing the step's game against challenges that are functions of the messages
* [Prover.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Prover.lean): The compiled verifier accepts the honest prover's output
* [ProverQueries.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/ProverQueries.lean): The honest prover of the compiled step within a number of calls
* [QueryBound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/QueryBound.lean): The compiled verifier's permutation calls
* [Relaxed.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Relaxed.lean): The relaxed decider of the compiled step
* [Sound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Sound.lean): Knowledge soundness of the compiled step over one permutation
* [Stage.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Stage.lean): Stages of the compiled transcript: their operations
* [Target.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Target.lean): The game and the failure event of the compiled step
* [Transcript.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Transcript.lean): The compiled step's transcript: its calls and its squeezes
* [Verifier.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Verifier.lean): The compiled verifier's run and its calls

`ProtogaLattice/Proofs/Accumulation/Hash/Proximity/`

* [V1.lean](ProtogaLattice/Proofs/Accumulation/Hash/Proximity/V1.lean): Mutual correlated agreement of the accumulation relation's code at v1, proved

`ProtogaLattice/Proofs/Accumulation/Hash/Sound/`

* [Bound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Bound.lean): Knowledge soundness of one step of hash-based accumulation, as an interactive game
* [Extract.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Extract.lean): What the extractor of the accumulation step returns
* [FirstZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/FirstZeroCheck.lean): The zero-check of the first sum-check
* [Fresh.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Fresh.lean): The fresh instances' zero-check
* [Invariant.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Invariant.lean): The invariant of the first sum-check of hash-based accumulation
* [SecondZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/SecondZeroCheck.lean): The zero-check of the second sum-check
* [Shift.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Shift.lean): The shift queries
* [ZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/ZeroCheck.lean): A non-zero family folds to zero at few challenges

`ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/`

* [Coins.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Coins.lean): The spot check at positions that a verifier draws
* [CommittedRoot.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/CommittedRoot.lean): A prover that recomputed a commitment has fixed its root
* [Count.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Count.lean): The spot-check decider: one named input, its bad lists and its escape sets, counted
* [Event.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Event.lean): The spot-check decider: an accepted far message is a squeeze event
* [RootTouch.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/RootTouch.lean): One query fixes a root
* [Sound.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Sound.lean): Soundness of the spot-check decider over one permutation
* [Verifier.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Verifier.lean): The spot-check decider: its run, its calls and its completeness

`ProtogaLattice/Proofs/CCS/Computation/`

* [Fresh.lean](ProtogaLattice/Proofs/CCS/Computation/Fresh.lean): An honest fresh witness is in the fresh relation
* [RowIntervals.lean](ProtogaLattice/Proofs/CCS/Computation/RowIntervals.lean): Verification of CCS rows in parallel intervals

`ProtogaLattice/Proofs/Circuits/Assembly/`

* [Bridge.lean](ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean): The bridge from a program's rows to v1's CCS
* [CellBound.lean](ProtogaLattice/Proofs/Circuits/Assembly/CellBound.lean): A compiled CCS's words from the terms of its rows
* [ChainApp.lean](ProtogaLattice/Proofs/Circuits/Assembly/ChainApp.lean): v1's reference application
* [ChainAppUnique.lean](ProtogaLattice/Proofs/Circuits/Assembly/ChainAppUnique.lean): The reference application has one witness a state

`ProtogaLattice/Proofs/Circuits/Gadgets/`

* [GadgetSize.lean](ProtogaLattice/Proofs/Circuits/Gadgets/GadgetSize.lean): The gadgets' sizes
* [KExpr.lean](ProtogaLattice/Proofs/Circuits/Gadgets/KExpr.lean): Formulas over `K` as circuits: values, assumptions and preconditions
* [Tower4.lean](ProtogaLattice/Proofs/Circuits/Gadgets/Tower4.lean): The gadgets of `K = F_{q^4}`: sizes and products in the field

`ProtogaLattice/Proofs/Circuits/Lane/`

* [Size.lean](ProtogaLattice/Proofs/Circuits/Lane/Size.lean): The step's verifier on the lane cube: its size

`ProtogaLattice/Proofs/Circuits/Rows/`

* [Claims.lean](ProtogaLattice/Proofs/Circuits/Rows/Claims.lean): The merged verifier's claims, tables and products over `E` and `R_q` as formal circuits

`ProtogaLattice/Proofs/Circuits/Stack/`

* [Claims.lean](ProtogaLattice/Proofs/Circuits/Stack/Claims.lean): DR-027's check of `λ⃗` as a formal circuit
* [Size.lean](ProtogaLattice/Proofs/Circuits/Stack/Size.lean): The sizes of DR-027's check of `λ⃗` and of the output's weights
* [VerifierSize.lean](ProtogaLattice/Proofs/Circuits/Stack/VerifierSize.lean): The sizes of the step's challenges and of its sponge's calls

`ProtogaLattice/Proofs/Compiler/`

* [Compatibility.lean](ProtogaLattice/Proofs/Compiler/Compatibility.lean): A single v1 encoding satisfying the circuit, partial-encoding and monotonicity requirements
* [Count.lean](ProtogaLattice/Proofs/Compiler/Count.lean): Reading binary record counts in the CCS structure tape
* [Forward.lean](ProtogaLattice/Proofs/Compiler/Forward.lean): Forward compiler bounds from the linear matrix and gate evaluator
* [Source.lean](ProtogaLattice/Proofs/Compiler/Source.lean): Inverting the source program encoding of HyperNova Definition 12
* [Validation.lean](ProtogaLattice/Proofs/Compiler/Validation.lean): Validating recovered source words and declared CCS dimensions (HyperNova Definition 12)

`ProtogaLattice/Proofs/Compiler/Assignment/`

* [Segments.lean](ProtogaLattice/Proofs/Compiler/Assignment/Segments.lean): Ordering the public state, initial wires, and evaluated wires on the assignment writer tape
* [Words.lean](ProtogaLattice/Proofs/Compiler/Assignment/Words.lean): Canonical assignment words from the evaluated wire table

`ProtogaLattice/Proofs/Compiler/Cells/`

* [Reader.lean](ProtogaLattice/Proofs/Compiler/Cells/Reader.lean): Reading a source word from a sparse CCS cell on a finite machine

`ProtogaLattice/Proofs/Compiler/Dimensions/`

* [Writer.lean](ProtogaLattice/Proofs/Compiler/Dimensions/Writer.lean): Writing the sparse CCS dimensions and term descriptions from the source program

`ProtogaLattice/Proofs/Compiler/Field/`

* [Bits.lean](ProtogaLattice/Proofs/Compiler/Field/Bits.lean): Canonical binary field words and their fixed-width little-endian bit representation
* [Codec.lean](ProtogaLattice/Proofs/Compiler/Field/Codec.lean): Finite machines between comma-terminated canonical field words and 64 circuit input bits
* [Machine.lean](ProtogaLattice/Proofs/Compiler/Field/Machine.lean): Finite machines for v1 field operations on two 64-bit inputs

`ProtogaLattice/Proofs/Compiler/Framing/`

* [MatrixFrame.lean](ProtogaLattice/Proofs/Compiler/Framing/MatrixFrame.lean): Prefixing a sparse matrix payload with its binary cell count
* [MatrixReader.lean](ProtogaLattice/Proofs/Compiler/Framing/MatrixReader.lean): Selecting the complete matrix-A source metadata on a finite byte-stack machine

`ProtogaLattice/Proofs/Compiler/Gates/`

* [ExtractGates.lean](ProtogaLattice/Proofs/Compiler/Gates/ExtractGates.lean): Extracting the gate stream from a serialized source program
* [Scan.lean](ProtogaLattice/Proofs/Compiler/Gates/Scan.lean): Checking wire references and all four outputs in a recovered source program

`ProtogaLattice/Proofs/Compiler/Lane/`

* [Block.lean](ProtogaLattice/Proofs/Compiler/Lane/Block.lean): Compiling straight-line arithmetic to a four-word v1 lane block
* [Constraints.lean](ProtogaLattice/Proofs/Compiler/Lane/Constraints.lean): Constraint counts, default instance, and proof size for the uniform lane

`ProtogaLattice/Proofs/Compiler/Metadata/`

* [Encoding.lean](ProtogaLattice/Proofs/Compiler/Metadata/Encoding.lean): Reading the metadata words from a complete CCS shape on a finite byte-stack machine
* [HeadedMetadata.lean](ProtogaLattice/Proofs/Compiler/Metadata/HeadedMetadata.lean): Returning the declared dimensions with the source words of a CCS shape
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Metadata/Writer.lean): Serializing the metadata matrix in source order

`ProtogaLattice/Proofs/Compiler/Rows/`

* [ArithmeticRows.lean](ProtogaLattice/Proofs/Compiler/Rows/ArithmeticRows.lean): Sparse arithmetic rows for the two multiplicative factors and the empty fourth matrix
* [Sparse.lean](ProtogaLattice/Proofs/Compiler/Rows/Sparse.lean): Sparse output size of the HyperNova Definition 12 structure encoder

`ProtogaLattice/Proofs/Compiler/Rows/Linear/`

* [Relation.lean](ProtogaLattice/Proofs/Compiler/Rows/Linear/Relation.lean): Ordered sparse coefficients of linear gate and output rows
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Rows/Linear/Writer.lean): Writing the complete sparse linear matrix from program bytes

`ProtogaLattice/Proofs/Compiler/Shape/`

* [Bytes.lean](ProtogaLattice/Proofs/Compiler/Shape/Bytes.lean): Decoding the complete CCS structure tape of HyperNova Definition 12

`ProtogaLattice/Proofs/Compiler/Structure/`

* [Writer.lean](ProtogaLattice/Proofs/Compiler/Structure/Writer.lean): Polynomial-time encoding of the complete sparse CCS structure

`ProtogaLattice/Proofs/Compiler/Trace/`

* [Input.lean](ProtogaLattice/Proofs/Compiler/Trace/Input.lean): Separating the source program from public and private inputs before trace encoding
* [Payload.lean](ProtogaLattice/Proofs/Compiler/Trace/Payload.lean): Recovering trace bytes from a decoded source, public words, and assignment words
* [Split.lean](ProtogaLattice/Proofs/Compiler/Trace/Split.lean): Locating the eight public and all assignment coordinates at the end of an encoded trace
* [Time.lean](ProtogaLattice/Proofs/Compiler/Trace/Time.lean): Polynomial-time trace decoding for the reversible v1 CCS compiler
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Trace/Writer.lean): Assembling the shape, public instance and assignment in the forward trace encoder

`ProtogaLattice/Proofs/Compiler/Wires/`

* [Lookup.lean](ProtogaLattice/Proofs/Compiler/Wires/Lookup.lean): Indexed wire lookup on the canonical field-word tape

`ProtogaLattice/Proofs/Compiler/Writers/`

* [Primitives.lean](ProtogaLattice/Proofs/Compiler/Writers/Primitives.lean): Remaining forward machine bounds in HyperNova Definition 12

`ProtogaLattice/Proofs/Compression/Akita/Digits/`

* [Rounds.lean](ProtogaLattice/Proofs/Compression/Akita/Digits/Rounds.lean): The true quartic round for Akita's balanced base-eight leaf

`ProtogaLattice/Proofs/Compression/Akita/Extension/`

* [Discovery.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Discovery.lean): Count terminal input-output pairs first discovered in either direction
* [Permutation.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Permutation.lean): Native extension challenges on terminal rate and capacity histories
* [Sampler.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Sampler.lean): Four-word extension challenges after the work check

`ProtogaLattice/Proofs/Compression/Akita/Factorization/`

* [Combination.lean](ProtogaLattice/Proofs/Compression/Akita/Factorization/Combination.lean): Equality-factored sumcheck for a polynomial of multilinear tables
* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/Factorization/Soundness.lean): Soundness of the normalized equality-factored rounds

`ProtogaLattice/Proofs/Compression/Akita/Fold/`

* [ResponseNonce.lean](ProtogaLattice/Proofs/Compression/Akita/Fold/ResponseNonce.lean): Root fold-response and work nonce transport

`ProtogaLattice/Proofs/Compression/Akita/Frequency/`

* [Certificate.lean](ProtogaLattice/Proofs/Compression/Akita/Frequency/Certificate.lean): Integer certificates for the registered 64-coordinate Akita table
* [Product.lean](ProtogaLattice/Proofs/Compression/Akita/Frequency/Product.lean): Squared-norm bound from the terminal Akita frequency measurements

`ProtogaLattice/Proofs/Compression/Akita/Fresh/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Fresh/Coverage.lean): Coverage of direct-fresh commitment parameters

`ProtogaLattice/Proofs/Compression/Akita/Integer/`

* [Frame.lean](ProtogaLattice/Proofs/Compression/Akita/Integer/Frame.lean): Integer frame bounds for the terminal Akita frequency check

`ProtogaLattice/Proofs/Compression/Akita/Matrix/`

* [DenseAlphabet.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/DenseAlphabet.lean): The terminal signed-support encoding is injective in the v1 ring
* [SparseGroup.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/SparseGroup.lean): The 129-bit signed sparse challenges of the pinned Akita root groups
* [SupportMass.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/SupportMass.lean): Coefficient-route expansion factor for the recursive Akita shells

`ProtogaLattice/Proofs/Compression/Akita/Openings/`

* [CandidateBounds.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/CandidateBounds.lean): Coefficient bounds for the sparse recursive Akita sampler
* [FileNorm.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/FileNorm.lean): False field norm targets for the six registered opening routes
* [FilteredEnergy.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/FilteredEnergy.lean): Terminal energy bound from the frequency test on the decoded challenge

`ProtogaLattice/Proofs/Compression/Akita/Physical/`

* [BatchRoots.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/BatchRoots.lean): One-bit targets for the two terminal batching draws
* [DigitLayout.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/DigitLayout.lean): The physical response table and its linear weight in the cubic endpoint
* [Norm.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Norm.lean): Integer interpretation of direct physical squared norms
* [NormTrace.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/NormTrace.lean): Restoration of a false physical norm on the parsed Akita transcript
* [StageTwo.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/StageTwo.lean): Binding the two fused openings to the Stage 2 witness table
* [Sumcheck.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Sumcheck.lean): Soundness of the fused physical norm sumcheck
* [Terminal.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Terminal.lean): False physical norms in the terminal verifier transcript
* [TwoStage.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/TwoStage.lean): The sequential fused and cubic physical norm games

`ProtogaLattice/Proofs/Compression/Akita/Pool/`

* [Bytes.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Bytes.lean): Splitting a group message into fixed-width candidate codes

`ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/`

* [Cost.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/Cost.lean): Expected number of independent raw pool messages up to a retry cap
* [Table.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/Table.lean): Exact conditioning for a shared Akita group message

`ProtogaLattice/Proofs/Compression/Akita/Query/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Query/Coverage.lean): Coverage needed to charge a checked Akita root to adaptive uniform queries
* [MatchLimit.lean](ProtogaLattice/Proofs/Compression/Akita/Query/MatchLimit.lean): Exact matches against fixed Akita squeeze bytes
* [Transfer.lean](ProtogaLattice/Proofs/Compression/Akita/Query/Transfer.lean): One-step compressed-opening transfer with a coupled Akita query log

`ProtogaLattice/Proofs/Compression/Akita/Range/`

* [Completeness.lean](ProtogaLattice/Proofs/Compression/Akita/Range/Completeness.lean): Honest reports in the terminal integer norm game
* [Layers.lean](ProtogaLattice/Proofs/Compression/Akita/Range/Layers.lean): Sequential product and quartic games for terminal radix-64 digit checks

`ProtogaLattice/Proofs/Compression/Akita/Recursive/`

* [File.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/File.lean): The second signed response reached from a checked kind-15 file
* [Handoff.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Handoff.lean): Second recursive fold with a singleton coefficient-packed opening

`ProtogaLattice/Proofs/Compression/Akita/Recursive/Matrix/`

* [Setup.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Matrix/Setup.lean): Fixed public matrix for the level-one direct scan

`ProtogaLattice/Proofs/Compression/Akita/Recursive/Stages/`

* [StageOneVerifier.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Stages/StageOneVerifier.lean): Accepted first-child digit-range checks and the uniform interstage challenge

`ProtogaLattice/Proofs/Compression/Akita/Registered/`

* [Join.lean](ProtogaLattice/Proofs/Compression/Akita/Registered/Join.lean): Join of six-row Akita registered verification, terminal break witnesses, and checkpoint transfer
* [Radius.lean](ProtogaLattice/Proofs/Compression/Akita/Registered/Radius.lean): Comparison under the registered Akita terminal collision radius

`ProtogaLattice/Proofs/Compression/Akita/Relation/`

* [Binding.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Binding.lean): Distinguishing the four public image rows of the Akita root
* [Claim.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Claim.lean): The scalar of the registered Akita root relation
* [Density.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Density.lean): Batching the coefficients and rows of the Akita ring relation

`ProtogaLattice/Proofs/Compression/Akita/Root/`

* [HistoryLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Root/HistoryLoss.lean): False one-step histories after replaying Akita's root batch
* [OracleComparison.lean](ProtogaLattice/Proofs/Compression/Akita/Root/OracleComparison.lean): Comparing the deployed and uniform root squeeze on a cancellation event
* [PathLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Root/PathLoss.lean): False histories through 64 steps with replayed Akita root weights
* [Payload.lean](ProtogaLattice/Proofs/Compression/Akita/Root/Payload.lean): The first proof message in Akita's standard v1 root fold

`ProtogaLattice/Proofs/Compression/Akita/Setup/`

* [PrefixBinding.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/PrefixBinding.lean): Ordinary root setup binding with the seed-derived prefix
* [PrefixTableStream.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/PrefixTableStream.lean): Uniqueness of the SHAKE-derived setup opening
* [QueryTable.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/QueryTable.lean): Boolean setup table for the ordinary Stage 3 query
* [ScheduleCapacity.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/ScheduleCapacity.lean): Capacity of the six pinned key30 Akita rows for standard v1 kind-15 proofs

`ProtogaLattice/Proofs/Compression/Akita/StageOne/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageOne/Soundness.lean): The digit table and the accepted root Stage 1 transcript

`ProtogaLattice/Proofs/Compression/Akita/StageThree/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageThree/Soundness.lean): Soundness of the ordinary root setup product

`ProtogaLattice/Proofs/Compression/Akita/StageTwo/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageTwo/Soundness.lean): The witness behind the replayed Stage 2 range-image claim

`ProtogaLattice/Proofs/Compression/Akita/Tensor/`

* [Polynomial.lean](ProtogaLattice/Proofs/Compression/Akita/Tensor/Polynomial.lean): Individual degrees of the terminal source and extension factors

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/`

* [Receipts.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/Receipts.lean): Size of a complete terminal extraction certificate
* [Validation.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/Validation.lean): Checking evidence from terminal opening trees

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/Coverage.lean): Coverage and capacity loss for the first query of an authenticated terminal input
* [Search.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/Search.lean): Rewinding the forward query selected by an adaptive run’s accepted output

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/`

* [Capture.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Capture.lean): Replaying the selected five forks to return their actual proof bytes and receipts
* [Columns.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Columns.lean): Matrix openings from the five coordinate forks of an accepted terminal suffix
* [Comparison.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Comparison.lean): Comparing terminal columns recovered at different scalar paths
* [Evidence.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Evidence.lean): Computing matrix and evaluation openings or concrete collision witnesses from the replayed suffixes
* [Fork.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Fork.lean): Five accepting coordinate alternatives for a prover submitting terminal suffix bytes
* [Loss.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Loss.lean): Loss for five terminal openings with separate reachable-capacity and digest collision terms
* [Openings.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Openings.lean): Terminal matrix and evaluation openings with concrete prefix-collision evidence
* [Search.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Search.lean): Executable checkpoint replay and five-coordinate search on a prover's terminal suffix

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/`

* [Density.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/Density.lean): Terminal tensor extraction above the uniform density threshold
* [Experiment.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/Experiment.lean): Terminal source-block extraction from coordinate siblings
* [GroupDensity.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/GroupDensity.lean): Mixed terminal-tree extraction from accepting replies on a finite challenge grid
* [InverseCoverage.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/InverseCoverage.lean): Selecting and rewinding an authenticated Akita terminal input in the ideal permutation game

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Handoff/`

* [SwitchBinding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Handoff/SwitchBinding.lean): Binding the level-six terminal witness at the end of the ring switch

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/`

* [Pair.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/Pair.lean): Inverse-query loss for the accepted Akita terminal nonce pair
* [Support.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/Support.lean): Terminal challenge tuples reachable from a fixed transcript cursor

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Observation/`

* [Fork.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Observation/Fork.lean): Running a coordinate fork using the observed permutation as the only oracle

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/`

* [Binding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Binding.lean): Binding the terminal Akita response under fixed fold challenges
* [Interpolation.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Interpolation.lean): Backward interpolation on a checked terminal scalar tree
* [Reference.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Reference.lean): Terminal opening loss against a fixed reference family
* [Uniform.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Uniform.lean): Counting false terminal openings under independent uniform scalar challenges

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Physical/`

* [Weight.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Physical/Weight.lean): Direct physical-L2 weights in the level-six cubic output

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/`

* [Grinding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Grinding.lean): Nonce selection over a fixed set of fresh ideal permutation inputs
* [Oracle.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Oracle.lean): Checking the terminal challenge tuple through the same oracle as the prover
* [OrbitLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/OrbitLoss.lean): Probability of losing capacity freshness at a terminal group
* [Replay.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Replay.lean): Terminal group reader parameterized by its permutation step
* [Uniform.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Uniform.lean): Terminal group distribution after the work test in the ideal permutation model
* [Window.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Window.lean): Keccak rate bytes consumed by the terminal pool after the work nonces

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/`

* [Power.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/Power.lean): Inverting the terminal Akita challenge in the v1 negacyclic ring
* [RangeTree.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/RangeTree.lean): Range checks for the terminal radix-64 digits

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/`

* [Columns.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Columns.lean): The terminal incoming opening from two scalar trees
* [Comparison.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Comparison.lean): Comparing terminal Akita source blocks on the coefficient route
* [Energy.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Energy.lean): Euclidean radius of a cleared terminal comparison
* [Packing.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Packing.lean): Recovering the scalar evaluation from Akita’s packed terminal source blocks
* [SourceTable.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/SourceTable.lean): Terminal witness table from checked opening trees
* [WeightTable.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/WeightTable.lean): Boolean table for the terminal relation matrix and trace weight

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/`

* [Absorption.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/Absorption.lean): The position, E prefix and digest absorbed before the terminal permutation input
* [ChallengeBounds.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/ChallengeBounds.lean): Unit differences for distinct terminal challenges decoded from the Akita transcript

`ProtogaLattice/Proofs/Compression/Akita/Transcript/`

* [AbsorbedWords.lean](ProtogaLattice/Proofs/Compression/Akita/Transcript/AbsorbedWords.lean): Binding a word sequence overwritten into the native terminal Keccak cursor

`ProtogaLattice/Proofs/Compression/Algebra/`

* [Batch.lean](ProtogaLattice/Proofs/Compression/Algebra/Batch.lean): The batch of the ring equations and of the public input of the claims
* [Point.lean](ProtogaLattice/Proofs/Compression/Algebra/Point.lean): The two points of the key polynomial
* [Ring.lean](ProtogaLattice/Proofs/Compression/Algebra/Ring.lean): Ring equations of `R[X]/(X^D + 1)` read at a point

`ProtogaLattice/Proofs/Compression/Argument/`

* [Rounds.lean](ProtogaLattice/Proofs/Compression/Argument/Rounds.lean): Sum-checks on the decoded kind-15 argument

`ProtogaLattice/Proofs/Compression/Commit/`

* [Ajtai.lean](ProtogaLattice/Proofs/Compression/Commit/Ajtai.lean): The commitment of the committed game as a function, and binding with the norm bound
* [AlignedLift.lean](ProtogaLattice/Proofs/Compression/Commit/AlignedLift.lean): The lift, split: the path across a map of the trees, and the order of extraction
* [Checkpoints.lean](ProtogaLattice/Proofs/Compression/Commit/Checkpoints.lean): A protocol with a bounded number of later commitments, and what explains an accepted path
* [CodableProtocol.lean](ProtogaLattice/Proofs/Compression/Commit/CodableProtocol.lean): When the committed game of a protocol has a codec
* [Composition.lean](ProtogaLattice/Proofs/Compression/Commit/Composition.lean): From the table game to the final verifier: the lift and the composition
* [Embed.lean](ProtogaLattice/Proofs/Compression/Commit/Embed.lean): A prover of one game as a prover of another, along a map of the trees
* [Extraction.lean](ProtogaLattice/Proofs/Compression/Commit/Extraction.lean): The assumption on the opening argument: one named rewinding strategy, with the kernel term
* [FinalVerifier.lean](ProtogaLattice/Proofs/Compression/Commit/FinalVerifier.lean): The final verifier of a committed protocol, and its Fiat-Shamir step
* [PublicGame.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGame.lean): Games with public messages over hidden tables, as committed protocols
* [PublicGameEmb.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGameEmb.lean): The committed protocol of a game with public messages, mapped into the game
* [PublicGameReads.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGameReads.lean): The committed protocol of a game with public messages: its messages are its tables
* [Rejecting.lean](ProtogaLattice/Proofs/Compression/Commit/Rejecting.lean): A committed game that accepts nothing: the four statements hold at errors 0
* [Rewind.lean](ProtogaLattice/Proofs/Compression/Commit/Rewind.lean): Rewinding access to a state-restoration prover
* [TableReader.lean](ProtogaLattice/Proofs/Compression/Commit/TableReader.lean): An opening argument that reads the tables off the commitments
* [TwoCheckpoint.lean](ProtogaLattice/Proofs/Compression/Commit/TwoCheckpoint.lean): The opening argument with a second commitment after the first coins: an extension, assumed

`ProtogaLattice/Proofs/Compression/Files/`

* [Budget.lean](ProtogaLattice/Proofs/Compression/Files/Budget.lean): Output budgets for registered kind-15 files
* [History.lean](ProtogaLattice/Proofs/Compression/Files/History.lean): Reverse extraction for a registered compressed v1 run

`ProtogaLattice/Proofs/Compression/Fresh/Direct/`

* [AccRegisterBatch.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/AccRegisterBatch.lean): The batch of a register with a first table: a member of linear claims
* [Assignment.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Assignment.lean): Direct-assignment fresh-only compression under a fixed witness
* [CompactCompression.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactCompression.lean): Compression and extraction for compact folding histories
* [CompactDirect.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactDirect.lean): Direct one-step witnesses bound to the compact public state
* [CompactLane.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactLane.lean): Recursive verification and history extraction with the compact accumulator
* [CompactRegistered.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean): Compact and v1 witnesses for a registered lane
* [Complete.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Complete.lean): Completeness of the direct fresh game as a game
* [Composition.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Composition.lean): Joint extraction from batched direct-assignment sum-checks
* [CubeCells.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeCells.lean): Cube cells: a table that holds the cubes of a table that clears a batch
* [CubeLayout.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeLayout.lean): A sparse layout of cube cells
* [CubeRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeRows.lean): Cube cells: rows of degree three for a batch whose rows hold a seventh power
* [CubedAccRegister.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedAccRegister.lean): The batch of the register with a first table, with cubes of both kinds of value
* [CubedBundle.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedBundle.lean): The bundled sum of a CCS with a table of cubes
* [CubedRegister.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedRegister.lean): The batches of the register with cube members
* [EqTieRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/EqTieRows.lean): Tie rows: a committed table of `eq(τ, ·)` for a committed point `τ`
* [Joint.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Joint.lean): Joint application and memory at the direct one-step checkpoint
* [PairMain.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairMain.lean): The scalar main sum-check on two committed tables
* [PairMasked.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairMasked.lean): The main sum-check on two committed tables with weights set to zero on cells of the first
* [PairPath.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairPath.lean): The main sum-check on two committed tables along a path, and weights over aligned blocks
* [RegisterBatch.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisterBatch.lean): The batch of a register: two shared lanes, a lane of rows and a clear check
* [RegisterCubeCells.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisterCubeCells.lean): The cube cells of the register's batch
* [RegisteredLanes.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredLanes.lean): Joint direct-assignment extraction for any number of registered lanes
* [RegisteredRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredRows.lean): Direct-assignment rows for any number of registered lanes
* [SeventhCount.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SeventhCount.lean): The rows of a compiled circuit with a seventh power
* [SharedClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaim.lean): One sum-check for a direct batch and a side claim
* [SharedClaimComplete.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimComplete.lean): Completeness of the one sum-check for a direct batch and a side claim
* [SharedClaimEnds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimEnds.lean): The shared sum-check's public result has a point of the table's length
* [SharedClaimPlan.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimPlan.lean): The honest prover's messages in the one sum-check for a direct batch and a side claim
* [SharedClaimPublic.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimPublic.lean): The shared sum-check as a game with public messages
* [SharedLane.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedLane.lean): A shared lane: every slot of one CCS as one lane of the direct fresh game
* [SharedLaneForm.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedLaneForm.lean): The shared lane's forms: what the verifier evaluates
* [SharedTable.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedTable.lean): The shared sum-check reads its table below `2^w` alone
* [SolvedAffine.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedAffine.lean): Functions of the named values that are affine in some of them
* [SolvedClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaim.lean): One sum-check for a direct batch and a side claim, with named values left out of the message
* [SolvedClaimEnds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaimEnds.lean): The public result of the game on two committed tables has a point of the tables' length
* [SolvedClaimPublic.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaimPublic.lean): The sum-check in two phases with values left out, as a game with public messages
* [SolvedPath.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedPath.lean): The messages and the challenges of a path of the game that leaves values out
* [SolvedTable.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedTable.lean): The game with values left out reads its tables below `2^w` alone
* [SplitClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitClaim.lean): One sum-check for a direct batch and a side claim, with a shorter encoding past the side claim
* [SplitEqRounds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitEqRounds.lean): A sum with two half tables has rounds of one degree more than its combination
* [SplitEqSums.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitEqSums.lean): The sums that read a committed point through two tied trees
* [TieRowsLeaves.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TieRowsLeaves.lean): The rows of a batch extended by tie members read no lane of a member without rows
* [TowerCubeRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TowerCubeRows.lean): Cube rows over a quadratic extension, in the coordinates of the base field
* [TowerTieRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TowerTieRows.lean): Tie rows over `E` for a tree of values of a quadratic extension

`ProtogaLattice/Proofs/Compression/Game/`

* [BitCode.lean](ProtogaLattice/Proofs/Compression/Game/BitCode.lean): Fixed-width bit codes of messages that may hold tables
* [CanonicalCodes.lean](ProtogaLattice/Proofs/Compression/Game/CanonicalCodes.lean): Canonical codes of a game's views and moves, from a code at each node
* [CodedSumCheck.lean](ProtogaLattice/Proofs/Compression/Game/CodedSumCheck.lean): A sum-check whose round messages are encoded
* [CoinRestorer.lean](ProtogaLattice/Proofs/Compression/Game/CoinRestorer.lean): A state-restoration prover with coins of its own
* [Completeness.lean](ProtogaLattice/Proofs/Compression/Game/Completeness.lean): Perfect completeness of finite public-coin verifier games
* [CompletenessError.lean](ProtogaLattice/Proofs/Compression/Game/CompletenessError.lean): Completeness of a public-coin game with an error
* [CoordinateClaim.lean](ProtogaLattice/Proofs/Compression/Game/CoordinateClaim.lean): An evaluation claim over an extension field on the coordinate tables over the base field
* [DrawRuns.lean](ProtogaLattice/Proofs/Compression/Game/DrawRuns.lean): Runs of draws in composed games
* [EnsureEnds.lean](ProtogaLattice/Proofs/Compression/Game/EnsureEnds.lean): What an accepted game says of the prover's messages
* [ExtraDraws.lean](ProtogaLattice/Proofs/Compression/Game/ExtraDraws.lean): The value of a game, and of its state-restoration experiment
* [FaithfulCodes.lean](ProtogaLattice/Proofs/Compression/Game/FaithfulCodes.lean): Codes that read every prover within a bound, and codes that leave results out
* [HonestReplay.lean](ProtogaLattice/Proofs/Compression/Game/HonestReplay.lean): An honest prover on a challenge table that names kept positions alone
* [HonestRestore.lean](ProtogaLattice/Proofs/Compression/Game/HonestRestore.lean): A prover that can ensure an end gives a run with legal positions
* [HonestRestoreWithin.lean](ProtogaLattice/Proofs/Compression/Game/HonestRestoreWithin.lean): The honest run with a stated number of restorations
* [NamedRestoration.lean](ProtogaLattice/Proofs/Compression/Game/NamedRestoration.lean): A state-restoration prover with its positions as data
* [OpeningKnowledge.lean](ProtogaLattice/Proofs/Compression/Game/OpeningKnowledge.lean): Transfer of event probabilities under opening knowledge
* [OracleExperiment.lean](ProtogaLattice/Proofs/Compression/Game/OracleExperiment.lean): A prover with an oracle against a public-coin game, over the oracle and the coins
* [Path.lean](ProtogaLattice/Proofs/Compression/Game/Path.lean): The paths of a game to its end
* [Plan.lean](ProtogaLattice/Proofs/Compression/Game/Plan.lean): A winning plan as an object, and the honest prover that plays it
* [Relabel.lean](ProtogaLattice/Proofs/Compression/Game/Relabel.lean): A prover with its messages relabelled
* [RestorationDrawBudget.lean](ProtogaLattice/Proofs/Compression/Game/RestorationDrawBudget.lean): Minimum oracle queries for an accepted restoration path
* [RestorerAfter.lean](ProtogaLattice/Proofs/Compression/Game/RestorerAfter.lean): One prover from a family of provers and a value that queries compute
* [RestorerAlong.lean](ProtogaLattice/Proofs/Compression/Game/RestorerAlong.lean): The machine that prints a prover prints the prover mapped along a map of the trees
* [RestorerKept.lean](ProtogaLattice/Proofs/Compression/Game/RestorerKept.lean): A prover that names only the positions that acceptance needs loses nothing
* [RestorerMachine.lean](ProtogaLattice/Proofs/Compression/Game/RestorerMachine.lean): A state-restoration prover that a machine within a profile prints
* [RestorerPull.lean](ProtogaLattice/Proofs/Compression/Game/RestorerPull.lean): A machine that prints the mapped family prints the family at the codes read through the map
* [SeededCoins.lean](ProtogaLattice/Proofs/Compression/Game/SeededCoins.lean): A seeded bound for a class of families of provers with coins
* [SizedProver.lean](ProtogaLattice/Proofs/Compression/Game/SizedProver.lean): Sized provers at the canonical codes
* [SubfieldSumCheck.lean](ProtogaLattice/Proofs/Compression/Game/SubfieldSumCheck.lean): A sum-check with challenges in a subfield
* [SumCheck.lean](ProtogaLattice/Proofs/Compression/Game/SumCheck.lean): A sum-check as a game

`ProtogaLattice/Proofs/Compression/Heterogeneous/`

* [Frame.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Frame.lean): A frame of any number of lane circuits and their joint one-step evidence
* [FrameCreate.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/FrameCreate.lean): Akita transfer for a create proof on any lane frame
* [Fresh.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Fresh.lean): Joint one-step extraction on heterogeneous lane circuits

`ProtogaLattice/Proofs/Compression/History/`

* [Joint.lean](ProtogaLattice/Proofs/Compression/History/Joint.lean): Registered joint statements for kind-15 proof files
* [JointBinding.lean](ProtogaLattice/Proofs/Compression/History/JointBinding.lean): DR-041. Comparing certified extractions at a fixed registered lane prefix
* [JointKnowledge.lean](ProtogaLattice/Proofs/Compression/History/JointKnowledge.lean): Joint extraction and soundness across the registered lanes
* [JointRegistration.lean](ProtogaLattice/Proofs/Compression/History/JointRegistration.lean): Registration of the DR-041 circuit at the compressed verifier
* [Loss.lean](ProtogaLattice/Proofs/Compression/History/Loss.lean): Certified evidence for a false registered history
* [Search.lean](ProtogaLattice/Proofs/Compression/History/Search.lean): Computing the real false-history event for a registered compressed verifier
* [Transfer.lean](ProtogaLattice/Proofs/Compression/History/Transfer.lean): Transferring multistep compressed history bounds to a reference verifier

`ProtogaLattice/Proofs/Compression/Lib/`

* [Combination.lean](ProtogaLattice/Proofs/Compression/Lib/Combination.lean): The round polynomials of a polynomial combination of tables
* [Cube.lean](ProtogaLattice/Proofs/Compression/Lib/Cube.lean): Sums over the Boolean cube and multilinear extensions
* [Density.lean](ProtogaLattice/Proofs/Compression/Lib/Density.lean): Densities of sets of challenges
* [FactoredRound.lean](ProtogaLattice/Proofs/Compression/Lib/FactoredRound.lean): Sum-check rounds with a known equality factor
* [LogUp.lean](ProtogaLattice/Proofs/Compression/Lib/LogUp.lean): The logUp lookup and its bad challenges
* [Roots.lean](ProtogaLattice/Proofs/Compression/Lib/Roots.lean): Roots of univariate polynomials
* [SumCheck.lean](ProtogaLattice/Proofs/Compression/Lib/SumCheck.lean): One sum-check round: its polynomial, its check and the true rounds

`ProtogaLattice/Proofs/Compression/Opening/`

* [ByteVerifier.lean](ProtogaLattice/Proofs/Compression/Opening/ByteVerifier.lean): The final verifier of the two-slot direct close on bytes, and its conditional bound
* [FinalProof.lean](ProtogaLattice/Proofs/Compression/Opening/FinalProof.lean): The bytes of the final proof of the two-slot direct close
* [IdealLeaves.lean](ProtogaLattice/Proofs/Compression/Opening/IdealLeaves.lean): A game that returns its own path, and the compiled verifier of a family of games of one shape
* [IdealPermutation.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutation.lean): The outer transcript of the verifier with two transcripts over a uniform permutation
* [IdealPermutationAdvice.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutationAdvice.lean): The ideal-permutation model: knowledge of the committed tables, and advice
* [IdealPermutationRow.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutationRow.lean): The final verifier on bytes in the ideal-permutation model
* [Instance.lean](ProtogaLattice/Proofs/Compression/Opening/Instance.lean): The parameters of the final verifier from the opening verifier's objects
* [Keccak.lean](ProtogaLattice/Proofs/Compression/Opening/Keccak.lean): The opening verifier's transcript: Keccak in overwrite mode
* [StageOne.lean](ProtogaLattice/Proofs/Compression/Opening/StageOne.lean): The opening verifier's digit-range check (Stage 1) on decoded items and challenges
* [StageOneBound.lean](ProtogaLattice/Proofs/Compression/Opening/StageOneBound.lean): The bad challenges of a Stage 1 round
* [Stream.lean](ProtogaLattice/Proofs/Compression/Opening/Stream.lean): The byte format of an opening proof, for any schedule row
* [Transcripts.lean](ProtogaLattice/Proofs/Compression/Opening/Transcripts.lean): The Fiat-Shamir step of a verifier with two transcripts
* [Verifier.lean](ProtogaLattice/Proofs/Compression/Opening/Verifier.lean): The opening verifier as a list of steps: its game, its replay from bytes, and grinding

`ProtogaLattice/Proofs/Compression/Opening/Pinned/`

* [OneAccumulator.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/OneAccumulator.lean): The pinned opening row of the map with one table of `2^25` with one accumulator
* [OneBlock.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/OneBlock.lean): The pinned opening row of the map with one table of `2^26` with both accumulators
* [Rows.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Rows.lean): The three pinned opening rows as values of `OpeningInstance.Row`
* [Runs.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Runs.lean): The runs of draws of the committed game at a row whose opening starts with an item
* [Steps.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Steps.lean): The words of a pinned opening row
* [TwoTables.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/TwoTables.lean): The pinned opening row of the map with two tables of `2^25`

`ProtogaLattice/Proofs/Compression/Transcript/`

* [QueryFloor.lean](ProtogaLattice/Proofs/Compression/Transcript/QueryFloor.lean): Draw counts on accepting compressed verifier paths
* [Statement.lean](ProtogaLattice/Proofs/Compression/Transcript/Statement.lean): Registered run words in the kind-15 transcript
* [Total.lean](ProtogaLattice/Proofs/Compression/Transcript/Total.lean): The kind-15 squeeze stream supplies every typed challenge

`ProtogaLattice/Proofs/Compression/Transfer/`

* [AdmittedTransfer.lean](ProtogaLattice/Proofs/Compression/Transfer/AdmittedTransfer.lean): Admitted strategies for compressed opening transfer (DR-028 §7)
* [OpeningTransfer.lean](ProtogaLattice/Proofs/Compression/Transfer/OpeningTransfer.lean): Transferring a verified run statement through coupled opening tapes (DR-028 §7)
* [SeededCheckpoint.lean](ProtogaLattice/Proofs/Compression/Transfer/SeededCheckpoint.lean): Checkpoint-coupling transfer and AkitaKnowledge discharge over key30 breaks
* [Support.lean](ProtogaLattice/Proofs/Compression/Transfer/Support.lean): Pointwise consequences of compressed opening transfer at a registered setup

`ProtogaLattice/Proofs/Compression/Transfer/OneStep/`

* [Loss.lean](ProtogaLattice/Proofs/Compression/Transfer/OneStep/Loss.lean): False histories for a one-step registered compressed run
* [Transfer.lean](ProtogaLattice/Proofs/Compression/Transfer/OneStep/Transfer.lean): Fixed-setup opening transfer for a one-step kind-15 run

`ProtogaLattice/Proofs/Compression/Transfer/Statement/`

* [Transfer.lean](ProtogaLattice/Proofs/Compression/Transfer/Statement/Transfer.lean): Fixed-statement transfer from the real acceptance and ideal recovery probabilities

`ProtogaLattice/Proofs/Compression/Verifier/`

* [Bad.lean](ProtogaLattice/Proofs/Compression/Verifier/Bad.lean): The bad sets of the verifier's draws and their densities
* [Bound.lean](ProtogaLattice/Proofs/Compression/Verifier/Bound.lean): The soundness bound of the verifier game
* [Complete.lean](ProtogaLattice/Proofs/Compression/Verifier/Complete.lean): Completeness of the verifier at the level of the claims
* [GameComplete.lean](ProtogaLattice/Proofs/Compression/Verifier/GameComplete.lean): Completeness of the compression verifier as a game
* [Run.lean](ProtogaLattice/Proofs/Compression/Verifier/Run.lean): The bound of one interactive run of the verifier game
* [Sound.lean](ProtogaLattice/Proofs/Compression/Verifier/Sound.lean): Soundness of the verifier game on the paths that avoid the bad sets
* [Sum.lean](ProtogaLattice/Proofs/Compression/Verifier/Sum.lean): The sum of the first sum-check against the claimed sum

`ProtogaLattice/Proofs/Cost/`

* [SeededWork.lean](ProtogaLattice/Proofs/Cost/SeededWork.lean): Least work at a requested success probability over a 32-byte setup seed
* [Update.lean](ProtogaLattice/Proofs/Cost/Update.lean): Affine time for a complete encoded v1 prefix update

`ProtogaLattice/Proofs/Cost/Update/`

* [Affine.lean](ProtogaLattice/Proofs/Cost/Update/Affine.lean): Composition of affine-time update machines
* [Circuit.lean](ProtogaLattice/Proofs/Cost/Update/Circuit.lean): Recovering the normalized CCS from an update coefficient table
* [Coefficient.lean](ProtogaLattice/Proofs/Cost/Update/Coefficient.lean): Affine evaluation of sparse coefficients on the original update request
* [Count.lean](ProtogaLattice/Proofs/Cost/Update/Count.lean): Affine parsing of counted application row records
* [Digest.lean](ProtogaLattice/Proofs/Cost/Update/Digest.lean): Recovering the original v1 parameter digest across column exponents
* [Snapshot.lean](ProtogaLattice/Proofs/Cost/Update/Snapshot.lean): Affine preprocessing of a complete clear-prefix update
* [Suffix.lean](ProtogaLattice/Proofs/Cost/Update/Suffix.lean): Affine extraction of the suffix after the application rows
* [Table.lean](ProtogaLattice/Proofs/Cost/Update/Table.lean): Fixed coordinate tables for the sparse row coefficients

`ProtogaLattice/Proofs/FPrime/`

* [Size.lean](ProtogaLattice/Proofs/FPrime/Size.lean): `F'` over the step on the lane cube: its size
* [Transition.lean](ProtogaLattice/Proofs/FPrime/Transition.lean): Soundness and completeness of the lane F′ circuit
* [V1.lean](ProtogaLattice/Proofs/FPrime/V1.lean): `F'` on the lane cube at v1

`ProtogaLattice/Proofs/FPrime/Stack/`

* [Size.lean](ProtogaLattice/Proofs/FPrime/Stack/Size.lean): The sizes of `F'`'s scalings, guard and state hash

`ProtogaLattice/Proofs/FPrime/TwoSlot/`

* [AccVerifierComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierComplete.lean): Completeness of the compiled verifier's circuit
* [AccVerifierMath.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierMath.lean): The decision's formulas are the specification's decision
* [AccVerifierRead.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierRead.lean): What an assignment names for the compiled verifier's circuit
* [AccVerifierSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierSound.lean): Soundness of the compiled verifier's circuit
* [AccVerifierTag.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierTag.lean): The compiled verifier's circuit with its capacity on forms
* [CloseLane.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLane.lean): Soundness and completeness of the closing lane of variant R
* [CloseLaneScheme.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLaneScheme.lean): The closing lane's predicates in the hashes of variant R
* [CloseLaneSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLaneSize.lean): The size of the closing lane of variant R
* [Complete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Complete.lean): Completeness of the two-slot step circuits for their layouts
* [RStepCert.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepCert.lean): The two kinds' updates fill their columns
* [RStepComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepComplete.lean): Completeness of the step circuits of variant R for their layouts
* [RStepExplicit.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepExplicit.lean): The step circuits of variant R are complete for layouts that are given the certificate
* [RStepFill.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepFill.lean): The prover's assignment of a step circuit of variant R
* [RStepGadgets.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepGadgets.lean): The meaning of the parts of variant R's step circuit
* [RStepIdealComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealComplete.lean): Completeness of the ideal step circuits of variant R for their layouts
* [RStepIdealSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealSize.lean): The size of the ideal refresh update of variant R
* [RStepIdealSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealSound.lean): Soundness of the ideal step circuits of variant R for their layouts
* [RStepPre.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepPre.lean): The precondition of variant R's step circuit
* [RStepRead.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepRead.lean): A layout of variant R reads back what it writes
* [RStepSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepSize.lean): The size of the step circuits of variant R
* [RStepSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepSound.lean): Soundness of the step circuits of variant R for their layouts
* [Ranged.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Ranged.lean): The step circuits' layouts read depths below `q`
* [RefreshSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RefreshSize.lean): The refresh step circuit: its size
* [Size.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Size.lean): The two-slot step circuit: its size
* [Transition.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Transition.lean): Soundness and completeness of the two-slot step circuit over a fold verifier
* [V1.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/V1.lean): The two-slot step circuits on a span layout, and the light one at v1
* [V1Gadgets.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/V1Gadgets.lean): Both two-slot step circuits at v1, with the light and the refresh fold verifier

`ProtogaLattice/Proofs/Folding/Boot/`

* [Basis.lean](ProtogaLattice/Proofs/Folding/Boot/Basis.lean): PGL-Boot with the quotient part sent in a basis
* [Extract.lean](ProtogaLattice/Proofs/Folding/Boot/Extract.lean): PGL-Boot: extraction by rewinding, with MSIS binding and explicit bounds
* [Homog.lean](ProtogaLattice/Proofs/Folding/Boot/Homog.lean): PGL-Boot on the homogenized accumulator of DR-001
* [HomogExtract.lean](ProtogaLattice/Proofs/Folding/Boot/HomogExtract.lean): PGL-Boot on the homogenized accumulator: extraction by rewinding

`ProtogaLattice/Proofs/Folding/DigitReset/`

* [Decider.lean](ProtogaLattice/Proofs/Folding/DigitReset/Decider.lean): The executable lane decision before and after a checked refresh
* [Rebase.lean](ProtogaLattice/Proofs/Folding/DigitReset/Rebase.lean): Deriving and mixing the digit commitments and lane equations

`ProtogaLattice/Proofs/Folding/Lane/`

* [Bind.lean](ProtogaLattice/Proofs/Folding/Lane/Bind.lean): DR-030: the step on the lane cube by the binding route
* [Chain.lean](ProtogaLattice/Proofs/Folding/Lane/Chain.lean): DR-030: the run on the lane cube, extraction backwards over its folds
* [Count.lean](ProtogaLattice/Proofs/Folding/Lane/Count.lean): DR-030: the stacked front end on the lane cube, on fixed openings, counted
* [Layout.lean](ProtogaLattice/Proofs/Folding/Lane/Layout.lean): DR-030: the hybrid layout, a witness's lanes decoded into its columns
* [PairDensity.lean](ProtogaLattice/Proofs/Folding/Lane/PairDensity.lean): Density of collision witnesses after selecting a pair of accepting final challenges
* [Refresh.lean](ProtogaLattice/Proofs/Folding/Lane/Refresh.lean): The refresh front end on the lane cube, on fixed openings, counted
* [RefreshStep.lean](ProtogaLattice/Proofs/Folding/Lane/RefreshStep.lean): The refresh step on the lane cube: extraction from a star
* [RefreshTree.lean](ProtogaLattice/Proofs/Folding/Lane/RefreshTree.lean): The refresh front end on the lane cube: soundness on trees
* [TwoSlotChain.lean](ProtogaLattice/Proofs/Folding/Lane/TwoSlotChain.lean): The two-slot run on the lane cube: extraction backwards over light and refresh folds
* [TwoSlotChainHonest.lean](ProtogaLattice/Proofs/Folding/Lane/TwoSlotChainHonest.lean): The two-slot run on the lane cube: the honest prover's tree, accepted

`ProtogaLattice/Proofs/Folding/Lane/Extraction/`

* [FoldEvidence.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/FoldEvidence.lean): Explicit evidence-branch budgets for the v1 extraction games

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/`

* [Binding.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Binding.lean): The capped public-coin binding extractor on the seed-dependent v1 lane
* [BoundedInputs.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/BoundedInputs.lean): Maximum framed input and agreement on the original public-coin experiment
* [Candidate.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Candidate.lean): Computing one collision candidate from the cached rewind pair and one fresh transcript
* [CompactBound.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/CompactBound.lean): Table-free public-coin fold extractor bounds over the sequential scan
* [Cycle.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Cycle.lean): Rewinding the v1 final challenge in cyclic base-five order
* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Extraction.lean): Witness extraction using the original v1 public-coin interaction
* [Game.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Game.lean): The public-coin v1 lane extraction experiment
* [OutputWidth.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/OutputWidth.lean): Bit lengths of the canonical short extractor outputs
* [PathIndex.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/PathIndex.lean): Mixed-radix enumeration of the v1 public paths in transcript order
* [ReplayTime.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/ReplayTime.lean): Machine transitions for replaying the admitted prover on variable public paths
* [Sampling.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Sampling.lean): Finite bit sampling of public-coin paths and rewind randomness
* [TapeSize.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/TapeSize.lean): Randomness required by the full private-tape representation of the v1 rewind
* [TranscriptReplay.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/TranscriptReplay.lean): Checking v1 public-coin paths and reading retry candidates through the admitted replay machine

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/`

* [Cost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/Cost.lean): Resource-bounded extraction for the original single-function public-coin fold
* [Machine.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/Machine.lean): A charged finite-control implementation of the short public-coin extractor

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/`

* [Blocks.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Blocks.lean): Short private tapes for hitting dense sets of alternative v1 public paths
* [Density.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Density.lean): A short-tape retry bound for collisions against the v1 extracted openings
* [Mean.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Mean.lean): Expected retry probes on the original public paths
* [QueryCost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/QueryCost.lean): Expected query count for one v1 retry block on sampled private bits

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/`

* [Time.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/Time.lean): Per-input and mean transition bounds for the interactive extractor's prover calls
* [Trace.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/Trace.lean): Ordered transcript queries of the sequential v1 scan

`ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/`

* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/Extraction.lean): Replaying the public-coin v1 fold with short private randomness
* [ExtractionBound.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/ExtractionBound.lean): Loss of the short-tape extractor in the original v1 experiment
* [QueryCost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/QueryCost.lean): Candidate probes of the guarded short-tape v1 extractor
* [Scan.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/Scan.lean): Sequential transcript reads in the v1 extractor

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/`

* [Cutoff.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/Cutoff.lean): Setup-specific wire length caps for singleton v1 fold claims
* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/Extraction.lean): Pointwise extraction from fixed-setup A1 for admitted singleton claims

`ProtogaLattice/Proofs/Folding/Lane/Prover/`

* [Cost.lean](ProtogaLattice/Proofs/Folding/Lane/Prover/Cost.lean): The honest fold prover on its complete wire input and output

`ProtogaLattice/Proofs/Folding/Merged/`

* [Batch.lean](ProtogaLattice/Proofs/Folding/Merged/Batch.lean): DR-015: the accumulator's equation as a cube sum
* [Count.lean](ProtogaLattice/Proofs/Folding/Merged/Count.lean): DR-015's merged front end on fixed openings, counted
* [Extractor.lean](ProtogaLattice/Proofs/Folding/Merged/Extractor.lean): The binding route's extractor for a step whose accepted outputs are affine openings
* [Fold.lean](ProtogaLattice/Proofs/Folding/Merged/Fold.lean): DR-015: DR-001's fold at degree `1` on the claim rows at a point, with `σ`

`ProtogaLattice/Proofs/Folding/Merged/Computation/`

* [RangeBound.lean](ProtogaLattice/Proofs/Folding/Merged/Computation/RangeBound.lean): DR-015's merged sum-check: the coefficient rounds after round 0, in integers and lazy sums

`ProtogaLattice/Proofs/Folding/PGLFold/`

* [Cheat.lean](ProtogaLattice/Proofs/Folding/PGLFold/Cheat.lean): PGL-Fold with `y_0 ← 1`: the verifier's equation holds for every input (ERR-PGL-003)
* [Complete.lean](ProtogaLattice/Proofs/Folding/PGLFold/Complete.lean): PGL-Fold: the honest prover of Figure 2 and completeness
* [Extract.lean](ProtogaLattice/Proofs/Folding/PGLFold/Extract.lean): PGL-Fold: D.4's extraction of the commitments, with MSIS binding and explicit bounds
* [RewindShape.lean](ProtogaLattice/Proofs/Folding/PGLFold/RewindShape.lean): The rewinding bounds use no inverse
* [Seed.lean](ProtogaLattice/Proofs/Folding/PGLFold/Seed.lean): D.4's (α, δ) step: identifying the coefficients of `∑_i pow_i(β + α δ⃗) v_i`

`ProtogaLattice/Proofs/Folding/Range/`

* [Coeff.lean](ProtogaLattice/Proofs/Folding/Range/Coeff.lean): DR-003: Π_NC through the Neo embedding, as a folding range proof
* [Count.lean](ProtogaLattice/Proofs/Folding/Range/Count.lean): Π_NC's zero-sets on a fixed witness, counted
* [Embed.lean](ProtogaLattice/Proofs/Folding/Range/Embed.lean): DR-003: Π_NC's field claims as ring claims (the Neo embedding)
* [NC.lean](ProtogaLattice/Proofs/Folding/Range/NC.lean): Π_NC, the norm check of Neo/SuperNeo, as a reduction `Ξ_norm → Ξ_eval`
* [Nega.lean](ProtogaLattice/Proofs/Folding/Range/Nega.lean): DR-003's range proof over `ℤ_q[X]/(X^N + 1)`
* [Tree.lean](ProtogaLattice/Proofs/Folding/Range/Tree.lean): Π_NC on a tree of transcripts

`ProtogaLattice/Proofs/Folding/SlackFold/`

* [Count.lean](ProtogaLattice/Proofs/Folding/SlackFold/Count.lean): DR-001's fold at `k = 1` on a fixed opening: the `(δ, α)` step counted, and the binding break
* [Extract.lean](ProtogaLattice/Proofs/Folding/SlackFold/Extract.lean): DR-001 item 7: extraction by rewinding, with MSIS binding and explicit bounds
* [Tree.lean](ProtogaLattice/Proofs/Folding/SlackFold/Tree.lean): DR-001's fold: special soundness on trees of transcripts

`ProtogaLattice/Proofs/Folding/Stack/`

* [Bind.lean](ProtogaLattice/Proofs/Folding/Stack/Bind.lean): The stacked step by the binding route: the counting core and the extractor
* [Chain.lean](ProtogaLattice/Proofs/Folding/Stack/Chain.lean): The stacked step's run: extraction backwards over stacked folds
* [Count.lean](ProtogaLattice/Proofs/Folding/Stack/Count.lean): The stacked front end on fixed openings, counted
* [Reads.lean](ProtogaLattice/Proofs/Folding/Stack/Reads.lean): The stacked step's readings: the values the merged verifier reads, stacked into one claim

`ProtogaLattice/Proofs/Folding/TwoSlot/`

* [Bound.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Bound.lean): Cost of materializing the view and its equivalence to the recovered openings
* [Comparison.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Comparison.lean): Comparing the local reader with one reference answer per stage
* [Coverage.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Coverage.lean): Trace coverage for a two-slot prover: the open obligation and its limits
* [CoverageLoss.lean](ProtogaLattice/Proofs/Folding/TwoSlot/CoverageLoss.lean): The reverse walk's loss under trace coverage
* [Lane.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Lane.lean): Connection of the reader to the executable lane step
* [OpenedCoverage.lean](ProtogaLattice/Proofs/Folding/TwoSlot/OpenedCoverage.lean): Trace coverage for a verifier that checks the terminal slot witnesses
* [Predecessor.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Predecessor.lean): Light subtraction and weighted refresh recomposition
* [Products.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Products.lean): Fixed-width budget for v1 ring products and list traversal
* [Reference.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Reference.lean): One-fold reference distributions under HyperNova Assumption 1
* [Restore.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Restore.lean): Restoring the selected slot during a reverse walk and its read budget
* [ScheduleEnforced.lean](ProtogaLattice/Proofs/Folding/TwoSlot/ScheduleEnforced.lean): The two-slot scheme's verifier on frames enforces the deterministic schedule
* [SchedulePending.lean](ProtogaLattice/Proofs/Folding/TwoSlot/SchedulePending.lean): A refresh fold certifies exactly `cap + 1` pending instances
* [Uniform.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Uniform.lean): Uniform laws on finite tapes and their marginals
* [Walk.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Walk.lean): History reconstruction with a fixed view and local reader costs
* [Work.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Work.lean): Structural work of the concrete reader at fixed key dimensions

`ProtogaLattice/Proofs/Folding/V1/`

* [BootRepair.lean](ProtogaLattice/Proofs/Folding/V1/BootRepair.lean): PGL-Boot with tight digits: reconstruction without rewinding
* [Chain.lean](ProtogaLattice/Proofs/Folding/V1/Chain.lean): Extraction backwards over a schedule
* [Gated.lean](ProtogaLattice/Proofs/Folding/V1/Gated.lean): Π_NC on the selector-gated constraint system
* [HonestChain.lean](ProtogaLattice/Proofs/Folding/V1/HonestChain.lean): The honest prover's tree over a schedule
* [Relaxed.lean](ProtogaLattice/Proofs/Folding/V1/Relaxed.lean): Extraction from relaxed outputs

`ProtogaLattice/Proofs/History/Checkpoint/`

* [Bytes.lean](ProtogaLattice/Proofs/History/Checkpoint/Bytes.lean): Recovering the proof and verifier inputs from a shared fold checkpoint
* [Game.lean](ProtogaLattice/Proofs/History/Checkpoint/Game.lean): Two independent continuations at a reached final fold request

`ProtogaLattice/Proofs/History/Checkpoint/Address/`

* [AbsorbedSite.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/AbsorbedSite.lean): First exposure after a scheduled absorb
* [FileSchedule.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/FileSchedule.lean): Recovering the v1 file checkpoint from its canonical scheduled sponge operations
* [Permutation.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/Permutation.lean): Fold transcript queries and public recomputation through one permutation interface
* [Support.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/Support.lean): Stage-address support charged to the original verifier and prover log

`ProtogaLattice/Proofs/History/Checkpoint/Addresses/`

* [ChallengeSchedule.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/ChallengeSchedule.lean): Byte-oracle execution and exact addresses of the v1 fold challenge schedule
* [Prefixes.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/Prefixes.lean): Recovering every scheduled address from one fixed-file transcript
* [Resume.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/Resume.lean): Saving an adaptive byte-oracle prover at its first read of a transcript address

`ProtogaLattice/Proofs/History/Checkpoint/Block/`

* [Alpha.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Alpha.lean): Separating fold residuals at two distinct outer challenges
* [Chosen.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Chosen.lean): Charging retries at the accepted file’s first final-block query
* [Chronology.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Chronology.lean): Backtracking the accepted file’s absorb operations before its first final block query
* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Coverage.lean): The shared block query in the returned file’s final read
* [Emulate.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Emulate.lean): Checking a retry report through the original permutation and its inverse
* [Exposure.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Exposure.lean): First exposure of the final permutation input selected by an accepted fold file
* [Family.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Family.lean): Retrying an accepting continuation at one fresh permutation input
* [Identities.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Identities.lean): Fold residual identities from a successful adaptive final-block retry
* [Leaf.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Leaf.lean): Interpolating the commitments of a file replayed at its first primitive checkpoint
* [Match.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Match.lean): Common absorbed blocks of two checked folds replayed from one primitive input
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Opening.lean): Opening evidence from a successful adaptive final-block retry
* [Prior.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Prior.lean): Earlier verifier challenges on an accepting final-block retry
* [Sampling.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Sampling.lean): Finite bit tapes for repeated final-block proposals
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Site.lean): Acceptance and trace cleanliness at a replayed final-block site
* [Visit.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Visit.lean): Retry loss and work over uniform permutations consistent with one observed prefix
* [Visits.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Visits.lean): Accumulated retry loss and attempts along the original permutation run
* [Wide.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Wide.lean): Earlier challenges under full final-block replacement
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Work.lean): Counting primitive calls to locate and resume a returned fold file
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Yield.lean): Recovery probability for the final block selected by the original checked submission

`ProtogaLattice/Proofs/History/Checkpoint/Deployed/`

* [Cutoff.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/Cutoff.lean): Loss from truncating a returned opening at the deployed permutation
* [DeployedMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/DeployedMass.lean): Reached-file recovery under the particular deployed permutation
* [DeployedWorld.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/DeployedWorld.lean): Replay of the accepted v1 verifier at its deployed Poseidon2 permutation
* [FixedRejection.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/FixedRejection.lean): Replay rejection for a fixed nonzero fresh commitment
* [ProposalLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/ProposalLoss.lean): Accepted replacement proposals at the deployed final checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Final/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Block.lean): The two final fold challenges share one permutation output
* [Entry.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Entry.lean): Adaptive final fold entries at every reachable accepted checkpoint
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Fork.lean): Accepted final-checkpoint pairs recovered from a prover run
* [Pin.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Pin.lean): A public final-reply check that preserves the original run and prevents a distinct accepting replay

`ProtogaLattice/Proofs/History/Checkpoint/Fold/`

* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Fold/Residual.lean): Ring residuals at a returned pair of final fold replies
* [Tree.lean](ProtogaLattice/Proofs/History/Checkpoint/Fold/Tree.lean): Sum-check trees with three checked final rows at each leaf

`ProtogaLattice/Proofs/History/Checkpoint/Limits/`

* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/History.lean): Iterating bounded updates through a reached sequence of folds
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Loss.lean): Cumulative reached-fold loss from the original producer budget
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Path.lean): A bounded forward-oracle update at the next pending fold

`ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/`

* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/History.lean): Replaying a reached history with an additive primitive-call cap at each fold
* [Stage.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/Stage.lean): Charging the actual output mismatch of a capped predecessor call

`ProtogaLattice/Proofs/History/Checkpoint/Lookup/`

* [Parser.lean](ProtogaLattice/Proofs/History/Checkpoint/Lookup/Parser.lean): Correctness and running time of the checkpoint transcript parser
* [Scan.lean](ProtogaLattice/Proofs/History/Checkpoint/Lookup/Scan.lean): Correctness and running time of the checkpoint address scan

`ProtogaLattice/Proofs/History/Checkpoint/Output/`

* [Binding.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Binding.lean): Comparing the final public digests of seed-dependent clear proof files
* [Catalogue.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Catalogue.lean): Bounding distinct output labels by a catalogue of encoded files
* [ConstantHistory.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/ConstantHistory.lean): The deployed replay loss for a constant clear claim at a fixed setup
* [CrossApplication.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/CrossApplication.lean): Shared final digests across applications with the same public-parameter domain tag
* [Mass.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Mass.lean): False acceptance grouped by the final digest of the submitted clear file
* [SeedBinding.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/SeedBinding.lean): Collision evidence for a clear file accepted at two distinct setup seeds

`ProtogaLattice/Proofs/History/Checkpoint/Physical/`

* [Cost.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Cost.lean): Expected initial alternate calls in the complete one-fold experiment
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Fold.lean): The predecessor extractor on one accepted fold in a physical permutation
* [Outcome.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Outcome.lean): Recovery probability split between original openings and checked wire reports
* [Packet.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Packet.lean): The pending fold packet submitted to the physical permutation experiment
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Pair.lean): Interpolating a predecessor candidate from a retained final-challenge pair
* [Report.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Report.lean): Finite checked break reports from the physical fold’s returned rows
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Yield.lean): One physical predecessor extraction from the original producer with shared lower retry tapes

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/`

* [FailedCandidate.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/FailedCandidate.lean): Invalid interpolated predecessors from capped pairs on the original permutation
* [HistoryBinding.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryBinding.lean): Capped history extraction charged to checked binding reports at every reached fold
* [HistoryLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryLoss.lean): The cumulative opening loss on the records reached under one shared permutation
* [HistoryReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryReplay.lean): Replaying the original two-report extractor through a reached sequence of folds
* [KernelCheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/KernelCheck.lean): Checking replay evidence against the seeded v1 commitment matrix
* [KernelRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/KernelRetry.lean): First verified seeded-kernel evidence in independent path replays
* [OneFold.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/OneFold.lean): Recovering a predecessor from a checked submission under independent ideal tables
* [OpeningLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/OpeningLoss.lean): Failed predecessor openings under the seven pre-final ideal tables
* [Pending.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Pending.lean): Checking the pending fold and identifying a missed opening on the deployed stage packet
* [Predecessor.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Predecessor.lean): Predecessor recovery from a logged final pair and fresh raw-path replays
* [PredecessorRounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/PredecessorRounds.lean): Round-crossing losses for the actual initial rerun of a failed predecessor

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/`

* [FileProducer.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/FileProducer.lean): Preserving the original oracle computation when decoding a clear proof submission
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/History.lean): Bounded replay starting at a clear claim chosen by the original oracle program

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/`

* [BaseEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/BaseEvidence.lean): Primitive evidence from the failed base assignment of a reached history
* [Binding.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Binding.lean): Checked binding-report loss for the reached, capped predecessor extractor
* [Budget.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Budget.lean): Query budgets after decoding and checking the next pending fold
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Pair.lean): A two-report opening for the pending file of an oracle-dependent history record
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Path.lean): The forward-oracle record update along the reached history

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/`

* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/Files.lean): Seeded false-file reduction with a final retry on the reached base opening
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/History.lean): Last-fold retry on the reached prefix of the original clear claim

`ProtogaLattice/Proofs/History/Checkpoint/Reference/`

* [Buckets.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Buckets.lean): Charging reference misses once per distinct false-acceptance label
* [Checked.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Checked.lean): Testing collision evidence before falling back to capped history recovery
* [CountedScan.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/CountedScan.lean): Forward permutation calls through the first checked reference collision
* [EvidenceCost.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/EvidenceCost.lean): Permutation calls for checking seed-binding evidence
* [EvidenceEquality.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/EvidenceEquality.lean): Finite-machine comparison of reference evidence messages and four-word digests
* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Files.lean): False acceptance on a fresh seed for files with accepting reference seeds
* [ParameterHash.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/ParameterHash.lean): Hashing reference messages under the original setup's parameter tag
* [ParameterRequest.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/ParameterRequest.lean): Checking parameter-hash evidence from two physical key requests
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Replay.lean): Replay losses outside the catalogue of files with an accepting reference seed
* [Reporter.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Reporter.lean): Choosing the reference-seed or capped-replay reporter from the original output
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Retry.lean): Stopping at the first checked collision among independent reference seeds
* [Sampled.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Sampled.lean): Selecting a reference file by running the producer at an independent seed
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Work.lean): Forward permutation calls by the selected reference or replay reporter

`ProtogaLattice/Proofs/History/Checkpoint/Replay/`

* [ArgumentStateRecord.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ArgumentStateRecord.lean): Reading the state-hash record from kind-14 verifier arguments
* [ChainOrigin.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ChainOrigin.lean): First exposure of rooted duplex chain entries under two-sided queries
* [CollisionPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/CollisionPrefix.lean): Shorter kind-14 submissions from a reached accumulator collision
* [ComputeTrace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ComputeTrace.lean): Physical queries recorded by a successful capped fold check
* [Cost.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost.lean): Original-file replay loss at the measured mean cache-miss count
* [DeciderLine.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/DeciderLine.lean): The final decider equation on equal-witness replay branches
* [DeployedReply.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/DeployedReply.lean): Deployed Poseidon2 reply at the fold checkpoint
* [EmbeddedSite.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/EmbeddedSite.lean): Embedded verifier rows selected at a shared final permutation input
* [FailedPrediction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FailedPrediction.lean): Predicting an unread final challenge on a reached predecessor row failure
* [FinalEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FinalEvidence.lean): Evidence from retries at the final and sumcheck challenges
* [FinalRowMatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FinalRowMatch.lean): Matching reports at the selected final row
* [FirstSumcheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FirstSumcheck.lean): The first sumcheck discrepancy on replay
* [FixedAcceptance.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FixedAcceptance.lean): Predicting the final commitment equation from a permutation query prefix
* [FixedStall.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FixedStall.lean): Checked replay of unchanged submissions in every permutation world
* [GammaLimit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GammaLimit.lean): Matching loss when the original experiment fixes gamma and the replay resamples it
* [GeneratedQueue.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GeneratedQueue.lean): Size and generation cost of a retry queue with shared producer coins
* [GeneratedSearch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GeneratedSearch.lean): Failure of the generated reference search at the original verified label
* [InnerPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/InnerPrefix.lean): Restarting checked extraction at the running-witness bound
* [JoinOffset.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/JoinOffset.lean): Commitment difference determined by two preset digest prefixes
* [JointOracle.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/JointOracle.lean): Joint verifier and retry accounting for a checkpoint fixed before the first path draw
* [Label.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Label.lean): Capped history replay loss within each false-acceptance label
* [MissCount.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/MissCount.lean): Charging exhausted retry batches against the submitted history length
* [OracleReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/OracleReplay.lean): Resuming adaptive byte-oracle provers before the first selected address
* [OriginalAnswer.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/OriginalAnswer.lean): Opening or digest collision for the original replayed fold file
* [PathFeed.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PathFeed.lean): Realizing interactive fold paths with canonical field and ring encodings
* [PredecessorGate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PredecessorGate.lean): The deployed child verification gate at a rejected predecessor
* [PrimitiveReports.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PrimitiveReports.lean): Canonical primitive reports from the checked kind-14 history extractor
* [ProducerCall.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ProducerCall.lean): Executing the seeded producer from a public seed and shared private tape
* [QueueMaker.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/QueueMaker.lean): Building the retry queue from a shared private tape and a list of seeds
* [RareReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RareReplay.lean): Frequency and exhaustion bounds for hard-to-replay first files
* [ReachedAccumulator.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReachedAccumulator.lean): Accumulator collision reports reached from an accepted kind-14 history
* [RejectedBytes.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RejectedBytes.lean): Failed-row prediction for the shorter kind-14 file emitted by a history restart
* [ReplayPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReplayPrefix.lean): Transcript prefixes preserved by checkpoint replay
* [ReplaySupport.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReplaySupport.lean): Preservation of the kind-14 live witness extent under checked replay
* [ResidualBuckets.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ResidualBuckets.lean): Cross-seed collision search on the false-file replay residual
* [Resume.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Resume.lean): Resuming the selected oracle occurrence from the original prover path
* [RowEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RowEvidence.lean): Row evidence from the zero-fresh checkpoint scan
* [SelectionLaw.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/SelectionLaw.lean): Cost and loss of the checkpoint retry schedule
* [SharedDigest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/SharedDigest.lean): Shared suffix of two recorded accumulator digest traces
* [ShiftedRate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ShiftedRate.lean): Raw-scan miss rates after resampling an initial checkpoint
* [StackedLine.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/StackedLine.lean): Row verification along the interpolated opening of a reached predecessor
* [Strategy.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Strategy.lean): A common strategy for transcripts that agree on shared prefixes
* [TableResume.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/TableResume.lean): Replaying a submitter under the byte oracle for a selected interactive path
* [VerifierCache.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/VerifierCache.lean): Coverage of the final transcript request in the verifier cache

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/`

* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/Row.lean): Comparing adaptive saved openings across two completions of one logged prefix
* [Stack.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/Stack.lean): Adaptive returns at the original stacking query

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/`

* [AllRounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/AllRounds.lean): Collecting one physical alternate for each round of the same extraction
* [AlphaBlock.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/AlphaBlock.lean): Retrying the first challenge in the shared final permutation output
* [Distinct.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/Distinct.lean): Distinct final challenges from two retries of a saved continuation
* [ForkStage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/ForkStage.lean): Byte-oracle retries with a verifier-specific address and challenge decoder
* [TrueRound.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/TrueRound.lean): False initial sums in the adaptive v1 lane verifier
* [TwoWorld.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/TwoWorld.lean): Fold residual identities for two accepting permutation transcripts

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/`

* [Digest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Digest.lean): Equal-commitment discrepancies reported by the capped byte verifier
* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Files.lean): Primitive evidence from checked retries over all folds of a kind-14 file
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/History.lean): Independent checked opening attempts through the original 64-stage replay
* [Seeded.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Seeded.lean): Checked history extraction from a seeded raw kind-14 submission
* [Stage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Stage.lean): Checking both openings before advancing a reached history fold

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/`

* [BudgetFloor.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/BudgetFloor.lean): Limits of recursively applying the worst-case query and loss bounds
* [ReadWork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/ReadWork.lean): Expected byte-oracle cost of a checked fold and its resumed retries
* [ReplyWidth.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/ReplyWidth.lean): Observable reply lengths for deployed and ideal fold challenges
* [SelectedCharge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/SelectedCharge.lean): Charging a measured event at the original accepted file’s selected block
* [StageCharge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/StageCharge.lean): Charging a measured event at a selected block of the original accepted file
* [VerifierBudget.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/VerifierBudget.lean): Primitive-call budgets for the checked file transcript and guard
* [WordCredit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/WordCredit.lean): Counting final-block replacements that validate the original predecessor

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/`

* [Initial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/Initial.lean): A predecessor opening from the joint initial challenge test
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/Round.lean): A false lane sum must cross the recovered polynomial at a checked round

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/`

* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Prefix.lean): Which digest queries are fixed by a prefix of the producer log
* [Preset.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Preset.lean): Consecutive physical queries of the verifier-computed accumulator digest
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Projection.lean): Four-word digest agreement on recorded accumulator traces
* [Timing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Timing.lean): A fresh digest terminal when the first fold input is already exposed or queried

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/`

* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Experiment.lean): The sigma comparison for two runs of the adaptive four-leaf extractor
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Extraction.lean): Success and four-leaf invocation count for the original eight-leaf extraction experiment
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Program.lean): Eight checked reports from the three finite retry tapes of the original run
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Rate.lean): Eight-leaf recovery over the original run at the accepted file’s sigma input
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Rows.lean): Row annihilation or a checked binding failure across two four-leaf runs

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/`

* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Experiment.lean): A callable four-leaf extractor for the original checked run and its returned file
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Opening.lean): Fold residuals or a checked break from a successful four-leaf retry
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Rate.lean): Probability and expected report calls for four branches of an adaptively chosen fold

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/`

* [Output.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Output.lean): Resampling the entire permutation output at a fresh query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Retry.lean): Finite-bit retries with a bad set selected by the alternative report
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Trial.lean): Fixed-width output retries with a file-selected address and an alternative report test

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/`

* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Comparison.lean): Comparing an ideal gamma entry with its public duplex value
* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Experiment.lean): Adaptive gamma retries on the complete domain of accepted v1 statements
* [Fixed.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Fixed.lean): Coverage limit for fixed-hash fold files on one statement
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Fork.lean): Searching for a second checked submission at the original gamma address
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Replay.lean): Gamma replay for a v1 fold file and its adaptive submitter
* [Run.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Run.lean): Retrying gamma from the original logged byte-oracle execution

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/Retry.lean): Finite stacking retries for a saved parent with a zero fresh commitment
* [Stacking.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/Stacking.lean): Reading discrepancies on compatible stacking replays of a checked parent

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/`

* [AdaptiveReturn.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/AdaptiveReturn.lean): Retrying the initial address selected by the capped pair's original file
* [Average.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Average.lean): Averaging the six-block retry over every permutation consistent with the initial history
* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Block.lean): Physical joint initial challenge decoding and its shared statement prefix
* [Compare.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Compare.lean): Comparing a rerun at the resampled initial checkpoint with the original candidate
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Evidence.lean): A joint initial challenge probe on the first physical squeeze input
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Fork.lean): The initial field challenge addresses and their raw byte replies
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Loss.lean): Incorrect initial sums in the joint ideal fold experiment
* [Match.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Match.lean): Bounding a returned pair at the retained initial address by checkable binding evidence
* [PrefixTransport.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/PrefixTransport.lean): Transport of rerun event probabilities through a file-selected initial prefix
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Rate.lean): Loss and alternate calls for the accepted file’s joint initial checkpoint
* [Resample.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Resample.lean): Resampling the six initial rate vectors conditional on a fresh capacity profile
* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Residual.lean): Testing a fixed candidate from a capped replay at the original initial squeeze
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Retry.lean): Retry losses for the three initial field challenges on interpolated witnesses
* [ReturnDensity.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/ReturnDensity.lean): Return density of a capped pair at a fixed fresh initial checkpoint
* [ReturnWork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/ReturnWork.lean): Forward queries spent rerunning the capped pair at the selected initial address
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Round.lean): Sum-check discrepancies on a capped replay at the retained initial address
* [Selection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Selection.lean): Roots at the initial challenges selected by the original prover
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Trial.lean): Rewinding all three initial field challenges at the original statement
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Uniform.lean): Decoding the joint initial challenges from six uniform rate vectors
* [Walk.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Walk.lean): The six physical permutation outputs for the initial alpha, beta and gamma draws
* [Words.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Words.lean): Ordered words and physical calls in the three initial squeezes

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/Retry.lean): Retrying a checked zero-fresh report with the original commitment and digest prefixes
* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/Row.lean): Transferring the checked witness row across an early accumulator digest join

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Block.lean): First exposure and matched prior data for the physical stacking challenge
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Evidence.lean): Correct terminal readings or a binding failure on a filtered stacking retry
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Extraction.lean): Correct terminal readings from sixteen checked branches of the original producer
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Pair.lean): Detecting incorrect terminal readings from two successful eight-leaf runs
* [Poly.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Poly.lean): The single multilinear discrepancy selected by the alternate stack opening
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Program.lean): Correct terminal readings on a returned sixteen-leaf stacking extraction
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Rate.lean): Recovery and child calls for the accepted file’s stacking challenge
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Trial.lean): Finite-bit lambda retries with the alternative report's comparison
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Uniform.lean): Distribution of the three extension-field elements read from a uniform block

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/Block.lean): Four checked reports from finite-bit retries at one final permutation block
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/Pair.lean): Comparing candidates from the original final pair and an erased round retry

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/`

* [Challenge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Challenge.lean): The final physical reply for a fixed submitted opening
* [Digest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Digest.lean): Stability of the original submitted fold's digests across a replay
* [FirstRoot.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/FirstRoot.lean): The first sumcheck root on the original run
* [FoldTrace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/FoldTrace.lean): Physical query order for the original kind-14 fold and decider
* [Initial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Initial.lean): The first sumcheck test of the original file under replayed digests
* [Owner.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Owner.lean): Locating the original final challenge in the producer’s own query trace
* [Predecessor.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Predecessor.lean): The original predecessor opening and its deployed accumulator digest report
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Site.lean): Replaying the original producer at the final fold challenge
* [Stack.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Stack.lean): The physical stacking query and its fixed reading projection in the original submitted fold
* [Unread.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Unread.lean): A final challenge address unexposed at original submission
* [Verifier.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Verifier.lean): Rechecking the original fold and public output state in one permutation world

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/`

* [Agreement.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Agreement.lean): Shared interpolated witnesses or a checked binding report from two capped pairs
* [Calls.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Calls.lean): Primitive calls for locating the original file and trying its alternate final challenges
* [Certificate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Certificate.lean): Binding evidence from two forward replays of one final challenge
* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Comparison.lean): Comparing interpolated predecessor candidates across two checked pairs
* [Fuel.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Fuel.lean): A hard query limit for composing the forward predecessor extractor
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Loss.lean): Charging missing nested round forks and counting their retry attempts
* [Mean.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Mean.lean): Average primitive calls of the cached two-row extractor, including dirty traces
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Opening.lean): Interpolating the predecessor opening from two forward-oracle reports
* [Oracle.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Oracle.lean): The finite-bit final challenge retry using a forward permutation oracle
* [Presence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Presence.lean): Probability of returning a pair before the extraction cutoff
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Program.lean): Selecting and retrying the original checked file with forward permutation calls
* [Report.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Report.lean): Encoding a running-digest collision or a seeded kernel vector from two capped replays
* [Ring.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Ring.lean): The two affine ring equations checked by a capped pair
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Round.lean): Round discrepancies shared by two capped checkpoint pairs
* [Sum.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Sum.lean): Adaptive false sums for predecessor candidates from nested round and final retries
* [Terminal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Terminal.lean): Terminal reading discrepancies on the interpolated opening of a capped pair
* [TerminalBatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/TerminalBatch.lean): Batching the six terminal readings at the original capped pair’s lambda query
* [Validity.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Validity.lean): Validity and the initial batching equation on interpolated witnesses
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Yield.lean): Success of two-row extraction from the original accepted producer

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/`

* [Gate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/Gate.lean): Rechecking the parent fold equations when replaying a saved submission
* [ReturnRate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/ReturnRate.lean): Original-run probability of a failed parent's bounded raw return
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/Target.lean): The outer accumulator target on the original failed predecessor return

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/`

* [Descent.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Descent.lean): Charging accepted shorter files by induction on their submitted length
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Opening.lean): Rejected shorter files and competing openings under the deployed seed
* [Producer.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Producer.lean): Emitting the shorter kind-14 file during a checked seeded replay
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Projection.lean): The saved witness’s row over a fresh final permutation block
* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Row.lean): Transferring a saved witness's stacked row to the shorter accumulator

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/Retry.lean): Finite retries at a selected forward query after a preset permutation history
* [Return.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/Return.lean): Duplex re-entry into a preset permutation table

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/`

* [Capped.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/Capped.lean): Checked binding reports for discrepancies at a capped pair’s selected query
* [Capture.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/Capture.lean): Capturing the accepted original byte run and replaying from its first affected read
* [PathProbe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/PathProbe.lean): Checking a replayed prover witness against the original fold file
* [ProbeCollection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/ProbeCollection.lean): Collecting successful marginal probes on a common tape
* [RootedChild.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/RootedChild.lean): Measuring a rooted child at an earlier absorbed checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/`

* [Conclusion.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Conclusion.lean): Valid extraction from a retained pair and raw challenge retries
* [Crossing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Crossing.lean): Locating a crossing in a raw predecessor scan and reporting checked evidence
* [Emulate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Emulate.lean): Forward permutation calls for the six-reply replay
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Path.lean): Full five-word ring replies in the byte-oracle history experiment
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Retry.lean): Retry exhaustion for a fixed file under raw fold challenge replies
* [Return.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Return.lean): Finite-bit retries at the initial address of a bounded raw submission
* [Saved.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Saved.lean): Running raw fold retries from a shared byte-oracle checkpoint
* [Session.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Session.lean): Capturing the original submitter once for fixed-file replay
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Work.lean): Expected path evaluations for a checked raw-byte checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Address.lean): First producer query at a returned predecessor address
* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Coverage.lean): Checked raw replay coverage for a fixed predecessor candidate
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Fork.lean): Compatible bounded commitment openings at a producer-selected final query
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Opening.lean): Checking the interpolated opening from repeated producer queries
* [Probe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Probe.lean): Final challenges reachable by transcript-only replays of the deployed failed-row producer
* [Scan.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Scan.lean): Forward permutation queries for repeated-address opening retries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/`

* [ReportCore.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/ReportCore.lean): Validation and first-accepting search for byte-oracle reports
* [ReportFork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/ReportFork.lean): Keeping the checked reports produced by nested round retries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/`

* [Allowance.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Allowance.lean): Fold checking at the allowance derived from the original application
* [Chain.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Chain.lean): Success and query bounds through successive intermediate history restarts
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Loss.lean): Evidence from replaying a shorter claim at the intermediate running bound
* [Reporter.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Reporter.lean): One primitive reporter following a tape of checked history restarts
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Target.lean): Deployed fold-target reports from the original run at an eligible history restart

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/`

* [Attempt.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Attempt.lean): Emitting, checking, and retaining a witness in one retry attempt
* [Driver.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Driver.lean): Running the reference retry search on a supplied sequence of seeded argument tapes
* [Tail.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Tail.lean): Retry exhaustion tails at the actual length of a restarted file

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/`

* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Causal.lean): Fold residual coefficients before the selected ring reply
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Fork.lean): Adaptive affine-root bounds at the two fold challenges
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Loss.lean): Charging nonzero recovered ring rows to the two adaptive fold retries
* [Probe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Probe.lean): Binding the affine ring tests before the sigma and final-alpha replies

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/`

* [Accumulator.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Accumulator.lean): Six sumcheck pairs in the verifier-computed accumulator digest input
* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Block.lean): Physical checkpoints and compatible prefixes for the 25 sum-check rounds
* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Causal.lean): Sum-check polynomials fixed before a rewound round challenge
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Evidence.lean): A common recovered sum from the successful round-by-round inspections
* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Experiment.lean): The 25 sum-check round addresses and their committed messages
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Extraction.lean): The true cube sum of a lane returned by all 25 round probes
* [Order.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Order.lean): Sumcheck challenge words in the chronological two-sided permutation log
* [OriginalCrossing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/OriginalCrossing.lean): Recovering a checked binding report from an original round crossing
* [PrefixMatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/PrefixMatch.lean): Matching recorded prefixes at a sumcheck round
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Rate.lean): Recovery and child calls for the accepted file’s sumcheck rounds
* [Roots.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Roots.lean): Adaptive root bounds for the verifier’s sum-check rounds
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Target.lean): Joint probability of six sumcheck replies matching a preset target
* [Tree.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Tree.lean): Nested accepting sum-check forks on one independently sampled round table
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Trial.lean): Original-file-selected scalar retry at each sumcheck round
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Uniform.lean): Degree-eight roots at a physical sum-check output after its observed history
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Work.lean): Expected alternate child calls across the 25 physical round probes
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Yield.lean): Combined recovery probability for the 25 physical sumcheck rounds

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/`

* [Commitment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Commitment.lean): Commitment of the computed fold on an eligible saved opening
* [Line.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Line.lean): Seeded Module-SIS evidence from two checked continuations of a failed predecessor row
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Opening.lean): Keeping the checked opening from the fold that produced a history collision
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Pair.lean): Two predecessor retries through the original permutation oracle
* [Prediction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Prediction.lean): Predicting the final challenge from a saved submission before its first query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Retry.lean): Cost of retrying a failed predecessor row with its saved witness
* [Root.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Root.lean): Checking the root output hash on the same saved frame
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Site.lean): Locating the saved predecessor from a reached accumulator collision

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/`

* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Comparison.lean): Coverage and evidence in the finite checkpoint scan
* [PacketRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/PacketRetry.lean): Selected packet retries and comparable final returns
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Rate.lean): Original-run coverage of the bounded finite-bit replay scan
* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Residual.lean): Locating a failed projected predecessor equation in the file's sumcheck
* [StageBounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/StageBounds.lean): Stage retry bounds for the finite checkpoint scan

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/`

* [Sigma.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/Sigma.lean): Evidence at the selected stacking challenge
* [Sumcheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/Sumcheck.lean): Sumcheck progress at the selected query

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Address.lean): The seed-bearing first permutation query in the public-parameter hash
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Fold.lean): Checking a reported fold with one permutation for setup, statement digests and challenges
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Projection.lean): Public-parameter digest targets after adaptive two-sided permutation queries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Block.lean): First exposure and compatible prior challenges at the shared sigma/delta block
* [Calls.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Calls.lean): Four-leaf child invocations in the sampled sigma retry
* [Collapse.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Collapse.lean): Vanishing row coefficients at two distinct sigma challenges
* [Persistence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Persistence.lean): Persistence of a nonzero predecessor row through the physical sigma challenge
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Retry.lean): Retrying the physical sigma query for an original predecessor pair
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Trial.lean): A sigma retry with a successful four-leaf subtree as its acceptance test
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Work.lean): Primitive calls to find an accepted file’s sigma checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/`

* [Persistence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/Persistence.lean): Persistence of a wrong reading at the physical stacking query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/Retry.lean): Resampling the stacking query of a raw predecessor pair

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/`

* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/Rate.lean): Reading discrepancies on the original statement
* [Visit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/Visit.lean): Visits to the selected statement checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/`

* [Birthday.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Birthday.lean): Four-word output collisions along adaptive forward permutation queries
* [Check.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Check.lean): Checking framed verifier-target reports with two accumulator digest evaluations
* [Collision.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Collision.lean): Accumulator digest collisions with a target computed by the seeded fold verifier
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Fold.lean): Recomputing the reported fold output from metered transcript challenges
* [Ideal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Ideal.lean): Ideal permutation bounds for the framed accumulator report checker
* [Trace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Trace.lean): Distinct terminal permutation states for colliding accumulator digests

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/`

* [Descent.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Descent.lean): Descent through a terminal checkpoint retry
* [Sigma.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Sigma.lean): Physical rows through the terminal stacking query
* [Statement.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Statement.lean): Stacking evidence on the terminal packet

`ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/`

* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/Path.lean): A third interactive path for commitment openings recovered by replay
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/Retry.lean): First-accepting third-path retries on finite random tapes

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/`

* [BlindRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/BlindRetry.lean): Reconstructing the first matching retry with the selected round entry erased
* [EntryRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/EntryRetry.lean): Retrying one complete oracle entry at an accepted stage address
* [ProfileTrial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/ProfileTrial.lean): Finite random-tape retries on one permutation profile
* [TableRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/TableRetry.lean): Adaptive stage selection in a finite independent-entry byte oracle
* [ValidatedRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/ValidatedRetry.lean): Repeating capped replay until the original pending file yields a checked opening or Module-SIS witness
* [WalkTrial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/WalkTrial.lean): Conditional retries of the six-block initial squeeze from the selected checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Address.lean): The verifier address and byte width of the stacking challenge
* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Causal.lean): Reconstructing terminal readings before a stacking retry
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Loss.lean): Adaptive selection of the checked stacking address
* [Mix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Mix.lean): Stacking-check discrepancies on the terminal lane readings

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/`

* [Alternate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/Alternate.lean): Binding reports at the alternate selected by a finite saved-child retry
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/Rows.lean): Sigma and final-address retries for nonzero rows on verified children

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/`

* [Frame.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Frame.lean): Splitting the branch and message tapes of a cross-seed collision report
* [Hash.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Hash.lean): Machine cost of checking retry witnesses under the parameter and state hash domains
* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Prefix.lean): Checking the branch-specific first words of a retry witness
* [Range.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Range.lean): Range checks for the little-endian words in a collision witness

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/`

* [Distribution.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Distribution.lean): Distribution of returns selected by the initial six-reply retry
* [Fresh.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Fresh.lean): The iteration guard in a fresh opening of a zero commitment
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Replay.lean): Saved witnesses returned at the zero commitment's initial query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Retry.lean): Finite retries of the zero-fresh return at its original initial address
* [RetryEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/RetryEvidence.lean): Evidence and pending equations from the finite zero-commitment retry
* [RetryProfile.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/RetryProfile.lean): Initial projection errors at the first marked return of a fixed capacity profile
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Round.lean): Sumcheck replay for a saved opening with zero fresh commitment

`ProtogaLattice/Proofs/History/Checkpoint/Sampling/`

* [CoinWeight.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/CoinWeight.lean): Exact bit-tape multiplicity for the unused-word sampler
* [FixedMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/FixedMass.lean): Expected output score after repeated proposals at the original prover's selected checkpoint
* [LiveMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/LiveMass.lean): Final checkpoint selected on the actual accepted trace at deployed Poseidon2
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Opening.lean): Opening evidence returned by finite-bit checkpoint retries
* [SiteLaw.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/SiteLaw.lean): Exact fixed-permutation recovery at the selected final checkpoint
* [UnusedSampler.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/UnusedSampler.lean): Sampling unused block replies by removing the indices in the exposed log
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Work.lean): Expected reruns of the cached checkpoint search driven by finite bit tapes
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Yield.lean): Final-pair recovery from bounded random bit tapes at the file-selected checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Selection/`

* [Application.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/Application.lean): Replaying a physical byte producer that selects its application after its queries
* [OutputMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/OutputMass.lean): Two-seed collision reporting for encoded kind-14 submissions
* [Tape.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/Tape.lean): Two independent setup seeds and one shared private attacker tape

`ProtogaLattice/Proofs/History/Checkpoint/Tree/`

* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Coverage.lean): Uniform path mass represented by the checked binary sum-check tree
* [EndRead.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/EndRead.lean): Terminal values used by a verifier-checked v1 sum-check
* [FixedRow.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/FixedRow.lean): The final-challenge extractor on an oracle-independent fold submission
* [JointSum.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/JointSum.lean): Joint accounting for the sum-check rounds and the terminal stacking challenge
* [Leaf.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Leaf.lean): Commitment equations for checked submissions on branch-specific byte oracles
* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Prefix.lean): Common sum-check round polynomials on an ordered tree of byte-oracle forks
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Rows.lean): Witnesses from all branches of a sum-check tree for the original fold statement
* [StackLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/StackLoss.lean): Loss and retry work for the selected terminal readings
* [Strategy.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Strategy.lean): One interactive prover for the full transcripts recorded in an ordered fork tree
* [TerminalRows.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/TerminalRows.lean): All three final submissions on every sum-check branch

`ProtogaLattice/Proofs/History/Extraction/`

* [AdaptiveFork.lean](ProtogaLattice/Proofs/History/Extraction/AdaptiveFork.lean): Forking at the answer selected by a checked fold opening
* [Capacity.lean](ProtogaLattice/Proofs/History/Extraction/Capacity.lean): Adaptive history extraction at a fixed witness output length
* [DeterministicHistory.lean](ProtogaLattice/Proofs/History/Extraction/DeterministicHistory.lean): Witness histories of a deterministic application circuit
* [FiniteDepthKnowledge.lean](ProtogaLattice/Proofs/History/Extraction/FiniteDepthKnowledge.lean): Clear v1 knowledge at depth-indexed admission bounds
* [FromOpenings.lean](ProtogaLattice/Proofs/History/Extraction/FromOpenings.lean): Adaptive history extraction from one-stage knowledge on induced prefixes
* [SourceHistory.lean](ProtogaLattice/Proofs/History/Extraction/SourceHistory.lean): Private-advice source executions for the v1 history experiment
* [SubmittedHistory.lean](ProtogaLattice/Proofs/History/Extraction/SubmittedHistory.lean): Adaptive history extraction from submitted bytes
* [ZeroDepth.lean](ProtogaLattice/Proofs/History/Extraction/ZeroDepth.lean): Zero-step adaptive extraction for the v1 clear verifier

`ProtogaLattice/Proofs/History/Extraction/Adaptive/`

* [ChildStage.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/ChildStage.lean): Carrying the selected setup through a recursive extractor call
* [HistorySelection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/HistorySelection.lean): Exact witness-only extraction loss at a finite-table profile
* [OutputSupport.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/OutputSupport.lean): Finite output supports for all adversaries at a fixed profile
* [ScopedClosure.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/ScopedClosure.lean): One recursive stage budget for the supported setup and application choices

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/`

* [ClassLimits.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/ClassLimits.lean): Limits of a machine class: the empty class and the range of the two chances
* [Game.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Game.lean): Setup-dependent attacks against the v1 lane fold
* [Projection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Projection.lean): The setup and pending fold supplied to the next recursive extractor
* [Selection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Selection.lean): Optimal finite-table extraction for the adaptive fixed-hash fold
* [Stages.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Stages.lean): Adaptive fixed-hash fold extraction from fixed-setup A1 on the attack support

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/`

* [Profile.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/Profile.lean): One singleton fold budget for the entire finite support of an adaptive experiment
* [Reduction.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/Reduction.lean): Adaptive history recovery from fixed-setup A1 on supported applications

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/`

* [Reduction.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/Reduction.lean): Uniform adaptive evidence machines from supported terminal results
* [Selection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/Selection.lean): Bounded canonical terminal reports across setups and attack outputs

`ProtogaLattice/Proofs/History/Extraction/Block/`

* [Game.lean](ProtogaLattice/Proofs/History/Extraction/Block/Game.lean): Recovering histories of arbitrary fitting blocks in the adaptive v1 experiment
* [Search.lean](ProtogaLattice/Proofs/History/Extraction/Block/Search.lean): Finite search for witness histories of a CCS block

`ProtogaLattice/Proofs/History/Extraction/Chain/`

* [CompactRecursiveChain.lean](ProtogaLattice/Proofs/History/Extraction/Chain/CompactRecursiveChain.lean): Table-free n-step recursive extraction chain with bounded width composition
* [DecodedHistoryLoss.lean](ProtogaLattice/Proofs/History/Extraction/Chain/DecodedHistoryLoss.lean): Missing histories averaged over the decoded applications
* [Experiment.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Experiment.lean): Uniform history-chain tapes in the adaptive extraction experiment
* [Initial.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Initial.lean): Reverse fold chains starting from the clear claim on the adversary tape
* [InitialRecord.lean](ProtogaLattice/Proofs/History/Extraction/Chain/InitialRecord.lean): Constructing the initial history record from the setup and clear claim
* [Loss.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Loss.lean): First failed openings on adaptive history-extraction tapes
* [RecursiveReplayTime.lean](ProtogaLattice/Proofs/History/Extraction/Chain/RecursiveReplayTime.lean): Transitions of the extractor calls along a reverse fold chain
* [Soundness.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Soundness.lean): Reachability of the history record on a successful opening tape
* [Time.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Time.lean): Expected transitions on one fixed history-extractor input

`ProtogaLattice/Proofs/History/Extraction/Fold/`

* [Binding.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Binding.lean): DR-018 and DR-038. Binding across reverse extraction paths
* [Collision.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Collision.lean): Candidate openings and same-key discrepancies from accepted fold leaves
* [Density.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Density.lean): Uniform-path binding for openings recovered from accepted leaves
* [Fork.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Fork.lean): A final-query fork of an accepted clear fold with fresh field words
* [InitialFoldCheck.lean](ProtogaLattice/Proofs/History/Extraction/Fold/InitialFoldCheck.lean): The fold verifier at the start of reverse history extraction
* [Leaf.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Leaf.lean): The affine opening and transcript challenge of an accepted fold leaf
* [Readback.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Readback.lean): Interactive evidence from a decoded fold claim
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Replay.lean): Extraction loss for a partial third-leaf replay

`ProtogaLattice/Proofs/History/Extraction/Fork/`

* [WordTapes.lean](ProtogaLattice/Proofs/History/Extraction/Fork/WordTapes.lean): Event probabilities on bounded tapes of raw and complete-block fold replies
* [Words.lean](ProtogaLattice/Proofs/History/Extraction/Fork/Words.lean): Splitting all five field words into a fork challenge and the remaining randomness

`ProtogaLattice/Proofs/History/Extraction/Opening/`

* [Chain.lean](ProtogaLattice/Proofs/History/Extraction/Opening/Chain.lean): Building a history chain from one adaptive fold-opening assumption
* [Schedule.lean](ProtogaLattice/Proofs/History/Extraction/Opening/Schedule.lean): Stage-specific bounds for the first failed opening in a finite chain

`ProtogaLattice/Proofs/History/Extraction/Physical/`

* [Admission.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Admission.lean): Charging a finite-tape reader in the private-coin machine model
* [ChildFanout.lean](ProtogaLattice/Proofs/History/Extraction/Physical/ChildFanout.lean): Computing the parent record and extractor answer on one child tape
* [Extractor.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Extractor.lean): A budgeted witness-history reader on the adaptive experiment's private coins
* [ExtractorReplay.lean](ProtogaLattice/Proofs/History/Extraction/Physical/ExtractorReplay.lean): Replaying a physical extractor on a framed child tape
* [Hash.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Hash.lean): Reading Poseidon2 collision evidence from a terminal recursive record
* [Msis.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Msis.lean): Reporting terminal Module-SIS evidence under the original setup seed
* [Output.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Output.lean): Reading canonical witness histories from final extraction records
* [Packing.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Packing.lean): Packing the flat experiment tape for a recursive history machine
* [Recovery.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Recovery.lean): Clear-history recovery from budgeted opening, Poseidon2 and seeded Module-SIS bounds
* [RecursiveFiber.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveFiber.lean): Physical tapes for an accepted application
* [RecursiveKnowledge.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveKnowledge.lean): Reverse extraction with physical stage tapes (HyperNova Lemma 18)
* [RecursiveStage.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveStage.lean): Costed parent and child tapes in the recursive v1 adversary
* [StageLayout.lean](ProtogaLattice/Proofs/History/Extraction/Physical/StageLayout.lean): Canonical bit layouts for stage records and pending outcomes

`ProtogaLattice/Proofs/History/Extraction/Root/`

* [Claim.lean](ProtogaLattice/Proofs/History/Extraction/Root/Claim.lean): Selecting the initial history claim from the submitted clear-proof bytes
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Root/Replay.lean): Replaying an admitted attacker on its original history root

`ProtogaLattice/Proofs/History/Extraction/Stage/`

* [CanonicalStageWire.lean](ProtogaLattice/Proofs/History/Extraction/Stage/CanonicalStageWire.lean): Canonical records for the fixed-setup v1 extraction stage
* [CountableWire.lean](ProtogaLattice/Proofs/History/Extraction/Stage/CountableWire.lean): Stage encodings exist for schemes of countable types
* [ExtractorTable.lean](ProtogaLattice/Proofs/History/Extraction/Stage/ExtractorTable.lean): Charging private extractor coins on a bounded recursive stage
* [NormalizedBudget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/NormalizedBudget.lean): A priori profile for the terminal stage of a normalized extraction chain
* [Projection.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Projection.lean): The fold adversary of a recursive stage (DR-018 A4)

`ProtogaLattice/Proofs/History/Extraction/Stage/Bounded/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Bounded/Closure.lean): Recursive stage admission up to a specified depth

`ProtogaLattice/Proofs/History/Extraction/Stage/Closure/`

* [CoinCounterexample.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinCounterexample.lean): Unrestricted closure fails for a finite-control stage and uncharged coin relabeling
* [Counterexample.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/Counterexample.lean): A canonical stage-result encoding for which recursive closure fails

`ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/`

* [Bound.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Bound.lean): Distinct stage behaviors required by the extractor's private coin equivalence
* [Code.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Code.lean): Finite descriptions of bounded-control TM2 programs
* [Count.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Count.lean): Upper bound on deterministic child-stage behaviors
* [Machine.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Machine.lean): Simulation of the encoded stage machines
* [Size.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Size.lean): Bit budget for finite-control stage descriptions

`ProtogaLattice/Proofs/History/Extraction/Stage/Coins/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Budget.lean): Costs of choosing the typed coins in recursive closure
* [Normalization.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Normalization.lean): Reindexing recursive stages by their private bit tapes
* [Reporter.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Reporter.lean): A fixed two-report extractor for the recursive closure game

`ProtogaLattice/Proofs/History/Extraction/Stage/Decoded/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Decoded/Closure.lean): Recursive extraction on an attacker's accepted tapes for one application

`ProtogaLattice/Proofs/History/Extraction/Stage/Finite/`

* [Advance.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Advance.lean): Finite-tape realization of an individual recursive stage
* [Chain.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Chain.lean): A shared machine profile along a given finite extraction chain
* [Compose.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Compose.lean): Composition of typed maps that bounded machines compute

`ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/`

* [ClosureLimit.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/ClosureLimit.lean): Necessary output budget for unrestricted recursive closure on indexed tapes
* [Realization.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/Realization.lean): Uniform machine budgets for the original typed extractors on indexed tapes
* [Tape.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/Tape.lean): Indexed tape encodings for finite reverse-extraction chains

`ProtogaLattice/Proofs/History/Extraction/Stage/Physical/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Budget.lean): One stage-machine budget at every depth for singleton extractor coins
* [Coins.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Coins.lean): Using the extractor machine's private bits in HyperNova Lemma 18
* [CoinsHistory.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/CoinsHistory.lean): Physical private coins at every extraction step of the v1 clear verifier
* [Fiber.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Fiber.lean): Physical private bits in the adaptive clear-history experiment

`ProtogaLattice/Proofs/History/Extraction/Stage/Product/`

* [Machine.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Machine.lean): Machine cost of replaying a stage on a framed product tape
* [Obstruction.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Obstruction.lean): Canonical stage tape encodings and the cost of parent projection
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Replay.lean): Canonical product tapes and parent-stage replay

`ProtogaLattice/Proofs/History/Extraction/Stage/Reach/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Reach/Budget.lean): Wire widths before choosing reverse extractors
* [Saturation.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Reach/Saturation.lean): Saturation of the reverse extraction record set

`ProtogaLattice/Proofs/History/Extraction/Stage/Stable/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Stable/Closure.lean): Unbounded iteration on a finite pool with deterministic extractors

`ProtogaLattice/Proofs/History/Extraction/Stage/Tape/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Tape/Budget.lean): Tape widths before choosing a normalized extraction chain
* [Extent.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Tape/Extent.lean): The tape codec has unbounded width across finite tape types

`ProtogaLattice/Proofs/History/Extraction/Stages/`

* [Answer.lean](ProtogaLattice/Proofs/History/Extraction/Stages/Answer.lean): Joint failure of original-file replay and third-path extraction
* [Coverage.lean](ProtogaLattice/Proofs/History/Extraction/Stages/Coverage.lean): Original-file extraction loss from the coverage of compatible accepted transcripts

`ProtogaLattice/Proofs/History/Recovery/`

* [BaseRecovery.lean](ProtogaLattice/Proofs/History/Recovery/BaseRecovery.lean): A one-step raw-file reader that recovers witnesses across accumulator mismatches
* [CappedEvidence.lean](ProtogaLattice/Proofs/History/Recovery/CappedEvidence.lean): Adaptive evidence and history bounds for every declared depth
* [CheckedRetries.lean](ProtogaLattice/Proofs/History/Recovery/CheckedRetries.lean): Independent retries at a fixed reached fold with an executable stopping test
* [FrameSeededWitness.lean](ProtogaLattice/Proofs/History/Recovery/FrameSeededWitness.lean): A fixed application frame for the direct DR-011 seeded witness game
* [Keyed.lean](ProtogaLattice/Proofs/History/Recovery/Keyed.lean): Clear-history recovery from a budgeted terminal extractor
* [OutputBudget.lean](ProtogaLattice/Proofs/History/Recovery/OutputBudget.lean): Minimum output required for false acceptance by the kind-14 verifier
* [RawSubmission.lean](ProtogaLattice/Proofs/History/Recovery/RawSubmission.lean): Charging the conversion from kind-14 file bytes to full verifier arguments
* [RawWork.lean](ProtogaLattice/Proofs/History/Recovery/RawWork.lean): Work and history extraction for a caller supplying only kind-14 proof bytes
* [ReachableTerminal.lean](ProtogaLattice/Proofs/History/Recovery/ReachableTerminal.lean): Reachable terminal extraction from admitted singleton folds
* [ReplayRecovery.lean](ProtogaLattice/Proofs/History/Recovery/ReplayRecovery.lean): Recovering the original history at the first fold of a deployed replay
* [RetryProgram.lean](ProtogaLattice/Proofs/History/Recovery/RetryProgram.lean): Forward permutation calls for recovering the first witness from a capped opening

`ProtogaLattice/Proofs/History/Recovery/Base/`

* [Chance.lean](ProtogaLattice/Proofs/History/Recovery/Base/Chance.lean): One-step false acceptance over the original attacker's random setup and tape
* [Circuit.lean](ProtogaLattice/Proofs/History/Recovery/Base/Circuit.lean): Recovering a one-step history or state-hash collision from a satisfying assignment
* [Comparison.lean](ProtogaLattice/Proofs/History/Recovery/Base/Comparison.lean): Comparing a short fresh opening to the accepted folded witness before division
* [Completion.lean](ProtogaLattice/Proofs/History/Recovery/Base/Completion.lean): Closing the earliest step of a replayed clear history at the deployed permutation
* [Driver.lean](ProtogaLattice/Proofs/History/Recovery/Base/Driver.lean): Choosing the replay depth from the submitted clear claim
* [Failure.lean](ProtogaLattice/Proofs/History/Recovery/Base/Failure.lean): Verifier conditions on a missed one-step clear history
* [File.lean](ProtogaLattice/Proofs/History/Recovery/Base/File.lean): Single-step extraction from kind-14 bytes and the caller's endpoints
* [ForkEvidence.lean](ProtogaLattice/Proofs/History/Recovery/Base/ForkEvidence.lean): Primitive evidence from replay on a failed one-step circuit assignment
* [History.lean](ProtogaLattice/Proofs/History/Recovery/Base/History.lean): Returning the original one-step application witness from its honest clear proof
* [Opening.lean](ProtogaLattice/Proofs/History/Recovery/Base/Opening.lean): Recovering the fresh opening from an honest singleton lane proof
* [Program.lean](ProtogaLattice/Proofs/History/Recovery/Base/Program.lean): Primitive calls for completing the earliest step on a reached replay tape
* [Reader.lean](ProtogaLattice/Proofs/History/Recovery/Base/Reader.lean): Validating a predecessor from the public base-fold witness before any retry
* [Rescue.lean](ProtogaLattice/Proofs/History/Recovery/Base/Rescue.lean): A capped opening when the reached base assignment fails the circuit
* [Residual.lean](ProtogaLattice/Proofs/History/Recovery/Base/Residual.lean): Commitment, coefficient and circuit checks for an arbitrary accepted base fold
* [Suffix.lean](ProtogaLattice/Proofs/History/Recovery/Base/Suffix.lean): Completing a reached one-step prefix with its previously recovered suffix

`ProtogaLattice/Proofs/History/Recovery/Evidence/`

* [Length.lean](ProtogaLattice/Proofs/History/Recovery/Evidence/Length.lean): Output-length bounds for finite-time adversaries in DR-018 evidence games
* [Tapes.lean](ProtogaLattice/Proofs/History/Recovery/Evidence/Tapes.lean): Coupling the history extractor and primitive evidence machines on a common tape

`ProtogaLattice/Proofs/History/Recovery/Reporter/`

* [Evidence.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Evidence.lean): Primitive evidence with compact framing for attacks deterministic on the setup input
* [Joint.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Joint.lean): Uniform machine budgets for the randomized evidence reporter
* [Limit.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Limit.lean): Necessary control budget for framed A2 after repacking the two private tapes
* [Machine.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Machine.lean): Prepending the fixed setup frame to an admitted extractor's public input
* [Reduction.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Reduction.lean): Adaptive terminal reporting with the original attacker and extractor randomness
* [Repack.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Repack.lean): Moving the attacker coins from the private tape into the extractor's input frame
* [RepackRun.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/RepackRun.lean): Execution and cost of the shared-tape framing machine

`ProtogaLattice/Proofs/History/Recovery/Terminal/Table/`

* [HonestMachine.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/HonestMachine.lean): Some profile has an honest machine: a table over the 32-byte seeds
* [Realization.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/Realization.lean): Machine realization of the same terminal report on extractor and joint tapes
* [Support.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/Support.lean): Finite support of terminal reports with a fixed setup seed width

`ProtogaLattice/Proofs/History/Submission/`

* [ByteSubmission.lean](ProtogaLattice/Proofs/History/Submission/ByteSubmission.lean): Running one byte-query prover in the original submission and witness replays
* [CausalFile.lean](ProtogaLattice/Proofs/History/Submission/CausalFile.lean): One causal sumcheck strategy for programmed replays of a fixed proof
* [ChosenFile.lean](ProtogaLattice/Proofs/History/Submission/ChosenFile.lean): Recovering commitments from prover-chosen fold files at a logged final request
* [FileSchedule.lean](ProtogaLattice/Proofs/History/Submission/FileSchedule.lean): Replaying the 33 byte-oracle reads of a v1 fold file

`ProtogaLattice/Proofs/IVC/Scheme/`

* [AdaptiveChoice.lean](ProtogaLattice/Proofs/IVC/Scheme/AdaptiveChoice.lean): Averaging security bounds after setup-dependent choice
* [CertifiedChain.lean](ProtogaLattice/Proofs/IVC/Scheme/CertifiedChain.lean): Certified replay of the reverse fold extractors
* [Complete.lean](ProtogaLattice/Proofs/IVC/Scheme/Complete.lean): DR-018's completeness over the step on the lane cube in one slot
* [DirectClose.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectClose.lean): Knowledge soundness of the ideal direct close at the abstract level
* [DirectCloseAccumulated.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseAccumulated.lean): The accumulator digests of the last running instance of a claim whose extraction is a history
* [DirectCloseCoin.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseCoin.lean): Knowledge soundness of the ideal direct close at given positions
* [DirectCloseCoinOffTag.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseCoinOffTag.lean): The ideal direct close at given positions queries off a sponge's tag
* [ExtractionEvents.lean](ProtogaLattice/Proofs/IVC/Scheme/ExtractionEvents.lean): Witness recovery after reverse extraction
* [Knowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/Knowledge.lean): DR-018's knowledge soundness over the step on the lane cube in one slot
* [Lemma17.lean](ProtogaLattice/Proofs/IVC/Scheme/Lemma17.lean): DR-018's Lemma 17: the reverse extraction fails on at most an `n ε + δ` share
* [Paired.lean](ProtogaLattice/Proofs/IVC/Scheme/Paired.lean): Lemma 17's reverse extraction for two IVC claims on one tape
* [Prefix.lean](ProtogaLattice/Proofs/IVC/Scheme/Prefix.lean): Extending an accepted clear-witness lane proof
* [Readings.lean](ProtogaLattice/Proofs/IVC/Scheme/Readings.lean): The walk through sound readings is a valid extraction
* [SplitExtractionPath.lean](ProtogaLattice/Proofs/IVC/Scheme/SplitExtractionPath.lean): Replay of the reverse extraction path for a split final proof
* [TwoSlot.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlot.lean): The two-slot IVC: schedule, knowledge soundness and completeness
* [TwoSlotAdditiveInstance.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotAdditiveInstance.lean): The cost of the next stage's machine, and an instance of the additive knowledge assumption
* [TwoSlotCertificate.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificate.lean): Long runs of the two-slot IVC from the soundness of the compiled accumulation step
* [TwoSlotCertificateComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificateComplete.lean): Completeness of the final verifier of variant L for the honest prover
* [TwoSlotCertificateRange.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificateRange.lean): Long runs under variant L: collisions in range and an extractor of the trace alone
* [TwoSlotClasses.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotClasses.lean): Machine classes at which the class hypotheses of the two-slot knowledge theorems hold
* [TwoSlotComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotComplete.lean): Completeness of the two-slot IVC over the steps on the lane cube
* [TwoSlotFoldCoverage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldCoverage.lean): From trees of the two-slot fold to its knowledge soundness: the open step and its limit
* [TwoSlotFoldKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldKnowledge.lean): Special soundness of the two-slot fold against the scheme's own relations
* [TwoSlotHonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotHonestRun.lean): What the honest two-slot prover runs its circuits on
* [TwoSlotIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdeal.lean): Knowledge soundness of the ideal scheme of variant R
* [TwoSlotIdealAbstract.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdealAbstract.lean): Knowledge soundness of the ideal scheme of variant R with the minimal final verifier
* [TwoSlotIdealHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdealHonest.lean): The extractor of one certificate on an honest certificate whose fresh words the trace holds
* [TwoSlotKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotKnowledge.lean): Knowledge soundness of the two-slot IVC over the steps on the lane cube
* [TwoSlotLongRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotLongRun.lean): Long runs of the two-slot IVC from one additive knowledge assumption on a fold
* [TwoSlotR.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotR.lean): Variant R: the encodings are injective and the transitions are the fold verifier's
* [TwoSlotRBridge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRBridge.lean): Variant R: an accepted deployed claim with its certificates is an accepted ideal claim
* [TwoSlotRCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRCalls.lean): Variant R: the deployed final verifier's calls do not grow with the run
* [TwoSlotRComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRComplete.lean): Completeness of the deployed final verifier of variant R
* [TwoSlotRDirectClose.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClose.lean): The direct close of variant R: knowledge soundness and completeness
* [TwoSlotRDirectCloseAccumulated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseAccumulated.lean): Variant R: an accepted transcript past the first refresh holds the accumulators
* [TwoSlotRDirectCloseAlignedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseAlignedOutput.lean): Variant R past the first refresh: the count of the register with every reduction of its
* [TwoSlotRDirectCloseArgued.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArgued.lean): Variant R: the committed protocol of the game around any argument with public rounds
* [TwoSlotRDirectCloseArguedCodec.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedCodec.lean): Variant R: the committed game around an argument with public rounds has a codec
* [TwoSlotRDirectCloseArguedHidden.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedHidden.lean): Variant R: the committed protocol of an argument that reads no point
* [TwoSlotRDirectCloseArguedOwn.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedOwn.lean): Variant R: a setup's own argument is an argument with public rounds
* [TwoSlotRDirectCloseArguedRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedRelabel.lean): Variant R: the game around an argument with public rounds, with each main message mapped,
* [TwoSlotRDirectCloseArguedSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedSolved.lean): Variant R: the argument of a register of degree 4 is an argument with public rounds
* [TwoSlotRDirectCloseArguedSolvedEnds.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedSolvedEnds.lean): Variant R: what the last test of a register on two committed tables reads
* [TwoSlotRDirectCloseCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCalls.lean): The clear verifier of the direct close as one counted computation, and its proof's size
* [TwoSlotRDirectCloseCoin.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoin.lean): Variant R: the compact game of the direct close with drawn positions
* [TwoSlotRDirectCloseCoinChecked.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinChecked.lean): Variant R: the compiled direct close followed by the ideal check on the same permutation
* [TwoSlotRDirectCloseCoinClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinClear.lean): Variant R: the game with drawn positions on a setup with no hash accumulator
* [TwoSlotRDirectCloseCoinCodes.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCodes.lean): Variant R: the canonical codes of the game with drawn positions
* [TwoSlotRDirectCloseCoinCommitted.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCommitted.lean): Variant R: the game with drawn positions is the ideal game of a committed protocol
* [TwoSlotRDirectCloseCoinCompiled.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCompiled.lean): Variant R: the direct close's game compiled over a duplex sponge
* [TwoSlotRDirectCloseCoinComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComplete.lean): Variant R: the game with drawn positions accepts a prover whose table clears the register
* [TwoSlotRDirectCloseCoinComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComposed.lean): The game with drawn positions and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCoinEvery.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinEvery.lean): The composed bound of the game with drawn positions, for every prover
* [TwoSlotRDirectCloseCoinFine.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFine.lean): Variant R: the committed protocol of the direct close with the argument's rounds as moves
* [TwoSlotRDirectCloseCoinFineCodec.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFineCodec.lean): Variant R: the committed game of the direct close has a codec
* [TwoSlotRDirectCloseCoinFineSound.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFineSound.lean): Variant R: what the opening assumption and the final verifier ask of the fine protocol
* [TwoSlotRDirectCloseCoinHandles.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinHandles.lean): Variant R: the direct close's game with its two messages read through handles
* [TwoSlotRDirectCloseCoinHonestWithin.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinHonestWithin.lean): The honest run of the game with the list, with a stated number of restorations
* [TwoSlotRDirectCloseCoinIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinIdeal.lean): Variant R: the ideal closing lane of the direct close
* [TwoSlotRDirectCloseCoinIdealJoint.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinIdealJoint.lean): Variant R: the ideal closing lane's bound in one experiment
* [TwoSlotRDirectCloseCoinLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLift.lean): Every prover of the game with drawn positions lifts to a run with legal positions
* [TwoSlotRDirectCloseCoinLogged.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLogged.lean): The game with drawn positions, with the word read from the experiment's queries
* [TwoSlotRDirectCloseCoinLoggedComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLoggedComplete.lean): The game with the word read from the queries accepts the honest prover
* [TwoSlotRDirectCloseCoinPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinPlan.lean): Variant R: the honest prover's messages in the game with drawn positions
* [TwoSlotRDirectCloseCoinRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinRelabel.lean): The game with drawn positions reads its main message through three functions
* [TwoSlotRDirectCloseCoinRuns.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinRuns.lean): Variant R: the runs of draws of the direct close's game
* [TwoSlotRDirectCloseCoinSized.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinSized.lean): The sized positions of the game with drawn positions
* [TwoSlotRDirectCloseCoinWire.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinWire.lean): Variant R: the length of the direct close's proof string, and the verifier's calls
* [TwoSlotRDirectCloseCompact.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompact.lean): Variant R: the compact compression game of the direct close
* [TwoSlotRDirectCloseCompactComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactComplete.lean): Variant R: the compact compression game of the direct close accepts the honest prover
* [TwoSlotRDirectCloseCompactComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactComposed.lean): The compact game of the direct close and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCompactOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean): The final output of the compact compressed direct close, and its size outside the opening
* [TwoSlotRDirectCloseComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseComplete.lean): Variant R: the compression game of the direct close accepts the honest prover
* [TwoSlotRDirectCloseComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseComposed.lean): The direct close's game and its ideal extractor in one experiment
* [TwoSlotRDirectCloseCompressedRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompressedRelabel.lean): The bound of the table game reaches the provers with main messages past the declared size
* [TwoSlotRDirectCloseCompression.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean): Variant R: the compression game of the direct close
* [TwoSlotRDirectCloseCubedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCubedOutput.lean): Variant R: the count of the final output with cube members
* [TwoSlotRDirectCloseExtended.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseExtended.lean): Variant R: the second register that an extension of a setup's batch gives
* [TwoSlotRDirectCloseFree.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFree.lean): Variant R: a register whose first message carries any table
* [TwoSlotRDirectCloseFreeLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeLift.lean): Every prover of the game on any first table lifts to a run with legal positions
* [TwoSlotRDirectCloseFreeRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeRegister.lean): Variant R: the game on any first table is the game of a register
* [TwoSlotRDirectCloseFreeRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeRelabel.lean): Variant R: the game around an argument with each first message mapped
* [TwoSlotRDirectCloseFreeWord.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeWord.lean): The declared word of the game on any first table
* [TwoSlotRDirectCloseGroups.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseGroups.lean): Variant R: the two committed tables of a setup
* [TwoSlotRDirectCloseIdealLaneTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseIdealLaneTransfer.lean): The table game of the deployed register of variant R: its open security obligation
* [TwoSlotRDirectCloseMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseMoved.lean): Variant R: a setup and a register with the cells of the main table in another order
* [TwoSlotRDirectCloseNonInteractive.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseNonInteractive.lean): Variant R: the non-interactive direct close, with handles of field elements
* [TwoSlotRDirectCloseOffTag.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseOffTag.lean): Variant R: the ideal direct close queries off the tag of a tagged sponge
* [TwoSlotRDirectCloseOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean): The final output of the compressed direct close, and its size outside the opening
* [TwoSlotRDirectClosePastRefreshOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClosePastRefreshOutput.lean): The final output past the first refresh: the two constructed counts
* [TwoSlotRDirectClosePoseidonTerms.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClosePoseidonTerms.lean): The two terms on the fixed permutation at one instance: a form that one tree refutes
* [TwoSlotRDirectCloseReduced.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseReduced.lean): Variant R: a second register on the two tables of a setup, and its game
* [TwoSlotRDirectCloseSharedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSharedOutput.lean): The final output past the first refresh: further reductions of the counted part
* [TwoSlotRDirectCloseShell.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseShell.lean): Variant R: the game with drawn positions around any argument on the two tables
* [TwoSlotRDirectCloseShellLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseShellLift.lean): Every prover of the game around an argument lifts to a run with legal positions
* [TwoSlotRDirectCloseSided.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSided.lean): Variant R: a register with any number of sums in its one sum-check, and its game
* [TwoSlotRDirectCloseSidedLogged.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedLogged.lean): A register with side sums on the setup whose first message carries a list of queries
* [TwoSlotRDirectCloseSidedRecombined.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedRecombined.lean): Variant R: a register whose lanes name combinations of their values
* [TwoSlotRDirectCloseSidedRenamed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedRenamed.lean): Variant R: a register with another encoding of its named values
* [TwoSlotRDirectCloseSimulator.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSimulator.lean): Variant R: the compiled direct close against one explicit interactive prover
* [TwoSlotRDirectCloseSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolved.lean): Variant R: a register that leaves out of its message the values its last check is affine in
* [TwoSlotRDirectCloseSolvedCodes.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedCodes.lean): Variant R: the canonical codes of the game of a register with every reduction of its message
* [TwoSlotRDirectCloseSolvedEvery.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedEvery.lean): The composed bound of the game of a register with a reduced message, for every prover
* [TwoSlotRDirectCloseSolvedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedHonest.lean): The honest prover and the honest run of the game of a register with a reduced message
* [TwoSlotRDirectCloseSolvedIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedIdeal.lean): The ideal closing lane for the game of a register with a reduced message
* [TwoSlotRDirectCloseSolvedLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedLift.lean): Every prover of the game of a register with a reduced message lifts to a run with legal positions
* [TwoSlotRDirectCloseSolvedMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedMoved.lean): Variant R: the registers with a shorter message, with the cells of the main table in another
* [TwoSlotRDirectCloseSolvedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedOutput.lean): Variant R past the first refresh: the count without two values of each accumulator
* [TwoSlotRDirectCloseSolvedSized.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedSized.lean): Variant R: the width, the depth and the sized positions of the codes of a register with
* [TwoSlotRDirectCloseSplit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSplit.lean): Variant R: a register whose rounds past its sums' rounds have a shorter encoding
* [TwoSlotRDirectCloseSplitOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSplitOutput.lean): The final output past the first refresh, with two encodings of the one sum-check's rounds
* [TwoSlotRDirectCloseTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseTransfer.lean): The direct close of variant R: its open security obligation
* [TwoSlotRDirectCloseWireOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseWireOutput.lean): The final output on the wire: the items that the count of elements leaves out
* [TwoSlotRFinalAcceptAll.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalAcceptAll.lean): Variant R: the final verifier of the direct close with an opening argument that accepts
* [TwoSlotRFinalAligned.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalAligned.lean): Variant R: an explained path of the fine protocol is an accepting path of the table game
* [TwoSlotRFinalArgued.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArgued.lean): Variant R: the final verifier and the conditional bound, around any argument with public
* [TwoSlotRFinalArguedAcceptAll.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedAcceptAll.lean): Variant R: the final verifier around any argument with public rounds, with an opening
* [TwoSlotRFinalArguedAligned.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedAligned.lean): Variant R: an explained path of the committed protocol of any argument with public rounds
* [TwoSlotRFinalArguedClass.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedClass.lean): Variant R: what the class of committed provers at the truncated codes leaves out, around any
* [TwoSlotRFinalArguedClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedClear.lean): Variant R: the game around any argument with public rounds, with the tables as their own
* [TwoSlotRFinalArguedConverse.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedConverse.lean): Variant R: a break of the table game that can be ensured is a break of the final verifier,
* [TwoSlotRFinalArguedDegenerate.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedDegenerate.lean): Variant R: degenerate parameters do not meet the milestone around any argument with public
* [TwoSlotRFinalArguedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedHonest.lean): Variant R: the honest families of the truncated tables around any argument with public
* [TwoSlotRFinalArguedImage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedImage.lean): Variant R: where the map of the trees sends a kept position, around any argument with public
* [TwoSlotRFinalArguedKeyed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedKeyed.lean): Variant R: codes that hide breaking moves behind a key, around any argument with public
* [TwoSlotRFinalArguedLevel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedLevel.lean): Variant R: what the milestone forces on its numbers and on its level, around any argument
* [TwoSlotRFinalArguedMilestone.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedMilestone.lean): Variant R: the milestone for the final verifier of the game around any argument with public
* [TwoSlotRFinalArguedParts.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedParts.lean): Variant R: the parameters of the final verifier and of its assumed statements, as two
* [TwoSlotRFinalArguedPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedPlan.lean): Variant R: the honest prover of the committed game of the truncated tables, as a definition,
* [TwoSlotRFinalArguedRejecting.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedRejecting.lean): Variant R: the final verifier around any argument with public rounds, with a verifier that
* [TwoSlotRFinalArguedRuns.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedRuns.lean): Variant R: the runs of draws of the committed game around an argument with public rounds
* [TwoSlotRFinalArguedSeparated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean): Variant R: the milestone with the honest machines at profiles of their own
* [TwoSlotRFinalArguedTruncated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedTruncated.lean): Variant R: the game around any argument with public rounds, with truncated tables as their
* [TwoSlotRFinalArguedWitness.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedWitness.lean): Variant R: the final composition around any argument with public rounds, for truncated
* [TwoSlotRFinalClass.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalClass.lean): Variant R: what the class of committed provers at the truncated codes leaves out
* [TwoSlotRFinalClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalClear.lean): Variant R: the direct close with the tables as their own commitments
* [TwoSlotRFinalComposition.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalComposition.lean): Variant R: the final verifier of the direct close and the conditional end-to-end bound
* [TwoSlotRFinalConverse.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalConverse.lean): Variant R: a break of the table game that can be ensured is a break of the final verifier
* [TwoSlotRFinalHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalHonest.lean): Variant R: the honest families of the truncated tables, from one printed family
* [TwoSlotRFinalImage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalImage.lean): Variant R: where the map of the trees sends a kept position
* [TwoSlotRFinalKeyed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalKeyed.lean): Variant R: codes that hide breaking moves behind a key, and codes no harder than others
* [TwoSlotRFinalLevel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalLevel.lean): Variant R: what the milestone forces on its numbers and on its level
* [TwoSlotRFinalMilestone.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalMilestone.lean): Variant R: the milestone for the final verifier of the direct close
* [TwoSlotRFinalPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalPlan.lean): Variant R: the honest prover of the committed game of the truncated tables, as a definition
* [TwoSlotRFinalRejecting.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalRejecting.lean): Variant R: the direct close with a verifier that accepts nothing
* [TwoSlotRFinalTruncated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalTruncated.lean): Variant R: the direct close with truncated tables as their own commitments
* [TwoSlotRFinalWitness.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalWitness.lean): Variant R: the final composition for truncated tables as their own commitments
* [TwoSlotRFoldCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFoldCalls.lean): Variant R: the last fold's verifier as a counted computation
* [TwoSlotRHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRHonest.lean): Variant R: the honest prover's books follow the state
* [TwoSlotRHonestExtract.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRHonestExtract.lean): The ideal scheme's extractor returns the honest run and no collision
* [TwoSlotRKeyCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRKeyCalls.lean): Variant R: the key digest inside the final verifier's count
* [TwoSlotRKeyTerms.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRKeyTerms.lean): Variant R: the key digest's calls from the terms of the step circuits' rows
* [TwoSlotRProverExplicit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRProverExplicit.lean): Completeness of variant R for the honest prover as a function
* [TwoSlotRProverQueries.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRProverQueries.lean): Variant R: the honest prover as a function, within a number of calls
* [TwoSlotRSize.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSize.lean): Variant R: the certificate part of the deployed final proof, counted by its type
* [TwoSlotRSlotCompression.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSlotCompression.lean): Variant R: knowledge and completeness of the compressed slot check
* [TwoSlotRSlotCompressionRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSlotCompressionRun.lean): Variant R: the compressed final verifier that runs the slot argument
* [TwoSlotRTableGameTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRTableGameTransfer.lean): The table game of any register of variant R: its open security obligation
* [TwoSlotRTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRTransfer.lean): Variant R and the fixed sponges: three open security obligations and their limits
* [TwoSlotRVerifierCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRVerifierCalls.lean): Variant R: the fixed-sponge calls of the whole deployed final verifier
* [TwoSlotRWalk.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRWalk.lean): The ideal scheme's extractor walks back along the honest prover's states
* [TwoSlotRWalkExplicit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRWalkExplicit.lean): The ideal scheme's extractor on the honest prover's claim returns the run
* [TwoSlotScheduled.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotScheduled.lean): Runs on the two-slot schedule: the application's steps and the rests
* [TwoSlotScheduledExact.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotScheduledExact.lean): A run on the schedule of exactly `n` steps, from the application's run
* [WitnessKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/WitnessKnowledge.lean): Recovering histories accepted by the clear v1 verifier

`ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/`

* [AccCubedRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedRegister.lean): The second register past the first refresh: one sum-check of degree 4
* [AccCubedSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedSetup.lean): The setup past the first refresh with cube members: a sum-check of degree 4
* [AccCubedSide.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedSide.lean): The bundled sums past the first refresh, of degree 4
* [AccDecode.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccDecode.lean): The register of the direct close with a hash accumulator: what the table decodes to
* [AccForms.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccForms.lean): Linear forms over `F_{q^4}` on a packed table of cells of `ℤ_q`
* [AccHonestCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestCells.lean): The honest prover's cells of the register past the first refresh
* [AccHonestClaim.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestClaim.lean): The honest prover of the register past the first refresh
* [AccHonestOpens.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestOpens.lean): The honest prover's table past the first refresh has the hypotheses of `accSetup_clears`
* [AccHonestReads.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestReads.lean): The honest prover's table of the register past the first refresh, cell by cell
* [AccHonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestRun.lean): The honest run past its first refresh: what its final proof holds
* [AccLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccLane.lean): The register of the direct close with a hash accumulator: the batch and its binding
* [AccPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccPlan.lean): The honest prover's messages on the register past the first refresh
* [AccSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetup.lean): The register of the direct close with a hash accumulator: the setup
* [AccSetupClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupClears.lean): The register's completeness with a hash accumulator: a table whose cells open clears the batch
* [AccSetupComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupComplete.lean): The setup for a run past its first refresh: its encodings lose nothing
* [AccSetupIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupIdeal.lean): The setup of the ideal closing lane
* [AccSetupTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupTable.lean): The setup for a run past its first refresh reads its table below `2^wVars` alone
* [AccTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccTable.lean): The first table of the register: where an accumulator's cells lie
* [ClearComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/ClearComposed.lean): The composed bound for a setup with no hash accumulator: no word to anchor
* [CloseLaneChecks.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneChecks.lean): The closing lane of the register, check by check
* [CloseLaneFit.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneFit.lean): The size of the closing lane of the register
* [CloseLaneInterface.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneInterface.lean): The closing lane in the register of the direct close: what it exposes
* [CloseLaneRows.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneRows.lean): The closing lane's rows as a lane of the direct close's batch
* [CubedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CubedHonest.lean): The honest prover of the register with cube members
* [CubedSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CubedSetup.lean): The register's setup with cube members: a sum-check of degree 4
* [Decode.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/Decode.lean): The register of the direct close: the table's layout and what it decodes to
* [FreeCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/FreeCells.lean): The accumulators read from the cells of any table
* [FreeCut.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/FreeCut.lean): The accumulators read from a table are read below a bound
* [HiddenBatch.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenBatch.lean): The batch of a register that keeps each accumulator's points committed
* [HiddenCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenCells.lean): The cells of the cubes of a register with a first table
* [HiddenClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenClears.lean): A table whose cells open clears the batch that reads no point
* [HiddenComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenComplete.lean): Completeness of the register that keeps each accumulator's points committed
* [HiddenEnds.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenEnds.lean): What the sums of the register with committed points end in
* [HiddenHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenHonest.lean): The honest prover of the register that keeps each accumulator's points committed
* [HiddenLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenLane.lean): The closing lane with each accumulator's points on columns
* [HiddenMerged.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenMerged.lean): The register with committed points, each `µ` named with its word, and a shorter encoding of
* [HiddenMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenMoved.lean): The register with committed points, with the points' cells in another place
* [HiddenRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenRegister.lean): The batch of the register that keeps each accumulator's points committed, of degree 4
* [HiddenSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSetup.lean): The register that keeps each accumulator's points committed
* [HiddenShared.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenShared.lean): The register with committed points, with each tower lane's `D` read from the matrices' lanes
* [HiddenSide.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSide.lean): The sums of the register that keeps each accumulator's points committed
* [HiddenSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolved.lean): The register with committed points whose message leaves out two values of each kind
* [HiddenSolvedMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolvedMoved.lean): The register with committed points and every reduction of its message, with the points'
* [HiddenSolvedTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolvedTable.lean): The register with committed points reads its main table below `2^wVars` alone
* [HiddenSums.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSums.lean): The sums of a register that keeps a point committed, on the cells of the packed table
* [HiddenTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenTable.lean): The honest table of the register that keeps each accumulator's points committed
* [HiddenTrees.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenTrees.lean): The trees of the committed points, and the tables that the register's sums read
* [HiddenWidth.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenWidth.lean): The columns of the closing lane with the points on columns
* [HonestCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestCells.lean): The honest prover's cells of the register: the table of a clear claim
* [HonestClaim.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestClaim.lean): The honest prover of the register: an accepted clear claim clears the register
* [HonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestRun.lean): The honest run before its first refresh: what its final proof holds
* [PointFree.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointFree.lean): The setup with committed points on a first message that carries any table
* [PointGroups.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointGroups.lean): The two committed tables of the setup with committed points
* [PointPublic.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointPublic.lean): The setup with committed points: the cells that are not read are a function of the view
* [PointTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointTable.lean): The cells of an accumulator's points in the packed table
* [RowLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/RowLane.lean): A circuit's rows as a lane of a direct batch
* [Setup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/Setup.lean): The register of the direct close for a run with no hash accumulator: the setup
* [SetupClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/SetupClears.lean): The register's completeness: a table whose cells open clears the batch
* [SetupComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/SetupComplete.lean): The register's setup: its encodings lose nothing, and what the game shows with it
* [TieHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/TieHonest.lean): The honest cells of committed trees
* [TieMembers.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/TieMembers.lean): The tie members of committed trees on the packed table

`ProtogaLattice/Proofs/IVC/Scheme/Update/`

* [ComputedRecursiveUpdate.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/ComputedRecursiveUpdate.lean): Computing the full recursive successor record from its stage and opening
* [SharedRecursiveUpdate.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/SharedRecursiveUpdate.lean): A recursive update machine fixed before the setup seed
* [Size.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Size.lean): Output cost of extending a clear v1 prefix (HyperNova Definition 11)

`ProtogaLattice/Proofs/IVC/Scheme/Update/Fold/`

* [Agreement.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Fold/Agreement.lean): Agreement of clear fold outputs after transporting prover states

`ProtogaLattice/Proofs/IVC/Scheme/Update/Registered/`

* [Time.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Registered/Time.lean): Recursive update time after fixing the v1 configuration

`ProtogaLattice/Proofs/IVC/Verifier/`

* [FinalKnowledge.lean](ProtogaLattice/Proofs/IVC/Verifier/FinalKnowledge.lean): IVC knowledge soundness with compressed final proofs on the lane cube

`ProtogaLattice/Proofs/IVC/Verifier/Clear/`

* [VerifierDepth.lean](ProtogaLattice/Proofs/IVC/Verifier/Clear/VerifierDepth.lean): The depth accepted by the v1 clear verifier
* [WitnessPrefix.lean](ProtogaLattice/Proofs/IVC/Verifier/Clear/WitnessPrefix.lean): Zero extension of the clear decider witness

`ProtogaLattice/Proofs/IVC/Verifier/ClearFile/`

* [History.lean](ProtogaLattice/Proofs/IVC/Verifier/ClearFile/History.lean): History extraction for the clear verifier's application, endpoints and proof file
* [Work.lean](ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Work.lean): Work required for false acceptance of a clear v1 file

`ProtogaLattice/Proofs/IVC/Verifier/Key/`

* [BoundedPreparation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/BoundedPreparation.lean): Polynomial-time preparation of the complete key for a Rust v1 application
* [Preparation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Preparation.lean): Deriving full bounded v1 key preparation from the assembled CCS writer

`ProtogaLattice/Proofs/IVC/Verifier/Key/CCS/`

* [Words.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/CCS/Words.lean): The deployed CCS word stream and canonical digest-field bounds

`ProtogaLattice/Proofs/IVC/Verifier/Key/Cells/`

* [Enumeration.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Cells/Enumeration.lean): Serializing application cells in the deployed row and column order

`ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/`

* [FormCoefficient.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/FormCoefficient.lean): Computing a local matrix coefficient from the entire serialized linear form
* [PlacedCoefficient.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/PlacedCoefficient.lean): Local coefficients contributing to a global column of the assembled v1 matrix
* [ProjectedColumn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/ProjectedColumn.lean): Computing one global matrix coefficient from a selected raw form in a v1 request

`ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/`

* [Input.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Input.lean): The 80-byte setup absorption and the DR-011 public-parameter digest preimage
* [Output.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Output.lean): The final Poseidon2 squeeze and 32 output bytes of the DR-011 parameter digest
* [ParameterDigest.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/ParameterDigest.lean): Computing the DR-011 parameter digest from the counts and canonical field bytes
* [Sponge.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Sponge.lean): Four-block SHAKE128 for each DR-011 key entry
* [Words.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Words.lean): The padded rate stream represents the canonical v1 field words

`ProtogaLattice/Proofs/IVC/Verifier/Key/Input/`

* [Layout.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Input/Layout.lean): Producing the v1 layout words used in the prepared key and public-parameter digest
* [Matrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Input/Matrix.lean): Preparing the DR-011 matrix from the full v1 application and seed encoding

`ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/`

* [CompactDimension.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/CompactDimension.lean): Computing the column dimension residue from a binary exponent
* [Size.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/Size.lean): Key preparation on applications with unbounded column exponents

`ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/`

* [Address.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Address.lean): Recognizing canonical DR-011 addresses at a public seed
* [AnswerClock.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/AnswerClock.lean): Budgeted Paper 2 answers on every random tape
* [Auxiliary.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Auxiliary.lean): Sampling auxiliary DR-011 word responses on demand for the uniform Module-SIS solver
* [BasisHardness.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BasisHardness.lean): Seeded Module-SIS under resource-bounded worst-case module-lattice hardness
* [BitFixing.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BitFixing.lean): Preset DR-011 streams under an independently sampled target seed
* [BoundedSolver.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BoundedSolver.lean): Preserving winning Module-SIS reports at derived transition bounds
* [ByteCache.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ByteCache.lean): Serialized raw-answer cache for the finite-tape Module-SIS experiment
* [CacheFresh.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheFresh.lean): Consuming the next fresh Module-SIS reply behind retained cache records
* [CacheLookup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheLookup.lean): First-match lookup on a variable-length serialized DR-011 cache
* [CacheProbe.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheProbe.lean): Comparing a query address with a serialized raw-cache record on a byte machine
* [CacheRead.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheRead.lean): Stateful byte-machine reads for the finite-tape Module-SIS oracle
* [Canonical.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Canonical.lean): Running the programmed Module-SIS solver from its canonical input
* [Center.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Center.lean): Centering a canonical eight-byte v1 coefficient for the Paper 2 scalar writer
* [CleanReturn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CleanReturn.lean): Canonical output and cleanup costs of the returning programmed solver
* [Clock.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Clock.lean): Transition-limited runs of the programmed Module-SIS solver
* [CoinBytes.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CoinBytes.lean): Little-endian bytes of the finite-tape Module-SIS reduction's fair coins
* [CoinLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CoinLoader.lean): Preparing the raw-oracle cache from the auxiliary fair-bit tape
* [Dispatch.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Dispatch.lean): Programmed word replies at arbitrary DR-011 addresses
* [DistinctTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/DistinctTape.lean): Random tape length from distinct addresses in the seeded Module-SIS reduction
* [Driver.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Driver.lean): Charging solver instructions and replies in a finite oracle-machine run
* [Execution.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Execution.lean): Physical execution of the programmed solver across successive oracle calls
* [InputLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/InputLoader.lean): Physical preparation of the reduction input, coin tapes and reply width
* [Invocation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Invocation.lean): Running a Paper 2 matrix solver from an outer query tape and fresh coins
* [JointSetup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/JointSetup.lean): Joint initialization of the programmed Module-SIS oracle
* [LinkedReply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/LinkedReply.lean): Programmed Module-SIS oracle calls with persistent cache and matrix stacks
* [LoadedRun.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/LoadedRun.lean): Executing the adaptive reduction from a single framed tape
* [Magnitude.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Magnitude.lean): TM2 cost of writing Paper 2 integers and indices from little-endian magnitude bits
* [MatrixLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixLoader.lean): Loading the column-first matrix into the programmed reply stack
* [MatrixReader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixReader.lean): Reusable column-first matrix lookup with a row and column supplied on the byte tape
* [MatrixReply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixReply.lean): Constructing a canonical DR-011 reply from the supplied uniform matrix
* [MatrixTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixTape.lean): Column-first byte encoding of the uniform Module-SIS matrix
* [OuterCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterCall.lean): Oracle dispatch and resumption on the outer machine’s own tapes
* [OuterOutput.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterOutput.lean): Exporting the bit prefix at the terminal outer tape head
* [OuterRun.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterRun.lean): Physical execution of a terminating adaptive matrix-query run
* [OuterStep.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterStep.lean): A physical simulation of one ordinary Paper 2 multitape transition
* [Output.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Output.lean): A budgeted binary-output machine for the clocked Module-SIS experiment
* [PaperAnswer.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperAnswer.lean): Uniform Module-SIS success from the bits returned by a budgeted solver
* [PaperCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperCall.lean): A Paper 2 matrix call with the solver's original coin tape
* [Preseed.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Preseed.lean): Preseed observations in the programmed DR-011 word experiment
* [PresetLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PresetLoader.lean): Loading preset bits alongside the uniform matrix adapter's output
* [QueryCell.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryCell.lean): Reading one canonical Paper 2 field coefficient onto the solver's reversed output tape
* [QueryDispatch.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryDispatch.lean): Preparing a Paper 2 solver invocation from its query tape and random pool
* [QueryMatrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryMatrix.lean): Scanning the three indexed levels of a Paper 2 matrix query
* [RawMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/RawMachine.lean): Byte-machine cost of deployed SHAKE128 on arbitrary DR-011 oracle addresses
* [ReductionMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReductionMachine.lean): Canonical machine and expected time for the Paper 2 reduction
* [Reply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Reply.lean): Constructing programmed DR-011 replies from serialized words and coefficients
* [ReplyGate.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyGate.lean): Deciding whether a raw DR-011 reply has enough acceptable words for programming
* [ReplyMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyMachine.lean): Byte-machine cost of constructing a complete programmed DR-011 reply
* [ReplyScan.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyScan.lean): Replacing the first eligible DR-011 words on the serialized reply tape
* [ReplyStack.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyStack.lean): Framing Paper 2 solver replies with a reusable width stack
* [ReplyStep.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyStep.lean): Consuming one raw word from the programmed DR-011 reply
* [ReplyWord.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyWord.lean): A finite machine that frames arbitrary solver output for a Paper 2 oracle reply
* [Request.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Request.lean): Validating a solver request and calling the persistent reply machine
* [Resume.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Resume.lean): Returning from a byte oracle to the suspended solver instruction
* [Row.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Row.lean): Writing a Paper 2 indexed polynomial from centered v1 coefficients
* [RunMean.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/RunMean.lean): Averaging adaptive matrix calls over the physical solver coin pool
* [SeedSetup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SeedSetup.lean): Preserving solver coins while materializing the programmed-oracle seed
* [SeededReduction.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SeededReduction.lean): Deployed seeded success of the clocked Paper 2 solver
* [SetupTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SetupTape.lean): Separating solver input from raw replies after the Module-SIS matrix load
* [SolverCost.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SolverCost.lean): Solver work under the deployed and programmed word oracles
* [Tape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Tape.lean): Finite random tapes for the DR-011 auxiliary oracle
* [TapeLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/TapeLoader.lean): Loading the Paper 2 machine and its solver coins from one framed input
* [TapeReturn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/TapeReturn.lean): Returning a physical solver answer to both halves of the outer query tape
* [UniformCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/UniformCall.lean): One physical matrix solver call for all reply widths
* [VectorOutput.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/VectorOutput.lean): Finite-machine projection of tagged Module-SIS evidence to coefficient words
* [VectorWriter.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/VectorWriter.lean): A finite machine for the full Paper 2 indexed Module-SIS witness
* [WidthBase.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthBase.lean): Computing the Paper 2 width base on the public input stack
* [WidthLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthLoader.lean): Initializing the reply-width stack from the Paper 2 reduction input
* [WidthPower.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthPower.lean): Constructing the Paper 2 reply width by unary multiplication
* [WidthSymbols.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthSymbols.lean): Computing reply width on a tape with explicit blanks
* [Witness.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Witness.lean): Reading the integer Module-SIS answer from a canonical solver output
* [WitnessWriter.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WitnessWriter.lean): Conversion from v1 coefficient words to Paper 2 indexed integer answers

`ProtogaLattice/Proofs/IVC/Verifier/Key/Poseidon/`

* [Permutation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Poseidon/Permutation.lean): The 30-round Poseidon2 permutation used by the v1 public-parameter digest

`ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/`

* [Entry.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/Entry.lean): Computing a serialized DR-011 key entry from its seed and indices
* [EntryComparison.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/EntryComparison.lean): Comparing one public-seed DR-011 entry with an independent uniform matrix
* [Matrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/Matrix.lean): The complete DR-011 commitment matrix in row-major order

`ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/`

* [Hash.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Hash.lean): SHAKE256 of the DR-011 tag frames from the two encoded word counts
* [Reduce.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Reduce.lean): Reducing each little-endian SHAKE256 tag word in the v1 field
* [Root.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Root.lean): The Poseidon2 initial state from the DR-011 public parameter pattern

`ProtogaLattice/Proofs/IVC/Verifier/Registered/`

* [RegisteredDeterministic.lean](ProtogaLattice/Proofs/IVC/Verifier/Registered/RegisteredDeterministic.lean): Deterministic applications in the registered kind-15 history game

`ProtogaLattice/Proofs/Nebula/Circuit/`

* [Encodings.lean](ProtogaLattice/Proofs/Nebula/Circuit/Encodings.lean): Field encodings of typed slots
* [JointCommittedLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointCommittedLane.lean): DR-041. Recovering one execution from committed memory steps
* [JointLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointLane.lean): DR-041. ROM preservation and port counts in a joint lane
* [JointOrderedHistory.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedHistory.lean): DR-041. Recovering independent executions from a lane's ordered links
* [JointOrderedLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedLane.lean): DR-041. Ordered executions of one registered joint memory lane

`ProtogaLattice/Proofs/Nebula/Fingerprint/`

* [Fingerprint.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/Fingerprint.lean): The memory fingerprint and its bound
* [Packing.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/Packing.lean): Packing a lane's bits and the slots' encodings
* [RetryAveraging.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/RetryAveraging.lean): The second part of the fingerprint bound: records after the challenges

`ProtogaLattice/Proofs/Nebula/Memory/`

* [Batch.lean](ProtogaLattice/Proofs/Nebula/Memory/Batch.lean): Batched catalogs: several application rows in one step
* [Binding.lean](ProtogaLattice/Proofs/Nebula/Memory/Binding.lean): Scan memories and the binding of the memory chains
* [Consistency.lean](ProtogaLattice/Proofs/Nebula/Memory/Consistency.lean): Sequential consistency of one checked run and its converse
* [Determinism.lean](ProtogaLattice/Proofs/Nebula/Memory/Determinism.lean): DR-038. Determinism of memory from ordered requests
* [EventBinding.lean](ProtogaLattice/Proofs/Nebula/Memory/EventBinding.lean): The binding of catalog memory events to memory accesses
* [Hash.lean](ProtogaLattice/Proofs/Nebula/Memory/Hash.lean): The record chains over an abstract hash and their binding
* [JointRows.lean](ProtogaLattice/Proofs/Nebula/Memory/JointRows.lean): Decoded slot constraints for exact memory
* [JointStatement.lean](ProtogaLattice/Proofs/Nebula/Memory/JointStatement.lean): Bounded memory along a joint execution
* [Partial.lean](ProtogaLattice/Proofs/Nebula/Memory/Partial.lean): Replay with a partial terminal snapshot
* [Routing.lean](ProtogaLattice/Proofs/Nebula/Memory/Routing.lean): Waksman routing for exact memory
* [Scans.lean](ProtogaLattice/Proofs/Nebula/Memory/Scans.lean): Sequential consistency of the scans
* [SetupCheck.lean](ProtogaLattice/Proofs/Nebula/Memory/SetupCheck.lean): The memory setup check at the 120-bit target, and the gate's bits
* [Trace.lean](ProtogaLattice/Proofs/Nebula/Memory/Trace.lean): The reference execution's trace
* [Unified.lean](ProtogaLattice/Proofs/Nebula/Memory/Unified.lean): Exact memory routing in the application fold

`ProtogaLattice/Proofs/Security/Evidence/`

* [Lane.lean](ProtogaLattice/Proofs/Security/Evidence/Lane.lean): Primitive evidence for DR-018 A2 and A3
* [TabulatedAdvantage.lean](ProtogaLattice/Proofs/Security/Evidence/TabulatedAdvantage.lean): Primitive and extractor budgets with explicit instruction tables
* [TerminalProfileLimit.lean](ProtogaLattice/Proofs/Security/Evidence/TerminalProfileLimit.lean): Framed state-hash security at the adaptive terminal reporter budget

`ProtogaLattice/Proofs/Security/ModuleSIS/`

* [BreakOnly.lean](ProtogaLattice/Proofs/Security/ModuleSIS/BreakOnly.lean): Witness recovery charged to the seeded Module-SIS table
* [Coefficients.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Coefficients.lean): Coefficient form of a v1 Module-SIS report
* [Coins.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Coins.lean): Random-bit budget for one uniform-matrix oracle call in Paper 2, Theorem 10.2
* [FixedSetupEvidenceLimit.lean](ProtogaLattice/Proofs/Security/ModuleSIS/FixedSetupEvidenceLimit.lean): Seeded Module-SIS evidence at a finite-table budget
* [FixedSetupKernel.lean](ProtogaLattice/Proofs/Security/ModuleSIS/FixedSetupKernel.lean): Existence of a short vector for each fixed v1 commitment key

`ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/`

* [Constant.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Constant.lean): Single-candidate success on v1 DR-011 keys
* [Coverage.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Coverage.lean): Seed coverage of a fixed family of Module-SIS candidates
* [Family.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Family.lean): A fixed short-vector family covering every DR-011 seed
* [PrefixLimit.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/PrefixLimit.lean): Seed-prefix storage and the v1 Module-SIS advantage
* [WordComparison.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/WordComparison.lean): Short Module-SIS families under the deployed and ideal DR-011 word laws

`ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/`

* [Bound.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Bound.lean): Uniform rank-17 matrix bound for fixed Module-SIS candidates
* [Half.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Half.lean): Uniform v1 matrices on arbitrary nonzero vectors
* [Units.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Units.lean): Uniform v1 matrices on short nonzero vectors

`ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/`

* [Box.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Box.lean): Counting primitive integer vectors in a coefficient box
* [Existence.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Existence.lean): Bounded constant-column witnesses on one fixed uniform support
* [Minors.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Minors.lean): Integer minors of coefficient-bounded constant-column witnesses
* [Pair.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Pair.lean): Joint kernel probability for distinct primitive constant-column directions

`ProtogaLattice/Proofs/Security/Oracle/`

* [ChallengeSubtree.lean](ProtogaLattice/Proofs/Security/Oracle/ChallengeSubtree.lean): A regular subtree of accepted uniform challenge paths
* [Collision.lean](ProtogaLattice/Proofs/Security/Oracle/Collision.lean): ACK21's collision game and a capped search, counted
* [Computes.lean](ProtogaLattice/Proofs/Security/Oracle/Computes.lean): Functions of an oracle that a computation of bounded queries computes
* [CyclicCollision.lean](ProtogaLattice/Proofs/Security/Oracle/CyclicCollision.lean): Deterministic cyclic order for the second challenge of a public-coin rewind
* [FilteredPool.lean](ProtogaLattice/Proofs/Security/Oracle/FilteredPool.lean): Conditioning an ordered sample from a single filtered pool
* [FilteredPoolCount.lean](ProtogaLattice/Proofs/Security/Oracle/FilteredPoolCount.lean): Counting candidate pools with enough accepted words
* [Gated.lean](ProtogaLattice/Proofs/Security/Oracle/Gated.lean): DR-004's selector-gated constraint system
* [OracleSearch.lean](ProtogaLattice/Proofs/Security/Oracle/OracleSearch.lean): Oracle calls search the first successful trial on a bounded random tape
* [OrderedReplies.lean](ProtogaLattice/Proofs/Security/Oracle/OrderedReplies.lean): Ordered hits on fresh forward replies of a two-sided permutation oracle
* [PairwiseQueryCost.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseQueryCost.lean): Expected query cost of scanning pairwise independent retries
* [PairwiseRetry.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseRetry.lean): Generating pairwise independent retry indices from a short list of group elements
* [PairwiseSearch.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseSearch.lean): Failure probability of a block of pairwise independent retry queries
* [RangeProof.lean](ProtogaLattice/Proofs/Security/Oracle/RangeProof.lean): Definition 7: folding range proofs
* [RetryBins.lean](ProtogaLattice/Proofs/Security/Oracle/RetryBins.lean): Counting accepted draws in bins that have few accepting alternatives
* [RetryCost.lean](ProtogaLattice/Proofs/Security/Oracle/RetryCost.lean): Mean query cost of capped extraction
* [SelectedCheckpoint.lean](ProtogaLattice/Proofs/Security/Oracle/SelectedCheckpoint.lean): Replaying a two-way permutation run to the first query of a selected input
* [SequentialProbe.lean](ProtogaLattice/Proofs/Security/Oracle/SequentialProbe.lean): Early-exit scans with explicit query counts
* [Trace.lean](ProtogaLattice/Proofs/Security/Oracle/Trace.lean): Traces of a permutation's queries, and the backtracking and lookahead of a sponge's calls
* [Traced.lean](ProtogaLattice/Proofs/Security/Oracle/Traced.lean): A computation that returns its own trace, and a value read back from it
* [Tree.lean](ProtogaLattice/Proofs/Security/Oracle/Tree.lean): Trees of transcripts and the knowledge error of special-sound protocols
* [Warm.lean](ProtogaLattice/Proofs/Security/Oracle/Warm.lean): A computed function whose computation also makes chosen calls

`ProtogaLattice/Proofs/Security/Oracle/Keys/`

* [KeyOracleProgramming.lean](ProtogaLattice/Proofs/Security/Oracle/Keys/KeyOracleProgramming.lean): Programming DR-011 entries after a pre-seed oracle run

`ProtogaLattice/Proofs/Security/Seed/`

* [ConditionedEvidence.lean](ProtogaLattice/Proofs/Security/Seed/ConditionedEvidence.lean): Seed-conditional success of one evidence machine
* [LabelMass.lean](ProtogaLattice/Proofs/Security/Seed/LabelMass.lean): Counting repeated labels on two independent setup seeds
* [TableLimit.lean](ProtogaLattice/Proofs/Security/Seed/TableLimit.lean): Primitive hardness at the finite-table history budget

`ProtogaLattice/Proofs/Security/StateHash/`

* [Cardinality.lean](ProtogaLattice/Proofs/Security/StateHash/Cardinality.lean): The seed-independent collision family in the DR-018 A2 game
* [Comparison.lean](ProtogaLattice/Proofs/Security/StateHash/Comparison.lean): The deployed state hash and uniform functions on 17-word messages
* [FixedPairDensity.lean](ProtogaLattice/Proofs/Security/StateHash/FixedPairDensity.lean): Collisions of a fixed pair under a uniformly sampled function table
* [KeyedAccumulatorBreak.lean](ProtogaLattice/Proofs/Security/StateHash/KeyedAccumulatorBreak.lean): Polytime accumulator-digest bypass of the keyed framed state-hash game
* [Lane.lean](ProtogaLattice/Proofs/Security/StateHash/Lane.lean): DR-018 state digest for the deployed lane
* [Profile.lean](ProtogaLattice/Proofs/Security/StateHash/Profile.lean): An explicit profile admitting all constant A2 evidence strings of the required length
* [SeedLaw.lean](ProtogaLattice/Proofs/Security/StateHash/SeedLaw.lean): Setup seeds in the framed v1 state-hash evidence game
* [SplitStateHash.lean](ProtogaLattice/Proofs/Security/StateHash/SplitStateHash.lean): Split A2 compact history recovery separating keyed state from unkeyed accumulator collisions
* [StateRecordHash.lean](ProtogaLattice/Proofs/Security/StateHash/StateRecordHash.lean): DR-008 state binding on the canonical DR-018 field record
* [Table.lean](ProtogaLattice/Proofs/Security/StateHash/Table.lean): The full random table experiment for DR-018 A2

`ProtogaLattice/Proofs/Security/StateHash/Framing/`

* [KeyCoverage.lean](ProtogaLattice/Proofs/Security/StateHash/Framing/KeyCoverage.lean): Setup-key coverage in the framed DR-018 hash experiment
* [Projection.lean](ProtogaLattice/Proofs/Security/StateHash/Framing/Projection.lean): Physical projection of framed DR-018 collision reports

`ProtogaLattice/Proofs/Transcript/Code/`

* [Agreement.lean](ProtogaLattice/Proofs/Transcript/Code/Agreement.lean): Mutual correlated agreement: the trivial cases
* [AgreementInstance.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementInstance.lean): The v1 agreement statement: its generator, its third-distance proof and its code
* [AgreementPairs.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementPairs.lean): Mutual correlated agreement for pairs of words and of interleaved words
* [AgreementThird.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementThird.lean): Mutual correlated agreement of every linear code within a third of its distance
* [BaseWord.lean](ProtogaLattice/Proofs/Transcript/Code/BaseWord.lean): The base-word lemma for the extension code
* [Distance.lean](ProtogaLattice/Proofs/Transcript/Code/Distance.lean): Distance, unique decoding and erasure correction
* [Extension.lean](ProtogaLattice/Proofs/Transcript/Code/Extension.lean): The extension code: the lift identity, its codewords and its distance
* [Extract.lean](ProtogaLattice/Proofs/Transcript/Code/Extract.lean): The code commitment: completeness and straight-line extraction of exact words
* [ExtractBound.lean](ProtogaLattice/Proofs/Transcript/Code/ExtractBound.lean): The code extractor over a uniform permutation
* [Interleave.lean](ProtogaLattice/Proofs/Transcript/Code/Interleave.lean): Interleaved codes keep the distance and correct erasures by rows
* [ReedSolomon.lean](ProtogaLattice/Proofs/Transcript/Code/ReedSolomon.lean): The Reed-Solomon code: distance, encoding and erasure correction

`ProtogaLattice/Proofs/Transcript/Code/Proximity/`

* [BerlekampWelch.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/BerlekampWelch.lean): Correlated agreement of Reed-Solomon codes within unique decoding
* [Bivariate.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Bivariate.lean): Polynomials in two variables: rows, columns and a count for coprime pairs
* [Instance.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Instance.lean): Mutual correlated agreement at v1's radius, proved
* [Line.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Line.lean): From correlated agreement over lines to mutual correlated agreement

`ProtogaLattice/Proofs/Transcript/Duplex/`

* [Capacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/Capacity.lean): Capacity collisions of a uniform permutation of sponge states
* [CompileTarget.lean](ProtogaLattice/Proofs/Transcript/Duplex/CompileTarget.lean): The error terms of a scheme compiled over one permutation
* [FreshForward.lean](ProtogaLattice/Proofs/Transcript/Duplex/FreshForward.lean): A sponge state's call entered the trace as a fresh forward query
* [IndexDraw.lean](ProtogaLattice/Proofs/Transcript/Duplex/IndexDraw.lean): Positions drawn from field elements
* [Layout.lean](ProtogaLattice/Proofs/Transcript/Duplex/Layout.lean): Recovering sponge operations from the clear-rate blocks of a fixed schedule
* [MultiBlock.lean](ProtogaLattice/Proofs/Transcript/Duplex/MultiBlock.lean): A squeeze of several blocks as one draw
* [PermOracle.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermOracle.lean): A uniform permutation queried both ways, and its escape bound
* [PermutationCheckpoint.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationCheckpoint.lean): Conditioning an adaptive two-way permutation query prefix on its revealed pairs
* [PermutationVisits.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationVisits.lean): Accumulated event mass over the queries of an adaptive permutation run
* [PermutationWalk.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalk.lean): Counting ideal permutation completions for a fixed sequence of fresh queries
* [PermutationWalkCapacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalkCapacity.lean): Capacity collision probability during sequential forward permutation queries
* [RateSwap.lean](ProtogaLattice/Proofs/Transcript/Duplex/RateSwap.lean): Relabeling the rate at capacity-tagged permutation states
* [Separation.lean](ProtogaLattice/Proofs/Transcript/Duplex/Separation.lean): One permutation for the transcript and the tree: challenges and domain separation
* [Squeeze.lean](ProtogaLattice/Proofs/Transcript/Duplex/Squeeze.lean): The sponge's squeeze is a walk of its permutation
* [Trace.lean](ProtogaLattice/Proofs/Transcript/Duplex/Trace.lean): The duplex sponge's trace in the adding mode, and its backtracking

`ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/`

* [Calls.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Calls.lean): The compiled verifier's permutation calls
* [Codable.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Codable.lean): Codable games
* [CodecExists.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/CodecExists.lean): A game with finite messages and draws of a power size has a codec
* [Complete.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Complete.lean): Perfect completeness of a game compiled over the duplex sponge
* [Composed.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Composed.lean): The compiled game composed with a bound on its accepted runs
* [JointAux.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointAux.lean): The compiled game followed by a check of the adversary's own data
* [JointChecked.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointChecked.lean): The compiled game followed by a check on the same permutation
* [JointSound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointSound.lean): The compiled game against provers that query the same permutation
* [JointValue.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointValue.lean): The value of the provers with positions that query the permutation
* [Lazy.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Lazy.lean): A uniform permutation against independent uniform answers
* [LazyComp.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/LazyComp.lean): A potential that reads the rest of the computation
* [Node.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Node.lean): The node a sponge state names
* [OffTagHash.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/OffTagHash.lean): The sponge's hashes and a hash tree's paths query off the tag
* [SimBound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimBound.lean): The simulator bounds the computation it simulates
* [SimChain.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimChain.lean): The simulator's chain of draws gives the rate that `chain` reads
* [SimDraw.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimDraw.lean): The simulator's restoration at a draw gives uniform elements
* [SimScore.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimScore.lean): The score of a prover with coins, and the mean over the rates it holds back
* [SimSound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimSound.lean): The compiled verifier against one explicit interactive prover
* [SimStage.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimStage.lean): One answer of the simulator at the block of a site
* [Simulate.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Simulate.lean): The simulator of the compiled game
* [Simulator.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Simulator.lean): The simulator of a compiled verifier, as one prover with coins
* [Sound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Sound.lean): The compiled game is as sound as its state-restoration experiment
* [Split.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Split.lean): A challenge read over several permutation answers
* [Sponge.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Sponge.lean): The sponge's calls among known pairs
* [WireLength.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/WireLength.lean): A codec with stated lengths, and the calls of the compiled verifier under it

`ProtogaLattice/Proofs/Transcript/Encoding/`

* [Law.lean](ProtogaLattice/Proofs/Transcript/Encoding/Law.lean): The law of a challenge decoded from five field elements
* [Spec.lean](ProtogaLattice/Proofs/Transcript/Encoding/Spec.lean): The byte interfaces are correct
* [SpongeOutput.lean](ProtogaLattice/Proofs/Transcript/Encoding/SpongeOutput.lean): Bytes and the sponge's output

`ProtogaLattice/Proofs/Transcript/FiatShamir/`

* [Permutation.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Permutation.lean): Bijectivity of the v1 Poseidon2 block permutation
* [PermutationBlocks.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/PermutationBlocks.lean): Poseidon2 as a permutation of the blocks of the field
* [Spec.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Spec.lean): The transcript's bytes are unambiguous, and its samplers land in their sets

`ProtogaLattice/Proofs/Transcript/HashTree/`

* [Anatomy.lean](ProtogaLattice/Proofs/Transcript/HashTree/Anatomy.lean): The calls of one sponge hash
* [Closed.lean](ProtogaLattice/Proofs/Transcript/HashTree/Closed.lean): The reader's error in closed form
* [Complete.lean](ProtogaLattice/Proofs/Transcript/HashTree/Complete.lean): Completeness of the hash tree's authentication paths
* [Extract.lean](ProtogaLattice/Proofs/Transcript/HashTree/Extract.lean): The reader returns every leaf a verifying path opens
* [Game.lean](ProtogaLattice/Proofs/Transcript/HashTree/Game.lean): The reader's error over a uniform permutation
* [Reader.lean](ProtogaLattice/Proofs/Transcript/HashTree/Reader.lean): Reading a hash tree's leaves out of a trace of permutation queries
* [Root.lean](ProtogaLattice/Proofs/Transcript/HashTree/Root.lean): Recomputing the root of a hash tree: its result, its calls and its trace
* [RootCount.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootCount.lean): A commitment's leaf calls and node calls, counted
* [RootDistinct.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootDistinct.lean): A commitment's leaf calls and node calls, counted once for each content
* [RootLower.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootLower.lean): How few calls compute a tree's root
* [RootSensitive.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootSensitive.lean): A root is sensitive at every call it makes on a collision-free oracle
* [Stable.lean](ProtogaLattice/Proofs/Transcript/HashTree/Stable.lean): The word under a root does not change once the root is fixed
* [StableBound.lean](ProtogaLattice/Proofs/Transcript/HashTree/StableBound.lean): The word under a root is stable over a uniform permutation
* [Unqueried.lean](ProtogaLattice/Proofs/Transcript/HashTree/Unqueried.lean): The reader on the adversary's queries alone

`ProtogaLattice/Spec/Accumulation/Hash/`

* [Agreement.lean](ProtogaLattice/Spec/Accumulation/Hash/Agreement.lean): The generator of the accumulation step's fold
* [CCS.lean](ProtogaLattice/Spec/Accumulation/Hash/CCS.lean): A CCS over `ℤ_q` as a system of polynomial equations
* [CertificateLog.lean](ProtogaLattice/Spec/Accumulation/Hash/CertificateLog.lean): A chain of certificates of the compiled accumulation step
* [ClaimGap.lean](ProtogaLattice/Spec/Accumulation/Hash/ClaimGap.lean): How far a claim is from true
* [Code.lean](ProtogaLattice/Spec/Accumulation/Hash/Code.lean): One code for the commitment and for the accumulation relation
* [Compiled.lean](ProtogaLattice/Spec/Accumulation/Hash/Compiled.lean): The accumulation step compiled to a non-interactive argument over one permutation
* [CompiledPath.lean](ProtogaLattice/Spec/Accumulation/Hash/CompiledPath.lean): The compiled step's path of the game, and the bad sets fixed at each squeeze
* [Decider.lean](ProtogaLattice/Spec/Accumulation/Hash/Decider.lean): The decider of hash-based accumulation
* [EquationSystem.lean](ProtogaLattice/Spec/Accumulation/Hash/EquationSystem.lean): Systems of polynomial equations and their bundled form
* [Extract.lean](ProtogaLattice/Spec/Accumulation/Hash/Extract.lean): The extractor of one step of hash-based accumulation
* [Family.lean](ProtogaLattice/Spec/Accumulation/Hash/Family.lean): Many instances of one system of polynomial equations, and padding to a power of two
* [Fields.lean](ProtogaLattice/Spec/Accumulation/Hash/Fields.lean): The base field and the challenge field
* [Game.lean](ProtogaLattice/Spec/Accumulation/Hash/Game.lean): One step of hash-based accumulation as a public-coin game
* [Instance.lean](ProtogaLattice/Spec/Accumulation/Hash/Instance.lean): The accumulation relation on a hash tree and a Reed-Solomon code
* [OnSystem.lean](ProtogaLattice/Spec/Accumulation/Hash/OnSystem.lean): A compiled step on another equation system, and with another transcript tag
* [PartialFold.lean](ProtogaLattice/Spec/Accumulation/Hash/PartialFold.lean): Partial folds of a family
* [PolyFn.lean](ProtogaLattice/Spec/Accumulation/Hash/PolyFn.lean): Polynomial functions of bounded degree in one variable
* [Prover.lean](ProtogaLattice/Spec/Accumulation/Hash/Prover.lean): The honest prover of one accumulation step, as a function
* [Relation.lean](ProtogaLattice/Spec/Accumulation/Hash/Relation.lean): The accumulation relation of hash-based accumulation
* [Rounds.lean](ProtogaLattice/Spec/Accumulation/Hash/Rounds.lean): The rounds of the two sum-checks of hash-based accumulation
* [SpotDecider.lean](ProtogaLattice/Spec/Accumulation/Hash/SpotDecider.lean): A spot-check decider for a hash accumulator
* [Step.lean](ProtogaLattice/Spec/Accumulation/Hash/Step.lean): The algebra of one step of hash-based accumulation
* [Verifier.lean](ProtogaLattice/Spec/Accumulation/Hash/Verifier.lean): The interactive verifier of one step of hash-based accumulation

`ProtogaLattice/Spec/Accumulation/Hash/Compiled/`

* [Prover.lean](ProtogaLattice/Spec/Accumulation/Hash/Compiled/Prover.lean): The honest prover of the compiled step, as a function

`ProtogaLattice/Spec/CCS/Encoding/`

* [Coeff.lean](ProtogaLattice/Spec/CCS/Encoding/Coeff.lean): DR-010: a CCS over `ℤ_q` on a committed digit witness
* [Public.lean](ProtogaLattice/Spec/CCS/Encoding/Public.lean): A CCS with public columns: the private CCS, the instance CCS and the verifier's term

`ProtogaLattice/Spec/CCS/Linearization/`

* [Linearize.lean](ProtogaLattice/Spec/CCS/Linearization/Linearize.lean): A CCS over a field and its polynomial

`ProtogaLattice/Spec/Compression/`

* [Accumulator.lean](ProtogaLattice/Spec/Compression/Accumulator.lean): What the runs' claims of the compression argument share
* [Argument.lean](ProtogaLattice/Spec/Compression/Argument.lean): Compression layer
* [Profile.lean](ProtogaLattice/Spec/Compression/Profile.lean): Akita commitment profiles for the six registered kind-15 key30 rows

`ProtogaLattice/Spec/Compression/Akita/Digits/`

* [Game.lean](ProtogaLattice/Spec/Compression/Akita/Digits/Game.lean): Uniform soundness of the Akita root digit-range check

`ProtogaLattice/Spec/Compression/Akita/Factorization/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Factorization/Relation.lean): Akita's equality-factored sumcheck round

`ProtogaLattice/Spec/Compression/Akita/Integer/`

* [Game.lean](ProtogaLattice/Spec/Compression/Akita/Integer/Game.lean): Uniform-challenge soundness of the terminal integer norm check

`ProtogaLattice/Spec/Compression/Akita/Openings/`

* [OpeningStatement.lean](ProtogaLattice/Spec/Compression/Akita/Openings/OpeningStatement.lean): The three ordered Akita claim groups for a registered kind-15 file

`ProtogaLattice/Spec/Compression/Akita/Recursive/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Recursive/Relation.lean): Public Stage 2 terms of the first recursive key30 child

`ProtogaLattice/Spec/Compression/Akita/Recursive/Matrix/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Recursive/Matrix/Relation.lean): Ordinary relation-matrix terms at the first recursive cubic endpoint

`ProtogaLattice/Spec/Compression/Akita/RingSwitch/`

* [Geometry.lean](ProtogaLattice/Spec/Compression/Akita/RingSwitch/Geometry.lean): Root quotient-lift geometry and pooled challenge sizes
* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/RingSwitch/Protocol.lean): Root ring-switch point replay

`ProtogaLattice/Spec/Compression/Akita/StageOne/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/StageOne/Protocol.lean): Accepted root digit-range leaf

`ProtogaLattice/Spec/Compression/Akita/StageThree/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/StageThree/Protocol.lean): Ordinary root setup sumcheck, from the Stage 2 witness to the setup-prefix evaluation

`ProtogaLattice/Spec/Compression/Akita/StageTwo/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/StageTwo/Relation.lean): Akita's Stage 2 relation for the coefficient-packing, infinity-norm route

`ProtogaLattice/Spec/Compression/Akita/Successor/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Successor/Relation.lean): Akita's root successor commitment and ring-switch challenge

`ProtogaLattice/Spec/Compression/Akita/Terminal/Relation/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Terminal/Relation/Relation.lean): Raw level-six relation and evaluation-trace rows

`ProtogaLattice/Spec/Compression/Argument/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Argument/Relation.lean): The aggregate relation at the challenges of a kind-15 file
* [Syntax.lean](ProtogaLattice/Spec/Compression/Argument/Syntax.lean): The complete kind-15 aggregate argument syntax

`ProtogaLattice/Spec/Compression/Commit/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Commit/Protocol.lean): A protocol with committed tables: the ideal game and the committed game

`ProtogaLattice/Spec/Compression/Game/`

* [Game.lean](ProtogaLattice/Spec/Compression/Game/Game.lean): A public-coin game against an adaptive prover
* [Law.lean](ProtogaLattice/Spec/Compression/Game/Law.lean): The law of a game's outcome under a strategy
* [Restoration.lean](ProtogaLattice/Spec/Compression/Game/Restoration.lean): The state-restoration experiment of a game

`ProtogaLattice/Spec/Compression/Run/`

* [Statement.lean](ProtogaLattice/Spec/Compression/Run/Statement.lean): Registered run statements in the kind-15 prefix

`ProtogaLattice/Spec/Compression/Transcript/`

* [Schedule.lean](ProtogaLattice/Spec/Compression/Transcript/Schedule.lean): The transcript schedule of the standard kind-15 argument

`ProtogaLattice/Spec/Compression/Transfer/`

* [Lane.lean](ProtogaLattice/Spec/Compression/Transfer/Lane.lean): False-history experiment for a compressed v1 final proof

`ProtogaLattice/Spec/Compression/Verifier/`

* [Game.lean](ProtogaLattice/Spec/Compression/Verifier/Game.lean): The compression verifier as a public-coin game
* [Model.lean](ProtogaLattice/Spec/Compression/Verifier/Model.lean): The compression argument as data

`ProtogaLattice/Spec/FPrime/`

* [Transition.lean](ProtogaLattice/Spec/FPrime/Transition.lean): The augmented transition for a single application function

`ProtogaLattice/Spec/Folding/Boot/`

* [Basic.lean](ProtogaLattice/Spec/Folding/Boot/Basic.lean): PGL-Boot: the verifier of Figure 3, completeness and deterministic soundness

`ProtogaLattice/Spec/Folding/DigitReset/`

* [Digits.lean](ProtogaLattice/Spec/Folding/DigitReset/Digits.lean): Balanced ternary splitting and witness bounds for a 64-fold interval

`ProtogaLattice/Spec/Folding/Lane/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Lane/Acc.lean): DR-030: the stacked accumulator on the lane cube
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Lane/FrontEnd.lean): DR-030: the stacked front end on the lane cube
* [Refresh.lean](ProtogaLattice/Spec/Folding/Lane/Refresh.lean): The refresh front end on the lane cube: range-checked children at a radix
* [RefreshStep.lean](ProtogaLattice/Spec/Folding/Lane/RefreshStep.lean): The refresh step on the lane cube: range-checked children, then one fold of `K + 1` inputs
* [Schedule.lean](ProtogaLattice/Spec/Folding/Lane/Schedule.lean): DR-030: the run on the lane cube, the honest prover's tree and run, complete
* [Step.lean](ProtogaLattice/Spec/Folding/Lane/Step.lean): DR-030: the stacked step on the lane cube

`ProtogaLattice/Spec/Folding/Merged/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Merged/Acc.lean): DR-015: the accumulator with a carried point
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Merged/FrontEnd.lean): DR-015: one sum-check for Π_NC, Π_CCS and the accumulator's claims

`ProtogaLattice/Spec/Folding/PGLFold/`

* [Verifier.lean](ProtogaLattice/Spec/Folding/PGLFold/Verifier.lean): PGL-Fold: the verifier of Figure 2

`ProtogaLattice/Spec/Folding/SlackFold/`

* [Basic.lean](ProtogaLattice/Spec/Folding/SlackFold/Basic.lean): DR-001: PGL-Fold with a homogenizing slack, completeness and deterministic soundness

`ProtogaLattice/Spec/Folding/Stack/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Stack/Acc.lean): The stacked accumulator: one claim in `R ⊗ E` under ring multipliers
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Stack/FrontEnd.lean): The stacked step's front end: the merged sum-check, then one claim per instance
* [Schedule.lean](ProtogaLattice/Spec/Folding/Stack/Schedule.lean): The stacked step's run: the honest prover's tree and run, complete
* [Step.lean](ProtogaLattice/Spec/Folding/Stack/Step.lean): The stacked step: the stacked front end, then DR-001's fold at degree `1` on the stacked rows

`ProtogaLattice/Spec/Folding/TwoSlot/`

* [ReverseStages.lean](ProtogaLattice/Spec/Folding/TwoSlot/ReverseStages.lean): Reverse-walk visits and stage failure events
* [Schedule.lean](ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean): SuperNeo's two-slot schedule and refresh of the refresh slot
* [SchedulePending.lean](ProtogaLattice/Spec/Folding/TwoSlot/SchedulePending.lean): The pending fresh instances of each kind under the two-slot schedule

`ProtogaLattice/Spec/Folding/V1/`

* [Schedule.lean](ProtogaLattice/Spec/Folding/V1/Schedule.lean): Schedules of folds and boots
* [Step.lean](ProtogaLattice/Spec/Folding/V1/Step.lean): Corollary 1: a range proof on each fresh input, then DR-001's fold

`ProtogaLattice/Spec/IVC/Compiler/`

* [CCS.lean](ProtogaLattice/Spec/IVC/Compiler/CCS.lean): Reversible arithmetic CCS for HyperNova Definition 12
* [Model.lean](ProtogaLattice/Spec/IVC/Compiler/Model.lean): Uniform field-circuit compiler and update cost experiments
* [Public.lean](ProtogaLattice/Spec/IVC/Compiler/Public.lean): HyperNova Definition 12 public-instance encoding for four-word state transitions

`ProtogaLattice/Spec/IVC/Scheme/`

* [Construction2.lean](ProtogaLattice/Spec/IVC/Scheme/Construction2.lean): HyperNova's Construction 2 for one function, and DR-018's knowledge statement
* [DirectClose.lean](ProtogaLattice/Spec/IVC/Scheme/DirectClose.lean): The direct close of variant R at the abstract level
* [Experiment.lean](ProtogaLattice/Spec/IVC/Scheme/Experiment.lean): A game's draws as an adversary's uniform tape
* [Readings.lean](ProtogaLattice/Spec/IVC/Scheme/Readings.lean): Extraction from a reading of every step
* [StackV1.lean](ProtogaLattice/Spec/IVC/Scheme/StackV1.lean): The IVC's state hash pattern and its reasons to reject
* [Targets.lean](ProtogaLattice/Spec/IVC/Scheme/Targets.lean): DR-018's targets over the step on the lane cube in one slot
* [TwoSlot.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlot.lean): The two-slot IVC as an instance of Construction 2
* [TwoSlotCertificate.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotCertificate.lean): The two-slot IVC with a certificate log: the final verifier of variant L
* [TwoSlotCertificateRange.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotCertificateRange.lean): In-range collisions and the extractor of variant L as a function of the trace
* [TwoSlotHonestLog.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotHonestLog.lean): The honest prover's certificate log
* [TwoSlotIdealAbstract.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotIdealAbstract.lean): The ideal scheme of variant R at the abstract level, with the minimal final verifier
* [TwoSlotR.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotR.lean): Variant R of the two-slot IVC: the state, the hashes, the transitions and the final verifiers
* [TwoSlotRDirectClose.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRDirectClose.lean): Variant R: the direct close, its two final verifiers and its honest prover
* [TwoSlotRProver.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRProver.lean): Variant R: the honest certifier and the number of refresh folds
* [TwoSlotRProverExplicit.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRProverExplicit.lean): Variant R: the honest prover as a function
* [TwoSlotRSlotCompression.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRSlotCompression.lean): Variant R: the compression argument in place of the two lattice slot witnesses
* [TwoSlotRTags.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRTags.lean): The capacities of a certificate's hashes in variant R
* [TwoSlotV1.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotV1.lean): The two-slot IVC over the light and the refresh step on the lane cube
* [V1.lean](ProtogaLattice/Spec/IVC/Scheme/V1.lean): DR-018's IVC over the step on the lane cube in one slot

`ProtogaLattice/Spec/Nebula/Memory/`

* [MemoryTrace.lean](ProtogaLattice/Spec/Nebula/Memory/MemoryTrace.lean): The memory-event model of the WASM relation's Rocq proof
* [Plan.lean](ProtogaLattice/Spec/Nebula/Memory/Plan.lean): The memory plan: its geometry, its images and their rules
* [Records.lean](ProtogaLattice/Spec/Nebula/Memory/Records.lean): The memory records: accesses, slots, tuples and multisets
* [Reference.lean](ProtogaLattice/Spec/Nebula/Memory/Reference.lean): The reference memory: cells, accesses, executions and snapshots
* [Rows.lean](ProtogaLattice/Spec/Nebula/Memory/Rows.lean): The memory rows of one step and their running products
* [Setup.lean](ProtogaLattice/Spec/Nebula/Memory/Setup.lean): The verifier setup of a memory check
* [SlotPlan.lean](ProtogaLattice/Spec/Nebula/Memory/SlotPlan.lean): The slot plan rules and the order of a row's events

`ProtogaLattice/Spec/Parameters/`

* [Binding.lean](ProtogaLattice/Spec/Parameters/Binding.lean): v1's binding route: the binding break's bound, its MSIS instance and the extractor's search
* [Knowledge.lean](ProtogaLattice/Spec/Parameters/Knowledge.lean): v1's knowledge errors: rounds, `Er(k; N)` and tree sizes
* [LaneSecurity.lean](ProtogaLattice/Spec/Parameters/LaneSecurity.lean): Knowledge errors and extraction for the interactive v1 lane fold
* [Memory.lean](ProtogaLattice/Spec/Parameters/Memory.lean): The memory geometries of the WASM sizes and their fingerprint bits at v1
* [ModuleSISGame.lean](ProtogaLattice/Spec/Parameters/ModuleSISGame.lean): Module-SIS experiment shared with Paper 2, Definition 10.1 and Theorem 10.2
* [Modulus.lean](ProtogaLattice/Spec/Parameters/Modulus.lean): v1's modulus: DR-022's prime `2^64 − 59`
* [Profile.lean](ProtogaLattice/Spec/Parameters/Profile.lean): v1's parameters: derived bounds, sizes, validity and the MSIS instances
* [Ring.lean](ProtogaLattice/Spec/Parameters/Ring.lean): v1's ring: `F_q[X]/(X^64 + 1)` over `2^64 − 59`, and Akita's rings `X^d + 1`
* [TwoSlot.lean](ProtogaLattice/Spec/Parameters/TwoSlot.lean): Norm bounds of the two-slot schedule at `T = 128` and cap `64`
* [V1.lean](ProtogaLattice/Spec/Parameters/V1.lean): v1's parameter profile

`ProtogaLattice/Spec/Security/Evidence/`

* [PrimitiveOutputCutoff.lean](ProtogaLattice/Spec/Security/Evidence/PrimitiveOutputCutoff.lean): Exact zero advantage below the minimum lengths of framed primitive evidence

`ProtogaLattice/Spec/Security/ModuleSIS/`

* [Experiment.lean](ProtogaLattice/Spec/Security/ModuleSIS/Experiment.lean): The stateless Module-SIS oracle on column-first coefficient matrices
* [FramedMSIS.lean](ProtogaLattice/Spec/Security/ModuleSIS/FramedMSIS.lean): Removing the application from canonical DR-018 A3 evidence
* [Oracle.lean](ProtogaLattice/Spec/Security/ModuleSIS/Oracle.lean): Uniform-matrix oracle success for Paper 2, Definition 10.1
* [Read.lean](ProtogaLattice/Spec/Security/ModuleSIS/Read.lean): Reading a Paper 2 integer witness from a solver's output tape
* [ReductionRun.lean](ProtogaLattice/Spec/Security/ModuleSIS/ReductionRun.lean): Shared raw-tape interface for the Paper 2 reduction and PGL machine
* [Reply.lean](ProtogaLattice/Spec/Security/ModuleSIS/Reply.lean): Framing raw solver bits for the fixed-width Paper 2 reply
* [Tapes.lean](ProtogaLattice/Spec/Security/ModuleSIS/Tapes.lean): The finite tape contents of a Paper 2 outer-machine step
* [Width.lean](ProtogaLattice/Spec/Security/ModuleSIS/Width.lean): Reading the Paper 2 reply width from the reduction's public input
* [Wire.lean](ProtogaLattice/Spec/Security/ModuleSIS/Wire.lean): Paper 2 integer witness encoding (formal-math, PaperDefs/Common/Encodings.lean)

`ProtogaLattice/Spec/Security/Oracle/`

* [Oracle.lean](ProtogaLattice/Spec/Security/Oracle/Oracle.lean): Adaptive oracle computations and the random oracle's escape bound

`ProtogaLattice/Spec/Security/Oracle/Keys/`

* [IdealKeyDistribution.lean](ProtogaLattice/Spec/Security/Oracle/Keys/IdealKeyDistribution.lean): Coupling the ideal DR-011 sampler to uniform coefficients
* [IdealKeyOracle.lean](ProtogaLattice/Spec/Security/Oracle/Keys/IdealKeyOracle.lean): DR-011 queries to one ideal SHAKE oracle
* [KeyOracleGame.lean](ProtogaLattice/Spec/Security/Oracle/Keys/KeyOracleGame.lean): DR-011 key access in VCVio

`ProtogaLattice/Spec/Security/StateHash/`

* [Domains.lean](ProtogaLattice/Spec/Security/StateHash/Domains.lean): Message lengths at the two DR-008 domains used by state-hash binding
* [FramedStateHash.lean](ProtogaLattice/Spec/Security/StateHash/FramedStateHash.lean): Canonical fields and output capacity for the framed DR-018 state-hash game
* [Ideal.lean](ProtogaLattice/Spec/Security/StateHash/Ideal.lean): The ideal-function comparison for DR-018 A2
* [KeyedStateHash.lean](ProtogaLattice/Spec/Security/StateHash/KeyedStateHash.lean): State-hash evidence tied to the setup used by reverse extraction

`ProtogaLattice/Spec/Transcript/Code/`

* [Agreement.lean](ProtogaLattice/Spec/Transcript/Code/Agreement.lean): Mutual correlated agreement
* [AgreementInstance.lean](ProtogaLattice/Spec/Transcript/Code/AgreementInstance.lean): Mutual correlated agreement at v1's radius
* [Basic.lean](ProtogaLattice/Spec/Transcript/Code/Basic.lean): Codes: distance, erasure correction and linear codes
* [Commit.lean](ProtogaLattice/Spec/Transcript/Code/Commit.lean): Committing an interleaved word in a hash tree
* [Extension.lean](ProtogaLattice/Spec/Transcript/Code/Extension.lean): The extension code of a linear code
* [Interleave.lean](ProtogaLattice/Spec/Transcript/Code/Interleave.lean): Interleaved codes
* [ReedSolomon.lean](ProtogaLattice/Spec/Transcript/Code/ReedSolomon.lean): The Reed-Solomon code on distinct points

`ProtogaLattice/Spec/Transcript/Duplex/`

* [GameCompile.lean](ProtogaLattice/Spec/Transcript/Duplex/GameCompile.lean): A public-coin game compiled over the duplex sponge
* [Model.lean](ProtogaLattice/Spec/Transcript/Duplex/Model.lean): DR-008's duplex sponge, as a computation that calls its permutation

`ProtogaLattice/Spec/Transcript/FiatShamir/`

* [Transcript.lean](ProtogaLattice/Spec/Transcript/FiatShamir/Transcript.lean): v1's Fiat–Shamir transcript: operations, frames, requests and samplers

`ProtogaLattice/Spec/Transcript/HashTree/`

* [Root.lean](ProtogaLattice/Spec/Transcript/HashTree/Root.lean): The root of a hash tree as a computation on the permutation
* [Tree.lean](ProtogaLattice/Spec/Transcript/HashTree/Tree.lean): A Merkle tree on DR-008's duplex sponge

`PGLToMathlib/Algebra/MvPolynomial/`

* [Grid.lean](PGLToMathlib/Algebra/MvPolynomial/Grid.lean): Polynomials that vanish on a grid of a sampling set
* [SchwartzZippel.lean](PGLToMathlib/Algebra/MvPolynomial/SchwartzZippel.lean): The Schwartz–Zippel lemma over sampling sets

`PGLToMathlib/Data/Fintype/`

* [Perm.lean](PGLToMathlib/Data/Fintype/Perm.lean): Permutations that extend a partial injection

`PGLToMathlib/Data/Int/`

* [Digits.lean](PGLToMathlib/Data/Int/Digits.lean): Signed and balanced digits of integers

`tests/Compression/`

* [CheckpointRegression.lean](tests/Compression/CheckpointRegression.lean): Checkpoint loss and rejection boundaries of the registered kind-15 verifier
* [CompressionAlgebra.lean](tests/Compression/CompressionAlgebra.lean): The compression algebra: ring equations at a point, batching and the committed key
* [CompressionGame.lean](tests/Compression/CompressionGame.lean): The compression games: public-coin games, state restoration and the sum-check
* [CompressionLane.lean](tests/Compression/CompressionLane.lean): The claims of the compression argument on the lane cube: soundness, completeness and the error at v1
* [CompressionLib.lean](tests/Compression/CompressionLib.lean): The compression libraries: cubes, roots, densities, sum-check rounds and logUp
* [CompressionVerifier.lean](tests/Compression/CompressionVerifier.lean): The compression verifier: its game and its soundness bound with ideal openings
* [GameCompile.lean](tests/Compression/GameCompile.lean): The compile theorem at a game of one message and one challenge
* [GameCompileComposed.lean](tests/Compression/GameCompileComposed.lean): The composed bound of the compiled verifier at two rounds
* [GameCompileHandles.lean](tests/Compression/GameCompileHandles.lean): A codec for a game with finite messages, and the direct close's game with handles
* [GameCompileJoint.lean](tests/Compression/GameCompileJoint.lean): The compiled verifier and an event of its queries on one permutation, at two rounds
* [GameCompileNecessity.lean](tests/Compression/GameCompileNecessity.lean): The compile bound fails without the condition on the draws
* [GameCompileNumbers.lean](tests/Compression/GameCompileNumbers.lean): The compiled bound at `2^64` queries, runs of six draws and density `2^-119`
* [GameCompileRate8.lean](tests/Compression/GameCompileRate8.lean): The compile theorem at rate 8 and capacity 4
* [GameCompileSimulator.lean](tests/Compression/GameCompileSimulator.lean): The simulator's bound at a game of one challenge
* [GameCompileSimulatorRound.lean](tests/Compression/GameCompileSimulatorRound.lean): The simulator's bound at a game with a message, against an adversary that queries
* [OpeningAssumption.lean](tests/Compression/OpeningAssumption.lean): Regressions for the assumption on the opening argument
* [OpeningCanonicalCodes.lean](tests/Compression/OpeningCanonicalCodes.lean): Canonical codes of the committed game at the two toy protocols
* [PrivateCoin.lean](tests/Compression/PrivateCoin.lean): A run with a coin of the experiment's own is the run of no prover without coins

`tests/Exec/`

* [ExecBatch8.lean](tests/Exec/ExecBatch8.lean): Eight-column prepared evaluation batch audits
* [ExecBlockHistory.lean](tests/Exec/ExecBlockHistory.lean): Block witness search on a cyclic application and a one-step v1 application
* [ExecBoot.lean](tests/Exec/ExecBoot.lean): PGL-Boot and DR-004's repaired boot as an executable reference
* [ExecCCS.lean](tests/Exec/ExecCCS.lean): A CCS over `ℤ_q` as an executable reference: satisfaction, θ, the encoding and the public state
* [ExecChallenge.lean](tests/Exec/ExecChallenge.lean): DR-023's challenge decoder: known answers and its law
* [ExecCircuit.lean](tests/Exec/ExecCircuit.lean): The circuit framework: rows `a · b + s⁷ = c`, the bridge to v1's CCS, and Poseidon2 re-proved in it
* [ExecDirectFile.lean](tests/Exec/ExecDirectFile.lean): DR-041 direct file framing and replay on registered v1 one-step lanes
* [ExecDirectFresh.lean](tests/Exec/ExecDirectFresh.lean): Direct-assignment fresh-only compression targets and axiom audit
* [ExecDuplex.lean](tests/Exec/ExecDuplex.lean): DR-008's duplex against the Python reference
* [ExecFiatShamir.lean](tests/Exec/ExecFiatShamir.lean): v1's Fiat–Shamir transcript
* [ExecFold.lean](tests/Exec/ExecFold.lean): DR-001's fold at `k = 1` as an executable reference
* [ExecGadgets.lean](tests/Exec/ExecGadgets.lean): The circuit framework's first gadgets: bits, tests, selection, decomposition, the sampler of `C`
* [ExecGolden.lean](tests/Exec/ExecGolden.lean): The Poseidon2 circuit, the setup and the golden vector
* [ExecHash.lean](tests/Exec/ExecHash.lean): SHAKE128 and SHAKE256 known-answer tests
* [ExecHeterogeneousFresh.lean](tests/Exec/ExecHeterogeneousFresh.lean): Joint extraction for the live create circuit dimensions
* [ExecJointBlock.lean](tests/Exec/ExecJointBlock.lean): Geometry, packing and routing for joint memory steps
* [ExecJointDirect.lean](tests/Exec/ExecJointDirect.lean): Joint execution from the direct opening
* [ExecJointEndpoints.lean](tests/Exec/ExecJointEndpoints.lean): DR-041. Ordered joint executions over committed memory
* [ExecJointLive.lean](tests/Exec/ExecJointLive.lean): One registered compression format per vector of joint step counts
* [ExecJointMemory.lean](tests/Exec/ExecJointMemory.lean): Exact memory in one bounded application run
* [ExecJointRegistration.lean](tests/Exec/ExecJointRegistration.lean): Security of compressed joint application blocks
* [ExecJointSecurity.lean](tests/Exec/ExecJointSecurity.lean): Audit of joint knowledge and soundness for compressed proof files
* [ExecLane.lean](tests/Exec/ExecLane.lean): DR-030's executable step on the lane cube
* [ExecLaneCircuit.lean](tests/Exec/ExecLaneCircuit.lean): DR-030's F′ on the lane cube: its gadgets
* [ExecLaneFPrime.lean](tests/Exec/ExecLaneFPrime.lean): `F'` on the lane cube, its IVC and its package: DR-030's unit H4
* [ExecLaneFinal.lean](tests/Exec/ExecLaneFinal.lean): The compressed final verifier and IVC knowledge with compressed final proofs on the lane cube
* [ExecLaneKernels.lean](tests/Exec/ExecLaneKernels.lean): The lane prover's kernels as Lean identities
* [ExecLaneRefresh.lean](tests/Exec/ExecLaneRefresh.lean): The executable refresh step on the lane cube
* [ExecMemory.lean](tests/Exec/ExecMemory.lean): WASM geometry and memory circuit checks
* [ExecMemoryModel.lean](tests/Exec/ExecMemoryModel.lean): Memory fingerprints, geometries and catalog events
* [ExecMerged.lean](tests/Exec/ExecMerged.lean): DR-015's merged sum-check, executable: the round messages, the closed forms and the prover
* [ExecOrbit63.lean](tests/Exec/ExecOrbit63.lean): Axiom audits for the scaled dyadic commitment transform
* [ExecPieceInner.lean](tests/Exec/ExecPieceInner.lean): Checks for the linked create's inner CBOR fields
* [ExecPieceMetadata.lean](tests/Exec/ExecPieceMetadata.lean): Canonical create metadata decoder checks
* [ExecPieceWire.lean](tests/Exec/ExecPieceWire.lean): Checks for the linked create proof envelope
* [ExecPoseidon2.lean](tests/Exec/ExecPoseidon2.lean): Poseidon2 known-answer tests
* [ExecRange.lean](tests/Exec/ExecRange.lean): DR-003's range proof as an executable reference
* [ExecRq.lean](tests/Exec/ExecRq.lean): The executable ring `R_q` and its byte interfaces
* [ExecTwoSlotReader.lean](tests/Exec/ExecTwoSlotReader.lean): Executable checks for slot selection, rejection and a refresh of the refresh slot

`tests/Meta/`

* [AccVerifierCompleteAxioms.lean](tests/Meta/AccVerifierCompleteAxioms.lean): Axiom audit for the completeness of the compiled accumulation verifier's circuit
* [AccVerifierSoundAxioms.lean](tests/Meta/AccVerifierSoundAxioms.lean): Axiom audit for the soundness of the compiled accumulation verifier's circuit
* [AccumulationAgreementAxioms.lean](tests/Meta/AccumulationAgreementAxioms.lean): Axiom audit for the agreement lemmas of the accumulation step's knowledge soundness
* [AccumulationCompiledAxioms.lean](tests/Meta/AccumulationCompiledAxioms.lean): Axiom audit for the compiled accumulation step
* [AccumulationCompiledBridgeAxioms.lean](tests/Meta/AccumulationCompiledBridgeAxioms.lean): Axiom audit for the path and the squeeze-event bridge of the compiled accumulation step
* [AccumulationCompiledCountAxioms.lean](tests/Meta/AccumulationCompiledCountAxioms.lean): Axiom audit for the counting side of the compiled accumulation step
* [AccumulationCompiledParseAxioms.lean](tests/Meta/AccumulationCompiledParseAxioms.lean): Axiom audit for the parsing of the compiled accumulation step's transcript
* [AccumulationCompiledPathAxioms.lean](tests/Meta/AccumulationCompiledPathAxioms.lean): Axiom audit for the squeeze events of the compiled accumulation step
* [AccumulationCompiledSoundAxioms.lean](tests/Meta/AccumulationCompiledSoundAxioms.lean): Axiom audit for the knowledge soundness of the compiled accumulation step
* [AccumulationDensitiesAxioms.lean](tests/Meta/AccumulationDensitiesAxioms.lean): Axiom audit for the stand-alone density lemmas of the hash accumulation step
* [AccumulationGameAxioms.lean](tests/Meta/AccumulationGameAxioms.lean): Axiom audit for the game of one step of hash-based accumulation
* [AccumulationJoinAxioms.lean](tests/Meta/AccumulationJoinAxioms.lean): Axiom audit for the join of the code commitment and the accumulation relation
* [AccumulationRelationAxioms.lean](tests/Meta/AccumulationRelationAxioms.lean): Axiom audit for the relations of hash-based accumulation
* [AccumulationRoundsAxioms.lean](tests/Meta/AccumulationRoundsAxioms.lean): Axiom audit for the round functions of the two sum-checks of hash-based accumulation
* [AccumulationSoundAxioms.lean](tests/Meta/AccumulationSoundAxioms.lean): Axiom audit for the knowledge soundness of one step of hash-based accumulation
* [AdaptiveSecurityAxioms.lean](tests/Meta/AdaptiveSecurityAxioms.lean): Axiom checks for the adaptive fold and history security games
* [AdaptiveSecurityStageAxioms.lean](tests/Meta/AdaptiveSecurityStageAxioms.lean): Axiom checks for adaptive fold and history lemmas, part 2
* [AuditNegative.lean](tests/Meta/AuditNegative.lean): What `#audit_axioms` rejects
* [AxiomAudit.lean](tests/Meta/AxiomAudit.lean): The fail-closed axiom audit command
* [CanonicalCodesAxioms.lean](tests/Meta/CanonicalCodesAxioms.lean): Axiom audit for the canonical codes and the composition of bounded machines
* [CertificateLongRunAxioms.lean](tests/Meta/CertificateLongRunAxioms.lean): Axiom audit for the certificate log and the long runs of the two-slot IVC under variant L
* [CloseConsistencyAxioms.lean](tests/Meta/CloseConsistencyAxioms.lean): Axiom audit for the accumulator's claims as one form in its coefficients and one opening
* [CloseConsistencyV1Axioms.lean](tests/Meta/CloseConsistencyV1Axioms.lean): Axiom audit for the check on the two tables at v1
* [CloseLaneAxioms.lean](tests/Meta/CloseLaneAxioms.lean): Axiom audit for the closing lane of variant R: its meaning, its size and the variant's hashes
* [CodeCommitmentAxioms.lean](tests/Meta/CodeCommitmentAxioms.lean): Axiom audit for linear codes, the interleaved code commitment and its extractor
* [CompileGroundworkAxioms.lean](tests/Meta/CompileGroundworkAxioms.lean): Axiom audit for the permutation-model groundwork of the Fiat-Shamir compilation
* [CompressedOpeningAxioms.lean](tests/Meta/CompressedOpeningAxioms.lean): Axiom checks for the Akita compressed opening verifier and soundness proofs
* [CoordinateClaimAxioms.lean](tests/Meta/CoordinateClaimAxioms.lean): Axiom audit for the coordinate claim: the tower, the subfield sum-check and the reduction
* [CorrelatedAgreementAxioms.lean](tests/Meta/CorrelatedAgreementAxioms.lean): Axiom audit for correlated agreement of Reed-Solomon codes within unique decoding
* [CubeCellsNonVacuity.lean](tests/Meta/CubeCellsNonVacuity.lean): Non-vacuity of the cube members' completeness
* [DirectCloseAccHonestAxioms.lean](tests/Meta/DirectCloseAccHonestAxioms.lean): Axiom audit for the honest prover of the direct close past the first refresh
* [DirectCloseAccSetupAxioms.lean](tests/Meta/DirectCloseAccSetupAxioms.lean): Axiom audit for the register and the setup of the direct close past the first refresh
* [DirectCloseAccumulatedAxioms.lean](tests/Meta/DirectCloseAccumulatedAxioms.lean): Axiom audit for the accumulator digests of a claim whose extraction is a history, and for
* [DirectCloseArguedAxioms.lean](tests/Meta/DirectCloseArguedAxioms.lean): Axiom audit for the final composition around any argument with public rounds
* [DirectCloseAxioms.lean](tests/Meta/DirectCloseAxioms.lean): Axiom audit for the direct close of variant R
* [DirectCloseCubedAxioms.lean](tests/Meta/DirectCloseCubedAxioms.lean): Axiom audit for the cube members, the second register and the count with cube members
* [DirectCloseFreeAxioms.lean](tests/Meta/DirectCloseFreeAxioms.lean): Axiom audit for the paths of a game, the main sum-check on two committed tables along a
* [DirectCloseHiddenAxioms.lean](tests/Meta/DirectCloseHiddenAxioms.lean): Axiom audit for the register that keeps each accumulator's points committed
* [DirectCloseHiddenHonestAxioms.lean](tests/Meta/DirectCloseHiddenHonestAxioms.lean): Axiom audit for the honest table of the register that keeps the points committed
* [DirectCloseHiddenSharedAxioms.lean](tests/Meta/DirectCloseHiddenSharedAxioms.lean): Axiom audit for the register with committed points and each `D` named once
* [DirectCloseHiddenSolvedAxioms.lean](tests/Meta/DirectCloseHiddenSolvedAxioms.lean): Axiom audit for the register whose message leaves out the values its last check is
* [DirectCloseHiddenSplitAxioms.lean](tests/Meta/DirectCloseHiddenSplitAxioms.lean): Axiom audit for the register with each `µ` named with its word and three elements in
* [DirectCloseHonestAxioms.lean](tests/Meta/DirectCloseHonestAxioms.lean): Axiom audit for the honest prover of the register of the direct close with drawn positions
* [DirectCloseIdealLaneAxioms.lean](tests/Meta/DirectCloseIdealLaneAxioms.lean): Axiom audit for the ideal closing lane of the direct close
* [DirectCloseModePin.lean](tests/Meta/DirectCloseModePin.lean): The mode of the closing lane: the five claims of the register in the deployed mode
* [DirectCloseMovedAxioms.lean](tests/Meta/DirectCloseMovedAxioms.lean): Axiom audit for the register with committed points on a rearranged table
* [DirectClosePairMainAxioms.lean](tests/Meta/DirectClosePairMainAxioms.lean): Axiom audit for the main sum-check on two committed tables and the committed tables of
* [DirectClosePastRefreshAxioms.lean](tests/Meta/DirectClosePastRefreshAxioms.lean): Axiom audit for the register with cubes past the first refresh
* [DirectCloseRegisterAxioms.lean](tests/Meta/DirectCloseRegisterAxioms.lean): Axiom audit for the closing lane in the register of the direct close
* [DirectCloseSetupAxioms.lean](tests/Meta/DirectCloseSetupAxioms.lean): Axiom audit for the register and the setup of the direct close with drawn positions
* [DirectCloseSimulatorAxioms.lean](tests/Meta/DirectCloseSimulatorAxioms.lean): Axiom audit for the simulator behind the compiled direct-close verifier
* [DirectCloseSolvedEveryAxioms.lean](tests/Meta/DirectCloseSolvedEveryAxioms.lean): Axiom audit for the lift of every prover of the game around an argument, and of a register with a reduced message
* [DirectCloseSolvedMovedAxioms.lean](tests/Meta/DirectCloseSolvedMovedAxioms.lean): Axiom audit for the register with every reduction of its message on a rearranged table
* [DirectCloseWitnessAxioms.lean](tests/Meta/DirectCloseWitnessAxioms.lean): Axiom audit for the witnesses of the final proof's table game
* [EncodeWeightsAxioms.lean](tests/Meta/EncodeWeightsAxioms.lean): Axiom audit for the claims on a codeword as linear forms in its message
* [ExecIVCAxioms.lean](tests/Meta/ExecIVCAxioms.lean): Axiom checks for Exec.IVC and Protocols.IVC lemmas
* [ExistsImplicationLint.lean](tests/Meta/ExistsImplicationLint.lean): Implications under an existential
* [ExplicitAudit.lean](tests/Meta/ExplicitAudit.lean): The fail-closed audit of explicit definitions
* [ExplicitAuditNegative.lean](tests/Meta/ExplicitAuditNegative.lean): What `#audit_explicit` rejects
* [FinalAlignedInstanceAxioms.lean](tests/Meta/FinalAlignedInstanceAxioms.lean): Axiom audit for the chain to an instance of the milestone for the final register
* [FinalArguedInstanceAxioms.lean](tests/Meta/FinalArguedInstanceAxioms.lean): Axiom audit for the truncated-table instance around any argument with public rounds
* [FinalCompositionAxioms.lean](tests/Meta/FinalCompositionAxioms.lean): Axiom audit for the final verifier and the conditional end-to-end bound
* [FinalHonestAxioms.lean](tests/Meta/FinalHonestAxioms.lean): Axiom audit for the honest families of the final composition
* [FinalKeyedAxioms.lean](tests/Meta/FinalKeyedAxioms.lean): Axiom audit for the keyed codes of the table game and the codes that extend others
* [FinalLevelAxioms.lean](tests/Meta/FinalLevelAxioms.lean): Axiom audit for the level and the numbers of the milestone of the final composition
* [FinalMilestoneAxioms.lean](tests/Meta/FinalMilestoneAxioms.lean): Axiom audit for the repaired milestone of the final composition
* [FinalPlanAxioms.lean](tests/Meta/FinalPlanAxioms.lean): Axiom audit for the plans of the games and the honest prover that plays them
* [FinalSeparatedAxioms.lean](tests/Meta/FinalSeparatedAxioms.lean): Axiom audit for the milestone with the honest machines at profiles of their own, and
* [FinalWitnessAxioms.lean](tests/Meta/FinalWitnessAxioms.lean): Axiom audit for the maps of game trees and the instance of the final composition
* [FreeObjectLint.lean](tests/Meta/FreeObjectLint.lean): Hypotheses on a free object
* [FreeRegisterAxioms.lean](tests/Meta/FreeRegisterAxioms.lean): Axiom audit for the game on any first table as the game of a register
* [GameCompileAxioms.lean](tests/Meta/GameCompileAxioms.lean): Axiom audit for the compilation of a public-coin game over the duplex sponge
* [GameCompileSimulatorAxioms.lean](tests/Meta/GameCompileSimulatorAxioms.lean): Axiom audit for the simulator of a compiled verifier as one prover with coins
* [HashTreeAxioms.lean](tests/Meta/HashTreeAxioms.lean): Axiom audit for the hash tree on the sponge and its straight-line reader
* [HistoryPhysicalAxioms.lean](tests/Meta/HistoryPhysicalAxioms.lean): Axiom checks for one-fold extraction on the physical permutation
* [HistoryReplayReductionAxioms.lean](tests/Meta/HistoryReplayReductionAxioms.lean): Axiom checks for clear-file history replay and recovery
* [HistoryStackingAxioms.lean](tests/Meta/HistoryStackingAxioms.lean): Axiom checks for the physical stacking challenge and its full-output retries
* [KeyAndFoldCostAxioms.lean](tests/Meta/KeyAndFoldCostAxioms.lean): Axiom checks for the finite machines used by the v1 cost claims
* [LaneRefreshAxioms.lean](tests/Meta/LaneRefreshAxioms.lean): Axiom audit for the refresh step on the lane cube
* [LaneRefreshExecAxioms.lean](tests/Meta/LaneRefreshExecAxioms.lean): Axiom audit for the non-interactive refresh step on the lane cube
* [NonVacuity.lean](tests/Meta/NonVacuity.lean): Non-vacuity of the soundness targets
* [Notation.lean](tests/Meta/Notation.lean): Notation shared by the test files
* [OpeningArgumentAxioms.lean](tests/Meta/OpeningArgumentAxioms.lean): Axiom audit for the assumption on the opening argument
* [PremiseAudit.lean](tests/Meta/PremiseAudit.lean): Claims theorem and premise audit command
* [PremiseCensus.lean](tests/Meta/PremiseCensus.lean): Explicit claims and their checked premise list
* [ProfileReductionAxioms.lean](tests/Meta/ProfileReductionAxioms.lean): Axiom checks for security reductions and machine costs
* [RStepAxioms.lean](tests/Meta/RStepAxioms.lean): Axiom audit for the step circuits of variant R
* [RStepIdealAxioms.lean](tests/Meta/RStepIdealAxioms.lean): Axiom audit for the ideal step circuits of variant R
* [RecursiveUpdateAxioms.lean](tests/Meta/RecursiveUpdateAxioms.lean): Axiom checks for recursive update machines
* [SimulatorFollowupsAxioms.lean](tests/Meta/SimulatorFollowupsAxioms.lean): Axiom audit for the simulator's bound at variant R's sizes, its numbers and its test
* [SpotDeciderAxioms.lean](tests/Meta/SpotDeciderAxioms.lean): Axiom audit for the spot-check decider of a hash accumulator
* [StatementLint.lean](tests/Meta/StatementLint.lean): Statement linters and their report
* [StatementLintTest.lean](tests/Meta/StatementLintTest.lean): What the statement linters report
* [StructurePropFieldLint.lean](tests/Meta/StructurePropFieldLint.lean): Structure fields that hold a proposition or a predicate
* [SystematicConsistencyAxioms.lean](tests/Meta/SystematicConsistencyAxioms.lean): Axiom audit for a message and its interpolant's coefficients, tied at one random point
* [TwoAccumulatorAxioms.lean](tests/Meta/TwoAccumulatorAxioms.lean): Axiom audit for the two-slot schedule, reader and reverse walk
* [TwoSlotChainAxioms.lean](tests/Meta/TwoSlotChainAxioms.lean): Axiom audit for the two-slot run on the lane cube
* [TwoSlotClassesAxioms.lean](tests/Meta/TwoSlotClassesAxioms.lean): Axiom audit for the machine classes at which the two-slot knowledge hypotheses hold
* [TwoSlotFoldKnowledgeAxioms.lean](tests/Meta/TwoSlotFoldKnowledgeAxioms.lean): Axiom audit for the two-slot fold's special soundness on trees and the open step above it
* [TwoSlotIdealAxioms.lean](tests/Meta/TwoSlotIdealAxioms.lean): Axiom audit for the ideal scheme of variant R at the abstract level
* [TwoSlotIdealNonVacuity.lean](tests/Meta/TwoSlotIdealNonVacuity.lean): Non-vacuity of the ideal scheme of variant R at the abstract level
* [TwoSlotInstanceAxioms.lean](tests/Meta/TwoSlotInstanceAxioms.lean): Axiom audit for the two-slot IVC on the lane cube and its checked-witness verifier
* [TwoSlotLongRunAxioms.lean](tests/Meta/TwoSlotLongRunAxioms.lean): Axiom audit for the additive one-fold knowledge assumption of the two-slot scheme and its long runs
* [TwoSlotRAxioms.lean](tests/Meta/TwoSlotRAxioms.lean): Axiom audit for the specification of variant R
* [TwoSlotRCompleteAxioms.lean](tests/Meta/TwoSlotRCompleteAxioms.lean): Axiom audit for the completeness of variant R
* [TwoSlotRGapsAxioms.lean](tests/Meta/TwoSlotRGapsAxioms.lean): Audit of variant R's counted final verifier, encoder-only code and commitment bounds
* [TwoSlotRHonestExtractAxioms.lean](tests/Meta/TwoSlotRHonestExtractAxioms.lean): Axiom audit for the extractor of variant R's ideal scheme on the honest claim
* [TwoSlotRProverExplicitAxioms.lean](tests/Meta/TwoSlotRProverExplicitAxioms.lean): Audit of the explicit honest prover of variant R
* [TwoSlotRResidualsAxioms.lean](tests/Meta/TwoSlotRResidualsAxioms.lean): Audit of variant R's honest run and commitment lower bounds
* [TwoSlotRStatementAxioms.lean](tests/Meta/TwoSlotRStatementAxioms.lean): Audit of variant R's whole-verifier calls, proof size and honest prover's calls
* [TwoSlotRWalkAxioms.lean](tests/Meta/TwoSlotRWalkAxioms.lean): Axiom audit for the extractor's walk on the honest claim of variant R
* [TwoSlotRefreshGadgetAxioms.lean](tests/Meta/TwoSlotRefreshGadgetAxioms.lean): Axiom audit for the refresh fold verifier of the two-slot step circuit
* [TwoSlotScheduledAxioms.lean](tests/Meta/TwoSlotScheduledAxioms.lean): Axiom audit for runs on the two-slot schedule and the rest block
* [TwoSlotSchemeAxioms.lean](tests/Meta/TwoSlotSchemeAxioms.lean): Axiom audit for the two-slot IVC scheme, its frame verifier and its norm bounds
* [TwoSlotStepAxioms.lean](tests/Meta/TwoSlotStepAxioms.lean): Axiom audit for the two-slot step circuits, their light verifier and their layouts
* [TwoSlotStepCompleteAxioms.lean](tests/Meta/TwoSlotStepCompleteAxioms.lean): Axiom audit for the completeness, the size and the span layout of the two-slot step circuits
* [TwoSlotV1ClosureAxioms.lean](tests/Meta/TwoSlotV1ClosureAxioms.lean): Axiom audit for the refresh step circuit's size and the two-slot step circuits at v1
* [UnusedPropHypLint.lean](tests/Meta/UnusedPropHypLint.lean): Unused propositional hypotheses of a theorem
* [WeightStructureAxioms.lean](tests/Meta/WeightStructureAxioms.lean): Axiom audit for the structure of the weight tables: which of them a sum-check can replace
* [WeightTableCostAxioms.lean](tests/Meta/WeightTableCostAxioms.lean): Axiom audit for the verifier's cost of the weight tables, in multiplications

`tests/Paper/`

* [AuthorPoints.lean](tests/Paper/AuthorPoints.lean): Two improvements to the paper: quotients in a basis, a smaller MSIS bound
* [Claims.lean](tests/Paper/Claims.lean): The paper's claims: Sections 2 and 5, Figures 2 and 3, Lemma 1 and Table 3
* [Counterexamples.lean](tests/Paper/Counterexamples.lean): Counterexamples to Section 5.2 as printed
* [Extraction.lean](tests/Paper/Extraction.lean): Extraction: rewinding, MSIS binding and explicit bounds
* [RangeProof.lean](tests/Paper/RangeProof.lean): Appendix C: the sumcheck, Π_NC and the Neo embedding
* [SchwartzZippel.lean](tests/Paper/SchwartzZippel.lean): Lemma 1: Schwartz–Zippel over a sampling set

`tests/Research/`

* [CycloRefresh.lean](tests/Research/CycloRefresh.lean): Axiom audit for the experimental Cyclo refresh proofs
* [SingleRefresh.lean](tests/Research/SingleRefresh.lean): Axiom audit for the single-accumulator host experiment
* [SingleWarp.lean](tests/Research/SingleWarp.lean): Axiom audit for the experimental WARP decoder

`tests/Research/CycloRefresh/`

* [Budget.lean](tests/Research/CycloRefresh/Budget.lean): Expected replay work and the loss from a fixed cutoff
* [Chain.lean](tests/Research/CycloRefresh/Chain.lean): Reverse induction through a single sequence of refreshes
* [Checkpoint.lean](tests/Research/CycloRefresh/Checkpoint.lean): Projecting a certified terminal outcome to the running commitment
* [Checks.lean](tests/Research/CycloRefresh/Checks.lean): Replay cutoffs, missing alternatives and a 209-step counter example
* [Composition.lean](tests/Research/CycloRefresh/Composition.lean): Application history and error bounds for paired reset transcripts
* [Fork.lean](tests/Research/CycloRefresh/Fork.lean): Opening eleven reset columns from aligned challenge pairs
* [Interval.lean](tests/Research/CycloRefresh/Interval.lean): Balanced ternary recovery in the shifted accumulator
* [Loss.lean](tests/Research/CycloRefresh/Loss.lean): Two-refresh extraction loss with checkpoint, range and timeout costs
* [Nested.lean](tests/Research/CycloRefresh/Nested.lean): The two-refresh replay schedule and its finite error and work bounds
* [Opening.lean](tests/Research/CycloRefresh/Opening.lean): Commitment and norm of the reconstructed parent opening
* [PathWork.lean](tests/Research/CycloRefresh/PathWork.lean): Lazy retry samples, bounded search and total cost with terminal decoding
* [Reduction.lean](tests/Research/CycloRefresh/Reduction.lean): Opening extraction at step 130 from certified, statement-bound terminal replays
* [Replay.lean](tests/Research/CycloRefresh/Replay.lean): Finite counting bounds for sparse replay searches
* [ReplayPath.lean](tests/Research/CycloRefresh/ReplayPath.lean): Cost and failure mass of replays reached through earlier successful forks
* [RoundTrip.lean](tests/Research/CycloRefresh/RoundTrip.lean): Recovery of all eleven inputs with different light suffixes
* [Scan.lean](tests/Research/CycloRefresh/Scan.lean): Bounded search for the first accepting replay
* [Schedule.lean](tests/Research/CycloRefresh/Schedule.lean): One-coordinate replay from the original transcript
* [Split.lean](tests/Research/CycloRefresh/Split.lean): The pending input at the split terminal and the missing one-step running slice
* [Suffix.lean](tests/Research/CycloRefresh/Suffix.lean): Accounting for a changed hard witness and light updates
* [Tail.lean](tests/Research/CycloRefresh/Tail.lean): Extracting light inputs and the hard witness from terminal challenge pairs
* [Transcript.lean](tests/Research/CycloRefresh/Transcript.lean): Public commitment equations on the two-refresh replay schedule
* [Transfer.lean](tests/Research/CycloRefresh/Transfer.lean): Transferring single-run error bounds to selected replays
* [TwoChecks.lean](tests/Research/CycloRefresh/TwoChecks.lean): Paired terminal results with different hard and light witnesses
* [TwoRefresh.lean](tests/Research/CycloRefresh/TwoRefresh.lean): Reconstructing the parent of the second refresh without a light witness log

`tests/Research/SingleRefresh/`

* [History.lean](tests/Research/SingleRefresh/History.lean): Application continuity and refresh counts for host-checked histories

`tests/Research/SingleWarp/`

* [Adaptive.lean](tests/Research/SingleWarp/Adaptive.lean): Adaptive cancellation bound for independent folding challenges
* [Checkpoints.lean](tests/Research/SingleWarp/Checkpoints.lean): Decoding partial observations and recovering previous openings
* [History.lean](tests/Research/SingleWarp/History.lean): Counting interval reads for a verified history with a terminal tail
* [Words.lean](tests/Research/SingleWarp/Words.lean): Detecting malformed input words in an ideal linear fold

`tests/V1/`

* [AccumulationCompiled.lean](tests/V1/AccumulationCompiled.lean): A small instance of the compiled accumulation step
* [AccumulationCompiledSound.lean](tests/V1/AccumulationCompiledSound.lean): Knowledge soundness of the compiled accumulation step at v1
* [AccumulationCompiledV1.lean](tests/V1/AccumulationCompiledV1.lean): The compiled accumulation step at v1, counted
* [AccumulationJoin.lean](tests/V1/AccumulationJoin.lean): The accumulation relation at v1
* [AccumulationRelation.lean](tests/V1/AccumulationRelation.lean): The two-slot step circuits at v1 as systems of polynomial equations
* [AccumulationRounds.lean](tests/V1/AccumulationRounds.lean): The degree of the first sum-check's rounds at v1
* [AccumulationSound.lean](tests/V1/AccumulationSound.lean): Knowledge soundness of one accumulation step at v1
* [AccumulationStepError.lean](tests/V1/AccumulationStepError.lean): The error terms of one accumulation step at v1
* [Binding.lean](tests/V1/Binding.lean): The binding route: v1's step at `k = 1` from a fraction of the challenges
* [CCSStep.lean](tests/V1/CCSStep.lean): DR-010: a CCS over `F_q`, its public columns and its fresh witnesses
* [Chain.lean](tests/V1/Chain.lean): S1 targets: does extraction compose across a schedule?
* [CodeCommitment.lean](tests/V1/CodeCommitment.lean): The code commitment: a Reed-Solomon code, a committed interleaved word, and its extractor
* [CompileGroundwork.lean](tests/V1/CompileGroundwork.lean): The permutation-model groundwork at v1's sponge
* [Corollary1.lean](tests/V1/Corollary1.lean): Definition 7 and Corollary 1
* [FrozenClaims.lean](tests/V1/FrozenClaims.lean): Transitive statement fingerprints for the v1 comparator targets
* [HashTree.lean](tests/V1/HashTree.lean): The hash tree on the sponge: completeness, the reader, and its error
* [Knowledge.lean](tests/V1/Knowledge.lean): Knowledge soundness: special soundness on trees, and v1's knowledge errors
* [LaneRefresh.lean](tests/V1/LaneRefresh.lean): The refresh step on v1's lane cube: counted, complete and extractable
* [LaneRun.lean](tests/V1/LaneRun.lean): DR-030: v1's run on the lane cube, its extraction at `κ = 17`, completeness and non-vacuity
* [LaneStep.lean](tests/V1/LaneStep.lean): DR-030: v1's step on the lane cube, its knowledge error, its trees and its binding route
* [MergedFrontEnd.lean](tests/V1/MergedFrontEnd.lean): DR-015: the accumulator with a carried point, the batching identity, `σ` and the merged front end
* [MergedStep.lean](tests/V1/MergedStep.lean): v1's step: the fold at degree `1` with `σ`, path independence and completeness
* [Nega64.lean](tests/V1/Nega64.lean): DR-022's ring `F_q[X]/(X^64 + 1)`: norms, challenges, units, digits and the range proof
* [Profile.lean](tests/V1/Profile.lean): v1's parameter profile
* [RGadgetCounts.lean](tests/V1/RGadgetCounts.lean): Variant R's sponge, path and position gadgets, counted
* [Repaired.lean](tests/V1/Repaired.lean): DR-004, the deferred boot: the gated system, sub-digits, completeness, non-vacuity and the profile
* [Schedule.lean](tests/V1/Schedule.lean): Schedules of folds and boots: completeness and the norm budget
* [SlackFold.lean](tests/V1/SlackFold.lean): DR-001: the slack-variable fold, and PGL-Boot on its accumulator
* [SpongeTrace.lean](tests/V1/SpongeTrace.lean): DR-013's permutation step: the sponge's trace, BackTrack, LookAhead and the bad event
* [StackChain.lean](tests/V1/StackChain.lean): DR-027: the stacked light chain
* [StackRun.lean](tests/V1/StackRun.lean): The stacked run: the model, completeness and non-vacuity
* [StepNonVacuity.lean](tests/V1/StepNonVacuity.lean): Non-vacuity of Corollary 1's soundness target
* [Tower4.lean](tests/V1/Tower4.lean): The concrete challenge field of v1: `F_q[v]/(v^4 − 2)`
* [TwoSlotCertificate.lean](tests/V1/TwoSlotCertificate.lean): The certificate log at v1
* [TwoSlotCertificateComplete.lean](tests/V1/TwoSlotCertificateComplete.lean): Completeness of the certificate log at v1, for any number of columns from `2^19`
* [TwoSlotCertificateFirstFail.lean](tests/V1/TwoSlotCertificateFirstFail.lean): The long-run theorem of variant L at v1, with one step error a chain
* [TwoSlotCertificateNonVacuity.lean](tests/V1/TwoSlotCertificateNonVacuity.lean): Non-vacuity of the joint statement of variant L at v1
* [TwoSlotCertificateRun.lean](tests/V1/TwoSlotCertificateRun.lean): Completeness of the certificate log at v1, at every chain bound
* [TwoSlotChain.lean](tests/V1/TwoSlotChain.lean): The two-slot run on v1's lane cube: extraction, norms, the honest run and non-vacuity
* [TwoSlotClasses.lean](tests/V1/TwoSlotClasses.lean): Machine classes at which the class hypotheses of the two-slot knowledge theorem hold at v1
* [TwoSlotClosed.lean](tests/V1/TwoSlotClosed.lean): The two-slot IVC at v1 over its two step circuits, with no step-circuit hypothesis
* [TwoSlotIVC.lean](tests/V1/TwoSlotIVC.lean): The two-slot IVC over the steps on the lane cube at v1's sizes, with `K = 9` and `K = 10`
* [TwoSlotLongRun.lean](tests/V1/TwoSlotLongRun.lean): Long runs of the two-slot IVC at v1 from one additive knowledge assumption on a fold
* [TwoSlotNumbers.lean](tests/V1/TwoSlotNumbers.lean): Two-slot norm bounds at nine and ten digits, and the fold verifier on a toy scheme
* [TwoSlotSchedule.lean](tests/V1/TwoSlotSchedule.lean): Base step, alternating slots and consecutive refreshes
* [TwoSlotStep.lean](tests/V1/TwoSlotStep.lean): The light step circuit of the two-slot IVC at v1's sizes
* [TwoSlotStepCount.lean](tests/V1/TwoSlotStepCount.lean): The steps of each kind at v1's cap of 64, in closed form

`tests/V1R/`

* [AccVerifierCount.lean](tests/V1R/AccVerifierCount.lean): The compiled accumulation verifier's circuit at variant R's sizes
* [AccVerifierR.lean](tests/V1R/AccVerifierR.lean): The verifier's circuit at the compiled step of variant R
* [AccumulationCompiledR.lean](tests/V1R/AccumulationCompiledR.lean): The compiled accumulation step at variant R's sizes
* [AccumulationStepR.lean](tests/V1R/AccumulationStepR.lean): One accumulation step at variant R's sizes
* [CertTagsR.lean](tests/V1R/CertTagsR.lean): The parameter words and certificate tags of variant R at v1, and the form of a deployed target
* [DirectCloseNumbers.lean](tests/V1R/DirectCloseNumbers.lean): The direct close of variant R at v1: the error and the calls in closed form
* [RStepCount.lean](tests/V1R/RStepCount.lean): The step circuits of variant R at variant R's sizes
* [RStepCountTen.lean](tests/V1R/RStepCountTen.lean): The refresh circuits of variant R with 10 children
* [TwoSlotIvcSound.lean](tests/V1R/TwoSlotIvcSound.lean): The two-slot IVC at the v1 sizes: the top soundness statement
* [TwoSlotIvcSoundToy.lean](tests/V1R/TwoSlotIvcSoundToy.lean): The two-slot IVC on bytes: a toy row at which the verifier accepts, and is broken
* [TwoSlotRAlignedTableGameTransfer.lean](tests/V1R/TwoSlotRAlignedTableGameTransfer.lean): Variant R at its sizes: the open obligation of the table game of the register with every
* [TwoSlotRApplicationComplete.lean](tests/V1R/TwoSlotRApplicationComplete.lean): Completeness of variant R at its sizes for every run of the application
* [TwoSlotRApplicationRun.lean](tests/V1R/TwoSlotRApplicationRun.lean): The application's run of variant R at its sizes, at each scheme and number of children
* [TwoSlotRBlockFit.lean](tests/V1R/TwoSlotRBlockFit.lean): Arithmetic on the measured dimensions: no block is defined
* [TwoSlotRCommitLower.lean](tests/V1R/TwoSlotRCommitLower.lean): Variant R at its sizes: how few calls compute a commitment
* [TwoSlotRCubeCount.lean](tests/V1R/TwoSlotRCubeCount.lean): Variant R at its sizes: the rows with a seventh power, and the room for their cubes
* [TwoSlotRDirectClose.lean](tests/V1R/TwoSlotRDirectClose.lean): The ideal direct close of variant R at its sizes: the error in closed form
* [TwoSlotRDirectCloseAccCubed.lean](tests/V1R/TwoSlotRDirectCloseAccCubed.lean): Variant R past the first refresh: the register with cube and tower members, degree 4
* [TwoSlotRDirectCloseAccEvery.lean](tests/V1R/TwoSlotRDirectCloseAccEvery.lean): Variant R at its sizes: every prover past the first refresh, and the terms on Poseidon2
* [TwoSlotRDirectCloseAccHonest.lean](tests/V1R/TwoSlotRDirectCloseAccHonest.lean): Variant R at its sizes: the setup past the first refresh accepts an accepted claim
* [TwoSlotRDirectCloseAccLogged.lean](tests/V1R/TwoSlotRDirectCloseAccLogged.lean): Variant R at its sizes: an honest run with legal positions past the first refresh
* [TwoSlotRDirectCloseAccOpen.lean](tests/V1R/TwoSlotRDirectCloseAccOpen.lean): Variant R at its sizes: the family of instances that a seed keys
* [TwoSlotRDirectCloseAccSetup.lean](tests/V1R/TwoSlotRDirectCloseAccSetup.lean): Variant R at its sizes: the constructed setup for a run past its first refresh
* [TwoSlotRDirectCloseAligned.lean](tests/V1R/TwoSlotRDirectCloseAligned.lean): Variant R past the first refresh: the cells committed before the challenges in aligned blocks
* [TwoSlotRDirectCloseAlignedFree.lean](tests/V1R/TwoSlotRDirectCloseAlignedFree.lean): Variant R past the first refresh: the game whose first committed table is any table of the
* [TwoSlotRDirectCloseAlignedFreeAnchors.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeAnchors.lean): Variant R past the first refresh, the game on any first table: the accumulators of a claim
* [TwoSlotRDirectCloseAlignedFreeClear.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeClear.lean): Variant R past the first refresh: the output of a play on any first table is a function of
* [TwoSlotRDirectCloseAlignedFreeEvery.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeEvery.lean): Variant R at its sizes: every prover of the game on any first table of the aligned blocks,
* [TwoSlotRDirectCloseAlignedFreeHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeHonest.lean): Variant R past the first refresh: the game whose first committed table is any table accepts
* [TwoSlotRDirectCloseAlignedFreeIdeal.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeIdeal.lean): Variant R at its sizes: the ideal closing lane for the game on any first table of the
* [TwoSlotRDirectCloseAlignedFreeRegister.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeRegister.lean): Variant R past the first refresh: the game on any first table of the aligned blocks is the
* [TwoSlotRDirectCloseAlignedFreeWitness.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeWitness.lean): Variant R at its sizes: one honest prover of the game on any first table with the ideal
* [TwoSlotRDirectCloseAlignedGroups.lean](tests/V1R/TwoSlotRDirectCloseAlignedGroups.lean): Variant R past the first refresh: the committed tables of the register on an aligned map
* [TwoSlotRDirectCloseAlignedGroupsHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedGroupsHonest.lean): Variant R at its sizes: runs that the game on two committed tables accepts, with the
* [TwoSlotRDirectCloseAlignedHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedHonest.lean): Variant R at its sizes: the register on an aligned map accepts the honest prover
* [TwoSlotRDirectCloseAlignedShared.lean](tests/V1R/TwoSlotRDirectCloseAlignedShared.lean): Variant R at its sizes: the register with each `D` named once, on an aligned map
* [TwoSlotRDirectCloseAlignedSolved.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolved.lean): Variant R past the first refresh: the register with every reduction of its message, on an
* [TwoSlotRDirectCloseAlignedSolvedEvery.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedEvery.lean): Variant R at its sizes: every prover of the game of the register with every reduction of its
* [TwoSlotRDirectCloseAlignedSolvedHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedHonest.lean): Variant R at its sizes: the register with every reduction of its message, on an aligned
* [TwoSlotRDirectCloseAlignedSolvedIdeal.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedIdeal.lean): Variant R at its sizes: the ideal closing lane for the register with every reduction of its
* [TwoSlotRDirectCloseAlignedSolvedLogged.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedLogged.lean): Variant R at its sizes: an honest run with legal positions of the game of the register with
* [TwoSlotRDirectCloseAlignedSolvedWitness.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedWitness.lean): Variant R at its sizes: one honest prover of the reduced register with the ideal lane over
* [TwoSlotRDirectCloseCanonicalCodes.lean](tests/V1R/TwoSlotRDirectCloseCanonicalCodes.lean): Variant R at its sizes: the canonical codes of the table game of the deployed register
* [TwoSlotRDirectCloseCoin.lean](tests/V1R/TwoSlotRDirectCloseCoin.lean): Variant R at its sizes: the compact game of the direct close with drawn positions
* [TwoSlotRDirectCloseCoinChecked.lean](tests/V1R/TwoSlotRDirectCloseCoinChecked.lean): Axiom audit for the compiled direct close followed by the ideal check
* [TwoSlotRDirectCloseCoinCompiled.lean](tests/V1R/TwoSlotRDirectCloseCoinCompiled.lean): Variant R: the direct close's game compiled over a duplex sponge, at the tree's setups
* [TwoSlotRDirectCloseCoinRuns.lean](tests/V1R/TwoSlotRDirectCloseCoinRuns.lean): Variant R: the runs of draws of the direct close's game, audited
* [TwoSlotRDirectCloseCoinWire.lean](tests/V1R/TwoSlotRDirectCloseCoinWire.lean): Axiom audit for the lengths of the direct close's proof string
* [TwoSlotRDirectCloseCompact.lean](tests/V1R/TwoSlotRDirectCloseCompact.lean): Variant R at its sizes: the compact compression game of the direct close
* [TwoSlotRDirectCloseComposed.lean](tests/V1R/TwoSlotRDirectCloseComposed.lean): Variant R at its sizes: the direct close's game and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCompressedHonest.lean](tests/V1R/TwoSlotRDirectCloseCompressedHonest.lean): Variant R at its sizes: the class of the open proposition holds an honest family
* [TwoSlotRDirectCloseCompressedTransfer.lean](tests/V1R/TwoSlotRDirectCloseCompressedTransfer.lean): Variant R at its sizes: the open obligation of the table game of the deployed register
* [TwoSlotRDirectCloseCompression.lean](tests/V1R/TwoSlotRDirectCloseCompression.lean): Variant R at its sizes: the compression game of the direct close
* [TwoSlotRDirectCloseCubed.lean](tests/V1R/TwoSlotRDirectCloseCubed.lean): Variant R at its sizes: the register with cube members, a sum-check of degree 4
* [TwoSlotRDirectCloseCubedHonest.lean](tests/V1R/TwoSlotRDirectCloseCubedHonest.lean): Variant R at its sizes: the register with cube members accepts the honest prover
* [TwoSlotRDirectCloseGameComplete.lean](tests/V1R/TwoSlotRDirectCloseGameComplete.lean): Variant R at its sizes: the direct close's game accepts the honest prover
* [TwoSlotRDirectCloseHidden.lean](tests/V1R/TwoSlotRDirectCloseHidden.lean): Variant R past the first refresh: the register that keeps the accumulators' points committed
* [TwoSlotRDirectCloseHiddenCells.lean](tests/V1R/TwoSlotRDirectCloseHiddenCells.lean): Variant R past the first refresh: the cells of the register that keeps the points committed
* [TwoSlotRDirectCloseHiddenHonest.lean](tests/V1R/TwoSlotRDirectCloseHiddenHonest.lean): Variant R at its sizes: the register with committed points accepts the honest prover
* [TwoSlotRDirectCloseHiddenShared.lean](tests/V1R/TwoSlotRDirectCloseHiddenShared.lean): Variant R past the first refresh: the register with committed points and each `D` named once
* [TwoSlotRDirectCloseHiddenSolved.lean](tests/V1R/TwoSlotRDirectCloseHiddenSolved.lean): Variant R past the first refresh: the register whose message leaves out two values of each
* [TwoSlotRDirectCloseHiddenSplit.lean](tests/V1R/TwoSlotRDirectCloseHiddenSplit.lean): Variant R past the first refresh: the register with committed points, each `µ` named with
* [TwoSlotRDirectCloseHonest.lean](tests/V1R/TwoSlotRDirectCloseHonest.lean): Variant R at its sizes: the constructed setup accepts what the clear final verifier accepts
* [TwoSlotRDirectCloseIdealLane.lean](tests/V1R/TwoSlotRDirectCloseIdealLane.lean): Variant R at its sizes: the ideal closing lane past the first refresh
* [TwoSlotRDirectCloseIdealLaneJoint.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneJoint.lean): Variant R at its sizes: the ideal lane's bound on the lift alone
* [TwoSlotRDirectCloseIdealLaneRegression.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneRegression.lean): The ideal closing lane: regression tests from its review
* [TwoSlotRDirectCloseIdealLaneWitness.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean): Variant R at its sizes: one honest prover of the ideal lane over the uniform permutation
* [TwoSlotRDirectCloseNonInteractive.lean](tests/V1R/TwoSlotRDirectCloseNonInteractive.lean): Variant R at its sizes: the non-interactive direct close
* [TwoSlotRDirectCloseOffTag.lean](tests/V1R/TwoSlotRDirectCloseOffTag.lean): Variant R at v1: the ideal direct close queries off the tag of the final proof's sponge
* [TwoSlotRDirectCloseRun.lean](tests/V1R/TwoSlotRDirectCloseRun.lean): The direct close of variant R at its sizes: the honest prover, and the claims with 9 children
* [TwoSlotRDirectCloseSetup.lean](tests/V1R/TwoSlotRDirectCloseSetup.lean): Variant R at its sizes: the constructed setup of the game with drawn positions
* [TwoSlotRDirectCloseSimulator.lean](tests/V1R/TwoSlotRDirectCloseSimulator.lean): Variant R at its sizes: the compiled direct close against the simulator of its adversary
* [TwoSlotRDirectCloseTableCut.lean](tests/V1R/TwoSlotRDirectCloseTableCut.lean): Variant R at its sizes: no prover of the table game escapes by a table past `2^29` cells
* [TwoSlotRDirectCloseTen.lean](tests/V1R/TwoSlotRDirectCloseTen.lean): The direct close of variant R with 10 children
* [TwoSlotRDirectCloseTransfer.lean](tests/V1R/TwoSlotRDirectCloseTransfer.lean): The direct close at v1: the deployed instance meets the hypotheses of its open proposition
* [TwoSlotRDirectCloseTransferTen.lean](tests/V1R/TwoSlotRDirectCloseTransferTen.lean): The direct close at v1 with ten children: the hypotheses of its open proposition hold
* [TwoSlotRDirectCloseVerifier.lean](tests/V1R/TwoSlotRDirectCloseVerifier.lean): The clear direct close of variant R at its sizes: the verifier's calls and the proof's size
* [TwoSlotRExplicitTen.lean](tests/V1R/TwoSlotRExplicitTen.lean): Variant R with 10 children: the honest prover as a function and as an adversary
* [TwoSlotRFinalAlignedCodes.lean](tests/V1R/TwoSlotRFinalAlignedCodes.lean): Variant R at its sizes: the canonical codes of the game of the register of degree 4 on an
* [TwoSlotRFinalAlignedDegenerate.lean](tests/V1R/TwoSlotRFinalAlignedDegenerate.lean): Variant R at its sizes: degenerate parameters of the milestone of the register of degree 4
* [TwoSlotRFinalAlignedHonest.lean](tests/V1R/TwoSlotRFinalAlignedHonest.lean): Variant R at its sizes: an instance of the milestone of the register of degree 4 on an
* [TwoSlotRFinalAlignedMilestone.lean](tests/V1R/TwoSlotRFinalAlignedMilestone.lean): Variant R at its sizes: the milestone for the final verifier of the register with every
* [TwoSlotRFinalAlignedSolved.lean](tests/V1R/TwoSlotRFinalAlignedSolved.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier of the
* [TwoSlotRFinalAlignedWitness.lean](tests/V1R/TwoSlotRFinalAlignedWitness.lean): Variant R at its sizes: truncated tables as commitments for the register of degree 4 on an
* [TwoSlotRFinalComposition.lean](tests/V1R/TwoSlotRFinalComposition.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier
* [TwoSlotRFinalExplicit.lean](tests/V1R/TwoSlotRFinalExplicit.lean): Variant R at its sizes: the honest prover of a run as a definition, and the milestone at it
* [TwoSlotRFinalFreeCodes.lean](tests/V1R/TwoSlotRFinalFreeCodes.lean): Variant R at its sizes: the canonical codes of the game on any first table of the aligned
* [TwoSlotRFinalFreeDegenerate.lean](tests/V1R/TwoSlotRFinalFreeDegenerate.lean): Variant R at its sizes: degenerate parameters of the milestone of the game on any first
* [TwoSlotRFinalFreeHonest.lean](tests/V1R/TwoSlotRFinalFreeHonest.lean): Variant R at its sizes: an instance of the milestone of the game on any first table of the
* [TwoSlotRFinalFreeMilestone.lean](tests/V1R/TwoSlotRFinalFreeMilestone.lean): Variant R at its sizes: the milestone for the final verifier of the game on any first table
* [TwoSlotRFinalFreeSeparated.lean](tests/V1R/TwoSlotRFinalFreeSeparated.lean): Variant R at its sizes: the milestone of the game on any first table, with the honest
* [TwoSlotRFinalFreeSolved.lean](tests/V1R/TwoSlotRFinalFreeSolved.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier of the
* [TwoSlotRFinalFreeWitness.lean](tests/V1R/TwoSlotRFinalFreeWitness.lean): Variant R at its sizes: truncated tables as commitments for the game on any first table
* [TwoSlotRFinalHonest.lean](tests/V1R/TwoSlotRFinalHonest.lean): Variant R at its sizes: the honest families of the truncated tables
* [TwoSlotRFinalNonVacuity.lean](tests/V1R/TwoSlotRFinalNonVacuity.lean): Variant R at its sizes: the final verifier and its bound are not empty
* [TwoSlotRFinalWitness.lean](tests/V1R/TwoSlotRFinalWitness.lean): Variant R at its sizes: the final composition for truncated tables as commitments
* [TwoSlotRFreeTableGameTransfer.lean](tests/V1R/TwoSlotRFreeTableGameTransfer.lean): Variant R at its sizes: the open obligation of the table game on any first table of the
* [TwoSlotRHonest.lean](tests/V1R/TwoSlotRHonest.lean): Variant R at its sizes: the honest prover as an adversary of the ideal scheme
* [TwoSlotRHonestExact.lean](tests/V1R/TwoSlotRHonestExact.lean): Variant R at its sizes: the extractor returns the honest run
* [TwoSlotRIdeal.lean](tests/V1R/TwoSlotRIdeal.lean): The ideal scheme of variant R at its sizes: the error in closed form
* [TwoSlotRIdealRun.lean](tests/V1R/TwoSlotRIdealRun.lean): The ideal scheme of variant R at its sizes, over the ideal step circuits
* [TwoSlotRIdealTen.lean](tests/V1R/TwoSlotRIdealTen.lean): The ideal scheme of variant R with 10 children, over the ideal step circuits
* [TwoSlotRInstance.lean](tests/V1R/TwoSlotRInstance.lean): The instance of variant R at its sizes, and the certificate of its base step
* [TwoSlotRNonVacuity.lean](tests/V1R/TwoSlotRNonVacuity.lean): Non-vacuity of deployed variant R's completeness at its sizes
* [TwoSlotROpenAttacks.lean](tests/V1R/TwoSlotROpenAttacks.lean): The open propositions of the two-slot scheme: degenerate parameters refute them
* [TwoSlotROpeningChannel.lean](tests/V1R/TwoSlotROpeningChannel.lean): The opening verifier's transcript and Stage 1: small instances and the audit
* [TwoSlotROpeningFinalProof.lean](tests/V1R/TwoSlotROpeningFinalProof.lean): The bytes of the final proof on the aligned maps
* [TwoSlotROpeningInstance.lean](tests/V1R/TwoSlotROpeningInstance.lean): The final verifier's parameters at the register's game, with the two transcripts' audit
* [TwoSlotROpeningPinned.lean](tests/V1R/TwoSlotROpeningPinned.lean): The pinned opening rows: the first nonces of a measured proof, and the audit
* [TwoSlotROpeningStream.lean](tests/V1R/TwoSlotROpeningStream.lean): The byte format of an opening proof: a toy stream and the audit
* [TwoSlotROpeningVerifier.lean](tests/V1R/TwoSlotROpeningVerifier.lean): The opening verifier as steps: small instances and the audit
* [TwoSlotRProverExplicit.lean](tests/V1R/TwoSlotRProverExplicit.lean): Variant R at its sizes: completeness for the honest prover as a function
* [TwoSlotRRun.lean](tests/V1R/TwoSlotRRun.lean): Deployed variant R at its sizes: completeness, the final verifier's calls and the bridge
* [TwoSlotRSharedLane.lean](tests/V1R/TwoSlotRSharedLane.lean): Variant R at its sizes: the shared step lanes of the compact direct close
* [TwoSlotRSizeChain.lean](tests/V1R/TwoSlotRSizeChain.lean): Variant R past the first refresh: what the size chain of DR-051 does not cover
* [TwoSlotRSlotCompression.lean](tests/V1R/TwoSlotRSlotCompression.lean): Variant R at its sizes: the compression argument in place of the two lattice slot witnesses
* [TwoSlotRSlotCompressionRun.lean](tests/V1R/TwoSlotRSlotCompressionRun.lean): Variant R at its sizes: the compressed final verifier that runs the slot argument
* [TwoSlotRSteps.lean](tests/V1R/TwoSlotRSteps.lean): Both deployed step circuits of variant R at its sizes: the fit, soundness and completeness
* [TwoSlotRTagSeparation.lean](tests/V1R/TwoSlotRTagSeparation.lean): Variant R at v1: the certificates' capacities are separated
* [TwoSlotRTen.lean](tests/V1R/TwoSlotRTen.lean): Deployed variant R with 10 children: the step circuits, completeness and the bridge
* [TwoSlotRTransferApplication.lean](tests/V1R/TwoSlotRTransferApplication.lean): The open transfers of variant R give the application's own run
* [TwoSlotRTransferHonest.lean](tests/V1R/TwoSlotRTransferHonest.lean): Variant R at v1: the classes of the two open propositions on it hold an honest machine
* [TwoSlotRTransferPremises.lean](tests/V1R/TwoSlotRTransferPremises.lean): Variant R at v1: the deployed instance meets the hypotheses of the open proposition on it
* [TwoSlotRVerifier.lean](tests/V1R/TwoSlotRVerifier.lean): Deployed variant R at its sizes: the whole final verifier's calls and the final proof's size

`tests/V1RIdeal/`

* [RStepIdealCount.lean](tests/V1RIdeal/RStepIdealCount.lean): The ideal step circuits of variant R at variant R's sizes
