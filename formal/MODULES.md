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

* [BadSlots.lean](ProtogaLattice/Claims/Nebula/BadSlots.lean): Frequency of unbalanced whole runs
* [EventBinding.lean](ProtogaLattice/Claims/Nebula/EventBinding.lean): Binding memory accesses to catalog events
* [Memory.lean](ProtogaLattice/Claims/Nebula/Memory.lean): Soundness and completeness of memory checking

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
* [Cost.lean](ProtogaLattice/Claims/Security/Open/Cost.lean): Cost propositions for the single-function v1 lane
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

`ProtogaLattice/Foundations/Commitments/`

* [Ajtai.lean](ProtogaLattice/Foundations/Commitments/Ajtai.lean): Ajtai commitments, binding and relaxed binding
* [ConstantColumnSIS.lean](ProtogaLattice/Foundations/Commitments/ConstantColumnSIS.lean): Embedding scalar SIS solutions as constant module columns
* [Defs.lean](ProtogaLattice/Foundations/Commitments/Defs.lean): The relations of Definitions 4, 5 and 6
* [Homog.lean](ProtogaLattice/Foundations/Commitments/Homog.lean): The homogenized accumulator relation of DR-001

`ProtogaLattice/Foundations/Field/Fq2/`

* [Basic.lean](ProtogaLattice/Foundations/Field/Fq2/Basic.lean): The executable field `F_{q^2} = ℤ_q[u]/(u^2 − r)`
* [Field.lean](ProtogaLattice/Foundations/Field/Fq2/Field.lean): The executable field computes `F_{q^2}`
* [Wide.lean](ProtogaLattice/Foundations/Field/Fq2/Wide.lean): Wide reduction and carries for extension-field products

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
* [KaratsubaBasis.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaBasis.lean): Change of basis for Karatsuba witness coordinates
* [KaratsubaFill.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaFill.lean): Witness construction in Karatsuba coordinates
* [LaneBaseDot.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LaneBaseDot.lean): Inner products of extension-field and base-field coordinates
* [LanePublic.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LanePublic.lean): The public matrix evaluations on the lane cube
* [Poseidon2.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Poseidon2.lean): Poseidon2's permutation as a formal circuit over rows `a · b + s⁷ = c`
* [Range.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Range.lean): A range check over v1's prime
* [RingMul.lean](ProtogaLattice/Implementation/Circuits/Gadgets/RingMul.lean): Products in `R_q = F_q[X]/(X^N + 1)` as a formal circuit
* [Sampler.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sampler.lean): The sampler of `C`: SuperNeo's wide reduction
* [Sponge.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sponge.lean): DR-008's duplex sponge as a formal circuit
* [SumCheck.lean](ProtogaLattice/Implementation/Circuits/Gadgets/SumCheck.lean): The sum-check verifier over `E` as formal circuits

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
* [MemoryRunVectors.lean](ProtogaLattice/Implementation/Export/Circuits/MemoryRunVectors.lean): `vectors/memory_run/`: the whole-run step and close blocks, and the first plan's honest run
* [MemoryRunVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/MemoryRunVectorsMain.lean): `lake exe pgl-memory-run`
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
* [Joint.lean](ProtogaLattice/Implementation/Nebula/Circuit/Joint.lean): Joint application and memory state digest
* [JointBlock.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBlock.lean): Compiled joint memory block
* [JointBundle.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBundle.lean): A block of joint memory equations and authenticated openings
* [JointColumns.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointColumns.lean): Encoding the joint witness prefix
* [JointCommitted.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointCommitted.lean): DR-040. Joint memory with committed RAM at both boundaries
* [JointDigest.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointDigest.lean): Domain-separated opening checks for the joint state
* [JointEncoding.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointEncoding.lean): From a joint memory step to circuit inputs
* [JointEndpoints.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointEndpoints.lean): DR-038. Extending the joint memory witness with digest words
* [JointHistory.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointHistory.lean): DR-039. One invocation in an ordered joint memory history
* [JointImage.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointImage.lean): Joint memory rows and exact routing
* [JointInputs.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointInputs.lean): Application inputs and memory columns
* [JointLayout.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointLayout.lean): Witness layout of the DR-038 routing network
* [JointMask.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointMask.lean): Live outputs of a Waksman merge
* [JointOperations.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointOperations.lean): Ordered ports and packed records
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

`ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/`

* [Block.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Block.lean): The whole-run step as a block of rows, for `n` chained steps
* [BlockComplete.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/BlockComplete.lean): Completeness of the whole-run block
* [Claim.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Claim.lean): DR-037's claim check on a step run and its one-step close
* [Close.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Close.lean): The whole-run close as a block of rows
* [CloseComplete.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseComplete.lean): The honest close witness
* [CloseRun.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseRun.lean): The whole run on v1's IVC and its close
* [CloseSize.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseSize.lean): The whole-run close's size
* [FirstPlan.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/FirstPlan.lean): The whole-run block on the first test plan
* [Joined.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Joined.lean): The whole-run block joined to `n` copies of an application's cells
* [Next.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Next.lean): The next state's forms of the whole-run blocks
* [Rows.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Rows.lean): The whole-run step's rows, its relation and what its rows mean
* [Size.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Size.lean): The whole-run block's size
* [Spans.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Spans.lean): The spans of the whole-run step and close blocks
* [Step.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Step.lean): One whole-run step's rows refine `WholeRun.step`
* [Words.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Words.lean): The whole-run step's words and its 23-word carry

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

`ProtogaLattice/Proofs/CCS/Computation/`

* [Fresh.lean](ProtogaLattice/Proofs/CCS/Computation/Fresh.lean): An honest fresh witness is in the fresh relation
* [RowIntervals.lean](ProtogaLattice/Proofs/CCS/Computation/RowIntervals.lean): Verification of CCS rows in parallel intervals

`ProtogaLattice/Proofs/Circuits/Assembly/`

* [Bridge.lean](ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean): The bridge from a program's rows to v1's CCS
* [ChainApp.lean](ProtogaLattice/Proofs/Circuits/Assembly/ChainApp.lean): v1's reference application

`ProtogaLattice/Proofs/Circuits/Gadgets/`

* [GadgetSize.lean](ProtogaLattice/Proofs/Circuits/Gadgets/GadgetSize.lean): The gadgets' sizes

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

`ProtogaLattice/Proofs/Compression/Files/`

* [Budget.lean](ProtogaLattice/Proofs/Compression/Files/Budget.lean): Output budgets for registered kind-15 files
* [History.lean](ProtogaLattice/Proofs/Compression/Files/History.lean): Reverse extraction for a registered compressed v1 run

`ProtogaLattice/Proofs/Compression/Fresh/Direct/`

* [Assignment.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Assignment.lean): Direct-assignment fresh-only compression under a fixed witness
* [CompactCompression.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactCompression.lean): Compression and extraction for compact folding histories
* [CompactDirect.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactDirect.lean): Direct one-step witnesses bound to the compact public state
* [CompactLane.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactLane.lean): Recursive verification and history extraction with the compact accumulator
* [CompactRegistered.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean): Registered whole-run direct proofs with the compact circuit
* [Composition.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Composition.lean): Joint extraction from batched direct-assignment sum-checks
* [Joint.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Joint.lean): Joint application and memory at the direct one-step checkpoint
* [RegisteredLanes.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredLanes.lean): Joint direct-assignment extraction for any number of registered lanes
* [RegisteredRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredRows.lean): Direct-assignment rows for any number of registered lanes
* [RunFrame.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RunFrame.lean): The registered direct assignment of DR-037's six whole-run lanes

`ProtogaLattice/Proofs/Compression/Game/`

* [Completeness.lean](ProtogaLattice/Proofs/Compression/Game/Completeness.lean): Perfect completeness of finite public-coin verifier games
* [OpeningKnowledge.lean](ProtogaLattice/Proofs/Compression/Game/OpeningKnowledge.lean): Transfer of event probabilities under opening knowledge
* [RestorationDrawBudget.lean](ProtogaLattice/Proofs/Compression/Game/RestorationDrawBudget.lean): Minimum oracle queries for an accepted restoration path
* [SumCheck.lean](ProtogaLattice/Proofs/Compression/Game/SumCheck.lean): A sum-check as a game

`ProtogaLattice/Proofs/Compression/Heterogeneous/`

* [Frame.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Frame.lean): A frame of any number of lane circuits and their joint one-step evidence
* [FrameCreate.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/FrameCreate.lean): Akita transfer for a create proof on any lane frame
* [Fresh.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Fresh.lean): Joint one-step extraction on heterogeneous lane circuits
* [RunCreate.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/RunCreate.lean): DR-037's whole-run create: three memory runs on six lanes

`ProtogaLattice/Proofs/Compression/History/`

* [Joint.lean](ProtogaLattice/Proofs/Compression/History/Joint.lean): Registered joint statements for kind-15 proof files
* [JointBinding.lean](ProtogaLattice/Proofs/Compression/History/JointBinding.lean): DR-038. Comparing certified extractions at a fixed registered lane prefix
* [JointKnowledge.lean](ProtogaLattice/Proofs/Compression/History/JointKnowledge.lean): Joint extraction and soundness across the registered lanes
* [JointRegistration.lean](ProtogaLattice/Proofs/Compression/History/JointRegistration.lean): Registration of the DR-038 circuit at the compressed verifier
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

`ProtogaLattice/Proofs/Folding/Boot/`

* [Basis.lean](ProtogaLattice/Proofs/Folding/Boot/Basis.lean): PGL-Boot with the quotient part sent in a basis
* [Extract.lean](ProtogaLattice/Proofs/Folding/Boot/Extract.lean): PGL-Boot: extraction by rewinding, with MSIS binding and explicit bounds
* [Homog.lean](ProtogaLattice/Proofs/Folding/Boot/Homog.lean): PGL-Boot on the homogenized accumulator of DR-001
* [HomogExtract.lean](ProtogaLattice/Proofs/Folding/Boot/HomogExtract.lean): PGL-Boot on the homogenized accumulator: extraction by rewinding

`ProtogaLattice/Proofs/Folding/Lane/`

* [Bind.lean](ProtogaLattice/Proofs/Folding/Lane/Bind.lean): DR-030: the step on the lane cube by the binding route
* [Chain.lean](ProtogaLattice/Proofs/Folding/Lane/Chain.lean): DR-030: the run on the lane cube, extraction backwards over its folds
* [Count.lean](ProtogaLattice/Proofs/Folding/Lane/Count.lean): DR-030: the stacked front end on the lane cube, on fixed openings, counted
* [Layout.lean](ProtogaLattice/Proofs/Folding/Lane/Layout.lean): DR-030: the hybrid layout, a witness's lanes decoded into its columns
* [PairDensity.lean](ProtogaLattice/Proofs/Folding/Lane/PairDensity.lean): Density of collision witnesses after selecting a pair of accepting final challenges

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
* [ExtractionEvents.lean](ProtogaLattice/Proofs/IVC/Scheme/ExtractionEvents.lean): Witness recovery after reverse extraction
* [Knowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/Knowledge.lean): DR-018's knowledge soundness over the step on the lane cube in one slot
* [Lemma17.lean](ProtogaLattice/Proofs/IVC/Scheme/Lemma17.lean): DR-018's Lemma 17: the reverse extraction fails on at most an `n ε + δ` share
* [Paired.lean](ProtogaLattice/Proofs/IVC/Scheme/Paired.lean): Lemma 17's reverse extraction for two IVC claims on one tape
* [Prefix.lean](ProtogaLattice/Proofs/IVC/Scheme/Prefix.lean): Extending an accepted clear-witness lane proof
* [SplitExtractionPath.lean](ProtogaLattice/Proofs/IVC/Scheme/SplitExtractionPath.lean): Replay of the reverse extraction path for a split final proof
* [WitnessKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/WitnessKnowledge.lean): Recovering histories accepted by the clear v1 verifier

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
* [JointCommittedLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointCommittedLane.lean): DR-040. A committed RAM run with an authenticated terminal opening
* [JointLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointLane.lean): A joint application and memory block on one v1 lane

`ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/`

* [HonestBlock.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestBlock.lean): A block of `n` honest whole-run calls
* [HonestRows.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestRows.lean): The honest whole-run witness satisfies the operation rows
* [HonestStep.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestStep.lean): The honest witness satisfies the whole-run step relation
* [HonestWitness.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestWitness.lean): The honest witness of one whole-run step
* [JoinedComplete.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/JoinedComplete.lean): A reference execution as a checked step run of joined blocks and its close
* [RunComplete.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/RunComplete.lean): A reference execution as a run of whole-run blocks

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
* [JointStatement.lean](ProtogaLattice/Proofs/Nebula/Memory/JointStatement.lean): Joint histories with bounded initial and terminal openings
* [Partial.lean](ProtogaLattice/Proofs/Nebula/Memory/Partial.lean): Replay with a partial terminal snapshot
* [Routing.lean](ProtogaLattice/Proofs/Nebula/Memory/Routing.lean): Waksman routing for exact memory
* [Scans.lean](ProtogaLattice/Proofs/Nebula/Memory/Scans.lean): Sequential consistency of the scans
* [SetupCheck.lean](ProtogaLattice/Proofs/Nebula/Memory/SetupCheck.lean): The memory setup check at the 120-bit target, and the gate's bits
* [Trace.lean](ProtogaLattice/Proofs/Nebula/Memory/Trace.lean): The reference execution's trace
* [Unified.lean](ProtogaLattice/Proofs/Nebula/Memory/Unified.lean): Exact memory routing in the application fold

`ProtogaLattice/Proofs/Nebula/Memory/WholeRun/`

* [Close.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Close.lean): The run link closed: a valid run and an accepted close are an accepted whole run
* [Completeness.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Completeness.lean): Completeness of the whole-run check
* [Game.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Game.lean): The whole-run challenge game and its bound
* [Link.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Link.lean): The whole-run step on the IVC: its state digest and the extracted run
* [Round.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Round.lean): The whole-run memory round
* [Soundness.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Soundness.lean): Deterministic memory soundness of the whole-run check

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
* [Tree.lean](ProtogaLattice/Proofs/Security/Oracle/Tree.lean): Trees of transcripts and the knowledge error of special-sound protocols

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

`ProtogaLattice/Proofs/Transcript/Duplex/`

* [Capacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/Capacity.lean): Capacity collisions of a uniform permutation of sponge states
* [Layout.lean](ProtogaLattice/Proofs/Transcript/Duplex/Layout.lean): Recovering sponge operations from the clear-rate blocks of a fixed schedule
* [PermOracle.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermOracle.lean): A uniform permutation queried both ways, and its escape bound
* [PermutationCheckpoint.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationCheckpoint.lean): Conditioning an adaptive two-way permutation query prefix on its revealed pairs
* [PermutationVisits.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationVisits.lean): Accumulated event mass over the queries of an adaptive permutation run
* [PermutationWalk.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalk.lean): Counting ideal permutation completions for a fixed sequence of fresh queries
* [PermutationWalkCapacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalkCapacity.lean): Capacity collision probability during sequential forward permutation queries
* [RateSwap.lean](ProtogaLattice/Proofs/Transcript/Duplex/RateSwap.lean): Relabeling the rate at capacity-tagged permutation states
* [Trace.lean](ProtogaLattice/Proofs/Transcript/Duplex/Trace.lean): The duplex sponge's trace in the adding mode, and its backtracking

`ProtogaLattice/Proofs/Transcript/Encoding/`

* [Law.lean](ProtogaLattice/Proofs/Transcript/Encoding/Law.lean): The law of a challenge decoded from five field elements
* [Spec.lean](ProtogaLattice/Proofs/Transcript/Encoding/Spec.lean): The byte interfaces are correct
* [SpongeOutput.lean](ProtogaLattice/Proofs/Transcript/Encoding/SpongeOutput.lean): Bytes and the sponge's output

`ProtogaLattice/Proofs/Transcript/FiatShamir/`

* [Permutation.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Permutation.lean): Bijectivity of the v1 Poseidon2 block permutation
* [Spec.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Spec.lean): The transcript's bytes are unambiguous, and its samplers land in their sets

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

`ProtogaLattice/Spec/Folding/Lane/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Lane/Acc.lean): DR-030: the stacked accumulator on the lane cube
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Lane/FrontEnd.lean): DR-030: the stacked front end on the lane cube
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

`ProtogaLattice/Spec/Folding/V1/`

* [Schedule.lean](ProtogaLattice/Spec/Folding/V1/Schedule.lean): Schedules of folds and boots
* [Step.lean](ProtogaLattice/Spec/Folding/V1/Step.lean): Corollary 1: a range proof on each fresh input, then DR-001's fold

`ProtogaLattice/Spec/IVC/Compiler/`

* [CCS.lean](ProtogaLattice/Spec/IVC/Compiler/CCS.lean): Reversible arithmetic CCS for HyperNova Definition 12
* [Model.lean](ProtogaLattice/Spec/IVC/Compiler/Model.lean): Uniform field-circuit compiler and update cost experiments
* [Public.lean](ProtogaLattice/Spec/IVC/Compiler/Public.lean): HyperNova Definition 12 public-instance encoding for four-word state transitions

`ProtogaLattice/Spec/IVC/Scheme/`

* [Construction2.lean](ProtogaLattice/Spec/IVC/Scheme/Construction2.lean): HyperNova's Construction 2 for one function, and DR-018's knowledge statement
* [Experiment.lean](ProtogaLattice/Spec/IVC/Scheme/Experiment.lean): A game's draws as an adversary's uniform tape
* [StackV1.lean](ProtogaLattice/Spec/IVC/Scheme/StackV1.lean): The IVC's state hash pattern and its reasons to reject
* [Targets.lean](ProtogaLattice/Spec/IVC/Scheme/Targets.lean): DR-018's targets over the step on the lane cube in one slot
* [V1.lean](ProtogaLattice/Spec/IVC/Scheme/V1.lean): DR-018's IVC over the step on the lane cube in one slot

`ProtogaLattice/Spec/Nebula/Memory/`

* [MemoryTrace.lean](ProtogaLattice/Spec/Nebula/Memory/MemoryTrace.lean): The memory-event model of the WASM relation's Rocq proof
* [Plan.lean](ProtogaLattice/Spec/Nebula/Memory/Plan.lean): The memory plan: its geometry, its images and their rules
* [Records.lean](ProtogaLattice/Spec/Nebula/Memory/Records.lean): The memory records: accesses, slots, tuples and multisets
* [Reference.lean](ProtogaLattice/Spec/Nebula/Memory/Reference.lean): The reference memory: cells, accesses, executions and snapshots
* [Rows.lean](ProtogaLattice/Spec/Nebula/Memory/Rows.lean): The memory rows of one step and their running products
* [Setup.lean](ProtogaLattice/Spec/Nebula/Memory/Setup.lean): The verifier setup of a memory check
* [SlotPlan.lean](ProtogaLattice/Spec/Nebula/Memory/SlotPlan.lean): The slot plan rules and the order of a row's events
* [WholeRun.lean](ProtogaLattice/Spec/Nebula/Memory/WholeRun.lean): The whole-run memory check: one open, the steps' operation slots, one close

`ProtogaLattice/Spec/Parameters/`

* [Binding.lean](ProtogaLattice/Spec/Parameters/Binding.lean): v1's binding route: the binding break's bound, its MSIS instance and the extractor's search
* [Knowledge.lean](ProtogaLattice/Spec/Parameters/Knowledge.lean): v1's knowledge errors: rounds, `Er(k; N)` and tree sizes
* [LaneSecurity.lean](ProtogaLattice/Spec/Parameters/LaneSecurity.lean): Knowledge errors and extraction for the interactive v1 lane fold
* [Memory.lean](ProtogaLattice/Spec/Parameters/Memory.lean): The memory geometries of the WASM sizes and their fingerprint bits at v1
* [ModuleSISGame.lean](ProtogaLattice/Spec/Parameters/ModuleSISGame.lean): Module-SIS experiment shared with Paper 2, Definition 10.1 and Theorem 10.2
* [Modulus.lean](ProtogaLattice/Spec/Parameters/Modulus.lean): v1's modulus: DR-022's prime `2^64 − 59`
* [Profile.lean](ProtogaLattice/Spec/Parameters/Profile.lean): v1's parameters: derived bounds, sizes, validity and the MSIS instances
* [Ring.lean](ProtogaLattice/Spec/Parameters/Ring.lean): v1's ring: `F_q[X]/(X^64 + 1)` over `2^64 − 59`, and Akita's rings `X^d + 1`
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

`ProtogaLattice/Spec/Transcript/Duplex/`

* [Model.lean](ProtogaLattice/Spec/Transcript/Duplex/Model.lean): DR-008's duplex sponge, as a computation that calls its permutation

`ProtogaLattice/Spec/Transcript/FiatShamir/`

* [Transcript.lean](ProtogaLattice/Spec/Transcript/FiatShamir/Transcript.lean): v1's Fiat–Shamir transcript: operations, frames, requests and samplers

`PGLToMathlib/Algebra/MvPolynomial/`

* [Grid.lean](PGLToMathlib/Algebra/MvPolynomial/Grid.lean): Polynomials that vanish on a grid of a sampling set
* [SchwartzZippel.lean](PGLToMathlib/Algebra/MvPolynomial/SchwartzZippel.lean): The Schwartz–Zippel lemma over sampling sets

`PGLToMathlib/Data/Fintype/`

* [Perm.lean](PGLToMathlib/Data/Fintype/Perm.lean): Permutations that extend a partial injection

`PGLToMathlib/Data/Int/`

* [Digits.lean](PGLToMathlib/Data/Int/Digits.lean): Signed and balanced digits of integers

`tests/`

* [Whiteout.lean](tests/Whiteout.lean): Whiteout experimental theorem audits

`tests/Compression/`

* [CheckpointRegression.lean](tests/Compression/CheckpointRegression.lean): Checkpoint loss and rejection boundaries of the registered kind-15 verifier
* [CompressionAlgebra.lean](tests/Compression/CompressionAlgebra.lean): The compression algebra: ring equations at a point, batching and the committed key
* [CompressionGame.lean](tests/Compression/CompressionGame.lean): The compression games: public-coin games, state restoration and the sum-check
* [CompressionLane.lean](tests/Compression/CompressionLane.lean): The claims of the compression argument on the lane cube: soundness, completeness and the error at v1
* [CompressionLib.lean](tests/Compression/CompressionLib.lean): The compression libraries: cubes, roots, densities, sum-check rounds and logUp
* [CompressionVerifier.lean](tests/Compression/CompressionVerifier.lean): The compression verifier: its game and its soundness bound with ideal openings

`tests/Exec/`

* [ExecBatch8.lean](tests/Exec/ExecBatch8.lean): Eight-column prepared evaluation batch audits
* [ExecBlockHistory.lean](tests/Exec/ExecBlockHistory.lean): Block witness search on a cyclic application and a one-step v1 application
* [ExecBoot.lean](tests/Exec/ExecBoot.lean): PGL-Boot and DR-004's repaired boot as an executable reference
* [ExecCCS.lean](tests/Exec/ExecCCS.lean): A CCS over `ℤ_q` as an executable reference: satisfaction, θ, the encoding and the public state
* [ExecChallenge.lean](tests/Exec/ExecChallenge.lean): DR-023's challenge decoder: known answers and its law
* [ExecChange.lean](tests/Exec/ExecChange.lean): DR-039. Three Starstream spends under the v1 lane protocol
* [ExecCircuit.lean](tests/Exec/ExecCircuit.lean): The circuit framework: rows `a · b + s⁷ = c`, the bridge to v1's CCS, and Poseidon2 re-proved in it
* [ExecDirectFile.lean](tests/Exec/ExecDirectFile.lean): DR-038 direct file framing and replay on registered v1 one-step lanes
* [ExecDirectFresh.lean](tests/Exec/ExecDirectFresh.lean): Direct-assignment fresh-only compression targets and axiom audit
* [ExecDuplex.lean](tests/Exec/ExecDuplex.lean): DR-008's duplex against the Python reference
* [ExecFiatShamir.lean](tests/Exec/ExecFiatShamir.lean): v1's Fiat–Shamir transcript
* [ExecFold.lean](tests/Exec/ExecFold.lean): DR-001's fold at `k = 1` as an executable reference
* [ExecGadgets.lean](tests/Exec/ExecGadgets.lean): The circuit framework's first gadgets: bits, tests, selection, decomposition, the sampler of `C`
* [ExecGolden.lean](tests/Exec/ExecGolden.lean): The Poseidon2 circuit, the setup and the golden vector
* [ExecHash.lean](tests/Exec/ExecHash.lean): SHAKE128 and SHAKE256 known-answer tests
* [ExecHeterogeneousFresh.lean](tests/Exec/ExecHeterogeneousFresh.lean): Joint extraction for the live create circuit dimensions
* [ExecJointBlock.lean](tests/Exec/ExecJointBlock.lean): Audit of the compiled joint memory block
* [ExecJointDirect.lean](tests/Exec/ExecJointDirect.lean): Joint execution from the direct opening
* [ExecJointEndpoints.lean](tests/Exec/ExecJointEndpoints.lean): DR-039 and DR-040. Audit of joint memory histories and committed RAM
* [ExecJointLive.lean](tests/Exec/ExecJointLive.lean): One registered compression format per vector of joint step counts
* [ExecJointMemory.lean](tests/Exec/ExecJointMemory.lean): Exact memory in one bounded application run
* [ExecJointRegistration.lean](tests/Exec/ExecJointRegistration.lean): Security of compressed joint application blocks
* [ExecJointSecurity.lean](tests/Exec/ExecJointSecurity.lean): Audit of joint knowledge and soundness for compressed proof files
* [ExecLane.lean](tests/Exec/ExecLane.lean): DR-030's executable step on the lane cube
* [ExecLaneCircuit.lean](tests/Exec/ExecLaneCircuit.lean): DR-030's F′ on the lane cube: its gadgets
* [ExecLaneFPrime.lean](tests/Exec/ExecLaneFPrime.lean): `F'` on the lane cube, its IVC and its package: DR-030's unit H4
* [ExecLaneFinal.lean](tests/Exec/ExecLaneFinal.lean): The compressed final verifier and IVC knowledge with compressed final proofs on the lane cube
* [ExecLaneKernels.lean](tests/Exec/ExecLaneKernels.lean): The lane prover's kernels as Lean identities
* [ExecMemory.lean](tests/Exec/ExecMemory.lean): Memory checking for Starstream's runs on the IVC: the circuit, its block and Rust's cells
* [ExecMemoryClose.lean](tests/Exec/ExecMemoryClose.lean): DR-037's close: its targets and the axiom audit of every theorem of the close block
* [ExecMemoryModel.lean](tests/Exec/ExecMemoryModel.lean): Memory checking's model for Starstream's runs: Nebula's soundness, its bound and its game
* [ExecMemoryRun.lean](tests/Exec/ExecMemoryRun.lean): DR-037's memory run on v1's IVC: a step run and its one-step close, extracted together
* [ExecMemoryRunComplete.lean](tests/Exec/ExecMemoryRunComplete.lean): DR-037's whole-run step, block and run, complete
* [ExecMemorySpans.lean](tests/Exec/ExecMemorySpans.lean): DR-037's spans: their targets and the axiom audit of every theorem of the spans
* [ExecMerged.lean](tests/Exec/ExecMerged.lean): DR-015's merged sum-check, executable: the round messages, the closed forms and the prover
* [ExecOrbit63.lean](tests/Exec/ExecOrbit63.lean): Axiom audits for the scaled dyadic commitment transform
* [ExecPieceInner.lean](tests/Exec/ExecPieceInner.lean): Checks for the linked create's inner CBOR fields
* [ExecPieceMetadata.lean](tests/Exec/ExecPieceMetadata.lean): Canonical create metadata decoder checks
* [ExecPieceWire.lean](tests/Exec/ExecPieceWire.lean): Checks for the linked create proof envelope
* [ExecPoseidon2.lean](tests/Exec/ExecPoseidon2.lean): Poseidon2 known-answer tests
* [ExecRange.lean](tests/Exec/ExecRange.lean): DR-003's range proof as an executable reference
* [ExecRq.lean](tests/Exec/ExecRq.lean): The executable ring `R_q` and its byte interfaces
* [ExecRunCreate.lean](tests/Exec/ExecRunCreate.lean): DR-037's whole-run create: its frame of any number of runs and the axiom audit of its theorems

`tests/Meta/`

* [AdaptiveSecurityAxioms.lean](tests/Meta/AdaptiveSecurityAxioms.lean): Axiom checks for the adaptive fold and history security games
* [AdaptiveSecurityStageAxioms.lean](tests/Meta/AdaptiveSecurityStageAxioms.lean): Axiom checks for adaptive fold and history lemmas, part 2
* [AuditNegative.lean](tests/Meta/AuditNegative.lean): What `#audit_axioms` rejects
* [AxiomAudit.lean](tests/Meta/AxiomAudit.lean): The fail-closed axiom audit command
* [CompressedOpeningAxioms.lean](tests/Meta/CompressedOpeningAxioms.lean): Axiom checks for the Akita compressed opening verifier and soundness proofs
* [ExecIVCAxioms.lean](tests/Meta/ExecIVCAxioms.lean): Axiom checks for Exec.IVC and Protocols.IVC lemmas
* [HistoryPhysicalAxioms.lean](tests/Meta/HistoryPhysicalAxioms.lean): Axiom checks for one-fold extraction on the physical permutation
* [HistoryReplayReductionAxioms.lean](tests/Meta/HistoryReplayReductionAxioms.lean): Axiom checks for clear-file history replay and recovery
* [HistoryStackingAxioms.lean](tests/Meta/HistoryStackingAxioms.lean): Axiom checks for the physical stacking challenge and its full-output retries
* [KeyAndFoldCostAxioms.lean](tests/Meta/KeyAndFoldCostAxioms.lean): Axiom checks for the finite machines used by the v1 cost claims
* [NonVacuity.lean](tests/Meta/NonVacuity.lean): Non-vacuity of the soundness targets
* [Notation.lean](tests/Meta/Notation.lean): Notation shared by the test files
* [PremiseAudit.lean](tests/Meta/PremiseAudit.lean): Claims theorem and premise audit command
* [PremiseCensus.lean](tests/Meta/PremiseCensus.lean): Explicit claims and their checked premise list
* [ProfileReductionAxioms.lean](tests/Meta/ProfileReductionAxioms.lean): Axiom checks for security reductions and machine costs
* [RecursiveUpdateAxioms.lean](tests/Meta/RecursiveUpdateAxioms.lean): Axiom checks for recursive update machines

`tests/Paper/`

* [AuthorPoints.lean](tests/Paper/AuthorPoints.lean): Two improvements to the paper: quotients in a basis, a smaller MSIS bound
* [Claims.lean](tests/Paper/Claims.lean): The paper's claims: Sections 2 and 5, Figures 2 and 3, Lemma 1 and Table 3
* [Counterexamples.lean](tests/Paper/Counterexamples.lean): Counterexamples to Section 5.2 as printed
* [Extraction.lean](tests/Paper/Extraction.lean): Extraction: rewinding, MSIS binding and explicit bounds
* [RangeProof.lean](tests/Paper/RangeProof.lean): Appendix C: the sumcheck, Π_NC and the Neo embedding
* [SchwartzZippel.lean](tests/Paper/SchwartzZippel.lean): Lemma 1: Schwartz–Zippel over a sampling set

`tests/V1/`

* [Binding.lean](tests/V1/Binding.lean): The binding route: v1's step at `k = 1` from a fraction of the challenges
* [CCSStep.lean](tests/V1/CCSStep.lean): DR-010: a CCS over `F_q`, its public columns and its fresh witnesses
* [Chain.lean](tests/V1/Chain.lean): S1 targets: does extraction compose across a schedule?
* [Corollary1.lean](tests/V1/Corollary1.lean): Definition 7 and Corollary 1
* [FrozenClaims.lean](tests/V1/FrozenClaims.lean): Transitive statement fingerprints for the v1 comparator targets
* [Knowledge.lean](tests/V1/Knowledge.lean): Knowledge soundness: special soundness on trees, and v1's knowledge errors
* [LaneRun.lean](tests/V1/LaneRun.lean): DR-030: v1's run on the lane cube, its extraction at `κ = 17`, completeness and non-vacuity
* [LaneStep.lean](tests/V1/LaneStep.lean): DR-030: v1's step on the lane cube, its knowledge error, its trees and its binding route
* [MergedFrontEnd.lean](tests/V1/MergedFrontEnd.lean): DR-015: the accumulator with a carried point, the batching identity, `σ` and the merged front end
* [MergedStep.lean](tests/V1/MergedStep.lean): v1's step: the fold at degree `1` with `σ`, path independence and completeness
* [Nega64.lean](tests/V1/Nega64.lean): DR-022's ring `F_q[X]/(X^64 + 1)`: norms, challenges, units, digits and the range proof
* [Profile.lean](tests/V1/Profile.lean): v1's parameter profile
* [Repaired.lean](tests/V1/Repaired.lean): DR-004, the deferred boot: the gated system, sub-digits, completeness, non-vacuity and the profile
* [Schedule.lean](tests/V1/Schedule.lean): Schedules of folds and boots: completeness and the norm budget
* [SlackFold.lean](tests/V1/SlackFold.lean): DR-001: the slack-variable fold, and PGL-Boot on its accumulator
* [SpongeTrace.lean](tests/V1/SpongeTrace.lean): DR-013's permutation step: the sponge's trace, BackTrack, LookAhead and the bad event
* [StackChain.lean](tests/V1/StackChain.lean): DR-027: the stacked light chain
* [StackRun.lean](tests/V1/StackRun.lean): The stacked run: the model, completeness and non-vacuity
* [StepNonVacuity.lean](tests/V1/StepNonVacuity.lean): Non-vacuity of Corollary 1's soundness target

`tests/Whiteout/`

* [Adapter.lean](tests/Whiteout/Adapter.lean): Public inputs and executable row checks for a masked create
* [AdaptiveFork.lean](tests/Whiteout/AdaptiveFork.lean): Replay failure bounds at adaptively selected oracle addresses
* [AdaptivePrivacy.lean](tests/Whiteout/AdaptivePrivacy.lean): Uniform masking of an adaptive message sequence
* [Application.lean](tests/Whiteout/Application.lean): Registered application rows and their initial claims
* [Authentication.lean](tests/Whiteout/Authentication.lean): Deriving the native response equations from the create verifier rows
* [Batching.lean](tests/Whiteout/Batching.lean): Error bounds for random linear and multilinear checks
* [BindingLift.lean](tests/Whiteout/BindingLift.lean): The signed lift and the fixed-point Whiteout challenge check
* [BindingMasked.lean](tests/Whiteout/BindingMasked.lean): Public messages, canonical work nonces and the three masked layers at cut two
* [BindingOpenings.lean](tests/Whiteout/BindingOpenings.lean): All five evaluations for a single accepted registered replay
* [BindingPCS.lean](tests/Whiteout/BindingPCS.lean): Two singleton completion commitments at the shared fused point
* [BindingPrefix.lean](tests/Whiteout/BindingPrefix.lean): Rebuilding the Whiteout setup from the registered application and masked prefix
* [BindingProjection.lean](tests/Whiteout/BindingProjection.lean): The Akita projection transpose at the registered create's fused point
* [BindingRecord.lean](tests/Whiteout/BindingRecord.lean): Constructing the 241 verifier fields from recomputed challenges
* [BindingReplay.lean](tests/Whiteout/BindingReplay.lean): Replaying the product, batching and fused challenges on the same channel
* [BindingResponse.lean](tests/Whiteout/BindingResponse.lean): Response equations and three accepted runs with the same setup
* [BindingSponge.lean](tests/Whiteout/BindingSponge.lean): The Akita verifier's Keccak transcript and Q64 challenge tape
* [BindingVerifier.lean](tests/Whiteout/BindingVerifier.lean): Registered local verification with a single runChannel and two committed sources
* [Blake3.lean](tests/Whiteout/Blake3.lean): Output lengths and prefix consistency of the BLAKE3 implementation
* [BoundAdaptive.lean](tests/Whiteout/BoundAdaptive.lean): Adaptive selection of a transcript with the original PCS extractor
* [BoundDraw.lean](tests/Whiteout/BoundDraw.lean): The six row words after the root nonce gate
* [BoundExecution.lean](tests/Whiteout/BoundExecution.lean): Concrete response and two-row opening bounds for registered create
* [BoundFrame.lean](tests/Whiteout/BoundFrame.lean): Rounding at each frequency and across the integer frame
* [BoundLag.lean](tests/Whiteout/BoundLag.lean): The autocorrelation check bounds the energy at each odd frequency
* [BoundOpening.lean](tests/Whiteout/BoundOpening.lean): Recovering the two singleton openings from an Akita root trace
* [BoundPolicy.lean](tests/Whiteout/BoundPolicy.lean): Centered Euclidean bounds for Whiteout responses
* [BoundProduct.lean](tests/Whiteout/BoundProduct.lean): Negacyclic multiplication in the high precision frame
* [BoundProjection.lean](tests/Whiteout/BoundProjection.lean): The registered projection and the integer lift of the response norm
* [BoundResult.lean](tests/Whiteout/BoundResult.lean): Accepted packets with the original PCS and an optional digit range guarantee
* [BoundRoots.lean](tests/Whiteout/BoundRoots.lean): Integer frame certificate for the Whiteout lift check
* [BoundSampler.lean](tests/Whiteout/BoundSampler.lean): Equal preimage counts for the six-word PCS sampler
* [BoundSpectral.lean](tests/Whiteout/BoundSpectral.lean): From the checked integer margins to the response policy
* [BoundTransport.lean](tests/Whiteout/BoundTransport.lean): Response bounds for the registered create transport
* [BridgeAgreement.lean](tests/Whiteout/BridgeAgreement.lean): Agreement between public verifier responses and the modeled packet check
* [Canonical.lean](tests/Whiteout/Canonical.lean): Canonical sumcheck messages for a registered create
* [Challenge.lean](tests/Whiteout/Challenge.lean): Three accepted scalar challenges at a fixed prefix
* [Checkpoint.lean](tests/Whiteout/Checkpoint.lean): Restoring a registered attempt from a verified opening certificate
* [CoinAddress.lean](tests/Whiteout/CoinAddress.lean): Shared Sigma table at the typed packet prefix
* [CoinAudit.lean](tests/Whiteout/CoinAudit.lean): Finite sampling and shared oracle theorem audits
* [CoinBand.lean](tests/Whiteout/CoinBand.lean): Ambiguous high words and Gaussian fallback capacity
* [CoinBudget.lean](tests/Whiteout/CoinBudget.lean): Finite precision budget for the counted joint Sigma response
* [CoinCdt.lean](tests/Whiteout/CoinCdt.lean): Cumulative threshold scans and variation of their output laws
* [CoinCoefficients.lean](tests/Whiteout/CoinCoefficients.lean): Curvature, signed linear coefficient and the integer peak
* [CoinCombined.lean](tests/Whiteout/CoinCombined.lean): Propagating finite precision through the full salted response game
* [CoinCoset.lean](tests/Whiteout/CoinCoset.lean): Payload cosets, acceptance probability and conditioning
* [CoinCreate.lean](tests/Whiteout/CoinCreate.lean): Salted create with a fixed challenge-independent reference sampler
* [CoinDummy.lean](tests/Whiteout/CoinDummy.lean): Certified Q192 rounding of the four dummy accept probabilities
* [CoinErase.lean](tests/Whiteout/CoinErase.lean): Releasing only the selected work reply to a bounded continuation
* [CoinExact.lean](tests/Whiteout/CoinExact.lean): Integer certificates for the truncated starting Gaussian CDF
* [CoinExp.lean](tests/Whiteout/CoinExp.lean): Reference exponential on every nonnegative Q192 input
* [CoinExponent.lean](tests/Whiteout/CoinExponent.lean): Fixed-point payload exponent and clamped acceptance
* [CoinFactors.lean](tests/Whiteout/CoinFactors.lean): Q256 coarse and fine exponential table certificates
* [CoinFast.lean](tests/Whiteout/CoinFast.lean): The Q64 exponential threshold for a Q192 input
* [CoinForget.lean](tests/Whiteout/CoinForget.lean): Retaining only the accepted ticket after counted retries
* [CoinGate.lean](tests/Whiteout/CoinGate.lean): Coupled shift and acceptance cuts with an independent dummy word
* [CoinGrid.lean](tests/Whiteout/CoinGrid.lean): Sixteen subtract-and-select steps of the Q256 range reduction
* [CoinHistory.lean](tests/Whiteout/CoinHistory.lean): Adaptive nonce-bearing histories with one shared oracle table
* [CoinHorner.lean](tests/Whiteout/CoinHorner.lean): Fixed-point error for the degree-17 exponential in exp_neg_mantissa_shift_ct
* [CoinKernel.lean](tests/Whiteout/CoinKernel.lean): Public response and bounded observation on the same oracle table
* [CoinLedger.lean](tests/Whiteout/CoinLedger.lean): Create precision, both directions and the three-run oracle budget
* [CoinLine.lean](tests/Whiteout/CoinLine.lean): Transport classes from integer curvature and linear coefficients
* [CoinLog.lean](tests/Whiteout/CoinLog.lean): Directed exponential certificate for the range reduction logarithm
* [CoinOracle.lean](tests/Whiteout/CoinOracle.lean): Fresh replies at adaptively selected oracle addresses
* [CoinPacked.lean](tests/Whiteout/CoinPacked.lean): Little-endian limbs and the packed Bernoulli decision
* [CoinPayload.lean](tests/Whiteout/CoinPayload.lean): A Gaussian proposal through rejection, normalization and independent outputs
* [CoinPeak.lean](tests/Whiteout/CoinPeak.lean): Fixed-point Newton inversion and integer peak selection for create
* [CoinProgress.lean](tests/Whiteout/CoinProgress.lean): Expected rejection work and the first exhausted fallback reserve
* [CoinProposal.lean](tests/Whiteout/CoinProposal.lean): CDF_620 proposal law for a payload coordinate
* [CoinRayTail.lean](tests/Whiteout/CoinRayTail.lean): Full and one-sided Gaussian sums behind transport rays
* [CoinRays.lean](tests/Whiteout/CoinRays.lean): Q192 product, ray and clipped transport threshold errors
* [CoinRepeat.lean](tests/Whiteout/CoinRepeat.lean): Adaptive stopping loops with one selected reply per search on a shared table
* [CoinReserve.lean](tests/Whiteout/CoinReserve.lean): Fast and packed acceptance with the implemented exponential thresholds
* [CoinRows.lean](tests/Whiteout/CoinRows.lean): Generating the coupled transport gates for every reachable line
* [CoinScale.lean](tests/Whiteout/CoinScale.lean): From the two rescaled tail formulas to the Q192 movement gates
* [CoinSearch.lean](tests/Whiteout/CoinSearch.lean): First passing work reply on a shared oracle table
* [CoinSeed.lean](tests/Whiteout/CoinSeed.lean): Transport seeds from the clipped public reciprocal and exponential
* [CoinSelected.lean](tests/Whiteout/CoinSelected.lean): Finite word attempts compared on all capped results and retry counts
* [CoinShared.lean](tests/Whiteout/CoinShared.lean): Finite create responses on one oracle, including the failure continuation
* [CoinSlots.lean](tests/Whiteout/CoinSlots.lean): Conditional law of the four reserved fallback slots
* [CoinStage.lean](tests/Whiteout/CoinStage.lean): One finite transport step relative to the exact down and stay masses
* [CoinSystem.lean](tests/Whiteout/CoinSystem.lean): One salted create run through finite transport and shared-table verification
* [CoinTail.lean](tests/Whiteout/CoinTail.lean): Full integer Gaussian comparison for a starting lift
* [CoinTape.lean](tests/Whiteout/CoinTape.lean): One starting pair and a fixed transport tape before the nonce search
* [CoinTransport.lean](tests/Whiteout/CoinTransport.lean): Accumulated transport error against the countable ideal density
* [CoinVector.lean](tests/Whiteout/CoinVector.lean): Independent starting pair for a create attempt and its countable target
* [CoinWord.lean](tests/Whiteout/CoinWord.lean): A single scaled Q192 word for movement and survival
* [Completeness.lean](tests/Whiteout/Completeness.lean): Existence of honest messages for registered inputs
* [Completion.lean](tests/Whiteout/Completion.lean): Product and fused sumcheck verification
* [CompletionPadding.lean](tests/Whiteout/CompletionPadding.lean): Opening identities at the padded completion points
* [CompletionProof.lean](tests/Whiteout/CompletionProof.lean): Cubic interpolation and replay of completion checks
* [CreateRegistration.lean](tests/Whiteout/CreateRegistration.lean): Layout and challenge path for the three registered runs
* [DrawBudget.lean](tests/Whiteout/DrawBudget.lean): Exhaustion of bounded transcript sampling
* [Envelope.lean](tests/Whiteout/Envelope.lean): Agreement of outer and inner copies in the opening
* [Executable.lean](tests/Whiteout/Executable.lean): Evaluation of fresh and main sumcheck messages
* [Execution.lean](tests/Whiteout/Execution.lean): Registration of application queries and execution extraction
* [ForkAverage.lean](tests/Whiteout/ForkAverage.lean): Averaging the three-response bound over prover coins
* [ForkCounting.lean](tests/Whiteout/ForkCounting.lean): Unique and repeated labels in unsuccessful replay samples
* [ForkCubic.lean](tests/Whiteout/ForkCubic.lean): Probability of three distinct responses at one address
* [ForkEvidence.lean](tests/Whiteout/ForkEvidence.lean): Building registered extraction evidence from local packet checks
* [ForkPacket.lean](tests/Whiteout/ForkPacket.lean): Typed challenge addresses and acceptance of a single packet
* [ForkProcedure.lean](tests/Whiteout/ForkProcedure.lean): Returning three packets with a bounded oracle computation
* [ForkRegistered.lean](tests/Whiteout/ForkRegistered.lean): From randomized replay to a registered execution certificate
* [ForkRing.lean](tests/Whiteout/ForkRing.lean): Invertible challenge differences and extraction in the v1 ring
* [ForkSearch.lean](tests/Whiteout/ForkSearch.lean): Searching a finite replay schedule for two fresh labels
* [ForkSuccess.lean](tests/Whiteout/ForkSuccess.lean): Two-rerun success for randomized provers
* [ForkTranscript.lean](tests/Whiteout/ForkTranscript.lean): Accepted reruns with the same prefix and distinct challenges
* [ForkTwo.lean](tests/Whiteout/ForkTwo.lean): Charging two reruns to the distinct addresses queried
* [Gadget.lean](tests/Whiteout/Gadget.lean): Bit-plane transpose at a little-endian evaluation point
* [Gate.lean](tests/Whiteout/Gate.lean): Completion checks at the verifier boundary
* [Generate.lean](tests/Whiteout/Generate.lean): Construction of honest fresh and main round messages
* [HistoryPrivacy.lean](tests/Whiteout/HistoryPrivacy.lean): Composition of privacy across commands and observed retries
* [Honest.lean](tests/Whiteout/Honest.lean): Recovery of honest sumcheck values from their coefficients
* [IntegerNorm.lean](tests/Whiteout/IntegerNorm.lean): Integer interpretation of the opened squared response length
* [InteractiveBatches.lean](tests/Whiteout/InteractiveBatches.lean): Challenge error bounds for interactive batches
* [InteractiveCreate.lean](tests/Whiteout/InteractiveCreate.lean): Interactive create attempts and the masked wire
* [InteractiveRounds.lean](tests/Whiteout/InteractiveRounds.lean): Accounting for errors across adaptive rounds
* [InteractiveSoundness.lean](tests/Whiteout/InteractiveSoundness.lean): Soundness of the ideal interactive create game
* [JointPrivacy.lean](tests/Whiteout/JointPrivacy.lean): Joint simulation of commitments, masked rounds and retries
* [Labels.lean](tests/Whiteout/Labels.lean): Adaptive residue labels in the transport sampler
* [Lane.lean](tests/Whiteout/Lane.lean): Lane validity and residual auxiliary checks
* [LawCombined.lean](tests/Whiteout/LawCombined.lean): From the salted schedule to a public response kernel
* [LawCreate.lean](tests/Whiteout/LawCreate.lean): The twelve salt draws of the direct create profile
* [LawGeometry.lean](tests/Whiteout/LawGeometry.lean): Outer, residual and joint pad image bounds for direct create
* [LawHash.lean](tests/Whiteout/LawHash.lean): Finite leftover hash bound for joint image laws
* [LawJoint.lean](tests/Whiteout/LawJoint.lean): Accepted joint response, counted retries and the programmed Sigma view
* [LawNonce.lean](tests/Whiteout/LawNonce.lean): First passing fresh challenge and its programmed reply
* [LawOrdered.lean](tests/Whiteout/LawOrdered.lean): Retaining the pad image from the header through all masked rounds
* [LawPad.lean](tests/Whiteout/LawPad.lean): Joint uniform pad image and mixed coefficient after selection
* [LawSalt.lean](tests/Whiteout/LawSalt.lean): Balanced salt differences and collisions under uniformly sampled ring matrices
* [LawSchedule.lean](tests/Whiteout/LawSchedule.lean): Adaptive commitment games under one public setup
* [LawTransport.lean](tests/Whiteout/LawTransport.lean): Joint label and capped response law for exact transport
* [LinearAux.lean](tests/Whiteout/LinearAux.lean): The eight bit-plane contractions in the auxiliary evaluation
* [LinearCut.lean](tests/Whiteout/LinearCut.lean): The low lanes, slot weights and final partial ring of the residual adjoint
* [LinearEvaluation.lean](tests/Whiteout/LinearEvaluation.lean): Equality of the optimized and padded Whiteout evaluation pairs
* [LinearForms.lean](tests/Whiteout/LinearForms.lean): Compiling the lambda and product rows to pad and residual tensors
* [LinearMatrix.lean](tests/Whiteout/LinearMatrix.lean): Sliced first messages and the create setup rectangles
* [LinearOpening.lean](tests/Whiteout/LinearOpening.lean): A shared opening of the pads and witness table
* [LinearOuter.lean](tests/Whiteout/LinearOuter.lean): Outer residual transpose on the live create blocks
* [LinearPad.lean](tests/Whiteout/LinearPad.lean): Contraction of native pad columns, slots and lanes
* [LinearResponse.lean](tests/Whiteout/LinearResponse.lean): Supplying both authenticated linear fields to the response proof
* [LinearRows.lean](tests/Whiteout/LinearRows.lean): Separating the eight gadget planes from the shared matrix rows
* [LinearStream.lean](tests/Whiteout/LinearStream.lean): The tiled verifier against dense forward columns from the same coefficient stream
* [LinearTensor.lean](tests/Whiteout/LinearTensor.lean): Contracting the two padded Whiteout columns at independent points
* [NativeBase.lean](tests/Whiteout/NativeBase.lean): Base-ring scalars and coordinates of extension-ring outputs
* [NativeBatch.lean](tests/Whiteout/NativeBatch.lean): Constant coefficient of the aggregated native quadratic
* [NativeCompiled.lean](tests/Whiteout/NativeCompiled.lean): The compressed scalarity term agrees at every homogeneous input
* [NativeCompleteness.lean](tests/Whiteout/NativeCompleteness.lean): Equivalence of decoded residual validity and all native coefficient equations
* [NativeCut.lean](tests/Whiteout/NativeCut.lean): Constant coefficient of the native residual witness evaluation
* [NativeEndpoint.lean](tests/Whiteout/NativeEndpoint.lean): Evaluation of the live cut coordinates of the extracted vector
* [NativeExecution.lean](tests/Whiteout/NativeExecution.lean): Registered execution from the native ring correspondence
* [NativeFrame.lean](tests/Whiteout/NativeFrame.lean): The 454 masked field elements in their recorded prefix windows
* [NativeGroup.lean](tests/Whiteout/NativeGroup.lean): Canonical encoding of the 32 compressed commitment coefficients
* [NativeHints.lean](tests/Whiteout/NativeHints.lean): Decoding a masked cubic transcript commutes with affine lowering
* [NativeLayout.lean](tests/Whiteout/NativeLayout.lean): The registered create layout in setup order
* [NativeLinear.lean](tests/Whiteout/NativeLinear.lean): Native ring linear forms on the homogeneous Group 0 witness
* [NativePacket.lean](tests/Whiteout/NativePacket.lean): Decoding three checked responses with the original registered rows
* [NativePacking.lean](tests/Whiteout/NativePacking.lean): Transposing the opening contribution of a packed table
* [NativePads.lean](tests/Whiteout/NativePads.lean): Stride-four projection of balanced radix-16 pads and the mask polynomial
* [NativePath.lean](tests/Whiteout/NativePath.lean): The cut-two chain back to the registered 22-variable query
* [NativeRange.lean](tests/Whiteout/NativeRange.lean): The normalized degree-four round in a masked range check
* [NativeRecovery.lean](tests/Whiteout/NativeRecovery.lean): Completeness and decoding for native extension-ring responses
* [NativeRelation.lean](tests/Whiteout/NativeRelation.lean): Label assignment and joint decoding of a create residual
* [NativeReplay.lean](tests/Whiteout/NativeReplay.lean): Reverse transfer through a masked coefficient-packing sumcheck
* [NativeRows.lean](tests/Whiteout/NativeRows.lean): Projection of application products with scalar left operands
* [NativeScalarity.lean](tests/Whiteout/NativeScalarity.lean): Factoring aligned scalarity weights through the negacyclic involution
* [NativeSigma.lean](tests/Whiteout/NativeSigma.lean): Three-response extraction with extension-ring quadratic outputs
* [NativeStage.lean](tests/Whiteout/NativeStage.lean): Range and stage-two oracle checks of the three masked levels
* [NativeUnique.lean](tests/Whiteout/NativeUnique.lean): Binding fixes the short scaled witness before aggregation
* [NativeVector.lean](tests/Whiteout/NativeVector.lean): The signed completion column determines the base-ring response
* [NativeWeights.lean](tests/Whiteout/NativeWeights.lean): Squarefree aggregation labels for the native residual relation
* [Online.lean](tests/Whiteout/Online.lean): Dependence of canonical messages on earlier rounds
* [OnlineMask.lean](tests/Whiteout/OnlineMask.lean): Causality and correctness of the masked issuance schedule
* [Opening.lean](tests/Whiteout/Opening.lean): Parsing and framing the Akita opening
* [OracleLabel.lean](tests/Whiteout/OracleLabel.lean): Work bit, residue label and signed lift decoding
* [OracleTree.lean](tests/Whiteout/OracleTree.lean): First visits and the final verifier query in an adaptive oracle run
* [Packet.lean](tests/Whiteout/Packet.lean): Parsing a joint proof and preparing the registered query
* [PacketCompleteness.lean](tests/Whiteout/PacketCompleteness.lean): Honest packet verification across three attempts
* [Paths.lean](tests/Whiteout/Paths.lean): Reaching and clearing the joint application checks
* [Privacy.lean](tests/Whiteout/Privacy.lean): Statistical distance and finite simulation games
* [PrivacyMargin.lean](tests/Whiteout/PrivacyMargin.lean): Error budget for the simulated view
* [PrivateAttempts.lean](tests/Whiteout/PrivateAttempts.lean): Bounded rejection with a hidden state shared across Sigma attempts
* [PrivateAux.lean](tests/Whiteout/PrivateAux.lean): Encoding the first message and the auxiliary witness
* [PrivateBoundary.lean](tests/Whiteout/PrivateBoundary.lean): Completeness and conditional privacy for the same registered verifier
* [PrivateCompletion.lean](tests/Whiteout/PrivateCompletion.lean): A common completion procedure on correlated simulation inputs
* [PrivateFrame.lean](tests/Whiteout/PrivateFrame.lean): Reconstructing the complete packet from the public view
* [PrivateInput.lean](tests/Whiteout/PrivateInput.lean): Compression witnesses and tables supplied to the joint opening
* [PrivateLaw.lean](tests/Whiteout/PrivateLaw.lean): Joint mass deficits and adaptive masking of the three opening layers
* [PrivateLedger.lean](tests/Whiteout/PrivateLedger.lean): Privacy of retries, failure and the successful ledger packet
* [PrivateRing.lean](tests/Whiteout/PrivateRing.lean): Uniformity of the native quadratic coefficient under a fresh packed mask
* [PrivateSigma.lean](tests/Whiteout/PrivateSigma.lean): Reconstructing the first message and completion products from an accepted response
* [PrivateTrial.lean](tests/Whiteout/PrivateTrial.lean): Replacing the joint image distribution and the accepted response law
* [Prover.lean](tests/Whiteout/Prover.lean): Correctness and distribution of honest issuance
* [ProverLayout.lean](tests/Whiteout/ProverLayout.lean): Layout of the honest registered prover
* [Public.lean](tests/Whiteout/Public.lean): Public columns and terminal sums for the three runs
* [Receipt.lean](tests/Whiteout/Receipt.lean): Exact bytes of successful prover and verifier checks
* [RefActual.lean](tests/Whiteout/RefActual.lean): Keeping the residual and pad draws private on each execution tape
* [RefApp.lean](tests/Whiteout/RefApp.lean): The registered create prover issues an aligned and satisfied application
* [RefAudit.lean](tests/Whiteout/RefAudit.lean): Reference honesty audits
* [RefBinary.lean](tests/Whiteout/RefBinary.lean): Binary stage weights at the three physical witness layouts
* [RefCPU.lean](tests/Whiteout/RefCPU.lean): Computing the cut value from compact stages and replaying the masked prefix
* [RefChain.lean](tests/Whiteout/RefChain.lean): Chaining the three successful sessions at the actual masked parent slots
* [RefClosed.lean](tests/Whiteout/RefClosed.lean): Whole-program comparison for histories produced by the direct CPU path
* [RefCompare.lean](tests/Whiteout/RefCompare.lean): Simulator comparison integrating over both original draws
* [RefCut.lean](tests/Whiteout/RefCut.lean): Folding the same zero-extended cut used by the residual commitment
* [RefDirect.lean](tests/Whiteout/RefDirect.lean): Direct create with independent prover and replay weight calculations
* [RefEntry.lean](tests/Whiteout/RefEntry.lean): From packed fields and sampled salts to a complete reference and honest statement
* [RefFinish.lean](tests/Whiteout/RefFinish.lean): Successful range and relation session exits imply the native stage equations
* [RefFold.lean](tests/Whiteout/RefFold.lean): The live cut suffix folds to one element in transcript order
* [RefLayer.lean](tests/Whiteout/RefLayer.lean): Unmasking the two generated sumchecks at one recursive level
* [RefLevel.lean](tests/Whiteout/RefLevel.lean): Generated masked stages satisfy their three native equations
* [RefMessages.lean](tests/Whiteout/RefMessages.lean): Producing the masked layer messages from the two honest round polynomials
* [RefPad.lean](tests/Whiteout/RefPad.lean): Unpacking all regular, operand and stage pad positions
* [RefPadRadix.lean](tests/Whiteout/RefPadRadix.lean): Balanced decomposition of the two pad field coordinates
* [RefPadScatter.lean](tests/Whiteout/RefPadScatter.lean): Scattering pad digits in setup order recovers every sampled pad
* [RefPhysical.lean](tests/Whiteout/RefPhysical.lean): Prover commitment evaluations and the independently replayed stage weights
* [RefProduce.lean](tests/Whiteout/RefProduce.lean): The assembled direct create satisfies all four reference conditions
* [RefReach.lean](tests/Whiteout/RefReach.lean): Reachability for histories carrying the matching producer witness
* [RefRes.lean](tests/Whiteout/RefRes.lean): Constructing and opening the cut residual from the signed witness and outer randomness
* [RefResFixed.lean](tests/Whiteout/RefResFixed.lean): Changing residual randomness preserves both arguments of the quadratic form
* [RefResHash.lean](tests/Whiteout/RefResHash.lean): The outer residual image splits as the scheduled shift and an independent salt image
* [RefResHex.lean](tests/Whiteout/RefResHex.lean): Asymmetric radix-16 decomposition for the residual commitment
* [RefRounds.lean](tests/Whiteout/RefRounds.lean): Honest quartic and cubic messages under arbitrary challenges
* [RefSquare.lean](tests/Whiteout/RefSquare.lean): The thirty product evaluations and the affine contribution to the first message
* [RefTape.lean](tests/Whiteout/RefTape.lean): Reading clear prover polynomials back through masked wire slots
* [RefWitness.lean](tests/Whiteout/RefWitness.lean): Honesty at the sampled salts and a common reference for the correction
* [Registered.lean](tests/Whiteout/Registered.lean): From the registered lane checks to execution extraction
* [RegisteredColumns.lean](tests/Whiteout/RegisteredColumns.lean): Public and private columns of the registered circuits
* [RegisteredLayout.lean](tests/Whiteout/RegisteredLayout.lean): Output points and the layout of private lanes
* [Residual.lean](tests/Whiteout/Residual.lean): Construction of the residual relation
* [ResidualForms.lean](tests/Whiteout/ResidualForms.lean): Bilinear representation of the residual rows
* [ResidualLabels.lean](tests/Whiteout/ResidualLabels.lean): Cancellation probability for a fixed residual input
* [ResidualProof.lean](tests/Whiteout/ResidualProof.lean): Evaluation of the compiled residual relation
* [ResidualShape.lean](tests/Whiteout/ResidualShape.lean): Indices and sizes of the residual rows
* [Retry.lean](tests/Whiteout/Retry.lean): Failure accounting for bounded issuance attempts
* [Rounds.lean](tests/Whiteout/Rounds.lean): Degrees, sums and evaluations of the application rounds
* [RunPrivacy.lean](tests/Whiteout/RunPrivacy.lean): Simulation across successive protocol steps
* [SaltAudit.lean](tests/Whiteout/SaltAudit.lean): Reachable pad and quadratic correction audits
* [SaltBlind.lean](tests/Whiteout/SaltBlind.lean): The two blinding rows yield exactly the hidden pad element
* [SaltBytes.lean](tests/Whiteout/SaltBytes.lean): Low nibble first with two centered pad digits per byte
* [SaltCreate.lean](tests/Whiteout/SaltCreate.lean): Comparison with the simulator while retaining the original salt bytes
* [SaltDigits.lean](tests/Whiteout/SaltDigits.lean): The create witness before and after filling the final 89 columns
* [SaltImage.lean](tests/Whiteout/SaltImage.lean): Compatibility with the interface that keeps only the pad image
* [SaltKernel.lean](tests/Whiteout/SaltKernel.lean): A reference independent of the private draw at a fixed public history
* [SaltKey.lean](tests/Whiteout/SaltKey.lean): Visible and stride-zero coordinates of the joint pad image
* [SaltMatrix.lean](tests/Whiteout/SaltMatrix.lean): The pad update leaves all residual rows unchanged
* [SaltRadical.lean](tests/Whiteout/SaltRadical.lean): The blinding tail vanishes in both arguments of the compiled quadratic form
* [SaltReach.lean](tests/Whiteout/SaltReach.lean): Pad and correction identities on every real execution tape
* [SaltRow.lean](tests/Whiteout/SaltRow.lean): Native response rows as products in the degree 256 ring
* [SaltSchedule.lean](tests/Whiteout/SaltSchedule.lean): Preserving the pad message while the public history advances
* [SaltSize.lean](tests/Whiteout/SaltSize.lean): Squared length of the salted create witness
* [SaltUnit.lean](tests/Whiteout/SaltUnit.lean): Actual pad and quadratic identities for one assembled create witness
* [SaltVisible.lean](tests/Whiteout/SaltVisible.lean): The last twenty native output lanes encode the public pad image
* [Sampler.lean](tests/Whiteout/Sampler.lean): Gaussian moves and success over 64 stages
* [Scan.lean](tests/Whiteout/Scan.lean): Negacyclic adjoints for the shared setup matrix scan
* [SetupAux.lean](tests/Whiteout/SetupAux.lean): The sliced first-message commitment and the six compression maps
* [SetupChain.lean](tests/Whiteout/SetupChain.lean): The three physical oracle tables of an accepted masked prefix
* [SetupExecution.lean](tests/Whiteout/SetupExecution.lean): Registered verification with derived setup and three derived stages
* [SetupLayout.lean](tests/Whiteout/SetupLayout.lean): The three registered single-group Whiteout folds
* [SetupPacking.lean](tests/Whiteout/SetupPacking.lean): Packing and compression on the 128-coefficient opening ring
* [SetupPages.lean](tests/Whiteout/SetupPages.lean): The shared setup stream for Whiteout create
* [SetupProfile.lean](tests/Whiteout/SetupProfile.lean): A single loaded setup for stage weights and both linear maps
* [SetupRelation.lean](tests/Whiteout/SetupRelation.lean): Direct quotient-lift matrix weights for the three masked levels
* [SetupWeights.lean](tests/Whiteout/SetupWeights.lean): Stage weights from the masked prefix and public coefficient table
* [SetupZ.lean](tests/Whiteout/SetupZ.lean): The response matrix and blinding functional over the challenge ring
* [Sigma.lean](tests/Whiteout/Sigma.lean): Quadratic response equations and three-response extraction
* [Slots.lean](tests/Whiteout/Slots.lean): Packing and decoding the masked application slots
* [SparseRows.lean](tests/Whiteout/SparseRows.lean): Evaluation of sparse affine rows and products
* [StepAccess.lean](tests/Whiteout/StepAccess.lean): Agreement of the quadratic cross term after changing only blinding coordinates
* [StepAudit.lean](tests/Whiteout/StepAudit.lean): Transport and byte-level query theorem audits
* [StepBinding.lean](tests/Whiteout/StepBinding.lean): The concrete accepted address and the two Whiteout run interfaces
* [StepBytes.lean](tests/Whiteout/StepBytes.lean): The sigma oracle's commitment and nonce bytes
* [StepCap.lean](tests/Whiteout/StepCap.lean): Admissible create responses and packed challenge lifts
* [StepChart.lean](tests/Whiteout/StepChart.lean): A lift coordinate and a translated integer payload on each transport line
* [StepCheck.lean](tests/Whiteout/StepCheck.lean): Equality of the word-sized acceptance filter and the finite public cap
* [StepCuts.lean](tests/Whiteout/StepCuts.lean): Integer Q192 thresholds for a transport step
* [StepEnd.lean](tests/Whiteout/StepEnd.lean): A successful filtered response fixes the decoded query and native equation
* [StepEnvelope.lean](tests/Whiteout/StepEnvelope.lean): Uniform Gaussian mass bounds for moves and dummy corrections
* [StepFactor.lean](tests/Whiteout/StepFactor.lean): Disintegration of the product Gaussian on a single moving line
* [StepFrame.lean](tests/Whiteout/StepFrame.lean): Recovering the oracle address from the serialized packet
* [StepFused.lean](tests/Whiteout/StepFused.lean): Fused integer thresholds and the running response after a prefix of shifts
* [StepGram.lean](tests/Whiteout/StepGram.lean): The stored Gram row and the incremental numerator of the fused passes
* [StepIssue.lean](tests/Whiteout/StepIssue.lean): From a passing Rust work probe to the completion request and its replay state
* [StepKernel.lean](tests/Whiteout/StepKernel.lean): Pointwise comparison for the concrete integer loop on one shared oracle
* [StepLoad.lean](tests/Whiteout/StepLoad.lean): Registered setup, statement rows and compressed images at the selected address
* [StepLoop.lean](tests/Whiteout/StepLoop.lean): A constant-length shift loop with an accumulated survival bit
* [StepMass.lean](tests/Whiteout/StepMass.lean): Joint lift and payload density for the starting pair
* [StepMessage.lean](tests/Whiteout/StepMessage.lean): Reconstruction of all compressed first message words for an honest create
* [StepMove.lean](tests/Whiteout/StepMove.lean): Both integer shifts preserve the running mask at the pivot
* [StepNorm.lean](tests/Whiteout/StepNorm.lean): Word-sized response norms and the create acceptance test
* [StepPacket.lean](tests/Whiteout/StepPacket.lean): The decoded proof replays the selected address, setup, challenge and opening inputs
* [StepPlan.lean](tests/Whiteout/StepPlan.lean): The exact normalized plan for all sixty-four create rotations
* [StepRange.lean](tests/Whiteout/StepRange.lean): No extension of the peak calculation on reachable transport inputs
* [StepResponse.lean](tests/Whiteout/StepResponse.lean): Accepted transport reconstructs the native mask and challenge on the same tape
* [StepSalt.lean](tests/Whiteout/StepSalt.lean): Composition over the reachable salted histories of a create call
* [StepSearch.lean](tests/Whiteout/StepSearch.lean): The first passing byte probe and exhaustion on the same table
* [StepSpin.lean](tests/Whiteout/StepSpin.lean): Signed rotation windows in the native create layout
* [StepSupport.lean](tests/Whiteout/StepSupport.lean): Support of the initial pair and the transport tape
* [StepWords.lean](tests/Whiteout/StepWords.lean): Little-endian move and dummy draws in the order consumed by Rust
* [Transcript.lean](tests/Whiteout/Transcript.lean): Sampling and prefix agreement in the masked transcript
* [Transfer.lean](tests/Whiteout/Transfer.lean): Soundness of the application round transitions
* [Transport.lean](tests/Whiteout/Transport.lean): Exact density transport over a sequence of stages
* [Unbatch.lean](tests/Whiteout/Unbatch.lean): Separation of the fused completion equation
* [Verification.lean](tests/Whiteout/Verification.lean): Verification of registered packets and response evidence
