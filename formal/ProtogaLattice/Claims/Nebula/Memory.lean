import ProtogaLattice.Implementation.Nebula.Circuit.Framing
import ProtogaLattice.Implementation.Nebula.Circuit.SegmentField
import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Completeness
import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Round
import ProtogaLattice.Proofs.Nebula.Memory.Segmented.Soundness
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Completeness
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Round
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness

/-! # Soundness and completeness of memory checking -/

namespace ProtogaLattice.Claims.Nebula

open ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-- DR-037's whole-run check. For a valid plan, an accepted run realizes the statement's execution,
final timestamp and memory root, or two of its hash inputs collide, or its multisets are unbalanced
and pass the product test at the run's one challenge. -/
theorem wholeRun_sound {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : WholeRun.Statement σ Digest} {proposal : Digest × Digest}
    {run : List (WholeRun.Invocation σ)} {scan : WholeRun.Scan}
    (valid : ctx.plan.Valid) (accepted : WholeRun.Accepts ctx app stmt proposal run scan) :
    WholeRun.Attests ctx app stmt run ∨ WholeRun.RunCollision ctx (WholeRun.view proposal run scan) ∨
      WholeRun.BadChallenge ctx (WholeRun.view proposal run scan) :=
  WholeRun.soundness valid accepted

open ProtogaLattice.Exec.Memory Fin.CommRing in
/-- DR-037's whole-run check with the Poseidon2 chains. For a valid plan whose lanes and cells fit
the field, an accepted run realizes the statement's execution, final timestamp and memory root, or
two of its hash inputs form a Poseidon2 transcript collision, or its multisets are unbalanced and
pass the product test at the run's one challenge. -/
theorem wholeRun_poseidon2_sound {ctx : Context (Fin 3 → F) Exec.Memory.Digest}
    {app : Application ctx.plan.toGeometry σ} {stmt : WholeRun.Statement σ Exec.Memory.Digest}
    {proposal : Exec.Memory.Digest × Exec.Memory.Digest} {run : List (WholeRun.Invocation σ)}
    {scan : WholeRun.Scan} (concrete : ctx.hash = hash) (valid : ctx.plan.Valid)
    (fits : ctx.plan.FitsField fieldModulus)
    (accepted : WholeRun.Accepts ctx app stmt proposal run scan) :
    WholeRun.Attests ctx app stmt run ∨
      (∃ a ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
        ∃ b ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
          TranscriptCollision (blocks a) (blocks b)) ∨
      WholeRun.BadChallenge ctx (WholeRun.view proposal run scan) :=
  Exec.Memory.WholeRun.poseidon2_soundness concrete valid fits accepted

/-- DR-037's whole-run check. On a valid plan, a reference execution of between one and
`sMax · n` steps with the prescribed port width admits a proposal, a run with the same ports and a
scan that the check accepts, for any hash and challenge function. -/
theorem wholeRun_complete {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {steps : List (List (Option PortAccess))}
    (valid : ctx.plan.Valid) (width : ∀ ports ∈ steps, ports.length = ctx.plan.bOps)
    (range : 1 ≤ steps.length ∧ steps.length ≤ ctx.plan.sMax * ctx.plan.n)
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final) :
    ∃ (proposal : Digest × Digest) (run : List (WholeRun.Invocation σ)) (scan : WholeRun.Scan),
      WholeRun.Accepts ctx app (WholeRun.honestStatement ctx s₀ s final steps.length) proposal run
          scan ∧
        run.map WholeRun.Invocation.ports = steps :=
  WholeRun.completeness valid width range exec

open ProtogaLattice.Compression.Game in
/-- DR-037's whole-run memory round. For a valid plan whose tuple words are below the
characteristic `q` of `K`, a prover that asks for at most `Q` challenges names a run view and a
challenge at which the view closes with at most `sMax · n` steps while its multisets are unbalanced
with probability at most `Q · (runMaxTuples / |K|)^copies`. -/
theorem wholeRun_round {K : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K]
    {q copies : ℕ} [CharP K q] [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q)
    (s : Strategy (Option (WholeRun.View Digest × (Fin copies → K)))) (Q : ℕ) :
    prob s (restore (WholeRun.memoryRound ctx) Q [])
        (fun r => ¬ ∀ a, r = some a → ¬ WholeRun.RoundBad ctx a.1 a.2) ≤
      Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) :=
  WholeRun.memoryRound_sound ctx valid fits s Q

/-- DR-038's segmented check (Route A). For a valid plan, an accepted chain of segments realizes one
execution over every segment's steps from the plan images to the statement's final state, whose final
values have the statement's handoff root and whose steps split into the statement's count of segments
of `1 … sMax · n` steps, or one segment's own hash inputs collide, or one segment's multisets are
unbalanced and pass the product test at that segment's challenge. -/
theorem segmented_sound {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {stmt : Segmented.Statement σ Digest} {segments : List (Segmented.Segment σ Digest)}
    (valid : ctx.plan.Valid) (accepted : Segmented.Accepts ctx app stmt segments) :
    Segmented.Attests ctx app stmt segments ∨
      ∃ v ∈ Segmented.chainViews ctx segments, Segmented.Collision ctx v ∨ Segmented.BadChallenge ctx v :=
  Segmented.soundness valid accepted

open ProtogaLattice.Exec.Memory Fin.CommRing in
/-- DR-038's segmented check (Route A) with the Poseidon2 chains. For a valid plan whose lanes and
cells fit the field, an accepted chain realizes one execution from the plan images, or two of one
segment's own hash inputs form a Poseidon2 transcript collision, or one segment's multisets are
unbalanced and pass the product test at that segment's challenge. The chain's segments carry the
indices `0, 1, …` in order, and a chain of at most `q` segments absorbs pairwise different challenge
transcripts. -/
theorem segmented_poseidon2_sound {ctx : Context (Fin 3 → F) Exec.Memory.Digest}
    {app : Application ctx.plan.toGeometry σ} {stmt : Segmented.Statement σ Exec.Memory.Digest}
    {segments : List (Segmented.Segment σ Exec.Memory.Digest)} (concrete : ctx.hash = hash)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsField fieldModulus)
    (accepted : Segmented.Accepts ctx app stmt segments) :
    (Segmented.Attests ctx app stmt segments ∨
      ∃ v ∈ Segmented.chainViews ctx segments,
        (∃ a ∈ v.inputs ctx, ∃ b ∈ v.inputs ctx, TranscriptCollision (blocks a) (blocks b)) ∨
          Segmented.BadChallenge ctx v) ∧
      (Segmented.chainViews ctx segments).map Segmented.SegmentView.index =
        List.range stmt.segments ∧
      (stmt.segments ≤ fieldModulus →
        ((Segmented.chainViews ctx segments).map fun v =>
          etaInputBlocks
            (Protocols.Memory.Segmented.etaInput ctx v.index (v.root ctx) v.view.proposal)).Nodup) :=
  Exec.Memory.Segmented.poseidon2_framing concrete valid fits accepted

/-- DR-038's segmented check (Route A). On a valid plan, a reference execution split into segments of
between one and `sMax · n` steps with the prescribed port width admits segments with the same ports
that the check accepts, for any hash and challenge function, handing off the root of the final
values. -/
theorem segmented_complete {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {s₀ s : σ} {final : Machine} {parts : List (List (List (Option PortAccess)))}
    (valid : ctx.plan.Valid) (shaped : ∀ part ∈ parts, Segmented.PartShaped ctx.plan part)
    (nonempty : parts ≠ [])
    (exec : Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) parts.flatten s final) :
    ∃ segments : List (Segmented.Segment σ Digest),
      Segmented.Accepts ctx app
          ⟨parts.length, s₀, s,
            memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (Segmented.handoff final.memory)⟩
          segments ∧
        segments.map Segmented.Segment.ports = parts :=
  Segmented.completeness valid shaped nonempty exec

open ProtogaLattice.Compression.Game in
/-- DR-038's segmented memory round. A bad challenge of any segment of an accepted chain is a wrong
outcome of one round where the prover names the segment's index, opening root and run view. For a
valid plan whose tuple words are below the characteristic `q` of `K`, a prover that names at most
`Q` round views across all segments gets a wrong outcome with probability at most
`Q · (runMaxTuples / |K|)^copies`. -/
theorem segmented_round {K : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K]
    {q copies : ℕ} [CharP K q] [Nonempty Digest] (ctx : Context (Fin copies → K) Digest)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) :
    (∀ {app : Application ctx.plan.toGeometry σ} {stmt : Segmented.Statement σ Digest}
        {segments : List (Segmented.Segment σ Digest)}, Segmented.Accepts ctx app stmt segments →
        ∀ v ∈ Segmented.chainViews ctx segments, Segmented.BadChallenge ctx v →
          Segmented.SegmentRoundBad ctx (v.round ctx) (v.eta ctx)) ∧
      ∀ (s : Strategy (Option (Segmented.RoundView Digest × (Fin copies → K)))) (Q : ℕ),
        prob s (restore (Segmented.segmentRound ctx) Q [])
            (fun r => ¬ ∀ a, r = some a → ¬ Segmented.SegmentRoundBad ctx a.1 a.2) ≤
          Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies) :=
  Segmented.chain_round ctx valid fits

end ProtogaLattice.Claims.Nebula
