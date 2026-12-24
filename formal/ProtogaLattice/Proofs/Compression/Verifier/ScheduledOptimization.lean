import ProtogaLattice.Proofs.Compression.Transcript.ScheduledProver
import ProtogaLattice.Proofs.Compression.Argument.LaneReuseFourPoint
import ProtogaLattice.Proofs.Compression.Verifier.CachedAggregate
import ProtogaLattice.Proofs.Folding.Pair

/-! # Replacing all three sum-checks of a scheduled kind-15 file -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
local notation "q" => ProtogaLattice.Params.v1Modulus

variable {e k : ℕ} (x : Inputs e k) (wr wf : Fin k → Fin (2^19) → RqC q 64)

local notation "P" => x.setup.argParams x.steps
local notation "p" => x.prover wr wf
local notation "B" => batch x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf

theorem bound_small (i : Fin (claimCount x.steps)) :
    2 * runBound (v1Runs x.size pinnedSeed x.blocks x.spans) x.steps (claimAt x.steps i).1 < q := by
  let j := (claimAt x.steps i).1
  have hj : x.steps j ≤ 64 := (x.legal j).2.1
  change 2 * ((x.steps j - 1) * 128 * (2 - 1)) < 18446744073709551557
  omega

noncomputable def splitMain (ok : x.Honest wr wf) (c : Fin (claimCount x.steps)) (bits split : ℕ)
    (f : Fin k → FreshDraws)
    (w : Weights (claimCount x.steps) (tableSpan (List.ofFn x.steps)))
    (tab : (claimAt x.steps c).2 = true) :
    SumcheckProverC.Replacement ((p).main f w) :=
  let z := B f
  let τ := lookupPoint P rfl w
  let ch := mainPoint P rfl w
  let V := MainLane.inverses P z.W τ
  let r := MainRounds.online P z.statement z.W V τ ch c
    (MainLane.window (z.layout.witness c).vars bits) (MainLane.codes (z.bound c) z.W) split
  ⟨⟨#[],r⟩,by
    have packed := CompressedSchedule.packed x.size pinnedSeed x.blocks x.spans x.steps x.row x.selected
    have norm := (witnesses x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f ok.running ok.fresh).2
    have candidate := z.eligible τ c bits packed norm (fun i _ => x.bound_small i) tab
    intro i past
    have same := MainRounds.online_toSpec candidate z.statement z.W ch split i past (by decide)
    have ref := TableRounds.online (mainTables P z.statement z.W V τ ch) MainRounds.expression i past
    rw [MainRounds.polynomial_expression] at ref
    exact same.trans ref.symm⟩

/-- Use the original main prover when the selected claim has no lookup table. -/
noncomputable def optimize (ok : x.Honest wr wf) (c : Fin (claimCount x.steps)) (bits split : ℕ) :
    (p).Change where
  perRun := LaneReuse.change x.size pinnedSeed x.blocks x.spans x.runs wf
    (LaneReuse.fourPoint x.size pinnedSeed x.blocks x.spans)
  main f w := if h : (claimAt x.steps c).2 = true then x.splitMain wr wf ok c bits split f w h
    else (p).unchanged.main f w
  key _ w rho := (TExpr.Line.standard TableRounds.product).withPair.replace
    (TableRounds.columns 25 (keyTables (mainPoint P rfl w) (List.ofFn rho)))

theorem optimized_file (ok : x.Honest wr wf) (regular : x.Regular wr wf)
    (c : Fin (claimCount x.steps)) (bits split : ℕ) :
    let data := x.bytes ((p).replace (x.optimize wr wf ok c bits split))
    data = x.bytes p ∧ CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf) :=
  ⟨x.bytes_eq wr wf _, x.read_passing wr wf _ ok regular⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
