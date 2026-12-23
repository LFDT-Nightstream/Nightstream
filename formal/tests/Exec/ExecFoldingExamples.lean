import ProtogaLattice.Proofs.Folding.Pair
import ProtogaLattice.Proofs.Folding.Lane.FourPoint
import ProtogaLattice.Proofs.Folding.Merged.Sumcheck
import ProtogaLattice.Proofs.Folding.Range.Sumcheck
import tests.Meta.AxiomAudit

/-! # Pair fold and four-point substitution at folding sum-check callers -/

namespace ProtogaLattice.Tests.ExecFoldingExamples

open Exec Relations Protocols

/-- For the four-matrix gate, interpolation and the one-multiplication fold preserve
the full lane step. -/
def GateExecution : Prop :=
  ∀ {q r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (pp : List UInt8),
    ∀ (xof : LaneHash q r N κ ℓ₀ ℓ₁ 4 ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4)
      (bits : Fin 6 ↪ (Fin ℓ₂ → Bool)) (hq : 4 ≤ q) (ht : cs.terms = LaneRounds.gateTerms q),
      let S := LaneRounds.ofLine (κ := κ) (t := t) cs b lay idx bits
        (fun γ => (LaneRounds.fourPoint (r := r) hq b cs ht γ).withPair)
      LaneRounds.step xof cs b lay idx bits A pp S = laneHonestStep xof cs b lay idx bits A pp

theorem gateExecution : GateExecution := by
  intro q r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t _ _ _ b lay idx A pp xof cs bits hq ht
  exact LaneRounds.step_eq xof cs b lay idx bits A pp _

section Examples

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "Ring2" => RqC Q 2
local instance : Fact (NonSquare Q 2) := ⟨nonSquare_v1⟩

private def gates : FqCCS Q 4 4 4 :=
  { mats := ![[⟨0, 1, 1⟩], [⟨0, 1, 1⟩], [⟨0, 1, 1⟩, ⟨2, 2, 1⟩], [⟨2, 2, 1⟩]]
    terms := LaneRounds.gateTerms Q }

private def xof : LaneHash Q 2 2 1 1 1 4 3 1 :=
  ⟨ℕ, 0, fun n _ => n + 1, fun n k => List.replicate k n.toUInt8, fun _ => []⟩

private def bits : Fin 6 ↪ (Fin 3 → Bool) := binBits (by decide)
private def idx := binEquiv 1
private def layout := bitLayoutC 1 1
private def key : Matrix (Fin 1) (Fin 2) Ring2 := fun _ j => RqC.ofFn fun k => Fin.ofNat _ (3 + j.val + k.val)
private def witness := layout.encodeLaneC (fun _ => (1 : Fin Q))

private def sameStep (cs : FqCCS Q 4 4 4) : Bool :=
  let S := LaneRounds.ofLine (κ := 1) (t := 1) cs 2 layout idx bits
    (fun γ => (LaneRounds.select (q := Q) (ℓ₀ := 1) (ℓ₁ := 1) (ℓz := 2) (r := 2) 2 cs γ).withPair)
  let alt := LaneRounds.step xof cs 2 layout idx bits key [] S laneInitState 0 witness
  let ref := laneHonestStep xof cs 2 layout idx bits key [] laneInitState 0 witness
  alt.2.1 == ref.2.1 && !alt.2.1.isEmpty && alt.2.2.index == 1 &&
    List.ofFn alt.2.2.w == List.ofFn ref.2.2.w &&
    (laneFsVerify (ℓz := 2) xof cs 2 1 idx bits alt.1 alt.2.1).isSome

#guard sameStep gates
#guard sameStep {gates with terms := [(1, [0]), (-1, [0])]}

private def path : Fin 2 → E := ![⟨3, 4⟩, ⟨5, 6⟩]

private def rangeCheck : Bool :=
  let S := NCRqProverC.ofLine 2 idx idx witness
    (fun γ : E => (TExpr.Line.standard (ncTExpr 2 γ 1)).withPair)
  let P := (ncRqHonestC (r := 2) 2 idx idx witness).replace S
  P.accepts 2 idx (path, 7, path)

#guard rangeCheck

private def mergedCheck : Bool :=
  let cs : FqCCS Q 2 2 4 :=
    { mats := fun _ => [], terms := LaneRounds.gateTerms Q }
  let inst : PointAccInst Ring2 E 1 1 10 1 := ⟨0, 0, 0, 0, 0, 0⟩
  let P := mergedHonestC (s := 4) (ℓ₁ := 1) 2 idx cs inst 0 witness
  let S : P.Rounds := MergedProverC.ofLine (s := 4) (ℓ₁ := 1) 2 idx cs inst 0 witness
    (fun γ => (TExpr.Line.standard (mergedTExpr (ℓ₁ := 1) 2 cs γ)).withPair)
  let alt := (P.replace S).sc path 0 7
  let ref := P.sc path 0 7
  List.ofFn (MergedProverC.messages (ℓ₀ := 1) (ℓ₁ := 1) 2 cs.degree alt path) ==
    List.ofFn (MergedProverC.messages (ℓ₀ := 1) (ℓ₁ := 1) 2 cs.degree ref path) &&
    MergedProverC.check 2 idx cs 0 inst (P.replace S) path 0 7 path

#guard mergedCheck

end Examples
end ProtogaLattice.Tests.ExecFoldingExamples

#audit_axioms ProtogaLattice.Tests.ExecFoldingExamples.gateExecution
#audit_axioms ProtogaLattice.Exec.TExpr.foldPair_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.recover_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.cubicGate_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.cubicGate_extend
#audit_axioms ProtogaLattice.Exec.LaneRounds.pairLine_eq private_in ProtogaLattice.Proofs.Folding.Lane.FourPoint
#audit_axioms ProtogaLattice.Exec.LaneRounds.tab_eq private_in ProtogaLattice.Proofs.Folding.Lane.FourPoint
#audit_axioms ProtogaLattice.Exec.LaneRounds.gate_eq private_in ProtogaLattice.Proofs.Folding.Lane.FourPoint
#audit_axioms ProtogaLattice.Exec.LaneRounds.select_standard
