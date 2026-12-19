import W24OpeningWitness
import W24Recovery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec
open W24Link (Coord)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Algebra Zq (Fq2 Memory.fieldModulus 2) :=
  inferInstanceAs (Algebra (ZMod Memory.fieldModulus) (Fq2 Memory.fieldModulus 2))
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id A : Type} [SystemRows A] (registry : Id → A) (s : W24.SetupVector)

def format (Id : Type) : W24.Opening.Format (Message Id) :=
  ⟨Page.read, opening, commitment, value, point⟩

section

variable (x : W24.Experiment (Message Id) Coord 568 s)
  {opens : Transcript Id → Option root.Weak → Prop}

theorem reaches_opening (h : Early.CarriesOpening x.create.row.checkpoint opens) :
    let c := x.create.row.checkpoint
    75 ≤ c.frontier c.protocol.stages 0 := by
  intro c
  have shape := h.prefixKind
  have next : 75 ≤ c.frontier 567 1 :=
    c.plain_le_frontier 74 567 1 (by decide) fun i lo hi => by
      exact (shape i hi).trans (ite_eq_right (by omega))
  have first : c.kind 0 = .checkpoint 74 := (shape 0 (by decide)).trans (ite_eq_left rfl)
  have count : c.protocol.stages = 568 :=
    congrArg Protocol.stages x.create.row.checked.protocol
  rw [count, Structure.frontier, first]
  exact next

theorem delivered {n : ℕ} (h : Early.CarriesOpening x.create.row.checkpoint
      (OpensAt 75 commitment value point (W24.rootKey s) (fun _ => 31)))
    (prover : Producer Id) (coins : Coins Id n) (y : x.Inner)
    (out : x.output prover coins = some (.inl y)) :
    OpensAt 75 commitment value point (W24.rootKey s) (fun _ => 31)
      ((transcript 568 x.accept).final prover coins.1) (x.create.row.checkpoint.witness y) := by
  let c := x.create.row.checkpoint
  have lawful := x.create.row.checked.lawful rfl
  obtain ⟨_, certified⟩ := node_sound c prover lawful n c.protocol.stages 0 (Nat.zero_add _)
    coins.1 (x.tapeEquiv n coins.2) (.inl y) out
  have opened := h.claim y certified.1
  have found := certified.2 75 (reaches_opening s x h)
  have protocol : c.protocol = transcript 568 x.accept := x.create.row.checked.protocol
  change c.protocol.cut 75 (c.point y) = some (c.protocol.input prover coins.1 75) at found
  rw [protocol] at found
  let v := transcript 568 x.accept
  have cut := v.cut_input prover coins.1 (level := 75) (deep := 568) (by decide) (le_refl 568)
  have same : (c.point y).take 75 = (v.final prover coins.1).take 75 :=
    (transcript_cut found).2.symm.trans (transcript_cut cut).2
  have wire : (c.point y).wire 75 = (v.final prover coins.1).wire 75 :=
    (Prefix.wire_take le_rfl _).symm.trans ((congrArg (fun p : Transcript Id => p.wire 75) same).trans
      (Prefix.wire_take le_rfl _))
  unfold OpensAt at opened ⊢
  rw [same, wire] at opened
  exact opened

end

variable (prover : Producer Id) {budget : ℕ} (coins : Coins Id budget)

theorem recovered_claim (y : (experiment registry s).Inner)
    (out : (experiment registry s).output prover coins = some (.inl y)) :
    (format Id).opens s (original registry s prover coins.1)
      ((experiment registry s).create.row.checkpoint.witness y) := by
  exact delivered s (experiment registry s) (retained registry s) prover coins y out

/-- Akita (207). The same extractor output used by the application opens the
prover's original point and value. No second application of the MSIS bound. -/
theorem recovered_evaluation {w : root.Weak}
    (got : recover registry s prover coins = some w) :
    W24.Opening.Valid (format Id) s (prover.run coins.1 75) w := by
  unfold recover rootOpening at got
  cases result : (experiment registry s).output prover coins with
  | none => rw [result] at got; cases got
  | some out =>
    rw [result] at got
    rcases out with y | z
    · have opened := recovered_claim registry s prover coins y result
      change (experiment registry s).create.row.checkpoint.witness y = some w at got
      rw [got] at opened
      unfold W24.Opening.Format.opens OpensAt at opened
      have same : (original registry s prover coins.1).wire 75 = prover.run coins.1 75 :=
        finalWire (Accepted registry s) (prover.run coins.1) coins.1 75 (by decide)
      simp only [Prefix.wire_take le_rfl, same] at opened
      obtain ⟨⟨v, eq, decommit⟩, eval⟩ := opened
      cases eq
      exact ⟨decommit 0, congrFun eval 0⟩
    · cases got

end
end ProtogaLattice.Akita.Fresh24.Starstream

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.reaches_opening
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.recovered_claim
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.recovered_evaluation
