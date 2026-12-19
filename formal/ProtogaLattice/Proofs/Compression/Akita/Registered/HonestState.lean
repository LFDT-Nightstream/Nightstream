import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Implementation.IVC.Verifier.Final

/-! # Recovering the honest prover state before the final fold -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC Circuit

variable {q κ ℓ₀ ℓ₁ ℓz s ℓ₂ t d : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q d)]

theorem honest_run_state (X : LaneIVC q d (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hq : q ≤ 2^64) (h5 : 5 ≤ q) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q (2^ℓ₀)))
    (hC : ∀ x ∈ negaChallenges q (2^ℓ₀) 2, x ∈ Ch.C) (hLq : X.L < q)
    (lay : X.Layout) (hlay : X.FPrimeComplete lay) (z0 : Fin X.zw → Fin q)
    (ws : List (Fin X.ww → Fin q)) (valid : X.scheme.ValidRun z0 ws)
    (positive : 0 < ws.length) (limit : ws.length ≤ X.L) :
    ∃ r : RunProof X, r.steps = ws.length ∧ r.z0 = z0 ∧ r.zn = ws.foldl X.F z0 ∧ r.Pre ∧
      ∃ W w, laneDecide X.lay X.idx X.bits X.dk.cs X.key
        ((r.steps-1)*Ch.T*(X.b-1)) r.running W = true ∧ FreshOK X r.fresh w := by
  cases ws with
  | nil => contradiction
  | cons u us =>
    obtain ⟨head,tail⟩ := valid
    have first := LaneIVC.proveStep_zero_honest hb Ch lay hlay z0 u head
    obtain ⟨last,state⟩ := LaneIVC.proveSteps_honest hq h5 le_rfl hb Ch hC hLq lay hlay
      z0 us 1 _ first le_rfl (by simpa [Nat.add_comm] using limit) tail
    rw [show 1 + us.length = (u :: us).length by simp [Nat.add_comm]] at last
    let ps := X.proveSteps lay z0 1 (X.proveStep lay z0 0 (X.startState z0) u) us
    refine ⟨⟨(u :: us).length,z0,ps.zi,ps.run.acc,ps.fresh⟩,rfl,rfl,state,
      ⟨positive,limit,last.out,?_⟩,ps.run.w,ps.w,?_,last.fresh.symm,last.norm,last.sat⟩
    · change (u :: us).length = 1 → ps.run.acc = laneInitAcc
      intro one
      have empty : us = [] := List.length_eq_zero_iff.mp (by simpa using one)
      subst us
      rfl
    · rw [Nat.mul_assoc]
      exact last.acc

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
local notation "Xv" => (v1LaneIVC h8 seed B spans)

set_option maxRecDepth 4096 in
theorem v1_honest_run (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans)
    (z0 : Fin 4 → Fin Q) (ws : List (Fin (Xv).ww → Fin Q)) (valid : (Xv).scheme.ValidRun z0 ws)
    (positive : 0 < ws.length) (limit : ws.length ≤ 64) :
    ∃ r : RunProof (ℓ₀:=6) Xv, r.steps = ws.length ∧ r.z0 = z0 ∧ r.zn = ws.foldl (Xv).F z0 ∧ r.Pre ∧
      ∃ W w, laneDecide (Xv).lay (Xv).idx (Xv).bits (Xv).dk.cs (Xv).key
        ((r.steps-1)*128*(2-1)) r.running W = true ∧ FreshOK (ℓ₀:=6) Xv r.fresh w := by
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C]
    exact fun _ h => h
  have run := honest_run_state (ℓ₀:=6) Xv (by decide) (by decide) (le_refl 2)
    Params.nega64ChallengeSet hC (show 64 < Q by decide) (v1LaneLayout h8 seed B spans)
    (laneFprime_v1_encodes h8 seed B spans hB hS).2.2 z0 ws valid positive limit
  rw [Params.nega64ChallengeSet_T] at run
  exact run

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
