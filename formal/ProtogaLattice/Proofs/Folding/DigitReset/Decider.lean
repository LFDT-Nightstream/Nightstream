import ProtogaLattice.Proofs.Folding.DigitReset.Rebase

/-! # The executable lane decision before and after a checked refresh -/

set_option maxRecDepth 6500
set_option maxHeartbeats 320000

namespace ProtogaLattice.Exec.DigitReset
open ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Protocols
  ProtogaLattice.Relations ProtogaLattice.Exec ProtogaLattice.Protocols.DigitReset
noncomputable section

abbrev Word := RqC v1Modulus 64
variable {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]
  (L : LaneLayoutC ℓz (2 ^ ℓ₁) 64)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
  (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word)
  (a : LaneAccC Word (Fq2 v1Modulus r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)

def nextAcc (d : Fin 10 → Vec (2 ^ ℓ₁)) (c : Coins) :
    LaneAccC Word (Fq2 v1Modulus r) κ ℓ₀ ℓ₁ s ℓ₂ t 64 :=
  let z := reset Fq2.basis (binEquiv ℓ₁) (L.span.toLayout v1Modulus) (A.map RqC.toRq)
    (cs.toSpec.priv cs.pubSet) (toLaneAcc idx bits a) d c
  { a with cm := fun i => RqC.ofRq (z.cm i), e := RqC.ofRq z.e,
           u := RqC.ofRq z.u, Y := fun j => RqC.ofRq (z.Y j) }

theorem checked_reset (w : Fin (2 ^ ℓ₁) → Word) (d : Fin 10 → Vec (2 ^ ℓ₁)) (c : Coins)
    (before : laneDecide L idx bits cs A 29524 a w = true)
    (hd : Split (fun j => RqC.toRq (w j)) d) (hc : Short c) :
    laneDecide L idx bits cs A 1280 (nextAcc L idx bits cs A a d c)
      (fun j => RqC.ofRq (mix c d j)) = true := by
  have prior := (laneDecide_iff L idx bits cs A 29524 a w).mp before
  have h := preserves_lane (E := Fq2 v1Modulus r) (ℓ₀ := ℓ₀)
    (w := fun j => RqC.toRq (w j)) (d := d) (c := c) Fq2.basis (binEquiv ℓ₁) (L.span.toLayout v1Modulus)
    (A.map RqC.toRq) (cs.toSpec.priv cs.pubSet) (toLaneAcc idx bits a)
    prior hd hc
  rw [laneDecide_iff]
  simpa only [nextAcc, toLaneAcc, RqC.toRq_ofRq, reset] using h

theorem checkable (w : Fin (2 ^ ℓ₁) → Word) (c : Coins)
    (before : laneDecide L idx bits cs A 29524 a w = true) (hc : Short c) :
    ∃ d, Split (fun i => RqC.toRq (w i)) d ∧
      laneDecide L idx bits cs A 1280 (nextAcc L idx bits cs A a d c)
        (fun j => RqC.ofRq (mix c d j)) = true := by
  have valid := (laneDecide_iff L idx bits cs A 29524 a w).mp before
  obtain ⟨d, hd⟩ := splittable _ valid.2.1
  exact ⟨d, hd, checked_reset L idx bits cs A a w d c before hd hc⟩

end
end ProtogaLattice.Exec.DigitReset
