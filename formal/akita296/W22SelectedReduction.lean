import W22SelectedReceipt

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P)
  (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes)

theorem extend_gap (v : Folded) (i : K30.Joint.Position (deploy R r v))
    (hit : K30.Joint.gap (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) i s z (b (some v))) :
    ∃ c k, residual R parse p pad P x c k (x c k) r s z b (some v) := by
  obtain ⟨c, k⟩ := i
  refine ⟨c, slot v c k, ?_⟩
  simp only [residual]
  erw [dite_eq_left (show (slot v c k).val < (v.val c).val from k.isLt)]
  exact hit

theorem at_choice (i : Tag)
    (ok : verifyAt R parse r s i ((arm R p pad r b i s z).run (oracle R r b i)) (oracle R r b i))
    (bad : ¬Receipt R parse p pad P x r s z b i) :
    skippedAt R parse r s i (arm R p pad r b i s z) (b i) ∨
    ((directAt R parse r s i (arm R p pad r b i s z) (b i)).isSome ∨
      (foldedAt R parse r s i (arm R p pad r b i s z) (b i)).isSome) ∨
    collisionAt R parse p pad P x r s z b i ∨ bindingAt R parse p pad P x r s z b i ∨
    targetAt R parse p pad P x r s z b i ∨
    ∃ c k, residual R parse p pad P x c k (x c k) r s z b i := by
  cases i with
  | none =>
    let a := arm R p pad r b none
    let f := W22.Public.format (R.direct r) (R.shape r) parse
    rcases W22.Public.reduce (R.direct r) (R.shape r) R.tx parse a s z (b none)
      ⟨ok, bad⟩ with miss | hash
    · rcases f.reduce (W22.Public.compiled (R.direct r) a) s z (b none) miss with skip | hit
      · exact .inl skip
      · exact .inr (.inl (.inl hit))
    · exact .inr (.inr (.inl hash))
  | some v =>
    let d := deploy R r v
    let a := arm R p pad r b (some v)
    let y := plan R p P r b v x
    have split := K30.Joint.reduce d parse a y s z (b (some v)) ⟨ok, bad⟩
    erw [K30.Joint.digest_eq d parse a y, K30.Joint.binding_eq d parse a y] at split
    rcases split with miss | hash | kernel | root | ⟨j, gap⟩
    · rcases K30.Joint.classify d parse s (a s z) (b (some v)) miss with skip | hit
      · exact .inl skip
      · exact .inr (.inl (.inr ((K30.Joint.solve_iff d parse s (a s z) (b (some v))).mpr hit)))
    · exact .inr (.inr (.inl hash))
    · exact .inr (.inr (.inr (.inl kernel)))
    · exact .inr (.inr (.inr (.inr (.inl root))))
    · exact .inr (.inr (.inr (.inr (.inr (extend_gap R parse p pad P x r s z b v j gap)))))

theorem reduce (bad : failure R parse p pad P x r s z b) :
    skipped R parse p pad r s z b ∨ (directHit R parse p pad r s z b ∨ foldedHit R parse p pad r s z b) ∨
    collision R parse p pad P x r s z b ∨ binding R parse p pad P x r s z b ∨
    target R parse p pad P x r s z b ∨ gaps R parse p pad P x r s z b := by
  have split := at_choice R parse p pad P x r s z b (chosen R p r s z b)
    ((verify_selected R parse p pad r s z b).mp bad.1) bad.2
  refine Or.imp id (Or.imp id (Or.imp id (Or.imp id (Or.imp id ?_)))) split
  rintro ⟨c, k, h⟩
  exact ⟨(c, k), h⟩

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.extend_gap
#audit_axioms ProtogaLattice.Akita.Automatic.at_choice
#audit_axioms ProtogaLattice.Akita.Automatic.reduce
