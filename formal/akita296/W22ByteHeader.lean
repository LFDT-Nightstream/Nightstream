import W22ByteProof

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Fresh24.Factored.Small.Ideal.Pages (request)

theorem head_eq (s : W22.Supply) (v : Result) {k : ℕ} (hi : k < 71) :
    headSlot v.reading.packet v.reading.fields k = slot s v k := by
  have low : ¬71 ≤ k := Nat.not_le.mpr hi
  simp only [headSlot, slot, dite_eq_left hi, ite_eq_right low]
  exact congrArg (fun data : W22.Data K =>
    W22.Public.Slot.mk (rootCommit v.reading.packet) 0 0 data
      (earlyBody v.reading.packet v.reading.fields ⟨k, hi⟩))
    (Short.pages_before emptyStage (source s v) hi)

theorem header_eq (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (v : Result)
    (i : Fin 71) (u : PrefixLaw.Y) (same : ∀ j, j < i → v.reading.fields j = u j) :
    header d a v.reading.packet i u =
      Short.masked (request 507 (pages d a s v) i.val) v.e v.t := by
  unfold header
  apply Short.masked_congr _ _ _ (by omega) _ (by intro; omega) (by intro; omega)
  intro j hj
  have hi : j < 71 := by omega
  have h : headSlot v.reading.packet u j = headSlot v.reading.packet v.reading.fields j := by
    simp only [headSlot, earlyBody, dite_eq_left hi]
    rw [PrefixLaw.causal _ _ v.reading.fields u ⟨j, hi⟩
      (fun l h => same l (lt_of_lt_of_le h hj))]
  rw [page d a s v (by omega), h, head_eq s v hi]

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.head_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.header_eq
