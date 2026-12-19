import K30ChangeReadTier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Extract (settle advance sample)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (s : Supply) (x : Written) (m : Msg) (answers : Replies)

def pages (k : ℕ) : Page :=
  if k ≤ 251 then tierPage x answers (tier₀ s claims id) m (fun _ => 0) k else
  if k ≤ 308 then tierPage x answers (tier₁ s claims id) m (fun _ => 0) k else
  if k ≤ 380 then tierPage x answers (tier₂ s claims id) m (fun _ => 0) k else
  if k ≤ 465 then tierPage x answers (tier₃ s claims id) m (fun _ => 0) k else
  if k ≤ 546 then tierPage x answers (tier₄ s claims id) m (fun _ => 0) k else
  if k ≤ 640 then tierPage x answers (tier₅ s claims id) m (fun _ => 0) k else
  if k ≤ 734 then tierPage x answers (tier₆ s claims id) m (fun _ => 0) k else
  (x.atStage k).pack 0

theorem pages_eq {m' : Msg} {answers' : Replies} (k : ℕ)
    (same : ∀ j < k, answers j = answers' j)
    (released : ∀ j < k, visible m j = visible m' j) :
    pages s x m answers k = pages s x m' answers' k := by
  unfold pages
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  split
  · exact tierPage_eq x answers _ m _ k same released
  rfl

theorem pages_nonce (k : ℕ) :
    reader.nonce (pages s x m answers k) = (x.atStage k).response.val := by
  unfold pages
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  split
  · exact tierPage_nonce ..
  rfl

theorem prefix_blank {k : ℕ} (early : k < 165) :
    pages s x m answers k = pack blank 0 ∧ x.nonce k = 0 := by
  rw [pages, ite_eq_left (show k ≤ 251 by omega), tierPage,
    ite_eq_right (show ¬(tier₀ s claims id).start < k by change ¬166 < k; omega)]
  unfold Written.nonce Written.atStage
  rw [ite_eq_right (Nat.not_le_of_lt early)]
  exact ⟨rfl, rfl⟩

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.pages_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.pages_nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.prefix_blank
