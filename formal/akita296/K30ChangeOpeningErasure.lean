import K30ChangeOpeningRaw
import K30ChangeCompact

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

variable {B : Type} {R : B → Type} {Stmt Brk Wit Weak Result Source : Type}
  (T : Tier B R Stmt Brk Wit Weak Msg Coord (Replay.CodeSlot E) Result Source)
  [∀ b, Zero (R b)] (s : Supply) (req : Requests) (raw : Written) (answers : Replies)
  (lastT : LastT) (lastE : LastE) (z : Response)

local notation "msg" => semantic req raw answers lastT lastE z

private theorem tierPage_before {m m' : Msg} (source : Source) (k : ℕ)
    (early : T.start ≤ 640) (same : ∀ j ≤ 640, visible m j = visible m' j) :
    tierPage raw answers T m source k = tierPage raw answers T m' source k := by
  unfold tierPage
  rw [same _ early]

theorem pages_before {m m' : Msg} (k : ℕ)
    (same : ∀ j ≤ 640, visible m j = visible m' j) :
    pages s raw m answers k = pages s raw m' answers k := by
  unfold pages
  split
  · exact tierPage_before (tier₀ s claims id) raw answers _ _ (by change 166 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₁ s claims id) raw answers _ _ (by change 252 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₂ s claims id) raw answers _ _ (by change 308 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₃ s claims id) raw answers _ _ (by change 380 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₄ s claims id) raw answers _ _ (by change 465 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₅ s claims id) raw answers _ _ (by change 546 ≤ 640; decide) same
  split
  · exact tierPage_before (tier₆ s claims id) raw answers _ _ (by change 640 ≤ 640; decide) same
  rfl

theorem semantic_pages_early {req' : Requests} {answers' : Replies} {lastT' : LastT}
    {lastE' : LastE} {z' : Response} {k : ℕ} (earlier : ∀ j, j < k → answers j = answers' j)
    (commits : ∀ g, (g = 2 → 109 < k) → (req g).commitment = (req' g).commitment)
    (requests : 165 < k → req = req') :
    pages s raw msg answers k =
      pages s raw (semantic req' raw answers' lastT' lastE' z') answers' k := by
  refine (semantic_pages_eq s req raw answers lastT lastE z earlier commits requests
    (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)).trans ?_
  apply pages_before
  intro j hj
  exact visible_semantic (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ => rfl)
    (by omega) (by omega) (by omega)

private theorem released_update {α : Type} {f g b : Fin 5 → α} {v : α}
    (h : Function.update f Compact.last v = g) (P : Prop) [Decidable P] :
    (if P then Function.update (if P then f else b) Compact.last v
     else if P then f else b) = (if P then g else b) := by
  split <;> simp_all

theorem updateT (t : LastT) :
    Function.update (terminalT raw lastT) Compact.last t = terminalT raw t := by
  funext i
  fin_cases i <;> rfl

theorem updateE (e : LastE) :
    Function.update (terminalE raw lastE) Compact.last e = terminalE raw e := by
  funext i
  fin_cases i <;> rfl

variable {d : Deployment} {M : Type} (st : Signals d) (body : M)

theorem write_semantic (k : ℕ) (t : LastT) (e : LastE) :
    Compact.write k e t (⟨st,visible msg k,body⟩ : Word d M) =
      ⟨st,visible (semantic req raw answers t e z) k,body⟩ := by
  simp only [Compact.write,visible,semantic]
  apply congrArg (fun b : Msg => (⟨st,b,body⟩ : Word d M))
  erw [Readers.Message.mk.injEq]
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,released_update (updateT raw lastT t) _,
    rfl,rfl,released_update (updateE raw lastE e) _,rfl⟩

theorem erase_semantic {k : ℕ} (hi : k < 735) (t : LastT) (e : LastE) (z' : Response) :
    Compact.erase k (⟨st,visible msg k,body⟩ : Word d M) =
      Compact.erase k (⟨st,visible (semantic req raw answers t e z') k,body⟩ : Word d M) := by
  refine (write_semantic req raw answers lastT lastE z st body k 0 0).trans
    (Eq.trans ?_ (write_semantic req raw answers t e z' st body k 0 0).symm)
  simp only [visible,semantic,ite_eq_right (Nat.not_le.mpr hi)]

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.pages_before
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_pages_early
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.updateT
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.updateE
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.write_semantic
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.erase_semantic
