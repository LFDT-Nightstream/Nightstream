import K30ChangeSelection
import K30Primitive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (r : Programs) {X Msg Tape Coin : Type} (parse : Reader Msg) (guard : Filter r X)
  (p : Producer r X Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (d : Draw Coin) (a : Seed) (s : Supply) (z : Tape) (t : Coins (r.deploy a) Msg)
local notation "D" => r.deploy a
local notation "q" => p a s z
local notation "out" => original D q t

noncomputable def reachedHash (c : Fin 4) :=
  Walk.hashReport ((D).app c) (D).seed (result r parse p P x d a s z t c)

noncomputable def reachedKernel (c : Fin 4) :=
  Walk.kernelReport ((D).app c) (D).seed (result r parse p P x d a s z t c)

noncomputable def hashReport := (List.finRange 4).findSome? (reachedHash r parse p P x d a s z t)

noncomputable def kernelReport := (List.finRange 4).findSome? (reachedKernel r parse p P x d a s z t)

def collision : Trial r Msg Tape := fun b y v o =>
  ∃ h, hashReport r parse p P x d b y v o = some h ∧ h.AtDomainWidth ∧ h.Wins

def binding : Trial r Msg Tape := fun b y v o =>
  ∃ h, kernelReport r parse p P x d b y v o = some h ∧
    Primitive.Winning (r.deploy b).seed (fun j => RqC.toRq (h j))

theorem hashValid {h : AdaptiveFoldGame.SpongePair}
    (hit : hashReport r parse p P x d a s z t = some h) :
    h.AtDomainWidth ∧ h.Wins := by
  obtain ⟨c, _, found⟩ := List.exists_of_findSome?_eq_some hit
  exact ((Walk.hash_source ((D).app c) (D).seed _ _).mp found).2

theorem kernelValid {h : Walk.Kernel}
    (hit : kernelReport r parse p P x d a s z t = some h) :
    Primitive.Winning (D).seed (fun j => RqC.toRq (h j)) := by
  obtain ⟨c, _, found⟩ := List.exists_of_findSome?_eq_some hit
  exact ((Walk.kernel_source ((D).app c) (D).seed _ _).mp found).2

theorem report (c : Fin 4) {h : Walk.Report}
    (hit : Walk.report ((D).app c) (D).seed (result r parse p P x d a s z t c) = some h) :
    collision r parse p P x d a s z t ∨ binding r parse p P x d a s z t := by
  cases h with
  | hash b =>
    have someHash : (hashReport r parse p P x d a s z t).isSome :=
      List.findSome?_isSome_iff.mpr ⟨c, List.mem_finRange c,
        Option.isSome_iff_exists.mpr ⟨b, (Walk.hashReport_iff _ _ _ _).mpr hit⟩⟩
    obtain ⟨h, ok⟩ := Option.isSome_iff_exists.mp someHash
    exact .inl ⟨h, ok, hashValid r parse p P x d a s z t ok⟩
  | kernel b =>
    have someKernel : (kernelReport r parse p P x d a s z t).isSome :=
      List.findSome?_isSome_iff.mpr ⟨c, List.mem_finRange c,
        Option.isSome_iff_exists.mpr ⟨b, (Walk.kernelReport_iff _ _ _ _).mpr hit⟩⟩
    obtain ⟨h, ok⟩ := Option.isSome_iff_exists.mp someKernel
    exact .inr ⟨h, ok, kernelValid r parse p P x d a s z t ok⟩

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.hashReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.kernelReport
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.collision
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.binding
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.hashValid
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.kernelValid
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.report
