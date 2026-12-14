import W22FoldRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger.Fold

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

open K30.IVC.Report Exec.IVC.AdaptiveFoldGame

private theorem found {α : Type} (emit : Fin 3 → Option α) (valid : α → Prop)
    [DecidablePred valid] {c : Fin 3} {w : α} (output : emit c = some w) (wins : valid w) :
    ∃ x, firstValid emit valid = some x ∧ valid x := by
  obtain ⟨x, eq⟩ := Option.isSome_iff_exists.mp
    ((firstValid_iff emit valid).mpr ⟨c, w, output, wins⟩)
  exact ⟨x, eq, firstValid_spec emit valid eq⟩

variable (R : Registry) (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin) (x : Plan v P)
  (d : Draw v Coin) (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

abbrev Collision (R : Registry) := Σ c, K30.Joint.Walk.Collision (R.run c)

def Wins (h : Collision R) := h.2.Wins

local instance : DecidablePred (Wins R) := by
  rintro ⟨c, pair | report⟩
  · change Decidable (pair.AtDomainWidth ∧ pair.Wins)
    unfold SpongePair.AtDomainWidth SpongePair.Wins
    infer_instance
  · change Decidable report.Valid
    unfold JointHistory.RunSpec.Report.Valid
    infer_instance

def hashOutput (c : Fin 3) : Option (Collision R) :=
  (K30.Joint.Walk.collision (R.run c) (List.ofFn a)
    ((packet R v p pad a s z b).state.output c)
    (result R v parse p pad P x d a s z b c)).map (Sigma.mk c)

def hashReport : Option (Collision R) :=
  firstValid (hashOutput R v parse p pad P x d a s z b) (Wins R)

def collision : Event R bytes Tape :=
  fun t u y w => ∃ h, hashReport R v parse p pad P x d t u y w = some h ∧ h.2.Wins

theorem report_collision (c : Fin 3) (h : K30.Joint.Walk.Collision (R.run c))
    (emitted : K30.Joint.Walk.collision (R.run c) (List.ofFn a)
      ((packet R v p pad a s z b).state.output c) (result R v parse p pad P x d a s z b c) = some h)
    (valid : h.Wins) : collision R v parse p pad P x d a s z b := by
  exact found (hashOutput R v parse p pad P x d a s z b) (Wins R) (c := c) (w := ⟨c,h⟩)
    (by rw [hashOutput, emitted]; rfl) valid

local instance : DecidablePred (K30.Primitive.Winning (List.ofFn a)) := by
  intro y
  unfold K30.Primitive.Winning Relations.IsMSISSolution
  infer_instance

def kernelOutput (c : Fin 3) : Option K30.Unmix.Vector :=
  match result R v parse p pad P x d a s z b c with
  | .inr (.broken y) => some (fun j => RqC.toRq (y j))
  | _ => none

def kernelReport : Option K30.Unmix.Vector :=
  firstValid (kernelOutput R v parse p pad P x d a s z b) (K30.Primitive.Winning (List.ofFn a))

def binding : Event R bytes Tape :=
  fun t u y w => ∃ h, kernelReport R v parse p pad P x d t u y w = some h ∧
    K30.Primitive.Winning (List.ofFn t) h

theorem report_kernel (c : Fin 3) (h : (LaneTypes R c a).Break)
    (emitted : result R v parse p pad P x d a s z b c = .inr (.broken h))
    (valid : ((R.run c).app.relation (List.ofFn a)).breaks h) :
    binding R v parse p pad P x d a s z b := by
  exact found (kernelOutput R v parse p pad P x d a s z b) (K30.Primitive.Winning (List.ofFn a))
    (c := c) (w := fun j => RqC.toRq (h j)) (by rw [kernelOutput, emitted]) valid

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.hashReport
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.collision
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.report_collision
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.kernelReport
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.binding
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.report_kernel
