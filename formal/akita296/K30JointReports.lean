import K30JointCut
import K30IVCReports

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Stage

open Exec Exec.IVC.AdaptiveFoldGame Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open K30.IVC.Report
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg)
  (p : Family d Msg Tape) (plan : Plan d Msg Tape)
  (s : Supply) (z : Tape) (t : Coins d Msg)

abbrev Collision := Σ c, Walk.Collision (d.run c)

def Wins (x : Collision d) := x.2.Wins

local instance : DecidablePred (Wins d) := by
  rintro ⟨c, pair | report⟩
  · change Decidable (pair.AtDomainWidth ∧ pair.Wins)
    unfold SpongePair.AtDomainWidth SpongePair.Wins
    infer_instance
  · change Decidable report.Valid
    unfold JointHistory.RunSpec.Report.Valid
    infer_instance

noncomputable def hashOutput (c : Fin 3) : Option (Collision d) :=
  (Walk.collision (d.run c) d.seed ((original d (p s z) t).state.output c)
    (outcome d parse p plan s z t c)).map (Sigma.mk c)

noncomputable def hashReport : Option (Collision d) :=
  firstValid (hashOutput d parse p plan s z t) (Wins d)

def collision : Event d Msg Tape := fun s z t => (hashReport d parse p plan s z t).isSome

theorem collision_iff : collision d parse p plan s z t ↔
    ∃ c pair, Walk.collision (d.run c) d.seed ((original d (p s z) t).state.output c)
      (outcome d parse p plan s z t c) = some pair ∧ pair.Wins := by
  rw [collision, hashReport, firstValid_iff]
  apply exists_congr
  intro c
  simp only [hashOutput, Option.map_eq_some_iff]
  constructor
  · rintro ⟨_, ⟨pair, eq, rfl⟩, win⟩
    exact ⟨pair, eq, win⟩
  · rintro ⟨pair, eq, win⟩
    exact ⟨_, ⟨pair, eq, rfl⟩, win⟩

theorem collision_valid {x : Collision d} (found : hashReport d parse p plan s z t = some x) :
    x.2.Wins :=
  firstValid_spec _ (Wins d) found

theorem collision_source {x : Collision d} (found : hashReport d parse p plan s z t = some x) :
    Walk.collision (d.run x.1) d.seed ((original d (p s z) t).state.output x.1)
      (outcome d parse p plan s z t x.1) = some x.2 := by
  unfold hashReport firstValid at found
  obtain ⟨c, _, eq⟩ := List.mem_filterMap.mp (List.mem_of_find?_eq_some found)
  obtain ⟨pair, hit, rfl⟩ := Option.map_eq_some_iff.mp eq
  exact hit

noncomputable def kernelOutput (c : Fin 3) : Option (Fin 3 × Unmix.Vector) :=
  match outcome d parse p plan s z t c with
  | .inr (.broken b) => some (c, fun j => RqC.toRq (b j))
  | _ => none

def ValidKernel (x : Fin 3 × Unmix.Vector) := Raw.Kernel (App d x.1) d.seed x.2

local instance : DecidablePred (ValidKernel d) := by
  intro x
  unfold ValidKernel Raw.Kernel Relations.IsMSISSolution
  infer_instance

noncomputable def kernelReport : Option (Fin 3 × Unmix.Vector) :=
  firstValid (kernelOutput d parse p plan s z t) (ValidKernel d)

def kernel : Event d Msg Tape := fun s z t => (kernelReport d parse p plan s z t).isSome

theorem kernel_iff : kernel d parse p plan s z t ↔
    ∃ c b, outcome d parse p plan s z t c = .inr (.broken b) ∧
      ((App d c).relation d.seed).breaks b := by
  rw [kernel, kernelReport, firstValid_iff]
  apply exists_congr
  intro c
  unfold kernelOutput
  rcases outcome d parse p plan s z t c with f | (_ | _ | b) <;> simp
  rfl

theorem kernel_valid {c : Fin 3} {v : Unmix.Vector}
    (found : kernelReport d parse p plan s z t = some (c, v)) :
    Raw.Kernel (App d c) d.seed v :=
  firstValid_spec (x := (c, v)) (kernelOutput d parse p plan s z t) (ValidKernel d) found

theorem kernel_source {c : Fin 3} {v : Unmix.Vector}
    (found : kernelReport d parse p plan s z t = some (c, v)) :
    ∃ b, outcome d parse p plan s z t c = .inr (.broken b) ∧ v = fun j => RqC.toRq (b j) := by
  unfold kernelReport firstValid at found
  obtain ⟨i, _, eq⟩ := List.mem_filterMap.mp (List.mem_of_find?_eq_some found)
  unfold kernelOutput at eq
  split at eq
  · next b hit =>
    cases Option.some.inj eq
    exact ⟨b, hit, rfl⟩
  · contradiction

theorem classify (accepted : Accepted d parse s (p s z) t)
    (success : Success d parse s (p s z) t) :
    (∀ c, Walk.Recovered (d.run c) d.seed (d.prior c)
      ((original d (p s z) t).state.output c) (outcome d parse p plan s z t c)) ∨
    collision d parse p plan s z t ∨ kernel d parse p plan s z t ∨
    root d parse p plan s z t ∨ ∃ c k, queryGap d parse p plan c k (plan c k) s z t := by
  apply or_iff_not_imp_left.mpr
  intro bad
  obtain ⟨c, failed⟩ := not_forall.mp bad
  have rel := success.2 c
  have linked := accepted.1.1 c
  rcases Walk.classify (d.run c) d.seed (d.prior c) ((original d (p s z) t).state.names c)
      ((original d (p s z) t).state.output c) (W d parse s (p s z) t c)
      (w d parse s (p s z) t c) (solver d p plan s z t c)
      rfl linked.2.1 linked.2.2 rel.1 rel.2.1 rel.2.2 with done | hit | broke | ⟨_, eq, _⟩
  · exact (failed done).elim
  · exact .inl ((collision_iff d parse p plan s z t).mpr ⟨c, hit⟩)
  · exact .inr (.inl ((kernel_iff d parse p plan s z t).mpr ⟨c, broke⟩))
  · exact .inr (.inr ((stopped d parse p plan s z t c rel eq).imp_right fun gap => ⟨c, gap⟩))

end
end ProtogaLattice.Akita.K30.Joint.Stage

#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Wins
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.hashOutput
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.hashReport
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.collision
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.collision_iff
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.collision_valid
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.collision_source
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernelOutput
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.ValidKernel
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernelReport
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernel
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernel_iff
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernel_valid
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.kernel_source
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.classify
