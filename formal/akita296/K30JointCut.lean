import K30JointStage
import K30JointPacket

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.K30.Joint.Stage

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg)
  (p : Family d Msg Tape) (plan : Plan d Msg Tape)

noncomputable def traverse (s : Supply) (z : Tape) (t : Coins d Msg) (full : Solver d) (c : Fin 3) :=
  Walk.run (d.run c) d.seed (d.prior c) ((original d (p s z) t).state.names c)
    (W d parse s (p s z) t c) (w d parse s (p s z) t c) (full c)

noncomputable def outcome (s : Supply) (z : Tape) (t : Coins d Msg) (c : Fin 3) :=
  traverse d parse p s z t (solver d p plan s z t) c

noncomputable def generate (c : Fin 3) (k : Fin (d.prior c)) (s : Supply) (z : Tape)
    (t : Coins d Msg) : Option (Raw.Input (App d c) d.seed) :=
  match traverse d parse p s z t (cut d k.val (solver d p plan s z t)) c with
  | .inl f => if f.folds = k.val then some (Raw.input (App d c) d.seed f) else none
  | .inr _ => none

theorem generate_congr (x y : Plan d Msg Tape) (c : Fin 3) (k : Fin (d.prior c))
    (deep : Deep x y c k) : generate d parse p x c k = generate d parse p y c k := by
  funext s z t
  have same : cut d k.val (solver d p x s z t) c = cut d k.val (solver d p y s z t) c := by
    funext f
    unfold cut
    split
    · next gt =>
      unfold solver
      split
      · next h => rw [deep ⟨f.folds, h⟩ gt]
      · rfl
    · rfl
  unfold generate traverse
  rw [same]

def queryGap (c : Fin 3) (k : Fin (d.prior c)) (tool : Tool d Msg Tape c) :
    Event d Msg Tape :=
  fun s z t => ∃ i, generate d parse p plan c k s z t = some i ∧
    Raw.Gap (App d c) d.seed i (tool s z (trace d (p s z) t) i) ∧
    ¬ (i.pre.running.cm = 0 ∧ (Raw.actual (App d c) d.seed i).c ≠ 0) ∧ i.pre.fresh.1 ≠ 0

theorem queryGap_iff_project (c : Fin 3) (k : Fin (d.prior c)) (tool : Tool d Msg Tape c)
    (s : Supply) (z : Tape) (t : Coins d Msg) :
    queryGap d parse p plan c k tool s z t ↔
      ∃ i, generate d parse p plan c k s z t = some i ∧
        Raw.Gap (App d c) d.seed i (project d c (tool s z (trace d (p s z) t)) i) := by
  simp only [queryGap, project, Raw.direct_gap_iff]

noncomputable def emit (c : Fin 3) (s : Supply) (z : Tape) (t : Coins d Msg) :
    Option (Raw.Prefix (App d c) d.seed × Raw.Pair) :=
  match outcome d parse p plan s z t c with
  | .inl f =>
    if h : f.folds < d.prior c then
      let i := Raw.input (App d c) d.seed f
      (project d c (plan c ⟨f.folds, h⟩ s z (trace d (p s z) t)) i).map fun r => (i.pre, r)
    else none
  | .inr _ => none

def root : Event d Msg Tape :=
  fun s z t => ∃ c pre r, emit d parse p plan c s z t = some (pre, r) ∧
    Raw.Root (App d c) d.seed pre r

theorem stopped (s : Supply) (z : Tape) (t : Coins d Msg) (c : Fin 3)
    (relations : Relations d parse s (p s z) t c)
    {f : Protocols.IVC.FoldClaim (d.lane c).types}
    (result : outcome d parse p plan s z t c = .inl f) :
    root d parse p plan s z t ∨ ∃ k, queryGap d parse p plan c k (plan c k) s z t := by
  obtain ⟨lt, _, accepted, miss⟩ :=
    Walk.failure (d.run c) d.seed (d.prior c) ((original d (p s z) t).state.names c)
      (W d parse s (p s z) t c) (w d parse s (p s z) t c)
      (solver d p plan s z t c) rfl relations.1 relations.2.1 relations.2.2 result
  let k : Fin (d.prior c) := ⟨f.folds, lt⟩
  let pull := project d c (plan c k s z (trace d (p s z) t))
  have at_f : solver d p plan s z t c f = Raw.solve (App d c) d.seed pull f :=
    dite_eq_left lt
  rw [at_f] at miss
  rcases Raw.classify (App d c) d.seed f pull accepted miss with gap | ⟨r, reply, hit⟩
  · refine .inr ⟨k, (queryGap_iff_project d parse p plan c k _ s z t).mpr
      ⟨Raw.input (App d c) d.seed f, ?_, gap⟩⟩
    have replay : traverse d parse p s z t (cut d k.val (solver d p plan s z t)) c =
        .inl f :=
      Walk.replay (d.run c) d.seed (d.prior c) ((original d (p s z) t).state.names c)
        (W d parse s (p s z) t c) (w d parse s (p s z) t c)
        (solver d p plan s z t c) rfl relations.1 relations.2.1 relations.2.2 result
        (cut d k.val (solver d p plan s z t) c) (fun _ gt => ite_eq_left gt)
        (ite_eq_right (Nat.lt_irrefl _))
    rw [generate, replay]
    exact ite_eq_left rfl
  · refine .inl ⟨c, _, r, ?_, hit⟩
    rw [emit, result]
    simp only [dite_eq_left lt]
    exact congrArg (Option.map fun r => ((Raw.input (App d c) d.seed f).pre, r)) reply

end
end ProtogaLattice.Akita.K30.Joint.Stage

#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.traverse
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.outcome
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.generate
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.generate_congr
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.queryGap
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.queryGap_iff_project
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.emit
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.root
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.stopped
