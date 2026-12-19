import K30JointDeployment
import K30JointWalk
import K30RawDirect

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.K30.Joint.Stage

open Exec
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

noncomputable section

variable (d : Deployment) (Msg Tape : Type)

abbrev Trace := List (Key d Msg ×
  Packet.Word (Fq2 Memory.fieldModulus 2))

abbrev App (c : Fin 3) := (d.run c).app
abbrev Tool (c : Fin 3) := Supply → Tape → Trace d Msg → Raw.Project (App d c) d.seed
abbrev Plan := ∀ c, Fin (d.prior c) → Tool d Msg Tape c
abbrev Allowed := ∀ c, Tool d Msg Tape c → Prop

variable {Msg Tape} (p : Prover d Msg) (t t' : Coins d Msg)

noncomputable def trace : Trace d Msg :=
  (p.queries t.1).map fun x => (x, t.1 x)

theorem trace_length {q : ℕ} (h : p.QueryBound q) : (trace d p t).length ≤ q := by
  rw [trace, List.length_map]
  exact h.queries_length_le _

theorem original_eq (same : trace d p t = trace d p t') :
    original d p t = original d p t' := by
  unfold original
  apply Eq.symm
  apply OracleComp.run_congr
  intro x hx
  have mem : (x, t.1 x) ∈ trace d p t := List.mem_map.mpr ⟨x, hx, rfl⟩
  rw [same] at mem
  obtain ⟨y, _, eq⟩ := List.mem_map.mp mem
  exact (congrArg Prod.snd eq).symm.trans (congrArg t'.1 (congrArg Prod.fst eq))

variable {d}

def Admitted (allow : Allowed d Msg Tape) (plan : Plan d Msg Tape) : Prop :=
  ∀ c k, allow c (plan c k)

def Deep (x y : Plan d Msg Tape) (c : Fin 3) (k : Fin (d.prior c)) : Prop :=
  ∀ j, k < j → x c j = y c j

abbrev Solver (d : Deployment) := ∀ c : Fin 3, K30.Walk.Solver (d.lane c).types

variable (d) (p : Family d Msg Tape) (plan : Plan d Msg Tape)

noncomputable def project (c : Fin 3) (pull : Raw.Project (App d c) d.seed) :
    Raw.Project (App d c) d.seed :=
  fun i => Raw.direct (App d c) d.seed i (pull i)

noncomputable def solver (s : Supply) (z : Tape) (t : Coins d Msg) : Solver d :=
  fun c f =>
    if h : f.folds < d.prior c then
      Raw.solve (App d c) d.seed
        (project d c (plan c ⟨f.folds, h⟩ s z (trace d (p s z) t))) f
    else none

def cut (k : ℕ) (full : Solver d) : Solver d :=
  fun c f => if k < f.folds then full c f else none

end
end ProtogaLattice.Akita.K30.Joint.Stage

#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Trace
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.App
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Tool
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Plan
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Allowed
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.trace
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.trace_length
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.original_eq
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Admitted
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Deep
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.Solver
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.project
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.solver
#audit_axioms ProtogaLattice.Akita.K30.Joint.Stage.cut
