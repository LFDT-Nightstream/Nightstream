import K30FreshAccepted

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace

namespace Lane
open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (s : Seed)

abbrev BaseFold (r : Change.Programs) (c : Fin 4) (s : Seed) :=
  FoldClaim (Change.Fold.LaneTypes r c s)

variable (f : BaseFold r c s)

def extend (u : Local.Presentation D) : Fold D b c s :=
  ⟨f.folds, (f.running, u.prior), f.fresh, (f.proof, u.receipt, u.certificate),
    (f.folded, u.next), f.witness⟩

theorem project_extend (u : Local.Presentation D) :
    project D b c s (extend D b c s f u) = f := rfl

def baseAccepted (r : Change.Programs) (c : Fin 4) (s : Seed) (f : BaseFold r c s) :=
  f.Accepted ((app r s c).scheme (List.ofFn s)) ((app r s c).relation (List.ofFn s))

def baseImage (r : Change.Programs) (c : Fin 4) (s : Seed) (f : BaseFold r c s) : Image :=
  target (app r s c) (List.ofFn s) f.fresh

theorem extend_accepted (h : H Root Proof Link) (M : Randomness K m)
    (valid : baseAccepted r c s f) (u : Local.Presentation D)
    (same : u.image = baseImage r c s f)
    (ok : Local.accepts D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) u
      (D.oracle M h)) :
    (extend D b c s f u).Accepted (verifier D b c s) (relationsAt D b c s h M) := by
  refine (accepted_iff (D.acc M) (scopedTest (PCS.test (b.pcs s c)) (s, c))
    (app r s c) (List.ofFn s) (b.digest s c) (b.decode s c) (extend D b c s f u) h).mpr ?_
  refine ⟨valid, ?_⟩
  unfold Local.accepts Local.check Local.queries at ok
  rw [same] at ok
  exact ⟨ok.1.1, ok.1.2, ok.2⟩

variable (v : Unmix.Vector) (a : Curve.State K m)

def attach : FoldProgram D b c s :=
  Tree.observe (fun _ out => .done (out.map (extend D b c s f)))
    (Local.prove D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) v a) []

theorem attach_bound : (attach D b c s f v a).Bounded (2 ^ 29 + (32 * m + 1)) :=
  Tree.observe_bound _ _ (Local.bounded ..) (n := 0) (fun _ _ => .done _ _) []

theorem attach_run (h : H Root Proof Link) (M : Randomness K m) :
    let t := Local.prove D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) v a
    let g := attach D b c s f v a
    g.run h (D.oracle M h) = (Local.output D t h M).map (extend D b c s f) ∧
    g.queries h (D.oracle M h) = Local.packetLog D t h M := by
  simp only [Local.output, Local.packetLog, attach, Tree.observe_run, Tree.observe_log,
    Tree.run, Tree.queries, List.append_nil, and_self]

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.BaseFold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.extend
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.project_extend
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.baseAccepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.baseImage
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.extend_accepted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.attach
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.attach_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.attach_run
