import K30FreshRun
import K30ChangeSampler

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open scoped BigOperators

namespace ChangeLane

variable {Root Proof Ω Out : Type} {B : Accumulator (BoundRoot Root) Proof}
  {r : Change.Programs}

abbrev app (r : Change.Programs) (s : Seed) (c : Fin 4) := (r.deploy s).app c

section
attribute [local irreducible] Application.lane

structure Registration (r : Change.Programs) (Root Proof : Type)
    (B : Accumulator (BoundRoot Root) Proof) where
  commitment : Seed → Fin 4 → Test Root Proof
  digest : ∀ s c, Digest B (scopedTest (commitment s c) (s, c)) (app r s c) (List.ofFn s)
  decode : ∀ s c, Decoder B (scopedTest (commitment s c) (s, c)) (app r s c) (List.ofFn s)

end

variable (b : Registration r Root Proof B)

abbrev types (s : Seed) (c : Fin 4) :=
  augmented B (scopedTest (b.commitment s c) (s, c)) (app r s c) (List.ofFn s)

abbrev Producer (Root Proof Ω Out : Type) := Seed → Ω → Program (BoundRoot Root) Proof Out

abbrev Select (Ω Out : Type) (c : Fin 4) :=
  ∀ s, Ω → Transcript (BoundRoot Root) Proof → Out → Option (Path (types b s c))

variable (p : Producer Root Proof Ω Out) (c : Fin 4) (pick : Select b Ω Out c) (k : Fin 2)

def choose (s : Seed) (ω : Ω) (log : Transcript (BoundRoot Root) Proof) (out : Out) :=
  (pick s ω log out).filter fun z => z.1.steps == (r.deploy s).steps c

def family (w : Seed × Ω) : Run (BoundRoot Root) Proof B :=
  ⟨scopedTest (b.commitment w.1 c) (w.1, c), app r w.1 c, List.ofFn w.1,
    b.digest w.1 c, b.decode w.1 c, finish (p w.1 w.2) (choose b c pick w.1 w.2)⟩

theorem query_log (s : Seed) (ω : Ω) (h : Oracle (BoundRoot Root) Proof) :
    (family b p c pick (s, ω)).producer.queries h = (p s ω).queries h :=
  finish_queries _ _ h

theorem selected (s : Seed) (ω : Ω) (h : Oracle (BoundRoot Root) Proof)
    (f : FoldClaim (types b s c)) (hit : (family b p c pick (s, ω)).reached 2 k.val h f) :
    (∃ z, pick s ω (observed (p s ω) h) ((p s ω).run h) = some z ∧ z.1.steps = 3) ∧
      f.folds = k.val ∧ f.proof.2.1.root.1 = (s, c) := by
  have valid := (family b p c pick (s, ω)).reached_accepted 2 k.val h f hit
  obtain ⟨_, adm, _⟩ := accepted_split _ _ _ _ _ _ _ _ valid.2.2
  refine ⟨?_, valid.1, receipt_scope (b.commitment s c) (s, c) _ _ _ adm⟩
  obtain ⟨z, out, _⟩ := hit
  let z' : Path (types b s c) := z
  change (finish (p s ω) (choose b c pick s ω)).run h = some z' at out
  rw [finish_run, choose, Option.filter_eq_some_iff] at out
  exact ⟨z', out.1, eq_of_beq out.2⟩

theorem opens (s : Seed) (ω : Ω) (h : Oracle (BoundRoot Root) Proof)
    (f : FoldClaim (types b s c)) (hit : (family b p c pick (s, ω)).reached 2 k.val h f)
    (outside : ¬ (family b p c pick (s, ω)).failure 2 k.val h) :
    let g : FoldClaim (Change.Fold.LaneTypes r c s) :=
      original B (scopedTest (b.commitment s c) (s, c)) (app r s c) (List.ofFn s) f
    let v := (family b p c pick (s, ω)).recover ((p s ω).queries h) f
    g.Accepted ((app r s c).scheme (List.ofFn s)) ((app r s c).relation (List.ofFn s)) ∧
      Raw.ShortFresh (app r s c) (List.ofFn s) (Raw.input (app r s c) (List.ofFn s) g).pre v := by
  have ok := (family b p c pick (s, ω)).outside 2 k.val h f hit outside
  rw [← query_log b p c pick s ω h]
  exact ⟨ok.2.1, ok.2.2.1⟩

variable [Finite Root] [Finite Proof] [Fintype Ω] [Nonempty Ω]

theorem bound {q : ℕ} (bounded : ∀ s ω, (p s ω).QueryBound q) (budget : q + 16 ≤ 2 ^ 40)
    (updates : joint (selectFamily (family b p c pick) 2 k.val) Experiment.badUpdate ≤ 1 / 2 ^ 22)
    (unique : joint (selectFamily (family b p c pick) 2 k.val) Experiment.duplicate ≤ 1 / 2 ^ 22)
    (linear : joint (selectFamily (family b p c pick) 2 k.val) Experiment.conflict ≤ 1 / 2 ^ 22) :
    risk (family b p c pick) 2 k.val < 1 / 2 ^ 20 :=
  reached_opening_bound _ _ _ (fun w => finish_bound _ _ (bounded w.1 w.2))
    budget updates unique linear

end ChangeLane

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.Registration
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.choose
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.family
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.query_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.selected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.opens
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ChangeLane.bound
