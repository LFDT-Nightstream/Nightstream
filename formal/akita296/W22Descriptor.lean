import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.W22.Early

open Exec Exec.IVC.DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Params.v1Modulus 2

abbrev Registered := Exec.IVC.DirectFresh.Joint.Registered 32

structure Descriptor where
  k : ℕ
  groups : ℕ
  split : RegisteredLanes.Grouping k groups
  wVars : ℕ
  batches : Fin groups → DirectBatch E k 5
  weights : Fin k → Fin 5 → ℕ → ℕ → E
  rounds : ∀ g, (batches g).n = split.n g
  routes : ∀ g j, split.group ((batches g).run j) = g
  batchDegree : ∀ g, (batches g).Degree
  degree : ∀ g, (batches g).d = 8
  size : ∀ g, (batches g).n + 8 + (batches g).members ≤ 32
  width : k + 5 + 2 ≤ 32

noncomputable def describe (r : Registered) : Descriptor where
  k := r.k
  groups := r.groups
  split := r.split
  wVars := r.profile.wVars
  batches := r.batches
  weights := r.weights
  rounds _ := rfl
  routes := r.split.routes
  batchDegree := r.batchDegree
  degree := r.degree
  size := r.size
  width := r.width

structure Shape (a : Descriptor) : Prop where
  arity : a.k = 3
  widths : List.ofFn a.split.n = [21, 20]
  witness : a.wVars = 22

end ProtogaLattice.Akita.W22.Early

#audit_axioms ProtogaLattice.Akita.W22.Early.Descriptor
#audit_axioms ProtogaLattice.Akita.W22.Early.describe
#audit_axioms ProtogaLattice.Akita.W22.Early.Shape
