import K30Deployment
import K30Projections
import K30Pages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Deployment

open Exec Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle.Application (probability)
open Mixed (Prover Coins original)
open Registry (risk)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

variable {Wire Tape : Type} (d : Deployment) (reader : d.Readers Wire)

theorem draws (c : Fin 3) (i : d.program.Channels c) :
    let m := (d.program.admitted c).plan i
    let P := m.setup.argParams m.steps
    K30Challenges.Projected (Fq2 Memory.fieldModulus 2) ∧
      (∀ n ≤ 2048, K30Challenges.Projected (Fin n → (Fq2 Memory.fieldModulus 2))) ∧
      K30Challenges.Projected (Fin P.lookups → Zq) ∧
      K30Challenges.Projected (ProtogaLattice.Compression.Verifier.Challenges P) := by
  let m := (d.program.admitted c).plan i
  exact K30Challenges.projections _ m.enough.lookups m.enough.claims m.enough.span

variable [Finite Wire]

noncomputable def Resources (s : Supply) (v : Prover d.program Wire) : Prop :=
  let f := (d.registration reader).protocol s
  (∀ c, Fintype.card (d.program.lane c).Index ≤ 3) ∧
  (∀ c i, 2 + ((d.program.admitted c).row i).loops ≤ 4096 ∧
    4 * ((d.program.admitted c).row i).tree ≤ 4 * 3758027792449536 ∧
    ((f.route c).packet i).track.root + stages ((d.program.admitted c).row i) ≤ 2048) ∧
  retries = 2^64 ∧
  (𝔼 t, (f.calls s v t : ℝ)) ≤ 283721868613681693065208 ∧
  (𝔼 t, (f.slots s v t queries : ℝ)) ≤ 2439532906878201796945323541641198 ∧
  (∀ t, (f.targets s v t).length ≤ 68)

theorem resources (s : Supply) (v : Prover d.program Wire) (bounded : v.QueryBound queries) :
    d.Resources reader s v := by
  let f := (d.registration reader).protocol s
  obtain ⟨n, layout, retries, calls, slots⟩ := f.costs s v bounded
  refine ⟨n, layout, retries, calls, slots, fun t => ?_⟩
  have report := (f.program (original v t)).limits d.standard
    (f.submitted (original v t)) (f.witnesses s v t)
  simp only [Mixed.targets, List.length_flatMap, List.finRange, List.map_ofFn, Function.comp_def,
    List.sum_ofFn]
  exact report.1

theorem pinned (s : Supply) (v : Prover d.program Wire) (bounded : v.QueryBound (2^21))
    (msis : probability (fun t => (((d.registration reader).protocol s).solve s v t).isSome) ≤ 1 / 2^12)
    (hash : probability ((d.registration reader).collision s v) ≤ 1 / 2^12)
    (memory : probability ((d.registration reader).target s v) ≤ 1 / 2^12) :
    let r := d.registration reader
    probability (r.Forgery s v) ≤ probability (r.Failure s v) ∧
    probability (r.Failure s v) ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 ∧
      d.Resources reader s v := by
  obtain ⟨first, loss, strict⟩ := (d.registration reader).pinned s v d.standard bounded msis hash memory
  exact ⟨first, loss, strict, d.resources reader s v bounded⟩

variable [Fintype Tape] [Nonempty Tape] (p : Supply → Tape → Prover d.program Wire)

theorem security (bounded : ∀ s z, (p s z).QueryBound (2^21))
    (msis : (∑ i, (d.registration reader).advantage p i) ≤ 1 / 2^12)
    (hash : risk p (d.registration reader).collision ≤ 1 / 2^12)
    (memory : risk p (d.registration reader).target ≤ 1 / 2^12) :
    let r := d.registration reader
    risk p r.Forgery ≤ risk p r.Failure ∧ risk p r.Failure ≤ 777 / 2^20 ∧
      (777 : ℝ) / 2^20 < 1 / 2^10 ∧
      (∀ s z, d.Resources reader s (p s z)) := by
  obtain ⟨first, loss, strict⟩ := (d.registration reader).ten p d.standard bounded msis hash memory
  exact ⟨first, loss, strict, fun s z => d.resources reader s _ (bounded s z)⟩

end ProtogaLattice.Akita.K30.Deployment

#audit_axioms ProtogaLattice.Akita.K30.Deployment.draws
#audit_axioms ProtogaLattice.Akita.K30.Deployment.resources
#audit_axioms ProtogaLattice.Akita.K30.Deployment.pinned
#audit_axioms ProtogaLattice.Akita.K30.Deployment.security
