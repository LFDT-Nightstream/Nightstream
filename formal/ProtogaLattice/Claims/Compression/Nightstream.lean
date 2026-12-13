import K30Typed
import K30Profiles

/-! # DR-039 authenticated Nightstream histories in the classical random oracle model -/

namespace ProtogaLattice.Claims.Nightstream

open Akita.K30
open Akita.K30.Typed (Parsing Word readers)
open Akita.K30.Registry (risk)
open Akita.K30.Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1300000

variable (d : Deployment) {Msg : Type} (parse : Parsing d Msg)

variable [Finite Msg]

/-- For one fixed setup and producer, charge the joint registered kernel game directly. -/
theorem registered_pinned_ten (s : Supply) (v : Mixed.Prover d.program (Word d Msg))
    (bounded : v.QueryBound (2^21))
    (msis : probability (fun t =>
      (((d.registration (readers d parse)).protocol s).solve s v t).isSome) ≤ 1 / 2^12)
    (hash : probability ((d.registration (readers d parse)).collision s v) ≤ 1 / 2^12)
    (memory : probability ((d.registration (readers d parse)).target s v) ≤ 1 / 2^12) :
    let r := d.registration (readers d parse)
    probability (r.Forgery s v) ≤ probability (r.Failure s v) ∧
      probability (r.Failure s v) ≤ 777 / 2^20 ∧
      probability (r.Failure s v) < 1 / 2^10 ∧ d.Resources (readers d parse) s v :=
  Typed.pinned d parse s v bounded msis hash memory

variable {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (p : Supply → Tape → Mixed.Prover d.program (Word d Msg))

/-- One joint producer chooses the three submissions adaptively after seeing the shared uniform setup. -/
theorem registered_reduction (bounded : ∀ s z, (p s z).QueryBound (2^21)) :
    let r := d.registration (readers d parse)
    risk p r.Forgery ≤ risk p r.Failure ∧
      risk p r.Failure ≤ 9 / 2^20 +
        ((∑ i, r.advantage p i) + risk p r.collision + risk p r.target) ∧
      (∀ s z, d.Resources (readers d parse) s (p s z)) :=
  Typed.reduction d parse p bounded

/-- DR-039 for registered runs of 1–64 steps with a common query cap and three separate primitive budgets. -/
theorem registered_ten (bounded : ∀ s z, (p s z).QueryBound (2^21))
    (msis : (∑ i, (d.registration (readers d parse)).advantage p i) ≤ 1 / 2^12)
    (hash : risk p (d.registration (readers d parse)).collision ≤ 1 / 2^12)
    (memory : risk p (d.registration (readers d parse)).target ≤ 1 / 2^12) :
    let r := d.registration (readers d parse)
    risk p r.Forgery ≤ risk p r.Failure ∧ risk p r.Failure ≤ 777 / 2^20 ∧
      risk p r.Failure < 1 / 2^10 ∧
      (∀ s z, d.Resources (readers d parse) s (p s z)) :=
  Typed.security d parse p bounded msis hash memory

end ProtogaLattice.Claims.Nightstream
