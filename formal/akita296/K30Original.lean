import K30Recursive

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.IVC

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction Fin.CommRing
open Exec.IVC.HeterogeneousCreate (Run)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg : Type} (parse : Terminal.Parsing Msg) (s : Supply)
  (p : Terminal.Prover d Msg) (t : Terminal.Coins d Msg) (solver : Solver d)

def Submitted : Prop :=
  let proof := Terminal.capture d (Terminal.original d p t)
  (∀ c, ((Terminal.decoder d parse c).format s).Issued ((d.program.admitted c).plan none) s
    (Bundle.project p c t) (t c) (proof c 0)) ∧
  ∃ claims, (proof 0 0).claims = some claims ∧
    ∃ ok : Terminal.Valid d (fun c => (claims c).claim),
      ExecutesCreate d.tx (Terminal.endpoints d (fun c => (claims c).claim)) fun boundary =>
        ∀ c, let run := (d.program.atClaims (Terminal.signals d _ ok)).lane c
             let history := Walk.history run (outcome d parse s p t solver c)
             history.length = (claims c).steps.toNat ∧ history.length = d.prior c + 1 ∧
             Pieces.Execution (run.data 0) history ∧
             RunEndpoints (run.data 0) history boundary c ∧
             boundary.initial c = d.initial c ∧
             boundary.final c = List.ofFn (claims c).state ∧
             (run.data 0).claim.finalWords = (claims c).carry

theorem submitted_iff : Receipt d parse s p t solver ↔ Submitted d parse s p t solver := by
  constructor
  · rintro ⟨opened, cs, found, ok, runs, tx⟩
    unfold Terminal.claims at found
    obtain ⟨claims, submitted, rfl⟩ := Option.map_eq_some_iff.mp found
    exact ⟨opened, claims, submitted, ok, fun c => ⟨(runs c).1, (runs c).1.trans (ok c).1,
      (runs c).2.1, (runs c).2.2, rfl, rfl, rfl⟩, tx⟩
  · rintro ⟨opened, claims, submitted, ok, runs, tx⟩
    exact ⟨opened, fun c => (claims c).claim, Option.map_eq_some_iff.mpr ⟨claims, submitted, rfl⟩,
      ok, fun c => ⟨(runs c).1, (runs c).2.2.1, (runs c).2.2.2.1⟩, tx⟩

def MissedSubmission : Prop :=
  Terminal.checkSubmission d parse s (Terminal.capture d (Terminal.original d p t))
    (Terminal.publicOracle d t) ∧ ¬ Submitted d parse s p t solver

theorem failure_iff : Failure d parse s p t solver ↔ MissedSubmission d parse s p t solver :=
  and_congr (Terminal.accepted_iff d parse s p t) (not_congr (submitted_iff d parse s p t solver))

theorem reject_malformed (proof : Terminal.Submission d Msg) (oracle : Terminal.Oracle d Msg)
    (claims : Typed.ClaimsOf d) (submitted : (proof 0 0).claims = some claims)
    (bad : ¬ ((∀ c, (claims c).steps.toNat = d.prior c + 1 ∧
      (claims c).initial = Run.wireDigest (d.initial c) (d.run c).startWords ∧
      (claims c).final = Run.wireDigest (List.ofFn (claims c).state) (claims c).carry ∧
      ((proof c 0).packet c).header.initial = (claims c).initial ∧
      ((proof c 0).packet c).header.final = (claims c).final) ∧
      check d.tx ⟨d.initial, fun c => List.ofFn (claims c).state⟩ = true)) :
    ¬ Terminal.checkSubmission d parse s proof oracle := by
  rintro ⟨⟨cs, found, valid, linked, checked⟩, _⟩
  change Terminal.claims d (proof 0 0) = some cs at found
  unfold Terminal.claims at found
  rw [submitted, Option.map_some, Option.some.injEq] at found
  subst cs
  exact bad ⟨fun c => ⟨(valid c).1, (valid c).2.2.2.1, (valid c).2.2.2.2.1, linked c⟩, checked⟩

end
end ProtogaLattice.Akita.K30.IVC

#audit_axioms ProtogaLattice.Akita.K30.IVC.submitted_iff
#audit_axioms ProtogaLattice.Akita.K30.IVC.failure_iff
#audit_axioms ProtogaLattice.Akita.K30.IVC.reject_malformed
