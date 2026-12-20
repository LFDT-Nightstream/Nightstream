import K30Public
import K30Original

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Public

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction Fin.CommRing
open Exec.IVC.HeterogeneousCreate (Run)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes)) (s : Supply)
  (p : Prover d bytes) (t : Terminal.Coins d (Body bytes)) (solver : IVC.Solver d)

def Recovered : Prop :=
  let proof := p.run (Bundle.table t)
  (∀ c, ((Terminal.decoder d parse c).format s).Issued ((d.program.admitted c).plan none) s
    (Bundle.project (compile d p) c t) (t c) (expand d proof c 0)) ∧
  ∃ ok : Terminal.Valid d (fun c => (proof.claims c).claim),
    ExecutesCreate d.tx (Terminal.endpoints d (fun c => (proof.claims c).claim)) fun boundary =>
      ∀ c, let run := (d.program.atClaims (Terminal.signals d _ ok)).lane c
           let history := Walk.history run (IVC.outcome d parse s (compile d p) t solver c)
           history.length = (proof.claims c).steps.toNat ∧ history.length = d.prior c + 1 ∧
           Pieces.Execution (run.data 0) history ∧
           RunEndpoints (run.data 0) history boundary c ∧
           boundary.initial c = d.initial c ∧
           boundary.final c = List.ofFn (proof.claims c).state ∧
           (run.data 0).claim.finalWords = (proof.claims c).carry

theorem recovered_iff :
    IVC.Receipt d parse s (compile d p) t solver ↔ Recovered d parse s p t solver := by
  rw [IVC.submitted_iff, IVC.Submitted, capture_compile]
  constructor
  · rintro ⟨opened, claims, found, runs⟩
    obtain rfl := Option.some.inj found
    exact ⟨opened, runs⟩
  · rintro ⟨opened, runs⟩
    exact ⟨opened, _, rfl, runs⟩

def Statement (proof : Proof d bytes) : Prop :=
  ∃ ok : Terminal.Valid d (fun c => (proof.claims c).claim),
    ExecutesCreate d.tx (Terminal.endpoints d (fun c => (proof.claims c).claim)) fun boundary =>
      ∀ c, let run := (d.program.atClaims (Terminal.signals d _ ok)).lane c
           ∃ ws : List (run.lane 0).types.Witness, ws.length = (proof.claims c).steps.toNat ∧
             Pieces.Execution (run.data 0) ws ∧ RunEndpoints (run.data 0) ws boundary c

theorem statement_iff :
    IVC.Statement d (Terminal.original d (compile d p) t 0 0) ↔
      Statement d (p.run (Bundle.table t)) := by
  rw [IVC.Statement, Terminal.original, compile_run]
  constructor
  · rintro ⟨cs, found, runs⟩
    obtain rfl := Option.some.inj found
    exact runs
  · exact fun runs => ⟨_, rfl, runs⟩

section Events

variable {Tape : Type} (p : Family d bytes Tape) (plan : Stage.Plan d (Body bytes) Tape)

def forgery : Terminal.Event d (Body bytes) Tape := fun s z t =>
  let proof := (p s z).run (Bundle.table t)
  verify d parse s proof (Terminal.publicOracle d t) ∧ ¬ Statement d proof

def failure : Terminal.Event d (Body bytes) Tape := fun s z t =>
  verify d parse s ((p s z).run (Bundle.table t)) (Terminal.publicOracle d t) ∧
    ¬ Recovered d parse s (p s z) t (Stage.solver d (family d p) plan s z t)

theorem forgery_eq : forgery d parse p = Recursive.forgery d parse (family d p) := by
  funext s z t
  exact propext (and_congr (accepted_iff d parse s (p s z) t).symm
    (not_congr (statement_iff d (p s z) t).symm))

theorem failure_eq : failure d parse p plan = Recursive.failure d parse (family d p) plan := by
  funext s z t
  exact propext (and_congr (accepted_iff d parse s (p s z) t).symm
    (not_congr (recovered_iff d parse s (p s z) t (Stage.solver d (family d p) plan s z t)).symm))

end Events

variable (proof : Proof d bytes) (oracle : Terminal.Oracle d (Body bytes))

theorem reject_malformed
    (bad : ¬ ((∀ c, (proof.claims c).steps.toNat = d.prior c + 1 ∧
      (proof.claims c).initial = Run.wireDigest (d.initial c) (d.run c).startWords ∧
      (proof.claims c).final = Run.wireDigest (List.ofFn (proof.claims c).state) (proof.claims c).carry ∧
      (proof.header c).initial = (proof.claims c).initial ∧
      (proof.header c).final = (proof.claims c).final) ∧
      check d.tx ⟨d.initial, fun c => List.ofFn (proof.claims c).state⟩ = true)) :
    ¬ verify d parse s proof oracle :=
  IVC.reject_malformed d parse s (expand d proof) oracle proof.claims rfl bad

theorem boundary (ok : verify d parse s proof oracle) :
    (∀ c, (proof.claims c).steps.toNat = d.prior c + 1 ∧
      (proof.claims c).initial = Run.wireDigest (d.initial c) (d.run c).startWords ∧
      (proof.claims c).final = Run.wireDigest (List.ofFn (proof.claims c).state) (proof.claims c).carry ∧
      (proof.header c).initial = (proof.claims c).initial ∧
      (proof.header c).final = (proof.claims c).final) ∧
    ∃ roots io, Boundary ⟨d.initial, fun c => List.ofFn (proof.claims c).state⟩ roots io ∧
      io = commitment d.tx roots := by
  obtain ⟨linked, checked⟩ := Classical.byContradiction fun bad =>
    reject_malformed d parse s proof oracle bad ok
  exact ⟨linked, (check_iff ..).mp checked⟩

end
end ProtogaLattice.Akita.K30.Public

#audit_axioms ProtogaLattice.Akita.K30.Public.recovered_iff
#audit_axioms ProtogaLattice.Akita.K30.Public.statement_iff
#audit_axioms ProtogaLattice.Akita.K30.Public.forgery_eq
#audit_axioms ProtogaLattice.Akita.K30.Public.failure_eq
#audit_axioms ProtogaLattice.Akita.K30.Public.reject_malformed
#audit_axioms ProtogaLattice.Akita.K30.Public.boundary
