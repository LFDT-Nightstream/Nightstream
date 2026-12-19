import K30Presentation
import tests.Meta.AxiomAudit

/-! # Terminal claim presentation and verifier bindings -/

namespace ProtogaLattice.Tests.TerminalFormat

open Akita.K30
open Akita.K30.Public (Body Parts present expand)
open Akita.Fresh24.Transaction
open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open HeterogeneousCreate (Run)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
set_option maxRecDepth 8192
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1000000

/-- The canonical proof can encode exactly the claims that pass the registered public checks. -/
def Representable : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (cs : Claims) (a : Parts d bytes),
    (∃ p : Public.Proof d bytes, (fun c => (p.claims c).claim) = cs ∧
      (∀ c, (p.header c).running = a.running c ∧ (p.header c).fresh = a.fresh c) ∧
      p.data = a.data ∧ Terminal.Pre d (Terminal.stream d (expand d p))) ↔
      Terminal.Valid d cs ∧ check d.tx (Terminal.endpoints d cs) = true

theorem representable : Representable := @Public.representation

/-- Every deployment has padding that fits the registered widths, lengths and headers. -/
def Live : Prop :=
  ∀ (d : Deployment) (bytes : ℕ), ∃ p : Public.Proof d bytes,
    (fun c => (p.claims c).claim) = d.padding ∧
    Terminal.Valid d (fun c => (p.claims c).claim) ∧
    ∀ c, (p.header c).initial = (p.claims c).initial ∧ (p.header c).final = (p.claims c).final

theorem live : Live := Public.live

/-- The public checks accept exactly the final states with the registered widths and a valid transaction. -/
def RepresentableEndpoints : Prop :=
  ∀ (d : Deployment) (bytes : ℕ) (final : Fin 3 → List Memory.F),
    (∃ p : Public.Proof d bytes, (∀ c, List.ofFn (p.claims c).state = final c) ∧
      Terminal.Pre d (Terminal.stream d (expand d p))) ↔
      (∀ c, (final c).length = (d.run c).app.width) ∧
      ∃ roots io, Boundary ⟨d.initial, final⟩ roots io ∧ io = commitment d.tx roots

theorem representableEndpoints : RepresentableEndpoints := by
  intro d bytes final
  rw [Public.pre_exists_iff, check_iff]

/-- For valid claims and transaction data, three terminal Akita checks decide acceptance. -/
def PacketChecks : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (cs : Claims) (a : Parts d bytes),
    Terminal.Valid d cs → check d.tx (Terminal.endpoints d cs) = true →
    ∀ (parse : Terminal.Parsing (Body bytes)) (s : Supply) (oracle : Terminal.Oracle d (Body bytes)),
      let p := present d (Public.encodeClaims d cs) a
      Public.verify d parse s p oracle ↔
        ∀ c, (Terminal.packet d parse s c).Accepted s (Terminal.stream d (expand d p) c) (oracle c)

theorem packetChecks : PacketChecks := @Public.verify_present

/-- Changing any header or the public claims changes the typed oracle address at every stage. -/
def AddressBinding : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes)) (s : Supply)
    (p q : Public.Proof d bytes) (left right : Terminal.Oracle d (Body bytes))
    (c : Fin 3) (k l : ℕ), p.claims ≠ q.claims ∨ p.header ≠ q.header →
    Public.challengeAddress d parse s p left c k ≠ Public.challengeAddress d parse s q right c l

theorem addressBinding : AddressBinding := @Public.address_ne

/-- A wrong initial digest fails even when the prover changes the matching header. -/
def RejectChangedInitial : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes)) (s : Supply)
    (oracle : Terminal.Oracle d (Body bytes)) (xs : Typed.ClaimsOf d) (a : Parts d bytes)
    (c : Fin 3), (xs c).initial ≠ Run.wireDigest (d.initial c) (d.run c).startWords →
    let p := present d xs a
    (p.header c).initial = (xs c).initial ∧ (p.header c).final = (xs c).final ∧
      ¬ Public.verify d parse s p oracle

theorem rejectChangedInitial : RejectChangedInitial := by
  intro d bytes parse s oracle xs a c bad
  refine ⟨rfl, rfl, ?_⟩
  intro accepted
  obtain ⟨cs, found, valid, _⟩ := accepted.1
  obtain rfl := Option.some.inj (show some (fun i => (xs i).claim) = some cs from found)
  exact bad (valid c).2.2.2.1

def rehash (d : Deployment) (xs : Typed.ClaimsOf d) : Typed.ClaimsOf d :=
  fun c => { xs c with
    initial := Run.wireDigest (d.initial c) (d.run c).startWords
    final := Run.wireDigest (List.ofFn (xs c).state) (xs c).carry }

/-- A wrong step count fails even with recomputed digests. -/
def RejectWrongSteps : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes)) (s : Supply)
    (oracle : Terminal.Oracle d (Body bytes)) (xs : Typed.ClaimsOf d) (a : Parts d bytes)
    (c : Fin 3), (xs c).steps.toNat ≠ d.prior c + 1 →
    ¬ Public.verify d parse s (present d (rehash d xs) a) oracle

theorem rejectWrongSteps : RejectWrongSteps := by
  intro d bytes parse s oracle xs a c bad accepted
  obtain ⟨cs, found, valid, _⟩ := accepted.1
  obtain rfl := Option.some.inj (show some (fun i => (rehash d xs i).claim) = some cs from found)
  exact bad (valid c).1

end ProtogaLattice.Tests.TerminalFormat

#audit_axioms ProtogaLattice.Tests.TerminalFormat.representable
#audit_axioms ProtogaLattice.Tests.TerminalFormat.live
#audit_axioms ProtogaLattice.Tests.TerminalFormat.representableEndpoints
#audit_axioms ProtogaLattice.Tests.TerminalFormat.packetChecks
#audit_axioms ProtogaLattice.Tests.TerminalFormat.addressBinding
#audit_axioms ProtogaLattice.Tests.TerminalFormat.rejectChangedInitial
#audit_axioms ProtogaLattice.Tests.TerminalFormat.rejectWrongSteps
