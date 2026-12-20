import ProtogaLattice.Claims.Compression.Nightstream.RecursiveCreate
import tests.Meta.AxiomAudit

/-! # Public recursive creation contracts and terminal packet boundaries -/

namespace ProtogaLattice.Tests.RecursiveCreate

open Akita.K30
open Akita.K30.Public (Body family)
open Akita.K30.Terminal (chance)
open Akita.Fresh24.Transaction.Wire.Deployed
open Akita.Fresh24 Akita.Fresh24.Transaction Fin.CommRing
open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1600000

/-- One adaptive prover has three terminal packets and a joint cap of 2²¹ queries. The knowledge loss is at most 3/2²⁰ plus the Akita MSIS terms. -/
def TerminalAkita : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (p : Public.Family d bytes Tape),
    (∀ s z, (p s z).QueryBound 2097152) →
    chance d (fun s z t =>
      let q := Public.compile d (p s z)
      Terminal.checkSubmission d parse s (Public.expand d ((p s z).run (Bundle.table t)))
        (Terminal.publicOracle d t) ∧
      ¬ (Terminal.Openings d parse s q t ∧ ∀ c, Terminal.Relations d parse s q t c)) ≤
      3 / 2^20 + (∑ i, Terminal.advantage d parse (family d p) i) ∧
    ∀ s z, Terminal.Resources d parse s (Public.compile d (p s z))

theorem terminalAkita : TerminalAkita := @Claims.Nightstream.terminal_akita

section

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Exec.IVC.AdaptiveFoldGame (V1Lane)

/-- The original message binds the key and W roots. Group 2 is a later commitment. -/
def OriginalRootGroups : Prop :=
  ∀ {e k : ℕ} {X : Fin k → V1Lane e} {r : K30Schedule.Registered} {Wire : Type}
    (f : Akita.K30.Format X r Wire) (m : Manifest X r) (s : Supply)
    (p : Packet.Prover Wire (Fq2 Memory.fieldModulus 2) maxStages)
    (coin : Packet.Coins Wire (Fq2 Memory.fieldModulus 2) maxStages retries) (first : Wire),
    let opened := (f.packet m).openingOf s p coin
    f.Issued m s p coin first ↔
      Decommits ((view r).keys (supply r s)) (fun _ => 31) (fun g => g ≠ (2 : Fin 3))
        (fun g => f.payload g first) opened ∧
      Batch.tablesOf opened 0 = (f.track m).layer.key ∧
      Batch.tablesOf opened 1 = (f.packet m).recover s p coin

theorem originalRootGroups : OriginalRootGroups := by
  intro e k X r Wire f m s p coin first
  rfl

end

/-- For any plan, seven terms bound acceptance with failed recovery of the submitted execution. -/
def IvcReduction : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (p : Public.Family d bytes Tape)
    (x : Stage.Plan d (Body bytes) Tape),
    let v := family d p
    let failure := chance d (Public.failure d parse p x)
    (∀ s z, (p s z).QueryBound 2097152) →
    chance d (Public.forgery d parse p) ≤ failure ∧
    failure ≤ 3 / 2^20 + (∑ i, Terminal.advantage d parse v i) +
      (chance d (Recursive.collision d parse v x) + (chance d (Recursive.memory d parse v x) +
      (chance d (Recursive.kernel d parse v x) + (chance d (Recursive.root d parse v x) +
      chance d (fun s z t => ∃ i : Recursive.Position d,
        Stage.queryGap d parse v x i.1 i.2 (x i.1 i.2) s z t))))) ∧
    Recursive.Resources d parse v x

theorem ivcReduction : IvcReduction := @Claims.Nightstream.ivc_reduction

/-- The fixed-seed hypotheses bound the joint failure probability by (771 + N)/2²⁰ for N predecessor folds. -/
def IvcTen : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (p : Public.Family d bytes Tape)
    (allow : Stage.Allowed d (Body bytes) Tape),
    let limit := (771 + ((∑ c, d.prior c : ℕ) : ℝ)) / 2^20
    let v := family d p
    (∀ c, allow c (fun _ _ _ _ => none)) →
    (∀ s z, (p s z).QueryBound 2097152) →
    (∑ i, Terminal.advantage d parse v i) ≤ 1 / 2^12 →
    (∀ x, Stage.Admitted allow x → ∀ c k, ∃ u, allow c u ∧
      chance d (Stage.queryGap d parse v x c k u) ≤ 1 / 2^20) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.kernel d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.collision d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.memory d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.root d parse v x) ≤ 1 / 2^13) →
    ∃ x, Stage.Admitted allow x ∧
      chance d (fun s z t =>
        let proof := (p s z).run (Bundle.table t)
        Public.verify d parse s proof (Terminal.publicOracle d t) ∧ ¬ Public.Statement d proof) ≤
        chance d (Public.failure d parse p x) ∧
      chance d (Public.failure d parse p x) ≤ limit ∧
      limit ≤ 960 / 2^20 ∧ (960 : ℝ) / 2^20 < 1 / 2^10 ∧
      Recursive.Resources d parse (family d p) x

theorem ivcTen : IvcTen := @Claims.Nightstream.ivc_ten

/-- The registered Medium runs need two predecessor folds and have conditional joint failure at most 773/2²⁰. -/
def RecursiveMediumTen : Prop :=
  ∀ {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (a : MediumCircuits),
    let d := Profiles.two a
    ∀ (p : Public.Family d bytes Tape) (allow : Stage.Allowed d (Body bytes) Tape),
    let v := family d p
    (∀ c, allow c (fun _ _ _ _ => none)) →
    (∀ s z, (p s z).QueryBound 2097152) →
    (∑ i, Terminal.advantage d parse v i) ≤ 1 / 2^12 →
    (∀ x, Stage.Admitted allow x → ∀ c k, ∃ u, allow c u ∧
      chance d (Stage.queryGap d parse v x c k u) ≤ 1 / 2^20) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.kernel d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.collision d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.memory d parse v x) ≤ 1 / 2^13) →
    (∀ x, Stage.Admitted allow x → chance d (Recursive.root d parse v x) ≤ 1 / 2^13) →
    ∃ x, Stage.Admitted allow x ∧
      chance d (fun s z t =>
        let proof := (p s z).run (Bundle.table t)
        Public.verify d parse s proof (Terminal.publicOracle d t) ∧ ¬ Public.Statement d proof) ≤
        chance d (Public.failure d parse p x) ∧
      chance d (Public.failure d parse p x) ≤ (773 / 2^20) ∧
      (773 : ℝ) / 2^20 < 1 / 2^10 ∧
      Recursive.Resources d parse (family d p) x

theorem mediumTen : RecursiveMediumTen := @Claims.Nightstream.ivc_medium_ten

/-- The registered Small runs need no predecessor tools and have conditional joint failure at most 515/2²⁰. -/
def RecursiveSmallTen : Prop :=
  ∀ {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (a : SmallCircuits),
    let d := Profiles.one a
    let x := Recursive.noTools d (Body bytes) Tape (Recursive.small_prior a)
    ∀ (p : Public.Family d bytes Tape),
    let v := family d p
    (∀ s z, (p s z).QueryBound 2097152) →
    (∑ i, Terminal.advantage d parse v i) ≤ 1 / 2^12 →
    chance d (Recursive.collision d parse v x) ≤ 1 / 2^13 →
    chance d (Recursive.memory d parse v x) ≤ 1 / 2^13 →
    chance d (Public.forgery d parse p) ≤ chance d (Public.failure d parse p x) ∧
    chance d (Public.failure d parse p x) ≤ 515 / 2^20 ∧
    (515 : ℝ) / 2^20 < 1 / 2^10 ∧ Recursive.Resources d parse v x

theorem smallTen : RecursiveSmallTen := @Claims.Nightstream.ivc_small_ten

variable (d : Deployment) {bytes : ℕ} (parse : Terminal.Parsing (Body bytes))
  (s : Supply) (proof : Public.Proof d bytes) (oracle : Terminal.Oracle d (Body bytes))

theorem rejectHeader (c : Fin 3)
    (bad : (proof.header c).initial ≠ (proof.claims c).initial ∨
      (proof.header c).final ≠ (proof.claims c).final ∨
      (proof.claims c).steps.toNat ≠ d.prior c + 1) :
    ¬ Public.verify d parse s proof oracle := by
  intro accepted
  obtain ⟨steps, _, _, initial, last⟩ := (Public.boundary d parse s proof oracle accepted).1 c
  exact bad.elim (· initial) fun rest => rest.elim (· last) (· steps)

theorem rejectTransaction
    (wrong : ∀ roots io,
      Boundary ⟨d.initial, fun c => List.ofFn (proof.claims c).state⟩ roots io →
      io ≠ commitment d.tx roots) :
    ¬ Public.verify d parse s proof oracle := by
  intro accepted
  obtain ⟨roots, io, bound, eq⟩ := (Public.boundary d parse s proof oracle accepted).2
  exact wrong roots io bound eq

theorem slots :
    Public.read d (Public.expand d proof) = some proof ∧
    ∀ (c i : Fin 3) (k : Fin 2049),
      let word := Public.expand d proof c k
      word.claims = some proof.claims ∧ (word.packet i).header = proof.header i ∧
      (word.packet i).body = (proof.data c k).2 ∧
      (word.packet i).opening = if c = i then (proof.data i k).1 else Readers.Message.zero _ :=
  ⟨Public.readback d proof, Public.slot d proof⟩

open Terminal.Shape

theorem shape (n : ℕ) :
    Function.Injective (Public.packProof d (bytes := n)) ∧
    Nat.card (Public.Proof d n) ≤ Nat.card
      ((∀ c, ClaimWords ((d.run c).app.width)) × (Fin 3 → HeaderFields) ×
        (Fin 3 → Fin 2049 → Opening × (Fin n → UInt8))) ∧
    (∀ c, (d.program.admitted c).row none = if d.prior c = 0 then .v27 else .v28) ∧
    ∀ a : Public.Proof d n,
      ((List.ofFn fun c => List.ofFn ((Public.packProof d a).2.2 c)).flatten).length = 6147 :=
  ⟨Public.packProof_injective d, Public.card_le d n, terminal_row d, Public.word_count d⟩

theorem histories {Tape : Type} (p : Public.Family d bytes Tape)
    (x : Stage.Plan d (Body bytes) Tape) (z : Tape) (t : Terminal.Coins d (Body bytes)) :
    let submitted := (p s z).run (Bundle.table t)
    let v := Public.compile d (p s z)
    let solve := Stage.solver d (family d p) x s z t
    Public.failure d parse p x s z t ↔
      Public.verify d parse s submitted (Terminal.publicOracle d t) ∧ ¬ (
        (∀ c, ((Terminal.decoder d parse c).format s).Issued ((d.program.admitted c).plan none) s
          (Bundle.project v c t) (t c) (Public.expand d submitted c 0)) ∧
        ∃ ok : Terminal.Valid d (fun c => (submitted.claims c).claim),
          ExecutesCreate d.tx (Terminal.endpoints d (fun c => (submitted.claims c).claim))
            fun boundary => ∀ c,
              let run := (d.program.atClaims (Terminal.signals d _ ok)).lane c
              let history := Walk.history run (IVC.outcome d parse s v t solve c)
              history.length = (submitted.claims c).steps.toNat ∧
              history.length = d.prior c + 1 ∧ Pieces.Execution (run.data 0) history ∧
              RunEndpoints (run.data 0) history boundary c ∧ boundary.initial c = d.initial c ∧
              boundary.final c = List.ofFn (submitted.claims c).state ∧
              (run.data 0).claim.finalWords = (submitted.claims c).carry) :=
  Iff.rfl

end ProtogaLattice.Tests.RecursiveCreate

#audit_axioms ProtogaLattice.Tests.RecursiveCreate.terminalAkita
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.originalRootGroups
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.ivcReduction
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.ivcTen
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.smallTen
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.mediumTen
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.rejectHeader
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.rejectTransaction
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.slots
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.shape
#audit_axioms ProtogaLattice.Tests.RecursiveCreate.histories
