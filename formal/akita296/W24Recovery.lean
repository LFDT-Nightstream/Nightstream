import W24Application

/-! Akita Theorem 10.45. A successful extraction names the original registered
statement, the commitment on its first page and the actual table of the root opening. -/

set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Starstream
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open W24Link (Coord)
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E

noncomputable section

abbrev Oracle (Id : Type) := Address (Message Id) 568 → Option Coord → Slot
abbrev Coins (Id : Type) (budget : ℕ) := W24.Coins (Message Id) Coord 568 budget

variable {Id : Type} {budget : ℕ} {A : Type} [Registration A] (registry : Id → A)
  (s : W24.SetupVector) (prover : Producer Id)

/-- Only the original challenge table is visible to this prover execution. -/
def original (table : Oracle Id) : Transcript Id :=
  (transcript 568 (Accepted registry s)).final prover table

def source (ω : root.Weak) : Table := Batch.tablesOf (some ω) 0

def rootOpening (out : Option ((experiment registry s).Inner ⊕ W24.Break s)) : Option root.Weak :=
  match out with
  | some (.inl c) => (experiment registry s).create.row.checkpoint.witness c
  | _ => none

def recover (coins : Coins Id budget) : Option root.Weak :=
  rootOpening registry s ((experiment registry s).output prover coins)

structure Opens (p : Transcript Id) (ω : root.Weak) : Prop where
  binding : Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True)
    (commitment (p.wire 0)) (some ω)
  equations : Registration.cleared (statement registry p) (source ω)

def Recovered (coins : Coins Id budget) : Prop :=
  ∃ ω, recover registry s prover coins = some ω ∧ Opens registry s (original registry s prover coins.1) ω

theorem accepted_original (coins : Coins Id budget) :
    (experiment registry s).accepted prover coins ↔ Accepted registry s (original registry s prover coins.1) := by
  unfold W24.Experiment.accepted
  rw [(experiment registry s).create.row.checked.protocol]
  exact Iff.rfl

theorem first_original (table : Oracle Id) :
    (original registry s prover table).wire 0 = prover.run table 0 := by
  let protocol := transcript 568 (Accepted registry s)
  have h := protocol.cut_input prover table (Nat.zero_le protocol.stages) le_rfl
  have first := (transcript_cut h).2
  have wire := congrArg (fun p : Transcript Id => p.wire 0) first
  rw [Prefix.wire_take le_rfl] at wire
  exact wire.symm

/-- The extractor returns a root opening, never a table selected afterward by choice. -/
theorem recovered_original (coins : Coins Id budget)
    (ok : (experiment registry s).recovered prover coins) : Recovered registry s prover coins := by
  obtain ⟨c, result, valid⟩ := ok
  rw [(experiment registry s).create.row.checked.protocol] at valid
  have binding := valid.1
  obtain ⟨ω, found, _⟩ := binding
  rw [found] at valid
  refine ⟨ω, ?_, ?_⟩
  · unfold recover
    simp only [result, rootOpening, found]
  · constructor
    · rw [first_original]
      exact valid.1
    · unfold statement
      rw [first_original]
      exact Registration.certified _ _ valid.2

theorem freshOfRecovery (registry : Id → Statement) {p : Transcript Id} {ω : root.Weak}
    (opened : Opens registry s p ω) (c : Fin 3) :
    let r := (statement registry p).registered
    let state := (r.header c).state
    let witness := r.profile.directW (source ω) c state
    IVC.Lane.FreshOK (ℓ₀ := 6) (lanes r.frame c) ((lanes r.frame c).key *ᵥ witness, state) witness :=
  opened.equations.fresh c

theorem joinedOfRecovery (registry : Id → Statement) {p : Transcript Id} {ω : root.Weak}
    (opened : Opens registry s p ω) :
    let r := (statement registry p).registered
    Joined r.frame (r.profile.evidence (IVC.DirectFresh.ThreeRunCreate.read r.frame) r.header (source ω)) :=
  opened.equations.joined

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.accepted_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.first_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.recovered_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.freshOfRecovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.joinedOfRecovery

end
end ProtogaLattice.Akita.Fresh24.Starstream
