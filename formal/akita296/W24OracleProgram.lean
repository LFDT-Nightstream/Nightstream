import W24OracleVerifier
import W24SealedSecurity
import W24Work

/-! Akita, Definition 10.15. One adaptive prover emits both the kind-17 bytes
and the pages used to address its challenge requests. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Starstream (Oracle)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Strategy (Id : Type) := Adaptive.Run (Key Id) Values (Submission Id)

/-- A worst-case ledger for each setup and random tape. The query bound
covers every branch, including branches that do not produce an accepted proof. -/
structure Metered (Id Seed : Type) (extra : ℕ) (limit : ℕ := 1023) where
  run : SetupVector → Seed → Strategy Id
  ledger : SetupVector → Seed → Starstream.Work.Ledger
  worst : ∀ s seed, (ledger s seed).W < limit + 1
  bound : ∀ s seed, (run s seed).Bound ((ledger s seed).onlineQueries + extra)

abbrev Adversary (Id Seed : Type) := Metered Id Seed 0

variable {Id Seed : Type} (cfg : Protocol Id) {extra limit : ℕ} (a : Metered Id Seed extra limit) (s : SetupVector)

def compiled : Attack Id (Seed × Source Id) :=
  fun setup x => (a.run setup x.1).compile emit x.2

theorem Metered.limited : Starstream.Limited (program (compiled a)) (limit + extra) := by
  intro setup x
  exact Starstream.Work.query_mono
    (project_bound (Adaptive.Run.compile_bound emit x.2 (a.bound setup x.1)))
    (Nat.add_le_add_right ((a.ledger setup x.1).eligible (a.worst setup x.1)) extra)

def registered (a : Adversary Id Seed) : Starstream.Work.Registration (program (compiled a)) where
  ledger setup x := a.ledger setup x.1
  worst setup x := a.worst setup x.1
  charged setup x := project_bound (Adaptive.Run.compile_bound emit x.2 (a.bound setup x.1))

theorem trace (seed : Seed) (aux : Source Id) (table : Oracle Id) :
    ((compiled a s (seed, aux)).run table = (a.run s seed).run (feed aux table)) ∧
    ((program (compiled a) s (seed, aux)).queries table =
      (a.run s seed).queries (feed aux table)) := by
  refine ⟨Adaptive.Run.compile_run emit aux table _, ?_⟩
  exact (project_queries _ table).trans (Adaptive.Run.compile_queries emit aux table _)

def Wrong (sub : Submission Id) (fs : Source Id) : Prop :=
  Accepts cfg s sub fs ∧ ¬ Compact.InvocationHistory (cfg.registry (idOf sub)).registered

theorem wrong_original (pin : Sealed.Pinned s) (seed : Seed) (aux : Source Id) (table : Oracle Id)
    (bad : Wrong cfg s ((compiled a s (seed, aux)).run table) (feed aux table)) :
    Sealed.FalseReplay cfg.registry (compiled a) s (seed, aux) table := by
  unfold Sealed.FalseReplay
  dsimp only
  rw [path_frame]
  exact ⟨to_sealed cfg s _ pin aux table bad.1, bad.2⟩

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 fs : Source Id, if Wrong cfg s ((a.run s seed).run fs) fs then (1 : ℝ) else 0

omit [Fintype Seed] in
theorem adaptive (seed : Seed) (f : Source Id → Submission Id → ℝ) :
    (𝔼 aux : Source Id, 𝔼 table : Oracle Id,
      f (feed aux table) ((compiled a s (seed, aux)).run table)) =
    𝔼 fs, f fs ((a.run s seed).run fs) :=
  Adaptive.Run.adaptive emit (fun key => Draw.fibres (draw key)) (a.run s seed) f

theorem false_le_sealed (pin : Sealed.Pinned s) :
    falseAcceptance cfg a s ≤ Sealed.falseAcceptance cfg.registry (compiled a) s := by
  unfold falseAcceptance Sealed.falseAcceptance
  rw [expect_pair]
  refine Finset.expect_le_expect fun seed _ => ?_
  rw [← adaptive a s seed (fun fs sub => if Wrong cfg s sub fs then (1 : ℝ) else 0)]
  refine Finset.expect_le_expect fun aux _ => Finset.expect_le_expect fun table _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (wrong_original cfg a s pin seed aux table bad)).symm.le
  · split <;> norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Metered.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.registered
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.trace
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.wrong_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.adaptive
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.false_le_sealed

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
