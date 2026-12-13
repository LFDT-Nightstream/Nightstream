import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairMachine
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicBudget

/-! # Conditional witness machines at the two finite replay profiles -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
set_option maxRecDepth 4096

inductive ReplaySize
  | short
  | long

def ReplaySize.attempts : ReplaySize → ℕ
  | .short => 2^32
  | .long => 2^142

def ReplaySize.cap : ReplaySize → ℕ
  | .short => 2^83
  | .long => 2^178

noncomputable def ReplaySize.loss : ReplaySize → ℝ
  | .short => 3/2000
  | .long => 1/2^100

def ReplaySize.calls (s : ReplaySize) := limit (2^20) s.attempts
abbrev ReplaySize.Input (s : ReplaySize) (b : ℕ) := FiniteTrial b s.cap s.calls 4

variable {b : ℕ} (F : Family b) (s : ReplaySize)

noncomputable def ReplaySize.output (x : s.Input b) :=
  jointOutput (returned F 16 s.attempts s.attempts (2^20) 4 s.cap 4 x)

noncomputable def ReplaySize.success (out : s.Input b → List Bool) :=
  pairChance F 16 s.attempts s.attempts (2^20) 4 s.cap 4 out

theorem success_event (out : s.Input b → List Bool) :
    s.success F out = 𝔼 x : s.Input b, indicator (∃ e,
      finiteRun F 16 s.attempts s.attempts (2^20) 4 s.cap 4 x = some e ∧
        pairWin e (out x)) := rfl

theorem success_original (budget : ProducerBound F 978961)
    (out : s.Input b → List Bool) (pos : 0 < s.success F out) :
    ∃ x : s.Input b, ∃ p : World, ∃ row pair,
      result (F x.1 x.2.1).2 (environment (F x.1 x.2.1).1 (List.ofFn x.1) p) = some row ∧
      (openingEncoding (n := 2^19)).decode (out x) = some (.inl pair) ∧
      ValidPair (F x.1 x.2.1).1 (List.ofFn x.1) row.1 pair := by
  by_contra no
  refine pos.not_ge ?_
  unfold ReplaySize.success pairChance
  apply expect_le univ_nonempty
  intro x _
  rw [indicator,ite_eq_right]
  exact fun h => no ⟨x,win_original F 16 s.attempts s.attempts (2^20) 4 s.cap 4
    (guarded F budget) x (out x) h⟩

attribute [local irreducible] simMass returned readerProfile kernelChance digestChance pairChance
  average acceptedMass idealAcceptance jointOutput

theorem pair_machine {p : Charge} {ε δ : ℝ}
    (budget : ProducerBound F 978961)
    (machine : ObservedMachine (τ := s.Input b) p rawTrial (s.output F))
    (sis : BitBound (readerProfile (reportCost p) kernelReader)
      (kernelChance (b := b) (cap := s.cap) (J := s.calls) (h := 4)) ε)
    (hash : BitBound (readerProfile (reportCost p) digestReader)
      (digestChance F 16 s.attempts s.attempts (2^20) 4 s.cap 4) δ) :
    ∃ out : s.Input b → List Bool, Nonempty (ObservedMachine (pairCost p) rawTrial out) ∧
      idealAcceptance F - s.loss - ε - δ ≤ s.success F out := by
  refine extract_pair F 16 s.attempts s.attempts (2^20) 4 s.cap 4
    (guarded F budget) ?_ machine sis hash
  cases s with
  | short => exact short_evidence F budget
  | long => exact long_evidence F budget

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
