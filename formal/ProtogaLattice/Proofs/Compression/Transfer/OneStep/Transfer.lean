import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss
import ProtogaLattice.Proofs.Compression.Transfer.Statement.Transfer

/-!
# Fixed-setup opening transfer for a one-step kind-15 run

DR-028 §7. The three bounds refer to the same admitted prover and table source on its tapes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedOneStepTransfer

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss
open Compression.Game Protocols.IVC AdaptiveFoldGame
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} (K : Registry e k) (c : Fin k)

/-- For each admitted prover, one table source on its tapes bounds opening disagreement,
failure of the replay conditions, and the state-hash collision at the first split. -/
def EventBounds (budget : MachineProfile) (opening replay collision : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let x := seedBits K.seed
    ∃ tables : (Fin (bits x.length) → Bool) → File K.statements → Table × Table,
      chance (fun t => K.OnAccepted (A x t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) ≤ opening ∧
      chance (fun t => K.OnAccepted (A x t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) ≤ replay ∧
      chance (fun t => K.OnAccepted (A x t) fun f => K.SplitCollision c f (tables t f).1) ≤ collision

variable {seedBytes : List UInt8} (same : K.seed = seedBytes)

def setupAt : CompressSetup (v1Runs K.h8 seedBytes K.blocks K.spans) := same ▸ K.setup

noncomputable def verifyAt : List Bool → Option (Runs (v1Runs K.h8 seedBytes K.blocks K.spans)) :=
  same ▸ K.verify

local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)

/-- The sum bounds the real false-history event directly at this setup. Consequently any ideal
strategy suffices, for every query budget, by nonnegativity of its false-history probability. -/
theorem transfer (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (opening replay collision ε : ℝ)
    (events : EventBounds K c budget opening replay collision)
    (total : opening + replay + collision ≤ ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      ∃ st : Strategy (Result (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)),
        chance (fun t => verifiedFalseHistory K.h8 (List.ofFn seed) K.blocks K.spans (verifyAt K registered) c
          (A (seedBits (List.ofFn seed)) t)) ≤ prob st (restore (setupAt K registered).game queries []) (FalseHistory c) + ε := by
  generalize hx : List.ofFn seed = bytes at registered ⊢
  cases registered
  intro bits A admitted
  obtain ⟨tables, openings, replayed, collisions⟩ := events bits A admitted
  let st : Strategy (Result (v1Runs K.h8 K.seed K.blocks K.spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st, ?_⟩
  have real := CompressedOneStepLoss.bound K c fits covered one wf small size (A (seedBits K.seed)) tables
  exact real.trans (((add_le_add (add_le_add openings replayed) collisions).trans total).trans
    (le_add_of_nonneg_left (ScheduledFile.prob_nonnegative st _ _)))

end ProtogaLattice.Exec.IVC.Lane.CompressedOneStepTransfer
