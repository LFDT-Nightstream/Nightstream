import ProtogaLattice.Proofs.Compression.History.Loss
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Transfer
import ProtogaLattice.Proofs.Compression.Transfer.Support

/-!
# Transferring multistep compressed history bounds to a reference verifier

DR-018 and DR-028 §7. One table pair per attacker tape and accepted file supplies
all three event bounds. Path evidence is existential; a hardness bound for an
efficient reporter would also require a charged procedure for producing its path.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedHistoryTransfer

open Circuit Protocols.IVC AdaptiveFoldGame Compression.Game
open CompressedArgument CompressedVerifiedFile CompressedOneStepLoss CompressedOneStepTransfer
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} (K : Registry e k) (c : Fin k)
  (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))

local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)

def EventBounds (wire : Wire) (budget : MachineProfile) (opening replay evidence : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let input := seedBits K.seed
    ∃ tables : (Fin (bits input.length) → Bool) → File K.statements → Table × Table,
      chance (fun t => K.OnAccepted (A input t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) ≤ opening ∧
      chance (fun t => K.OnAccepted (A input t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) ≤ replay ∧
      chance (fun t => K.OnAccepted (A input t) fun f =>
        CompressedHistoryLoss.PathEvidence K c fits covered wire f (tables t f).1 (tables t f).2) ≤ evidence

theorem transfer (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (reference : List Bool → Option (Runs (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)))
    (coverage : CompressedTransferSupport.CoversStatements K.h8 seed K.blocks K.spans reference (verifyAt K registered) c)
    (wire : Wire) (stage : StageWire (LaneIVC.types Y)) (foldCost extractCost : MachineProfile)
    {foldLoss : ℝ} (a1 : Assumption1 (LaneIVC.scheme Y) R (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) foldLoss)
    (loss : foldLoss < 1) (space : ∀ f : FoldClaim (LaneIVC.types Y),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme Y) R →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (opening replay evidence ε : ℝ)
    (events : EventBounds K c fits covered wire budget opening replay evidence)
    (total : opening + replay + evidence ≤ ε) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans (setupAt K registered) reference c budget queries ε := by
  apply CompressedTransferSupport.transfer_of_coverage K.h8 seed K.blocks K.spans (setupAt K registered) c
    budget queries ε reference (verifyAt K registered) coverage
  clear coverage reference
  unfold CompressedOpeningTransfer
  generalize hx : List.ofFn seed = bytes at registered ⊢
  cases registered
  intro bits A admitted
  obtain ⟨tables, openings, replays, certificates⟩ := events bits A admitted
  let st : Strategy (Result (v1Runs K.h8 K.seed K.blocks K.spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st, ?_⟩
  have real := CompressedHistoryLoss.bound K c fits covered wire stage foldCost extractCost a1 loss space time wf small size
    (A (seedBits K.seed)) tables
  exact real.trans (((add_le_add (add_le_add openings replays) certificates).trans total).trans
    (le_add_of_nonneg_left (ScheduledFile.prob_nonnegative st _ _)))

end ProtogaLattice.Exec.IVC.Lane.CompressedHistoryTransfer
