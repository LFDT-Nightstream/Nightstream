import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Compression.Akita.Root.PathLoss
import ProtogaLattice.Proofs.Compression.Files.Budget
import ProtogaLattice.Proofs.Compression.History.Transfer

/-! # Kind-15 file budgets and history loss -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit ProtogaLattice.Compression.Game

open Exec.IVC CompressedOneStepLoss CompressedArgument CompressedVerifiedFile

/-- The registered kind-15 decoder determines the entire length outside the final opening payload. -/
theorem kind15_file_length {e k : ℕ} (K : Registry e k) {raw : List Bool} {f : File K.statements}
    (decoded : K.decode raw = some f) :
    raw.length = CompressedFileBudget.minimumBits (CompressedPrefix.Statement.steps ∘ K.statements) +
      f.arg.opening.2.val.length * 8 :=
  CompressedFileBudget.decoded_length K decoded

/-- When the attacker's maximum output is shorter than the outer file, no accepted file contributes loss. -/
theorem kind15_output_cutoff {e k : ℕ} (K : Registry e k) (seed : Fin 32 → UInt8)
    (registered : K.seed = List.ofFn seed) (c : Fin k) (budget : MachineProfile) (queries : ℕ)
    (short : OutputSupport.cap budget < CompressedFileBudget.minimumBits (CompressedPrefix.Statement.steps ∘ K.statements)) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries 0 :=
  CompressedFileBudget.transfer_zero K seed registered c budget queries short

/-- For every registered schedule and query budget, mean output capacity divided by the
outer file length bounds transfer loss by charging every accepted file. -/
theorem kind15_output_budget {e k : ℕ} (K : Registry e k) (seed : Fin 32 → UInt8)
    (registered : K.seed = List.ofFn seed) (c : Fin k) (budget : MachineProfile) (queries : ℕ) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries
      ((meanOutputBudget budget 256 : ℝ) / CompressedFileBudget.minimumBits (CompressedPrefix.Statement.steps ∘ K.statements)) :=
  CompressedFileBudget.transfer_mean K seed registered c budget queries

/-- For a one-step run selected from the registered batch, accepted false histories cost at most
the three probabilities below. The supplied tables may depend on the tape and the checked file. -/
theorem kind15_one_step_loss {e k : ℕ} (K : Registry e k) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars <
      Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => K.SplitCollision c f (tables t f).1) :=
  CompressedOneStepLoss.bound K c fits covered one wf small size raw tables

/-- For any accepted run, fixed-setup fold extraction with subunit loss on the stated machine
budgets gives a path of at most 63 earlier responses. Its terminal bytes certify a state-hash
collision or a Module-SIS solution when openings and replay agree on a false history. -/
theorem kind15_history_loss {e k : ℕ} (K : Registry e k) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (wire : AdaptiveFoldGame.Wire) (stage : StageWire (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))))
    (foldCost extractCost : MachineProfile)
    {ε : ℝ} (a1 : Assumption1 (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c))
      (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) ε)
    (loss : ε < 1) (space : ∀ f : FoldClaim (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)) →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars <
      Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => CompressedHistoryLoss.PathEvidence K c fits covered wire f (tables t f).1 (tables t f).2) :=
  CompressedHistoryLoss.bound K c fits covered wire stage foldCost extractCost a1 loss space time wf small size raw tables

/-- Fixed-seed transfer from one-way verifier coverage and bounds on opening disagreement,
outer replay, and existential `PathEvidence` over a shared table pair. Because the premises bound
real false histories directly, the constructed ideal strategy ignores `S.game` and `queries`. -/
theorem kind15_history_transfer {e k : ℕ} (K : Registry e k) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (reference : List Bool → Option (Runs (v1Runs K.h8 (List.ofFn seed) K.blocks K.spans)))
    (coverage : CompressedTransferSupport.CoversStatements K.h8 seed K.blocks K.spans reference
      (CompressedOneStepTransfer.verifyAt K registered) c)
    (wire : AdaptiveFoldGame.Wire) (stage : StageWire (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))))
    (foldCost extractCost : MachineProfile)
    {foldLoss : ℝ} (a1 : Assumption1 (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c))
      (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) foldLoss)
    (loss : foldLoss < 1) (space : ∀ f : FoldClaim (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)) →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars <
      Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (opening replay evidence ε : ℝ)
    (events : CompressedHistoryTransfer.EventBounds K c fits covered wire budget opening replay evidence)
    (total : opening + replay + evidence ≤ ε) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans (CompressedOneStepTransfer.setupAt K registered)
      reference c budget queries ε :=
  CompressedHistoryTransfer.transfer K c fits covered seed registered reference coverage wire stage foldCost extractCost
    a1 loss space time wf small size budget queries opening replay evidence ε events total

open CompressedOneStepTransfer in
/-- For each admitted prover, upper bounds on the three one-step events imply the original
fixed-setup transfer inequality whenever their sum fits the requested loss. -/
theorem kind15_one_step_transfer {e k : ℕ} (seed : Fin 32 → UInt8) (K : Registry e k) (c : Fin k)
    (same : K.seed = List.ofFn seed) (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars <
      Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (opening replay collision ε : ℝ)
    (events : EventBounds K c budget opening replay collision)
    (total : opening + replay + collision ≤ ε) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (setupAt K same) (verifyAt K same) c budget queries ε :=
  CompressedOneStepTransfer.transfer K c seed same fits covered one wf small size budget queries opening replay collision ε events total

/-- A single registered step satisfies the transfer inequality if each admitted prover admits
bounds on missed physical partials, cancellation at the replayed Akita weights, bad outer
draws, and the state-hash collision returned by the first split. -/
theorem kind15_akita_transfer {e k : ℕ} (K : Registry e k) (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (c : Fin k) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    (covered : (K.blocks c).FitsSpans (K.spans c)) (one : (K.statements c).steps = 1)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    (budget : MachineProfile) (queries : ℕ) (missing cancelled replay collision ε : ℝ)
    (events : AkitaRootHistoryLoss.EventBounds K c budget missing cancelled replay collision)
    (total : missing + cancelled + replay + collision ≤ ε) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries ε :=
  AkitaRootHistoryLoss.transfer K remaining fixed c seed registered fits covered one wf small size budget queries
    missing cancelled replay collision ε events total

open AkitaRootHistoryLoss in
/-- For any registered run through 64 steps, the same-file bound charges missed packed
partials, cancellation at the replayed weights, bad outer draws, and a certified path
to collision or Module-SIS evidence under the stated singleton fold budgets. -/
theorem kind15_akita_history_loss {e k : ℕ} (K : Registry e k) (c : Fin k)
    (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))
    (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (wire : AdaptiveFoldGame.Wire) (stage : StageWire (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))))
    (foldCost extractCost : MachineProfile)
    {ε : ℝ} (a1 : Assumption1 (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c))
      (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) ε)
    (loss : ε < 1) (space : ∀ f : FoldClaim (LaneIVC.types (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c))),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme (v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)))
      (v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)) →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams (CompressedPrefix.Statement.steps ∘ K.statements)))
    (small : ∀ i, 2 ^ ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars <
      Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).witness i).vars - 6 ≤
      (K.setup.layout (CompressedPrefix.Statement.steps ∘ K.statements)).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table)
    (source : Ω → File K.statements → Source) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => Missing K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => Cancelled K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => BadReplay K f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => CompressedHistoryLoss.PathEvidence K c fits covered wire f (tables t f).1 (tables t f).2) :=
  AkitaRootPathLoss.bound K c fits covered remaining fixed wire stage foldCost extractCost a1 loss space time
    wf small size raw tables source

end ProtogaLattice.Claims.Security
