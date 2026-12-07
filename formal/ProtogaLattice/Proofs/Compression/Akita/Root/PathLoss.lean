import ProtogaLattice.Proofs.Compression.Akita.Root.HistoryLoss
import ProtogaLattice.Proofs.Compression.History.Loss

/-!
# False histories through 64 steps with replayed Akita root weights

DR-018 and DR-028 §7. On matching openings and good outer draws, the last event
requires a certified path from that file to the encoded terminal evidence.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootPathLoss

open Circuit Protocols.IVC CompressedArgument CompressedVerifiedFile CompressedOneStepLoss
open AdaptiveFoldGame CompressedFileHistory Compression.Game AkitaRootHistoryLoss
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} (K : Registry e k) (c : Fin k)
  (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))

local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)

theorem bound (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining))
    (wire : Wire) (stage : StageWire (LaneIVC.types Y)) (foldCost extractCost : MachineProfile)
    {ε : ℝ} (a1 : Assumption1 (LaneIVC.scheme Y) R (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) ε)
    (loss : ε < 1) (space : ∀ f : FoldClaim (LaneIVC.types Y),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme Y) R →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table)
    (source : Ω → File K.statements → Source) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => Missing K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => Cancelled K f (tables t f).1 (tables t f).2 (source t f)) +
      chance (fun t => K.OnAccepted (raw t) fun f => BadReplay K f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => CompressedHistoryLoss.PathEvidence K c fits covered wire f (tables t f).1 (tables t f).2) := by
  apply bound_of_clear K remaining fixed c wf small size raw tables source
  intro t f
  dsimp only
  intro opens outside clear absent
  let o := K.outcome f (tables t f).1
  have cap : (K.statements c).steps ≤ 64 := (clear c).1.2.1
  have eqSteps : (o.1 c).steps = (K.statements c).steps := rfl
  obtain ⟨responses,result,path⟩ := from_clear K.h8 K.seed K.blocks K.spans K.setup c fits covered o
    clear stage foldCost extractCost a1 loss (fun fold lt accepted => space fold (by omega) accepted) time
  have len : responses.length ≤ (o.1 c).steps - 1 := path.length
  exact ⟨opens,outside,responses,result,path,by omega,
    path.evidence K.h8 K.seed K.blocks K.spans K.setup c fits covered o wire absent⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRootPathLoss
