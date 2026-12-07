import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss

/-!
# Certified evidence for a false registered history

For the checked v1 file, at most 63 earlier folds remain after the decider's split.
The evidence event encodes the endpoint of a valid response path from that split (DR-018).
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedHistoryLoss

open Circuit Protocols.IVC CompressedArgument CompressedVerifiedFile CompressedOneStepLoss
open AdaptiveFoldGame CompressedFileHistory Compression.Game
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {e k : ℕ} (K : Registry e k) (c : Fin k)
  (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c)) (covered : (K.blocks c).FitsSpans (K.spans c))

local notation "app" => registered K.h8 K.blocks K.spans c fits covered
local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ K.statements)

def PathEvidence (wire : Wire) (f : File K.statements) (W V : Table) : Prop :=
  let claim := claimOf c (some (some (K.outcome f W)))
  let start := Pending.startSplit (LaneIVC.scheme Y) R (K.setup.extractOf c) claim
  K.OpeningsAgree f W V ∧ K.ReplayOutside f W V ∧
  ∃ responses result, Certified (LaneIVC.scheme Y) R claim start responses result ∧
    responses.length ≤ 63 ∧
    (let bits := terminalBytes wire K.seed app result
     collisionWins wire K.seed bits ∨ solutionWins wire K.seed bits)

/-- A1 supplies admitted singleton fold responses. The conclusion measures existence of
a certified path and makes no running-time claim for finding the path on a random tape. -/
theorem bound (wire : Wire) (stage : StageWire (LaneIVC.types Y)) (foldCost extractCost : MachineProfile)
    {ε : ℝ} (a1 : Assumption1 (LaneIVC.scheme Y) R (foldAdmitted foldCost stage) (extractorEfficient extractCost stage) ε)
    (loss : ε < 1) (space : ∀ f : FoldClaim (LaneIVC.types Y),
      f.folds < min ((K.statements c).steps - 1) 63 → f.Accepted (LaneIVC.scheme Y) R →
        (stage.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n)
    (wf : Compression.Verifier.WellFormed (K.setup.argParams ns))
    (small : ∀ i, 2 ^ ((K.setup.layout ns).witness i).vars < Params.v1Modulus)
    (size : ∀ i, ((K.setup.layout ns).witness i).vars - 6 ≤ (K.setup.layout ns).keyBlockVars)
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (tables : Ω → File K.statements → Table × Table) :
    chance (fun t => verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c (raw t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.OpeningsAgree f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => ¬ K.ReplayOutside f (tables t f).1 (tables t f).2) +
      chance (fun t => K.OnAccepted (raw t) fun f => PathEvidence K c fits covered wire f (tables t f).1 (tables t f).2) := by
  apply chance_le_three
  rintro t ⟨runs, verified, absent⟩
  obtain ⟨f, hf, rfl⟩ := Option.map_eq_some_iff.mp verified
  by_cases opens : K.OpeningsAgree f (tables t f).1 (tables t f).2
  · by_cases outside : K.ReplayOutside f (tables t f).1 (tables t f).2
    · obtain ⟨bs, _, ok⟩ := Option.bind_eq_some_iff.mp hf
      let o := K.outcome f (tables t f).1
      have clear : K.setup.Clear o :=
        witnesses K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span K.two K.key K.verifyOpening
          bs f ok wf small size (tables t f).1 (tables t f).2 (fun _ => opens) outside
      have cap : (K.statements c).steps ≤ 64 := (clear c).1.2.1
      have eqSteps : (o.1 c).steps = (K.statements c).steps := rfl
      obtain ⟨responses, result, path⟩ := from_clear K.h8 K.seed K.blocks K.spans K.setup c fits covered o
        clear stage foldCost extractCost a1 loss (fun fold lt accepted =>
          space fold (by omega) accepted) time
      have len : responses.length ≤ (o.1 c).steps - 1 := path.length
      exact Or.inr (Or.inr ⟨f, hf, opens, outside, responses, result, path, by omega,
        path.evidence K.h8 K.seed K.blocks K.spans K.setup c fits covered o wire absent⟩)
    · exact Or.inr (Or.inl ⟨f, hf, outside⟩)
  · exact Or.inl ⟨f, hf, opens⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedHistoryLoss
