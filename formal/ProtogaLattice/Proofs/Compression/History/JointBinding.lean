import ProtogaLattice.Proofs.Compression.History.JointKnowledge
import ProtogaLattice.Proofs.History.Extraction.Fold.Binding

/-! # DR-038. Comparing certified extractions at a fixed registered lane prefix -/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit CompressedOneStepLoss Protocols.IVC CompressedArgument CompressedVerifiedFile
  AdaptiveFoldGame CompressedFileHistory Compression.Game

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
set_option maxRecDepth 8000

variable {e k : ℕ} (K : Registry e k) (c : Fin k)
local notation "X" => v1Runs K.h8 K.seed K.blocks K.spans
local notation "Y" => v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c)
local notation "schemeOf" => LaneIVC.scheme Y
local notation "R" => v1LaneRelations K.h8 K.seed (K.blocks c) (K.spans c)

noncomputable def splitPair (o : Outcome X) : FoldResponse :=
  .inl (K.setup.runningWitness o c, K.setup.freshWitness o c)

def Replay (o : Outcome X) (xs : List FoldResponse) (r : Extraction (LaneIVC.types Y)) : Prop :=
  let cl := claimOf c (some (some o))
  Certified schemeOf R cl (Pending.startSplit schemeOf R (K.setup.extractOf c) cl) xs r

theorem split_binding (fits : V1LaneFits K.h8 (K.blocks c) (K.spans c))
    {o p : Outcome X} (left : K.setup.Clear o) (right : K.setup.Clear p)
    (same : o.1 c = p.1 c) {xs ys : List FoldResponse} {r t : Extraction (LaneIVC.types Y)}
    (hx : Replay K c o xs r) (hy : Replay K c p ys t) :
    ((splitPair K c o :: xs) = (splitPair K c p :: ys) ∧ r = t) ∨
      (R).breaks (firstDifference (splitPair K c o :: xs) (splitPair K c p :: ys)) := by
  let a : Application := ⟨e, K.h8, K.blocks c, K.spans c, fits⟩
  have opens {out : Outcome X} (ok : K.setup.Clear out) :
      (R).running ((out.1 c).steps - 1) (out.1 c).running (K.setup.runningWitness out c) ∧
      (R).fresh (out.1 c).fresh (K.setup.freshWitness out c) := by
    have accepted := CompressSetup.accepts_extract (S := K.setup) (c := c)
      (v1LaneLayout K.h8 K.seed (K.blocks c) (K.spans c))
      v1LaneGamma (v1LaneGamma_ge K.h8 K.seed (K.blocks c) (K.spans c))
      1 Params.v1.chainMSIS le_rfl ok
    exact accepted.2.2
  have l := opens left
  have h := opens right
  rw [same] at l
  rcases compare_openings a K.seed l.1 h.1 l.2 h.2 rfl rfl xs ys with ⟨u,v,d⟩ | bad
  · have start : Pending.startSplit schemeOf R (K.setup.extractOf c) (claimOf c (some (some o))) =
        Pending.startSplit schemeOf R (K.setup.extractOf c) (claimOf c (some (some p))) := by
      simp only [claimOf, RunProof.claim, Pending.startSplit, CompressSetup.extractOf, same, u, v]
    have valid := hx.responsesValid
    have replay := hx.replay
    rw [start] at valid replay
    rw [splitPair, splitPair, d]
    rw [u, v]
    exact (replay_binding a K.seed valid hy.responsesValid replay hy.replay).imp_left
      fun ⟨eqs, eqr⟩ => ⟨congrArg (List.cons _) eqs, eqr⟩
  · exact Or.inr bad

end ProtogaLattice.Exec.IVC.Lane.JointHistory
