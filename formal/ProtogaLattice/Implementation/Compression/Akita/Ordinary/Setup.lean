import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Child
import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Root
import ProtogaLattice.Implementation.Compression.Akita.Setup.QueryPlan
import ProtogaLattice.Proofs.Compression.Akita.Setup.QueryTable
import ProtogaLattice.Proofs.Compression.Akita.StageThree.Soundness

/-!
# Registered setup query and recursive child opening

Akita d50f700 `stages/stage3.rs::verify_stage3` selects one lifted-power query.
Its Boolean table depends on the registered layout and values already available at
the end of Stage 2. The first recursive child batches the resulting setup opening
with the prior witness opening before handing its remaining proof to the caller.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaOrdinarySetup

open CompressedArgument CompressedTranscript Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Next := Key → (ℕ × ℕ) → AkitaOrdinaryChild.Checkpoint → Bool

def suffix (next : Next) (key : Key) (row : ℕ × ℕ) (s : AkitaSuccessor.Checkpoint)
    (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) : AkitaOrdinaryRoot.Suffix where
  queryWeight := AkitaSetupQueryPlan.weight row s.alpha t.tau1 two.point
  verifyChild := AkitaOrdinaryChild.verify (next key row) row s two

def prepare (next : Next) : AkitaOrdinaryRoot.Prepare :=
  fun key row _ _ _ _ s t _ _ _ two => suffix next key row s t two

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaOrdinaryRoot.verify (prepare next)

theorem fixed_weight {row : ℕ × ℕ} {alpha w : E} {tau1 two three : List E}
    {g : AkitaSetupQuery.Geometry} {roles : List AkitaSetupQuery.Role}
    (plan : AkitaSetupQueryPlan.prepare row tau1 = some (g,roles))
    (query : AkitaSetupQueryPlan.weight row alpha tau1 two three = some w) :
    w = mle three (AkitaSetupQuery.flatTable g roles alpha two) := by
  unfold AkitaSetupQueryPlan.weight at query
  rw [plan] at query
  change (do
    guard (three.length = g.setupBits + g.setupIndexBits)
    AkitaSetupQuery.weight g roles alpha two three) = some w at query
  obtain ⟨_,_,eval⟩ := Option.bind_eq_some_iff.mp query
  exact AkitaSetupQuery.weight_eq_mle g roles alpha two three w eval

theorem setup_binding (prefixTable : ℕ → E) (key : Key) (row : ℕ × ℕ)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (c : AkitaStageThree.Checkpoint) (g : AkitaSetupQuery.Geometry) (roles : List AkitaSetupQuery.Role)
    (plan : AkitaSetupQueryPlan.prepare row t.tau1 = some (g,roles))
    (checked : AkitaStageThree.checked (AkitaSetupQueryPlan.weight row s.alpha t.tau1 two.point) key row two = some c)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i =>
      prefixTable i * AkitaSetupQuery.flatTable g roles s.alpha two.point i) :
    AkitaStageThreeSoundness.Repairs ![prefixTable,AkitaSetupQuery.flatTable g roles s.alpha two.point]
      c.selected.slot.rounds c.steps [] c.setupClaim ∨ c.prefixEval ≠ mle c.point prefixTable := by
  let tables : AkitaStageThreeSoundness.Tables := ![prefixTable,AkitaSetupQuery.flatTable g roles s.alpha two.point]
  obtain hit | bad | mismatch := AkitaStageThreeSoundness.checked_claim tables _ _ _ _ _ checked wrong
  · exact Or.inl hit
  · exact Or.inr bad
  · obtain ⟨_,w,query,_⟩ := (AkitaStageThree.checked_iff ..).mp checked
    exact False.elim (mismatch (query.trans (congrArg some (fixed_weight plan query))))

theorem child_openings (next : Next) (key : Key) (row : ℕ × ℕ) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (suffix next key row s t two) key row d s t two = some value) :
    ∃ three child registry, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some child ∧ next key row child = true ∧
      AkitaStageThree.registryCodec.encode registry = key.setupPrefixes.2.val ∧
      child.groups.relationCommitments = (s.payload,three.selected.slot.commitment registry) ∧
      child.groups.messages = three.point ++ two.point ++ [three.prefixEval,two.witness] ∧
      child.target = child.weights.1*three.prefixEval + child.weights.2*two.witness ∧
      AkitaRelationMatrix.weight row d s.alpha t.tau1 two.point three.setupClaim = some value := by
  obtain ⟨three,_,read,_,_,accept,weight⟩ := (AkitaOrdinaryRoot.matrix_iff ..).mp resolved
  obtain ⟨child,childRead,continued⟩ := (AkitaOrdinaryChild.verify_iff ..).mp accept
  obtain ⟨registry,bytes,order,msgs,target⟩ := AkitaOrdinaryChild.linked key row s two three child read childRead
  exact ⟨three,child,registry,read,childRead,continued,bytes,order,msgs,target,weight⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaOrdinarySetup
