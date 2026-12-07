import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Setup
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Fold

/-! # First recursive fold response after the ordinary root

Akita d50f700, `fold/suffix.rs::prepare_fold_replay` and `fold/mod.rs::verify_fold`.
The continuation receives the replayed batch statement, generated group challenges,
and unread proof after the child response and work nonces.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveOpening

open CompressedArgument CompressedTranscript

abbrev Next := Key → (ℕ × ℕ) → AkitaOrdinaryChild.Checkpoint → AkitaRecursiveFold.Checkpoint → Bool

def afterBatch (next : Next) : AkitaOrdinarySetup.Next :=
  fun key row batch => (AkitaRecursiveFold.child row batch).any (next key row batch)

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaOrdinarySetup.verify (afterBatch next)

theorem child_response (next : Next) (key : Key) (row : ℕ × ℕ) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (afterBatch next) key row s t two)
      key row d s t two = some value) :
    ∃ three batch response levels level, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveFold.schedule row = some levels ∧ levels[0]? = some level ∧
      response.draws.map AkitaRecursiveFold.Drawn.group = level.groups ∧
      batch.remaining = AkitaFoldResponseNonce.leb 3 response.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 response.workNonce ++ response.remaining) ∧
      AkitaRingSwitch.workPasses level.workBits (AkitaRecursiveFold.afterWork ⟨batch.state,0⟩
        response.responseNonce response.workNonce) = true ∧ next key row batch response = true := by
  obtain ⟨three,batch,_,setup,child,cont,_⟩ := AkitaOrdinarySetup.child_openings _ key row d s t two value resolved
  change (AkitaRecursiveFold.child row batch).any (next key row batch) = true at cont
  cases found : AkitaRecursiveFold.child row batch with
  | none => simp [found] at cont
  | some out =>
    obtain ⟨levels,level,selected,first,groups,bytes,work⟩ :=
      AkitaRecursiveFold.selected_response row 0 ⟨batch.state,0⟩ batch.remaining out found
    exact ⟨three,batch,out,levels,level,setup,child,found,selected,first,groups,bytes,work,
      by simpa [found] using cont⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveOpening
