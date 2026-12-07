import ProtogaLattice.Implementation.Folding.Lane.Computation.ReplyFork
import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-! # Programming the pre-message gamma at its exact verifier address -/

namespace ProtogaLattice.Exec.LaneGammaFork

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} [NeZero q]
variable (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
variable (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t)

def request : Op := ⟨.squeeze,labelBytes "sum/gamma",kindE :: wordBytes 4 1⟩

def before : Transcript :=
  let tr := laneStatementTranscript X.digest st
  let tr := (tr.squeeze X.toFS.oracle "sum/alpha" kindE (ℓ₀+ℓ₁) (16*(ℓ₀+ℓ₁))).2
  (tr.squeeze X.toFS.oracle "sum/beta" kindE ℓ₀ (16*ℓ₀)).2

def bytes (z : Fq2 q r) := Duplex.bytesOfElems [z.re,z.im]

def reply (z : Fq2 q r) (i : Fin 16) : UInt8 :=
  (bytes z)[i.val]'(by rw [bytes,Circuit.length_bytesOfElems]; exact i.isLt)

omit [NeZero q] in
theorem reply_bytes (z : Fq2 q r) : List.ofFn (reply z) = bytes z := by
  apply List.ext_getElem
  · rw [List.length_ofFn,bytes,Circuit.length_bytesOfElems]; rfl
  · intro i hi hj; rw [List.getElem_ofFn]; rfl

theorem challenges (hq : q ≤ 2^64) (z : Fq2 q r) :
    laneChallenges (LaneReplyFork.fork X request (before X st) (reply z)) st π = {laneChallenges X st π with γ := z} := by
  let p := before X st
  have hit : sampleE q r ((p.squeeze (LaneReplyFork.program request X.toFS.oracle p (reply z)) "sum/gamma" kindE 1 16).1) = z := by
    change sampleE q r (LaneReplyFork.program request _ p (reply z) (p ++ [request]) 16) = z
    simp only [LaneReplyFork.program,↓reduceIte,List.take_append,reply_bytes]
    exact Circuit.sampleE_take hq [z.re,z.im] rfl
  change laneChallenges (LaneReplyFork.fork X request p (reply z)) st π = _
  simp only [laneChallenges,LaneReplyFork.fork_oracle,show (LaneReplyFork.fork X request p (reply z)).digest = X.digest from rfl,
    LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "sum/alpha" _ _ _ (by decide +kernel),LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "sum/beta" _ _ _ (by decide +kernel),
    LaneReplyFork.rounds request X.toFS.oracle p (reply z) _ _ (by decide +kernel), LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "sum/lambda" _ _ _ (by decide +kernel),
    LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "fold/sigma" _ _ _ (by decide +kernel), LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "fold/delta" _ _ _ (by decide +kernel),
    LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "fold/alpha" _ _ _ (by decide +kernel),LaneReplyFork.earlier request X.toFS.oracle p _ (reply z) "fold/c" _ _ _ (by decide +kernel)]
  congr 1

end ProtogaLattice.Exec.LaneGammaFork
