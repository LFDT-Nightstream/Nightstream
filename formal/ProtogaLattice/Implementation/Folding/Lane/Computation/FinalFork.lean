import ProtogaLattice.Implementation.Folding.Lane.Computation.ReplyFork

/-! # Replaying a v1 lane transcript with one programmed final request -/

namespace ProtogaLattice.Exec.LaneFinalFork

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w : ℕ} [NeZero q]
variable (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
variable (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t)

def request : Op := ⟨.squeeze, labelBytes "fold/c", kindC :: wordBytes 4 1⟩

def before : Transcript :=
  let H := X.toFS.oracle
  let tr := laneRoundsT X st π.roundBytes
  let tr := ((tr.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda" kindE ℓ₂ (16 * ℓ₂)).2
  let tr := ((tr.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1 40).2
  let tr := (tr.squeeze H "fold/delta" kindC 1 40).2
  ((tr.absorb "fold/F" (RqC.encodeVec π.F)).squeeze H "fold/alpha" kindC 1 40).2

theorem rounds_extend (H : Transcript → Nat → List UInt8) (tr : Transcript)
    (messages : List (List UInt8)) :
    ∃ tail, (scRounds (q := q) (r := r) H "sum/round" "sum/r" tr messages).2 = tr ++ tail := by
  induction messages generalizing tr with
  | nil => exact ⟨[], (List.append_nil _).symm⟩
  | cons m ms ih =>
    obtain ⟨tail, eq⟩ := ih (((tr.absorb "sum/round" m).squeeze H "sum/r" kindE 1 16).2)
    change ∃ _, (scRounds (q := q) (r := r) H "sum/round" "sum/r" _ ms).2 = _
    simp only [Transcript.squeeze] at eq
    rw [eq]
    simp only [Transcript.absorb, List.append_assoc]
    exact ⟨_,rfl⟩

theorem statement_frames (suffix : Transcript) :
    (((before X st π ++ suffix).take 4).map Op.payload) =
      [st.pp, wordBytes 8 st.index, X.digest st.acc, RqC.encodeVec st.fresh] := by
  unfold before laneRoundsT
  simp only [Transcript.squeeze, Transcript.absorb]
  rw [(rounds_extend X.toFS.oracle _ π.roundBytes (q := q) (r := r)).choose_spec]
  simp only [List.append_assoc]
  generalize ((rounds_extend (q := q) (r := r) X.toFS.oracle _ π.roundBytes).choose) = rest
  simp only [laneStatementTranscript,laneStatementAbsorbs,List.foldl_append,List.foldl_cons,
    List.foldl_nil,Transcript.absorb]
  split <;> rfl

def program (H : Transcript → Nat → List UInt8) (checkpoint : Transcript) (reply : Fin 40 → UInt8)
    (tr : Transcript) (n : Nat) : List UInt8 :=
  LaneReplyFork.program request H checkpoint reply tr n

theorem program_consistent (H : Transcript → Nat → List UInt8) (checkpoint tr : Transcript)
    (reply : Fin 40 → UInt8) {m n : ℕ} (le : m ≤ n) (consistent : H tr m = (H tr n).take m) :
    program H checkpoint reply tr m = (program H checkpoint reply tr n).take m :=
  LaneReplyFork.program_consistent request H checkpoint tr reply le consistent

def fork (checkpoint : Transcript) (reply : Fin 40 → UInt8) : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  LaneReplyFork.fork X request checkpoint reply

omit [NeZero q] in
theorem fork_oracle (checkpoint : Transcript) (reply : Fin 40 → UInt8) :
    (fork X checkpoint reply).toFS.oracle = program X.toFS.oracle checkpoint reply :=
  LaneReplyFork.fork_oracle X request checkpoint reply

theorem earlier (H : Transcript → Nat → List UInt8) (checkpoint tr : Transcript) (reply : Fin 40 → UInt8)
    (label : String) (sk : UInt8) (count n : Nat) (different : labelBytes label ≠ request.label) :
    tr.squeeze (program H checkpoint reply) label sk count n = tr.squeeze H label sk count n :=
  LaneReplyFork.earlier request H checkpoint tr reply label sk count n different

theorem rounds (H : Transcript → Nat → List UInt8) (checkpoint : Transcript) (reply : Fin 40 → UInt8)
    (tr : Transcript) (messages : List (List UInt8)) :
    scRounds (q := q) (r := r) (program H checkpoint reply) "sum/round" "sum/r" tr messages =
      scRounds H "sum/round" "sum/r" tr messages :=
  LaneReplyFork.rounds request H checkpoint reply tr messages (by decide +kernel)

theorem challenges (reply : Fin 40 → UInt8) :
    laneChallenges (fork X (before X st π) reply) st π =
      {laneChallenges X st π with c := sampleChallenge q N (List.ofFn reply)} := by
  let p := before X st π
  change laneChallenges (fork X p reply) st π = _
  simp only [laneChallenges, fork_oracle, show (fork X p reply).digest = X.digest from rfl,
    earlier X.toFS.oracle p _ reply "sum/alpha" _ _ _ (by decide +kernel), earlier X.toFS.oracle p _ reply "sum/beta" _ _ _ (by decide +kernel),
    earlier X.toFS.oracle p _ reply "sum/gamma" _ _ _ (by decide +kernel), rounds X.toFS.oracle p reply,
    earlier X.toFS.oracle p _ reply "sum/lambda" _ _ _ (by decide +kernel), earlier X.toFS.oracle p _ reply "fold/sigma" _ _ _ (by decide +kernel),
    earlier X.toFS.oracle p _ reply "fold/delta" _ _ _ (by decide +kernel), earlier X.toFS.oracle p _ reply "fold/alpha" _ _ _ (by decide +kernel)]
  have final : (p.squeeze (program X.toFS.oracle p reply) "fold/c" kindC 1 40).1 = List.ofFn reply := by
    simp [Transcript.squeeze, program, LaneReplyFork.program, request]
  exact congrArg (fun c => {laneChallenges X st π with c := sampleChallenge q N c}) final

end ProtogaLattice.Exec.LaneFinalFork
