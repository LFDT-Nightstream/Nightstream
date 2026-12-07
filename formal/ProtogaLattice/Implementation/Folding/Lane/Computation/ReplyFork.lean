import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec

/-! # Prefix-consistent byte replies at one lane transcript request -/

namespace ProtogaLattice.Exec.LaneReplyFork

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero q]
variable (X : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)

def program {width : ℕ} (request : Op) (H : Transcript → Nat → List UInt8) (checkpoint : Transcript) (reply : Fin width → UInt8)
    (tr : Transcript) (n : Nat) : List UInt8 :=
  if tr = checkpoint ++ [request] then (List.ofFn reply ++ (H tr n).drop width).take n else H tr n

theorem program_consistent {width : ℕ} (request : Op) (H : Transcript → Nat → List UInt8) (checkpoint tr : Transcript)
    (reply : Fin width → UInt8) {m n : ℕ} (le : m ≤ n) (consistent : H tr m = (H tr n).take m) :
    program request H checkpoint reply tr m = (program request H checkpoint reply tr n).take m := by
  unfold program
  split
  · rw [List.take_take, Nat.min_eq_left le, consistent, List.drop_take]
    simp only [List.take_append, List.length_ofFn, List.take_take, Nat.min_self]
  · exact consistent

def withOracle (H : Transcript → ℕ → List UInt8) : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  ⟨Transcript, [], fun tr op => tr ++ [op], H, X.digest⟩

omit [NeZero q] in
theorem withOracle_reads (H : Transcript → ℕ → List UInt8) : (withOracle X H).toFS.oracle = H := by
  funext tr n
  suffices ∀ tr acc : Transcript, tr.foldl (fun z op => z ++ [op]) acc = acc ++ tr by
    simp only [FSHash.oracle,LaneHash.toFS,withOracle,this,List.nil_append]
  intro tr
  induction tr with
  | nil => simp
  | cons _ _ ih => intro acc; simp only [List.foldl_cons,ih,List.append_assoc,List.singleton_append]

def fork {width : ℕ} (request : Op) (checkpoint : Transcript) (reply : Fin width → UInt8) : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  withOracle X (program request X.toFS.oracle checkpoint reply)

omit [NeZero q] in
theorem fork_oracle {width : ℕ} (request : Op) (checkpoint : Transcript) (reply : Fin width → UInt8) :
    (fork X request checkpoint reply).toFS.oracle = program request X.toFS.oracle checkpoint reply :=
  withOracle_reads X _

theorem earlier {width : ℕ} (request : Op) (H : Transcript → Nat → List UInt8) (checkpoint tr : Transcript) (reply : Fin width → UInt8)
    (label : String) (sk : UInt8) (count n : Nat) (different : labelBytes label ≠ request.label) :
    tr.squeeze (program request H checkpoint reply) label sk count n = tr.squeeze H label sk count n := by
  have distinct : tr ++ [⟨.squeeze,labelBytes label,sk :: wordBytes 4 count⟩] ≠ checkpoint ++ [request] := by
    intro eq
    have last := congrArg List.getLast? eq
    simp only [List.getLast?_concat] at last
    exact different (congrArg Op.label (Option.some.inj last))
  simp only [Transcript.squeeze, program, distinct, ↓reduceIte]

theorem rounds {width : ℕ} (request : Op) (H : Transcript → Nat → List UInt8) (checkpoint : Transcript) (reply : Fin width → UInt8)
    (tr : Transcript) (messages : List (List UInt8)) (diff : labelBytes "sum/r" ≠ request.label) :
    scRounds (q := q) (r := r) (program request H checkpoint reply) "sum/round" "sum/r" tr messages =
      scRounds H "sum/round" "sum/r" tr messages := by
  induction messages generalizing tr with
  | nil => rfl
  | cons _ _ ih =>
    simp only [scRounds, earlier request H checkpoint _ reply "sum/r" _ _ _ diff, ih]

end ProtogaLattice.Exec.LaneReplyFork
