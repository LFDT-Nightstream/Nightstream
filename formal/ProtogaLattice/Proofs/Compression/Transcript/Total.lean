import ProtogaLattice.Implementation.Compression.Transcript.Draws
import ProtogaLattice.Spec.Compression.Transcript.Schedule

/-!
# The kind-15 squeeze stream supplies every typed challenge

The transcript of `compress/verifier.rs::draws` uses exactly the word counts consumed by
the fresh, lookup, main, column, key and session readers.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open CompressedArgument

theorem operations_widths {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (key : Bytes) (runs : Fin k → List Word) (span : ℕ) (a : Argument steps valid) :
    (operations key runs span a).filterMap Operation.squeezeWords =
      drawWidths k (claimCount steps) span a.rounds.1.val a.keyRounds.1.val := by
  have rounds {n w : ℕ} (xs : Fin n → Chunk w) (msg draw : String) :
      (roundOps msg draw xs).filterMap Operation.squeezeWords = List.replicate n 2 := by
    rw [roundOps,List.filterMap_flatMap]
    change (List.ofFn xs).flatMap (fun _ => [2]) = _
    simp [List.flatMap_def,List.map_ofFn,Function.comp_def,List.ofFn_const]
  have fresh (xs : Fin 25 → Chunk 9) : (freshOps xs).filterMap Operation.squeezeWords = freshWidths := by
    simp [freshOps, freshWidths, Operation.squeezeWords, rounds]
  have absorbs {n : ℕ} (f : Fin n → List Word) (label : String) :
      (List.ofFn fun i => Operation.absorb label (f i)).filterMap Operation.squeezeWords = [] := by
    simp [List.filterMap_eq_nil_iff,Operation.squeezeWords]
  simp only [operations,List.filterMap_append,absorbs,List.filterMap_flatMap,fresh,
    rounds,weightDraws,List.filterMap_cons,Operation.squeezeWords,List.filterMap_nil,
    drawWidths,
    List.nil_append,List.cons_append,List.append_assoc]
  simp [List.flatMap_def,List.map_ofFn,Function.comp_def,List.ofFn_const]

/-- The typed reader succeeds on the squeeze chunks produced by this argument. -/
theorem readDraws_run {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (key : Bytes) (runs : Fin k → List Word) (span witnessVars : ℕ) (a : Argument steps valid) :
    (readDraws k (claimCount steps) span a.rounds.1.val a.keyRounds.1.val
      (run (counts steps span witnessVars) (operations key runs span a))).isSome := by
  apply readDraws_of_widths
  rw [run_lengths,operations_widths]

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
