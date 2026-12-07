import ProtogaLattice.Implementation.Compression.Transcript.Ops

/-!
# The transcript schedule of the standard kind-15 argument

`compress/transcript.rs::tag` and `compress/verifier.rs::draws` walk these phases.
The public layout supplies the span and the witness-round count. Both commitments
have 471 bytes on every registered row of the v1 key30 schedule.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript

open CompressedArgument

open CompressedPrefix (Field)

def counts {k : ℕ} (steps : Fin k → ℕ) (span witnessVars : ℕ) : List ℕ :=
  [claimCount steps, 471, 471, k, span, witnessVars, 25] ++
  (List.replicate k [25,9]).flatten ++ List.replicate (claimCount steps) 640

def chunkWords {n : ℕ} (xs : Chunk n) : List Field :=
  (List.ofFn xs).flatMap Circuit.eElems

def namedWords (families : Fin 5 → Chunk 64) : List Field := (List.ofFn families).flatMap chunkWords

def roundOps {n width : ℕ} (message challenge : String) (rounds : Fin n → Chunk width) : List Operation :=
  (List.ofFn rounds).flatMap fun xs => [.absorb message (chunkWords xs), .squeezeE challenge 1]

def freshOps (rounds : Fin 25 → Chunk 9) : List Operation :=
  [.squeezeE "compress/alpha" 25, .squeezeE "compress/gamma" 1] ++
  roundOps "compress/fresh_round" "compress/fresh_rho" rounds

def weightDraws (claims span : ℕ) : List Operation :=
  [.squeezeE "compress/omega" 1, .squeezeE "compress/delta" 1, .squeezeE "compress/mu" 1,
   .squeezeE "compress/psi" 4, .squeezeE "compress/xi" claims, .squeezeE "compress/lambda" claims,
   .squeezeE "compress/beta" span]

def operations {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (key : Bytes) (runs : Fin k → List Field) (span : ℕ) (a : Argument steps valid) : List Operation :=
  [.absorb "compress/key" (byteWords key)] ++
  (List.ofFn fun c => Operation.absorb "compress/run" (runs c)) ++
  [.absorb "compress/W" (byteWords a.witnessCommitment.val.2.val)] ++
  (List.ofFn a.fresh).flatMap freshOps ++
  (List.ofFn fun i => Operation.absorb "compress/claim" (namedWords (a.named i))) ++
  [.squeezeF "compress/tau" 4, .absorb "compress/V" (byteWords a.inverseCommitment.val.2.val)] ++
  weightDraws (claimCount steps) span ++ roundOps "compress/round" "compress/rho" a.rounds.2 ++
  [.absorb "compress/value" (Circuit.eElems a.witnessValue), .absorb "compress/inverses" (chunkWords a.inverseValues),
   .absorb "compress/key_part" (Circuit.eElems a.keyPart), .squeezeE "compress/column" 2] ++
  roundOps "compress/key_round" "compress/zeta" a.keyRounds.2 ++
  [.absorb "compress/key_value" (Circuit.eElems a.keyValue), .squeezeF "compress/session" 4]

theorem chunkWords_length {n : ℕ} (xs : Chunk n) : (chunkWords xs).length = 2*n := by
  simp [chunkWords,List.length_flatMap,List.map_ofFn,Function.comp_def,Circuit.eElems,List.ofFn_const,List.sum_replicate,Nat.mul_comm]

theorem namedWords_length (families : Fin 5 → Chunk 64) : (namedWords families).length = 640 := by
  simp [namedWords,chunkWords_length]

theorem roundOps_pattern {n width : ℕ} (message challenge : String) (rounds : Fin n → Chunk width) :
    (roundOps message challenge rounds).map Operation.pattern =
      (List.replicate n [Duplex.absorbPattern message (2*width), (Operation.squeezeE challenge 1).pattern]).flatten := by
  simp [roundOps,List.flatMap_def,List.map_ofFn,Function.comp_def,
    Operation.pattern,chunkWords_length,List.ofFn_const]

theorem freshOps_pattern (rounds : Fin 25 → Chunk 9) : (freshOps rounds).map Operation.pattern =
    [(Operation.squeezeE "compress/alpha" 25).pattern,(Operation.squeezeE "compress/gamma" 1).pattern] ++
    (List.replicate 25 [Duplex.absorbPattern "compress/fresh_round" 18,(Operation.squeezeE "compress/fresh_rho" 1).pattern]).flatten := by
  simp [freshOps,roundOps_pattern]

theorem operations_fit {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} (key : Bytes)
    (runs : Fin k → List Field) (span : ℕ) (a : Argument steps valid)
    (claimsFit : claimCount steps < 2^32) (spanFits : span < 2^32) :
    ∀ op ∈ operations key runs span a, op.Fits := by
  simp only [operations,weightDraws,freshOps,roundOps,List.forall_mem_append,List.forall_mem_flatMap,
    List.forall_mem_cons,List.forall_mem_ofFn_iff,Operation.Fits,
    claimsFit,spanFits,forall_const,implies_true,and_true,true_and]
  norm_num

/-- Different field values and opening bytes leave the domain tag unchanged when the public
sizes, commitment sizes and both round counts agree. The data are absorbed during replay. -/
theorem tag_eq_of_sizes {k : ℕ} {steps : Fin k → ℕ} {v₁ v₂ : Bytes → Bool}
    (key₁ key₂ : Bytes) (runs₁ runs₂ : Fin k → List Field) (span witnessVars : ℕ)
    (a : Argument steps v₁) (b : Argument steps v₂)
    (key : key₁.length = key₂.length) (runs : ∀ c, (runs₁ c).length = (runs₂ c).length)
    (w : a.witnessCommitment.val.2.val.length = b.witnessCommitment.val.2.val.length)
    (v : a.inverseCommitment.val.2.val.length = b.inverseCommitment.val.2.val.length)
    (witnessRounds : a.rounds.1.val = b.rounds.1.val) (keyRounds : a.keyRounds.1.val = b.keyRounds.1.val) :
    tag (counts steps span witnessVars) (operations key₁ runs₁ span a) =
      tag (counts steps span witnessVars) (operations key₂ runs₂ span b) := by
  unfold tag
  congr 1
  simp only [operations,List.map_append,List.map_cons,List.map_nil,List.map_ofFn,List.map_flatten,
    List.flatMap_def,Function.comp_def,freshOps_pattern,roundOps_pattern,Operation.pattern,
    byteWords_length,namedWords_length,chunkWords_length,Circuit.eElems,List.length_cons,List.length_nil,
    key,runs,w,v,witnessRounds,keyRounds]

end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript
