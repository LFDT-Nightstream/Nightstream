import ProtogaLattice.Spec.Accumulation.Hash.Code
import ProtogaLattice.Proofs.Transcript.Code.Distance

/-!
# Reading a code on the cube keeps its words and its distance

Paper: ePrint 2025/753, Definitions 3.6 and 3.7.

* `hammingDist_cubeWord`: two words are as far apart on the cube as on their positions.
* `hasDist_cubeWord_image`, `minDist_cubeWord_image`, `relDist_cubeWord_image`: a code read on the
  cube has the distance it had.
* `LinearCode.onCube_encode`, `LinearCode.range_onCube_encode`,
  `LinearCode.mem_range_onCube_encode`, `LinearCode.onCube_encode_eq_iff`: the relation's code
  `C.onCube` encodes a message to `C`'s codeword read on the cube, and a word on the cube is one
  of its codewords exactly when it is a word of `C` on the positions.
* `LinearCode.hasDist_onCube`, `LinearCode.minDist_onCube`: its distance is `C`'s.
-/

namespace ProtogaLattice.RoK.Code

open Finset ProtogaLattice.Exec

variable {A : Type*} {ν : ℕ}

theorem cubeWord_apply (w : Fin (2 ^ ν) → A) (b : Fin ν → Bool) :
    cubeWord ν w b = w (binEquiv ν b) :=
  rfl

theorem cubeWord_symm_apply (u : (Fin ν → Bool) → A) (j : Fin (2 ^ ν)) :
    (cubeWord ν).symm u j = u ((binEquiv ν).symm j) :=
  rfl

variable [DecidableEq A]

/-- Two words differ at as many points of the cube as positions. -/
theorem hammingDist_cubeWord (u v : Fin (2 ^ ν) → A) :
    hammingDist (cubeWord ν u) (cubeWord ν v) = hammingDist u v := by
  unfold hammingDist
  exact card_equiv (binEquiv ν) fun b => by simp [cubeWord]

theorem hasDist_cubeWord_image (C : Set (Fin (2 ^ ν) → A)) (d : ℕ) :
    HasDist (cubeWord ν '' C) d ↔ HasDist C d := by
  constructor
  · intro h u hu v hv huv
    rw [← hammingDist_cubeWord]
    exact h _ ⟨u, hu, rfl⟩ _ ⟨v, hv, rfl⟩ fun he => huv ((cubeWord ν).injective he)
  · rintro h _ ⟨u, hu, rfl⟩ _ ⟨v, hv, rfl⟩ huv
    rw [hammingDist_cubeWord]
    exact h u hu v hv fun he => huv (congrArg _ he)

/-- A code read on the cube has the minimum distance it had. -/
theorem minDist_cubeWord_image (C : Set (Fin (2 ^ ν) → A)) :
    minDist (cubeWord ν '' C) = minDist C := by
  refine congrArg sInf (Set.ext fun d => ⟨?_, ?_⟩)
  · rintro ⟨_, ⟨u, hu, rfl⟩, _, ⟨v, hv, rfl⟩, huv, hd⟩
    exact ⟨u, hu, v, hv, fun he => huv (congrArg _ he), by rw [← hammingDist_cubeWord, hd]⟩
  · rintro ⟨u, hu, v, hv, huv, hd⟩
    exact ⟨_, ⟨u, hu, rfl⟩, _, ⟨v, hv, rfl⟩, fun he => huv ((cubeWord ν).injective he),
      by rw [hammingDist_cubeWord, hd]⟩

theorem relDist_cubeWord_image (C : Set (Fin (2 ^ ν) → A)) :
    relDist (cubeWord ν '' C) = relDist C := by
  rw [relDist, relDist, minDist_cubeWord_image, Fintype.card_congr (binEquiv ν)]

namespace LinearCode

variable {K : Type*} [Field K] {k : ℕ} (C : LinearCode K k (2 ^ ν))

/-- The relation's code encodes a message to the commitment's codeword, read on the cube. -/
theorem onCube_encode (m : Fin k → K) : C.onCube.encode m = cubeWord ν (C.enc m) :=
  rfl

/-- The codewords of the relation's code are the commitment's, read on the cube. -/
theorem range_onCube_encode :
    Set.range C.onCube.encode = cubeWord ν '' (C.words : Set (Fin (2 ^ ν) → K)) := by
  ext u
  constructor
  · rintro ⟨m, rfl⟩
    exact ⟨C.enc m, ⟨m, rfl⟩, rfl⟩
  · rintro ⟨_, ⟨m, rfl⟩, rfl⟩
    exact ⟨m, rfl⟩

/-- A word on the cube is a codeword of the relation's code exactly when, on the positions, it is
a word of the commitment's code. -/
theorem mem_range_onCube_encode {u : (Fin ν → Bool) → K} :
    u ∈ Set.range C.onCube.encode ↔ (cubeWord ν).symm u ∈ C.words := by
  rw [range_onCube_encode]
  constructor
  · rintro ⟨w, hw, rfl⟩
    rwa [Equiv.symm_apply_apply]
  · intro h
    exact ⟨_, h, Equiv.apply_symm_apply _ _⟩

theorem onCube_encode_eq_iff (m : Fin k → K) (u : (Fin ν → Bool) → K) :
    C.onCube.encode m = u ↔ C.enc m = (cubeWord ν).symm u := by
  rw [onCube_encode, Equiv.eq_symm_apply]

variable [DecidableEq K]

theorem hasDist_onCube (d : ℕ) :
    HasDist (Set.range C.onCube.encode) d ↔ HasDist (C.words : Set (Fin (2 ^ ν) → K)) d := by
  rw [range_onCube_encode, hasDist_cubeWord_image]

/-- The relation's code has the minimum distance of the commitment's code. -/
theorem minDist_onCube :
    minDist (Set.range C.onCube.encode) = minDist (C.words : Set (Fin (2 ^ ν) → K)) := by
  rw [range_onCube_encode, minDist_cubeWord_image]

end LinearCode

end ProtogaLattice.RoK.Code
