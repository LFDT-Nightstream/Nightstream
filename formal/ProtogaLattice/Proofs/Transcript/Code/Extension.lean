import ProtogaLattice.Spec.Transcript.Code.Extension
import ProtogaLattice.Proofs.Transcript.Code.ReedSolomon
import ProtogaLattice.Proofs.Transcript.Code.Interleave
import Mathlib.LinearAlgebra.Dual.Lemmas

/-!
# The extension code: the lift identity, its codewords and its distance

Paper: ePrint 2025/753, Appendix D.1. Definition D.2 states two facts without proof and cites
the second: `C_K(ψ(v)) = ψ(C_F(v))`, and `δ(C_K) = δ(C_F)` ([DP25, Thm 3.2], not read at its
source). Both are proved here, for every linear code over a field `F` and every field `K` that is
an `F`-algebra. `K` need not have finite dimension over `F`.

* `extendEnc_liftWord`: **the lift identity**, `C_K(ψ(v)) = ψ(C_F(v))`. Definition D.2 states it
  for a systematic presentation. It holds for the code here with no presentation named.
* `extendEnc_unique`: the extension encoder is the only `K`-linear map with that identity.
  `extendEnc_self`: at `K = F` it is the encoder.
* `apply_extendEnc`: an `F`-linear functional of `K`, applied to each symbol of `C_K(v)`, gives
  `C_F` of the functional applied to each element of `v`.
* `extendEnc_eq_coords`: Definition D.2's formula
  `C_K(v) = φ⁻¹(C_F(φ_1(v)), …, C_F(φ_e(v)))`, for every `F`-linear isomorphism `φ : K → F^e`.
* `LinearCode.extend K C`: the extension code as a `LinearCode`. Its decoder is the inverse of an
  injective encoder, chosen classically. The extractor of the accumulation step does not use it:
  it decodes with `HashAccumulation.coordDec`, in given coordinates of `K` over `F`.
* `LinearCode.mem_extend_words_iff`: a word over `K` is a codeword of the extension code exactly
  when its `e` coordinate words are an interleaved codeword of the base code. This is the
  identification of ePrint 2025/753, Lemma D.3, on codewords.
* `LinearCode.hasDist_extend`, `LinearCode.minDist_extend`: the extension code has the distance
  of the base code.
* `ReedSolomon.encode_liftWord`, `ReedSolomon.extendEnc_encode`, `ReedSolomon.words_extend`,
  `ReedSolomon.minDist_words_extend`: the extension of the Reed-Solomon code on the points `x`
  is the Reed-Solomon code on the same points viewed in `K`, with the same systematic encoder,
  and its minimum distance is `n − k + 1`.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {F : Type*} [Field F] {K : Type*} [Field K] [Algebra F K] {k n : ℕ}

theorem liftWord_injective {ι : Type*} : Function.Injective (liftWord K (F := F) (ι := ι)) :=
  fun _ _ h => funext fun j => (algebraMap F K).injective (congrFun h j)

theorem apply_eq_sum_single (enc : (Fin k → F) →ₗ[F] (Fin n → F)) (v : Fin k → F) (j : Fin n) :
    enc v j = ∑ i, v i * enc (Pi.single i 1) j := by
  rw [LinearMap.pi_apply_eq_sum_univ enc v, Finset.sum_apply]
  refine sum_congr rfl fun i _ => ?_
  have h : (fun j => if i = j then (1 : F) else 0) = Pi.single i 1 := by
    funext j
    simp [Pi.single_apply, eq_comm]
  rw [h, Pi.smul_apply, smul_eq_mul]

theorem extendEnc_apply (enc : (Fin k → F) →ₗ[F] (Fin n → F)) (v : Fin k → K) (j : Fin n) :
    extendEnc K enc v j = ∑ i, v i * algebraMap F K (enc (Pi.single i 1) j) :=
  rfl

/-- **The lift identity** (ePrint 2025/753, Definition D.2): the extension code of the lifted
message is the lifted codeword, `C_K(ψ(v)) = ψ(C_F(v))`. -/
theorem extendEnc_liftWord (enc : (Fin k → F) →ₗ[F] (Fin n → F)) (v : Fin k → F) :
    extendEnc K enc (liftWord K v) = liftWord K (enc v) := by
  funext j
  simp only [extendEnc_apply, liftWord, apply_eq_sum_single enc v j, map_sum, map_mul]

/-- The extension encoder is the only `K`-linear map that sends each lifted message to its lifted
codeword. -/
theorem extendEnc_unique (enc : (Fin k → F) →ₗ[F] (Fin n → F))
    (g : (Fin k → K) →ₗ[K] (Fin n → K)) (hg : ∀ v, g (liftWord K v) = liftWord K (enc v)) :
    g = extendEnc K enc := by
  have hs : ∀ i : Fin k, liftWord K (Pi.single i (1 : F)) = Pi.single i (1 : K) := fun i => by
    funext j
    by_cases hj : j = i
    · simp [liftWord, hj]
    · simp [liftWord, hj]
  refine LinearMap.pi_ext' fun i => LinearMap.ext_ring ?_
  simp only [LinearMap.coe_comp, Function.comp_apply, LinearMap.coe_single]
  rw [← hs, hg, extendEnc_liftWord]

/-- Over the base field itself the extension encoder is the encoder. -/
theorem extendEnc_self (enc : (Fin k → F) →ₗ[F] (Fin n → F)) : extendEnc F enc = enc :=
  (extendEnc_unique enc enc fun _ => rfl).symm

/-- An `F`-linear functional of `K` on each symbol of `C_K(v)` is `C_F` of the functional on each
element of `v`. -/
theorem apply_extendEnc (enc : (Fin k → F) →ₗ[F] (Fin n → F)) (lam : K →ₗ[F] F)
    (v : Fin k → K) : (fun j => lam (extendEnc K enc v j)) = enc fun i => lam (v i) := by
  funext j
  rw [extendEnc_apply, apply_eq_sum_single enc _ j, map_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_comm, ← Algebra.smul_def, map_smul, smul_eq_mul, mul_comm]

/-- Definition D.2's formula, for every `F`-linear isomorphism `φ` of `K` with `F^e`:
`C_K(v) = φ⁻¹(C_F(φ_1(v)), …, C_F(φ_e(v)))`. -/
theorem extendEnc_eq_coords {e : ℕ} (enc : (Fin k → F) →ₗ[F] (Fin n → F))
    (φ : K ≃ₗ[F] (Fin e → F)) (v : Fin k → K) :
    extendEnc K enc v = fun j => φ.symm fun l => enc (fun i => φ (v i) l) j := by
  funext j
  rw [LinearEquiv.eq_symm_apply]
  funext l
  exact congrFun (apply_extendEnc enc ((LinearMap.proj l).comp φ.toLinearMap) v) j

theorem extendEnc_injective {enc : (Fin k → F) →ₗ[F] (Fin n → F)}
    (henc : Function.Injective enc) : Function.Injective (extendEnc K enc) := by
  refine (injective_iff_map_eq_zero _).mpr fun v hv => funext fun i => ?_
  refine (Module.forall_dual_apply_eq_zero_iff F (v i)).mp fun lam => ?_
  have h := apply_extendEnc enc lam v
  rw [hv] at h
  have h0 : enc (fun i => lam (v i)) = enc 0 := by
    rw [← h, map_zero]
    funext j
    exact map_zero lam
  exact congrFun (henc h0) i

namespace LinearCode

variable (K)

/-- **The extension code** of a linear code over `F` (ePrint 2025/753, Definition D.2), as a
linear code over `K` with the same message and codeword lengths. -/
noncomputable def extend (C : LinearCode F k n) : LinearCode K k n where
  enc := extendEnc K C.enc
  dec := Function.invFun (extendEnc K C.enc)
  dec_enc := Function.leftInverse_invFun
    (extendEnc_injective (Function.LeftInverse.injective C.dec_enc))

variable {K} (C : LinearCode F k n)

theorem extend_enc : (C.extend K).enc = extendEnc K C.enc :=
  rfl

/-- The lift identity for a linear code: `C_K(ψ(v)) = ψ(C_F(v))`. -/
theorem extend_enc_liftWord (v : Fin k → F) :
    (C.extend K).enc (liftWord K v) = liftWord K (C.enc v) :=
  extendEnc_liftWord C.enc v

/-- A lifted codeword of the base code is a codeword of the extension code. -/
theorem liftWord_mem_extend_words {w : Fin n → F} (hw : w ∈ C.words) :
    liftWord K w ∈ (C.extend K).words := by
  obtain ⟨v, rfl⟩ := hw
  exact ⟨liftWord K v, C.extend_enc_liftWord v⟩

/-- An `F`-linear functional on each symbol of a codeword of the extension code gives a codeword
of the base code. -/
theorem apply_mem_words (lam : K →ₗ[F] F) {u : Fin n → K} (hu : u ∈ (C.extend K).words) :
    (fun j => lam (u j)) ∈ C.words := by
  obtain ⟨v, rfl⟩ := hu
  exact ⟨fun i => lam (v i), (apply_extendEnc C.enc lam v).symm⟩

/-- A word over `K` is a codeword of the extension code exactly when its coordinate words, in any
`F`-linear isomorphism of `K` with `F^e`, are an interleaved codeword of the base code
(ePrint 2025/753, Lemma D.3, on codewords). -/
theorem mem_extend_words_iff {e : ℕ} (φ : K ≃ₗ[F] (Fin e → F)) (u : Fin n → K) :
    u ∈ (C.extend K).words ↔
      (fun j => φ (u j)) ∈ interleave (C.words : Set (Fin n → F)) e := by
  constructor
  · intro hu l
    exact C.apply_mem_words ((LinearMap.proj l).comp φ.toLinearMap) hu
  · intro hu
    choose msg hmsg using hu
    refine ⟨fun i => φ.symm fun l => msg l i, ?_⟩
    rw [extend_enc, extendEnc_eq_coords C.enc φ]
    funext j
    rw [LinearEquiv.symm_apply_eq]
    funext l
    simp only [LinearEquiv.apply_symm_apply]
    exact congrFun (hmsg l) j

variable [DecidableEq F] [DecidableEq K]

/-- The extension code has distance `d` exactly when the base code has. -/
theorem hasDist_extend (d : ℕ) :
    HasDist ((C.extend K).words : Set (Fin n → K)) d ↔ HasDist (C.words : Set (Fin n → F)) d := by
  rw [hasDist_iff_weight, hasDist_iff_weight]
  constructor
  · intro h w hw hw0
    have hn : hammingNorm (liftWord K w) = hammingNorm w :=
      hammingNorm_comp (fun _ => algebraMap F K) (fun _ => (algebraMap F K).injective)
        fun _ => map_zero _
    rw [← hn]
    exact h _ (C.liftWord_mem_extend_words hw) fun h0 =>
      hw0 (liftWord_injective (h0.trans (funext fun _ => (map_zero (algebraMap F K)).symm)))
  · intro h u hu hu0
    obtain ⟨j, hj⟩ : ∃ j, u j ≠ 0 := by
      by_contra hn
      exact hu0 (funext fun j => not_not.mp fun hj => hn ⟨j, hj⟩)
    obtain ⟨lam, hlam⟩ : ∃ lam : Module.Dual F K, lam (u j) ≠ 0 := by
      by_contra hn
      exact hj ((Module.forall_dual_apply_eq_zero_iff F (u j)).mp fun lam =>
        not_not.mp fun hl => hn ⟨lam, hl⟩)
    refine (h _ (C.apply_mem_words lam hu) fun h0 => hlam (congrFun h0 j)).trans ?_
    exact hammingNorm_comp_le_hammingNorm (fun _ => lam) fun _ => map_zero lam

/-- **The extension code has the minimum distance of the base code** (ePrint 2025/753,
Definition D.2, there cited from [DP25, Thm 3.2]). -/
theorem minDist_extend :
    minDist ((C.extend K).words : Set (Fin n → K)) = minDist (C.words : Set (Fin n → F)) := by
  by_cases hF : ∀ u ∈ (C.words : Set (Fin n → F)), ∀ v ∈ (C.words : Set (Fin n → F)), u = v
  · have hK : ∀ u ∈ ((C.extend K).words : Set (Fin n → K)),
        ∀ v ∈ ((C.extend K).words : Set (Fin n → K)), u = v := by
      intro u hu v hv
      by_contra huv
      have hd := (C.hasDist_extend (n + 1)).mpr (fun a ha b hb hab => absurd (hF a ha b hb) hab)
        u hu v hv huv
      exact absurd (hd.trans hammingDist_le_card_fintype) (by simp)
    rw [minDist_eq_zero hF, minDist_eq_zero hK]
  · push Not at hF
    obtain ⟨u, hu, v, hv, huv⟩ := hF
    refine le_antisymm ?_ ?_
    · exact le_minDist_of_hasDist ((C.hasDist_extend _).mp (hasDist_minDist _)) hu hv huv
    · exact le_minDist_of_hasDist ((C.hasDist_extend _).mpr (hasDist_minDist _))
        (C.liftWord_mem_extend_words hu) (C.liftWord_mem_extend_words hv)
        fun h => huv (liftWord_injective h)

end LinearCode

namespace ReedSolomon

variable {x : Fin n → F}

/-- The systematic encoder on the points viewed in `K`, at a lifted message, is the lifted
codeword. -/
theorem encode_liftWord (hk : k ≤ n) (m : Fin k → F) :
    encode (liftWord K x) hk (liftWord K m) = liftWord K (encode x hk m) := by
  funext j
  simp only [encode, LinearMap.coe_mk, AddHom.coe_mk, lagrangeAt, liftWord, map_sum, map_mul,
    map_prod, map_inv₀, map_sub]

/-- **The extension of a Reed-Solomon code is the Reed-Solomon code on the same points**, viewed
in `K`, with the same systematic encoder. -/
theorem extendEnc_encode (hk : k ≤ n) :
    extendEnc K (encode x hk) = encode (liftWord K x) hk :=
  (extendEnc_unique _ _ fun m => encode_liftWord hk m).symm

theorem liftWord_points_injective (hx : Function.Injective x) :
    Function.Injective (liftWord K x) :=
  fun _ _ h => hx ((algebraMap F K).injective h)

/-- The codewords of the extension of the Reed-Solomon code on `x` are the evaluations, at the
points `x` viewed in `K`, of the polynomials over `K` of degree below `k`. -/
theorem words_extend (hx : Function.Injective x) (hk : k ≤ n) :
    ((code x hx hk).extend K).words = words (liftWord K x) k := by
  rw [← range_encode (liftWord_points_injective hx) hk, ← extendEnc_encode hk]
  rfl

/-- The extension of the Reed-Solomon code has minimum distance `n − k + 1`, the distance of the
code over `F`. -/
theorem minDist_words_extend [DecidableEq F] [DecidableEq K] (hx : Function.Injective x)
    (hk0 : 0 < k) (hk : k ≤ n) :
    minDist (((code x hx hk).extend K).words : Set (Fin n → K)) = n - k + 1 := by
  rw [LinearCode.minDist_extend, words_code]
  exact minDist_words hx hk0 hk

end ReedSolomon

end ProtogaLattice.RoK.Code
