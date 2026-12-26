import ProtogaLattice.Proofs.Accumulation.Hash.Fields
import Mathlib.Algebra.Polynomial.Roots

/-!
# The claims on a codeword as linear forms in its message

Paper: ePrint 2025/753, Definitions 3.6 and 5.6. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 2.

An accumulator's relation (`Spec.Accumulation.Hash.Relation`) asks `û(α) = µ` of the codeword
`u = Enc(w)`, and the spot-check decider (`Spec.Accumulation.Hash.SpotDecider`) asks symbols of
`Enc(w)` at opened positions. Both are linear in `w`, so a commitment to `w` with a linear
opening discharges them. This file gives the weights.

## The weights, and which vector they belong to

The library's Reed-Solomon encoder is systematic (`ReedSolomon.encode`,
`ReedSolomon.decode_encode`): the message `w` is the codeword's first `k` symbols, and the
codeword is the evaluations of the interpolant `p_w` of degree below `k`. On the points
`x_i = g^i`, with bit `a` of a position weighing `2^a` (`binEquiv`):

* **The product form belongs to the coefficients, not to the message.**
  `powerWeight g α m = ∏_a (1 − α_a + α_a · g^(m · 2^a))` is the multilinear extension at `α` of
  the word `i ↦ (g^i)^m` (`mleVal_geomPowers`). So for a polynomial `p` of degree below `k`, the
  extension of its evaluations is `∑_m p_m · powerWeight g α m` (`mleVal_eval_geomPoints`), and
  for the code `û(α) = ∑_m (p_w)_m · powerWeight g α m` (`mleVal_rsEncode_coeffs`).
* **For the message the weights are the product form through the Lagrange basis.**
  `rsEvalWeight g k α j = ∑_m (L_j)_m · powerWeight g α m`, with `L_j` the Lagrange basis
  polynomial of the first `k` points, and `û(α) = ∑_j w_j · rsEvalWeight g k α j`
  (`mleVal_rsEncode_eq_sum`, `mleVal_extend_rsEncode_eq_sum` for the two-field code).
* `productForm_ne_systematic`: for `k ≥ 2` the product form on the message itself is false. At
  `α = 0` the extension is the first symbol `w_0`, and the product form gives `∑_j w_j`.
* `rsEncode_eval`: the message of a polynomial's codeword is its first `k` evaluations, so the
  two vectors determine each other.

For any linear code the weights are the extensions of the unit messages' codewords
(`evalWeights`, `mleVal_encode_eq_sum`), and a symbol is the form with the unit codewords'
symbols (`symbolWeights`, `encode_apply_eq_sum`).

## One linear form for many

* `batchWeights c g`, `batchTarget c s`: the claims `⟨w, g_i⟩ = s_i` with the powers of `c`.
* `sum_batchWeights_of_forall`: the batched claim holds when every claim does.
* `card_batch_bad_le`: when some claim fails, at most `t − 1` challenges of a subfield `E` make
  the batched claim hold. `batch_bad_density_le` is the same as a fraction of `E`.
* `spotWeights`, `sum_spotWeights_of_symbols`, `card_spot_bad_le`: the spot check's `t` symbols.
* `closeWeights`, `sum_closeWeights_of_claims`, `card_close_bad_le`: the evaluation claim and
  the `t` symbols as one form, with at most `t` bad challenges.
* `spot_coeffs_eq_sum`: for the coefficients, the batched symbols have the weights
  `∑_i c^i · (g^(p_i))^m`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {k ν : ℕ}

/-! ## Any linear code -/

/-- The multilinear extension is linear in the word. -/
theorem mleVal_sum_mul {ι : Type*} (s : Finset ι) (c : ι → K) (u : ι → (Fin ν → Bool) → K)
    (α : Fin ν → K) :
    mleVal (fun b => ∑ i ∈ s, c i * u i b) α = ∑ i ∈ s, c i * mleVal (u i) α := by
  simp only [mleVal, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun b _ => by ring

/-- A symbol of a codeword is linear in the message, with the unit codewords' symbols. -/
theorem encode_apply_eq_sum (C : LinearCode K k ν) (w : Fin k → K) (b : Fin ν → Bool) :
    C.encode w b = ∑ j, w j * C.encode (Pi.single j 1) b := by
  rw [LinearMap.pi_apply_eq_sum_univ C.encode w, Finset.sum_apply]
  refine sum_congr rfl fun i _ => ?_
  have h : (fun j => if i = j then (1 : K) else 0) = Pi.single i 1 := by
    funext j
    simp [Pi.single_apply, eq_comm]
  rw [h, Pi.smul_apply, smul_eq_mul]

/-- **The weights of the evaluation claim**: the extensions at `α` of the unit messages'
codewords. -/
def evalWeights (C : LinearCode K k ν) (α : Fin ν → K) (j : Fin k) : K :=
  mleVal (C.encode (Pi.single j 1)) α

/-- The weights of one symbol: the unit messages' codewords at the position. -/
def symbolWeights (C : LinearCode K k ν) (b : Fin ν → Bool) (j : Fin k) : K :=
  C.encode (Pi.single j 1) b

/-- **The evaluation claim is a linear form in the message.** -/
theorem mleVal_encode_eq_sum (C : LinearCode K k ν) (w : Fin k → K) (α : Fin ν → K) :
    mleVal (C.encode w) α = ∑ j, w j * evalWeights C α j := by
  rw [show C.encode w = fun b => ∑ j ∈ univ, w j * C.encode (Pi.single j 1) b from
    funext fun b => encode_apply_eq_sum C w b, mleVal_sum_mul]
  rfl

/-! ## Geometric points: the product form -/

/-- `∏_a (1 − α_a + α_a · g^(m · 2^a))`. -/
def powerWeight (g : K) (α : Fin ν → K) (m : ℕ) : K :=
  ∏ a : Fin ν, (1 - α a + α a * g ^ (m * 2 ^ (a : ℕ)))

/-- **The product form is the extension of a power.** On the points `g^i`, the word of the
monomial `X^m` has the multilinear extension `powerWeight g α m`. -/
theorem mleVal_geomPowers (g : K) (α : Fin ν → K) (m : ℕ) :
    mleVal (cubeWord ν fun i : Fin (2 ^ ν) => (g ^ (i : ℕ)) ^ m) α = powerWeight g α m := by
  have hterm : ∀ b : Fin ν → Bool,
      eqVal (cube b) α * (cubeWord ν fun i : Fin (2 ^ ν) => (g ^ (i : ℕ)) ^ m) b =
        ∏ a, (if b a then α a * g ^ (m * 2 ^ (a : ℕ)) else 1 - α a) := fun b => by
    rw [eqVal_cube, cubeWord_apply, val_binEquiv, ← pow_mul, mul_comm _ m, mul_sum,
      ← prod_pow_eq_pow_sum, ← prod_mul_distrib]
    refine prod_congr rfl fun a _ => ?_
    cases b a <;> simp
  rw [mleVal, sum_congr rfl fun b _ => hterm b, powerWeight]
  have hsum : ∀ a : Fin ν, (1 - α a + α a * g ^ (m * 2 ^ (a : ℕ))) =
      ∑ x : Bool, (if x then α a * g ^ (m * 2 ^ (a : ℕ)) else 1 - α a) := fun a => by
    rw [Fintype.sum_bool]
    simp [add_comm]
  rw [prod_congr rfl fun a _ => hsum a, Finset.prod_univ_sum]
  simp only [Fintype.piFinset_univ]

theorem eval_eq_sum_range_of_degree_lt {p : K[X]} (hp : p.degree < k) (y : K) :
    p.eval y = ∑ m ∈ range k, p.coeff m * y ^ m := by
  rcases eq_or_ne p 0 with rfl | h0
  · simp
  · exact eval_eq_sum_range' ((natDegree_lt_iff_degree_lt h0).mpr hp) y

/-- **The evaluations of a polynomial of degree below `k`** on the points `g^i` have the
multilinear extension `∑_m p_m · powerWeight g α m`: the product form, on the coefficients. -/
theorem mleVal_eval_geomPoints (g : K) {p : K[X]} (hp : p.degree < k) (α : Fin ν → K) :
    mleVal (cubeWord ν fun i : Fin (2 ^ ν) => p.eval (g ^ (i : ℕ))) α =
      ∑ m ∈ range k, p.coeff m * powerWeight g α m := by
  rw [show (cubeWord ν fun i : Fin (2 ^ ν) => p.eval (g ^ (i : ℕ))) = fun b =>
      ∑ m ∈ range k, p.coeff m * (cubeWord ν fun i : Fin (2 ^ ν) => (g ^ (i : ℕ)) ^ m) b from
    funext fun b => eval_eq_sum_range_of_degree_lt hp _, mleVal_sum_mul]
  exact sum_congr rfl fun m _ => by rw [mleVal_geomPowers]

/-! ## The Reed-Solomon code on geometric points -/

section ReedSolomon

open ReedSolomon

variable (g : K)

theorem geomPoints_injOn (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) :
    Set.InjOn (geomPoints g k) (univ : Finset (Fin k)) := fun _ _ _ _ hab =>
  Fin.castLE_injective hk (hx hab)

/-- The interpolant of a message: the polynomial of degree below `k` whose values at the first
`k` points are the message. -/
noncomputable def rsPoly (w : Fin k → K) : K[X] :=
  Lagrange.interpolate univ (geomPoints g k) w

theorem degree_rsPoly_lt (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) (w : Fin k → K) :
    (rsPoly g w).degree < k := by
  have h := Lagrange.degree_interpolate_lt w (geomPoints_injOn g hk hx)
  rwa [card_univ, Fintype.card_fin] at h

/-- The codeword of a message is the evaluations of its interpolant. -/
theorem rsEncode_eq_eval (hk : k ≤ 2 ^ ν) (w : Fin k → K) (i : Fin (2 ^ ν)) :
    encode (geomPoints g (2 ^ ν)) hk w i = (rsPoly g w).eval (g ^ (i : ℕ)) :=
  encode_apply hk w i

/-- **The message of a polynomial's codeword is its first `k` evaluations.** -/
theorem rsEncode_eval (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) {p : K[X]}
    (hp : p.degree < k) :
    encode (geomPoints g (2 ^ ν)) hk (fun s : Fin k => p.eval (g ^ (s : ℕ))) =
      fun i : Fin (2 ^ ν) => p.eval (g ^ (i : ℕ)) := by
  funext i
  rw [rsEncode_eq_eval, rsPoly]
  exact congrArg (eval (g ^ (i : ℕ))) (Lagrange.eq_interpolate_of_eval_eq
    (fun s : Fin k => p.eval (g ^ (s : ℕ))) (geomPoints_injOn g hk hx)
    (by rwa [card_univ, Fintype.card_fin]) fun _ _ => rfl).symm

/-- **On the coefficients of the interpolant the product form holds.** -/
theorem mleVal_rsEncode_coeffs (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) (w : Fin k → K)
    (α : Fin ν → K) :
    mleVal ((code (geomPoints g (2 ^ ν)) hx hk).onCube.encode w) α =
      ∑ m ∈ range k, (rsPoly g w).coeff m * powerWeight g α m := by
  rw [LinearCode.onCube_encode, ← mleVal_eval_geomPoints g (degree_rsPoly_lt g hk hx w) α]
  exact congrArg (fun u => mleVal (cubeWord ν u) α) (funext fun i => rsEncode_eq_eval g hk w i)

/-- **The weights of the evaluation claim on the message**: the product form through the
Lagrange basis of the first `k` points. -/
noncomputable def rsEvalWeight (α : Fin ν → K) (j : Fin k) : K :=
  ∑ m ∈ range k, (Lagrange.basis univ (geomPoints g k) j).coeff m * powerWeight g α m

theorem coeff_rsPoly (w : Fin k → K) (m : ℕ) :
    (rsPoly g w).coeff m = ∑ j, w j * (Lagrange.basis univ (geomPoints g k) j).coeff m := by
  rw [rsPoly, Lagrange.interpolate_apply, finsetSum_coeff]
  exact sum_congr rfl fun j _ => coeff_C_mul _

/-- **The evaluation claim on a Reed-Solomon codeword is a linear form in the message**, with
the weights `rsEvalWeight`. -/
theorem mleVal_rsEncode_eq_sum (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) (w : Fin k → K)
    (α : Fin ν → K) :
    mleVal ((code (geomPoints g (2 ^ ν)) hx hk).onCube.encode w) α =
      ∑ j, w j * rsEvalWeight g α j := by
  rw [mleVal_rsEncode_coeffs g hk hx]
  simp only [coeff_rsPoly, rsEvalWeight, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun m _ => by ring

/-- The evaluation claim as a claim on the message. -/
theorem evalClaim_iff_sum (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν))) (w : Fin k → K)
    (α : Fin ν → K) (μ : K) :
    mleVal ((code (geomPoints g (2 ^ ν)) hx hk).onCube.encode w) α = μ ↔
      ∑ j, w j * rsEvalWeight g α j = μ := by
  rw [mleVal_rsEncode_eq_sum g hk hx]

theorem powerWeight_zero (m : ℕ) : powerWeight g (0 : Fin ν → K) m = 1 := by
  simp [powerWeight]

/-- **The product form is not the message's weights.** For `k ≥ 2`, the extension at `α = 0` of
the codeword of the second unit message is its first symbol `0`, and the product form on the
message gives `1`. -/
theorem productForm_ne_systematic (hk : k ≤ 2 ^ ν) (hx : Function.Injective (geomPoints g (2 ^ ν)))
    (hk2 : 2 ≤ k) :
    ∃ w : Fin k → K, mleVal ((code (geomPoints g (2 ^ ν)) hx hk).onCube.encode w) 0 ≠
      ∑ j, w j * powerWeight g (0 : Fin ν → K) (j : ℕ) := by
  refine ⟨Pi.single ⟨1, by omega⟩ 1, ?_⟩
  have hcube : (0 : Fin ν → K) = cube fun _ => false := funext fun _ => by simp [cube]
  have hpos : binEquiv ν (fun _ => false) = Fin.castLE hk ⟨0, by omega⟩ :=
    Fin.ext (by rw [val_binEquiv]; simp)
  have hsym := congrFun (decode_encode hx hk (Pi.single (⟨1, by omega⟩ : Fin k) (1 : K)))
    ⟨0, by omega⟩
  rw [decode] at hsym
  have hlhs : mleVal ((code (geomPoints g (2 ^ ν)) hx hk).onCube.encode
      (Pi.single ⟨1, by omega⟩ 1)) 0 = 0 := by
    rw [hcube, mleVal_cube, LinearCode.onCube_encode, cubeWord_apply, hpos]
    exact hsym.trans (by simp [Fin.ext_iff])
  rw [hlhs]
  simp only [powerWeight_zero, mul_one, sum_pi_single', mem_univ, ite_true]
  exact zero_ne_one

end ReedSolomon

/-- **The two-field code**: the extension to `K` of the Reed-Solomon code over `F` on the points
`g^i` has the evaluation claim `∑_j w_j · rsEvalWeight (g in K) α j` of a message over `K`. -/
theorem mleVal_extend_rsEncode_eq_sum (g : F) (hk : k ≤ 2 ^ ν)
    (hx : Function.Injective (ReedSolomon.geomPoints g (2 ^ ν))) (w : Fin k → K)
    (α : Fin ν → K) :
    mleVal (((ReedSolomon.code (ReedSolomon.geomPoints g (2 ^ ν)) hx hk).extend K).onCube.encode
      w) α = ∑ j, w j * rsEvalWeight (algebraMap F K g) α j := by
  have hlift : liftWord K (ReedSolomon.geomPoints g (2 ^ ν)) =
      ReedSolomon.geomPoints (algebraMap F K g) (2 ^ ν) :=
    funext fun i => map_pow (algebraMap F K) g i
  have hx' : Function.Injective (ReedSolomon.geomPoints (algebraMap F K g) (2 ^ ν)) :=
    hlift ▸ ReedSolomon.liftWord_points_injective hx
  rw [← mleVal_rsEncode_eq_sum (algebraMap F K g) hk hx' w α, LinearCode.onCube_encode,
    LinearCode.onCube_encode]
  refine congrArg (fun u => mleVal (cubeWord ν u) α) ?_
  show extendEnc K (ReedSolomon.encode (ReedSolomon.geomPoints g (2 ^ ν)) hk) w = _
  rw [ReedSolomon.extendEnc_encode, hlift]
  rfl

/-! ## One linear form for many -/

section Batch

variable {t : ℕ}

/-- The weights of the claims `⟨w, g_i⟩ = s_i` batched with the powers of `c`. -/
def batchWeights (c : K) (g : Fin t → Fin k → K) (j : Fin k) : K :=
  ∑ i : Fin t, c ^ (i : ℕ) * g i j

/-- The target of the batched claim. -/
def batchTarget (c : K) (s : Fin t → K) : K :=
  ∑ i : Fin t, c ^ (i : ℕ) * s i

theorem sum_batchWeights (w : Fin k → K) (c : K) (g : Fin t → Fin k → K) :
    ∑ j, w j * batchWeights c g j = ∑ i : Fin t, c ^ (i : ℕ) * ∑ j, w j * g i j := by
  simp only [batchWeights, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

/-- **Completeness of the batch**: when every claim holds, the batched claim holds at every
challenge. -/
theorem sum_batchWeights_of_forall {w : Fin k → K} {g : Fin t → Fin k → K} {s : Fin t → K}
    (h : ∀ i, ∑ j, w j * g i j = s i) (c : K) :
    ∑ j, w j * batchWeights c g j = batchTarget c s := by
  rw [sum_batchWeights, batchTarget]
  exact sum_congr rfl fun i _ => by rw [h i]

variable {E : Type*} [Field E] [Fintype E] [Algebra E K]

open Classical in
/-- The challenges of `E` at which the batched claim holds. -/
noncomputable def batchHolds (w : Fin k → K) (g : Fin t → Fin k → K) (s : Fin t → K) :
    Finset E :=
  univ.filter fun c =>
    ∑ j, w j * batchWeights (algebraMap E K c) g j = batchTarget (algebraMap E K c) s

/-- **Soundness of the batch**: when some claim fails, the batched claim holds at no more than
`t − 1` challenges of the subfield `E`. -/
theorem card_batch_bad_le {w : Fin k → K} {g : Fin t → Fin k → K} {s : Fin t → K}
    (h : ∃ i, ∑ j, w j * g i j ≠ s i) : (batchHolds (E := E) w g s).card ≤ t - 1 := by
  classical
  obtain ⟨i₀, hi₀⟩ := h
  have ht : 0 < t := i₀.pos
  let P : K[X] := ∑ i : Fin t, C ((∑ j, w j * g i j) - s i) * X ^ (i : ℕ)
  have hcoeff : P.coeff i₀ = (∑ j, w j * g i₀ j) - s i₀ := by
    simp only [P, finsetSum_coeff, coeff_C_mul_X_pow]
    rw [sum_eq_single i₀ (fun i _ hi => ite_eq_right fun h => hi (Fin.ext h).symm)
      (fun h => absurd (mem_univ _) h), ite_eq_left rfl]
  have hP : P ≠ 0 := fun h0 => sub_ne_zero.mpr hi₀ (by rw [← hcoeff, h0, coeff_zero])
  have hdeg : P.natDegree ≤ t - 1 :=
    natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (natDegree_C_mul_X_pow_le _ _).trans (by have := i.isLt; omega)
  have hroot : ∀ c ∈ batchHolds (E := E) w g s, algebraMap E K c ∈ P.roots.toFinset := by
    intro c hc
    rw [batchHolds, mem_filter, sum_batchWeights, batchTarget] at hc
    rw [Multiset.mem_toFinset, mem_roots hP, IsRoot.def]
    simp only [P, eval_finsetSum, eval_mul, eval_C, eval_pow, eval_X]
    rw [show (∑ i : Fin t, ((∑ j, w j * g i j) - s i) * algebraMap E K c ^ (i : ℕ)) =
        (∑ i : Fin t, algebraMap E K c ^ (i : ℕ) * ∑ j, w j * g i j) -
          ∑ i : Fin t, algebraMap E K c ^ (i : ℕ) * s i from by
      rw [← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by ring, hc.2, sub_self]
  calc (batchHolds (E := E) w g s).card ≤ P.roots.toFinset.card :=
        card_le_card_of_injOn (algebraMap E K) hroot
          fun a _ b _ hab => (algebraMap E K).injective hab
    _ ≤ Multiset.card P.roots := Multiset.toFinset_card_le _
    _ ≤ P.natDegree := card_roots' P
    _ ≤ t - 1 := hdeg

/-- The soundness error of the batch: a fraction `(t − 1) / |E|` of the challenges. -/
theorem batch_bad_density_le {w : Fin k → K} {g : Fin t → Fin k → K} {s : Fin t → K}
    (h : ∃ i, ∑ j, w j * g i j ≠ s i) :
    ((batchHolds (E := E) w g s).card : ℚ) / Fintype.card E ≤ ((t - 1 : ℕ) : ℚ) / Fintype.card E :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_batch_bad_le h) (by positivity)

/-! ### The spot check -/

variable (C : LinearCode K k ν)

/-- **The weights of the spot check**: the symbols at the positions `pos`, batched with `c`. -/
def spotWeights (pos : Fin t → Fin ν → Bool) (c : K) : Fin k → K :=
  batchWeights c fun i => symbolWeights C (pos i)

/-- When the codeword has the symbols `s` at the positions, the batched claim holds. -/
theorem sum_spotWeights_of_symbols {w : Fin k → K} {pos : Fin t → Fin ν → Bool} {s : Fin t → K}
    (h : ∀ i, C.encode w (pos i) = s i) (c : K) :
    ∑ j, w j * spotWeights C pos c j = batchTarget c s :=
  sum_batchWeights_of_forall (fun i => (encode_apply_eq_sum C w (pos i)).symm.trans (h i)) c

/-- **Soundness of the batched spot check**: when the codeword differs from `s` at a position,
the batched claim holds at no more than `t − 1` challenges of `E`. -/
theorem card_spot_bad_le {w : Fin k → K} {pos : Fin t → Fin ν → Bool} {s : Fin t → K}
    (h : ∃ i, C.encode w (pos i) ≠ s i) :
    (batchHolds (E := E) w (fun i => symbolWeights C (pos i)) s).card ≤ t - 1 :=
  card_batch_bad_le (h.imp fun i hi => by
    rwa [show ∑ j, w j * symbolWeights C (pos i) j = C.encode w (pos i) from
      (encode_apply_eq_sum C w (pos i)).symm])

/-- The evaluation claim and the spot check's symbols as `t + 1` linear forms. -/
def closeForms (α : Fin ν → K) (pos : Fin t → Fin ν → Bool) : Fin (t + 1) → Fin k → K :=
  Fin.cons (evalWeights C α) fun i => symbolWeights C (pos i)

/-- **The weights of the evaluation claim and the spot check together**, batched with `c`. -/
def closeWeights (α : Fin ν → K) (pos : Fin t → Fin ν → Bool) (c : K) : Fin k → K :=
  batchWeights c (closeForms C α pos)

theorem sum_closeForms (w : Fin k → K) (α : Fin ν → K) (pos : Fin t → Fin ν → Bool)
    (i : Fin (t + 1)) :
    ∑ j, w j * closeForms C α pos i j =
      (Fin.cons (mleVal (C.encode w) α) fun i => C.encode w (pos i) : Fin (t + 1) → K) i := by
  refine Fin.cases ?_ (fun i => ?_) i
  · simp only [closeForms, Fin.cons_zero]
    exact (mleVal_encode_eq_sum C w α).symm
  · simp only [closeForms, Fin.cons_succ]
    exact (encode_apply_eq_sum C w (pos i)).symm

/-- When the evaluation claim holds and the codeword has the symbols `s`, the one batched claim
holds. -/
theorem sum_closeWeights_of_claims {w : Fin k → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} (hμ : mleVal (C.encode w) α = μ)
    (hs : ∀ i, C.encode w (pos i) = s i) (c : K) :
    ∑ j, w j * closeWeights C α pos c j = batchTarget c (Fin.cons μ s) :=
  sum_batchWeights_of_forall (fun i => by
    rw [sum_closeForms, hμ, funext hs]) c

/-- **Soundness of the one linear form**: when the evaluation claim fails or the codeword
differs from `s` at a position, the batched claim holds at no more than `t` challenges of `E`. -/
theorem card_close_bad_le {w : Fin k → K} {α : Fin ν → K} {μ : K} {pos : Fin t → Fin ν → Bool}
    {s : Fin t → K} (h : mleVal (C.encode w) α ≠ μ ∨ ∃ i, C.encode w (pos i) ≠ s i) :
    (batchHolds (E := E) w (closeForms C α pos) (Fin.cons μ s)).card ≤ t :=
  card_batch_bad_le (t := t + 1) (by
    rcases h with h | ⟨i, hi⟩
    · exact ⟨0, by rw [sum_closeForms]; simpa using h⟩
    · exact ⟨i.succ, by rw [sum_closeForms]; simpa using hi⟩)

end Batch

/-- **The spot check on the coefficients**: for a polynomial `p` of degree below `k`, the
symbols of its codeword at the positions `pos`, batched with `c`, are the linear form in its
coefficients with the weights `∑_i c^i · (g^(pos i))^m`. -/
theorem spot_coeffs_eq_sum {t : ℕ} (g : K) {p : K[X]} (hp : p.degree < k) (pos : Fin t → ℕ)
    (c : K) :
    ∑ i : Fin t, c ^ (i : ℕ) * p.eval (g ^ pos i) =
      ∑ m ∈ range k, p.coeff m * ∑ i : Fin t, c ^ (i : ℕ) * (g ^ pos i) ^ m := by
  simp only [eval_eq_sum_range_of_degree_lt hp, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun m _ => sum_congr rfl fun i _ => by ring

end ProtogaLattice.Protocols.HashAccumulation
