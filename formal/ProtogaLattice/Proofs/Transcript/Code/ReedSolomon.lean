import ProtogaLattice.Proofs.Transcript.Code.Distance
import ProtogaLattice.Spec.Transcript.Code.ReedSolomon
import ProtogaLattice.Spec.Parameters.Modulus
import Mathlib.GroupTheory.OrderOfElement

/-!
# The Reed-Solomon code: distance, encoding and erasure correction

For `n` distinct points `x` of any field and `k ≤ n` (`Spec.Transcript.Code.ReedSolomon`):

* `lagrangeAt_eq_eval`: `lagrangeAt` is the evaluation of Mathlib's `Lagrange.interpolate`.
* `mem_words`: a codeword is the evaluations of a polynomial of degree below `k`.
* `hasDist_words`, `minDist_words`, `relDist_words`: the minimum distance is `n − k + 1`, the
  Singleton bound with equality.
* `code`: the systematic encoder and its decoder as a `LinearCode`, whose codewords are `words`
  (`words_code`).
* `isErasureCorrector_correct`: interpolation corrects fewer than `n − k + 1` erasures, in the
  sense of ePrint 2025/753, Definition 3.9.
* `geomPoints_injective`: the points `1, g, …, g^(n-1)` are distinct when `n` is at most the
  order of `g`. `v1_orderOf_two`: in v1's field `2` has order `q − 1`, so
  `v1_geomPoints_injective` gives distinct points for every `n ≤ q − 1`, and
  `v1_geomPoints_injective_of_le` for the `n ≤ 2^25` of DR-041's sizes.
-/

namespace ProtogaLattice.RoK.Code.ReedSolomon

open Finset Polynomial

variable {F : Type*} [Field F]

theorem lagrangeAt_eq_eval {ι : Type*} [DecidableEq ι] (x : ι → F) (S : Finset ι) (v : ι → F)
    (y : F) : lagrangeAt x S v y = (Lagrange.interpolate S x v).eval y := by
  simp [lagrangeAt, Lagrange.interpolate_apply, Lagrange.basis, Lagrange.basisDivisor,
    eval_finsetSum, eval_prod]

variable {n : ℕ} {x : Fin n → F} {k : ℕ}

theorem mem_words {w : Fin n → F} :
    w ∈ words x k ↔ ∃ p : F[X], p.degree < k ∧ ∀ j, p.eval (x j) = w j := by
  simp only [words, Submodule.mem_map, mem_degreeLT]
  refine exists_congr fun p => and_congr_right fun _ => ?_
  rw [funext_iff]
  rfl

variable [DecidableEq F]

/-- **Distance.** Two distinct codewords differ in at least `n − k + 1` positions. -/
theorem hasDist_words (hx : Function.Injective x) :
    HasDist (words x k : Set (Fin n → F)) (n - k + 1) := by
  rw [hasDist_iff_weight]
  intro u hu hu0
  obtain ⟨p, hp, hpe⟩ := mem_words.mp hu
  have hp0 : p ≠ 0 := by
    rintro rfl
    exact hu0 (funext fun j => by simpa using (hpe j).symm)
  have hZ : #(univ.filter fun j => u j = 0) < k := by
    by_contra hge
    rw [not_lt] at hge
    refine hp0 (Polynomial.eq_zero_of_degree_lt_of_eval_index_eq_zero
      (univ.filter fun j => u j = 0) hx.injOn
      (lt_of_lt_of_le hp (Nat.cast_le.mpr hge)) fun j hj => ?_)
    rw [hpe j]
    simpa using hj
  have hsum := card_filter_add_card_filter_not (s := (univ : Finset (Fin n)))
    (fun j => u j = 0)
  have hpos : 0 < hammingNorm u := hammingNorm_pos_iff.mpr hu0
  rw [card_univ, Fintype.card_fin] at hsum
  unfold hammingNorm at hpos ⊢
  simp only [ne_eq] at hpos ⊢
  omega

/-- **Minimum distance.** For `0 < k ≤ n` the minimum distance is exactly `n − k + 1`: the
polynomial with roots at the first `k − 1` points has that weight. -/
theorem minDist_words (hx : Function.Injective x) (hk0 : 0 < k) (hk : k ≤ n) :
    minDist (words x k : Set (Fin n → F)) = n - k + 1 := by
  let S : Finset (Fin n) := (univ : Finset (Fin (k - 1))).map (Fin.castLEEmb (by omega))
  have hS : #S = k - 1 := by simp [S]
  let w : Fin n → F := fun j => (Lagrange.nodal S x).eval (x j)
  have hw : w ∈ words x k := mem_words.mpr ⟨Lagrange.nodal S x, by
    rw [Lagrange.degree_nodal, hS]
    exact_mod_cast (by omega : k - 1 < k), fun _ => rfl⟩
  have hzero : ∀ j, w j = 0 ↔ j ∈ S := fun j => by
    simp only [w, Lagrange.eval_nodal, prod_eq_zero_iff, sub_eq_zero]
    exact ⟨fun ⟨i, hi, hji⟩ => hx hji ▸ hi, fun hj => ⟨j, hj, rfl⟩⟩
  have hnorm : hammingDist w 0 = n - k + 1 := by
    rw [hammingDist_zero_right, hammingNorm]
    have : (univ.filter fun j => w j ≠ 0) = Sᶜ := by
      ext j
      simp [hzero]
    rw [this, card_compl, hS, Fintype.card_fin]
    omega
  have hw0 : w ≠ 0 := by
    rw [← hammingDist_pos (y := 0), hnorm]
    omega
  refine le_antisymm ?_ (le_minDist_of_hasDist (hasDist_words hx) hw (Submodule.zero_mem _) hw0)
  exact Nat.sInf_le ⟨w, hw, 0, Submodule.zero_mem _, hw0, hnorm⟩

/-- The relative distance is `(n − k + 1) / n`. -/
theorem relDist_words (hx : Function.Injective x) (hk0 : 0 < k) (hk : k ≤ n) :
    relDist (words x k : Set (Fin n → F)) = ((n - k + 1 : ℕ) : ℚ) / n := by
  rw [relDist, minDist_words hx hk0 hk, Fintype.card_fin]

omit [DecidableEq F] in
theorem encode_apply (hk : k ≤ n) (m : Fin k → F) (j : Fin n) :
    encode x hk m j =
      (Lagrange.interpolate univ (fun s : Fin k => x (Fin.castLE hk s)) m).eval (x j) := by
  rw [← lagrangeAt_eq_eval]
  rfl

omit [DecidableEq F] in
/-- The encoder is systematic: the codeword's first `k` symbols are the message. -/
theorem decode_encode (hx : Function.Injective x) (hk : k ≤ n) (m : Fin k → F) :
    decode hk (encode x hk m) = m := by
  funext s
  rw [decode, encode_apply]
  exact Lagrange.eval_interpolate_at_node (v := fun s : Fin k => x (Fin.castLE hk s)) m
    (fun a _ b _ hab => Fin.castLE_injective hk (hx hab)) (mem_univ s)

omit [DecidableEq F] in
/-- The encoder's image is the code. -/
theorem range_encode (hx : Function.Injective x) (hk : k ≤ n) :
    LinearMap.range (encode x hk) = words x k := by
  have hinj : Set.InjOn (fun s : Fin k => x (Fin.castLE hk s)) (univ : Finset (Fin k)) :=
    fun a _ b _ hab => Fin.castLE_injective hk (hx hab)
  ext w
  rw [LinearMap.mem_range, mem_words]
  constructor
  · rintro ⟨m, rfl⟩
    refine ⟨Lagrange.interpolate univ (fun s : Fin k => x (Fin.castLE hk s)) m, ?_,
      fun j => (encode_apply hk m j).symm⟩
    simpa using Lagrange.degree_interpolate_lt m hinj
  · rintro ⟨p, hp, hpe⟩
    refine ⟨fun s => p.eval (x (Fin.castLE hk s)), funext fun j => ?_⟩
    rw [encode_apply, ← Lagrange.eq_interpolate_of_eval_eq _ hinj (by simpa using hp)
      (fun _ _ => rfl), hpe]

/-- The Reed-Solomon code on distinct points as a linear code of message length `k`. -/
def code (x : Fin n → F) (hx : Function.Injective x) (hk : k ≤ n) : LinearCode F k n where
  enc := encode x hk
  dec := decode hk
  dec_enc := decode_encode hx hk

omit [DecidableEq F] in
theorem words_code (hx : Function.Injective x) (hk : k ≤ n) : (code x hx hk).words = words x k :=
  range_encode hx hk

section Correct

omit [Field F] [DecidableEq F] in
theorem nodup_keptList {A : Type*} (f : Fin n → Option A) : (keptList f).Nodup :=
  (List.nodup_finRange n).filter _

omit [Field F] [DecidableEq F] in
theorem length_keptList_add {A : Type*} (f : Fin n → Option A) :
    (keptList f).length + #(erasures f) = n := by
  have h₁ : (keptList f).length = #(univ.filter fun j => (f j).isSome) := by
    rw [← List.toFinset_card_of_nodup (nodup_keptList f)]
    congr 1
    ext j
    simp [keptList]
  have h₂ : erasures f = univ.filter fun j => ¬ (f j).isSome := by
    ext j
    simp [erasures]
  rw [h₁, h₂, card_filter_add_card_filter_not, card_univ, Fintype.card_fin]

omit [Field F] [DecidableEq F] in
theorem card_take_keptList {A : Type*} {f : Fin n → Option A} (h : k ≤ (keptList f).length) :
    #((keptList f).take k).toFinset = k := by
  rw [List.toFinset_card_of_nodup ((nodup_keptList f).sublist (List.take_sublist _ _)),
    List.length_take, min_eq_left h]

omit [Field F] [DecidableEq F] in
theorem isSome_of_mem_take {A : Type*} {f : Fin n → Option A} {s : Fin n}
    (hs : s ∈ ((keptList f).take k).toFinset) : (f s).isSome := by
  have := List.mem_of_mem_take (List.mem_toFinset.mp hs)
  simpa [keptList] using this

/-- **Erasure correction by interpolation** (ePrint 2025/753, Definition 3.9): on `n` distinct
points with `k ≤ n`, `correct x k` returns `u` exactly when fewer than `n − k + 1` positions are
erased and `u` is a codeword with every kept symbol. -/
theorem isErasureCorrector_correct (hx : Function.Injective x) (hk : k ≤ n) :
    IsErasureCorrector (words x k : Set (Fin n → F)) (n - k + 1) (correct x k) := by
  intro f u
  have hlen := length_keptList_add f
  constructor
  · intro h
    unfold correct at h
    split_ifs at h with hc
    obtain rfl := Option.some.inj h
    refine ⟨by omega, mem_words.mpr ⟨Lagrange.interpolate ((keptList f).take k).toFinset x
      fun s => (f s).getD 0, ?_, fun j => (lagrangeAt_eq_eval _ _ _ _).symm⟩, hc.2⟩
    have := Lagrange.degree_interpolate_lt (fun s => (f s).getD 0)
      (hx.injOn (s := ((keptList f).take k).toFinset))
    rwa [card_take_keptList hc.1] at this
  · rintro ⟨hf, hu, hcon⟩
    obtain ⟨p, hp, hpe⟩ := mem_words.mp hu
    have hk' : k ≤ (keptList f).length := by omega
    have hcand : candidate x k f = u := by
      funext j
      rw [candidate, lagrangeAt_eq_eval, ← Lagrange.eq_interpolate_of_eval_eq _ hx.injOn
        (by rw [card_take_keptList hk']; exact hp) (fun s hs => ?_), hpe]
      rcases hcon s with h | h
      · have := isSome_of_mem_take hs
        simp [h] at this
      · simp [h, hpe]
    unfold correct
    rw [hcand]
    simp [hk', hcon]

end Correct

omit [DecidableEq F] in
/-- The points `1, g, …, g^(n-1)` are distinct when `n` is at most the order of `g`. -/
theorem geomPoints_injective {g : F} {n : ℕ} (h : n ≤ orderOf g) :
    Function.Injective (geomPoints g n) := by
  intro a b hab
  exact Fin.ext (pow_injOn_Iio_orderOf (Set.mem_Iio.mpr (lt_of_lt_of_le a.isLt h))
    (Set.mem_Iio.mpr (lt_of_lt_of_le b.isLt h)) hab)

end ProtogaLattice.RoK.Code.ReedSolomon

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code.ReedSolomon

/-- In v1's field `2` generates the multiplicative group: its order is `q − 1`. -/
theorem v1_orderOf_two : orderOf (2 : ZMod v1Modulus) = v1Modulus - 1 := by
  have hfac : v1Modulus - 1 = (v1Factors.map fun x => x.1 ^ x.2).prod := by
    norm_num [v1Factors, v1Modulus]
  have hprime : ∀ x ∈ v1Factors, x.1.Prime := by
    simp only [v1Factors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
    exact ⟨Nat.prime_two, by norm_num, by norm_num, by norm_num, prime_5594472617641⟩
  have hone : (2 : ZMod v1Modulus) ^ (v1Modulus - 1) = 1 := by
    unfold v1Modulus
    norm_num only [Nat.reduceSub]
    reduce_mod_char
  refine orderOf_eq_of_pow_and_pow_div_prime hone fun p hp hdvd => ?_
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp (mem_of_prime_dvd_prod hp v1Factors hprime (hfac ▸ hdvd))
  revert y
  unfold v1Modulus
  simp only [v1Factors, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
  · intro _ _
    norm_num only [Nat.reduceSub, Nat.reduceDiv]
    reduce_mod_char
    decide

/-- v1's points `1, 2, …, 2^(n-1)` are distinct for every `n ≤ q − 1`. -/
theorem v1_geomPoints_injective {n : ℕ} (h : n ≤ v1Modulus - 1) :
    Function.Injective (geomPoints (2 : ZMod v1Modulus) n) :=
  geomPoints_injective (v1_orderOf_two ▸ h)

/-- v1's points are distinct at every length DR-041 commits, at most `2^25`. -/
theorem v1_geomPoints_injective_of_le {n : ℕ} (h : n ≤ 2 ^ 25) :
    Function.Injective (geomPoints (2 : ZMod v1Modulus) n) :=
  v1_geomPoints_injective (h.trans (by norm_num [v1Modulus]))

end ProtogaLattice.Params
