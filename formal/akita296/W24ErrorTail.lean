import W24ErrorTableProof
import W24ErrorMajorant

namespace ProtogaLattice.Akita.Fresh24.Moments

open NightstreamFPrime.Spec.Compression.Akita
open ComplexConjugate

def words (p : Profile) : Finset (Word p.n) :=
  Finset.univ.filter fun f => pop Finset.univ f 1 = p.ones ∧ pop Finset.univ f 2 = p.twos

noncomputable def frequency (n k : ℕ) : ℂ := Filter.root n ^ (2*k+1)

noncomputable def energy {n : ℕ} (f : Word n) (k : ℕ) : ℝ :=
  ‖signal (frequency n k) Finset.univ f‖ ^ 2

structure Geometry (p : Profile) : Prop where
  pos : 0 < p.n
  room : p.ones + p.twos ≤ p.n
  coprime : ∀ k, (2*k+1).Coprime (2*p.n)

variable {p : Profile} {t : Table}

theorem sum_energy (g : Geometry p) (valid : Verified p t) (k r : ℕ) (hr : r ≤ p.order) :
    (∑ f ∈ words p, energy f k ^ r) = (result p t r : ℝ) := by
  apply Complex.ofReal_injective
  rw [Complex.ofReal_sum, Complex.ofReal_intCast,
    result_eq (phase g.pos (odd_two_mul_add_one k) (g.coprime k)) valid hr,
    words, Finset.sum_filter, moment]
  have dim : p.n = p.zeros + p.ones + p.twos := by unfold Profile.zeros; have := g.room; omega
  refine Finset.sum_congr rfl fun f _ => ?_
  rw [weight_full dim]
  split
  · rw [one_mul, energy, Complex.ofReal_pow, mixed, ← mul_pow, Complex.mul_conj,
      Complex.normSq_eq_norm_sq]
    rfl
  · rw [zero_mul]

theorem card_words (g : Geometry p) (valid : Verified p t) :
    ((words p).card : ℤ) = initial p.zeros p.ones p.twos := by
  have eq := sum_energy g valid 0 0 (Nat.zero_le _)
  simp only [pow_zero, Finset.sum_const, nsmul_eq_mul, mul_one, result, powerSum] at eq
  exact_mod_cast eq

def cost (p : Profile) (t : Table) (q : List ℤ) : ℤ :=
  sumTo (fun i => q[i]?.getD 0 * result p t i) p.order

theorem sum_cost (g : Geometry p) (valid : Verified p t) (q : List ℤ)
    (len : q.length = p.order+1) (k : ℕ) :
    ∑ f ∈ words p, evaluate q (energy f k) = (cost p t q : ℝ) := by
  simp only [evaluate_sum, len]
  rw [Finset.sum_comm, cost]
  have cast (f : ℕ → ℤ) (r : ℕ) : (sumTo f r : ℝ) = ∑ i ∈ Finset.range (r+1), (f i : ℝ) := by
    induction r with
    | zero => simp [sumTo]
    | succ r ih => rw [sumTo, Int.cast_add, Finset.sum_range_succ _ (r+1), ih]
  rw [cast]
  exact Finset.sum_congr rfl fun i hi => by
    rw [← Finset.mul_sum, sum_energy g valid _ _ (Nat.le_of_lt_succ (Finset.mem_range.mp hi)),
      Int.cast_mul]

def Inside (cut : ℕ) {n : ℕ} (f : Word n) : Prop := ∀ k < n/2, 20*energy f k < cut

noncomputable def passed (p : Profile) (cut : ℕ) : Finset (Word p.n) := by
  classical
  exact (words p).filter (Inside cut)

/-- Akita Theorem H.2, (294)–(295), with the same certified upper bound for every
frequency. Each hypothesis uses the same word profile, moment table and numerator.
No independence between frequencies is required. -/
theorem card_passed (g : Geometry p) (valid : Verified p t) (cut : ℕ)
    (D : ℤ) (pos : 0 < D) (q : List ℤ) (len : q.length = p.order+1)
    (major : ∀ {x : ℝ}, 0 ≤ x → (if (cut : ℝ) ≤ 20*x then (D : ℝ) else 0) ≤ evaluate q x)
    {floor : ℕ} (priced : D * floor + (p.n/2 : ℕ) * cost p t q ≤ D * initial p.zeros p.ones p.twos) :
    floor ≤ (passed p cut).card := by
  classical
  have each (f : Word p.n) :
      (D : ℝ) ≤ (if Inside cut f then (D : ℝ) else 0) +
        ∑ k ∈ Finset.range (p.n/2), evaluate q (energy f k) := by
    have nonneg (k : ℕ) : 0 ≤ evaluate q (energy f k) := by
      apply le_trans _ (major (show 0 ≤ energy f k from sq_nonneg _))
      split <;> positivity
    by_cases h : Inside cut f
    · rw [ite_eq_left h]
      exact le_add_of_nonneg_right (Finset.sum_nonneg (fun k _ => nonneg k))
    rw [ite_eq_right h, zero_add]
    unfold Inside at h
    push Not at h
    obtain ⟨k,hk,large⟩ := h
    have single := major (show 0 ≤ energy f k from sq_nonneg _)
    rw [ite_eq_left large] at single
    exact single.trans (Finset.single_le_sum (f := fun j => evaluate q (energy f j))
      (fun j _ => nonneg j) (Finset.mem_range.mpr hk))
  have sum := Finset.sum_le_sum (s := words p) (fun f _ => each f)
  rw [Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_comm (s := words p)
    (t := Finset.range (p.n/2))] at sum
  simp only [sum_cost g valid q len, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at sum
  rw [← card_words g valid] at priced
  have cast : (D : ℝ) * floor + ((p.n/2 : ℕ) : ℝ) * cost p t q ≤ D * ((words p).card : ℝ) := by
    have h := Int.cast_le (R := ℝ) |>.mpr priced
    push_cast at h
    exact h
  apply (Nat.cast_le (α := ℝ)).mp
  apply le_of_mul_le_mul_left _ (show (0 : ℝ) < D by exact_mod_cast pos)
  unfold passed
  linarith only [sum, cast]

variable {n : ℕ}

def centred (f : Word n) (i : ℕ) : ℤ := if h : i < n then digit (f ⟨i,h⟩) else 0

noncomputable def encode (f : Word n) : Rq n := ofCoeffs (fun i => centred f i)

private theorem small_digit (t : Letter) : |digit t| ≤ 2 := by fin_cases t <;> decide

private theorem val_digit (t : Letter) : (digit t : Zq).valMinAbs = digit t := by
  fin_cases t <;> decide

private theorem encode_coeff [NeZero n] (f : Word n) (i : ℕ) (hi : i < n) :
    (coeff (encode f) i).valMinAbs = centred f i := by
  rw [encode, coeff_ofCoeffs _ hi, centred, dite_eq_left hi, val_digit]

private theorem signal_eq (u : ℂ) (f : Word n) :
    signal u Finset.univ f = Filter.polynomial n (centred f) u := by
  unfold signal Filter.polynomial
  rw [← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun i _ => by rw [centred, dite_eq_left i.isLt]

private theorem encode_weight [NeZero n] (f : Word n) (v : ℕ) :
    ((Finset.range n).filter fun i => magnitude (coeff (encode f) i) = v).card =
      pop Finset.univ f v := by
  rw [Finset.card_filter, ← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun i _ => by
    rw [magnitude, encode_coeff _ _ i.isLt, centred, dite_eq_left i.isLt]

private theorem encode_injective [NeZero n] : Function.Injective (encode (n := n)) := by
  intro f g eq
  funext i
  have inj : ∀ x y, digit x = digit y → x = y := by decide
  apply inj
  have h := congrArg (fun c => (coeff c i.val).valMinAbs) eq
  simpa only [encode_coeff _ _ i.isLt, centred, dite_eq_left i.isLt] using h

theorem filtered [NeZero p.n] {cut limit threshold : ℕ}
    (small : p.n ≤ 128) (even : 2 ∣ p.n) (eps : (TrigTable.code p.n 48).error = 1)
    (clearance : (cut : ℝ) ≤ 20 * ((limit : ℝ) / 1000)^2)
    (slack : limit + 1 ≤ 1000 * threshold) :
    (passed p cut).card ≤ Nat.card {c ∈ SparseFamily p.n p.ones p.twos |
      TrigTable.codeAccepts p.n threshold c} := by
  classical
  let : Finite (Rq p.n) :=
    Finite.of_injective (fun x (i : Fin p.n) => coeff x i) fun _ _ same =>
      ext_coeff fun i hi => congrFun same ⟨i, hi⟩
  have mem (f : ↥(passed p cut)) :
      encode f.val ∈ SparseFamily p.n p.ones p.twos ∧
      TrigTable.codeAccepts p.n threshold (encode f.val) := by
    obtain ⟨active, inside⟩ := Finset.mem_filter.mp f.property
    obtain ⟨_, ones, twos⟩ := Finset.mem_filter.mp active
    have short : Filter.Short p.n (centred f.val) := fun i hi => by
      rw [centred, dite_eq_left hi]; exact small_digit _
    refine ⟨⟨(normInf_le_iff _ _).mpr fun i hi => ?_, (encode_weight _ _).trans ones,
      (encode_weight _ _).trans twos⟩,
      Filter.code_accepts_at small even eps short ?_ slack (encode_coeff f.val)⟩
    · rw [magnitude, encode_coeff _ _ hi]
      have := abs_le.mp (short i hi)
      omega
    · intro k hk
      have h := (inside k hk).le.trans clearance
      rw [energy, frequency, signal_eq] at h
      exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp (by linarith only [h])
  rw [← Fintype.card_coe, ← Nat.card_eq_fintype_card]
  exact Nat.card_le_card_of_injective (fun f : ↥(passed p cut) => ⟨encode f.val, mem f⟩)
    fun _ _ eq => Subtype.ext (encode_injective (congrArg Subtype.val eq))

end ProtogaLattice.Akita.Fresh24.Moments
