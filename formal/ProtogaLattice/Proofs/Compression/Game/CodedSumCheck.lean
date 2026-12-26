import ProtogaLattice.Proofs.Compression.Game.SubfieldSumCheck

/-!
# A sum-check whose round messages are encoded

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9, and
`paper/decisions/DR-034-direct-opening.md` for the encodings.

`Game.sumcheck` receives every coefficient of a round polynomial and checks that its values at
0 and 1 add to the claim. Here the prover sends a shorter message and the verifier decodes it to
a polynomial that has that sum by construction, so no coefficient is sent that the claim fixes.
The bad set of a draw is the set of roots of the decoded polynomial minus the true one, as in
`Game.sumcheck`.

* `RoundCodec`: an encoding of round polynomials of degree at most `d`: every message decodes
  to a polynomial of that degree whose values at 0 and 1 add to the claim.
* `RoundCodec.derived`: **all coefficients but the linear one**, which the claim fixes.
  A polynomial of degree `d + 1` takes `d + 1` elements.
* `RoundCodec.quotient`: **the quotient by the round's equality factor**
  `(1 − a) + (2 a − 1) X`, without its constant coefficient, which the claim fixes. A polynomial
  of degree `d + 1` takes `d` elements.
* `RoundCodec.derived_encodes`, `RoundCodec.quotient_encodes`: every polynomial of the degree
  with the claimed sum has a message, and so does every such multiple of the equality factor.
  The encodings lose no honest round.
* `codedSumcheck`, `codedSumcheck_ends`, `codedSumcheck_avoids`, `codedSumcheck_densityLe`:
  the verifier; an end extends the point by the rounds; on a path that avoids the bad sets a
  false claim ends in a false final claim; each draw has density at most `d / |K|`.
* `RoundTruth.zero`, `RoundTruth.add`, `RoundTruth.const_mul`, `RoundTruth.sum`,
  `RoundTruth.mono`: true rounds of a zero sum, of a sum of two sums, of a multiple and of a
  finite sum, and at a larger degree.
* `padTruth`, `padRound`, `roundTruth_pad`: **a sum over fewer variables as a sum over more.**
  The summand does not read the later variables, so each later round is a constant.
* `mapCoeffs`, `RoundTruth.restrict`: **true rounds over a field `K`, read through a linear
  form to a subfield `E`**, at points of `E`.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

/-- **An encoding of round polynomials of degree at most `d`.** Every message decodes, at the
point so far and the round's claim, to a polynomial of degree at most `d` whose values at 0 and
1 add to the claim. -/
structure RoundCodec (K : Type) [Field K] (d : ℕ) where
  Msg : Type
  inhabited : Nonempty Msg
  decode : List K → K → Msg → K[X]
  sums : ∀ point claim m, (decode point claim m).eval 0 + (decode point claim m).eval 1 = claim
  degree : ∀ point claim m, (decode point claim m).natDegree ≤ d

instance {K : Type} [Field K] {d : ℕ} (codec : RoundCodec K d) : Nonempty codec.Msg :=
  codec.inhabited

namespace RoundCodec

variable {K : Type} [Field K]

/-- The coefficients of a round polynomial from a message that leaves out the linear one. -/
def derivedCoeffs (d : ℕ) (claim : K) (m : Fin (d + 1) → K) : Fin (d + 2) → K :=
  Fin.insertNth 1 (claim - 2 * m 0 - ∑ i : Fin d, m i.succ) m

theorem derivedCoeffs_sum (d : ℕ) (claim : K) (m : Fin (d + 1) → K) :
    (coeffPoly (derivedCoeffs d claim m)).eval 0 + (coeffPoly (derivedCoeffs d claim m)).eval 1 =
      claim := by
  rw [coeffPoly_check, Fin.sum_univ_succAbove _ 1]
  have zero : derivedCoeffs d claim m 0 = m 0 := by
    have : (0 : Fin (d + 2)) = Fin.succAbove 1 0 := rfl
    rw [this]
    exact Fin.insertNth_apply_succAbove _ _ _ _
  rw [zero]
  simp only [derivedCoeffs, Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove]
  rw [Fin.sum_univ_succ]
  ring

/-- **All coefficients but the linear one.** The message holds the constant coefficient and the
coefficients of degree 2 and above. The linear coefficient is the one that makes the values at
0 and 1 add to the claim. -/
noncomputable def derived (d : ℕ) : RoundCodec K (d + 1) where
  Msg := Fin (d + 1) → K
  inhabited := ⟨fun _ => 0⟩
  decode _ claim m := coeffPoly (derivedCoeffs d claim m)
  sums _ claim m := derivedCoeffs_sum d claim m
  degree _ _ _ := coeffPoly_natDegree _

/-- **Every polynomial of the degree with the claimed sum has a message.** -/
theorem derived_encodes (d : ℕ) (point : List K) {claim : K} {p : K[X]}
    (degree : p.natDegree ≤ d + 1) (sums : p.eval 0 + p.eval 1 = claim) :
    ∃ m, (derived d).decode point claim m = p := by
  refine ⟨fun i => p.coeff (Fin.succAbove (1 : Fin (d + 2)) i), ?_⟩
  change coeffPoly _ = p
  have full : derivedCoeffs d claim (fun i => p.coeff (Fin.succAbove (1 : Fin (d + 2)) i)) =
      fun i : Fin (d + 2) => p.coeff i := by
    have total := coeffPoly_check (fun i : Fin (d + 2) => p.coeff i)
    rw [coeffPoly_coeff p degree, sums, Fin.sum_univ_succAbove _ 1, Fin.sum_univ_succ] at total
    funext i
    refine Fin.succAboveCases 1 ?_ (fun j => ?_) i
    · simp only [derivedCoeffs, Fin.insertNth_apply_same]
      have first : (Fin.succAbove (1 : Fin (d + 2)) (0 : Fin (d + 1)) : ℕ) = 0 := rfl
      simp only [first] at total ⊢
      have zero : ((0 : Fin (d + 2)) : ℕ) = 0 := rfl
      have one : ((1 : Fin (d + 2)) : ℕ) = 1 := rfl
      rw [zero, one] at total
      rw [one, total]
      ring
    · simp only [derivedCoeffs, Fin.insertNth_apply_succAbove]
  rw [full]
  exact coeffPoly_coeff p degree

theorem natDegree_X_mul_coeffPoly_le {d : ℕ} (m : Fin d → K) :
    (X * coeffPoly m).natDegree ≤ d := by
  cases d with
  | zero => simp [coeffPoly]
  | succ d =>
    refine natDegree_mul_le.trans ?_
    have := coeffPoly_natDegree m
    rw [natDegree_X]
    omega

/-- The round polynomial of a message that holds the quotient by the equality factor at `a`,
without its constant coefficient. -/
noncomputable def quotientPoly {d : ℕ} (a claim : K) (m : Fin d → K) : K[X] :=
  (C (1 - a) + C (2 * a - 1) * X) * (C (claim - a * ∑ i, m i) + X * coeffPoly m)

theorem quotientPoly_sum {d : ℕ} (a claim : K) (m : Fin d → K) :
    (quotientPoly a claim m).eval 0 + (quotientPoly a claim m).eval 1 = claim := by
  simp only [quotientPoly, eval_mul, eval_add, eval_C, eval_X, coeffPoly_eval, one_pow, mul_one,
    mul_zero, zero_mul, add_zero]
  ring

theorem quotientPoly_natDegree {d : ℕ} (a claim : K) (m : Fin d → K) :
    (quotientPoly a claim m).natDegree ≤ d + 1 := by
  unfold quotientPoly
  refine natDegree_mul_le.trans ?_
  have factor : (C (1 - a) + C (2 * a - 1) * X : K[X]).natDegree ≤ 1 :=
    (natDegree_add_le _ _).trans (max_le (by simp) (natDegree_C_mul_le _ _ |>.trans (by simp)))
  have rest : (C (claim - a * ∑ i, m i) + X * coeffPoly m : K[X]).natDegree ≤ d :=
    (natDegree_add_le _ _).trans
      (max_le (by rw [natDegree_C]; exact Nat.zero_le _) (natDegree_X_mul_coeffPoly_le m))
  omega

/-- **The quotient by the round's equality factor.** In round `j` of a sum whose summand has the
factor `eq(a, ·)`, the true round polynomial is a multiple of `(1 − a_j) + (2 a_j − 1) X`. The
message holds the quotient's coefficients of degree 1 and above. Its constant coefficient is the
one that makes the values at 0 and 1 add to the claim. -/
noncomputable def quotient (a : ℕ → K) (d : ℕ) : RoundCodec K (d + 1) where
  Msg := Fin d → K
  inhabited := ⟨fun _ => 0⟩
  decode point claim m := quotientPoly (a point.length) claim m
  sums point claim m := quotientPoly_sum (a point.length) claim m
  degree point claim m := quotientPoly_natDegree (a point.length) claim m

/-- **Every multiple of the equality factor with the claimed sum has a message.** -/
theorem quotient_encodes (a : ℕ → K) (d : ℕ) (point : List K) {claim : K} {p quot : K[X]}
    (factor : p = (C (1 - a point.length) + C (2 * a point.length - 1) * X) * quot)
    (degree : quot.natDegree ≤ d) (sums : p.eval 0 + p.eval 1 = claim) :
    ∃ m, (quotient a d).decode point claim m = p := by
  refine ⟨fun i : Fin d => quot.coeff (i + 1), ?_⟩
  change quotientPoly _ _ _ = p
  have split : quot = C (quot.coeff 0) + X * coeffPoly (fun i : Fin d => quot.coeff (i + 1)) := by
    ext n
    cases n with
    | zero => simp [coeffPoly]
    | succ n =>
      rw [coeff_add, coeff_C_succ, zero_add, coeff_X_mul]
      unfold coeffPoly
      rw [finsetSum_coeff]
      by_cases inside : n < d
      · rw [Finset.sum_eq_single ⟨n, inside⟩]
        · simp
        · intro i _ other
          rw [coeff_C_mul, coeff_X_pow, ite_eq_right fun same => other (Fin.ext same.symm), mul_zero]
        · exact fun absent => (absent (Finset.mem_univ _)).elim
      · rw [Finset.sum_eq_zero fun i _ => by
          rw [coeff_C_mul, coeff_X_pow, ite_eq_right (by have := i.isLt; omega), mul_zero]]
        exact coeff_eq_zero_of_natDegree_lt (by omega)
  have total : ∑ i : Fin d, quot.coeff (i + 1) = quot.eval 1 - quot.coeff 0 := by
    conv_rhs => rw [split]
    simp [coeffPoly_eval]
  have constant : claim - a point.length * ∑ i : Fin d, quot.coeff (i + 1) = quot.coeff 0 := by
    rw [total, ← sums, factor]
    simp only [eval_mul, eval_add, eval_C, eval_X, mul_zero, add_zero, mul_one]
    rw [← coeff_zero_eq_eval_zero]
    ring
  unfold quotientPoly
  rw [constant, ← split, factor]

end RoundCodec

section Verifier

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

/-- **The verifier of `rounds` rounds with encoded messages**, against the true round
polynomials `round`. It ends in the point and the final claim. No round is rejected: every
message decodes to a polynomial with the claimed sum. -/
noncomputable def codedSumcheck {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X]) :
    ℕ → List K → K → Game (List K × K)
  | 0, point, claim => .pure (point, claim)
  | rounds + 1, point, claim =>
      .recv codec.Msg fun m =>
        .draw K (zeros (codec.decode point claim m - round point)) fun c =>
          codedSumcheck codec round rounds (point ++ [c]) ((codec.decode point claim m).eval c)

/-- Each end extends the start point by `rounds` coordinates. -/
theorem codedSumcheck_ends {d : ℕ} (codec : RoundCodec K d) (round : List K → K[X]) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      (codedSumcheck codec round rounds point claim).Ends fun result =>
        ∃ cs : List K, result.1 = point ++ cs ∧ cs.length = rounds := by
  intro rounds
  induction rounds with
  | zero => exact fun point claim => ⟨[], by simp, rfl⟩
  | succ rounds ih =>
      intro point claim m c
      refine Ends.mono (ih (point ++ [c]) _) ?_
      rintro result ⟨cs, equal, length⟩
      exact ⟨c :: cs, by simp [equal], by simp [length]⟩

/-- On a path that avoids the bad sets, a false claim ends in a false final claim. -/
theorem codedSumcheck_avoids {d : ℕ} (codec : RoundCodec K d) (bound : ℕ) (truth : List K → K)
    (round : List K → K[X]) (true_rounds : RoundTruth d bound truth round) :
    ∀ (rounds : ℕ) (point : List K) (claim : K), point.length + rounds ≤ bound →
      (codedSumcheck codec round rounds point claim).Avoids fun result =>
        claim ≠ truth point → result.2 ≠ truth result.1 := by
  intro rounds
  induction rounds with
  | zero => exact fun point claim _ false_claim => false_claim
  | succ rounds ih =>
      intro point claim fits m c outside
      have inside : point.length < bound := by omega
      refine (ih (point ++ [c]) _ (by simp; omega)).mono ?_
      intro result transfer false_claim
      apply transfer
      have differ : codec.decode point claim m ≠ round point := by
        intro same
        apply false_claim
        rw [← codec.sums point claim m, same, true_rounds.halves point inside]
      rw [← true_rounds.binds point c inside]
      exact eval_ne_of_not_mem_zeros differ outside

/-- Each draw has density at most `d / |K|`. -/
theorem codedSumcheck_densityLe {d : ℕ} (codec : RoundCodec K d) (bound : ℕ)
    (round : List K → K[X])
    (degree : ∀ point : List K, point.length < bound → (round point).natDegree ≤ d) :
    ∀ (rounds : ℕ) (point : List K) (claim : K), point.length + rounds ≤ bound →
      (codedSumcheck codec round rounds point claim).DensityLe (d / Fintype.card K) := by
  intro rounds
  induction rounds with
  | zero => intro point claim _; trivial
  | succ rounds ih =>
      intro point claim fits m
      refine ⟨density_zeros_le ((natDegree_sub_le _ _).trans
        (max_le (codec.degree point claim m) (degree point (by omega)))), fun c => ?_⟩
      exact ih (point ++ [c]) _ (by simp; omega)

end Verifier

section Truth

variable {K : Type} [Field K]

/-- The zero sum has the zero round polynomials. -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.zero (d bound : ℕ) :
    RoundTruth (K := K) d bound (fun _ => 0) (fun _ => 0) :=
  ⟨fun _ _ => by simp, fun _ _ => by simp, fun _ _ _ => by simp⟩

/-- True rounds at a degree are true rounds at a larger one. -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.mono {d d' bound : ℕ} {truth : List K → K} {round : List K → K[X]}
    (h : RoundTruth d bound truth round) (le : d ≤ d') : RoundTruth d' bound truth round :=
  ⟨fun point inside => (h.degree point inside).trans le, h.halves, h.binds⟩

/-- The true rounds of a sum of two sums. -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.add {d bound : ℕ} {truth truth' : List K → K} {round round' : List K → K[X]}
    (h : RoundTruth d bound truth round) (h' : RoundTruth d bound truth' round') :
    RoundTruth d bound (fun point => truth point + truth' point)
      (fun point => round point + round' point) where
  degree point inside :=
    (natDegree_add_le _ _).trans (max_le (h.degree point inside) (h'.degree point inside))
  halves point inside := by
    rw [eval_add, eval_add, ← h.halves point inside, ← h'.halves point inside]
    ring
  binds point c inside := by
    rw [eval_add, h.binds point c inside, h'.binds point c inside]

/-- The true rounds of a multiple of a sum. -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.const_mul {d bound : ℕ} {truth : List K → K} {round : List K → K[X]}
    (h : RoundTruth d bound truth round) (a : K) :
    RoundTruth d bound (fun point => a * truth point) (fun point => C a * round point) where
  degree point inside := (natDegree_C_mul_le _ _).trans (h.degree point inside)
  halves point inside := by
    simp only [eval_mul, eval_C]
    rw [← mul_add, h.halves point inside]
  binds point c inside := by
    rw [eval_mul, eval_C, h.binds point c inside]

/-- The true rounds of a finite sum of sums. -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.sum {ι : Type} (s : Finset ι)
    {d bound : ℕ} {truth : ι → List K → K} {round : ι → List K → K[X]}
    (h : ∀ i ∈ s, RoundTruth d bound (truth i) (round i)) :
    RoundTruth d bound (fun point => ∑ i ∈ s, truth i point)
      (fun point => ∑ i ∈ s, round i point) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using RoundTruth.zero (K := K) d bound
  | insert a s absent ih =>
    simp only [Finset.sum_insert absent]
    exact (h a (Finset.mem_insert_self a s)).add
      (ih fun i inside => h i (Finset.mem_insert_of_mem inside))

/-- A sum over `r` variables as a sum over `n`: the partial sum at a point is that of the first
`r` coordinates, once for each value of the variables that remain past them. -/
def padTruth (r n : ℕ) (truth : List K → K) (point : List K) : K :=
  2 ^ (n - max point.length r) * truth (point.take r)

/-- The round polynomials of `padTruth`: a multiple of the first `r` rounds', and then
constants. -/
noncomputable def padRound (r n : ℕ) (truth : List K → K) (round : List K → K[X])
    (point : List K) : K[X] :=
  if point.length < r then C (2 ^ (n - r)) * round point
  else C (2 ^ (n - point.length - 1) * truth (point.take r))

/-- **A sum over fewer variables as a sum over more.** -/
theorem roundTruth_pad {d r n : ℕ} {truth : List K → K} {round : List K → K[X]}
    (h : RoundTruth d r truth round) :
    RoundTruth d n (padTruth r n truth) (padRound r n truth round) where
  degree point _ := by
    unfold padRound
    split_ifs with inside
    · exact (natDegree_C_mul_le _ _).trans (h.degree point inside)
    · rw [natDegree_C]
      exact Nat.zero_le _
  halves point short := by
    unfold padRound padTruth
    split_ifs with inside
    · simp only [eval_mul, eval_C]
      rw [← mul_add, h.halves point inside, max_eq_right inside.le,
        List.take_of_length_le inside.le]
    · have past : r ≤ point.length := Nat.le_of_not_lt inside
      simp only [eval_C]
      obtain ⟨k, rest⟩ : ∃ k, n - point.length = k + 1 := ⟨n - point.length - 1, by omega⟩
      rw [max_eq_left past, show n - point.length - 1 = k by omega, rest, pow_succ]
      ring
  binds point c short := by
    unfold padRound padTruth
    split_ifs with inside
    · rw [eval_mul, eval_C, h.binds point c inside, List.length_append, List.length_singleton,
        max_eq_right (by omega : point.length + 1 ≤ r),
        List.take_of_length_le (by simp; omega)]
    · have past : r ≤ point.length := Nat.le_of_not_lt inside
      rw [eval_C, List.length_append, List.length_singleton,
        max_eq_left (by omega : r ≤ point.length + 1), List.take_append_of_le_length past]
      rfl

/-- At a point of all `n` coordinates the padded sum is the sum at the first `r`. -/
theorem padTruth_full {r n : ℕ} (truth : List K → K) {point : List K} (le : r ≤ n)
    (full : point.length = n) : padTruth r n truth point = truth (point.take r) := by
  unfold padTruth
  rw [full, max_eq_left le, Nat.sub_self, pow_zero, one_mul]

/-- At the empty point the padded sum is the sum, once for each value of the later variables. -/
theorem padTruth_nil (r n : ℕ) (truth : List K → K) :
    padTruth r n truth [] = 2 ^ (n - r) * truth [] := by
  simp [padTruth]

end Truth

section Restrict

variable {E K : Type} [Field E] [Field K] [Algebra E K]

/-- A polynomial over `K` read coefficient by coefficient through a linear form to `E`. -/
noncomputable def mapCoeffs (ψ : K →ₗ[E] E) (p : K[X]) : E[X] :=
  ∑ i ∈ Finset.range (p.natDegree + 1), C (ψ (p.coeff i)) * X ^ i

theorem mapCoeffs_natDegree_le (ψ : K →ₗ[E] E) (p : K[X]) :
    (mapCoeffs ψ p).natDegree ≤ p.natDegree := by
  unfold mapCoeffs
  refine natDegree_sum_le_of_forall_le _ _ fun i inside => ?_
  exact (natDegree_C_mul_X_pow_le _ _).trans (by have := Finset.mem_range.mp inside; omega)

/-- At a point of `E` the mapped polynomial is the form of the value. -/
theorem mapCoeffs_eval (ψ : K →ₗ[E] E) (p : K[X]) (c : E) :
    (mapCoeffs ψ p).eval c = ψ (p.eval (algebraMap E K c)) := by
  unfold mapCoeffs
  rw [eval_finsetSum, eval_eq_sum_range, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [eval_mul, eval_C, eval_pow, eval_X, ← map_pow, mul_comm (p.coeff i), ← Algebra.smul_def,
    map_smul, smul_eq_mul, mul_comm]

/-- **True rounds over `K`, read through a linear form to `E` at points of `E`.** -/
theorem _root_.ProtogaLattice.Compression.Lib.RoundTruth.restrict {d bound : ℕ} {truth : List K → K} {round : List K → K[X]}
    (h : RoundTruth d bound truth round) (ψ : K →ₗ[E] E) :
    RoundTruth d bound (fun point : List E => ψ (truth (embed point)))
      (fun point : List E => mapCoeffs ψ (round (embed point))) where
  degree point inside :=
    (mapCoeffs_natDegree_le ψ _).trans (h.degree _ (by rw [embed_length]; exact inside))
  halves point inside := by
    rw [mapCoeffs_eval, mapCoeffs_eval, ← map_add, map_zero, map_one,
      h.halves _ (by rw [embed_length]; exact inside)]
  binds point c inside := by
    rw [mapCoeffs_eval, h.binds _ _ (by rw [embed_length]; exact inside), embed_append]
    rfl

end Restrict

end ProtogaLattice.Compression.Game
