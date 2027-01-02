import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete

/-!
# The scalar main sum-check on two committed tables

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 18.

`DirectFresh.compactMainGame` ends in one value of one table at the final point. An opening
argument with a group committed before the challenges and a group committed after them gives
one value of each group's table, and the second group's table is any table of the prover's.
Here the verifier holds two tables `F` and `M` and a set `early` of cells. It reads the
weights at the cells of `early` against `F` and the weights at the other cells against `M`,
so what `M` holds at a cell of `early` and what `F` holds at another cell have weight zero.
The claims that the game binds are those of the one table `mergeTable early F M`.

* `mergeTable`, `onCells`, `offCells`: the table that the claims are about, and the two parts
  of a weight table.
* `blockTable`, `mle_blocks`: a table that is zero outside aligned blocks is read at a point
  through one value of each block's table.
* `pairComb`, `pairTables`, `pair_truth_nil`, `pair_truth_final`, `pairComb_degree`: the sum
  of two products of two tables, of degree 2.
* `pairMainGame`: **the game.** Its last check reads `mle point F` and `mle point M` and no
  other value of the two tables.
* `pairMainGame_avoids`, `pairMainGame_densityLe`, `pairMainGame_complete`: an accepted game
  has every claim true of `mergeTable early F M` off the bad sets, each draw has density at
  most `(k + eCount + 2) / |E|`, and on true claims the game accepts.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Tables

variable {E : Type} [Field E]

/-- **The table that reads `F` at the cells of `early` and `M` at every other cell.** -/
def mergeTable (early : ℕ → Bool) (F M : ℕ → E) (x : ℕ) : E :=
  if early x then F x else M x

/-- The weights `G` at the cells of `early`, and zero at every other cell. -/
def onCells (early : ℕ → Bool) (G : ℕ → E) (x : ℕ) : E :=
  if early x then G x else 0

/-- The weights `G` at the cells outside `early`, and zero at the cells of `early`. -/
def offCells (early : ℕ → Bool) (G : ℕ → E) (x : ℕ) : E :=
  if early x then 0 else G x

/-- **A weighted cell of the merged table is the two tables' cells with the two parts of the
weights.** -/
theorem mergeTable_mul (early : ℕ → Bool) (F M G : ℕ → E) (x : ℕ) :
    mergeTable early F M x * G x = F x * onCells early G x + M x * offCells early G x := by
  unfold mergeTable onCells offCells
  cases early x <;> simp

omit [Field E] in
/-- The merged table does not read `M` at a cell of `early`. -/
theorem mergeTable_early {early : ℕ → Bool} (F M M' : ℕ → E)
    (same : ∀ x, early x = false → M x = M' x) : mergeTable early F M = mergeTable early F M' := by
  funext x
  unfold mergeTable
  cases h : early x
  · simpa using same x h
  · simp

omit [Field E] in
/-- The merged table does not read `F` at a cell outside `early`. -/
theorem mergeTable_late {early : ℕ → Bool} (F F' M : ℕ → E)
    (same : ∀ x, early x = true → F x = F' x) : mergeTable early F M = mergeTable early F' M := by
  funext x
  unfold mergeTable
  cases h : early x
  · simp
  · simpa using same x h

omit [Field E] in
/-- **The table of `2^n` cells that `F` holds from cell `2^n · b`.** -/
def blockTable (n b : ℕ) (F : ℕ → E) (y : ℕ) : E :=
  F (y + 2 ^ n * b)

/-- **A table that is zero outside `k` aligned blocks of `2^n` cells is read at a point
through one value of each block's table**, all at the point's first `n` coordinates. The
factor of block `b` is the value at the later coordinates of the table that is one at `b` and
zero elsewhere, which reads no table. -/
theorem mle_blocks {k : ℕ} (p q : List E) (F : ℕ → E) (block : Fin k → ℕ)
    (apart : Function.Injective block)
    (off : ∀ x, (∀ i, x / 2 ^ p.length ≠ block i) → F x = 0) :
    mle (p ++ q) F =
      ∑ i, mle q (fun j => if j = block i then 1 else 0) *
        mle p (blockTable p.length (block i) F) := by
  rw [mle_append_split]
  have column : (fun j => mle p (fun y => F (y + 2 ^ p.length * j))) =
      fun j => ∑ i, (if j = block i then 1 else 0) * mle p (blockTable p.length (block i) F) := by
    funext j
    by_cases held : ∃ i, j = block i
    · obtain ⟨i, rfl⟩ := held
      rw [Finset.sum_eq_single i (fun i' _ other => by
        rw [ite_eq_right fun same => other (apart same).symm, zero_mul])
        (fun out => absurd (Finset.mem_univ i) out), ite_eq_left rfl, one_mul]
      rfl
    · have none : ∀ i, j ≠ block i := fun i same => held ⟨i, same⟩
      rw [Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (none i), zero_mul], ← mle_const p 0]
      refine mle_congr p fun y small => off _ fun i => ?_
      rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, zero_add]
      exact none i
  rw [column, mle_finset_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [show (fun j => (if j = block i then (1 : E) else 0) *
      mle p (blockTable p.length (block i) F)) =
    fun j => mle p (blockTable p.length (block i) F) * (if j = block i then 1 else 0) from
      funext fun j => mul_comm _ _, mle_mul_left, mul_comm]

/-- **The sum of two products of two tables.** -/
noncomputable def pairComb : MvPolynomial (Fin 4) E :=
  MvPolynomial.X 0 * MvPolynomial.X 1 + MvPolynomial.X 2 * MvPolynomial.X 3

/-- The four tables of the main sum-check on two committed tables: `F` with the weights at
the cells of `early`, and `M` with the weights at the other cells. -/
def pairTables (early : ℕ → Bool) (F M G : ℕ → E) : Fin 4 → ℕ → E :=
  ![F, onCells early G, M, offCells early G]

theorem pair_truth_nil (n : ℕ) (early : ℕ → Bool) (F M G : ℕ → E) :
    combTruth n (pairTables early F M G) pairComb [] =
      cubeSum n fun x => mergeTable early F M x * G x := by
  rw [combTruth_nil]
  refine congrArg (cubeSum n) (funext fun x => ?_)
  rw [mergeTable_mul]
  simp [pairComb, pairTables]

theorem pair_truth_final (p : List E) (early : ℕ → Bool) (F M G : ℕ → E) :
    combTruth p.length (pairTables early F M G) pairComb p =
      mle p F * mle p (onCells early G) + mle p M * mle p (offCells early G) := by
  rw [combTruth_final]
  simp [pairComb, pairTables]

theorem pairComb_degree : (pairComb : MvPolynomial (Fin 4) E).totalDegree ≤ 2 := by
  unfold pairComb
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_) <;>
  · refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_X, MvPolynomial.totalDegree_X]

end Tables

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The scalar main sum-check on two committed tables, with two elements a round.** The
claims are those of `compactMainGame` on the table `mergeTable early F M`, batched by the same
two challenges with the same bad sets. The round polynomials are those of
`F · onCells early G + M · offCells early G` for the batched weights `G`. It accepts when the
final claim is that sum at the point, with the value of `F` and the value of `M` at the point:
the verifier reads one value of each table. -/
noncomputable def pairMainGame (wVars k eCount : ℕ) (early : ℕ → Bool) (F M : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) : Game Bool :=
  .draw E (omegaBad wVars k eCount (mergeTable early F M) G v) fun ω =>
    .draw E (muBad wVars k eCount (mergeTable early F M) G v ω) fun μ =>
      Game.bind (codedSumcheck (RoundCodec.derived 1)
        (combRound wVars (pairTables early F M (combinedG G ω μ)) pairComb) wVars []
        (combinedClaim v ω μ)) fun res =>
          .pure (decide (res.2 = mle res.1 F * mle res.1 (onCells early (combinedG G ω μ)) +
            mle res.1 M * mle res.1 (offCells early (combinedG G ω μ))))

/-- **On a path that avoids the bad sets, an accepted main sum-check on two tables has every
claim true of the merged table.** -/
theorem pairMainGame_avoids {wVars k eCount : ℕ} {early : ℕ → Bool} {F M : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (pairMainGame wVars k eCount early F M G v).Avoids fun ok => ok = true →
      ∀ c : Fin k, ∀ e : Fin eCount,
        cubeSum wVars (fun x => mergeTable early F M x * G c e x) = v c e := by
  classical
  intro ω ωgood μ μgood
  rw [avoids_bind]
  have hAv := codedSumcheck_avoids (RoundCodec.derived 1) wVars
    (combTruth wVars (pairTables early F M (combinedG G ω μ)) pairComb)
    (combRound wVars (pairTables early F M (combinedG G ω μ)) pairComb)
    (combRound_truth wVars 2 _ pairComb pairComb_degree) wVars [] (combinedClaim v ω μ) (by simp)
  have hEnds := codedSumcheck_ends (RoundCodec.derived 1)
    (combRound wVars (pairTables early F M (combinedG G ω μ)) pairComb) wVars []
    (combinedClaim v ω μ)
  refine (Avoids.and_ends hAv hEnds).mono fun res ⟨transfer, ends⟩ accept => ?_
  have hOpen : res.2 = mle res.1 F * mle res.1 (onCells early (combinedG G ω μ)) +
      mle res.1 M * mle res.1 (offCells early (combinedG G ω μ)) := of_decide_eq_true accept
  by_contra bad
  have hFalse : ∃ c : Fin k, ∃ e : Fin eCount,
      cubeSum wVars (fun x => mergeTable early F M x * G c e x) ≠ v c e := by
    push Not at bad
    exact bad
  have hResNe : ∃ c : Fin k,
      claimResidual wVars eCount (mergeTable early F M) (G c) (v c) ω ≠ 0 := by
    refine ⟨Classical.choose hFalse, fun zero => ωgood ?_⟩
    obtain ⟨e, he⟩ := Classical.choose_spec hFalse
    have hpoly := coeffPoly_ne_zero_of_exists (c := fun e : Fin eCount =>
      cubeSum wVars (fun x => mergeTable early F M x * G (Classical.choose hFalse) e x) -
        v (Classical.choose hFalse) e) ⟨e, sub_ne_zero.mpr he⟩
    rw [omegaBad, dite_eq_left hFalse, zeros, ite_eq_right hpoly]
    exact mem_filter.mpr ⟨mem_univ _, by rw [coeffPoly_eval]; exact zero⟩
  have hClaimNe : combinedClaim v ω μ ≠
      combTruth wVars (pairTables early F M (combinedG G ω μ)) pairComb [] := by
    intro eq
    apply μgood
    have hpoly := coeffPoly_ne_zero_of_exists hResNe
    rw [muBad, zeros, ite_eq_right hpoly]
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    rw [coeffPoly_eval]
    have hsum : ∑ c : Fin k,
        claimResidual wVars eCount (mergeTable early F M) (G c) (v c) ω * μ ^ (c : ℕ) =
        cubeSum wVars (fun x => mergeTable early F M x * combinedG G ω μ x) -
          combinedClaim v ω μ := by
      rw [cubeSum_linear_comb, combinedClaim, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [← sub_mul, claimResidual, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl fun e _ => by ring
    rw [hsum, eq, pair_truth_nil, sub_self]
  obtain ⟨cs, hρ, hlen⟩ := ends
  simp only [List.nil_append] at hρ
  have hρlen : res.1.length = wVars := by rw [hρ, hlen]
  have hFinalTrue : res.2 =
      combTruth wVars (pairTables early F M (combinedG G ω μ)) pairComb res.1 := by
    have hf := pair_truth_final res.1 early F M (combinedG G ω μ)
    rw [hρlen] at hf
    rw [hf]
    exact hOpen
  exact transfer hClaimNe hFinalTrue

/-- Each draw of the main sum-check on two tables has density at most
`(k + eCount + 2) / |E|`, the size of `compactMainGame_densityLe`. -/
theorem pairMainGame_densityLe {wVars k eCount : ℕ} {early : ℕ → Bool} {F M : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (pairMainGame wVars k eCount early F M G v).DensityLe
      (((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E) := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have le_e : (eCount : ℝ) / Fintype.card E ≤ ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show eCount ≤ k + eCount + 2 by omega)) card.le
  have le_k : (k : ℝ) / Fintype.card E ≤ ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show k ≤ k + eCount + 2 by omega)) card.le
  have le_2 : ((1 + 1 : ℕ) : ℝ) / Fintype.card E ≤
      ((k + eCount + 2 : ℕ) : ℝ) / Fintype.card E :=
    div_le_div_of_nonneg_right (by exact_mod_cast (show 1 + 1 ≤ k + eCount + 2 by omega)) card.le
  refine ⟨?_, fun ω => ⟨?_, fun μ => ?_⟩⟩
  · change density (omegaBad wVars k eCount (mergeTable early F M) G v) ≤ _
    rw [omegaBad]
    split_ifs
    · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_e
    · rw [density_empty]; positivity
  · change density (muBad wVars k eCount (mergeTable early F M) G v ω) ≤ _
    exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_k
  · exact densityLe_bind
      ((codedSumcheck_densityLe (RoundCodec.derived 1) wVars _
        (combRound_truth wVars 2 (pairTables early F M (combinedG G ω μ)) pairComb
          pairComb_degree).degree
        wVars [] (combinedClaim v ω μ) (by simp)).mono le_2)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **The main sum-check on two tables accepts true claims.** When each claimed value is its
weighted sum of the merged table, each true round polynomial has a message that leaves out its
linear coefficient, and the final value is the sum that the verifier compares it with. -/
theorem pairMainGame_complete {wVars k eCount : ℕ} {early : ℕ → Bool} {F M : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E}
    (named : ∀ c e, v c e = cubeSum wVars fun x => mergeTable early F M x * G c e x) :
    CanEnsure (pairMainGame wVars k eCount early F M G v) fun ok => ok = true := by
  intro ω μ
  dsimp only
  have truth := combRound_truth wVars 2 (pairTables early F M (combinedG G ω μ)) pairComb
    pairComb_degree
  have start : combinedClaim v ω μ =
      combTruth wVars (pairTables early F M (combinedG G ω μ)) pairComb [] := by
    rw [pair_truth_nil, cubeSum_linear_comb]
    unfold combinedClaim
    simp only [named]
  have rounds := codedSumcheck_complete (RoundCodec.derived 1) truth
    (fun point short => RoundCodec.derived_encodes 1 point (truth.degree point short)
      (truth.halves point short)) wVars [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro ⟨p, claim⟩ ⟨final, length⟩
  have opened := pair_truth_final p early F M (combinedG G ω μ)
  rw [length] at opened
  exact decide_eq_true (final.trans opened)

end ProtogaLattice.Exec.IVC.DirectFresh
