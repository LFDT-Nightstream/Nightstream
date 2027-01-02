import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitClaim

/-!
# One sum-check for a direct batch and a side claim, with named values left out of the message

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.

In `DirectFresh.splitGame` the prover names every value of the table's forms at the final
point, the verifier checks the final claim against a function `F` of the named values, and the
scalar main sum-check binds each named value to the table. Every named value is a linear form
of the one table. So where `F` is affine in a set `free` of the values, at any values of the
others, the prover can leave those values out: the final check fixes their combination with
the coefficients of `F`, and the main sum-check binds that combination as one linear form of
the table. The verifier divides by nothing.

Here the verifier computes each coefficient as a difference of two values of `F` at the sent
values, and puts the one combined claim at the place `pivot` of the main sum-check, with the
zero form at the other places of `free`. The main sum-check is a parameter `main` of the game:
any game that binds claimed values of forms of the table, with draws within the size. It is
`compactMainGame` on one table, and `pairMainGame` where the table is read from two committed
tables (section 18). The draws before the main sum-check have the bad sets of `splitGame`.
The main sum-check's bad sets are those of `solvedForms` and `solvedValues`: other sets than
`splitGame`'s, which are those of the named forms and values, with the same bound on their
size (`solvedGame_densityLe`).

* `hold`, `raised`, `slope`, `AffineOn`: the sent values with zero at `free`, and **a function
  that is affine in the values of `free`** with the differences as its coefficients.
* `solvedForms`, `solvedValues`, `solved_iff`: the main sum-check's forms and values, which
  hold of the table exactly when the sent values are the table's and the final claim is `F` of
  the table's values.
* `terminal_true`: the batch's terminal value of the table's values is the batch's truth.
* `solvedGame`, `solvedGame_avoids`, `solvedGame_densityLe`, `solvedGame_complete`: **the
  game** with any game in place of its sum-check.
* `solvedSplitGame`, `solvedSplitGame_avoids`, `solvedSplitGame_densityLe`,
  `solvedSplitGame_complete`: **the game with the sum-check in two phases.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] {k eqs : ℕ}

section Solve

variable (F : (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
  (pivot : Fin k × Fin eqs)

/-- The values `v` with zero at the places of `free`. -/
def hold (v : Fin k → Fin eqs → E) : Fin k → Fin eqs → E :=
  fun c e => if free c e then 0 else v c e

/-- The values `hold free v` with one at the place `p`. -/
def raised (v : Fin k → Fin eqs → E) (p : Fin k × Fin eqs) : Fin k → Fin eqs → E :=
  fun c e => if (c, e) = p then 1 else hold free v c e

/-- **The coefficient of the place `p`**: what `F` gains when the place goes from zero to
one, at the values `v` of the places outside `free`. -/
def slope (v : Fin k → Fin eqs → E) (p : Fin k × Fin eqs) : E :=
  F (raised free v p) - F (hold free v)

/-- **`F` is affine in the values of `free`**, with the coefficients `slope`. -/
def AffineOn : Prop :=
  ∀ v, F v = F (hold free v) +
    ∑ p : Fin k × Fin eqs, if free p.1 p.2 then slope F free v p * v p.1 p.2 else 0

/-- **The forms of the main sum-check**: the form of each place outside `free`, the
combination of the forms of `free` with the coefficients at `pivot`, and zero at the other
places of `free`. -/
def solvedForms (G : Fin k → Fin eqs → ℕ → E) (v : Fin k → Fin eqs → E) :
    Fin k → Fin eqs → ℕ → E :=
  fun c e x => if free c e then
      if (c, e) = pivot then
        ∑ p : Fin k × Fin eqs, if free p.1 p.2 then slope F free v p * G p.1 p.2 x else 0
      else 0
    else G c e x

/-- **The values of the main sum-check**: the sent value of each place outside `free`, what
the final claim leaves for the combination at `pivot`, and zero at the other places of
`free`. -/
def solvedValues (claim : E) (v : Fin k → Fin eqs → E) : Fin k → Fin eqs → E :=
  fun c e => if free c e then
      if (c, e) = pivot then claim - F (hold free v) else 0
    else v c e

variable {F free pivot}

theorem hold_congr {v u : Fin k → Fin eqs → E} (same : ∀ c e, free c e = false → v c e = u c e) :
    hold free v = hold free u := by
  funext c e
  unfold hold
  cases h : free c e
  · simpa using same c e h
  · simp

/-- **The main sum-check's claims hold of a table exactly when the sent values are the
table's and the final claim is `F` of the table's values**, for `F` affine in `free`. -/
theorem solved_iff (affine : AffineOn F free) (inside : free pivot.1 pivot.2 = true) (w : ℕ)
    (W : ℕ → E) (G : Fin k → Fin eqs → ℕ → E) (claim : E) (v : Fin k → Fin eqs → E) :
    (∀ c e, cubeSum w (fun x => W x * solvedForms F free pivot G v c e x) =
        solvedValues F free pivot claim v c e) ↔
      (∀ c e, free c e = false → cubeSum w (fun x => W x * G c e x) = v c e) ∧
        claim = F fun c e => cubeSum w fun x => W x * G c e x := by
  have combined : cubeSum w (fun x => W x *
      ∑ p : Fin k × Fin eqs, if free p.1 p.2 then slope F free v p * G p.1 p.2 x else 0) =
      ∑ p : Fin k × Fin eqs, if free p.1 p.2 then
        slope F free v p * cubeSum w (fun x => W x * G p.1 p.2 x) else 0 := by
    simp only [cubeSum_eq_sum_range, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun p _ => ?_
    split_ifs
    · exact Finset.sum_congr rfl fun x _ => by ring
    · simp
  have at_table : (∀ c e, free c e = false → cubeSum w (fun x => W x * G c e x) = v c e) →
      F (fun c e => cubeSum w fun x => W x * G c e x) = F (hold free v) +
        ∑ p : Fin k × Fin eqs, if free p.1 p.2 then
          slope F free v p * cubeSum w (fun x => W x * G p.1 p.2 x) else 0 := by
    intro sent
    have held := hold_congr (free := free) sent
    rw [affine fun c e => cubeSum w fun x => W x * G c e x, held]
    unfold slope raised
    rw [held]
  have pivot_eq : (pivot.1, pivot.2) = pivot := rfl
  constructor
  · intro claims
    have sent : ∀ c e, free c e = false → cubeSum w (fun x => W x * G c e x) = v c e := by
      intro c e out
      have := claims c e
      simpa only [solvedForms, solvedValues, out, Bool.false_eq_true, ite_false] using this
    refine ⟨sent, ?_⟩
    have at_pivot := claims pivot.1 pivot.2
    simp only [solvedForms, solvedValues, inside, pivot_eq, ite_true] at at_pivot
    rw [combined] at at_pivot
    rw [at_table sent, at_pivot]
    ring
  · rintro ⟨sent, final⟩ c e
    cases out : free c e
    · simpa only [solvedForms, solvedValues, out, Bool.false_eq_true, ite_false] using sent c e out
    · by_cases here : (c, e) = pivot
      · simp only [solvedForms, solvedValues, out, here, ite_true]
        rw [combined, final, at_table sent]
        ring
      · simp only [solvedForms, solvedValues, out, here, ite_true, ite_false, mul_zero,
          cubeSum_zero]

end Solve

variable [Fintype E] [DecidableEq E]

section Game

variable (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E) (w : ℕ)

/-- **`phasedGame` with the values of `free` left out of the message.** The prover sends the
values of a message `Sent`, and the scalar main sum-check `main` runs on the forms
`solvedForms` and the values `solvedValues` of the final check's function. The verifier
compares nothing before it. `main` is the game that binds claimed values of forms of the
table: `compactMainGame` on one table, or `pairMainGame` on two committed tables. -/
noncomputable def solvedGame (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (run : (Fin B.n → E) → E → E → E → Game (List E × E))
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E) (free : Fin k → Fin eqs → Bool)
    (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) : Game Bool :=
  let T := B.columns w W A
  .draw (Fin B.n → E) (batchAlphaBad B.n B.members (fun j => B.residual (B.lane j) T)
      (fun j => B.residual (B.ccs j) T)) fun α =>
    .draw E (batchGammaBad (fun j => B.residual (B.lane j) T)
        (fun j => B.residual (B.ccs j) T) α) fun γ =>
      .draw E (batchBetaBad (fun j => B.residual (B.lane j) T)
          (fun j => B.residual (B.ccs j) T) α γ) fun β =>
        .draw E (sideBad (B.truth T α γ β []) S (B.n - S.rounds)) fun mix =>
          Game.bind (run α γ β mix) fun res =>
            .recv Sent fun m =>
              main
                (solvedForms (fun v => terminal B (α, γ, β, res.1, res.2) v +
                  mix * finish res.1 v) free pivot (G res.1) (sent m))
                (solvedValues (fun v => terminal B (α, γ, β, res.1, res.2) v +
                  mix * finish res.1 v) free pivot res.2 (sent m))

/-- **The game with the sum-check in two phases**, as `splitGame`. -/
noncomputable def solvedSplitGame {D : ℕ} (main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool)
    (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    (sent : Sent → Fin k → Fin eqs → E) : Game Bool :=
  solvedGame B A W w main (fun α γ β mix => splitSumcheck (head α) (tail α)
      (fun point => B.rounds (B.columns w W A) α γ β point +
        C mix * padRound S.rounds B.n S.truth S.round point) S.rounds (B.n - S.rounds)
      (mix * (2 ^ (B.n - S.rounds) * S.claim))) S G finish free pivot Sent sent

end Game

variable {B : DirectBatch E k eqs} {A : Fin k → Fin eqs → ℕ → ℕ → E} {W : ℕ → E} {w : ℕ}

omit [Fintype E] [DecidableEq E] in
/-- **The batch's terminal value of the table's values is the batch's truth**, at a point of
`B.n` coordinates. -/
theorem terminal_true {G : List E → Fin k → Fin eqs → ℕ → E}
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (α : Fin B.n → E) (γ β : E) {ρ : List E} (claim : E) (ρlen : ρ.length = B.n) :
    terminal B (α, γ, β, ρ, claim) (fun c e => cubeSum w fun x => W x * G ρ c e x) =
      B.truth (B.columns w W A) α γ β ρ := by
  unfold terminal DirectBatch.truth
  have last := combTruth_final (B.tables (B.columns w W A) α) (B.combination γ β) ρ
  rw [ρlen] at last
  rw [last]
  apply congrArg (fun z => MvPolynomial.eval z _)
  funext s
  cases s with
  | none => exact (mle_eqAt _ _ (ρlen.trans List.length_ofFn.symm)).symm
  | some p =>
    rcases p with ⟨j, _ | e⟩
    · change mle _ _ + 0 = mle _ (fun i => _ + (0 : E))
      simp
    · change mle _ _ + cubeSum w (fun x => W x * G ρ (B.run j) e x) =
        mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
      rw [mle_add, mle_weighted]
      simp only [lanes]

/-- **What an accepted game shows**, on a path that avoids the bad sets, when `run` keeps a
false mixed claim false and ends at a point of `B.n` coordinates, and the final check's
function is affine in the values of `free`: every lane and CCS residual of the batch is zero
on the batch's rows and the side claim is true. -/
theorem solvedGame_avoids
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E} {free : Fin k → Fin eqs → Bool}
    {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent] {sent : Sent → Fin k → Fin eqs → E}
    (degree : B.Degree) (short : S.rounds ≤ B.n) (two : (2 : E) ≠ 0)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (affine : ∀ α γ β ρ claim mix,
      AffineOn (fun v => terminal B (α, γ, β, ρ, claim) v + mix * finish ρ v) free)
    (inside : free pivot.1 pivot.2 = true)
    (mains : ∀ G' v', (main G' v').Avoids fun ok => ok = true →
      ∀ c e, cubeSum w (fun x => W x * G' c e x) = v' c e)
    (runs : ∀ α γ β mix, (run α γ β mix).Avoids fun res =>
      (mix * (2 ^ (B.n - S.rounds) * S.claim) ≠
          B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] →
        res.2 ≠ B.truth (B.columns w W A) α γ β res.1 +
          mix * padTruth S.rounds B.n S.truth res.1) ∧ res.1.length = B.n) :
    (solvedGame B A W w main run S G finish free pivot Sent sent).Avoids fun accept =>
      accept = true →
      (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) ∧
      S.claim = S.truth [] := by
  classical
  intro α αgood γ γgood β βgood mix mixgood
  have ht := B.roundTruth (B.columns w W A) degree
  rw [avoids_bind]
  refine (runs α γ β mix).mono fun res ⟨transfer, ρlen⟩ m => ?_
  refine (mains _ _).mono fun ok values accept => ?_
  have final := ((solved_iff (affine α γ β res.1 res.2 mix) inside w W (G res.1) res.2
    (sent m)).mp (values accept)).2
  have sideEnd : finish res.1 (fun c e => cubeSum w fun x => W x * G res.1 c e x) =
      padTruth S.rounds B.n S.truth res.1 := by
    rw [padTruth_full _ short ρlen, ends res.1 ρlen]
  have startTrue : mix * (2 ^ (B.n - S.rounds) * S.claim) =
      B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] := by
    by_contra differs
    exact transfer differs (by rw [final, terminal_true lanes α γ β res.2 ρlen, sideEnd])
  rw [padTruth_nil] at startTrue
  have sideTrue : S.claim = S.truth [] := by
    by_contra differs
    apply mixgood
    have line : linePoly (B.truth (B.columns w W A) α γ β [])
        (2 ^ (B.n - S.rounds) * (S.truth [] - S.claim)) ≠ 0 :=
      linePoly_ne_zero (Or.inr (mul_ne_zero (pow_ne_zero _ two)
        (sub_ne_zero.mpr (Ne.symm differs))))
    rw [sideBad, ite_eq_right differs, zeros, ite_eq_right line]
    exact mem_filter.mpr ⟨mem_univ _, by rw [linePoly_eval]; linear_combination -startTrue⟩
  have zero : B.truth (B.columns w W A) α γ β [] = 0 := by
    rw [sideTrue] at startTrue
    linear_combination -startTrue
  refine ⟨?_, sideTrue⟩
  by_contra bad
  have hPair : ∃ j : Fin B.members,
      mle (List.ofFn α) (B.residual (B.lane j) (B.columns w W A)) ≠ 0 ∨
        mle (List.ofFn α) (B.residual (B.ccs j) (B.columns w W A)) ≠ 0 := by
    by_cases hH : ∃ j : Fin B.members, ∃ i < 2 ^ B.n,
        B.residual (B.lane j) (B.columns w W A) i ≠ 0
    · refine ⟨Classical.choose hH, Or.inl fun vanish => αgood ?_⟩
      rw [batchAlphaBad, dite_eq_left hH]
      exact mem_filter.mpr ⟨mem_univ _, vanish⟩
    · have hF : ∃ j : Fin B.members, ∃ i < 2 ^ B.n,
          B.residual (B.ccs j) (B.columns w W A) i ≠ 0 := by
        by_contra hF
        push Not at hH hF
        exact bad fun j => ⟨hH j, hF j⟩
      refine ⟨Classical.choose hF, Or.inr fun vanish => αgood ?_⟩
      rw [batchAlphaBad, dite_eq_right hH, dite_eq_left hF]
      exact mem_filter.mpr ⟨mem_univ _, vanish⟩
  have hNonzeroRun : ∃ j : Fin B.members,
      mle (List.ofFn α) (B.residual (B.lane j) (B.columns w W A)) +
        γ * mle (List.ofFn α) (B.residual (B.ccs j) (B.columns w W A)) ≠ 0 := by
    refine ⟨Classical.choose hPair, fun vanish => γgood ?_⟩
    have hline := linePoly_ne_zero (Classical.choose_spec hPair)
    rw [batchGammaBad, dite_eq_left hPair, zeros, ite_eq_right hline]
    exact mem_filter.mpr ⟨mem_univ _, by rw [linePoly_eval]; exact vanish⟩
  apply βgood
  have hpoly := coeffPoly_ne_zero_of_exists hNonzeroRun
  rw [batchBetaBad, zeros, ite_eq_right hpoly]
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  rw [coeffPoly_eval, ← ht.start]
  exact zero

/-- **Each draw of the game has density at most `ε`**, at the sizes of
`phasedGame_densityLe`. -/
theorem solvedGame_densityLe
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E} {free : Fin k → Fin eqs → Bool}
    {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent] {sent : Sent → Fin k → Fin eqs → E}
    {ε : ℝ} {D : ℕ} (positive : 1 ≤ D)
    (size : ((B.n + D + B.members : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (mainDense : ∀ G' v', (main G' v').DensityLe ε)
    (runs : ∀ α γ β mix, (run α γ β mix).DensityLe ε) :
    (solvedGame B A W w main run S G finish free pivot Sent sent).DensityLe ε := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have under {x : ℕ} (le : x ≤ B.n + D + B.members) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) card.le).trans size
  have nonneg : 0 ≤ ε := le_trans (by positivity) size
  refine ⟨?_, fun α => ⟨?_, fun γ => ⟨?_, fun β => ⟨?_, fun mix => ?_⟩⟩⟩⟩
  · change density (batchAlphaBad B.n B.members _ _) ≤ _
    rw [batchAlphaBad]
    split_ifs with hH hF
    · exact (density_mle_zero_le B.n _ (Classical.choose_spec hH)).trans (under (by omega))
    · exact (density_mle_zero_le B.n _ (Classical.choose_spec hF)).trans (under (by omega))
    · rw [density_empty]; exact nonneg
  · change density (batchGammaBad _ _ α) ≤ _
    rw [batchGammaBad]
    split_ifs
    · refine (density_linePoly_le _ _).trans ?_
      have := under (x := 1) (by omega)
      simpa using this
    · rw [density_empty]; exact nonneg
  · change density (batchBetaBad _ _ α γ) ≤ _
    exact (density_zeros_le (coeffPoly_natDegree_le _)).trans (under (by omega))
  · change density (sideBad _ S _) ≤ _
    rw [sideBad]
    split_ifs
    · rw [density_empty]; exact nonneg
    · refine (density_linePoly_le _ _).trans ?_
      have := under (x := 1) (by omega)
      simpa using this
  · exact densityLe_bind (runs α γ β mix)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun res _ m =>
        mainDense _ _

/-- **The game accepts a table that clears the batch**, when on a true mixed claim the prover
can bring `run` to the true final value at a point of `B.n` coordinates, and the message can
hold the table's values outside `free` at each point. -/
theorem solvedGame_complete
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E} {free : Fin k → Fin eqs → Bool}
    {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent] {sent : Sent → Fin k → Fin eqs → E}
    (degree : B.Degree) (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (affine : ∀ α γ β ρ claim mix,
      AffineOn (fun v => terminal B (α, γ, β, ρ, claim) v + mix * finish ρ v) free)
    (inside : free pivot.1 pivot.2 = true)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
    (mainEnsures : ∀ G' v', (∀ c e, v' c e = cubeSum w fun x => W x * G' c e x) →
      CanEnsure (main G' v') fun ok => ok = true)
    (runs : ∀ α γ β mix, mix * (2 ^ (B.n - S.rounds) * S.claim) =
        B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] →
      CanEnsure (run α γ β mix) fun res =>
        res.2 = B.truth (B.columns w W A) α γ β res.1 +
          mix * padTruth S.rounds B.n S.truth res.1 ∧ res.1.length = B.n)
    (sends : ∀ ρ : List E, ∃ m, ∀ c e, free c e = false →
      sent m c e = cubeSum w fun x => W x * G ρ c e x) :
    CanEnsure (solvedGame B A W w main run S G finish free pivot Sent sent) fun ok => ok = true := by
  classical
  intro α γ β mix
  have ht := B.roundTruth (B.columns w W A) degree
  have vanishes (T : ℕ → E) (hT : ∀ i < 2 ^ B.n, T i = 0) : mle (List.ofFn α) T = 0 := by
    rw [mle_congr (u := fun _ => 0) _ fun i hi => hT i (by simpa using hi), mle_const]
  have zero : B.truth (B.columns w W A) α γ β [] = 0 := by
    rw [ht.start]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [vanishes _ (cleared j).1, vanishes _ (cleared j).2]
    ring
  have start : mix * (2 ^ (B.n - S.rounds) * S.claim) =
      B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] := by
    rw [zero, padTruth_nil, claimed, zero_add]
  refine (runs α γ β mix start).bind _ ?_
  rintro ⟨ρ, claim⟩ ⟨final, ρlen⟩
  obtain ⟨m, held⟩ := sends ρ
  refine ⟨m, mainEnsures _ _ fun c e => ?_⟩
  refine (((solved_iff (affine α γ β ρ claim mix) inside w W (G ρ) claim (sent m)).mpr
    ⟨fun c e out => (held c e out).symm, ?_⟩) c e).symm
  rw [terminal_true lanes α γ β claim ρlen, ← ends ρ ρlen,
    ← padTruth_full S.truth short ρlen]
  exact final

/-- **What an accepted game with the sum-check in two phases shows**, on a path that avoids
the bad sets. -/
theorem solvedSplitGame_avoids {D : ℕ}
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {free : Fin k → Fin eqs → Bool} {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent]
    {sent : Sent → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n) (two : (2 : E) ≠ 0)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (affine : ∀ α γ β ρ claim mix,
      AffineOn (fun v => terminal B (α, γ, β, ρ, claim) v + mix * finish ρ v) free)
    (inside : free pivot.1 pivot.2 = true)
    (mains : ∀ G' v', (main G' v').Avoids fun ok => ok = true →
      ∀ c e, cubeSum w (fun x => W x * G' c e x) = v' c e) :
    (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent).Avoids fun accept =>
      accept = true →
      (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) ∧
      S.claim = S.truth [] := by
  refine solvedGame_avoids degree short two lanes ends affine inside mains fun α γ β mix => ?_
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  refine ((splitSumcheck_avoids (head α) (tail α) B.n _ _ truthAll S.rounds (B.n - S.rounds) _
    (by omega)).and_ends (splitSumcheck_ends (head α) (tail α) _ S.rounds (B.n - S.rounds)
      _)).mono fun res both => ⟨both.1, both.2.trans (by omega)⟩

/-- **Each draw of the game with the sum-check in two phases has density at most `ε`**, at
the sizes of `splitGame_densityLe`. -/
theorem solvedSplitGame_densityLe {D : ℕ}
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {free : Fin k → Fin eqs → Bool} {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent]
    {sent : Sent → Fin k → Fin eqs → E} {ε : ℝ}
    (degree : B.Degree) (fits : B.d ≤ D) (positive : 1 ≤ D)
    (side : RoundTruth D S.rounds S.truth S.round) (short : S.rounds ≤ B.n)
    (size : ((B.n + D + B.members : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (mainDense : ∀ G' v', (main G' v').DensityLe ε) :
    (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent).DensityLe ε := by
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  refine solvedGame_densityLe positive size mainDense fun α γ β mix => ?_
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  refine (splitSumcheck_densityLe (head α) (tail α) B.n _ truthAll.degree S.rounds
    (B.n - S.rounds) _ (by omega)).mono ?_
  exact (div_le_div_of_nonneg_right (Nat.cast_le.mpr (by omega : D ≤ B.n + D + B.members))
    card.le).trans size

/-- **The game with the sum-check in two phases accepts a table that clears the batch**, with
`heads` and `tails` as in `splitGame_complete`. -/
theorem solvedSplitGame_complete {D : ℕ}
    {main : (Fin k → Fin eqs → ℕ → E) → (Fin k → Fin eqs → E) → Game Bool}
    {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {free : Fin k → Fin eqs → Bool} {pivot : Fin k × Fin eqs} {Sent : Type} [Nonempty Sent]
    {sent : Sent → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (affine : ∀ α γ β ρ claim mix,
      AffineOn (fun v => terminal B (α, γ, β, ρ, claim) v + mix * finish ρ v) free)
    (inside : free pivot.1 pivot.2 = true)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
    (mainEnsures : ∀ G' v', (∀ c e, v' c e = cubeSum w fun x => W x * G' c e x) →
      CanEnsure (main G' v') fun ok => ok = true)
    (heads : ∀ α γ β mix (point : List E), point.length < S.rounds →
      ∃ m, (head α).decode point (B.truth (B.columns w W A) α γ β point +
          mix * padTruth S.rounds B.n S.truth point) m =
        B.rounds (B.columns w W A) α γ β point +
          C mix * padRound S.rounds B.n S.truth S.round point)
    (tails : ∀ α γ β mix (mid : List E), mid.length = S.rounds → ∃ hint, ∀ cs : List E,
      (mid ++ cs).length < B.n →
      ∃ m, (tail α hint).decode (mid ++ cs) (B.truth (B.columns w W A) α γ β (mid ++ cs) +
          mix * padTruth S.rounds B.n S.truth (mid ++ cs)) m =
        B.rounds (B.columns w W A) α γ β (mid ++ cs) +
          C mix * padRound S.rounds B.n S.truth S.round (mid ++ cs))
    (sends : ∀ ρ : List E, ∃ m, ∀ c e, free c e = false →
      sent m c e = cubeSum w fun x => W x * G ρ c e x) :
    CanEnsure (solvedSplitGame B A W w main head tail S G finish free pivot Sent sent)
      fun ok => ok = true := by
  refine solvedGame_complete degree short lanes ends affine inside cleared claimed mainEnsures
    (fun α γ β mix start => ?_) sends
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  have run := splitSumcheck_complete (head α) (tail α) S.rounds (B.n - S.rounds) (by omega)
    truthAll (heads α γ β mix) (tails α γ β mix)
  rw [← start] at run
  exact run

end ProtogaLattice.Exec.IVC.DirectFresh
