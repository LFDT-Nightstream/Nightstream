import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Proofs.Compression.Game.CodedSumCheck

/-!
# One sum-check for a direct batch and a side claim

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9.

`DirectFresh.jointGame` runs one batched fresh sum-check for each batch of lanes and then the
scalar main sum-check, and every round sends all its coefficients. Here one sum-check serves one
batch of lanes and one further sum claim, the round messages are encoded
(`Game.codedSumcheck`), and the named values come in a message that the verifier decodes.

* `compactMainGame`, `compactMainGame_avoids`, `compactMainGame_densityLe`: the scalar main
  sum-check with two elements a round.
* `SideClaim`: a sum claim with its true rounds, on at most as many variables as the batch has
  rounds.
* `sideBad`: the values of the mixing challenge at which a false side claim cancels against the
  batch's sum.
* `sharedGame`: **the game.** The batch's three challenges, the mixing challenge, one sum-check
  of the batch's sum plus the mixed side sum, the named values, the final check, and the scalar
  main sum-check on the named values.
* `sharedGame_avoids`: **on a path that avoids the bad sets, an accepted game has every
  residual of the batch zero on its rows, a true side claim, and true named values.**
* `sharedGame_densityLe`: each draw has density at most the larger of
  `(rounds + degree + members) / |E|` and `(lanes + values + 2) / |E|`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section CompactMain

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The scalar main sum-check with two elements a round**: `scalarMainGame` with each round's
linear coefficient left out. It accepts when the final claim is the product of the table and
the combined weights at the point. -/
noncomputable def compactMainGame (wVars k eCount : ℕ) (W : ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) : Game Bool :=
  .draw E (omegaBad wVars k eCount W G v) fun ω =>
    .draw E (muBad wVars k eCount W G v ω) fun μ =>
      let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
      Game.bind (codedSumcheck (RoundCodec.derived 1) (combRound wVars T productComb) wVars []
        (combinedClaim v ω μ)) fun res =>
          .pure (decide (res.2 = mle res.1 W * mle res.1 (combinedG G ω μ)))

/-- On a path that avoids the bad sets, an accepted main sum-check has every named value
true. -/
theorem compactMainGame_avoids {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (compactMainGame wVars k eCount W G v).Avoids fun ok => ok = true →
      ∀ c : Fin k, ∀ e : Fin eCount, cubeSum wVars (fun x => W x * G c e x) = v c e := by
  classical
  intro ω ωgood μ μgood
  let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
  rw [avoids_bind]
  have hAv := codedSumcheck_avoids (RoundCodec.derived 1) wVars (combTruth wVars T productComb)
    (combRound wVars T productComb) (combRound_truth wVars 2 T productComb productComb_degree)
    wVars [] (combinedClaim v ω μ) (by simp)
  have hEnds := codedSumcheck_ends (RoundCodec.derived 1) (combRound wVars T productComb) wVars
    [] (combinedClaim v ω μ)
  refine (Avoids.and_ends hAv hEnds).mono fun res ⟨transfer, ends⟩ accept => ?_
  have hOpen : res.2 = mle res.1 W * mle res.1 (combinedG G ω μ) := of_decide_eq_true accept
  by_contra bad
  have hFalse : ∃ c : Fin k, ∃ e : Fin eCount,
      cubeSum wVars (fun x => W x * G c e x) ≠ v c e := by
    push Not at bad
    exact bad
  have hResNe : ∃ c : Fin k, claimResidual wVars eCount W (G c) (v c) ω ≠ 0 := by
    refine ⟨Classical.choose hFalse, fun zero => ωgood ?_⟩
    obtain ⟨e, he⟩ := Classical.choose_spec hFalse
    have hpoly := coeffPoly_ne_zero_of_exists (c := fun e : Fin eCount =>
      cubeSum wVars (fun x => W x * G (Classical.choose hFalse) e x) -
        v (Classical.choose hFalse) e) ⟨e, sub_ne_zero.mpr he⟩
    rw [omegaBad, dite_eq_left hFalse, zeros, ite_eq_right hpoly]
    exact mem_filter.mpr ⟨mem_univ _, by rw [coeffPoly_eval]; exact zero⟩
  have hClaimNe : combinedClaim v ω μ ≠ combTruth wVars T productComb [] := by
    intro eq
    apply μgood
    have hpoly := coeffPoly_ne_zero_of_exists hResNe
    rw [muBad, zeros, ite_eq_right hpoly]
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    rw [coeffPoly_eval]
    have hsum : ∑ c : Fin k, claimResidual wVars eCount W (G c) (v c) ω * μ ^ (c : ℕ) =
        cubeSum wVars (fun x => W x * combinedG G ω μ x) - combinedClaim v ω μ := by
      rw [cubeSum_linear_comb, combinedClaim, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [← sub_mul, claimResidual, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl fun e _ => by ring
    have hnil : combTruth wVars T productComb [] =
        cubeSum wVars (fun x => W x * combinedG G ω μ x) := product_truth_nil wVars T
    rw [hsum, eq, hnil, sub_self]
  obtain ⟨cs, hρ, hlen⟩ := ends
  simp only [List.nil_append] at hρ
  have hρlen : res.1.length = wVars := by rw [hρ, hlen]
  have hFinalTrue : res.2 = combTruth wVars T productComb res.1 := by
    have hf := product_truth_final res.1 T
    rw [hρlen] at hf
    rw [hf]
    exact hOpen
  exact transfer hClaimNe hFinalTrue

/-- Each draw of the main sum-check has density at most `(k + eCount + 2) / |E|`. -/
theorem compactMainGame_densityLe {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E} :
    (compactMainGame wVars k eCount W G v).DensityLe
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
  · change density (omegaBad wVars k eCount W G v) ≤ _
    rw [omegaBad]
    split_ifs
    · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_e
    · rw [density_empty]; positivity
  · change density (muBad wVars k eCount W G v ω) ≤ _
    exact (density_zeros_le (coeffPoly_natDegree_le _)).trans le_k
  · let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => combinedG G ω μ)
    exact densityLe_bind
      ((codedSumcheck_densityLe (RoundCodec.derived 1) wVars _
        (combRound_truth wVars 2 T productComb productComb_degree).degree
        wVars [] (combinedClaim v ω μ) (by simp)).mono le_2)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

end CompactMain

section Shared

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {k eqs : ℕ}

/-- **A sum claim that shares the batch's sum-check**: the claimed sum, the true partial sums
and the true round polynomials on `rounds` variables. -/
structure SideClaim (E : Type) [Field E] where
  rounds : ℕ
  claim : E
  truth : List E → E
  round : List E → E[X]

/-- The side claim with no variable and the true sum zero. -/
noncomputable def SideClaim.none : SideClaim E := ⟨0, 0, fun _ => 0, fun _ => 0⟩

/-- **The bad set of the mixing challenge**: for a false side claim, the one value at which the
batch's sum cancels the side claim's error. -/
noncomputable def sideBad (first : E) (S : SideClaim E) (pad : ℕ) : Finset E :=
  if S.claim = S.truth [] then ∅
  else zeros (linePoly first (2 ^ pad * (S.truth [] - S.claim)))

variable (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E) (w : ℕ)

/-- **One sum-check for a batch of lanes and a side claim.** The verifier draws the batch's
`α`, `γ` and `β` and the mixing challenge. One sum-check of `B.n` rounds with encoded messages
runs on the batch's sum plus the mixed side sum, from the mixed side claim. The prover names the
values in a message `Named`, the verifier checks the final claim against the batch's terminal
value plus the mixed `finish` of the named values, and the scalar main sum-check binds the
named values to the table `W` with the weights `G` at the point. -/
noncomputable def sharedGame {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) : Game Bool :=
  let T := B.columns w W A
  .draw (Fin B.n → E) (batchAlphaBad B.n B.members (fun j => B.residual (B.lane j) T)
      (fun j => B.residual (B.ccs j) T)) fun α =>
    .draw E (batchGammaBad (fun j => B.residual (B.lane j) T)
        (fun j => B.residual (B.ccs j) T) α) fun γ =>
      .draw E (batchBetaBad (fun j => B.residual (B.lane j) T)
          (fun j => B.residual (B.ccs j) T) α γ) fun β =>
        .draw E (sideBad (B.truth T α γ β []) S (B.n - S.rounds)) fun mix =>
          Game.bind (codedSumcheck (codec α)
            (fun point => B.rounds T α γ β point +
              C mix * padRound S.rounds B.n S.truth S.round point) B.n []
            (mix * (2 ^ (B.n - S.rounds) * S.claim))) fun res =>
              .recv Named fun m =>
                if res.2 = terminal B (α, γ, β, res.1, res.2) (named m) +
                    mix * finish res.1 (named m) then
                  compactMainGame w k eqs W (G res.1) (named m)
                else .pure false

variable {B A W w}

/-- **What an accepted game shows**, on a path that avoids the bad sets: every lane and CCS
residual of the batch is zero on the batch's rows, the side claim is true, and at some point of
`B.n` coordinates some named message holds the true values of all the weights. -/
theorem sharedGame_avoids {D : ℕ} {codec : (Fin B.n → E) → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n) (two : (2 : E) ≠ 0)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x) :
    (sharedGame B A W w codec S G finish Named named).Avoids fun accept => accept = true →
      (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) ∧
      S.claim = S.truth [] ∧
      ∃ ρ : List E, ∃ m : Named, ρ.length = B.n ∧
        ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named m c e := by
  classical
  intro α αgood γ γgood β βgood mix mixgood
  have ht := B.roundTruth (B.columns w W A) degree
  have truthAll := ((ht.roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  rw [avoids_bind]
  refine ((codedSumcheck_avoids (codec α) B.n _ _ truthAll B.n [] _ (by simp)).and_ends
    (codedSumcheck_ends (codec α) _ B.n [] _)).mono fun res ⟨transfer, ended⟩ m => ?_
  dsimp only
  split_ifs with final
  swap
  · exact fun h => nomatch h
  refine compactMainGame_avoids.mono fun ok values accept => ?_
  have v := values accept
  obtain ⟨cs, hρ, hlen⟩ := ended
  simp only [List.nil_append] at hρ
  have ρlen : res.1.length = B.n := by rw [hρ, hlen]
  have fresh : terminal B (α, γ, β, res.1, res.2) (named m) =
      B.truth (B.columns w W A) α γ β res.1 := by
    unfold terminal DirectBatch.truth
    have last := combTruth_final (B.tables (B.columns w W A) α) (B.combination γ β) res.1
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
      · change mle _ _ + named m _ e =
          mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
        rw [mle_add, mle_weighted, ← v (B.run j) e]
        simp only [lanes]
  have sideEnd : finish res.1 (named m) = padTruth S.rounds B.n S.truth res.1 := by
    rw [padTruth_full _ short ρlen, ends res.1 ρlen]
    congr 1
    funext c e
    exact (v c e).symm
  have startTrue : mix * (2 ^ (B.n - S.rounds) * S.claim) =
      B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] := by
    by_contra differs
    exact transfer differs (by rw [final, fresh, sideEnd])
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
  refine ⟨?_, sideTrue, res.1, m, ρlen, v⟩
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

/-- **Each draw of the game has density at most `ε`**, when the batch's rounds, the sum-check's
degree and the batch's members together, and the lanes and values with two, are at most
`ε · |E|`. -/
theorem sharedGame_densityLe {D : ℕ} {codec : (Fin B.n → E) → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E} {ε : ℝ}
    (degree : B.Degree) (fits : B.d ≤ D) (positive : 1 ≤ D)
    (side : RoundTruth D S.rounds S.truth S.round)
    (size : ((B.n + D + B.members : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) :
    (sharedGame B A W w codec S G finish Named named).DensityLe ε := by
  classical
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have under {x : ℕ} (le : x ≤ B.n + D + B.members) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) card.le).trans size
  have nonneg : 0 ≤ ε := le_trans (by positivity) size
  have ht := B.roundTruth (B.columns w W A) degree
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
  · have truthAll := ((ht.roundTruth α γ β).mono fits).add
      ((roundTruth_pad (n := B.n) side).const_mul mix)
    refine densityLe_bind ((codedSumcheck_densityLe (codec α) B.n _ truthAll.degree B.n [] _
      (by simp)).mono (under (by omega)))
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun res _ m => ?_
    dsimp only
    split_ifs
    · exact compactMainGame_densityLe.mono mainSize
    · trivial

end Shared

end ProtogaLattice.Exec.IVC.DirectFresh
