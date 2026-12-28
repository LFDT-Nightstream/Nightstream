import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete

/-!
# One sum-check for a direct batch and a side claim, with a shorter encoding past the side claim

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.

`DirectFresh.sharedGame` runs one sum-check of `B.n` rounds for a batch and a side claim on
`S.rounds ≤ B.n` variables, with one encoding for every round. Past round `S.rounds` the side
claim's part of the true round polynomial is a constant, `mix · 2^(n − j − 1)` times the side
sum at the first `S.rounds` coordinates. Here the prover names that constant once, after round
`S.rounds`, and the later rounds are encoded with it: the batch's equality factor times a
quotient, plus the constant.

Soundness does not read the named constant. Every message of every encoding decodes to a
polynomial of the degree with the claimed sum (`RoundCodec`), so a false claim stays false at
each round off the bad sets, whatever the prover names. The bad sets have the sizes of
`sharedGame`'s.

* `RoundCodec.offsetQuotient`, `RoundCodec.offsetQuotient_encodes`: **the quotient by the
  round's equality factor of a round polynomial less a known constant.**
* `splitSumcheck`, `splitSumcheck_ends`, `splitSumcheck_avoids`, `splitSumcheck_densityLe`,
  `splitSumcheck_complete`: **the sum-check in two phases**, with a message between them that
  the second phase's encoding reads.
* `phasedGame`, `phasedGame_avoids`, `phasedGame_densityLe`, `phasedGame_complete`:
  `sharedGame` with any game in place of its sum-check.
* `splitGame`, `splitGame_avoids`, `splitGame_densityLe`, `splitGame_complete`: **the game**,
  what an accepted run shows off the bad sets, its draws' sizes, and its acceptance of a table
  that clears the batch.
* `offsetQuotient_encodes_rounds`: the encoding of the later rounds loses no round, at the
  constant that the honest prover names.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

namespace RoundCodec

variable {K : Type} [Field K]

/-- **The quotient by the round's equality factor of a round polynomial less a known
constant.** In round `j` the decoded polynomial is the equality factor at `a j` times a
quotient, plus `shift j`. The message holds the quotient's coefficients of degree 1 and above.
Its constant coefficient is the one that makes the values at 0 and 1 add to the claim. -/
noncomputable def offsetQuotient (a shift : ℕ → K) (d : ℕ) : RoundCodec K (d + 1) where
  Msg := Fin d → K
  inhabited := ⟨fun _ => 0⟩
  decode point claim m :=
    quotientPoly (a point.length) (claim - 2 * shift point.length) m + C (shift point.length)
  sums point claim m := by
    rw [eval_add, eval_add, eval_C, eval_C]
    linear_combination quotientPoly_sum (a point.length) (claim - 2 * shift point.length) m
  degree point claim m := (natDegree_add_le _ _).trans
    (max_le (quotientPoly_natDegree _ _ _) (by rw [natDegree_C]; exact Nat.zero_le _))

/-- **Every multiple of the equality factor plus the constant, with the claimed sum, has a
message.** -/
theorem offsetQuotient_encodes (a shift : ℕ → K) (d : ℕ) (point : List K) {claim : K}
    {p quot : K[X]}
    (factor : p = (C (1 - a point.length) + C (2 * a point.length - 1) * X) * quot +
      C (shift point.length))
    (degree : quot.natDegree ≤ d) (sums : p.eval 0 + p.eval 1 = claim) :
    ∃ m, (offsetQuotient a shift d).decode point claim m = p := by
  obtain ⟨m, sent⟩ := quotient_encodes a d point (claim := claim - 2 * shift point.length)
    (p := p - C (shift point.length)) (quot := quot) (by rw [factor]; ring) degree
    (by simp only [eval_sub, eval_C]; linear_combination sums)
  refine ⟨m, ?_⟩
  change quotientPoly _ _ _ + _ = _
  rw [show quotientPoly (a point.length) (claim - 2 * shift point.length) m =
    p - C (shift point.length) from sent]
  ring

end RoundCodec

section Phases

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

/-- **The sum-check in two phases.** `first` rounds with the encoding `head`, a message of one
element, and `rest` rounds with the encoding `tail` of that element. -/
noncomputable def splitSumcheck {d : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    (round : List K → K[X]) (first rest : ℕ) (claim : K) : Game (List K × K) :=
  Game.bind (codedSumcheck head round first [] claim) fun mid =>
    .recv K fun hint => codedSumcheck (tail hint) round rest mid.1 mid.2

/-- Each end is a point of `first + rest` coordinates. -/
theorem splitSumcheck_ends {d : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    (round : List K → K[X]) (first rest : ℕ) (claim : K) :
    (splitSumcheck head tail round first rest claim).Ends fun res =>
      res.1.length = first + rest := by
  unfold splitSumcheck
  rw [ends_bind]
  refine (codedSumcheck_ends head round first [] claim).mono ?_
  rintro mid ⟨cs, equal, length⟩ hint
  refine (codedSumcheck_ends (tail hint) round rest mid.1 mid.2).mono ?_
  rintro res ⟨cs', equal', length'⟩
  rw [equal', equal, List.nil_append, List.length_append, length, length']

/-- **On a path that avoids the bad sets, a false claim ends in a false final claim**, whatever
element the prover names between the phases. -/
theorem splitSumcheck_avoids {d : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    (bound : ℕ) (truth : List K → K) (round : List K → K[X])
    (true_rounds : RoundTruth d bound truth round) (first rest : ℕ) (claim : K)
    (fits : first + rest ≤ bound) :
    (splitSumcheck head tail round first rest claim).Avoids fun res =>
      claim ≠ truth [] → res.2 ≠ truth res.1 := by
  unfold splitSumcheck
  rw [avoids_bind]
  refine ((codedSumcheck_avoids head bound truth round true_rounds first [] claim
    (by simpa using (Nat.le_add_right first rest).trans fits)).and_ends
    (codedSumcheck_ends head round first [] claim)).mono ?_
  rintro mid ⟨head_false, cs, equal, length⟩ hint
  have here : mid.1.length = first := by rw [equal, List.nil_append, length]
  refine (codedSumcheck_avoids (tail hint) bound truth round true_rounds rest mid.1 mid.2
    (by omega)).mono fun res tail_false differs => tail_false (head_false differs)

/-- Each draw has density at most `d / |K|`. -/
theorem splitSumcheck_densityLe {d : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    (bound : ℕ) (round : List K → K[X])
    (degree : ∀ point : List K, point.length < bound → (round point).natDegree ≤ d)
    (first rest : ℕ) (claim : K) (fits : first + rest ≤ bound) :
    (splitSumcheck head tail round first rest claim).DensityLe (d / Fintype.card K) := by
  unfold splitSumcheck
  refine densityLe_bind (codedSumcheck_densityLe head bound round degree first [] claim
    (by simpa using (Nat.le_add_right first rest).trans fits))
    (codedSumcheck_ends head round first [] claim) ?_
  rintro mid ⟨cs, equal, length⟩ hint
  have here : mid.1.length = first := by rw [equal, List.nil_append, length]
  exact codedSumcheck_densityLe (tail hint) bound round degree rest mid.1 mid.2 (by omega)

/-- **The encoded sum-check on a true claim, from a point on.** When each true round polynomial
at an extension of `start` of fewer than `stop` coordinates has a message, the prover sends it
and a run of `remaining` rounds that ends by `stop` ends in the true value. -/
theorem codedSumcheck_complete_from {d n : ℕ} (codec : RoundCodec K d) {truth : List K → K}
    {round : List K → K[X]} (model : RoundTruth d n truth round) (start : List K) (stop : ℕ)
    (within : stop ≤ n)
    (encodes : ∀ cs : List K, (start ++ cs).length < stop →
      ∃ m, codec.decode (start ++ cs) (truth (start ++ cs)) m = round (start ++ cs))
    (remaining : ℕ) (cs : List K) (room : (start ++ cs).length + remaining ≤ stop) :
    CanEnsure (codedSumcheck codec round remaining (start ++ cs) (truth (start ++ cs)))
      fun res => res.2 = truth res.1 ∧ res.1.length = (start ++ cs).length + remaining := by
  induction remaining generalizing cs with
  | zero => exact ⟨rfl, rfl⟩
  | succ r ih =>
    have short : (start ++ cs).length < stop := by omega
    obtain ⟨m, sent⟩ := encodes cs short
    refine ⟨m, fun c => ?_⟩
    dsimp only
    rw [sent, model.binds _ c (short.trans_le within), List.append_assoc]
    refine (ih (cs ++ [c]) ?_).mono fun res ended => ⟨ended.1, ended.2.trans ?_⟩
    · simp only [List.length_append, List.length_singleton] at room ⊢
      omega
    · simp only [List.length_append, List.length_singleton]
      omega

/-- **The sum-check in two phases on a true claim.** When the first encoding has a message for
each true round polynomial of the first phase, and at each point between the phases some
element gives an encoding with a message for each true round polynomial of the second, the run
ends in the true value at a point of all the coordinates. -/
theorem splitSumcheck_complete {d n : ℕ} (head : RoundCodec K d) (tail : K → RoundCodec K d)
    {truth : List K → K} {round : List K → K[X]} (first rest : ℕ) (total : first + rest = n)
    (model : RoundTruth d n truth round)
    (heads : ∀ point : List K, point.length < first →
      ∃ m, head.decode point (truth point) m = round point)
    (tails : ∀ mid : List K, mid.length = first → ∃ hint, ∀ cs : List K,
      (mid ++ cs).length < n →
      ∃ m, (tail hint).decode (mid ++ cs) (truth (mid ++ cs)) m = round (mid ++ cs)) :
    CanEnsure (splitSumcheck head tail round first rest (truth [])) fun res =>
      res.2 = truth res.1 ∧ res.1.length = n := by
  unfold splitSumcheck
  have headRun : CanEnsure (codedSumcheck head round first [] (truth [])) fun res =>
      res.2 = truth res.1 ∧ res.1.length = first :=
    (codedSumcheck_complete_from head model [] first (by omega)
      (fun cs short => heads cs (by simpa using short)) first [] (by simp)).mono
      fun res ended => ⟨ended.1, by simpa using ended.2⟩
  refine headRun.bind _ ?_
  rintro ⟨mid, claim⟩ ⟨final, ended⟩
  have length : mid.length = first := ended
  obtain ⟨hint, encodes⟩ := tails mid length
  refine ⟨hint, ?_⟩
  have run := codedSumcheck_complete_from (tail hint) model mid n le_rfl encodes rest []
    (by simp only [List.append_nil]; omega)
  simp only [List.append_nil] at run
  dsimp only at final ⊢
  rw [final]
  exact run.mono fun res ended => ⟨ended.1, by rw [ended.2, length, total]⟩

end Phases

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {k eqs : ℕ}

section Game

variable (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E) (w : ℕ)

/-- **`sharedGame` with any game `run` in place of its sum-check.** The verifier draws the
batch's `α`, `γ` and `β` and the mixing challenge, `run` brings the mixed claim to a point and
a final claim, and the named values, the final check and the scalar main sum-check are those of
`sharedGame`. -/
noncomputable def phasedGame (run : (Fin B.n → E) → E → E → E → Game (List E × E))
    (S : SideClaim E) (G : List E → Fin k → Fin eqs → ℕ → E)
    (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) : Game Bool :=
  let T := B.columns w W A
  .draw (Fin B.n → E) (batchAlphaBad B.n B.members (fun j => B.residual (B.lane j) T)
      (fun j => B.residual (B.ccs j) T)) fun α =>
    .draw E (batchGammaBad (fun j => B.residual (B.lane j) T)
        (fun j => B.residual (B.ccs j) T) α) fun γ =>
      .draw E (batchBetaBad (fun j => B.residual (B.lane j) T)
          (fun j => B.residual (B.ccs j) T) α γ) fun β =>
        .draw E (sideBad (B.truth T α γ β []) S (B.n - S.rounds)) fun mix =>
          Game.bind (run α γ β mix) fun res =>
            .recv Named fun m =>
              if res.2 = terminal B (α, γ, β, res.1, res.2) (named m) +
                  mix * finish res.1 (named m) then
                compactMainGame w k eqs W (G res.1) (named m)
              else .pure false

/-- **One sum-check for a batch of lanes and a side claim, with a shorter encoding past the
side claim's rounds.** `sharedGame` whose sum-check has two phases: `S.rounds` rounds with the
encoding `head`, one element that the prover names, and the batch's other rounds with the
encoding `tail` of that element. -/
noncomputable def splitGame {D : ℕ} (head : (Fin B.n → E) → RoundCodec E D)
    (tail : (Fin B.n → E) → E → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E) : Game Bool :=
  phasedGame B A W w (fun α γ β mix => splitSumcheck (head α) (tail α)
      (fun point => B.rounds (B.columns w W A) α γ β point +
        C mix * padRound S.rounds B.n S.truth S.round point) S.rounds (B.n - S.rounds)
      (mix * (2 ^ (B.n - S.rounds) * S.claim))) S G finish Named named

end Game

variable {B : DirectBatch E k eqs} {A : Fin k → Fin eqs → ℕ → ℕ → E} {W : ℕ → E} {w : ℕ}

/-- **What an accepted game shows**, on a path that avoids the bad sets, when `run` keeps a
false mixed claim false and ends at a point of `B.n` coordinates: the conclusion of
`sharedGame_avoids`. -/
theorem phasedGame_avoids {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (short : S.rounds ≤ B.n) (two : (2 : E) ≠ 0)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (runs : ∀ α γ β mix, (run α γ β mix).Avoids fun res =>
      (mix * (2 ^ (B.n - S.rounds) * S.claim) ≠
          B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] →
        res.2 ≠ B.truth (B.columns w W A) α γ β res.1 +
          mix * padTruth S.rounds B.n S.truth res.1) ∧ res.1.length = B.n) :
    (phasedGame B A W w run S G finish Named named).Avoids fun accept => accept = true →
      (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) ∧
      S.claim = S.truth [] ∧
      ∃ ρ : List E, ∃ m : Named, ρ.length = B.n ∧
        ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named m c e := by
  classical
  intro α αgood γ γgood β βgood mix mixgood
  have ht := B.roundTruth (B.columns w W A) degree
  rw [avoids_bind]
  refine (runs α γ β mix).mono fun res ⟨transfer, ρlen⟩ m => ?_
  dsimp only
  split_ifs with final
  swap
  · exact fun h => nomatch h
  refine compactMainGame_avoids.mono fun ok values accept => ?_
  have v := values accept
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

/-- **Each draw of the game has density at most `ε`**, when `run`'s draws have and the batch's
rounds, a degree `D ≥ 1` and the batch's members together, and the lanes and values with two,
are at most `ε · |E|`. -/
theorem phasedGame_densityLe {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E} {ε : ℝ} {D : ℕ}
    (positive : 1 ≤ D)
    (size : ((B.n + D + B.members : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (runs : ∀ α γ β mix, (run α γ β mix).DensityLe ε) :
    (phasedGame B A W w run S G finish Named named).DensityLe ε := by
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
  · refine densityLe_bind (runs α γ β mix)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun res _ m => ?_
    dsimp only
    split_ifs
    · exact compactMainGame_densityLe.mono mainSize
    · trivial

/-- **The game accepts a table that clears the batch**, when on a true mixed claim the prover
can bring `run` to the true final value at a point of `B.n` coordinates. -/
theorem phasedGame_complete {run : (Fin B.n → E) → E → E → E → Game (List E × E)}
    {S : SideClaim E} {G : List E → Fin k → Fin eqs → ℕ → E}
    {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
    (runs : ∀ α γ β mix, mix * (2 ^ (B.n - S.rounds) * S.claim) =
        B.truth (B.columns w W A) α γ β [] + mix * padTruth S.rounds B.n S.truth [] →
      CanEnsure (run α γ β mix) fun res =>
        res.2 = B.truth (B.columns w W A) α γ β res.1 +
          mix * padTruth S.rounds B.n S.truth res.1 ∧ res.1.length = B.n)
    (names : ∀ ρ : List E, ∃ m, named m = fun c e => cubeSum w fun x => W x * G ρ c e x) :
    CanEnsure (phasedGame B A W w run S G finish Named named) fun ok => ok = true := by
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
  obtain ⟨m, held⟩ := names ρ
  have v : ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named m c e := fun c e => by rw [held]
  refine ⟨m, ?_⟩
  have fresh : terminal B (α, γ, β, ρ, claim) (named m) =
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
      · change mle _ _ + named m _ e =
          mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
        rw [mle_add, mle_weighted, ← v (B.run j) e]
        simp only [lanes]
  have sideEnd : finish ρ (named m) = padTruth S.rounds B.n S.truth ρ := by
    rw [padTruth_full _ short ρlen, ends ρ ρlen]
    rw [held]
  have passes : claim = terminal B (α, γ, β, ρ, claim) (named m) + mix * finish ρ (named m) := by
    rw [fresh, sideEnd]
    exact final
  dsimp only
  rw [ite_eq_left passes]
  exact compactMainGame_complete fun c e => (v c e).symm

/-- **What an accepted game with the shorter encoding shows**, on a path that avoids the bad
sets: every lane and CCS residual of the batch is zero on the batch's rows, the side claim is
true, and at some point of `B.n` coordinates some named message holds the true values of all
the weights. It is the conclusion of `sharedGame_avoids`, for any encodings. -/
theorem splitGame_avoids {D : ℕ} {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n) (two : (2 : E) ≠ 0)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x) :
    (splitGame B A W w head tail S G finish Named named).Avoids fun accept => accept = true →
      (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) ∧
      S.claim = S.truth [] ∧
      ∃ ρ : List E, ∃ m : Named, ρ.length = B.n ∧
        ∀ c e, cubeSum w (fun x => W x * G ρ c e x) = named m c e := by
  refine phasedGame_avoids degree short two lanes ends fun α γ β mix => ?_
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  refine ((splitSumcheck_avoids (head α) (tail α) B.n _ _ truthAll S.rounds (B.n - S.rounds) _
    (by omega)).and_ends (splitSumcheck_ends (head α) (tail α) _ S.rounds (B.n - S.rounds)
      _)).mono fun res both => ⟨both.1, both.2.trans (by omega)⟩

/-- **Each draw of the game with the shorter encoding has density at most `ε`**, at the sizes
of `sharedGame_densityLe`. -/
theorem splitGame_densityLe {D : ℕ} {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E} {ε : ℝ}
    (degree : B.Degree) (fits : B.d ≤ D) (positive : 1 ≤ D)
    (side : RoundTruth D S.rounds S.truth S.round) (short : S.rounds ≤ B.n)
    (size : ((B.n + D + B.members : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) :
    (splitGame B A W w head tail S G finish Named named).DensityLe ε := by
  have card : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  refine phasedGame_densityLe positive size mainSize fun α γ β mix => ?_
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  refine (splitSumcheck_densityLe (head α) (tail α) B.n _ truthAll.degree S.rounds
    (B.n - S.rounds) _ (by omega)).mono ?_
  exact (div_le_div_of_nonneg_right (Nat.cast_le.mpr (by omega : D ≤ B.n + D + B.members))
    card.le).trans size

/-- **The game with the shorter encoding accepts a table that clears the batch.** `heads` asks
that the first encoding has a message for each true round polynomial of the side claim's
rounds, `tails` that at each point of those rounds the prover can name an element whose
encoding has one for each later round, and `names` that the named message can hold the true
values at each point. -/
theorem splitGame_complete {D : ℕ} {head : (Fin B.n → E) → RoundCodec E D}
    {tail : (Fin B.n → E) → E → RoundCodec E D} {S : SideClaim E}
    {G : List E → Fin k → Fin eqs → ℕ → E} {finish : List E → (Fin k → Fin eqs → E) → E}
    {Named : Type} [Nonempty Named] {named : Named → Fin k → Fin eqs → E}
    (degree : B.Degree) (fits : B.d ≤ D) (side : RoundTruth D S.rounds S.truth S.round)
    (short : S.rounds ≤ B.n)
    (lanes : ∀ ρ j e x, G ρ (B.run j) e x = mle ρ (fun i => A (B.run j) e i x))
    (ends : ∀ ρ : List E, ρ.length = B.n →
      S.truth (ρ.take S.rounds) = finish ρ fun c e => cubeSum w fun x => W x * G ρ c e x)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (claimed : S.claim = S.truth [])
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
    (names : ∀ ρ : List E, ∃ m, named m = fun c e => cubeSum w fun x => W x * G ρ c e x) :
    CanEnsure (splitGame B A W w head tail S G finish Named named) fun ok => ok = true := by
  refine phasedGame_complete degree short lanes ends cleared claimed (fun α γ β mix start => ?_)
    names
  have truthAll := (((B.roundTruth (B.columns w W A) degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  have run := splitSumcheck_complete (head α) (tail α) S.rounds (B.n - S.rounds) (by omega)
    truthAll (heads α γ β mix) (tails α γ β mix)
  rw [← start] at run
  exact run

omit [Fintype E] [DecidableEq E] in
/-- **The encoding of the rounds past the side claim loses no round.** With the equality point
`α` as the factors, and the constants `2^(n − j − 1) · hint` for the element
`hint = mix · S.truth mid` that the honest prover names at the point `mid` of the side claim's
rounds, each later true round polynomial is its equality factor times a cofactor of the
members' degree plus the constant, so it has a message of that many elements. -/
theorem offsetQuotient_encodes_rounds {d : ℕ} {S : SideClaim E}
    (members : ∀ j, (B.lane j).totalDegree ≤ d ∧ (B.ccs j).totalDegree ≤ d)
    (degree : B.Degree) (fits : B.d ≤ d + 1)
    (side : RoundTruth (d + 1) S.rounds S.truth S.round)
    (T : Fin B.members × Option (Fin eqs) → ℕ → E) (α : Fin B.n → E) (γ β mix : E)
    (mid : List E) (length : mid.length = S.rounds) (cs : List E)
    (inside : (mid ++ cs).length < B.n) :
    ∃ m, (RoundCodec.offsetQuotient (fun i => (List.ofFn α).getD i 0)
        (fun i => 2 ^ (B.n - i - 1) * (mix * S.truth mid)) d).decode (mid ++ cs)
        (B.truth T α γ β (mid ++ cs) + mix * padTruth S.rounds B.n S.truth (mid ++ cs)) m =
      B.rounds T α γ β (mid ++ cs) +
        C mix * padRound S.rounds B.n S.truth S.round (mid ++ cs) := by
  have truthAll := (((B.roundTruth T degree).roundTruth α γ β).mono fits).add
    ((roundTruth_pad (n := B.n) side).const_mul mix)
  have past : ¬ (mid ++ cs).length < S.rounds := by
    rw [List.length_append, length]
    omega
  have constant : C mix * padRound S.rounds B.n S.truth S.round (mid ++ cs) =
      C (2 ^ (B.n - (mid ++ cs).length - 1) * (mix * S.truth mid)) := by
    unfold padRound
    rw [ite_eq_right past, ← length, List.take_left, ← map_mul]
    congr 1
    ring
  have inList : (mid ++ cs).length < (List.ofFn α).length := by
    rw [List.length_ofFn]
    exact inside
  have split : List.ofFn α = (List.ofFn α).take (mid ++ cs).length ++
      (List.ofFn α).getD (mid ++ cs).length 0 ::
        (List.ofFn α).drop ((mid ++ cs).length + 1) := by
    rw [List.getD_eq_getElem _ _ inList, List.getElem_cons_drop, List.take_append_drop]
  refine RoundCodec.offsetQuotient_encodes _ _ d (mid ++ cs) ?_
    (B.cofactor_natDegree members T α γ β ((List.ofFn α).take (mid ++ cs).length)
      ((List.ofFn α).drop ((mid ++ cs).length + 1)) (mid ++ cs)) (truthAll.halves _ inside)
  rw [constant, B.rounds_eq_factor T α γ β _ (mid ++ cs) _ _ split
    (by rw [List.length_take]; omega)]

end ProtogaLattice.Exec.IVC.DirectFresh
