import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# A sum-check with challenges in a subfield

`Game.sumcheck` (`Proofs.Compression.Game.SumCheck`) draws each challenge from the field of its
round polynomials. Here the round polynomials have coefficients in a field `K` and each challenge
is drawn from a subfield `E`, embedded by `algebraMap E K`. The true rounds are the library's
`RoundTruth` over `K`, read at the embedded point. A nonzero polynomial over `K` of degree at most
`d` has at most `d` roots in `K`, so at most `d` in `E`: each draw has density at most `d / |E|`.

At `E = K` this is the library's verifier with the same messages, checks and bad sets.

* `subfieldZeros p`: the roots in `E` of a nonzero polynomial `p` over `K`, at most its degree
  (`subfieldZeros_card_le`, `density_subfieldZeros_le`).
* `embed`: a point over `E` in `K`.
* `subfieldSumcheck d round`: the verifier.
* `subfieldSumcheck_ends`, `subfieldSumcheck_avoids`, `subfieldSumcheck_densityLe`,
  `subfieldSumcheck_costLe`: an accepted end extends the point by the rounds; on a path that
  avoids the bad sets an accepted false claim ends in a false final claim; each draw has density
  at most `d / |E|`; the cost is `rounds · d / |E|`.
* `subfieldSumcheck_complete`: the true round polynomials are accepted at every challenge and
  end in the true final claim.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Compression.Lib Polynomial

variable {E K : Type} [Field E] [Fintype E] [Field K] [DecidableEq K] [Algebra E K]

open Classical in
/-- The roots in `E` of a nonzero polynomial over `K`, and no element for the zero polynomial. -/
noncomputable def subfieldZeros (p : K[X]) : Finset E :=
  if p = 0 then ∅ else Finset.univ.filter fun c => p.eval (algebraMap E K c) = 0

theorem subfieldZeros_card_le (p : K[X]) : (subfieldZeros (E := E) p).card ≤ p.natDegree := by
  classical
  unfold subfieldZeros
  split
  · simp
  · rename_i nonzero
    calc (Finset.univ.filter fun c : E => p.eval (algebraMap E K c) = 0).card
        ≤ p.roots.toFinset.card :=
          Finset.card_le_card_of_injOn (algebraMap E K)
            (fun c hc => Finset.mem_coe.mpr (Multiset.mem_toFinset.mpr
              ((mem_roots nonzero).mpr (Finset.mem_filter.mp (Finset.mem_coe.mp hc)).2)))
            fun a _ b _ hab => (algebraMap E K).injective hab
      _ ≤ Multiset.card p.roots := Multiset.toFinset_card_le _
      _ ≤ p.natDegree := card_roots' p

theorem density_subfieldZeros_le {p : K[X]} {d : ℕ} (degree : p.natDegree ≤ d) :
    density (subfieldZeros (E := E) p) ≤ d / Fintype.card E :=
  div_le_div_of_nonneg_right (by exact_mod_cast (subfieldZeros_card_le p).trans degree)
    (by positivity)

theorem eval_ne_of_not_mem_subfieldZeros {p q : K[X]} (different : p ≠ q) {c : E}
    (outside : c ∉ subfieldZeros (p - q)) :
    p.eval (algebraMap E K c) ≠ q.eval (algebraMap E K c) := by
  intro equal
  apply outside
  unfold subfieldZeros
  rw [ite_eq_right (sub_ne_zero.mpr different)]
  simp [equal]

/-- A point over `E`, in `K`. -/
def embed (point : List E) : List K :=
  point.map (algebraMap E K)

omit [Fintype E] [DecidableEq K] in
theorem embed_append (p q : List E) : embed (K := K) (p ++ q) = embed p ++ embed q :=
  List.map_append

omit [Fintype E] [DecidableEq K] in
theorem embed_length (p : List E) : (embed (K := K) p).length = p.length :=
  List.length_map _

/-- The verifier of `rounds` rounds against the true round polynomials `round` over `K`, with
each challenge drawn from `E`. It ends in `none` when a round check fails, and otherwise in the
point over `E` and the final claim. -/
noncomputable def subfieldSumcheck (d : ℕ) (round : List K → K[X]) :
    ℕ → List E → K → Game (Option (List E × K))
  | 0, point, claim => .pure (some (point, claim))
  | rounds + 1, point, claim =>
      .recv (Fin (d + 1) → K) fun message =>
        if (coeffPoly message).eval 0 + (coeffPoly message).eval 1 = claim then
          .draw E (subfieldZeros (coeffPoly message - round (embed point))) fun c =>
            subfieldSumcheck d round rounds (point ++ [c])
              ((coeffPoly message).eval (algebraMap E K c))
        else .pure none

/-- Each accepted end extends the start point by `rounds` coordinates. -/
theorem subfieldSumcheck_ends (d : ℕ) (round : List K → K[X]) :
    ∀ (rounds : ℕ) (point : List E) (claim : K),
      (subfieldSumcheck d round rounds point claim).Ends fun result =>
        ∀ final value, result = some (final, value) →
          ∃ cs : List E, final = point ++ cs ∧ cs.length = rounds := by
  intro rounds
  induction rounds with
  | zero =>
      intro point claim final value equal
      simp only [Option.some.injEq, Prod.mk.injEq] at equal
      exact ⟨[], by simp [equal.1], rfl⟩
  | succ rounds ih =>
      intro point claim message
      dsimp only
      split
      · intro c
        refine Ends.mono (ih (point ++ [c]) _) ?_
        intro result ends final value equal
        obtain ⟨cs, rfl, length⟩ := ends final value equal
        exact ⟨c :: cs, by simp, by simp [length]⟩
      · intro final value equal
        simp at equal

/-- On a path that avoids the bad sets, an accepted false claim ends in a false final claim. -/
theorem subfieldSumcheck_avoids (d bound : ℕ) (truth : List K → K) (round : List K → K[X])
    (true_rounds : RoundTruth d bound truth round) :
    ∀ (rounds : ℕ) (point : List E) (claim : K), point.length + rounds ≤ bound →
      (subfieldSumcheck d round rounds point claim).Avoids fun result =>
        ∀ final value, result = some (final, value) → claim ≠ truth (embed point) →
          value ≠ truth (embed final) := by
  intro rounds
  induction rounds with
  | zero =>
      intro point claim _ final value equal false_claim
      simp only [Option.some.injEq, Prod.mk.injEq] at equal
      rw [← equal.1, ← equal.2]
      exact false_claim
  | succ rounds ih =>
      intro point claim fits message
      have inside : (embed (K := K) point).length < bound := by
        rw [embed_length]
        omega
      dsimp only
      split
      · rename_i checked
        intro c outside
        refine (ih (point ++ [c]) _ (by simp; omega)).mono ?_
        intro result transfer final value equal false_claim
        apply transfer final value equal
        have differ : coeffPoly message ≠ round (embed point) := by
          intro same
          apply false_claim
          rw [← checked, same, true_rounds.halves _ inside]
        rw [embed_append, show embed (K := K) [c] = [algebraMap E K c] from rfl,
          ← true_rounds.binds _ _ inside]
        exact eval_ne_of_not_mem_subfieldZeros differ outside
      · intro final value equal
        simp at equal

/-- Each draw has density at most `d / |E|`. -/
theorem subfieldSumcheck_densityLe (d bound : ℕ) (round : List K → K[X])
    (degree : ∀ point : List K, point.length < bound → (round point).natDegree ≤ d) :
    ∀ (rounds : ℕ) (point : List E) (claim : K), point.length + rounds ≤ bound →
      (subfieldSumcheck d round rounds point claim).DensityLe (d / Fintype.card E) := by
  intro rounds
  induction rounds with
  | zero => intro point claim _; trivial
  | succ rounds ih =>
      intro point claim fits message
      dsimp only
      split
      · refine ⟨density_subfieldZeros_le ((natDegree_sub_le _ _).trans
          (max_le (coeffPoly_natDegree message)
            (degree _ (by rw [embed_length]; omega)))), fun c => ?_⟩
        exact ih (point ++ [c]) _ (by simp; omega)
      · trivial

/-- The interactive bound: a false claim passes `rounds` rounds of degree `d` with probability at
most `rounds · d / |E|`. -/
theorem subfieldSumcheck_costLe (d bound : ℕ) (round : List K → K[X])
    (degree : ∀ point : List K, point.length < bound → (round point).natDegree ≤ d) :
    ∀ (rounds : ℕ) (point : List E) (claim : K), point.length + rounds ≤ bound →
      (subfieldSumcheck d round rounds point claim).CostLe (rounds * (d / Fintype.card E)) := by
  intro rounds
  induction rounds with
  | zero => intro point claim _; show (0 : ℝ) ≤ _; simp
  | succ rounds ih =>
      intro point claim fits message
      dsimp only
      split
      · refine ⟨rounds * (d / Fintype.card E), ?_,
          fun c => ih (point ++ [c]) _ (by simp; omega)⟩
        have := density_subfieldZeros_le (E := E) ((natDegree_sub_le _ _).trans
          (max_le (coeffPoly_natDegree message)
            (degree (embed point) (by rw [embed_length]; omega))))
        unfold density at this
        push_cast
        linarith
      · show (0 : ℝ) ≤ _
        positivity

/-- **Perfect completeness.** From a true claim, the true round polynomials are accepted at every
challenge and end in the true final claim at a point of `n` coordinates. -/
theorem subfieldSumcheck_complete {n d : ℕ} {truth : List K → K} {round : List K → K[X]}
    (model : RoundTruth d n truth round) (remaining : ℕ) (point : List E)
    (room : point.length + remaining = n) :
    CanEnsure (subfieldSumcheck d round remaining point (truth (embed point)))
      fun out => ∃ p : List E, out = some (p, truth (embed p)) ∧ p.length = n := by
  induction remaining generalizing point with
  | zero => exact ⟨point, rfl, by simpa using room⟩
  | succ r ih =>
    have short : (embed (K := K) point).length < n := by
      rw [embed_length]
      omega
    refine ⟨fun i : Fin (d + 1) => (round (embed point)).coeff i, ?_⟩
    dsimp only
    rw [show coeffPoly (fun i : Fin (d + 1) => (round (embed point)).coeff i) =
        round (embed point) from coeffPoly_coeff _ (model.degree _ short),
      model.halves _ short, ite_eq_left rfl]
    intro c
    dsimp only
    rw [model.binds _ _ short, show embed (K := K) point ++ [algebraMap E K c] =
      embed (point ++ [c]) from (embed_append point [c]).symm]
    exact ih _ (by simp; omega)

end ProtogaLattice.Compression.Game
