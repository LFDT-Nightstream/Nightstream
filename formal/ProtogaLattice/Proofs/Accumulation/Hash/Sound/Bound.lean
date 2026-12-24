import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Extract

/-!
# Knowledge soundness of one step of hash-based accumulation, as an interactive game

Paper: ePrint 2025/753, Theorem 9.1 with the extractor of Construction 9.5, and Theorem B.4 for
state restoration. The paper proves neither in full: Theorem 9.1's proof is one sentence and
Construction 9.5 is asserted to be the composition of the rounds' extractors. Here both are
proved for `stepGame`, within unique decoding, for the extension to `K` of a code over `F`.

* `stepGame_avoids`: every play of `stepGame` that avoids the bad sets ends in `none` or in an
  outcome with `Extracts`: from any codeword within the radius of the new word of which the new
  claim holds, the erasure-correcting extractor returns fresh witnesses over `F` that satisfy
  the system and old accumulator witnesses of which the old claims hold, each within the radius
  of its word.
* `step_restore_sound`: in the state-restoration experiment with `q` queries, the probability
  that the prover's path ends in an outcome without `Extracts` is at most `q · stepError`.
* `reaches_bind`, `reaches_drawPoint`, `reaches_drawPoints`, `reaches_firstRounds`,
  `reaches_sumcheck`, `stepGame_reaches`: the converse of `stepGame_ends`. A transcript that the
  decision `StepAccepts` accepts on the symbols of the words is a play of `stepGame` that ends in
  its outcome.
* `cubeCorrector_isErasureCorrector`, `hasDist_onCube_extend`: the two hypotheses of the bound
  from a corrector and the distance of the code over `F` on `2^ν` positions.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Cube

variable {A : Type*} {ν d : ℕ}

/-- An erasure corrector of a code on `2^ν` positions, read on the cube, is an erasure corrector
of the code read on the cube. -/
theorem cubeCorrector_isErasureCorrector {C : Set (Fin (2 ^ ν) → A)}
    {ec : (Fin (2 ^ ν) → Option A) → Option (Fin (2 ^ ν) → A)} (hec : IsErasureCorrector C d ec) :
    IsErasureCorrector (cubeWord ν '' C) d (cubeCorrector ec) := by
  intro f u
  have herase : #(erasures ((cubeWord ν).symm f)) = #(erasures f) :=
    card_equiv (binEquiv ν).symm fun j => by simp [erasures, cubeWord]
  have hcons : Consistent ((cubeWord ν).symm f) ((cubeWord ν).symm u) ↔ Consistent f u :=
    ⟨fun h b => by simpa [cubeWord] using h (binEquiv ν b), fun h j => h _⟩
  have hmem : (cubeWord ν).symm u ∈ C ↔ u ∈ cubeWord ν '' C :=
    ⟨fun h => ⟨_, h, Equiv.apply_symm_apply _ _⟩, fun ⟨w, hw, hwu⟩ => by
      rw [← hwu, Equiv.symm_apply_apply]
      exact hw⟩
  unfold cubeCorrector
  rw [Option.map_eq_some_iff, ← herase, ← hcons, ← hmem, ← hec]
  exact ⟨fun ⟨w, hw, hwu⟩ => by rw [hw, ← hwu, Equiv.symm_apply_apply],
    fun h => ⟨_, h, Equiv.apply_symm_apply _ _⟩⟩

end Cube

section Dist

variable {F K : Type*} [Field F] [Field K] [Algebra F K] [DecidableEq F] [DecidableEq K]
  {k ν : ℕ}

/-- The extension of a code over `F`, read on the cube, has the distance of the code. -/
theorem hasDist_onCube_extend (C₀ : Code.LinearCode F k (2 ^ ν)) (d : ℕ) :
    HasDist (Set.range (C₀.extend K).onCube.encode) d ↔
      HasDist (C₀.words : Set (Fin (2 ^ ν) → F)) d := by
  rw [Code.LinearCode.hasDist_onCube, Code.LinearCode.hasDist_extend]

end Dist

section Reach

variable {α β : Type}

theorem reaches_bind {g : Game α} {f : α → Game β} {a : α} {b : β} (hg : Reaches g a)
    (hf : Reaches (f a) b) : Reaches (g.bind f) b := by
  induction g with
  | pure x =>
      change x = a at hg
      subst hg
      exact hf
  | draw C bad next ih =>
      obtain ⟨c, hc⟩ := hg
      exact ⟨c, ih c hc⟩
  | recv M next ih =>
      obtain ⟨v, hv⟩ := hg
      exact ⟨v, ih v hv⟩

end Reach

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ r n d : ℕ}

section Path

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]
  {α : Type}

omit [DecidableEq K] in
theorem reaches_drawPoint (b : α) :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α) (γ : Fin n → K),
      Reaches (next γ) b → Reaches (drawPoint n T next) b
  | 0, _, _, γ, h => by
      obtain rfl : γ = Fin.elim0 := Subsingleton.elim _ _
      exact h
  | n + 1, _, _, γ, h =>
      ⟨γ 0, reaches_drawPoint b n _ _ (Fin.tail γ) (by rwa [Fin.cons_self_tail])⟩

omit [DecidableEq K] in
theorem reaches_drawPoints (b : α) :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α)
      (τs : Fin l → Fin n → K), Reaches (next τs) b → Reaches (drawPoints l T next) b
  | 0, _, _, τs, h => by
      obtain rfl : τs = Fin.elim0 := Subsingleton.elim _ _
      exact h
  | l + 1, _, _, τs, h =>
      reaches_drawPoint b n _ _ (τs 0)
        (reaches_drawPoints b l _ _ (Fin.tail τs) (by rwa [Fin.cons_self_tail]))

/-- Messages and challenges that pass `roundsAccept` are a play of `Compression.Game.sumcheck`
that ends at the challenges and the last claim. -/
theorem reaches_sumcheck (D : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (claim : K) (msgs : Fin n → Fin (D + 1) → K) (cs : Fin n → K)
      (value : K), roundsAccept n msgs cs claim value →
        Reaches (sumcheck D round n point claim) (some (point ++ List.ofFn cs, value))
  | 0, point, claim, _, _, value, hacc => by
      change claim = value at hacc
      subst hacc
      change some (point, claim) = _
      simp
  | n + 1, point, claim, msgs, cs, value, hacc => by
      obtain ⟨h0, hrest⟩ := hacc
      refine ⟨msgs 0, ?_⟩
      dsimp only
      rw [ite_eq_left h0]
      refine ⟨cs 0, ?_⟩
      have h := reaches_sumcheck D round n (point ++ [cs 0]) _ (Fin.tail msgs) (Fin.tail cs)
        value hrest
      have e : point ++ [cs 0] ++ List.ofFn (Fin.tail cs) = point ++ List.ofFn cs := by
        simp [List.ofFn_succ]
        rfl
      rwa [e] at h

variable [Algebra F K]

/-- Messages and challenges that pass `roundsAccept` are a play of `firstRounds`. -/
theorem reaches_firstRounds {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (b : Option β) :
    ∀ (r : ℕ) (L : Level K m κ ν r) (claim : K) (next : (Fin r → K) → K → Game (Option β))
      (msgs : Fin r → Fin (P.roundDegree + 1) → K) (γ : Fin r → K) (final : K),
      roundsAccept r msgs γ claim final → Reaches (next γ final) b →
        Reaches (firstRounds P r L claim next) b
  | 0, _, claim, _, _, γ, final, hacc, h => by
      obtain rfl : γ = Fin.elim0 := Subsingleton.elim _ _
      change claim = final at hacc
      subst hacc
      exact h
  | r + 1, _, _, _, msgs, γ, final, hacc, h => by
      obtain ⟨h0, hrest⟩ := hacc
      refine ⟨msgs 0, ?_⟩
      dsimp only
      rw [ite_eq_left h0]
      exact ⟨γ 0, reaches_firstRounds P b r _ _ _ (Fin.tail msgs) (Fin.tail γ) final hrest
        (by rwa [Fin.cons_self_tail])⟩

/-- **An accepting transcript is a play of `stepGame`**, the converse of `stepGame_ends`. If the
decision `StepAccepts` holds on the step's claims, the messages `M`, the challenges `ch` and the
symbols of the step's words at the shift queries, then some play of `stepGame` ends in the
outcome of that input, those challenges, and the new word, `η` and `µ` of `M`. -/
theorem stepGame_reaches (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (τs : Fin l₁ → Fin m → K)
    (M : StepMessages K P.roundDegree lam ν) (ch : StepChallenges K lam ν t ρ)
    (h : StepAccepts P (I.claims P.system μs τs) M ch fun j i => I.words i (ch.shift j)) :
    Reaches (stepGame P) (some ⟨I, μs, τs, ch, M.newWord, M.η, M.μ⟩) := by
  obtain ⟨h1, h2⟩ := h
  refine ⟨I, μs, reaches_drawPoints _ l₁ _ _ τs ?_⟩
  refine reaches_drawPoint _ lam _ _ ch.τ ⟨ch.ω, ?_⟩
  refine reaches_firstRounds P _ lam _ _ _ M.first ch.γ _ h1 ?_
  refine ⟨(M.newWord, M.ν₀, M.η), ?_⟩
  dsimp only
  rw [ite_eq_left rfl]
  refine ⟨ch.shift, reaches_drawPoint _ ρ _ _ ch.ξ ?_⟩
  refine reaches_bind (reaches_sumcheck 2 _ ν [] _ M.second ch.α _ h2) ?_
  refine ⟨M.μ, ?_⟩
  dsimp only [afterSecond]
  rw [List.nil_append, listPoint_ofFn, ite_eq_left rfl]
  rfl

end Path

section Sound

variable [Algebra F K] [Fintype K] [DecidableEq K] [DecidableEq F] {e : ℕ}

/-- **The accumulation step's game avoids the failure of extraction** (ePrint 2025/753,
Theorem 9.1 with Construction 9.5, within unique decoding). The code is the extension to `K` of
a code `C₀` over `F`, read on the cube, of distance `d` with `2 · radius < d`, and `ec` corrects
its erasures. Every play that avoids the bad sets ends in `none` or in an outcome with
`Extracts`: from any codeword within the radius of the new word of which the new claim holds,
`stepExtract` returns fresh witnesses over `F` that satisfy the system, and old accumulator
witnesses of which the old claims hold, each within the radius of its word. The fresh witnesses
are over `F` because the fresh words of a `StepInput` are. -/
theorem stepGame_avoids (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (coords : K ≃ₗ[F] (Fin e → F))
    (hcode : P.code = (C₀.extend K).onCube)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range P.code.encode) d ec) :
    (stepGame P).Avoids fun res => ∀ o, res = some o → Extracts P C₀ coords ec o := by
  have hnone : ∀ o : Outcome F K m κ ν lam l₁ l₂ t ρ, none = some o → Extracts P C₀ coords ec o :=
    fun o h => by simp at h
  intro I μs
  refine drawPoints_avoids _ _ _ fun τs hτs => ?_
  unfold afterFresh
  refine drawPoint_avoids _ _ _ fun τ hτ ω hω => ?_
  refine firstRounds_avoids P hd he hnone lam _ _ _ fun γ final hfirst sent => ?_
  dsimp only
  split
  · rename_i hfinal
    intro shift hshift
    refine drawPoint_avoids _ _ _ fun ξ hξ => ?_
    rw [avoids_bind]
    refine ((sumcheck_avoids 2 ν _ _ (secondRound_truth ξ _ _) ν [] _ (by simp)).and_ends
      (sumcheck_ends 2 _ ν [] _)).mono fun res hres => ?_
    match res, hres with
    | none, _ => exact hnone
    | some (point, value), ⟨hsound, hlen⟩ =>
        intro μ
        dsimp only [afterSecond]
        split
        · rename_i hvalue
          obtain ⟨cs, hpoint, hcs⟩ := hlen point value rfl
          intro o ho
          obtain rfl := Option.some.inj ho
          refine extracts_of_good P C₀ coords hcode hd he hec _ sent.2.1 final hτs hτ hω hfirst hfinal
            hshift hξ fun hμ => ?_
          rw [← secondPartial_nil]
          by_contra hne
          refine hsound point value rfl (Ne.symm hne) ?_
          dsimp only at hμ
          rw [hvalue, secondPartial_full _ _ _ (by rw [hpoint]; simp [hcs]), secondSummand, hμ]
          exact mul_comm _ _
        · exact hnone
  · exact hnone

omit [Algebra F K] [DecidableEq K] [DecidableEq F] in
theorem stepError_nonneg (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (err : ℚ) :
    0 ≤ stepError P err :=
  le_trans (by positivity) (le_max_right _ _ : (2 : ℝ) / Fintype.card K ≤ stepError P err)

/-- **State-restoration knowledge soundness of the accumulation step** (ePrint 2025/753,
Theorems 9.1 and B.4, within unique decoding). The code is the extension to `K` of a code `C₀`
over `F`, read on the cube, of distance `d` with `2 · radius < d`; `ec` corrects its erasures;
the system has degree at most the declared one; and the pair generator has mutual correlated
agreement at the radius with error `err`. Against every prover that asks for at most `q`
challenges and then names a path, the probability that the path ends in an outcome without
`Extracts` is at most `q · stepError P err`. -/
theorem step_restore_sound (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (coords : K ≃ₗ[F] (Fin e → F))
    (hcode : P.code = (C₀.extend K).onCube)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range P.code.encode) d ec)
    (hdeg : P.system.degree ≤ P.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range P.code.encode) (pairGen (F := K)) P.radius err)
    (st : Strategy (Option (Option (Outcome F K m κ ν lam l₁ l₂ t ρ)))) (q : ℕ) :
    prob st (restore (stepGame P) q [])
        (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o → Extracts P C₀ coords ec o) ≤
      q * stepError P err :=
  restore_sound _ st _ _ (stepGame_avoids P C₀ coords hcode hd he hec)
    (stepGame_densityLe P hdeg herr hmca) (stepError_nonneg P err) q

end Sound

end ProtogaLattice.Protocols.HashAccumulation
