import ProtogaLattice.Spec.Accumulation.Hash.Game
import ProtogaLattice.Proofs.Accumulation.Hash.RoundSound
import ProtogaLattice.Proofs.Accumulation.Hash.Step
import ProtogaLattice.Proofs.Compression.Game.Completeness
import ProtogaLattice.Proofs.Transcript.Code.AgreementPairs
import ProtogaLattice.Proofs.Transcript.Code.Distance
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.ZeroCheck
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Shift

/-!
# The accumulation step's game: its bad sets, its verifier and its honest prover

Paper: ePrint 2025/753, Construction 9.4 on the claims of Construction 10.4, with the per-round
errors of Lemmas 5.11, 6.6, 7.3 and 8.4. The game is `stepGame`
(`Spec.Accumulation.Hash.Game`). This file proves what is direct from the library. That every
path that avoids the bad sets ends in an extractable outcome is a later unit.

* **Candidates.** `near_unique`, `candidate_eq`, `nearest_eq`: with distance `d` and `2 e < d`,
  the candidate of a family of words is the only family of messages `Near` it.
* **Zerocheck points.** `density_collapseSet_le`, `density_pairBad_le`: each drawn coordinate, and
  `ω`, is bad with density at most `1 / |K|` (from `density_foldHead_eq_zero_le` and
  `density_line_eq_zero_le`). `drawPoint_avoids`, `drawPoints_avoids`, `pair_ne_zero`: outside
  the bad sets a table that is not zero has a multilinear extension that is not zero at the point.
* **The first sum-check.** `Level.round_polyFn`, `Level.round_halves`,
  `Level.round_eq_sum_fold`: the true round function of a level has the round degree, its halves
  add to the level's true claim, and its value at `c` is the folded level's true claim.
  `density_firstBad_le`: a round's draw is bad with density at most `D₁ / |K| + 2^r · err`
  (`density_agreeSet_le` and `MutualCorrelatedAgreement.pairs_le`).
* **The shift queries.** `density_shiftBad_le`: at most `((2^ν − e − 1) / 2^ν)^t`
  (`shift_density_word`).
* **The whole game.** `stepGame_densityLe`: every draw has density at most `stepError`.
  `stepGame_ends`: an outcome of the game passes the verifier's decision `StepAccepts`.
  `stepGame_complete`: the honest prover of `accumulate` wins on every challenge sequence, and
  the outcome's new claim and word are those of `accumulate`.

The honest prover's fresh words are over `F`, and `stepGame_complete` assumes that each lifts to
the code's word of its witness. For the extension of a code over `F` that is `freshWord_extend`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ r n e d : ℕ}

section Candidates

variable {I : Type*} {C : LinearCode K k ν} {f : I → (Fin ν → Bool) → K} {w w₁ w₂ : I → Fin k → K}

/-- The codewords of a family of messages are `Near` themselves. -/
theorem near_encode (C : LinearCode K k ν) (e : ℕ) (w : I → Fin k → K) :
    Near C e (fun i => C.encode (w i)) w :=
  ⟨univ, by simp, fun _ _ _ => rfl⟩

/-- A member of a `Near` family is `Near` its word. -/
theorem Near.row (h : Near C e f w) (i : I) : Near C e (fun _ : Unit => f i) fun _ => w i := by
  obtain ⟨T, hT, hon⟩ := h
  exact ⟨T, hT, fun _ => hon i⟩

theorem candidate_near (h : ∃ w, Near C e f w) : Near C e f (candidate C e f) := by
  unfold candidate
  rw [dite_eq_left h]
  exact h.choose_spec

variable [DecidableEq K]

/-- Within unique decoding at most one family of messages is `Near` a family of words. -/
theorem near_unique (hd : HasDist (Set.range C.encode) d) (he : 2 * e < d) (h₁ : Near C e f w₁)
    (h₂ : Near C e f w₂) : w₁ = w₂ := by
  obtain ⟨T₁, hT₁, a₁⟩ := h₁
  obtain ⟨T₂, hT₂, a₂⟩ := h₂
  funext i
  apply C.injective
  by_contra hne
  have hdist := hd _ ⟨_, rfl⟩ _ ⟨_, rfl⟩ hne
  have hsub : (univ.filter fun x => C.encode (w₁ i) x ≠ C.encode (w₂ i) x) ⊆ T₁ᶜ ∪ T₂ᶜ := by
    intro x hx
    simp only [mem_filter, mem_univ, true_and] at hx
    simp only [mem_union, mem_compl]
    by_contra hcon
    push Not at hcon
    exact hx ((a₁ i x hcon.1).trans (a₂ i x hcon.2).symm)
  have hcard := (card_le_card hsub).trans (card_union_le _ _)
  unfold hammingDist at hdist
  omega

/-- Within unique decoding the candidate of a family of words is the family of messages that is
`Near` it. -/
theorem candidate_eq (hd : HasDist (Set.range C.encode) d) (he : 2 * e < d) (h : Near C e f w) :
    candidate C e f = w :=
  near_unique hd he (candidate_near ⟨w, h⟩) h

/-- Within unique decoding the candidate of one word is the message that is `Near` it. -/
theorem nearest_eq (hd : HasDist (Set.range C.encode) d) (he : 2 * e < d)
    {g : (Fin ν → Bool) → K} {v : Fin k → K} (h : Near C e (fun _ : Unit => g) fun _ => v) :
    nearest C e g = v :=
  congrFun (candidate_eq hd he h) ()

end Candidates

section Points

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]
  {α : Type}

omit [DecidableEq K] in
/-- A coordinate of a zerocheck point is bad with density at most `1 / |K|`. -/
theorem density_collapseSet_le (T : (Fin (n + 1) → Bool) → V) :
    density (collapseSet (K := K) T) ≤ 1 / Fintype.card K := by
  unfold collapseSet
  split_ifs with h
  · rw [density_empty]
    positivity
  · exact density_foldHead_eq_zero_le h

omit [DecidableEq K] in
/-- Outside the bad set a table that is not zero folds to a table that is not zero. -/
theorem foldHead_ne_zero {T : (Fin (n + 1) → Bool) → V} {c : K} (hc : c ∉ collapseSet T)
    (hT : T ≠ 0) : foldHead c T ≠ 0 := by
  unfold collapseSet at hc
  rw [ite_eq_right hT] at hc
  simpa using hc

omit [DecidableEq K] in
/-- On a path that avoids the bad sets, the point drawn against a table that is not zero is not a
zero of the table's multilinear extension. -/
theorem drawPoint_avoids {Q : α → Prop} :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      (∀ γ, (T ≠ 0 → mlFold γ T ≠ 0) → (next γ).Avoids Q) → (drawPoint n T next).Avoids Q
  | 0, T, next, h => h _ fun hT hz => hT (funext fun i => (mlFold_zero _ T i).symm.trans hz)
  | n + 1, T, next, h => fun c hc =>
      drawPoint_avoids n (foldHead c T) _ fun γ hγ =>
        h _ fun hT => by
          rw [mlFold_cons]
          exact hγ (foldHead_ne_zero hc hT)

omit [DecidableEq K] in
theorem drawPoint_densityLe {ε : ℝ} (hε : 1 / Fintype.card K ≤ ε) :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      (∀ γ, (next γ).DensityLe ε) → (drawPoint n T next).DensityLe ε
  | 0, _, _, h => h _
  | n + 1, T, _, h =>
      ⟨(density_collapseSet_le T).trans hε, fun c =>
        drawPoint_densityLe hε n (foldHead c T) _ fun _ => h _⟩

omit [DecidableEq K] in
theorem drawPoint_ends {Q : α → Prop} :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      (∀ γ, (next γ).Ends Q) → (drawPoint n T next).Ends Q
  | 0, _, _, h => h _
  | n + 1, T, _, h => fun c => drawPoint_ends n (foldHead c T) _ fun _ => h _

omit [DecidableEq K] in
theorem drawPoint_canEnsure {Q : α → Prop} :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      (∀ γ, CanEnsure (next γ) Q) → CanEnsure (drawPoint n T next) Q
  | 0, _, _, h => h _
  | n + 1, T, _, h => fun c => drawPoint_canEnsure n (foldHead c T) _ fun _ => h _

omit [DecidableEq K] in
theorem drawPoints_avoids {Q : α → Prop} :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      (∀ τs, (∀ j, T j ≠ 0 → mlFold (τs j) (T j) ≠ 0) → (next τs).Avoids Q) →
        (drawPoints l T next).Avoids Q
  | 0, _, _, h => h _ fun j => j.elim0
  | l + 1, T, _, h =>
      drawPoint_avoids n (T 0) _ fun τ hτ =>
        drawPoints_avoids l (Fin.tail T) _ fun τs hτs =>
          h _ fun j => Fin.cases (by simpa only [Fin.cons_zero] using hτ)
            (fun j => by rw [Fin.cons_succ]; exact hτs j) j

omit [DecidableEq K] in
theorem drawPoints_densityLe {ε : ℝ} (hε : 1 / Fintype.card K ≤ ε) :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      (∀ τs, (next τs).DensityLe ε) → (drawPoints l T next).DensityLe ε
  | 0, _, _, h => h _
  | l + 1, T, _, h =>
      drawPoint_densityLe hε n (T 0) _ fun _ =>
        drawPoints_densityLe hε l (Fin.tail T) _ fun _ => h _

omit [DecidableEq K] in
theorem drawPoints_ends {Q : α → Prop} :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      (∀ τs, (next τs).Ends Q) → (drawPoints l T next).Ends Q
  | 0, _, _, h => h _
  | l + 1, T, _, h =>
      drawPoint_ends n (T 0) _ fun _ => drawPoints_ends l (Fin.tail T) _ fun _ => h _

omit [DecidableEq K] in
theorem drawPoints_canEnsure {Q : α → Prop} :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      (∀ τs, CanEnsure (next τs) Q) → CanEnsure (drawPoints l T next) Q
  | 0, _, _, h => h _
  | l + 1, T, _, h =>
      drawPoint_canEnsure n (T 0) _ fun _ => drawPoints_canEnsure l (Fin.tail T) _ fun _ => h _

/-- The draw of `ω` is bad with density at most `1 / |K|`. -/
theorem density_pairBad_le (p : K × K) : density (pairBad p) ≤ 1 / Fintype.card K := by
  unfold pairBad
  split_ifs with h
  · rw [density_empty]
    positivity
  · refine density_line_eq_zero_le (V := K) ?_
    by_contra hcon
    push Not at hcon
    exact h (Prod.ext hcon.1 hcon.2)

/-- Outside the bad set a pair that is not zero has `a + ω b ≠ 0`. -/
theorem pair_ne_zero {p : K × K} {ω : K} (hω : ω ∉ pairBad p) (hp : p ≠ 0) :
    p.1 + ω * p.2 ≠ 0 := by
  unfold pairBad at hω
  rw [ite_eq_right hp] at hω
  simpa using hω

end Points

section First

variable [Algebra F K] {S : EquationSystem F m κ k} {C : LinearCode K k ν}

/-- The true round function of a level is a polynomial function of the first sum-check's
degree. -/
theorem Level.round_polyFn (S : EquationSystem F m κ k) (C : LinearCode K k ν)
    (L : Level K m κ ν (r + 1)) (w : (Fin (r + 1) → Bool) → Fin k → K) {dS : ℕ}
    (hd : S.degree ≤ dS) : PolyFn (firstDegree ν m dS) (L.round S C w) :=
  (PolyFn.const_mul L.factor (headRound_polyFn (levelSummand_coordPolyFn S L.ω _ w L.points
    L.circuitτ L.circuitX L.τ))).mono (firstDegree_mono ν m hd)

/-- The true round function's values at `0` and `1` add to the level's true claim. -/
theorem Level.round_halves (L : Level K m κ ν (r + 1)) (w : (Fin (r + 1) → Bool) → Fin k → K) :
    L.round S C w 0 + L.round S C w 1 = L.sum S C w := by
  unfold Level.round Level.sum
  rw [← mul_add, headRound_halves]

/-- The level's summand at a point that starts with `c` is the folded level's summand at the rest
of the point, for the folded messages. -/
theorem Level.summand_cons (L : Level K m κ ν (r + 1)) (w : (Fin (r + 1) → Bool) → Fin k → K)
    (c : K) (γ : Fin r → K) :
    L.factor * levelSummand S L.ω (fun i => C.encode (w i)) w L.points L.circuitτ L.circuitX L.τ
        (Fin.cons c γ) =
      (L.fold c).factor * levelSummand S (L.fold c).ω (fun i => C.encode (foldHead c w i))
        (foldHead c w) (L.fold c).points (L.fold c).circuitτ (L.fold c).circuitX (L.fold c).τ
        γ := by
  have henc : (fun i => C.encode (foldHead c w i)) = foldHead c fun i => C.encode (w i) :=
    funext fun i => encode_foldHead C c w i
  unfold Level.fold
  simp only
  rw [henc]
  conv_lhs => rw [← Fin.cons_self_tail L.τ]
  rw [levelSummand_cons, mul_assoc]

/-- The true round function at `c` is the folded level's true claim for the folded messages
(ePrint 2025/753, proof of Lemma 6.6: `∑_i Smd_{j−1}[v, (γ_j, i)] = Sum_j[fold v]`). -/
theorem Level.round_eq_sum_fold (L : Level K m κ ν (r + 1))
    (w : (Fin (r + 1) → Bool) → Fin k → K) (c : K) :
    L.round S C w c = (L.fold c).sum S C (foldHead c w) := by
  unfold Level.round Level.sum headRound
  rw [mul_sum, mul_sum]
  exact sum_congr rfl fun i _ => L.summand_cons w c (cube i)

variable [Fintype K] [DecidableEq K]

/-- **The draw of a round of the first sum-check is bad with density at most
`D₁ / |K| + 2^r · err`**, with `D₁` the round degree, `2^r` the number of pairs that the round
folds and `err` the error of mutual correlated agreement (ePrint 2025/753, Lemma 6.6's
`ε_sum`, within unique decoding). -/
theorem density_firstBad_le (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree) {err : ℚ}
    (hmca : MutualCorrelatedAgreement (Set.range P.code.encode) (pairGen (F := K)) P.radius err)
    (L : Level K m κ ν (r + 1)) (msg : Fin (P.roundDegree + 1) → K) :
    density (firstBad P L msg) ≤ P.roundDegree / Fintype.card K + 2 ^ r * (err : ℝ) := by
  classical
  unfold firstBad
  refine (density_union_le _ _).trans (add_le_add (density_agreeSet_le (polyFn_coeffPoly msg)
    (L.round_polyFn P.system P.code _ hdeg)) ?_)
  have hq := hmca.pairs_le (N := 2 ^ r) fun i => headPair L.words ((binEquiv r).symm i)
  have hset : (univ.filter fun c : K => ∃ i, AgreementFails (Set.range P.code.encode)
      (headPair L.words i) P.radius (pairGen c)) = univ.filter fun c : K => ∃ i : Fin (2 ^ r),
      AgreementFails (Set.range P.code.encode) (headPair L.words ((binEquiv r).symm i)) P.radius
        (pairGen c) := by
    ext c
    simp only [mem_filter, mem_univ, true_and]
    exact ⟨fun ⟨i, hi⟩ => ⟨binEquiv r i, by simpa using hi⟩, fun ⟨i, hi⟩ => ⟨_, hi⟩⟩
  rw [hset]
  unfold density
  rw [div_le_iff₀ (by positivity)]
  have hr := (Rat.cast_le (K := ℝ)).mpr hq
  push_cast at hr
  exact hr

theorem firstRounds_densityLe {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range P.code.encode) (pairGen (F := K)) P.radius err)
    {ε : ℝ} :
    ∀ (r : ℕ) (L : Level K m κ ν r) (claim : K) (next : (Fin r → K) → K → Game (Option β)),
      P.roundDegree / Fintype.card K + 2 ^ (r - 1) * (err : ℝ) ≤ ε →
        (∀ γ final, (next γ final).DensityLe ε) → (firstRounds P r L claim next).DensityLe ε
  | 0, _, _, _, _, h => h _ _
  | r + 1, L, claim, next, hε, h => fun msg => by
      have herr' : (0 : ℝ) ≤ err := by exact_mod_cast herr
      dsimp only [firstRounds]
      split
      · refine ⟨(density_firstBad_le P hdeg hmca L msg).trans hε, fun c => ?_⟩
        refine firstRounds_densityLe P hdeg herr hmca r _ _ _ (le_trans ?_ hε) fun _ _ => h _ _
        have : (2 : ℝ) ^ (r - 1) ≤ 2 ^ r := pow_le_pow_right₀ (by norm_num) (Nat.sub_le r 1)
        have h2 := mul_le_mul_of_nonneg_right this herr'
        simp only [Nat.add_sub_cancel]
        linarith
      · trivial

theorem firstRounds_ends {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    {Q : Option β → Prop} (hnone : Q none) :
    ∀ (r : ℕ) (L : Level K m κ ν r) (claim : K) (next : (Fin r → K) → K → Game (Option β)),
      (∀ (msgs : Fin r → Fin (P.roundDegree + 1) → K) γ final,
        roundsAccept r msgs γ claim final → (next γ final).Ends Q) →
        (firstRounds P r L claim next).Ends Q
  | 0, _, claim, _, h => h Fin.elim0 Fin.elim0 claim rfl
  | r + 1, L, claim, next, h => fun msg => by
      dsimp only [firstRounds]
      split
      · rename_i hcheck
        intro c
        exact firstRounds_ends P hnone r _ _ _ fun msgs γ final hacc =>
          h (Fin.cons msg msgs) (Fin.cons c γ) final
            ⟨by simpa using hcheck, by simpa [Fin.tail_cons] using hacc⟩
      · exact hnone

/-- **The honest prover passes the first sum-check.** From a level's true claim for the messages
`w`, the prover that sends each level's true round function for the folded messages reaches, at
every `γ`, the level's summand at `γ`. -/
theorem firstRounds_canEnsure {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree) {Q : Option β → Prop} :
    ∀ (r : ℕ) (L : Level K m κ ν r) (w : (Fin r → Bool) → Fin k → K)
      (next : (Fin r → K) → K → Game (Option β)),
      (∀ γ, CanEnsure (next γ (L.factor * levelSummand P.system L.ω
        (fun i => P.code.encode (w i)) w L.points L.circuitτ L.circuitX L.τ γ)) Q) →
        CanEnsure (firstRounds P r L (L.sum P.system P.code w) next) Q
  | 0, L, w, next, h => by
      have hsum : L.sum P.system P.code w = L.factor * levelSummand P.system L.ω
          (fun i => P.code.encode (w i)) w L.points L.circuitτ L.circuitX L.τ Fin.elim0 := by
        unfold Level.sum
        rw [Fintype.sum_unique]
        congr 2
        exact Subsingleton.elim _ _
      unfold firstRounds
      rw [hsum]
      exact h _
  | r + 1, L, w, next, h => by
      have hpoly := L.round_polyFn P.system P.code w hdeg
      have heval : ∀ c, (coeffPoly fun i : Fin (P.roundDegree + 1) =>
          (fnPoly P.roundDegree (L.round P.system P.code w)).coeff i).eval c =
          L.round P.system P.code w c := fun c => by
        rw [coeffPoly_coeff _ (fnPoly_natDegree_le _ _)]
        exact fnPoly_eval hpoly c
      refine ⟨fun i => (fnPoly P.roundDegree (L.round P.system P.code w)).coeff i, ?_⟩
      dsimp only
      rw [heval 0, heval 1, L.round_halves, ite_eq_left rfl]
      intro c
      dsimp only
      rw [heval c, L.round_eq_sum_fold]
      exact firstRounds_canEnsure P hdeg r (L.fold c) (foldHead c w) _ fun γ => by
        rw [← L.summand_cons]
        exact h _

end First

section Shift

variable [Fintype K] [DecidableEq K]

omit [Field K] [Fintype K] in
/-- **The draw of the shift queries is bad with density at most `((n − e − 1) / n)^t`**, at
`n = 2^ν` positions (ePrint 2025/753, Lemma 7.3's `ε_shift = (1 − δ)^t`). -/
theorem density_shiftBad_le (e t : ℕ) (u g : (Fin ν → Bool) → K) :
    density (shiftBad e t u g) ≤ (((2 ^ ν - e - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ t := by
  unfold shiftBad
  split_ifs with h
  · simpa using shift_density_word h t
  · rw [density_empty]
    positivity

end Shift

section SumCheck

variable [Fintype K] [DecidableEq K]

/-- An accepted run of `Compression.Game.sumcheck` passes the decision `roundsAccept` on its
messages and challenges. -/
theorem sumcheck_accepts (d : ℕ) (round : List K → K[X]) :
    ∀ (n : ℕ) (point : List K) (claim : K), (sumcheck d round n point claim).Ends fun res =>
      ∀ final value, res = some (final, value) →
        ∃ (msgs : Fin n → Fin (d + 1) → K) (cs : Fin n → K),
          final = point ++ List.ofFn cs ∧ roundsAccept n msgs cs claim value
  | 0, point, claim => fun final value h => by
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨Fin.elim0, Fin.elim0, by simp [h.1], h.2⟩
  | n + 1, point, claim => fun msg => by
      dsimp only
      split
      · rename_i hc
        intro c
        refine (sumcheck_accepts d round n (point ++ [c]) _).mono ?_
        intro res h final value heq
        obtain ⟨msgs, cs, rfl, hacc⟩ := h final value heq
        exact ⟨Fin.cons msg msgs, Fin.cons c cs, by simp [List.ofFn_succ],
          by simpa using hc, by simpa [Fin.tail_cons] using hacc⟩
      · intro final value h
        simp at h

/-- What a prover can ensure in a sum-check does not depend on the bad sets of its draws. -/
theorem sumcheck_canEnsure_congr {d : ℕ} (round round' : List K → K[X])
    {Q : Option (List K × K) → Prop} :
    ∀ (n : ℕ) (point : List K) (claim : K), CanEnsure (sumcheck d round n point claim) Q →
      CanEnsure (sumcheck d round' n point claim) Q
  | 0, _, _, h => h
  | n + 1, point, claim, ⟨msg, hmsg⟩ => by
      refine ⟨msg, ?_⟩
      dsimp only at hmsg ⊢
      by_cases hc : (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim
      · rw [ite_eq_left hc] at hmsg ⊢
        exact fun c => sumcheck_canEnsure_congr round round' n _ _ (hmsg c)
      · rw [ite_eq_right hc] at hmsg ⊢
        exact hmsg

end SumCheck

section Step

variable [Algebra F K] [Fintype K] [DecidableEq K]

/-- The largest density of a bad set of `stepGame`, with `err` the error of mutual correlated
agreement: a round of the first sum-check, the shift queries, and a round of the second
sum-check. A coordinate of a zerocheck point has density `1 / |K|`, below the last. -/
noncomputable def stepError (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) (err : ℚ) : ℝ :=
  max (max (P.roundDegree / Fintype.card K + 2 ^ (lam - 1) * (err : ℝ))
    ((((2 ^ ν - P.radius - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ t)) (2 / Fintype.card K)

omit [Fintype K] in
theorem afterSecond_densityLe {β : Type} (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (finish : (Fin ν → K) → K → β) (ε : ℝ) :
    ∀ res, (afterSecond ξ ζs finish res).DensityLe ε
  | none => trivial
  | some (_, _) => fun μ => by
      dsimp only [afterSecond]
      split <;> trivial

/-- **Each draw of `stepGame` is bad with density at most `stepError`**, under mutual correlated
agreement of the pair generator at the game's radius. -/
theorem stepGame_densityLe (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree) {err : ℚ} (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range P.code.encode) (pairGen (F := K)) P.radius err) :
    (stepGame P).DensityLe (stepError P err) := by
  have hsecond : (2 : ℝ) / Fintype.card K ≤ stepError P err := le_max_right _ _
  have hone : (1 : ℝ) / Fintype.card K ≤ stepError P err :=
    (div_le_div_of_nonneg_right (by norm_num) (by positivity)).trans hsecond
  intro I μs
  refine drawPoints_densityLe hone _ _ _ fun τs => ?_
  refine drawPoint_densityLe hone _ _ _ fun τ => ⟨(density_pairBad_le _).trans hone, fun ω => ?_⟩
  refine firstRounds_densityLe P hdeg herr hmca lam _ _ _
    ((le_max_left _ _).trans (le_max_left _ _)) fun γ final sent => ?_
  dsimp only
  split
  · refine ⟨(density_shiftBad_le _ _ _ _).trans ((le_max_right _ _).trans (le_max_left _ _)),
      fun shift => drawPoint_densityLe hone _ _ _ fun ξ => ?_⟩
    refine densityLe_bind (P := fun _ => True) ?_ (Ends.of_forall (fun _ => trivial) _)
      fun res _ => afterSecond_densityLe _ _ _ _ res
    refine (sumcheck_densityLe 2 ν _ (secondRound_truth _ _ _).degree ν [] _ (by simp)).mono ?_
    simpa using hsecond
  · trivial

/-- **An accepted run of `stepGame` is an accepting run of the verifier**: every outcome comes
with round messages of the two sum-checks and a `ν₀` on which the decision `StepAccepts` holds, at
the outcome's claims, challenges and new word, and the symbols of the words at the shift
queries. -/
theorem stepGame_ends (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) :
    (stepGame P).Ends fun res => ∀ o, res = some o →
      ∃ (first : Fin lam → Fin (P.roundDegree + 1) → K) (ν₀ : K) (second : Fin ν → Fin 3 → K),
        StepAccepts P (o.claims P) ⟨first, o.newWord, ν₀, o.η, second, o.μ⟩ o.ch
          fun j i => o.input.words i (o.ch.shift j) := by
  have hnone : ∀ o : Outcome F K m κ ν lam l₁ l₂ t ρ, none = some o →
      ∃ (first : Fin lam → Fin (P.roundDegree + 1) → K) (ν₀ : K) (second : Fin ν → Fin 3 → K),
        StepAccepts P (o.claims P) ⟨first, o.newWord, ν₀, o.η, second, o.μ⟩ o.ch
          fun j i => o.input.words i (o.ch.shift j) := fun o h => by simp at h
  intro I μs
  refine drawPoints_ends _ _ _ fun τs => drawPoint_ends _ _ _ fun τ ω => ?_
  refine firstRounds_ends P hnone lam _ _ _ fun first γ final hfirst sent => ?_
  dsimp only
  split
  · rename_i hfinal
    intro shift
    refine drawPoint_ends _ _ _ fun ξ => ?_
    rw [ends_bind]
    refine (sumcheck_accepts 2 _ ν [] _).mono fun res hres => ?_
    match res, hres with
    | none, _ => exact hnone
    | some (point, value), hres =>
        intro μ
        dsimp only [afterSecond]
        split
        · rename_i hvalue
          obtain ⟨second, cs, hpoint, hsecond⟩ := hres point value rfl
          have hα : listPoint point = cs := by rw [hpoint, List.nil_append, listPoint_ofFn]
          intro o ho
          obtain rfl := Option.some.inj ho
          exact ⟨first, sent.2.1, second, hfinal ▸ hfirst, by
            rw [hα] at hvalue ⊢
            exact hvalue ▸ hsecond⟩
        · exact hnone
  · exact hnone

end Step

section Honest

variable [Algebra F K] {Root : Type*}

/-- A sum of a family of symbols is the symbol of the sum of the family of words. -/
theorem mlFold_symbol {ι : Type*} (γ : Fin lam → K) (v : (Fin lam → Bool) → ι → K) (x : ι) :
    (mlFold γ fun i => v i x) = mlFold γ v x := by
  rw [mlFold_apply]
  rfl

/-- The claims of the game on the honest prover's input and targets are the claims of
`accumulate`. -/
theorem claims_eq_stepClaims (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (fs : Fin l₁ → (Fin ν → Bool) → F) (olds : Fin l₂ → AccInstance Root K m κ ν)
    (oldWs : Fin l₂ → AccWitness K k ν) :
    (⟨xs, fs, fun j => (olds j).claim, fun j => (oldWs j).word⟩ :
        StepInput F K m κ ν l₁ l₂).claims S (fun j => mleVal (freshWord C (ws j)) 0) τs =
      stepClaims (lam := lam) C S τs xs ws olds oldWs := by
  funext i
  unfold StepInput.claims stepClaims stepOpened padCube
  split_ifs with h
  · dsimp only
    generalize (⟨(binEquiv lam i).val, h⟩ : Fin (l₁ + l₂)) = q
    refine Fin.addCases (fun a => ?_) (fun b => ?_) q
    · rw [Fin.append_left, Fin.append_left]
      rfl
    · rw [Fin.append_right, Fin.append_right]
  · rfl

/-- The words of the game on the honest prover's input are the words of `accumulate`, when each
fresh word over `F` lifts to the code's word of its witness. -/
theorem words_eq_stepWitnesses (C : LinearCode K k ν) (S : EquationSystem F m κ k)
    (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F)
    (fs : Fin l₁ → (Fin ν → Bool) → F) (hfs : ∀ j, liftWord K (fs j) = freshWord C (ws j))
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν) :
    (⟨xs, fs, fun j => (olds j).claim, fun j => (oldWs j).word⟩ :
        StepInput F K m κ ν l₁ l₂).words (lam := lam) =
      fun i => (stepWitnesses C S τs xs ws olds oldWs i).word := by
  funext i
  unfold StepInput.words stepWitnesses stepOpened padCube
  split_ifs with h
  · dsimp only
    generalize (⟨(binEquiv lam i).val, h⟩ : Fin (l₁ + l₂)) = q
    refine Fin.addCases (fun a => ?_) (fun b => ?_) q
    · rw [Fin.append_left, Fin.append_left]
      exact hfs a
    · rw [Fin.append_right, Fin.append_right]
  · rfl

/-- With the true values of a word at the evaluation points as the claimed values, `evalValues`
lists the word's multilinear extension at `evalPoints`. -/
theorem evalValues_eq_mleVal (h : 1 + s + t = 2 ^ ρ) (f : (Fin ν → Bool) → K) (ζ₀ : Fin ν → K)
    (shift : Fin t → Fin ν → Bool) :
    evalValues h (mleVal f ζ₀) (fun j => f (shift j)) =
      fun i => mleVal f (evalPoints h ζ₀ (fun _ => ζ₀) shift i) := by
  funext i
  unfold evalValues evalPoints
  generalize Fin.cast h.symm (binEquiv ρ i) = q
  refine Fin.addCases (fun a => ?_) (fun b => ?_) q
  · rw [Fin.append_left, Fin.append_left]
    refine Fin.addCases (fun a' => ?_) (fun b' => ?_) a
    · rw [Fin.append_left, Fin.append_left]
    · rw [Fin.append_right, Fin.append_right]
  · rw [Fin.append_right, Fin.append_right, mleVal_cube]

/-- A check that holds lets the prover go on. -/
theorem CanEnsure.ite_pos {α : Type} {c : Prop} [Decidable c] {a b : Game α} {Q : α → Prop}
    (hc : c) (h : CanEnsure a Q) : CanEnsure (if c then a else b) Q := by
  rwa [ite_eq_left hc]

variable [Fintype K] [DecidableEq K]

/-- **The honest prover of `accumulate` wins `stepGame` on every challenge sequence.** For fresh
pairs in the relation, with words over `F` that lift to the code's words of the witnesses, and
old accumulators in the accumulation relation, the prover can ensure that the game ends in an
outcome on that input whose new claim and new word are those of `accumulate` at the game's
challenges, an accumulator in the accumulation relation (`accumulate_complete`). -/
theorem stepGame_complete (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree) (commit : ((Fin ν → Bool) → K) → Root)
    (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F) (fs : Fin l₁ → (Fin ν → Bool) → F)
    (hfs : ∀ j, liftWord K (fs j) = freshWord P.code (ws j))
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν)
    (hsat : P.system.FamilySat xs ws)
    (hold : ∀ j, AccRelation commit P.code P.system (olds j) (oldWs j)) :
    CanEnsure (stepGame P) fun res => ∃ o, res = some o ∧
      o.input = ⟨xs, fs, fun j => (olds j).claim, fun j => (oldWs j).word⟩ ∧
      o.newClaim P =
        (accumulate commit P.code P.system lam o.τs o.ch.γ o.ch.α xs ws olds oldWs).1.claim ∧
      o.newWord =
        (accumulate commit P.code P.system lam o.τs o.ch.γ o.ch.α xs ws olds oldWs).2.word ∧
      AccRelation commit P.code P.system
        (accumulate commit P.code P.system lam o.τs o.ch.γ o.ch.α xs ws olds oldWs).1
        (accumulate commit P.code P.system lam o.τs o.ch.γ o.ch.α xs ws olds oldWs).2 := by
  refine ⟨⟨xs, fs, fun j => (olds j).claim, fun j => (oldWs j).word⟩,
    fun j => mleVal (freshWord P.code (ws j)) 0, ?_⟩
  refine drawPoints_canEnsure _ _ _ fun τs => ?_
  have hcs := claims_eq_stepClaims (lam := lam) P.code P.system τs xs ws fs olds oldWs
  have hws := words_eq_stepWitnesses (lam := lam) P.code P.system τs xs ws fs hfs olds oldWs
  have hv := stepOpened_valid (lam := lam) commit P.code P.system τs xs ws olds oldWs hsat hold
  have henc : (fun i => P.code.encode (stepWitnesses (lam := lam) P.code P.system τs xs ws olds
      oldWs i).msg) = fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).word :=
    funext fun i => (hv i).1
  unfold afterFresh
  rw [hcs, hws]
  refine drawPoint_canEnsure _ _ _ fun τ ω => ?_
  have hsum : firstTarget τ ω (stepClaims (lam := lam) P.code P.system τs xs ws olds oldWs) =
      (Level.start (stepClaims P.code P.system τs xs ws olds oldWs)
        (fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).word) τ ω).sum P.system
        P.code fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).msg := by
    unfold Level.sum Level.start
    dsimp only
    rw [henc, one_mul, ← firstSummand_eq_levelSummand]
    exact (sum_firstSummand P.code P.system τ ω (fun i => (hv i).1) fun i => (hv i).2).symm
  dsimp only
  rw [hsum]
  refine firstRounds_canEnsure P hdeg lam _ _ _ fun γ => ?_
  have hlast : (Level.start (stepClaims (lam := lam) P.code P.system τs xs ws olds oldWs)
      (fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).word) τ ω).factor *
      levelSummand P.system ω
        (fun i => P.code.encode (stepWitnesses P.code P.system τs xs ws olds oldWs i).msg)
        (fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).msg)
        (fun i => (stepClaims P.code P.system τs xs ws olds oldWs i).α)
        (fun i => (stepClaims P.code P.system τs xs ws olds oldWs i).τ)
        (fun i => (stepClaims P.code P.system τs xs ws olds oldWs i).x) τ γ =
      eqVal τ γ * (mleVal (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word
        (foldPoint γ (stepClaims P.code P.system τs xs ws olds oldWs)) +
        ω * (foldClaim P.system γ 0 (stepClaims P.code P.system τs xs ws olds oldWs)
          (stepWitnesses P.code P.system τs xs ws olds oldWs)).η) := by
    unfold Level.start
    dsimp only
    rw [henc, one_mul, ← firstSummand_eq_levelSummand]
    exact firstSummand_fold P.system τ ω γ 0 _ _
  refine ⟨((foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word,
    mleVal (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word
      (foldPoint γ (stepClaims P.code P.system τs xs ws olds oldWs)),
    (foldClaim P.system γ 0 (stepClaims P.code P.system τs xs ws olds oldWs)
      (stepWitnesses P.code P.system τs xs ws olds oldWs)).η), ?_⟩
  dsimp only [Level.start] at hlast ⊢
  refine CanEnsure.ite_pos hlast ?_
  intro shift
  refine drawPoint_canEnsure _ _ _ fun ξ => ?_
  rw [hcs, hws]
  have hvals : (evalValues P.points
      (mleVal (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word
        (foldPoint γ (stepClaims P.code P.system τs xs ws olds oldWs)))
      fun j => mlFold γ fun i => (stepWitnesses P.code P.system τs xs ws olds oldWs i).word
        (shift j)) = fun i =>
      mleVal (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word
        (stepPoints P.points (stepClaims P.code P.system τs xs ws olds oldWs) γ shift i) := by
    unfold stepPoints
    rw [← evalValues_eq_mleVal]
    congr 1
    funext j
    exact mlFold_symbol γ _ _
  rw [hvals]
  refine CanEnsure.bind (P := fun out => ∃ p, out = some (p, secondPartial ξ
      (stepPoints P.points (stepClaims P.code P.system τs xs ws olds oldWs) γ shift)
      (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word p) ∧
      p.length = ν) ?_ _ ?_
  · have hrun := sumcheck_complete (secondRound_truth ξ
      (stepPoints P.points (stepClaims P.code P.system τs xs ws olds oldWs) γ shift)
      (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word) ν [] (by simp)
    rw [secondPartial_nil, sum_secondSummand] at hrun
    exact sumcheck_canEnsure_congr _ _ ν [] _ hrun
  · rintro out ⟨p, rfl, hp⟩
    refine ⟨mleVal (foldWitness γ (stepWitnesses P.code P.system τs xs ws olds oldWs)).word
      (listPoint p), ?_⟩
    dsimp only [afterSecond]
    refine CanEnsure.ite_pos
      ((secondPartial_full _ _ _ (le_of_eq hp.symm)).trans (mul_comm _ _)) ?_
    refine ⟨_, rfl, rfl, ?_, rfl, ?_⟩
    · unfold Outcome.newClaim Outcome.claims
      dsimp only
      rw [hcs]
      rfl
    · exact (accumulate_complete (ρ := 0) commit P.code P.system τs xs ws olds oldWs P.fits hsat
        hold 0 γ 0 (listPoint p) 0 fun _ => 0).2.2.1

end Honest

end ProtogaLattice.Protocols.HashAccumulation
