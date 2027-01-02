import ProtogaLattice.Proofs.Accumulation.Hash.Game

/-!
# Playing the step's game against challenges that are functions of the messages

A Fiat-Shamir prover does not see a challenge before it sends the message that the challenge is
derived from, and each challenge is a function of the messages so far. `Coins` holds such
functions for `stepGame`, one for each squeeze of the compiled transcript
(`Spec.Accumulation.Hash.Compiled`), and `stepGame_play` turns what a prover can ensure in the
interactive game into one transcript: messages whose challenges are the functions' values, on
which the decision `StepAccepts` holds, and whose outcome has the property ensured.

* `canEnsure_of_drawPoint`, `canEnsure_of_drawPoints`, `canEnsure_of_bind`: what a prover can
  ensure before draws, it can ensure after any values of them.
* `firstRounds_play`, `sumcheck_play`: the rounds of a sum-check, the challenge of round `j` a
  function of the first `j + 1` messages.
* `Coins`, `Coins.challenges`, `stepGame_play`: the whole game.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ n : ℕ}

section Draws

variable [Fintype K] [DecidableEq K] {V : Type*} [AddCommGroup V] [Module K V] [DecidableEq V]
  {α : Type}

omit [DecidableEq K] in
theorem canEnsure_of_drawPoint {Q : α → Prop} :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      CanEnsure (drawPoint n T next) Q → ∀ γ, CanEnsure (next γ) Q
  | 0, _, _, h, γ => by
      obtain rfl : γ = Fin.elim0 := Subsingleton.elim _ _
      exact h
  | n + 1, T, next, h, γ => by
      have := canEnsure_of_drawPoint n (foldHead (γ 0) T) _ (h (γ 0)) (Fin.tail γ)
      rwa [Fin.cons_self_tail] at this

omit [DecidableEq K] in
theorem canEnsure_of_drawPoints {Q : α → Prop} :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      CanEnsure (drawPoints l T next) Q → ∀ τs, CanEnsure (next τs) Q
  | 0, _, _, h, τs => by
      obtain rfl : τs = Fin.elim0 := Subsingleton.elim _ _
      exact h
  | l + 1, T, next, h, τs => by
      have := canEnsure_of_drawPoints l (Fin.tail T) _
        (canEnsure_of_drawPoint n (T 0) _ h (τs 0)) (Fin.tail τs)
      rwa [Fin.cons_self_tail] at this

theorem canEnsure_of_bind {α β : Type} {g : Game α} {f : α → Game β} {Q : β → Prop}
    (h : CanEnsure (g.bind f) Q) : CanEnsure g fun a => CanEnsure (f a) Q := by
  induction g with
  | pure a => exact h
  | draw C bad next ih => exact fun c => ih c (h c)
  | recv M next ih =>
    obtain ⟨v, hv⟩ := h
    exact ⟨v, ih v hv⟩

end Draws

section Rounds

variable [Fintype K] [DecidableEq K]

/-- **A sum-check of `Compression.Game.sumcheck` against challenges that follow the messages.**
If the prover can ensure `Q`, which does not hold of a rejection, then for any function `c` there
are round messages that pass the round checks at the challenges `c` gives their prefixes, ending
in a point and a value of which `Q` holds. -/
theorem sumcheck_play (d : ℕ) (round : List K → K[X]) {Q : Option (List K × K) → Prop}
    (hQ : ¬ Q none) :
    ∀ (n : ℕ) (c : List (Fin (d + 1) → K) → K) (point : List K) (claim : K),
      CanEnsure (sumcheck d round n point claim) Q →
        ∃ (msgs : Fin n → Fin (d + 1) → K) (value : K),
          roundsAccept n msgs (fun j => c ((List.ofFn msgs).take (j + 1))) claim value ∧
          Q (some (point ++ List.ofFn fun j : Fin n => c ((List.ofFn msgs).take (j + 1)), value))
  | 0, c, point, claim, h => by
      have h' : Q (some (point, claim)) := h
      exact ⟨Fin.elim0, claim, rfl, by simpa using h'⟩
  | n + 1, c, point, claim, h => by
      obtain ⟨msg, hm⟩ := h
      dsimp only at hm
      by_cases hc : (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim
      · rw [ite_eq_left hc] at hm
        obtain ⟨msgs, value, hacc, hq⟩ := sumcheck_play d round hQ n (fun l => c (msg :: l))
          (point ++ [c [msg]]) _ (hm (c [msg]))
        have hγ : (fun j : Fin (n + 1) => c ((List.ofFn (Fin.cons msg msgs :
            Fin (n + 1) → Fin (d + 1) → K)).take (j + 1))) =
            Fin.cons (c [msg]) fun j => c (msg :: (List.ofFn msgs).take (j + 1)) := by
          funext j
          refine Fin.cases ?_ (fun j' => ?_) j <;> simp [List.ofFn_succ]
        refine ⟨Fin.cons msg msgs, value, ?_, ?_⟩
        · rw [hγ]
          exact ⟨by simpa using hc, by simpa [Fin.tail_cons] using hacc⟩
        · rw [hγ]
          simpa [List.ofFn_succ] using hq
      · rw [ite_eq_right hc] at hm
        exact absurd hm hQ

variable [Algebra F K]

/-- **The first sum-check against challenges that follow the messages.** If the prover can ensure
`Q`, which does not hold of a rejection, then for any function `c` there are round messages that
pass the round checks at the challenges `c` gives their prefixes, after which the prover can
still ensure `Q`. -/
theorem firstRounds_play {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    {Q : Option β → Prop} (hQ : ¬ Q none) :
    ∀ (r : ℕ) (c : List (Fin (P.roundDegree + 1) → K) → K) (L : Level K m κ ν r) (claim : K)
      (next : (Fin r → K) → K → Game (Option β)),
      CanEnsure (firstRounds P r L claim next) Q →
        ∃ (msgs : Fin r → Fin (P.roundDegree + 1) → K) (final : K),
          roundsAccept r msgs (fun j => c ((List.ofFn msgs).take (j + 1))) claim final ∧
          CanEnsure (next (fun j => c ((List.ofFn msgs).take (j + 1))) final) Q
  | 0, c, L, claim, next, h =>
      ⟨Fin.elim0, claim, rfl, by rwa [Subsingleton.elim (fun j : Fin 0 => _) Fin.elim0]⟩
  | r + 1, c, L, claim, next, h => by
      obtain ⟨msg, hm⟩ := h
      dsimp only at hm
      by_cases hc : (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim
      · rw [ite_eq_left hc] at hm
        obtain ⟨msgs, final, hacc, hq⟩ := firstRounds_play P hQ r (fun l => c (msg :: l))
          (L.fold (c [msg])) _ _ (hm (c [msg]))
        have hγ : (fun j : Fin (r + 1) => c ((List.ofFn (Fin.cons msg msgs :
            Fin (r + 1) → Fin (P.roundDegree + 1) → K)).take (j + 1))) =
            Fin.cons (c [msg]) fun j => c (msg :: (List.ofFn msgs).take (j + 1)) := by
          funext j
          refine Fin.cases ?_ (fun j' => ?_) j <;> simp [List.ofFn_succ]
        refine ⟨Fin.cons msg msgs, final, ?_, ?_⟩
        · rw [hγ]
          exact ⟨by simpa using hc, by simpa [Fin.tail_cons] using hacc⟩
        · rw [hγ]
          exact hq
      · rw [ite_eq_right hc] at hm
        exact absurd hm hQ

end Rounds

section Step

variable [Algebra F K]

/-- Challenges of `stepGame` as functions of the messages before them, one function for each
squeeze of the compiled transcript: `head` gives the `τ_i`, `τ` and `ω` from the input and the
fresh targets, `first` gives a round's `γ_j` from the first sum-check's messages so far, `mid`
gives the shift queries and `ξ` from the new word, `ν₀` and `η`, and `second` gives a round's
`α_j` from the second sum-check's messages so far. -/
structure Coins (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ) where
  head : StepInput F K m κ ν l₁ l₂ → (Fin l₁ → K) →
    (Fin l₁ → Fin m → K) × (Fin lam → K) × K
  first : StepInput F K m κ ν l₁ l₂ → (Fin l₁ → K) →
    List (Fin (P.roundDegree + 1) → K) → K
  mid : StepInput F K m κ ν l₁ l₂ → (Fin l₁ → K) → (Fin lam → Fin (P.roundDegree + 1) → K) →
    ((Fin ν → Bool) → K) × K × K → (Fin t → Fin ν → Bool) × (Fin ρ → K)
  second : StepInput F K m κ ν l₁ l₂ → (Fin l₁ → K) →
    (Fin lam → Fin (P.roundDegree + 1) → K) → ((Fin ν → Bool) → K) × K × K →
    List (Fin 3 → K) → K

/-- The `τ_i` and the challenges that the functions give an input, fresh targets and messages. -/
def Coins.challenges {P : StepParams F K m κ k ν lam l₁ l₂ s t ρ} (C : Coins P)
    (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K) (M : StepMessages K P.roundDegree lam ν) :
    (Fin l₁ → Fin m → K) × StepChallenges K lam ν t ρ :=
  ((C.head I μs).1,
    ⟨(C.head I μs).2.1, (C.head I μs).2.2,
      fun j => C.first I μs ((List.ofFn M.first).take (j + 1)),
      (C.mid I μs M.first (M.newWord, M.ν₀, M.η)).1,
      (C.mid I μs M.first (M.newWord, M.ν₀, M.η)).2,
      fun j => C.second I μs M.first (M.newWord, M.ν₀, M.η) ((List.ofFn M.second).take (j + 1))⟩)

variable [Fintype K] [DecidableEq K]

/-- **The step's game against challenges that follow the messages.** If a prover can ensure `Q`
in `stepGame`, and `Q` does not hold of a rejection, then for any challenge functions there are
an input, fresh targets and messages on which the decision `StepAccepts` holds at the challenges
the functions give them, with the symbols of the input's words at the shift queries, and `Q`
holds of the outcome. -/
theorem stepGame_play (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    {Q : Option (Outcome F K m κ ν lam l₁ l₂ t ρ) → Prop} (hQ : ¬ Q none) (C : Coins P)
    (h : CanEnsure (stepGame P) Q) :
    ∃ (I : StepInput F K m κ ν l₁ l₂) (μs : Fin l₁ → K)
      (M : StepMessages K P.roundDegree lam ν),
      StepAccepts P (I.claims P.system μs (C.challenges I μs M).1) M (C.challenges I μs M).2
          (fun j i => I.words i ((C.challenges I μs M).2.shift j)) ∧
        Q (some ⟨I, μs, (C.challenges I μs M).1, (C.challenges I μs M).2, M.newWord, M.η,
          M.μ⟩) := by
  obtain ⟨I, μs, h⟩ := h
  have h1 := canEnsure_of_drawPoints _ _ _ h (C.head I μs).1
  unfold afterFresh at h1
  have h3 := canEnsure_of_drawPoint _ _ _ h1 (C.head I μs).2.1 (C.head I μs).2.2
  obtain ⟨first, final, hfirst, h4⟩ := firstRounds_play P hQ lam (C.first I μs) _ _ _ h3
  unfold afterFirst at h4
  obtain ⟨sent, h5⟩ := h4
  dsimp only at h5
  split_ifs at h5 with hfin
  · have h6 := canEnsure_of_bind (canEnsure_of_drawPoint _ _ _
      (h5 (C.mid I μs first sent).1) (C.mid I μs first sent).2)
    obtain ⟨second, value, hsecond, h8⟩ := sumcheck_play (K := K) 2 _ (Q := fun a =>
      CanEnsure (afterSecond _ _ _ a) Q) hQ ν (C.second I μs first sent) [] _ h6
    obtain ⟨μ, h9⟩ := h8
    rw [List.nil_append, listPoint_ofFn] at h9
    beta_reduce at h9
    split_ifs at h9 with hval
    · exact ⟨I, μs, ⟨first, sent.1, sent.2.1, sent.2.2, second, μ⟩, ⟨hfin ▸ hfirst,
        hval ▸ hsecond⟩, h9⟩
    · exact absurd h9 hQ
  · exact absurd h5 hQ

end Step

end ProtogaLattice.Protocols.HashAccumulation
