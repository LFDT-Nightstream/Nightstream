import ProtogaLattice.Spec.Accumulation.Hash.Extract
import ProtogaLattice.Proofs.Accumulation.Hash.Game

/-!
# The invariant of the first sum-check of hash-based accumulation

Paper: ePrint 2025/753, proof of Lemma 6.6, the sum-check rounds, with one agreement set for
every round as Construction 9.5 has it. Within unique decoding.

* `first_round_step`: one round. Outside `firstBad`, messages that are `GoodAt` the folded level
  on a set `S₀` are the fold of messages that are `GoodAt` the level on `S₀`. Without the event
  of Definition 3.15 each word of the level agrees with a codeword on `S₀` (Claim 6.8), the fold
  of those codewords is the folded level's codeword because the two agree on `S₀`, and a round
  message that differs from the true one of the candidate has another value at the challenge
  (Claim 6.7).
* `Level.sum_zero`, `Level.last_cons`: the two ends of the induction over the rounds.
* `firstRounds_avoids`: every round. On a path that avoids the bad sets, a message whose codeword
  agrees with the fold by `γ` of the level's words on `S₀`, and for which the last claim is true
  (`Level.last`), is the fold by `γ` of messages `GoodAt` the level.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] [Algebra F K] {m κ k ν lam l₁ l₂ s t ρ r d : ℕ}

section Ends

variable {S : EquationSystem F m κ k} {C : LinearCode K k ν}

/-- With no round left the level's true claim is its last claim. -/
theorem Level.sum_zero (L : Level K m κ ν 0) (w : (Fin 0 → Bool) → Fin k → K) (γ : Fin 0 → K)
    (i : Fin 0 → Bool) : L.sum S C w = L.last S C γ (w i) := by
  unfold Level.sum Level.last
  rw [Fintype.sum_eq_single i fun j hj => absurd (Subsingleton.elim j i) hj,
    levelSummand_zero S L.ω _ w L.points L.circuitτ L.circuitX L.τ (cube i) i,
    mlFold_zero γ L.points i, mlFold_zero γ L.circuitτ i, mlFold_zero γ L.circuitX i]
  simp [eqVal]

/-- The last claim at `(c, γ)` is the folded level's last claim at `γ`. -/
theorem Level.last_cons (L : Level K m κ ν (r + 1)) (c : K) (γ : Fin r → K) (w : Fin k → K) :
    L.last S C (Fin.cons c γ) w = (L.fold c).last S C γ w := by
  unfold Level.last Level.fold
  simp only [mlFold_cons]
  conv_lhs => rw [← Fin.cons_self_tail L.τ, eqVal_cons]
  ring

end Ends

variable [Fintype K] [DecidableEq K]

/-- **One round of the first sum-check carries the invariant back** (ePrint 2025/753, proof of
Lemma 6.6, with the agreement set of Construction 9.5). Within unique decoding, for a set `S₀`
that misses at most `radius` positions, a round message that passes the round check, and a
challenge `c` outside `firstBad`: messages `v` that are `GoodAt` the folded level are the fold by
`c` of messages `v'` that are `GoodAt` the level. -/
theorem first_round_step (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    {S₀ : Finset (Fin ν → Bool)} (hS : #S₀ᶜ ≤ P.radius) (L : Level K m κ ν (r + 1))
    {msg : Fin (P.roundDegree + 1) → K} {claim c : K}
    (hcheck : (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim)
    (hc : c ∉ firstBad P L msg) {v : (Fin r → Bool) → Fin k → K}
    (hv : GoodAt P S₀ (L.fold c) ((coeffPoly msg).eval c) v) :
    ∃ v', GoodAt P S₀ L claim v' ∧ foldHead c v' = v := by
  classical
  unfold firstBad at hc
  rw [mem_union, not_or] at hc
  obtain ⟨hzero, hagree⟩ := hc
  have hrow : ∀ (i : Fin r → Bool) (b : Fin 2), ∃ w : Fin k → K,
      ∀ x ∈ S₀, P.code.encode w x = headPair L.words i b x := by
    intro i b
    have hfails : ¬ AgreementFails (Set.range P.code.encode) (headPair L.words i) P.radius
        (pairGen c) := fun hi => hagree (mem_filter.mpr ⟨mem_univ c, i, hi⟩)
    obtain ⟨u, ⟨w, rfl⟩, hu⟩ := not_agreementFails_pair hfails hS ⟨v i, rfl⟩
      (fun x hx => by
        rw [hv.1 i x hx]
        change foldHead c L.words i x = _
        simp [foldHead, headPair]) b
    exact ⟨w, hu⟩
  choose w hw using hrow
  have hv' : ∀ j : Fin (r + 1) → Bool, ∀ x ∈ S₀,
      P.code.encode (w (Fin.tail j) (if j 0 then 1 else 0)) x = L.words j x := by
    intro j x hx
    rw [hw (Fin.tail j) (if j 0 then 1 else 0) x hx]
    conv_rhs => rw [← Fin.cons_self_tail j]
    cases j 0 <;> simp [headPair]
  have hfold : (foldHead c fun j : Fin (r + 1) → Bool => w (Fin.tail j) (if j 0 then 1 else 0)) =
      v := by
    funext i
    apply P.code.injective
    refine eq_of_agree_of_card_compl_lt hd ⟨_, rfl⟩ ⟨_, rfl⟩ (lt_of_le_of_lt hS (by omega))
      fun x hx => ?_
    rw [encode_foldHead, hv.1 i x hx]
    change _ = foldHead c L.words i x
    simp only [foldHead, Pi.add_apply, Pi.smul_apply, hv' _ x hx]
  have hcand : candidate P.code P.radius L.words =
      fun j : Fin (r + 1) → Bool => w (Fin.tail j) (if j 0 then 1 else 0) :=
    candidate_eq hd he ⟨S₀, hS, hv'⟩
  rw [hcand] at hzero
  refine ⟨_, ⟨hv', ?_⟩, hfold⟩
  refine round_back (L.round_halves _) hcheck hzero ?_
  rw [L.round_eq_sum_fold, hfold]
  exact hv.2

/-- **The first sum-check carries the invariant back to its first level.** Within unique
decoding, on a path that avoids the bad sets: for a set `S₀` that misses at most `radius`
positions, a message `w₀` whose codeword agrees on `S₀` with the fold by `γ` of the level's
words, and for which the last claim is true, is the fold by `γ` of messages `GoodAt` the level
at the first claim. -/
theorem firstRounds_avoids {β : Type} (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d) {Q : Option β → Prop}
    (hnone : Q none) :
    ∀ (r : ℕ) (L : Level K m κ ν r) (claim : K) (next : (Fin r → K) → K → Game (Option β)),
      (∀ γ final,
        (∀ (S₀ : Finset (Fin ν → Bool)) (w₀ : Fin k → K), #S₀ᶜ ≤ P.radius →
          (∀ x ∈ S₀, P.code.encode w₀ x = mlFold γ L.words x) →
          final = L.last P.system P.code γ w₀ →
          ∃ v, GoodAt P S₀ L claim v ∧ mlFold γ v = w₀) →
        (next γ final).Avoids Q) →
      (firstRounds P r L claim next).Avoids Q
  | 0, L, claim, next, h => by
      refine h Fin.elim0 claim fun S₀ w₀ _ hon hlast => ⟨fun _ => w₀, ⟨fun i x hx => ?_, ?_⟩, ?_⟩
      · rw [hon x hx, mlFold_zero _ L.words i]
      · rw [hlast]
        exact (L.sum_zero (fun _ => w₀) Fin.elim0 fun i => i.elim0).symm
      · exact mlFold_zero _ _ fun i => i.elim0
  | r + 1, L, claim, next, h => fun msg => by
      dsimp only [firstRounds]
      split
      · rename_i hcheck
        intro c hc
        refine firstRounds_avoids P hd he hnone r _ _ _ fun γ final hgood => ?_
        refine h _ _ fun S₀ w₀ hS hon hlast => ?_
        obtain ⟨v, hv, hfold⟩ := hgood S₀ w₀ hS
          (fun x hx => by
            rw [hon x hx, mlFold_cons]
            rfl)
          (by rw [hlast, L.last_cons])
        obtain ⟨v', hv', hhead⟩ := first_round_step P hd he hS L hcheck hc hv
        exact ⟨v', hv', by rw [mlFold_cons, hhead, hfold]⟩
      · exact hnone

end ProtogaLattice.Protocols.HashAccumulation
