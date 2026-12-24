import ProtogaLattice.Spec.Accumulation.Hash.Prover
import ProtogaLattice.Proofs.Accumulation.Hash.Game

/-!
# The honest prover of one accumulation step passes the decision

Paper: ePrint 2025/753, Construction 9.4 on the claims of Construction 10.4, completeness, for
the prover `honestMessages` of `Spec.Accumulation.Hash.Prover`. Every statement is about that
function: no message is obtained from an existence statement.

* `roundCoeffs_eval`: with distinct nodes `0, …, D`, the polynomial of `roundCoeffs D g` has the
  values of a polynomial function `g` of degree at most `D`.
* `challenges_cons`: the challenges of the rounds after a first message.
* `honestFirst_accepts`, `honestRounds_accepts`: the honest round messages pass the round checks
  at the challenges that follow them, from the true claim to the summand at the challenges.
* `honestMessages_accepts`: **the honest prover's messages pass `StepAccepts`** at the
  challenges that the functions give them, and the outcome is the accumulator of `accumulate`,
  in the accumulation relation.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression.Lib

variable {F K : Type} [Field F] [Field K] {m κ k ν lam l₁ l₂ s t ρ n : ℕ}

/-- **The interpolated round message has the round function's values.** When the nodes
`0, 1, …, D` are distinct in `K` and `g` is a polynomial function of degree at most `D`, the
polynomial with the coefficients `roundCoeffs D g` has the value `g x` at every `x`. -/
theorem roundCoeffs_eval {D : ℕ} (hD : Function.Injective fun j : Fin (D + 1) => (j.val : K))
    {g : K → K} (hg : PolyFn D g) (x : K) : (coeffPoly (roundCoeffs D g)).eval x = g x := by
  obtain ⟨p, hp, hpe⟩ := hg
  have h : p = Lagrange.interpolate Finset.univ (fun j : Fin (D + 1) => (j.val : K))
      fun j => g (j.val : K) :=
    Lagrange.eq_interpolate_of_eval_eq _ hD.injOn
      (by
        rw [Finset.card_univ, Fintype.card_fin]
        exact lt_of_le_of_lt degree_le_natDegree (by exact_mod_cast Nat.lt_succ_of_le hp))
      fun i _ => hpe _
  unfold roundCoeffs
  rw [← h, coeffPoly_coeff p hp, hpe]

/-- The challenges that follow the messages `Fin.cons msg msgs`: the first is `c [msg]`, and the
rest follow `msgs` with `msg` before them. -/
theorem challenges_cons {α β : Type*} {r : ℕ} (c : List α → β) (msg : α) (msgs : Fin r → α) :
    (fun j : Fin (r + 1) => c ((List.ofFn (Fin.cons msg msgs : Fin (r + 1) → α)).take (j + 1))) =
      Fin.cons (c [msg]) fun j => c (msg :: (List.ofFn msgs).take (j + 1)) := by
  funext j
  refine Fin.cases ?_ (fun j' => ?_) j <;> simp [List.ofFn_succ]

/-- **The honest rounds of a sum-check pass the round checks.** For a summand that is a
polynomial function of degree at most `D` of each coordinate, `honestRounds` after the
challenges `pre` passes `r` rounds at the challenges that `c` gives the messages, from the
partial sum after `pre` to the partial sum after `pre` and those challenges. -/
theorem honestRounds_accepts {D : ℕ}
    (hD : Function.Injective fun j : Fin (D + 1) => (j.val : K)) {g : (Fin n → K) → K}
    (hg : CoordPolyFn D g) :
    ∀ (r : ℕ) (c : List (Fin (D + 1) → K) → K) (pre : List K), pre.length + r = n →
      roundsAccept r (honestRounds D g r c pre)
        (fun j => c ((List.ofFn (honestRounds D g r c pre)).take (j + 1))) (partialSum g pre)
        (partialSum g (pre ++ List.ofFn fun j : Fin r =>
          c ((List.ofFn (honestRounds D g r c pre)).take (j + 1))))
  | 0, c, pre, _ => by simp [roundsAccept]
  | r + 1, c, pre, hr => by
      have heval := roundCoeffs_eval hD (partialSum_polyFn hg pre)
      have ih := honestRounds_accepts hD hg r
        (fun l => c ((roundCoeffs D fun x => partialSum g (pre ++ [x])) :: l))
        (pre ++ [c [roundCoeffs D fun x => partialSum g (pre ++ [x])]]) (by simp; omega)
      unfold honestRounds
      rw [challenges_cons]
      refine ⟨?_, ?_⟩
      · rw [Fin.cons_zero, heval, heval]
        exact partialSum_halves g (by omega)
      · rw [Fin.tail_cons, Fin.tail_cons, Fin.cons_zero, Fin.cons_zero, heval, List.ofFn_cons]
        rw [List.append_assoc, List.singleton_append] at ih
        exact ih

variable [Algebra F K]

/-- **The honest rounds of the first sum-check pass the round checks.** From a level's true
claim for the messages `w`, `honestFirst` passes the `r` rounds at the challenges that `c` gives
the messages, and ends at the level's summand at those challenges. -/
theorem honestFirst_accepts (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree)
    (hD : Function.Injective fun j : Fin (P.roundDegree + 1) => (j.val : K)) :
    ∀ (r : ℕ) (c : List (Fin (P.roundDegree + 1) → K) → K) (L : Level K m κ ν r)
      (w : (Fin r → Bool) → Fin k → K),
      roundsAccept r (honestFirst P r c L w)
        (fun j => c ((List.ofFn (honestFirst P r c L w)).take (j + 1)))
        (L.sum P.system P.code w)
        (L.factor * levelSummand P.system L.ω (fun i => P.code.encode (w i)) w L.points
          L.circuitτ L.circuitX L.τ
          fun j => c ((List.ofFn (honestFirst P r c L w)).take (j + 1)))
  | 0, c, L, w => by
      unfold roundsAccept Level.sum
      rw [Fintype.sum_unique]
      congr 2
      exact Subsingleton.elim _ _
  | r + 1, c, L, w => by
      have heval := roundCoeffs_eval hD (L.round_polyFn P.system P.code w hdeg)
      have ih := honestFirst_accepts P hdeg hD r
        (fun l => c (roundCoeffs P.roundDegree (L.round P.system P.code w) :: l))
        (L.fold (c [roundCoeffs P.roundDegree (L.round P.system P.code w)]))
        (foldHead (c [roundCoeffs P.roundDegree (L.round P.system P.code w)]) w)
      unfold honestFirst
      rw [challenges_cons]
      refine ⟨?_, ?_⟩
      · rw [Fin.cons_zero, heval, heval]
        exact L.round_halves w
      · rw [Fin.tail_cons, Fin.tail_cons, Fin.cons_zero, Fin.cons_zero, heval,
          L.round_eq_sum_fold, L.summand_cons]
        exact ih

variable {Root : Type*}

/-- **The honest prover's messages pass the decision of the step.** Let the nodes
`0, …, roundDegree` be distinct in `K`. For fresh pairs in the relation, with words over `F`
that lift to the code's words of the witnesses, and old accumulators in the accumulation
relation, `honestMessages` against any challenge functions `C` passes `StepAccepts` at the
challenges that `C` gives it, on the symbols of the input's words at the shift queries. The
output claim and the new word are those of `accumulate` at these challenges, an accumulator in
the accumulation relation. -/
theorem honestMessages_accepts (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hdeg : P.system.degree ≤ P.degree)
    (hD : Function.Injective fun j : Fin (P.roundDegree + 1) => (j.val : K))
    (commit : ((Fin ν → Bool) → K) → Root) (C : Coins P)
    (xs : Fin l₁ → Fin κ → F) (ws : Fin l₁ → Fin k → F) (fs : Fin l₁ → (Fin ν → Bool) → F)
    (hfs : ∀ j, liftWord K (fs j) = freshWord P.code (ws j))
    (olds : Fin l₂ → AccInstance Root K m κ ν) (oldWs : Fin l₂ → AccWitness K k ν)
    (hsat : P.system.FamilySat xs ws)
    (hold : ∀ j, AccRelation commit P.code P.system (olds j) (oldWs j)) :
    let I := honestInput xs fs olds oldWs
    let μs := honestTargets P.code ws
    let M := honestMessages P C xs ws fs olds oldWs
    let ch := C.challenges I μs M
    StepAccepts P (I.claims P.system μs ch.1) M ch.2 (fun j i => I.words i (ch.2.shift j)) ∧
      outClaim (I.claims P.system μs ch.1) ch.2.γ ch.2.α M.μ M.η =
        (accumulate commit P.code P.system lam ch.1 ch.2.γ ch.2.α xs ws olds oldWs).1.claim ∧
      M.newWord =
        (accumulate commit P.code P.system lam ch.1 ch.2.γ ch.2.α xs ws olds oldWs).2.word ∧
      AccRelation commit P.code P.system
        (accumulate commit P.code P.system lam ch.1 ch.2.γ ch.2.α xs ws olds oldWs).1
        (accumulate commit P.code P.system lam ch.1 ch.2.γ ch.2.α xs ws olds oldWs).2 := by
  intro I μs M ch
  have hD2 : Function.Injective fun j : Fin (2 + 1) => (j.val : K) := fun a b hab =>
    Fin.ext (by
      have hlt : 2 + 1 ≤ P.roundDegree + 1 := by
        unfold StepParams.roundDegree firstDegree
        omega
      exact Fin.mk.inj_iff.mp (hD (a₁ := ⟨a.val, lt_of_lt_of_le a.isLt hlt⟩)
        (a₂ := ⟨b.val, lt_of_lt_of_le b.isLt hlt⟩) hab))
  have hcs := claims_eq_stepClaims (lam := lam) P.code P.system ch.1 xs ws fs olds oldWs
  have hws := words_eq_stepWitnesses (lam := lam) P.code P.system ch.1 xs ws fs hfs olds oldWs
  have hv := stepOpened_valid (lam := lam) commit P.code P.system ch.1 xs ws olds oldWs hsat hold
  have henc : (fun i => P.code.encode (stepWitnesses (lam := lam) P.code P.system ch.1 xs ws olds
      oldWs i).msg) = fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).word :=
    funext fun i => (hv i).1
  have hI : I.claims P.system μs ch.1 =
      stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs := hcs
  have hW : I.words (lam := lam) =
      fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).word := hws
  rw [hI, hW]
  refine ⟨⟨?_, ?_⟩, rfl, rfl, (accumulate_complete (ρ := 0) commit P.code P.system ch.1 xs ws
    olds oldWs P.fits hsat hold 0 ch.2.γ 0 ch.2.α 0 fun _ => 0).2.2.1⟩
  · have h := honestFirst_accepts P hdeg hD lam (C.first I μs)
      (Level.start (stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs)
        (fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).word) ch.2.τ ch.2.ω)
      fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).msg
    have hsum : firstTarget ch.2.τ ch.2.ω
        (stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs) =
        (Level.start (stepClaims P.code P.system ch.1 xs ws olds oldWs)
          (fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).word) ch.2.τ
          ch.2.ω).sum P.system P.code
          fun i => (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).msg := by
      unfold Level.sum Level.start
      dsimp only
      rw [henc, one_mul, ← firstSummand_eq_levelSummand]
      exact (sum_firstSummand P.code P.system ch.2.τ ch.2.ω (fun i => (hv i).1)
        fun i => (hv i).2).symm
    rw [← hsum] at h
    unfold Level.start at h
    dsimp only at h
    rw [henc, one_mul, ← firstSummand_eq_levelSummand] at h
    exact h
  · have h := honestRounds_accepts hD2
      (secondSummand_coordPolyFn ch.2.ξ
        (stepPoints P.points (stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs)
          ch.2.γ ch.2.shift) M.newWord) ν
      (C.second I μs M.first (M.newWord, M.ν₀, M.η)) [] (by simp)
    have hvals : (evalValues P.points M.ν₀ fun j => mlFold ch.2.γ fun i =>
        (stepWitnesses P.code P.system ch.1 xs ws olds oldWs i).word (ch.2.shift j)) = fun i =>
        mleVal M.newWord (stepPoints P.points
          (stepClaims P.code P.system ch.1 xs ws olds oldWs) ch.2.γ ch.2.shift i) := by
      unfold stepPoints
      rw [← evalValues_eq_mleVal]
      congr 1
      funext j
      exact mlFold_symbol ch.2.γ _ _
    rw [hvals, ← sum_secondSummand]
    rw [List.nil_append, partialSum_nil, partialSum_full _ (by simp), listPoint_ofFn] at h
    have hlast : M.μ * eqStar ch.2.ξ (stepPoints P.points
        (stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs) ch.2.γ ch.2.shift)
        ch.2.α = secondSummand ch.2.ξ (stepPoints P.points
          (stepClaims (lam := lam) P.code P.system ch.1 xs ws olds oldWs) ch.2.γ ch.2.shift)
          M.newWord ch.2.α := mul_comm _ _
    rw [hlast]
    exact h

end ProtogaLattice.Protocols.HashAccumulation
