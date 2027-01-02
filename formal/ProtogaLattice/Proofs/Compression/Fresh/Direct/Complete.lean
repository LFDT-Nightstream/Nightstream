import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredLanes
import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# Completeness of the direct fresh game as a game

Decision record: `paper/decisions/DR-034-direct-fresh-compression.md`. The soundness of
`DirectFresh.jointGame` is `jointGame_avoids`: off the bad sets an accepted run clears the
register. Here is the converse for the game's run: on a table that clears the register, the
prover has a message at each move with which the verifier accepts at every challenge. No
challenge fails the honest prover, so the probability is 1 and not `1 − ε`.

* `HeterogeneousFresh.collect_canEnsure`: the parts of `collect` in sequence.
* `batchedFreshGame_complete`: on tables that vanish on the cube, the true round polynomials
  end each batched fresh sum-check in the true final value at a point of `n` coordinates.
* `scalarMainGame_complete`: on true named values the scalar main sum-check accepts.
* `jointGame_complete`, `jointGame_complete_prob`: **the direct fresh game accepts a table that
  clears the register**, with probability 1 under the strategy `ensuring`.
* `RegisteredLanes.openingGame_complete`, `gameFor_complete`: the same for the opening game of
  registered lanes, where the prover names the table, and for a prover that names its register.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousFresh

open ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-- If each part can be brought to a result with its property, so can all of them in order. -/
theorem collect_canEnsure :
    ∀ (k : ℕ) {α : Fin k → Type} (g : ∀ c, Game (Option (α c))) (P : ∀ c, α c → Prop),
      (∀ c, CanEnsure (g c) fun r => ∃ a, r = some a ∧ P c a) →
      CanEnsure (collect k g) fun r => ∃ f, r = some f ∧ ∀ c, P c (f c)
  | 0, _, _, _, _ => ⟨fun c => c.elim0, rfl, fun c => c.elim0⟩
  | k + 1, _, g, P, each => by
    simp only [collect]
    refine (each 0).bind _ ?_
    rintro _ ⟨a, rfl, first⟩
    refine (collect_canEnsure k (fun c => g c.succ) (fun c => P c.succ)
      fun c => each c.succ).bind _ ?_
    rintro _ ⟨f, rfl, later⟩
    exact ⟨Fin.cons a f, rfl, fun c => Fin.cases first later c⟩

end ProtogaLattice.Exec.IVC.HeterogeneousFresh

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.HeterogeneousFresh

section Parts

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **A batched fresh sum-check on tables that vanish on the cube.** At every `α`, `γ` and `β`
the true sum is `0`, so the true round polynomials are accepted at every challenge and the run
ends in the true final value at a point of `n` coordinates. -/
theorem batchedFreshGame_complete {n d m : ℕ} {H F : Fin m → ℕ → E}
    {truth : (Fin n → E) → E → E → List E → E}
    {round : (Fin n → E) → E → E → List E → E[X]}
    (ht : BatchedFreshTruth n d m H F truth round)
    (zero : ∀ j : Fin m, (∀ i < 2 ^ n, H j i = 0) ∧ ∀ i < 2 ^ n, F j i = 0) :
    CanEnsure (batchedFreshGame n d m H F round) fun res => ∃ o, res = some o ∧
      (o.2.2.2.1.length = n ∧ o.2.2.2.2 = truth o.1 o.2.1 o.2.2.1 o.2.2.2.1) := by
  intro α γ β
  have vanishes (T : ℕ → E) (hT : ∀ i < 2 ^ n, T i = 0) : mle (List.ofFn α) T = 0 := by
    rw [mle_congr (u := fun _ => 0) _ fun i hi => hT i (by simpa using hi), mle_const]
  have start : truth α γ β [] = 0 := by
    rw [ht.start]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [vanishes _ (zero j).1, vanishes _ (zero j).2]
    ring
  have rounds := sumcheck_complete (ht.roundTruth α γ β) n [] (by simp)
  rw [start] at rounds
  refine rounds.bind _ ?_
  rintro _ ⟨p, rfl, length⟩
  exact ⟨_, rfl, length, rfl⟩

/-- **The scalar main sum-check on true named values.** When each named value is its weighted
sum of the table, the batched claim is the true sum at every `ω` and `μ`, the true round
polynomials are accepted at every challenge, and the final value is the product of the two
extensions that the verifier compares it with. -/
theorem scalarMainGame_complete {wVars k eCount : ℕ} {W : ℕ → E}
    {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E}
    (named : ∀ c e, v c e = cubeSum wVars fun x => W x * G c e x) :
    CanEnsure (scalarMainGame wVars k eCount W G v) fun res => res.isSome = true := by
  intro ω μ
  dsimp only
  have truth := combRound_truth wVars 2
    (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb productComb_degree
  have start : combinedClaim v ω μ = combTruth wVars
      (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) productComb [] := by
    rw [product_truth_nil]
    change _ = cubeSum wVars fun x => W x * combinedG G ω μ x
    rw [cubeSum_linear_comb]
    unfold combinedClaim
    simp only [named]
  have rounds := sumcheck_complete truth wVars [] (by simp)
  rw [← start] at rounds
  refine rounds.bind _ ?_
  rintro _ ⟨p, rfl, length⟩
  have opened := product_truth_final p
    (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E)
  rw [length] at opened
  have final : combTruth wVars (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E)
      productComb p = mle p W * mle p (combinedG G ω μ) := opened
  change (if _ = mle p W * mle p (combinedG G ω μ) then _ else _ : Option _).isSome = true
  rw [ite_eq_left final]
  rfl

end Parts

section Composition

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {groups k eqs w : ℕ}
  (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
  (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)

/-- **The direct fresh game accepts a table that clears the register.** When every batch's
residuals vanish on the cube, the prover's true round polynomials and true named values bring
the verifier to accept at every challenge: each batched fresh sum-check ends in the true final
value, the named values are the table's weighted sums, so every batch's terminal check passes,
and the scalar main sum-check ends in the opening of the table. It is the converse of
`jointGame_avoids` for the game's run, and it has no error: no challenge fails the honest
prover. -/
theorem jointGame_complete (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (cleared : Cleared B A W w) :
    CanEnsure (jointGame B owner A W w) fun accept => accept = true := by
  classical
  unfold jointGame
  have fresh (g : Fin groups) : CanEnsure (freshPart B A W w g) fun r => ∃ o, r = some o ∧
      (o.2.2.2.1.length = (B g).n ∧
        o.2.2.2.2 = (B g).truth ((B g).columns w W A) o.1 o.2.1 o.2.2.1 o.2.2.2.1) :=
    batchedFreshGame_complete ((B g).roundTruth ((B g).columns w W A) (degrees g)) (cleared g)
  refine (collect_canEnsure groups (freshPart B A W w) (fun g o => o.2.2.2.1.length = (B g).n ∧
    o.2.2.2.2 = (B g).truth ((B g).columns w W A) o.1 o.2.1 o.2.2.1 o.2.2.2.1) fresh).bind _ ?_
  rintro _ ⟨o, rfl, good⟩
  refine ⟨fun c e => cubeSum w fun x => W x * scalarWeights B owner A o c e x, ?_⟩
  have final : ∀ g, (o g).2.2.2.2 = terminal (B g) (o g)
      fun c e => cubeSum w fun x => W x * scalarWeights B owner A o c e x := by
    intro g
    rw [(good g).2]
    unfold terminal DirectBatch.truth
    have finish := combTruth_final ((B g).tables ((B g).columns w W A) (o g).1)
      ((B g).combination (o g).2.1 (o g).2.2.1) (o g).2.2.2.1
    rw [(good g).1] at finish
    rw [finish]
    apply congrArg (fun z => MvPolynomial.eval z _)
    funext s
    cases s with
    | none => exact mle_eqAt _ _ ((good g).1.trans List.length_ofFn.symm)
    | some p =>
      rcases p with ⟨j, _ | e⟩
      · change mle _ (fun i => _ + (0 : E)) = mle _ _ + 0
        simp
      · change mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x)) =
          mle _ _ + cubeSum w fun x => W x * scalarWeights B owner A o ((B g).run j) e x
        rw [mle_add, mle_weighted]
        have step := congrArg (fun group => (o group).2.2.2.1) (routing g j)
        simp only [scalarWeights]
        rw [show (o (owner ((B g).run j))).2.2.2.1 = (o g).2.2.2.1 from step]
  dsimp only
  rw [ite_eq_left final]
  refine (scalarMainGame_complete fun c e => rfl).bind _ ?_
  intro main accepted
  exact accepted

/-- **The direct fresh game accepts a table that clears the register with probability 1**,
under the strategy `ensuring`. -/
theorem jointGame_complete_prob (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (cleared : Cleared B A W w) :
    prob (ensuring fun accept => accept = true) (jointGame B owner A W w)
      (fun accept => accept = true) = 1 :=
  (jointGame_complete B owner A W degrees routing cleared).prob_one

end Composition

namespace RegisteredLanes

open Fin.CommRing ProtogaLattice.Exec.Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2

variable {k : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) {groups eqs : ℕ}
  (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
  (A : Fin k → Fin eqs → ℕ → ℕ → E)

/-- **The opening game of registered lanes accepts a table that clears the register.** The
prover names the table `W` and plays the direct fresh game on it. -/
theorem openingGame_complete (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (W : ℕ → ZMod Q)
    (cleared : Cleared B A (embedTable W) P.wVars) :
    CanEnsure (C.openingGame P B owner A) fun r => r = some (some W) := by
  refine ⟨W, (jointGame_complete B owner A (embedTable W) degrees routing cleared).bind _ ?_⟩
  rintro _ rfl
  rfl

end RegisteredLanes

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1 in
/-- **A prover that names its register**: if the named register's opening game can be brought
to an opening `W`, so can the game in which the prover first names the register. -/
theorem gameFor_complete {R : Type}
    (game : R → Game (Option (Option (ℕ → ZMod Params.v1Modulus)))) (r : R)
    (W : ℕ → ZMod Params.v1Modulus)
    (opens : CanEnsure (game r) fun o => o = some (some W)) :
    CanEnsure (gameFor game) fun o => o = some (r, some W) := by
  refine ⟨some r, opens.bind _ ?_⟩
  rintro _ rfl
  rfl

end ProtogaLattice.Exec.IVC.DirectFresh
