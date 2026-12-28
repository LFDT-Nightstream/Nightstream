import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaim

/-!
# The shared sum-check reads its table below `2^w` alone

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`sharedGame` takes its table as a function on `ℕ` and a number `w` of variables. This file
proves that the game is one game for two tables that agree below `2^w`: the batch's columns,
the bad sets of the scalar main sum-check, its rounds and its final check read the table at
no cell from `2^w` on. So a table past the declared size is the same game as its first `2^w`
cells.

* `cutTable`, `cutTable_below`, `cutTable_past`: a table's first `2^w` cells, and zero after.
* `Game.bind_congr`: a game followed by two functions that agree on its ends.
* `codedSumcheck_congr`: the verifier of two round functions that agree on the points it asks.
* `compactMainGame_congr`, `sharedGame_congr`: **the games of two tables that agree below
  `2^w` are equal.**
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

/-- **A game followed by two functions that agree on its ends.** -/
theorem bind_congr {g : Game α} {P : α → Prop} {f f' : α → Game β} (ends : g.Ends P)
    (same : ∀ a, P a → f a = f' a) : g.bind f = g.bind f' := by
  induction g with
  | pure a => exact same a ends
  | draw C bad next ih => exact congrArg (Game.draw C bad) (funext fun c => ih c (ends c))
  | recv M next ih => exact congrArg (Game.recv M) (funext fun m => ih m (ends m))

open Polynomial in
/-- **The verifier of two round functions that agree on the points it asks**: the start point
and its extensions by fewer coordinates than there are rounds. -/
theorem codedSumcheck_congr {K : Type} [Field K] [Fintype K] [DecidableEq K] {d : ℕ}
    (codec : RoundCodec K d) {round round' : List K → K[X]} :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      (∀ cs : List K, cs.length < rounds → round (point ++ cs) = round' (point ++ cs)) →
      codedSumcheck codec round rounds point claim =
        codedSumcheck codec round' rounds point claim
  | 0, _, _, _ => rfl
  | rounds + 1, point, claim, same => by
    have here : round point = round' point := by
      simpa using same [] (Nat.succ_pos rounds)
    unfold codedSumcheck
    rw [here]
    exact congrArg (Game.recv codec.Msg) (funext fun m => congrArg (Game.draw K _)
      (funext fun c => codedSumcheck_congr codec rounds (point ++ [c]) _ fun cs short => by
        simpa using same (c :: cs) (by simpa using short)))

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

/-- **A table's first `2^w` cells**, and zero from cell `2^w` on. -/
def cutTable {A : Type} [Zero A] (w : ℕ) (W : ℕ → A) (x : ℕ) : A :=
  if x < 2 ^ w then W x else 0

theorem cutTable_below {A : Type} [Zero A] {w : ℕ} (W : ℕ → A) {x : ℕ} (below : x < 2 ^ w) :
    cutTable w W x = W x :=
  ite_eq_left below

theorem cutTable_past {A : Type} [Zero A] {w : ℕ} (W : ℕ → A) {x : ℕ} (past : 2 ^ w ≤ x) :
    cutTable w W x = 0 :=
  ite_eq_right (Nat.not_lt.mpr past)

section Congruence

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

private theorem cubeSum_congr {M : Type} [AddCommMonoid M] (n : ℕ) {t u : ℕ → M}
    (same : ∀ i < 2 ^ n, t i = u i) : cubeSum n t = cubeSum n u := by
  rw [cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  exact Finset.sum_congr rfl fun i member => same i (Finset.mem_range.mp member)

omit [Fintype E] [DecidableEq E] in
private theorem combRound_congr {σ : Type} (n : ℕ) {T T' : σ → ℕ → E}
    (comb : MvPolynomial σ E) (same : ∀ j, ∀ i < 2 ^ n, T j i = T' j i) (point : List E)
    (short : point.length < n) : combRound n T comb point = combRound n T' comb point := by
  unfold combRound
  refine cubeSum_congr _ fun i below => ?_
  have cells : ∀ j, ∀ x < 2 ^ (n - point.length), fold point (T j) x = fold point (T' j) x :=
    fun j => fold_congr point (n - point.length) fun x small =>
      same j x (by rwa [Nat.add_sub_cancel' short.le] at small)
  have double : 2 * 2 ^ (n - point.length - 1) = 2 ^ (n - point.length) := by
    rw [← pow_succ']
    congr 1
    omega
  have lines : (fun j => lineAt (fold point (T j)) i) = fun j => lineAt (fold point (T' j)) i :=
    funext fun j => by
      unfold lineAt
      rw [cells j (2 * i) (by omega), cells j (2 * i + 1) (by omega)]
  rw [lines]

/-- **The scalar main sum-check of two tables that agree below `2^wVars` is one game.** -/
theorem compactMainGame_congr (wVars k eCount : ℕ) {W W' : ℕ → E}
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E)
    (same : ∀ x < 2 ^ wVars, W x = W' x) :
    compactMainGame wVars k eCount W G v = compactMainGame wVars k eCount W' G v := by
  have sums : ∀ H : ℕ → E, cubeSum wVars (fun x => W x * H x) =
      cubeSum wVars fun x => W' x * H x := fun H =>
    cubeSum_congr wVars fun x below => by rw [same x below]
  have omega : omegaBad wVars k eCount W G v = omegaBad wVars k eCount W' G v := by
    unfold omegaBad
    simp only [sums]
  have mu : ∀ ω, muBad wVars k eCount W G v ω = muBad wVars k eCount W' G v ω := fun ω => by
    unfold muBad claimResidual
    simp only [sums]
  unfold compactMainGame
  rw [omega]
  refine congrArg (Game.draw E _) (funext fun ω => ?_)
  rw [mu ω]
  refine congrArg (Game.draw E _) (funext fun μ => ?_)
  dsimp only
  have tables : ∀ j : Fin 2, ∀ i < 2 ^ wVars,
      (Fin.cases W (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) j i =
        (Fin.cases W' (fun _ => combinedG G ω μ) : Fin 2 → ℕ → E) j i := fun j i below => by
    refine Fin.cases ?_ (fun _ => rfl) j
    exact same i below
  rw [codedSumcheck_congr (RoundCodec.derived 1) wVars [] _ fun cs short =>
    combRound_congr wVars productComb tables ([] ++ cs) (by simpa using short)]
  refine bind_congr (codedSumcheck_ends (RoundCodec.derived 1) _ wVars [] _) fun res ends => ?_
  obtain ⟨cs, point, length⟩ := ends
  have long : res.1.length = wVars := by rw [point, List.nil_append, length]
  rw [mle_congr res.1 fun i below => same i (long ▸ below)]

variable {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E)

/-- **The shared sum-check of two tables that agree below `2^w` is one game.** -/
theorem sharedGame_congr {W W' : ℕ → E} (w : ℕ) {D : ℕ}
    (codec : (Fin B.n → E) → RoundCodec E D) (S : SideClaim E)
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] (named : Named → Fin k → Fin eqs → E)
    (same : ∀ x < 2 ^ w, W x = W' x) :
    sharedGame B A W w codec S G finish Named named =
      sharedGame B A W' w codec S G finish Named named := by
  have columns : B.columns w W A = B.columns w W' A := funext fun s => funext fun i => by
    unfold DirectBatch.columns
    cases s.2 with
    | none => rfl
    | some e =>
      exact congrArg (B.known s i + ·) (cubeSum_congr w fun x below => by rw [same x below])
  unfold sharedGame
  simp only [columns, compactMainGame_congr w k eqs _ _ same]

end Congruence

end ProtogaLattice.Exec.IVC.DirectFresh
