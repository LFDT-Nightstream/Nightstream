import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# A state-restoration prover with coins of its own

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

A `Restorer` (`Proofs.Compression.Game.NamedRestoration`) is a tree with no coin of its own:
every coin it reads is a draw of the game at a position it names. The simulator of a compiled
verifier (Chiesa and Orrù, ePrint 2025/536, Section 5.4) completes a drawn challenge to a
permutation answer with elements it samples, and keeps the rates that later answers hold
(D2SQuery, item 4(e)iii, the list `Cache_p`). A `CoinRestorer` is a `Restorer` with one more
move, a uniform coin that is no draw of the game.

* `CoinRestorer`, `CoinRestorer.erase`: the prover and the experiment it is.
* `CoinRestorer.Asks`, `CoinRestorer.AtMost`: its queries and its restorations.
* `CoinRestorer.Coins`, `CoinRestorer.fix`: the coins of the whole tree, one for each node, and
  the `Restorer` that reads them from a tape.
* `CoinRestorer.expect_prob_fix`: **the prover is the uniform mixture of the restorers of its
  tapes.** The probability of every event of the queries, the output and the game's result is
  the mean over the tape of the probability for the restorer of that tape.
* `CoinRestorer.asks_fix`, `CoinRestorer.atMost_fix`: each of them asks and restores no more.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.RoK

variable {T F α β : Type}

/-- One restoration at a node is the mean over the node's coins. -/
theorem Drawn.prob_into {γ : Type} (O : T → F) (n : Game β) (k : n.Drawn → Interaction T F γ)
    (E : List (T × F) → γ → Prop) :
    Interaction.prob O (Drawn.into n k) E = 𝔼 c : n.Drawn, Interaction.prob O (k c) E := by
  cases n with
  | pure _ => exact (Fintype.expect_const (ι := Unit) _).symm
  | draw C _ _ => rfl
  | recv _ _ => exact (Fintype.expect_const (ι := Unit) _).symm

/-- The mean over a product of a function of one coordinate is the mean over that coordinate. -/
theorem expect_pi_eval {ι : Type} [Fintype ι] [DecidableEq ι] {κ : ι → Type}
    [∀ i, Fintype (κ i)] [∀ i, Nonempty (κ i)] (i₀ : ι) (f : κ i₀ → ℝ) :
    𝔼 ρ : ∀ i, κ i, f (ρ i₀) = 𝔼 x : κ i₀, f x := by
  rw [← Fintype.expect_equiv (Equiv.piSplitAt i₀ κ).symm (fun p => f p.1) (fun ρ => f (ρ i₀))
    fun p => by simp [Equiv.piSplitAt]]
  rw [← univ_product_univ, Finset.expect_product' univ univ fun (x : κ i₀) _ => f x]
  exact expect_congr rfl fun x _ => Fintype.expect_const _

/-- **A state-restoration prover with an oracle and coins of its own.** It asks the oracle,
names a position for one restoration, flips a uniform coin that is no draw of the game, or
names the final path with an output. -/
inductive CoinRestorer (T F : Type) {β : Type} (g : Game β) (α : Type) : Type 1 where
  | query (t : T) (k : F → CoinRestorer T F g α) : CoinRestorer T F g α
  | restore (p : Pos g) (next : (Pos.node g p).Drawn → CoinRestorer T F g α) :
      CoinRestorer T F g α
  | flip (C : Type) [Fintype C] [Nonempty C] (next : C → CoinRestorer T F g α) :
      CoinRestorer T F g α
  | name (p : Pos g) (a : α) : CoinRestorer T F g α

namespace CoinRestorer

variable {g : Game β}

/-- **The experiment of a prover with coins**, from the draws `log` answered so far. -/
noncomputable def erase : CoinRestorer T F g α → Log β → Interaction T F (α × Option β)
  | .query t k, log => .query t fun u => (k u).erase log
  | .restore p next, log =>
      Drawn.into (Pos.node g p) fun c => (next c).erase (Drawn.log (Pos.node g p) c log)
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next, log => .draw C fun c => (next c).erase log
  | .name p a, log => .done (a, walk log g p)

/-- Every path asks at most `n` queries. -/
inductive Asks : CoinRestorer T F g α → ℕ → Prop
  | query {t : T} {k : F → CoinRestorer T F g α} {n : ℕ} (h : ∀ u, Asks (k u) n) :
      Asks (.query t k) (n + 1)
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → CoinRestorer T F g α} {n : ℕ}
      (h : ∀ c, Asks (next c) n) : Asks (.restore p next) n
  | flip {C : Type} [Fintype C] [Nonempty C] {next : C → CoinRestorer T F g α} {n : ℕ}
      (h : ∀ c, Asks (next c) n) : Asks (.flip C next) n
  | name (p : Pos g) (a : α) (n : ℕ) : Asks (.name p a) n

/-- Every path has at most `n` restorations. -/
inductive AtMost : CoinRestorer T F g α → ℕ → Prop
  | query {t : T} {k : F → CoinRestorer T F g α} {n : ℕ} (h : ∀ u, AtMost (k u) n) :
      AtMost (.query t k) n
  | restore {p : Pos g} {next : (Pos.node g p).Drawn → CoinRestorer T F g α} {n : ℕ}
      (h : ∀ c, AtMost (next c) n) : AtMost (.restore p next) (n + 1)
  | flip {C : Type} [Fintype C] [Nonempty C] {next : C → CoinRestorer T F g α} {n : ℕ}
      (h : ∀ c, AtMost (next c) n) : AtMost (.flip C next) n
  | name (p : Pos g) (a : α) (n : ℕ) : AtMost (.name p a) n

theorem Asks.mono {X : CoinRestorer T F g α} {n m : ℕ} (asks : X.Asks n) (le : n ≤ m) :
    X.Asks m := by
  induction asks generalizing m with
  | query h ih =>
      obtain ⟨m, rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      exact .query fun u => ih u (by omega)
  | restore h ih => exact .restore fun c => ih c le
  | flip h ih => exact .flip fun c => ih c le
  | name p a n => exact .name p a m

theorem AtMost.mono {X : CoinRestorer T F g α} {n m : ℕ} (atMost : X.AtMost n) (le : n ≤ m) :
    X.AtMost m := by
  induction atMost generalizing m with
  | query h ih => exact .query fun u => ih u le
  | restore h ih =>
      obtain ⟨m, rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
      exact .restore fun c => ih c (by omega)
  | flip h ih => exact .flip fun c => ih c le
  | name p a n => exact .name p a m

/-- A restoration at a position whose node is `n`. -/
def restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    (next : n.Drawn → CoinRestorer T F g α) : CoinRestorer T F g α :=
  .restore p fun c => next (hn ▸ c)

theorem erase_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    (next : n.Drawn → CoinRestorer T F g α) (log : Log β) :
    (restoreAs p n hn next).erase log =
      Drawn.into n fun c => (next c).erase (Drawn.log n c log) := by
  subst hn
  rfl

theorem asks_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    {next : n.Drawn → CoinRestorer T F g α} {m : ℕ} (each : ∀ c, (next c).Asks m) :
    (restoreAs p n hn next).Asks m :=
  .restore fun _ => each _

theorem atMost_restoreAs (p : Pos g) (n : Game β) (hn : Pos.node g p = n)
    {next : n.Drawn → CoinRestorer T F g α} {m : ℕ} (each : ∀ c, (next c).AtMost m) :
    (restoreAs p n hn next).AtMost (m + 1) :=
  .restore fun _ => each _

/-- **The coins of the whole tree**: one for each coin node, whatever path reaches it. -/
def Coins : CoinRestorer T F g α → Type
  | .query _ k => ∀ u, Coins (k u)
  | .restore _ next => ∀ c, Coins (next c)
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next => C × ∀ c, Coins (next c)
  | .name _ _ => Unit

/-- **The restorer of a tape**: each coin node reads its coin from the tape. -/
def fix : (X : CoinRestorer T F g α) → X.Coins → Restorer T F g α
  | .query t k, ρ => .query t fun u => fix (k u) ((ρ : ∀ u, Coins (k u)) u)
  | .restore p next, ρ => .restore p fun c => fix (next c) ((ρ : ∀ c, Coins (next c)) c)
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next, ρ =>
      fix (next (ρ : C × ∀ c, Coins (next c)).1) ((ρ : C × ∀ c, Coins (next c)).2 _)
  | .name p a, _ => .name p a

theorem asks_fix {X : CoinRestorer T F g α} {n : ℕ} (asks : X.Asks n) (ρ : X.Coins) :
    (X.fix ρ).Asks n := by
  induction asks with
  | @query t k n h ih => exact .query fun u => ih u ((ρ : ∀ u, Coins (k u)) u)
  | @restore p next n h ih => exact .restore fun c => ih c ((ρ : ∀ c, Coins (next c)) c)
  | @flip C _ _ next n h ih => exact ih _ ((ρ : C × ∀ c, Coins (next c)).2 _)
  | name p a n => exact .name p a n

theorem atMost_fix {X : CoinRestorer T F g α} {n : ℕ} (atMost : X.AtMost n) (ρ : X.Coins) :
    (X.fix ρ).AtMost n := by
  induction atMost with
  | @query t k n h ih => exact .query fun u => ih u ((ρ : ∀ u, Coins (k u)) u)
  | @restore p next n h ih => exact .restore fun c => ih c ((ρ : ∀ c, Coins (next c)) c)
  | @flip C _ _ next n h ih => exact ih _ ((ρ : C × ∀ c, Coins (next c)).2 _)
  | name p a n => exact .name p a n

variable [Fintype F]

open Classical in
/-- The tapes of a tree are finitely many, for finitely many answers. -/
@[instance_reducible]
noncomputable def coinsFintype : (X : CoinRestorer T F g α) → Fintype X.Coins
  | .query _ k => @Pi.instFintype _ _ _ _ fun u => coinsFintype (k u)
  | .restore _ next => @Pi.instFintype _ _ _ _ fun c => coinsFintype (next c)
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next =>
      @instFintypeProd C _ _ (@Pi.instFintype _ _ _ _ fun c => coinsFintype (next c))
  | .name _ _ => (inferInstance : Fintype Unit)

noncomputable instance (X : CoinRestorer T F g α) : Fintype X.Coins := coinsFintype X

omit [Fintype F] in
theorem coins_nonempty : ∀ X : CoinRestorer T F g α, Nonempty X.Coins
  | .query _ k => ⟨((fun u => (coins_nonempty (k u)).some) : ∀ u, Coins (k u))⟩
  | .restore _ next => ⟨((fun c => (coins_nonempty (next c)).some) : ∀ c, Coins (next c))⟩
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next =>
      ⟨((Classical.arbitrary C, fun c => (coins_nonempty (next c)).some) :
        C × ∀ c, Coins (next c))⟩
  | .name _ _ => ⟨()⟩

instance (X : CoinRestorer T F g α) : Nonempty X.Coins := coins_nonempty X

/-- **The prover is the uniform mixture of the restorers of its tapes.** -/
theorem expect_prob_fix (O : T → F) :
    ∀ (X : CoinRestorer T F g α) (log : Log β) (E : List (T × F) → α × Option β → Prop),
      𝔼 ρ : X.Coins, Interaction.prob O ((X.fix ρ).erase log) E =
        Interaction.prob O (X.erase log) E
  | .query t k, log, E => by
      classical
      have each := expect_prob_fix O (k (O t)) log fun tr a => E ((t, O t) :: tr) a
      rw [← expect_pi_eval (κ := fun u => (k u).Coins) (O t)] at each
      exact each
  | .restore p next, log, E => by
      classical
      show 𝔼 ρ : ∀ c, (next c).Coins, Interaction.prob O
          (Drawn.into (Pos.node g p) fun c =>
            ((next c).fix (ρ c)).erase (Drawn.log (Pos.node g p) c log)) E =
        Interaction.prob O (Drawn.into (Pos.node g p) fun c =>
          (next c).erase (Drawn.log (Pos.node g p) c log)) E
      have : Nonempty (Pos.node g p).Drawn := Drawn.nonempty _
      simp only [Drawn.prob_into]
      rw [expect_comm]
      refine expect_congr rfl fun c _ => ?_
      rw [expect_pi_eval (κ := fun c => (next c).Coins) c fun ρ =>
        Interaction.prob O (((next c).fix ρ).erase (Drawn.log (Pos.node g p) c log)) E]
      exact expect_prob_fix O (next c) _ E
  | @CoinRestorer.flip _ _ _ _ _ C _ _ next, log, E => by
      classical
      show 𝔼 ρ : C × ∀ c, (next c).Coins,
          Interaction.prob O (((next ρ.1).fix (ρ.2 ρ.1)).erase log) E =
        𝔼 c : C, Interaction.prob O ((next c).erase log) E
      rw [← univ_product_univ, Finset.expect_product' univ univ fun (c : C)
        (ρ : ∀ c, (next c).Coins) => Interaction.prob O (((next c).fix (ρ c)).erase log) E]
      refine expect_congr rfl fun c _ => ?_
      rw [expect_pi_eval (κ := fun c => (next c).Coins) c fun ρ =>
        Interaction.prob O (((next c).fix ρ).erase log) E]
      exact expect_prob_fix O (next c) log E
  | .name p a, log, E => Fintype.expect_const (ι := Unit) _

end CoinRestorer

end ProtogaLattice.Compression.Game
