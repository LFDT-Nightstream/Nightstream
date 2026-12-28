import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.Security.Oracle.Computes

/-!
# One prover from a family of provers and a value that queries compute

A family of state-restoration provers indexed by a value of the oracle is not one prover: an
experiment over a sampled oracle runs one tree. When a computation of counted queries returns
the value, the tree that asks the computation's queries and then plays the prover of its
result is one prover, and on each oracle it has the experiment of that oracle's prover.

* `Restorer.after`: the queries of a computation, then the prover of its result.
* `asks_after`, `atMost_after`, `rounds_after`: its queries are the computation's and the
  provers', and its restorations are the provers'.
* `prob_erase_after`: **on each oracle its experiment is that of the prover of the value on
  that oracle**, with the computation's queries in front.
* `share_after_eq_one`: where each oracle's prover wins on that oracle with probability 1 an
  event that reads no query, the one prover wins it with probability 1 over the oracle.
* `exists_prover_of_computes`: **one prover of a game over a sampled permutation**, from a
  value that is computed within `m` calls and a family of provers indexed by it.
* `exists_family_of_each`: a family of provers indexed by a value of the permutation, from a
  prover for each permutation that wins on every permutation with the same value.
* `exists_prover_of_each`: **one prover from a prover for each permutation**, when the prover
  of a permutation wins on every permutation with the same computed value.
-/

namespace ProtogaLattice.Compression.Game.Restorer

open ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp

variable {T F α β δ : Type} {g : Game β}

/-- **The queries of a computation, then the prover of its result.** -/
def after : OracleComp T F δ → (δ → Restorer T F g α) → Restorer T F g α
  | .pure d, P => P d
  | .query t k, P => .query t fun u => after (k u) P

theorem asks_after {A : OracleComp T F δ} {m m' : ℕ} (bound : A.QueryBound m)
    {P : δ → Restorer T F g α} (asks : ∀ d, (P d).Asks m') : (after A P).Asks (m + m') := by
  induction bound with
  | pure d Q => exact (asks d).mono (Nat.le_add_left _ _)
  | query h ih =>
    rw [Nat.add_right_comm]
    exact .query ih

theorem atMost_after (A : OracleComp T F δ) {n : ℕ} {P : δ → Restorer T F g α}
    (atMost : ∀ d, (P d).AtMost n) : (after A P).AtMost n := by
  induction A with
  | pure d => exact atMost d
  | query t k ih => exact .query ih

theorem rounds_after (A : OracleComp T F δ) {n : ℕ} {P : δ → Restorer T F g α}
    (rounds : ∀ d, (P d).Rounds n) : (after A P).Rounds n := by
  induction A with
  | pure d => exact rounds d
  | query t k ih => exact .query ih

/-- **On each oracle the experiment of `after A P` is that of the prover of `A`'s result on
that oracle**, with the queries of `A` in front of the prover's. -/
theorem prob_erase_after (O : T → F) (P : δ → Restorer T F g α) (log : Log β) :
    ∀ (A : OracleComp T F δ) (E : List (T × F) → α × Option β → Prop),
      Interaction.prob O ((after A P).erase log) E =
        Interaction.prob O ((P (A.run O)).erase log) fun tr y => E (A.trace O ++ tr) y
  | .pure _, _ => rfl
  | .query t k, E => prob_erase_after O P log (k (O t)) fun tr y => E ((t, O t) :: tr) y

/-- **Where each oracle's prover wins on that oracle with probability 1, the one prover wins
with probability 1 over the oracle**, for an event that reads no query. -/
theorem share_after_eq_one {Ω : Type} [Fintype Ω] [Nonempty Ω] (ans : Ω → T → F)
    (A : OracleComp T F δ) (P : δ → Restorer T F g α) (E : Ω → α × Option β → Prop)
    (wins : ∀ ω, Interaction.prob (ans ω) ((P (A.run (ans ω))).erase []) (fun _ y => E ω y) = 1) :
    Interaction.share ans ((after A P).erase []) (fun ω _ y => E ω y) = 1 := by
  unfold Interaction.share
  rw [Finset.sum_congr rfl fun ω _ => (prob_erase_after (ans ω) P [] A _).trans (wins ω)]
  simp

/-- **One prover of a game over a sampled permutation.** Take a value `d σ` of the permutation
that is computed within `m` calls, and a family of provers indexed by the value, each with at
most `m'` queries and `n` restorations, such that for every permutation `σ` the prover of
`d σ` wins the event `E σ` on `σ` with probability 1. Then one prover with at most `m + m'`
queries and `n` restorations wins `E` with probability 1 over a uniform permutation and the
coins. Its first `m` queries are forward queries, and it is the same tree for every
permutation. -/
theorem exists_prover_of_computes {S : Type} [Fintype S] [DecidableEq S]
    {m m' n : ℕ} {d : (S → S) → δ} (computed : Computes m d)
    (P : δ → Restorer (PermQuery S) S g α) (asks : ∀ x, (P x).Asks m')
    (atMost : ∀ x, (P x).AtMost n) (E : Equiv.Perm S → α × Option β → Prop)
    (wins : ∀ σ : Equiv.Perm S,
      Interaction.prob (PermQuery.answer σ) ((P (d σ)).erase []) (fun _ y => E σ y) = 1) :
    ∃ X : Restorer (PermQuery S) S g α, X.Asks (m + m') ∧ X.AtMost n ∧
      Interaction.share (fun σ : Equiv.Perm S => PermQuery.answer σ) (X.erase [])
        (fun σ _ y => E σ y) = 1 := by
  obtain ⟨A, bound, runs⟩ := computed.forward
  exact ⟨after A P, asks_after bound asks, atMost_after A atMost,
    share_after_eq_one _ A P E fun σ => by rw [runs σ]; exact wins σ⟩

/-- **A family of provers indexed by a value of the permutation, from a prover for each
permutation.** For each permutation `τ` take a prover with at most `m'` queries and `n`
restorations that wins the event `E σ` with probability 1 on every permutation `σ` whose value
`d σ` is that of `τ`. Then a family of provers indexed by the value has those bounds, and for
every permutation `σ` the prover of `d σ` wins `E σ` on `σ` with probability 1. The prover of
a value is that of some permutation with the value. -/
theorem exists_family_of_each {S : Type} {m' n : ℕ} (d : (S → S) → δ)
    (E : Equiv.Perm S → α × Option β → Prop)
    (each : ∀ τ : Equiv.Perm S, ∃ X : Restorer (PermQuery S) S g α, X.Asks m' ∧ X.AtMost n ∧
      ∀ σ : Equiv.Perm S, d σ = d τ →
        Interaction.prob (PermQuery.answer σ) (X.erase []) (fun _ y => E σ y) = 1) :
    ∃ P : δ → Restorer (PermQuery S) S g α, (∀ x, (P x).Asks m' ∧ (P x).AtMost n) ∧
      ∀ σ : Equiv.Perm S,
        Interaction.prob (PermQuery.answer σ) ((P (d σ)).erase []) (fun _ y => E σ y) = 1 := by
  classical
  choose X asks atMost wins using each
  refine ⟨fun x => if h : ∃ τ : Equiv.Perm S, d τ = x then X h.choose else X 1,
    fun x => by beta_reduce; split_ifs <;> exact ⟨asks _, atMost _⟩, fun σ => ?_⟩
  have h : ∃ τ : Equiv.Perm S, d τ = d σ := ⟨σ, rfl⟩
  beta_reduce
  rw [dite_eq_left h]
  exact wins _ σ h.choose_spec.symm

/-- **One prover of a game over a sampled permutation, from a prover for each permutation.**
Take a value `d σ` of the permutation that is computed within `m` calls. For each permutation
`τ` take a prover with at most `m'` queries and `n` restorations that wins the event `E σ` with
probability 1 on every permutation `σ` whose value is that of `τ`. Then one prover with at most
`m + m'` queries and `n` restorations wins `E` with probability 1 over a uniform permutation
and the coins. It computes the value by queries and plays a prover of a permutation with that
value. -/
theorem exists_prover_of_each {S : Type} [Fintype S] [DecidableEq S]
    {m m' n : ℕ} {d : (S → S) → δ} (computed : Computes m d)
    (E : Equiv.Perm S → α × Option β → Prop)
    (each : ∀ τ : Equiv.Perm S, ∃ X : Restorer (PermQuery S) S g α, X.Asks m' ∧ X.AtMost n ∧
      ∀ σ : Equiv.Perm S, d σ = d τ →
        Interaction.prob (PermQuery.answer σ) (X.erase []) (fun _ y => E σ y) = 1) :
    ∃ X : Restorer (PermQuery S) S g α, X.Asks (m + m') ∧ X.AtMost n ∧
      Interaction.share (fun σ : Equiv.Perm S => PermQuery.answer σ) (X.erase [])
        (fun σ _ y => E σ y) = 1 := by
  obtain ⟨P, bounds, wins⟩ := exists_family_of_each d E each
  exact exists_prover_of_computes computed P (fun x => (bounds x).1) (fun x => (bounds x).2) E
    wins

end ProtogaLattice.Compression.Game.Restorer
