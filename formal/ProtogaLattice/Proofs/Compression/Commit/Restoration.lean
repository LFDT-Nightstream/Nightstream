import ProtogaLattice.Spec.Compression.Commit.Protocol
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# The assumption on the opening argument, about the committed game

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

`opening_argument_restoration` is the one open proposition on the opening argument. It is
about two defined experiments of a `CommitProtocol`: the state-restoration experiment of the
committed game, whose messages are commitments and whose last phase is the opening argument,
and that of the ideal game, whose messages are the tables. It says that every family of
provers of the committed game that one machine within a profile computes has a family of
provers of the ideal game, computed within a second profile, that wins as often up to an
error, or outputs a solution for the seed's key. `Claims.OpenSecurity` exports it. It is an
assumption, and no step of a proof.

The event `W` reads the oracle, the prover's output and the verifier's view. It reads no query.
The provers of the two experiments are different trees and ask different queries, so an event
of the queries of one is no event of the other. An event that reads queries is bounded on the
ideal family, which is a family of provers of the ideal game like any other
(`opening_argument_restoration.transfer_split`).

* `Interaction.share_nonneg`, `Interaction.share_le_one`, `Interaction.share_or_le`,
  `Interaction.share_done`: a share is a probability.
* `CommitProtocol.realWins`, `CommitProtocol.idealAccepts`, `CommitProtocol.idealSolves`,
  `CommitProtocol.idealWins`, `CommitProtocol.idealWins_le`: **the events of the two
  experiments.**
* `opening_argument_restoration`: **the open proposition.**
* `opening_argument_restoration.transfer`: **under it, a bound for every ideal family within
  the extraction profile and the budgets bounds every committed family of the class.**
* `opening_argument_restoration.transfer_split`: the same with the ideal bound in three
  parts, one of which may read the ideal family's queries.
* `opening_argument_restoration.mono`: it passes to a larger error.
* `opening_argument_restoration_one`, `opening_argument_restoration_one_exists`: it holds at
  the error 1, at some extraction profile.
* `opening_argument_restoration_of_all_but`: **a prover that wins on few seeds does not
  refute it.**
* `opening_argument_restoration_false_of_family`: what refutes it.
* `CommitProtocol.accepting`, `opening_argument_restoration_accepting_false`: **it is false
  for an opening argument that accepts everything**, at every error below 1.
* `opening_argument_class_inhabited`: the class of committed provers is not empty.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game

namespace Game.Interaction

variable {T F α : Type} {Ω : Type} [Fintype Ω]

theorem share_nonneg (ans : Ω → T → F) (I : Interaction T F α)
    (E : Ω → List (T × F) → α → Prop) : 0 ≤ share ans I E :=
  div_nonneg (Finset.sum_nonneg fun _ _ => prob_nonneg _ _ _) (Nat.cast_nonneg _)

theorem share_le_one (ans : Ω → T → F) (I : Interaction T F α)
    (E : Ω → List (T × F) → α → Prop) : share ans I E ≤ 1 := by
  unfold share
  rcases Nat.eq_zero_or_pos (Fintype.card Ω) with h | h
  · rw [h]; simp
  · rw [div_le_one (by exact_mod_cast h)]
    calc ∑ ω, prob (ans ω) I (E ω) ≤ ∑ _ω : Ω, (1 : ℝ) :=
          Finset.sum_le_sum fun ω _ => prob_le_one _ _ _
      _ = Fintype.card Ω := by simp

theorem share_or_le (ans : Ω → T → F) (I : Interaction T F α)
    (E E' : Ω → List (T × F) → α → Prop) :
    share ans I (fun ω tr a => E ω tr a ∨ E' ω tr a) ≤ share ans I E + share ans I E' := by
  unfold share
  rw [← add_div, ← Finset.sum_add_distrib]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ => prob_or_le _ _ _ _)
    (Nat.cast_nonneg _)

/-- An experiment with no move has its event at every oracle or at none. -/
theorem share_done [Nonempty Ω] (ans : Ω → T → F) (a : α) {E : Ω → List (T × F) → α → Prop}
    (holds : ∀ ω, E ω [] a) : share ans (.done a) E = 1 := by
  classical
  have card : (Fintype.card Ω : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have one : ∀ ω, prob (ans ω) (.done a) (E ω) = 1 := fun ω => by
    simp only [prob]
    rw [ite_eq_left (holds ω)]
  unfold share
  simp only [one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact div_self card

end Game.Interaction

open Game.Interaction

variable {T F : Type} {Ω : Type} [Fintype Ω] {Key Sol α V A : Type}

namespace CommitProtocol

variable (P : CommitProtocol Key V A Unit Unit) (ans : Ω → T → F)

/-- **The committed experiment's event.** The share over the oracle of the probability that
the committed verifier accepts on the final path and the oracle, the prover's output and the
verifier's view have `W`. -/
noncomputable def realWins (key : Key) (W : Ω → α → V → Prop)
    (X : Restorer T F (P.real key ()) α) : ℝ :=
  share ans (X.erase []) fun ω _ y => ∃ b, y.2 = some b ∧ RealAccepts b ∧ W ω y.1 b.1

/-- The ideal verifier accepts on the final path with `W`. -/
noncomputable def idealAccepts (W : Ω → α → V → Prop)
    (X : Restorer T F (P.ideal ()) (α × Option Sol)) : ℝ :=
  share ans (X.erase []) fun ω _ y => ∃ b, y.2 = some b ∧ IdealAccepts b ∧ W ω y.1.1 b.1

/-- The ideal prover's output holds a solution. -/
noncomputable def idealSolves (Solves : Sol → Prop)
    (X : Restorer T F (P.ideal ()) (α × Option Sol)) : ℝ :=
  share ans (X.erase []) fun _ _ y => ∃ s, y.1.2 = some s ∧ Solves s

/-- **The ideal experiment's event.** The ideal verifier accepts on the final path with the
same `W`, or the prover's output holds a solution. -/
noncomputable def idealWins (Solves : Sol → Prop) (W : Ω → α → V → Prop)
    (X : Restorer T F (P.ideal ()) (α × Option Sol)) : ℝ :=
  share ans (X.erase []) fun ω _ y =>
    (∃ b, y.2 = some b ∧ IdealAccepts b ∧ W ω y.1.1 b.1) ∨ ∃ s, y.1.2 = some s ∧ Solves s

theorem idealWins_le (Solves : Sol → Prop) (W : Ω → α → V → Prop)
    (X : Restorer T F (P.ideal ()) (α × Option Sol)) :
    idealWins P ans Solves W X ≤ idealAccepts P ans W X + idealSolves P ans Solves X :=
  share_or_le ans _ _ _

end CommitProtocol

open CommitProtocol

section Assumption

variable {V A : List UInt8 → Type}

/-- **The one assumption on the opening argument.** It is the knowledge soundness of the
opening argument in the state-restoration form, stated as the existence of an ideal prover.
It is assumed and not proved.

Fixed before the provers: a protocol `P seed` with committed tables for each 32-byte seed, a
key `key seed` of the commitments for each seed, the oracle `ans`, the predicate `Solves` of a
solution for a key, the codes `wireR` and `wireI` by which a machine reads a view and writes a
move in the two games, the two profiles `attack` and `extract`, the budgets `qs` and `rs` of
the ideal prover, and the error `ε`, a function of a number of restorations and a number of
queries.

The experiment. Sampled: a uniform 32-byte seed and a uniform tape. The committed prover is a
family of state-restoration provers of the committed game of the seed, one tree for each seed
and tape, that one machine within `attack` computes (`Restorer.Computes`), with at most `m`
queries and at most `n` restorations on every path.

The proposition: there is a family of state-restoration provers of the ideal game of the
seed, with an output and possibly a solution, that one machine within `extract` computes, with
at most `qs m n` queries and `rs m n` restorations, such that for every event `W` of the seed,
the oracle, the prover's output and the verifier's view, the mean over the seed and the tape
of the committed verifier accepting with `W` (`realWins`) is at most the mean of the ideal
verifier accepting with `W` or the ideal prover's output holding a solution for the seed's
key (`idealWins`), plus `ε n m`. The ideal family is chosen before `W`.

Scope, one check a sentence. The opening argument is the field `argue` of the protocol's
`close`, a parameter: the proposition is false for an argument that accepts everything
(`opening_argument_restoration_accepting_false`) and says something only for the argument
that a statement names. `ε` is free, and the proposition holds at `ε = 1` at some extraction
profile (`opening_argument_restoration_one_exists`), so the content is in the `ε` and the
profiles that a statement names. The class is not empty at any wire
(`opening_argument_class_inhabited`), and a profile whose control holds a table over the
seeds computes every family, a prover with a broken key for each seed included, so the
proposition is expected false at such an attack profile. A prover that wins on a set of seeds
adds the set's share (`opening_argument_restoration_of_all_but`). `Solves` is free: with a
predicate that every output satisfies the proposition holds with no error and says nothing,
so a statement names the predicate with its norm bound (`Ajtai.Solves`). The codes are
parameters and nothing is asked of them, as in `Restorer.Computes`. The bound is a mean over
seeds and says nothing of one seed. -/
def opening_argument_restoration (P : ∀ seed, CommitProtocol Key (V seed) (A seed) Unit Unit)
    (ans : Ω → T → F) (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (wireR : ∀ seed, Restorer.Wire T F ((P seed).real (key seed) ()) α)
    (wireI : ∀ seed, Restorer.Wire T F ((P seed).ideal ()) (α × Option Sol))
    (attack extract : MachineProfile) (qs rs : ℕ → ℕ → ℕ) (ε : ℕ → ℕ → ℝ) : Prop :=
  ∀ (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α)
    (m n : ℕ),
    Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) attack tape wireR prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m) →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
    ∃ (tape' : ℕ)
      (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim ∧
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).Asks (qs m n)) ∧
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).AtMost (rs m n)) ∧
      ∀ W : ∀ seed, Ω → α → V seed → Prop,
        seedMean tape (fun z r =>
            realWins (P (List.ofFn z)) ans (key (List.ofFn z)) (W (List.ofFn z))
              (prover (List.ofFn z) r)) ≤
          seedMean tape' (fun z r =>
            idealWins (P (List.ofFn z)) ans (Solves (key (List.ofFn z))) (W (List.ofFn z))
              (sim (List.ofFn z) r)) + ε n m

variable {P : ∀ seed, CommitProtocol Key (V seed) (A seed) Unit Unit} {ans : Ω → T → F}
  {key : List UInt8 → Key} {Solves : Key → Sol → Prop}
  {wireR : ∀ seed, Restorer.Wire T F ((P seed).real (key seed) ()) α}
  {wireI : ∀ seed, Restorer.Wire T F ((P seed).ideal ()) (α × Option Sol)}
  {attack extract : MachineProfile} {qs rs : ℕ → ℕ → ℕ}

theorem opening_argument_restoration.mono {ε ε' : ℕ → ℕ → ℝ}
    (holds : opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs ε)
    (le : ∀ n m, ε n m ≤ ε' n m) :
    opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs ε' :=
  fun tape prover m n c a b => by
    obtain ⟨tape', sim, c', a', b', bound⟩ := holds tape prover m n c a b
    exact ⟨tape', sim, c', a', b', fun W => (bound W).trans (add_le_add_right (le n m) _)⟩

/-- **It holds at the error 1**, for an extraction profile that computes one family within
the budgets. -/
theorem opening_argument_restoration_one {tape' : ℕ}
    (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol))
    (computes : Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim)
    (asks : ∀ m n (z : Fin 32 → UInt8) (r : Fin tape' → Bool),
      (sim (List.ofFn z) r).Asks (qs m n))
    (atMost : ∀ m n (z : Fin 32 → UInt8) (r : Fin tape' → Bool),
      (sim (List.ofFn z) r).AtMost (rs m n)) :
    opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs
      fun _ _ => 1 :=
  fun tape _ m n _ _ _ => ⟨tape', sim, computes, asks m n, atMost m n, fun _ =>
    ((seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le).trans
      (le_add_of_nonneg_left ((seedMean_const tape' 0).ge.trans
        (seedMean_mono fun _ _ => share_nonneg _ _ _)))⟩

/-- **It holds at the error 1 at some extraction profile**, at every wire and all budgets:
the ideal family that names the root with a fixed output is computed within some profile. -/
theorem opening_argument_restoration_one_exists [Fintype F] [Nonempty α]
    (P : ∀ seed, CommitProtocol Key (V seed) (A seed) Unit Unit) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (wireR : ∀ seed, Restorer.Wire T F ((P seed).real (key seed) ()) α)
    (wireI : ∀ seed, Restorer.Wire T F ((P seed).ideal ()) (α × Option Sol))
    (attack : MachineProfile) (qs rs : ℕ → ℕ → ℕ) :
    ∃ extract : MachineProfile,
      opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs
        fun _ _ => 1 := by
  let sim : ∀ seed, (Fin 0 → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol) :=
    fun seed _ => .name (Classical.arbitrary (Pos ((P seed).ideal ())))
      (Classical.arbitrary α, none)
  obtain ⟨extract, computes⟩ := Restorer.exists_computes 0 wireI sim
  exact ⟨extract, opening_argument_restoration_one sim computes
    (fun _ _ _ _ => .name _ _ _) fun _ _ _ _ => .name _ _ _⟩

/-- **A prover that wins on few seeds does not refute it.** If every family of the class has
the committed event at most `δ n m` at every seed outside `bad`, the proposition holds at
`δ n m + |bad| / 2^256`, whatever the provers hold for the seeds of `bad`. -/
theorem opening_argument_restoration_of_all_but {tape' : ℕ}
    (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol))
    (computes : Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim)
    (asks : ∀ m n (z : Fin 32 → UInt8) (r : Fin tape' → Bool),
      (sim (List.ofFn z) r).Asks (qs m n))
    (atMost : ∀ m n (z : Fin 32 → UInt8) (r : Fin tape' → Bool),
      (sim (List.ofFn z) r).AtMost (rs m n))
    (bad : Finset (Fin 32 → UInt8)) {δ : ℕ → ℕ → ℝ} (hδ : ∀ n m, 0 ≤ δ n m)
    (off : ∀ (tape : ℕ)
      (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α)
      (m n : ℕ),
      Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) attack tape wireR
        prover →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      ∀ (W : ∀ seed, Ω → α → V seed → Prop) z, z ∉ bad → ∀ r,
        realWins (P (List.ofFn z)) ans (key (List.ofFn z)) (W (List.ofFn z))
          (prover (List.ofFn z) r) ≤ δ n m) :
    opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs fun n m =>
      δ n m + 1 * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8)) :=
  fun tape prover m n c a b => ⟨tape', sim, computes, asks m n, atMost m n, fun W =>
    (seedMean_le_of_all_but bad (hδ n m) (off tape prover m n c a b W)
      fun _ _ => share_le_one _ _ _).trans
      (le_add_of_nonneg_left ((seedMean_const tape' 0).ge.trans
        (seedMean_mono fun _ _ => share_nonneg _ _ _)))⟩

/-- **The transfer.** Under the proposition, a bound `δ` for every ideal family within the
extraction profile and the budgets bounds every committed family of the class by
`δ + ε n m`. -/
theorem opening_argument_restoration.transfer {ε : ℕ → ℕ → ℝ}
    (holds : opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs ε)
    (W : ∀ seed, Ω → α → V seed → Prop) {m n : ℕ} {δ : ℝ}
    (ideal : ∀ (tape' : ℕ)
      (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).Asks (qs m n)) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).AtMost (rs m n)) →
      seedMean tape' (fun z r =>
        idealWins (P (List.ofFn z)) ans (Solves (key (List.ofFn z))) (W (List.ofFn z))
          (sim (List.ofFn z) r)) ≤ δ)
    {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α)
    (computes : Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) attack tape
      wireR prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
      realWins (P (List.ofFn z)) ans (key (List.ofFn z)) (W (List.ofFn z))
        (prover (List.ofFn z) r)) ≤ δ + ε n m := by
  obtain ⟨tape', sim, c, a, b, le⟩ := holds tape prover m n computes asks atMost
  have h₁ := le W
  have h₂ := ideal tape' sim c a b
  linarith

/-- **The transfer with the ideal bound in three parts.** `W` reads the oracle, the output
and the view, in both experiments. What reads the ideal prover's queries is `terms`, any
function of the ideal family, the seed and the tape. Let every ideal prover with at most
`rs m n` restorations have the ideal verifier accepting with `W` with probability at most
`δ₀` plus its `terms`; let every ideal family within the extraction profile and the budgets
have mean `terms` at most `ε₁` and mean probability of a solution at most `ε₂`. Then under
the proposition every committed family of the class has the committed event with mean at
most `δ₀ + ε₁ + ε₂ + ε n m`. -/
theorem opening_argument_restoration.transfer_split {ε : ℕ → ℕ → ℝ}
    (holds : opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs ε)
    (W : ∀ seed, Ω → α → V seed → Prop) {m n : ℕ} {δ₀ ε₁ ε₂ : ℝ}
    (terms : ∀ seed, Restorer T F ((P seed).ideal ()) (α × Option Sol) → ℝ)
    (each : ∀ seed (X : Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      X.AtMost (rs m n) → idealAccepts (P seed) ans (W seed) X ≤ δ₀ + terms seed X)
    (bounded : ∀ (tape' : ℕ)
      (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).Asks (qs m n)) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).AtMost (rs m n)) →
      seedMean tape' (fun z r => terms (List.ofFn z) (sim (List.ofFn z) r)) ≤ ε₁)
    (hard : ∀ (tape' : ℕ)
      (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).Asks (qs m n)) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).AtMost (rs m n)) →
      seedMean tape' (fun z r =>
        idealSolves (P (List.ofFn z)) ans (Solves (key (List.ofFn z)))
          (sim (List.ofFn z) r)) ≤ ε₂)
    {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α)
    (computes : Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) attack tape
      wireR prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
      realWins (P (List.ofFn z)) ans (key (List.ofFn z)) (W (List.ofFn z))
        (prover (List.ofFn z) r)) ≤ δ₀ + ε₁ + ε₂ + ε n m :=
  holds.transfer W (fun tape' sim c a b => by
    have split : seedMean tape' (fun z r =>
        idealWins (P (List.ofFn z)) ans (Solves (key (List.ofFn z))) (W (List.ofFn z))
          (sim (List.ofFn z) r)) ≤
        seedMean tape' (fun z r => (δ₀ + terms (List.ofFn z) (sim (List.ofFn z) r)) +
          idealSolves (P (List.ofFn z)) ans (Solves (key (List.ofFn z)))
            (sim (List.ofFn z) r)) :=
      seedMean_mono fun z r => (idealWins_le _ ans _ _ _).trans
        (add_le_add (each _ _ (b z r)) le_rfl)
    rw [seedMean_add, seedMean_add, seedMean_const] at split
    linarith [bounded tape' sim c a b, hard tape' sim c a b]) prover computes asks atMost

/-- **What refutes it**: one family of the class whose committed event exceeds `δ + ε n m`,
where `δ` bounds every ideal family within the extraction profile and the budgets. -/
theorem opening_argument_restoration_false_of_family {ε : ℕ → ℕ → ℝ}
    (W : ∀ seed, Ω → α → V seed → Prop) {m n : ℕ} {δ : ℝ}
    (ideal : ∀ (tape' : ℕ)
      (sim : ∀ seed, (Fin tape' → Bool) → Restorer T F ((P seed).ideal ()) (α × Option Sol)),
      Restorer.Computes (g := fun seed => (P seed).ideal ()) extract tape' wireI sim →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).Asks (qs m n)) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape' → Bool), (sim (List.ofFn z) r).AtMost (rs m n)) →
      seedMean tape' (fun z r =>
        idealWins (P (List.ofFn z)) ans (Solves (key (List.ofFn z))) (W (List.ofFn z))
          (sim (List.ofFn z) r)) ≤ δ)
    {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α)
    (computes : Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) attack tape
      wireR prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n)
    (cheats : ¬ seedMean tape (fun z r =>
      realWins (P (List.ofFn z)) ans (key (List.ofFn z)) (W (List.ofFn z))
        (prover (List.ofFn z) r)) ≤ δ + ε n m) :
    ¬ opening_argument_restoration P ans key Solves wireR wireI attack extract qs rs ε :=
  fun holds => cheats (holds.transfer W ideal prover computes asks atMost)

/-- **The class is inhabited**: every family of provers of the committed game, the honest one
included, is computed within some profile. -/
theorem opening_argument_class_inhabited [Fintype F] (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F ((P seed).real (key seed) ()) α) :
    ∃ profile : MachineProfile,
      Restorer.Computes (g := fun seed => (P seed).real (key seed) ()) profile tape wireR
        prover :=
  Restorer.exists_computes tape wireR prover

end Assumption

/-! ## An opening argument that accepts everything -/

/-- The protocol with no message whose ideal check rejects and whose opening argument
accepts. -/
def CommitProtocol.accepting (Key : Type) : CommitProtocol Key Unit Empty Unit Unit :=
  .close () (fun _ => .pure none) fun _ _ => .pure true

/-- **The proposition is false for an opening argument that accepts everything.** In the
protocol `accepting` the committed verifier accepts the prover that names the root, and the
ideal verifier accepts nothing. With a solution predicate that nothing satisfies, the
proposition fails at every error with `ε 0 0 < 1`, at every attack profile that computes the
family of that one prover. -/
theorem opening_argument_restoration_accepting_false [Nonempty Ω] (ans : Ω → T → F)
    (key : List UInt8 → Key) {Solves : Key → Sol → Prop} (hard : ∀ k s, ¬ Solves k s) (a : α)
    (wireR : ∀ seed, Restorer.Wire T F ((CommitProtocol.accepting Key).real (key seed) ()) α)
    (wireI : ∀ _seed : List UInt8,
      Restorer.Wire T F ((CommitProtocol.accepting Key).ideal ()) (α × Option Sol))
    {attack : MachineProfile} (extract : MachineProfile) (qs rs : ℕ → ℕ → ℕ)
    (computes : Restorer.Computes (g := fun seed => (CommitProtocol.accepting Key).real
      (key seed) ()) attack 0 wireR fun _ _ => .name () a)
    {ε : ℕ → ℕ → ℝ} (small : ε 0 0 < 1) :
    ¬ opening_argument_restoration (fun _ => CommitProtocol.accepting Key) ans key Solves
      wireR wireI attack extract qs rs ε := by
  refine opening_argument_restoration_false_of_family (fun _ _ _ _ => True) (m := 0) (n := 0)
    (δ := 0) (fun tape' sim _ _ _ => ?_) (fun _ _ => .name () a) computes
    (fun _ _ => .name _ _ _) (fun _ _ => .name _ _ _) ?_
  · refine ((seedMean_mono fun z r => le_of_eq ?_).trans (seedMean_const tape' 0).le)
    unfold idealWins share
    rw [Finset.sum_eq_zero fun ω _ => prob_eq_zero _ _ ?_, zero_div]
    rintro tr ⟨⟨out, sol⟩, res⟩ (⟨⟨v, o⟩, -, accepts, -⟩ | ⟨s, -, solves⟩)
    · cases o with
      | none => exact Bool.false_ne_true accepts
      | some e => exact e.elim
    · exact hard _ _ solves
  · have one : ∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool),
        realWins (CommitProtocol.accepting Key) ans (key (List.ofFn z))
          (fun _ (_ : α) _ => True) (.name () a) = 1 := fun z r => by
      unfold realWins
      show share ans (Interaction.done (a, some ((), true))) _ = 1
      refine share_done ans _ fun _ => ?_
      exact ⟨((), true), rfl, rfl, trivial⟩
    intro le
    have least := (seedMean_const 0 (1 : ℝ)).ge.trans
      ((seedMean_mono fun z r => (one z r).ge).trans le)
    linarith

end ProtogaLattice.Compression
