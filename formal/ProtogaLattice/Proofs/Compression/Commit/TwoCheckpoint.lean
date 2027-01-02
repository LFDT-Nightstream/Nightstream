import ProtogaLattice.Proofs.Compression.Commit.Checkpoints

/-!
# The opening argument with a second commitment after the first coins: an extension, assumed

Decision record: `paper/decisions/DR-050-final-composition.md`.

`two_checkpoint_opening_assumption` is `opening_assumption` for a protocol with one more
message that holds a table, sent after the first coins, and with a conclusion about the
accepted path. **It is not ePrint 2026/1983, Theorem 10.45.** That theorem has every
commitment in the first message and concludes a relation on the statement. This proposition
is an extension that nobody has proved on paper, and it needs a cryptographer's review: open
items (a) and (b) of `paper/decisions/DR-047-opening-argument-assumption.md`.

What is kept from the published shape: one rewinding strategy named before the provers, the
extraction experiment of Definition 10.15 (`Game.experiment`), an expected number of reruns,
a failure probability with the terms of equation (209), and a kernel term at every machine
profile. What differs:

* **Two checkpoints.** The protocol is in the shape `Committed.InShapeAt 1`.
* **The conclusion reads the accepted path.** The strategy returns a table for every message
  of the path, and it succeeds when those tables explain the path (`Committed.Explained`):
  the commitments open to them, the coins of the path avoid the ideal game's bad sets, and
  the ideal check accepts. No application relation and no row is named: the row that the
  opening argument has to prove is the protocol's own end test.
* **A family of protocols.** The protocol, its view and its accepted result may depend on the
  seed, as the deployed instance's do.

* `Committed.PathOut`, `Committed.PathFails`, `Committed.PathSolved`,
  `Committed.PathExplained`: the events of the experiment.
* `CommittedProvers`, `PathExtractor`, `pathReruns`, `pathShare`: the families of provers,
  **the rewinding strategy**, and its numbers.
* `checkpoint_extraction_pair`, `two_checkpoint_opening_assumption`: **the propositions.**
* `Committed.share_unexplained_le`, `Committed.share_accepted_le`,
  `checkpoint_extraction_pair.unexplained`, `checkpoint_extraction_pair.accepted`: **what the
  pair gives**: an accepted path that no tables explain is rare, and an accepted path with a
  bad view is rare or is explained with that view.
* `checkpoint_extraction_pair.mono`, `PathExtractor.silent`,
  `checkpoint_extraction_pair_one`, `two_checkpoint_opening_assumption_one`: the pair at
  larger numbers, and **the proposition holds at the setup loss 1**.
* `checkpoint_extraction_pair.silent_accepted`,
  `two_checkpoint_opening_assumption_silent_false`: **with the strategy that returns nothing
  the proposition is the soundness of the committed game outright**, and a family that the
  verifier accepts more often than the error refutes it.
* `two_checkpoint_opening_assumption_false_of_unexplained`: what refutes it at every
  strategy.
* `accepting_not_checkpoint_pair`, `accepting_not_two_checkpoint_assumption`: **the
  proposition is false for an opening argument that accepts everything**, for every strategy.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Game.Interaction

variable {T F α Sol Key : Type}

namespace Committed

variable {V A : Type} (S : Committed Key V A)

/-- The strategy's result: a table for every message, a solution, or nothing. -/
abbrev PathOut (Sol : Type) : Type :=
  Option (S.protocol.Tables ⊕ Sol)

variable {S}

/-- **Extraction fails**: the verifier accepts and the strategy returns neither tables that
explain the accepted path nor a solution for the key. -/
def PathFails (rel : S.protocol.Relaxation) (key : Key) (Solves : Key → Sol → Prop)
    (z : S.Run key α × S.PathOut Sol × ℕ) : Prop :=
  S.Accepted key z.1 ∧ (∀ w, z.2.1 = some (.inl w) → ¬ ∃ y, S.Explained rel key z.1 w y) ∧
    ∀ s, z.2.1 = some (.inr s) → ¬ Solves key s

/-- The strategy returns a solution for the key. -/
def PathSolved (key : Key) (Solves : Key → Sol → Prop) (z : S.Run key α × S.PathOut Sol × ℕ) :
    Prop :=
  ∃ s, z.2.1 = some (.inr s) ∧ Solves key s

/-- **The verifier accepts and the strategy's tables explain the accepted path**, with the
view and the accepted result `y`. -/
def PathExplained (rel : S.protocol.Relaxation) (key : Key)
    (z : S.Run key α × S.PathOut Sol × ℕ) (y : V × A) : Prop :=
  S.Accepted key z.1 ∧ ∃ w, z.2.1 = some (.inl w) ∧ S.Explained rel key z.1 w y

end Committed

section Families

variable {Ω : Type} [Fintype Ω] {V A : List UInt8 → Type}

variable (T F) in
/-- A family of state-restoration provers of the committed games of a family of protocols:
one for each seed and each tape of `tape` bits. -/
abbrev CommittedProvers (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (α : Type) (tape : ℕ) : Type :=
  ∀ seed, (Fin tape → Bool) → Restorer T F ((S seed).real (key seed)) α

/-- **A rewinding strategy for a family of protocols, named before the prover.** For a seed
and a first run it is a `Rewinder` of the seed's committed game. It reads the seed, which
fixes the protocol and the key, the first run and the runs it asks for, and no prover and no
tape. Nothing else is asked of it, as of `Committed.Extractor`: it is any function of Lean. -/
abbrev PathExtractor (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (α Sol : Type) : Type 1 :=
  ∀ seed, (S seed).Run (key seed) α →
    Rewinder ((S seed).real (key seed)) α ((S seed).PathOut Sol)

variable (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
  (ans : Ω → T → F)

/-- The expected number of reruns, over the seed, the tape, the oracle and the coins. -/
noncomputable def pathReruns {tape : ℕ} (prover : CommittedProvers T F S key α tape)
    (E : PathExtractor S key α Sol) : ℝ :=
  seedMean tape fun z r => shareMean ans
    (experiment (prover (List.ofFn z) r) (E (List.ofFn z))) fun y => (y.2.2 : ℝ)

/-- The probability of an event of the extraction experiment, over the seed, the tape, the
oracle and the coins. -/
noncomputable def pathShare {tape : ℕ} (prover : CommittedProvers T F S key α tape)
    (E : PathExtractor S key α Sol)
    (event : ∀ seed, (S seed).Run (key seed) α × (S seed).PathOut Sol × ℕ → Prop) : ℝ :=
  seedMean tape fun z r => share ans
    (experiment (prover (List.ofFn z) r) (E (List.ofFn z))) fun _ _ y => event (List.ofFn z) y

/-- **The named strategy meets the three bounds on a family of protocols.** Against every
family of state-restoration provers of the committed games with at most `n` restorations,
the strategy `E`

* reruns the prover at most `runs n` times in expectation,
* fails with probability at most `err n` (`Committed.PathFails`), and
* at every profile `attack` within which one machine prints the family at the codes `codes`
  (`Restorer.Prints`), returns a solution for the seed's key with probability at most
  `δ attack n`.

It is `opening_extraction_pair` with the path's tables in place of a relaxed opening of the
first commitment. The oracle space is asked to be inhabited. -/
def checkpoint_extraction_pair [Nonempty Ω] (rel : ∀ seed, (S seed).protocol.Relaxation)
    (Solves : Key → Sol → Prop) (runs err : ℕ → ℝ)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    (δ : MachineProfile → ℕ → ℝ) (E : PathExtractor S key α Sol) : Prop :=
  ∀ (tape n : ℕ) (prover : CommittedProvers T F S key α tape),
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      pathReruns S key ans prover E ≤ runs n ∧
      pathShare S key ans prover E
        (fun seed => Committed.PathFails (rel seed) (key seed) Solves) ≤ err n ∧
      ∀ attack : MachineProfile,
        Restorer.Prints (g := fun seed => (S seed).real (key seed)) attack tape codes prover →
        pathShare S key ans prover E (fun seed => Committed.PathSolved (key seed) Solves) ≤
          δ attack n

/-- **The assumption on an opening argument with a second commitment after the first
coins.** It is assumed and not proved, and **it is not a published theorem**: ePrint
2026/1983, Theorem 10.45, has every commitment in the first message and concludes a relation
on the statement. This proposition extends its statement to two checkpoints and to a
conclusion about the accepted path. Nobody has written its proof. The route argued in
`paper/decisions/DR-047-opening-argument-assumption.md`, open item (a), is an instance of the
generic Theorem 10.17 of that paper with a set of two checkpoints (Definition 10.16,
Corollary 10.25, Proposition 10.44). A cryptographer has to review it before any number here
is relied on.

Named by the statement, before the provers: a family of protocols `S seed`, the relaxed
openings `rel seed` of every commitment, the oracle `ans` over an inhabited space, a key
`key seed` for each 32-byte seed, the predicate `Solves` of a solution for a key, the opening
argument's numbers `tree`, `εopen` and `δsetup`, the codes `codes`, the kernel term `δ` at
each profile, and the rewinding strategy `E`.

The proposition: for every list `es` of stage densities, none negative, if

* each protocol has at most one message after the first that holds a table, every other
  message is its own clear part, and the ideal check is a test with no move
  (`Committed.InShapeAt 1`), and
* the draws of each ideal game have the densities `es` (`Game.StageCostLe`),

then `checkpoint_extraction_pair` holds of `E` at `2 (n + 2) tree` expected reruns, at the
error `(n + 1) (εopen + ∑ es) + δsetup`, and at the kernel term `δ attack n`.

How it reads against the published theorem. The two formulas are those of Theorem 10.45 and
equation (209), kept so that the published case is an instance: nothing in the cited paper
gives them for two checkpoints. There `tree` is `Tree⁰_ck(sch)` and one added checkpoint
doubles the tree size, so with a second checkpoint the `tree` of a statement is not the
published number (argued, not checked). `εopen`, `δsetup`, `δ` and `n` read as in
`opening_assumption`.

What replaces conditions (a) to (c). The published theorem concludes the application
relation from segment soundness (a), (b) and the row (c). This proposition concludes that the
returned tables explain the accepted path (`Committed.Explained`): the path's coins avoid the
bad sets of the ideal game on those tables and the ideal check accepts. So no relation and no
row is named. The row that the opening argument `argue` is declared to prove of the committed
tables is the ideal check at the end of the path, and Lean has no verifier of `argue`, so
nothing here checks that `argue` proves it.

Scope, one check a sentence. The strategy is a free object, as in `opening_assumption`. The
proposition is false for an argument that accepts everything, whatever `E` is
(`accepting_not_two_checkpoint_assumption`). It holds when `δsetup` is at least 1
(`two_checkpoint_opening_assumption_one`), so the content is in the numbers. It gives that an
accepted path with a bad view is explained with that view, up to the error and the kernel
term (`checkpoint_extraction_pair.accepted`); it does not give that the claim of such a path
is true, which is the soundness of the ideal game against a prover that sends the tables.
`δ` is assumed and is not derived from Module-SIS. The class has the codes as a parameter.
The bounds are means over the seed. -/
def two_checkpoint_opening_assumption [Nonempty Ω]
    (rel : ∀ seed, (S seed).protocol.Relaxation) (Solves : Key → Sol → Prop) (tree : ℕ)
    (εopen δsetup : ℝ) (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    (δ : MachineProfile → ℕ → ℝ) (E : PathExtractor S key α Sol) : Prop :=
  ∀ es : List ℝ, (∀ e ∈ es, 0 ≤ e) → (∀ seed, (S seed).InShapeAt 1) →
    (∀ seed x m, ((S seed).idealAt x m).StageCostLe es) →
    checkpoint_extraction_pair S key ans rel Solves (fun n => 2 * (n + 2) * tree)
      (fun n => (n + 1) * (εopen + es.sum) + δsetup) codes δ E

end Families

/-! ## What the pair gives -/

section Consequences

variable {Ω : Type} [Fintype Ω] {V A : Type} {S : Committed Key V A}

open Committed

private theorem share_first (ans : Ω → T → F) (k : Key) (X : Restorer T F (S.real k) α)
    (E : S.Run k α → Rewinder (S.real k) α (S.PathOut Sol)) (Ev : S.Run k α → Prop) :
    share ans (X.replay [] []) (fun _ _ r => Ev r) =
      share ans (experiment X E) (fun _ _ z => Ev z.1) :=
  share_congr ans fun ω => (prob_seq_fst (ans ω) Ev (fun r => (E r).against X) _).symm

/-- **An accepted path that no tables explain is charged to the strategy.** In the extraction
experiment of any prover and any strategy, the verifier accepts a path that no tables explain
with probability at most that of `PathFails` plus that of `PathSolved`. The left side is an
event of the prover's own run. -/
theorem Committed.share_unexplained_le (rel : S.protocol.Relaxation) (ans : Ω → T → F)
    (Solves : Key → Sol → Prop) (k : Key) (X : Restorer T F (S.real k) α)
    (E : S.Run k α → Rewinder (S.real k) α (S.PathOut Sol)) :
    share ans (X.replay [] [])
        (fun _ _ r => S.Accepted k r ∧ ¬ ∃ w y, S.Explained rel k r w y) ≤
      share ans (experiment X E) (fun _ _ z => PathFails rel k Solves z) +
        share ans (experiment X E) (fun _ _ z => PathSolved k Solves z) := by
  classical
  rw [share_first ans k X E fun r => S.Accepted k r ∧ ¬ ∃ w y, S.Explained rel k r w y]
  refine (share_mono ans _ fun _ _ z bad => ?_).trans (share_or_le ans _ _ _)
  by_cases solved : PathSolved k Solves z
  · exact Or.inr solved
  · exact Or.inl ⟨bad.1, fun w _ ⟨y, explained⟩ => bad.2 ⟨w, y, explained⟩,
      fun s out solves => solved ⟨s, out, solves⟩⟩

/-- **An accepted path with a bad view is explained with that view, or charged to the
strategy.** In the extraction experiment of any prover and any strategy, the verifier accepts
with a view in `Bad` with probability at most that of `PathFails`, plus that of `PathSolved`,
plus the probability that the strategy's tables explain the accepted path with a view in
`Bad`. -/
theorem Committed.share_accepted_le (rel : S.protocol.Relaxation) (ans : Ω → T → F)
    (Solves : Key → Sol → Prop) (k : Key) (Bad : V → Prop) (X : Restorer T F (S.real k) α)
    (E : S.Run k α → Rewinder (S.real k) α (S.PathOut Sol)) :
    share ans (X.replay [] [])
        (fun _ _ r => ∃ v, follow (S.real k) r.1 r.2.1 = some (v, true) ∧ Bad v) ≤
      share ans (experiment X E) (fun _ _ z => PathFails rel k Solves z) +
        share ans (experiment X E) (fun _ _ z => PathSolved k Solves z) +
        share ans (experiment X E)
          (fun _ _ z => ∃ y, PathExplained rel k z y ∧ Bad y.1) := by
  classical
  rw [share_first ans k X E fun r => ∃ v, follow (S.real k) r.1 r.2.1 = some (v, true) ∧ Bad v]
  refine (share_mono ans _ fun _ _ z ⟨v, accepted, bad⟩ => ?_).trans
    ((share_or_le ans _ _ _).trans (add_le_add (share_or_le ans _ _ _) le_rfl))
  by_cases solved : PathSolved k Solves z
  · exact Or.inl (Or.inr solved)
  by_cases explained : ∃ w, z.2.1 = some (.inl w) ∧ ∃ y, S.Explained rel k z.1 w y
  · obtain ⟨w, out, y, holds⟩ := explained
    refine Or.inr ⟨y, ⟨⟨v, accepted⟩, w, out, holds⟩, ?_⟩
    rw [holds.view accepted]
    exact bad
  · exact Or.inl (Or.inl ⟨⟨v, accepted⟩, fun w out holds => explained ⟨w, out, holds⟩,
      fun s out solves => solved ⟨s, out, solves⟩⟩)

end Consequences

section FamilyConsequences

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] {V A : List UInt8 → Type}
  {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key} {ans : Ω → T → F}
  {rel : ∀ seed, (S seed).protocol.Relaxation} {Solves : Key → Sol → Prop}
  {runs err : ℕ → ℝ} {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
  {δ : MachineProfile → ℕ → ℝ} {E : PathExtractor S key α Sol}

/-- **The pair bounds the accepted paths that no tables explain**, for a family that one
machine within `attack` prints, at the sum of the error and the kernel term. -/
theorem checkpoint_extraction_pair.unexplained
    (pair : checkpoint_extraction_pair S key ans rel Solves runs err codes δ E)
    (attack : MachineProfile) {tape n : ℕ} (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attack tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => (S (List.ofFn z)).Accepted (key (List.ofFn z)) y ∧
        ¬ ∃ w v, (S (List.ofFn z)).Explained (rel (List.ofFn z)) (key (List.ofFn z)) y w v) ≤
      err n + δ attack n := by
  obtain ⟨-, fails, solved⟩ := pair tape n prover atMost
  have each := seedMean_mono (tape := tape) fun z r =>
    Committed.share_unexplained_le (rel (List.ofFn z)) ans Solves (key (List.ofFn z))
      (prover (List.ofFn z) r) (E (List.ofFn z))
  rw [seedMean_add] at each
  exact each.trans (add_le_add fails (solved attack prints))

/-- **The pair bounds the accepted paths with a bad view by the explained ones**: for a
family that one machine within `attack` prints, the mean probability that the committed
verifier accepts with a view in `Bad` is at most the error, plus the kernel term, plus the
mean probability that the strategy's tables explain the accepted path with a view in
`Bad`. -/
theorem checkpoint_extraction_pair.accepted
    (pair : checkpoint_extraction_pair S key ans rel Solves runs err codes δ E)
    (Bad : ∀ seed, V seed → Prop) (attack : MachineProfile) {tape n : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attack tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => ∃ v, follow ((S (List.ofFn z)).real (key (List.ofFn z))) y.1 y.2.1 =
        some (v, true) ∧ Bad (List.ofFn z) v) ≤
      err n + δ attack n + pathShare S key ans prover E fun seed z =>
        ∃ y, Committed.PathExplained (rel seed) (key seed) z y ∧ Bad seed y.1 := by
  obtain ⟨-, fails, solved⟩ := pair tape n prover atMost
  have each := seedMean_mono (tape := tape) fun z r =>
    Committed.share_accepted_le (rel (List.ofFn z)) ans Solves (key (List.ofFn z))
      (Bad (List.ofFn z)) (prover (List.ofFn z) r) (E (List.ofFn z))
  rw [seedMean_add, seedMean_add] at each
  exact each.trans (add_le_add (add_le_add fails (solved attack prints)) le_rfl)

/-- **The pair passes to larger numbers.** -/
theorem checkpoint_extraction_pair.mono {runs' err' : ℕ → ℝ} {δ' : MachineProfile → ℕ → ℝ}
    (pair : checkpoint_extraction_pair S key ans rel Solves runs err codes δ E)
    (hruns : ∀ n, runs n ≤ runs' n) (herr : ∀ n, err n ≤ err' n)
    (hδ : ∀ attack n, δ attack n ≤ δ' attack n) :
    checkpoint_extraction_pair S key ans rel Solves runs' err' codes δ' E :=
  fun tape n prover atMost => by
    obtain ⟨runs₀, fails, solved⟩ := pair tape n prover atMost
    exact ⟨runs₀.trans (hruns n), fails.trans (herr n),
      fun attack prints => (solved attack prints).trans (hδ attack n)⟩

end FamilyConsequences

/-! ## The pair at the error 1 -/

section Trivial

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] {V A : List UInt8 → Type}

/-- The strategy that returns nothing. -/
def PathExtractor.silent (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key)
    (α Sol : Type) : PathExtractor S key α Sol :=
  fun _ _ => .out none

/-- **The pair holds at the error 1** of the strategy that returns nothing, with no rerun and
no solution, for every family of protocols and every codes. -/
theorem checkpoint_extraction_pair_one (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (ans : Ω → T → F) (rel : ∀ seed, (S seed).protocol.Relaxation)
    (Solves : Key → Sol → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α) :
    checkpoint_extraction_pair S key ans rel Solves (fun _ => 0) (fun _ => 1) codes
      (fun _ _ => 0) (PathExtractor.silent S key α Sol) :=
  fun tape _ prover _ => ⟨(seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le,
    (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le,
    fun _ _ => (seedMean_eq fun _ _ => share_eq_zero ans _ fun ω =>
      prob_zero_of_all (ans ω) _ ((all_experiment_out _ _).mono fun _ h ⟨s, out, _⟩ => by
        rw [h] at out
        cases out)).le⟩

/-- **The assumption holds when the setup's loss is 1**, of the strategy that returns
nothing, at every nonnegative `εopen` and kernel term. So its content is in the numbers. -/
theorem two_checkpoint_opening_assumption_one (S : ∀ seed, Committed Key (V seed) (A seed))
    (key : List UInt8 → Key) (ans : Ω → T → F) (rel : ∀ seed, (S seed).protocol.Relaxation)
    (Solves : Key → Sol → Prop) (tree : ℕ) {εopen δsetup : ℝ}
    (codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α)
    {δ : MachineProfile → ℕ → ℝ} (hε : 0 ≤ εopen) (hsetup : 1 ≤ δsetup)
    (hδ : ∀ attack n, 0 ≤ δ attack n) :
    two_checkpoint_opening_assumption S key ans rel Solves tree εopen δsetup codes δ
      (PathExtractor.silent S key α Sol) :=
  fun es nonneg _ _ =>
    (checkpoint_extraction_pair_one S key ans rel Solves codes).mono
      (fun n => by positivity)
      (fun n => le_add_of_nonneg_of_le
        (mul_nonneg (by positivity) (add_nonneg hε (List.sum_nonneg nonneg))) hsetup)
      hδ

/-- **With the strategy that returns nothing, the pair is a bound on acceptance.** Its
second bound is then that the committed verifier accepts every family of provers with at
most `n` restorations with mean probability at most `err n`, whether or not a machine prints
the family. So with that strategy the proposition states the soundness of the committed
game outright, and nothing is left for a bound on the table game to give. -/
theorem checkpoint_extraction_pair.silent_accepted
    {S : ∀ seed, Committed Key (V seed) (A seed)} {key : List UInt8 → Key} {ans : Ω → T → F}
    {rel : ∀ seed, (S seed).protocol.Relaxation} {Solves : Key → Sol → Prop}
    {runs err : ℕ → ℝ} {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {δ : MachineProfile → ℕ → ℝ}
    (pair : checkpoint_extraction_pair S key ans rel Solves runs err codes δ
      (PathExtractor.silent S key α Sol))
    {tape n : ℕ} (prover : CommittedProvers T F S key α tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => (S (List.ofFn z)).Accepted (key (List.ofFn z)) y) ≤ err n := by
  obtain ⟨-, fails, -⟩ := pair tape n prover atMost
  refine (seedMean_mono fun z r => ?_).trans fails
  rw [share_first ans (key (List.ofFn z)) (prover (List.ofFn z) r)
    (PathExtractor.silent S key α Sol (List.ofFn z))
    fun y => (S (List.ofFn z)).Accepted (key (List.ofFn z)) y]
  unfold share
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ =>
    prob_le_of_all (ans ω) _ ((all_experiment_out _ _).mono fun y h accepted =>
      ⟨accepted, fun _ out => (Option.some_ne_none _ ((congrArg Prod.fst h).symm.trans out).symm).elim,
        fun _ out => (Option.some_ne_none _ ((congrArg Prod.fst h).symm.trans out).symm).elim⟩))
    (Nat.cast_nonneg _)

/-- **The assumption is false of the strategy that returns nothing** where the committed
verifier accepts a family of provers with at most `n` restorations more often than the
error at `n`. No class is named: the family need not be printed by a machine. So the
assumption holds of that strategy only where the committed game is sound outright, and an
honest prover of a complete argument refutes it at every error below its probability. -/
theorem two_checkpoint_opening_assumption_silent_false
    (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key) (ans : Ω → T → F)
    (rel : ∀ seed, (S seed).protocol.Relaxation) (Solves : Key → Sol → Prop) {tree : ℕ}
    {εopen δsetup : ℝ} {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {δ : MachineProfile → ℕ → ℝ} {es : List ℝ} (hes : ∀ e ∈ es, 0 ≤ e)
    (shape : ∀ seed, (S seed).InShapeAt 1)
    (cost : ∀ seed x m, ((S seed).idealAt x m).StageCostLe es) {tape n : ℕ}
    (prover : CommittedProvers T F S key α tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    {c : ℝ} (above : ((n : ℝ) + 1) * (εopen + es.sum) + δsetup < c)
    (accepted : c ≤ seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
        fun _ _ y => (S (List.ofFn z)).Accepted (key (List.ofFn z)) y)) :
    ¬ two_checkpoint_opening_assumption S key ans rel Solves tree εopen δsetup codes δ
      (PathExtractor.silent S key α Sol) := fun holds => by
  have le := (holds es hes shape cost).silent_accepted prover atMost
  exact absurd (accepted.trans le) (not_le.mpr above)

end Trivial

/-! ## What refutes the proposition -/

section Refuted

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] {V A : List UInt8 → Type}

/-- **What refutes the assumption, at every strategy**: one family of the class with at
most `n` restorations whose accepted path is explained by no tables more often than the
error and the kernel term at `n`. -/
theorem two_checkpoint_opening_assumption_false_of_unexplained
    (S : ∀ seed, Committed Key (V seed) (A seed)) (key : List UInt8 → Key) (ans : Ω → T → F)
    (rel : ∀ seed, (S seed).protocol.Relaxation) (Solves : Key → Sol → Prop) {tree : ℕ}
    {εopen δsetup : ℝ} {codes : ∀ seed, Restorer.Codes T F ((S seed).real (key seed)) α}
    {δ : MachineProfile → ℕ → ℝ} (E : PathExtractor S key α Sol) {es : List ℝ}
    (hes : ∀ e ∈ es, 0 ≤ e) (shape : ∀ seed, (S seed).InShapeAt 1)
    (cost : ∀ seed x m, ((S seed).idealAt x m).StageCostLe es) (attack : MachineProfile)
    {tape n : ℕ} (prover : CommittedProvers T F S key α tape)
    (prints : Restorer.Prints (g := fun seed => (S seed).real (key seed)) attack tape codes
      prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    {c : ℝ} (above : ((n : ℝ) + 1) * (εopen + es.sum) + δsetup + δ attack n < c)
    (unexplained : c ≤ seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
        fun _ _ y => (S (List.ofFn z)).Accepted (key (List.ofFn z)) y ∧
          ¬ ∃ w v, (S (List.ofFn z)).Explained (rel (List.ofFn z)) (key (List.ofFn z)) y w
            v)) :
    ¬ two_checkpoint_opening_assumption S key ans rel Solves tree εopen δsetup codes δ E :=
  fun holds => by
    have le := (holds es hes shape cost).unexplained attack prover prints atMost
    exact absurd (unexplained.trans le) (not_le.mpr above)

end Refuted

/-! ## An opening argument that accepts everything -/

section Accepting

variable {Ω : Type} [Fintype Ω] [Nonempty Ω]

open Committed

/-- **The pair is false for an opening argument that accepts everything**, for every
strategy, every relaxed openings and every predicate of a solution, when the error and the
kernel term at no restoration sum to less than 1 at a profile whose class has the family
that names the one path. The ideal check of that protocol rejects, so no tables explain its
accepted path. -/
theorem accepting_not_checkpoint_pair (key : List UInt8 → Key) (ans : Ω → T → F)
    (rel : List UInt8 → (accepting Key).protocol.Relaxation) (Solves : Key → Sol → Prop)
    (a : α) {attack : MachineProfile}
    {codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack codes 0 (acceptingProver T F key a))
    {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ}
    (E : PathExtractor (fun _ => accepting Key) key α Sol) (small : err 0 + δ attack 0 < 1) :
    ¬ checkpoint_extraction_pair (fun _ => accepting Key) key ans rel Solves runs err codes δ
      E := by
  intro pair
  have le := pair.unexplained attack (n := 0) (acceptingProver T F key a) inClass
    fun _ _ => .name _ _ _
  have one : ∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool),
      share ans ((acceptingProver T F key a (List.ofFn z) r).replay [] [])
        (fun _ _ y => (accepting Key).Accepted (key (List.ofFn z)) y ∧
          ¬ ∃ w v, (accepting Key).Explained (rel (List.ofFn z)) (key (List.ofFn z)) y w v) =
        1 :=
    fun z r => share_done ans _ fun _ => ⟨⟨(), rfl⟩, fun ⟨_, v, _⟩ => v.2.elim⟩
  have := (seedMean_eq one).ge.trans le
  linarith

/-- **The assumption is false for an opening argument that accepts everything**, for every
strategy, when `εopen + δsetup + δ attack 0 < 1` at a profile whose class has the family that
names the one path. -/
theorem accepting_not_two_checkpoint_assumption (key : List UInt8 → Key) (ans : Ω → T → F)
    (rel : List UInt8 → (accepting Key).protocol.Relaxation) (Solves : Key → Sol → Prop)
    (a : α) {tree : ℕ} {εopen δsetup : ℝ} {δ : MachineProfile → ℕ → ℝ}
    {attack : MachineProfile}
    {codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack codes 0 (acceptingProver T F key a))
    (E : PathExtractor (fun _ => accepting Key) key α Sol)
    (small : εopen + δsetup + δ attack 0 < 1) :
    ¬ two_checkpoint_opening_assumption (fun _ => accepting Key) key ans rel Solves tree εopen
      δsetup codes δ E :=
  fun holds => accepting_not_checkpoint_pair key ans rel Solves a inClass E
    (by simp only [Nat.cast_zero, zero_add, one_mul, List.sum_nil, add_zero]; exact small)
    (holds [] (fun _ mem => absurd mem List.not_mem_nil)
      (fun _ => ((accepting Key).inShape_iff.mp accepting_inShape).mono (Nat.zero_le 1))
      fun _ _ _ => trivial)

end Accepting

end ProtogaLattice.Compression
