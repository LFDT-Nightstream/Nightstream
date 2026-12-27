import ProtogaLattice.Spec.Compression.Commit.Protocol
import ProtogaLattice.Proofs.Compression.Commit.Rewind

/-!
# The assumption on the opening argument: extraction by rewinding, with the kernel term

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

`opening_assumption` is the one open proposition on the opening argument. It has the shape of
ePrint 2026/1983 (revision of 2026-11-23), Theorem 10.45 and Theorem 10.46, with the
extraction experiment of Definition 10.15 and the generic Theorem 10.17. For every family of
state-restoration provers of the committed game there is an extractor with rewinding access
(`Game.Rewinder`) that reruns the prover a bounded number of times in expectation, and fails
with a bounded probability to return a relaxed opening of the first commitment whose table
has the application relation, or a solution for the key. For the provers that a machine
within a profile computes, the extractor returns a solution with a bounded probability
(`kernel_rare`). The two halves are one proposition, `opening_extraction_pair`: extraction
with no kernel term holds with no error for an extractor that holds a solution
(`opening_extraction_of_solutions`), and the kernel term is what rejects that extractor
(`kernel_of_solutions`).

It is an assumption and no step of a proof. `Claims.OpenSecurity` exports it.

What the extractor returns is a relaxed opening (`Committed.Relaxed`): the cited theorems
recover an opening in the relaxed relation of the commitment and not the state that an honest
committer holds, so the table is read from the relaxed opening (`Relaxed.table`).

* `Committed.Relaxed`, `Committed.Relaxed.exact`: **the relaxed openings of the first
  commitment**, and the relation with no slack.
* `Committed.first`, `Committed.Run`, `Committed.Accepted`, `Committed.RelaxedWitness`,
  `Committed.Fails`, `Committed.Solved`, `Committed.Unsound`: the events of the experiment.
* `Committed.prob_accepted_view_le`: the tree's experiment accepts at least as often.
* `Committed.Doomed`, `Committed.SegmentSound`, `Committed.SegmentSound.of_avoids`,
  `Game.StageCostLe`: the conditions of Theorem 10.45 with the tree's bad sets.
* `Committed.machineClass`, `Committed.machineClass_exists`: **the class of provers**, and
  that every family is in it at some profile.
* `opening_extraction`, `kernel_rare`, `opening_extraction_pair`, `opening_sound`,
  `opening_assumption`: **the propositions.**
* `opening_extraction_pair.sound`, `opening_sound.bad_claim`,
  `opening_assumption.no_bad_claim`: **what soundness consumes.**
* `opening_extraction_pair.mono`, `opening_extraction_pair_one`, `opening_assumption_one`,
  `opening_extraction_pair_of_all_but`: the pair at a larger error, at the error 1, and with a
  set of seeds left out.
* `opening_extraction_of_solutions`, `kernel_of_solutions`: **why the kernel term is part of
  the proposition.**
* `Committed.accepting`, `accepting_not_sound`, `accepting_not_pair`,
  `accepting_not_assumption`, `accepting_not_assumption_exists`: **the propositions are false
  for an opening argument that accepts everything.**
* `inventory_sis_hard`, `reduction_to_sis`, `opening_extraction_path`: statements that are not
  proved and that no theorem takes.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Game.Interaction

variable {T F α γ : Type} {Key V A Sol : Type}

namespace Committed

variable (S : Committed Key V A)

theorem real_eq (key : Key) : S.real key = S.protocol.real key () := rfl

/-- **The relaxed openings of the first commitment.** `Opens key com o` says that `o` opens
`com` under `key` in the relaxed relation, and `table o` is the table that `o` opens to. The
relation is the one that the extractor of the opening argument reaches (ePrint 2026/1983,
Theorem 10.46): it has the slack of the extraction, so an opening in it need not be the state
of an honest committer, and `commit key (table o) = com` is not asked. It is a parameter, and
a proposition below says something only for the relation that a statement names: with
`Opens` true of everything a witness is any table with the application relation. -/
structure Relaxed where
  Opening : Type
  Opens : Key → S.Com → Opening → Prop
  table : Opening → S.M

/-- The relation with no slack: an opening is a table with the commitment. -/
def Relaxed.exact : S.Relaxed where
  Opening := S.M
  Opens := fun key com m => S.commit key m = com
  table := id

/-- The first message on a path of the committed game. -/
def first (key : Key) (p : Pos (S.real key)) : Option (S.X × S.Com) :=
  (show Option (Σ m : S.X × S.Com, Pos ((S.rest m.1).real key ((), m.2))) from p).map Sigma.fst

/-- A run of a prover of the committed game: the answered restorations, the final path and
the output. -/
abbrev Run (key : Key) (α : Type) : Type :=
  List (Step (S.real key)) × Pos (S.real key) × α

/-- **The committed verifier accepts the run's final path**: every draw on the path was
answered at its position with the coins on the path (`follow`), and the opening argument
accepts at its end. -/
def Accepted (key : Key) (r : S.Run key α) : Prop :=
  ∃ v, follow (S.real key) r.1 r.2.1 = some (v, true)

variable {S}

/-- **A witness of the composed relation**: `o` is a relaxed opening of the commitment of the
run's first message, and its table has the application relation with the clear part. -/
def RelaxedWitness (R : S.Relaxed) (key : Key) (Rapp : S.X → S.M → Prop) (r : S.Run key α)
    (o : R.Opening) : Prop :=
  ∃ x com, S.first key r.2.1 = some (x, com) ∧ R.Opens key com o ∧ Rapp x (R.table o)

/-- The extractor's result: a relaxed opening, a solution, or nothing. -/
abbrev Relaxed.Out (R : S.Relaxed) (Sol : Type) : Type :=
  Option (R.Opening ⊕ Sol)

/-- **Extraction fails**: the verifier accepts and the extractor returns neither a witness
nor a solution for the key. -/
def Fails (R : S.Relaxed) (key : Key) (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop)
    (z : S.Run key α × R.Out Sol × ℕ) : Prop :=
  S.Accepted key z.1 ∧ (∀ o, z.2.1 = some (.inl o) → ¬ RelaxedWitness R key Rapp z.1 o) ∧
    ∀ s, z.2.1 = some (.inr s) → ¬ Solves key s

/-- The extractor returns a solution for the key. -/
def Solved (R : S.Relaxed) (key : Key) (Solves : Key → Sol → Prop)
    (z : S.Run key α × R.Out Sol × ℕ) : Prop :=
  ∃ s, z.2.1 = some (.inr s) ∧ Solves key s

/-- The verifier accepts a first message that no relaxed opening explains. No extractor is in
it. -/
def Unsound (R : S.Relaxed) (key : Key) (Rapp : S.X → S.M → Prop) (r : S.Run key α) : Prop :=
  S.Accepted key r ∧ ¬ ∃ o, RelaxedWitness R key Rapp r o

variable (S)

/-! ### Conditions (a) to (c) of Theorem 10.45, with the tree's bad sets -/

/-- From this node of the ideal game no path that avoids the bad sets is accepted: the bit
`D = 1` of ePrint 2026/1983, Definition 10.16. -/
def Doomed (n : Game (V × Option A)) : Prop :=
  n.Avoids fun y => ¬ CommitProtocol.IdealAccepts y

/-- Condition (b): the bit stays 1 on a draw outside the node's bad set. -/
theorem doomed_draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game (V × Option A)} (h : Doomed (.draw C bad next)) {c : C} (out : c ∉ bad) :
    Doomed (next c) :=
  h c out

/-- Condition (b) at a prover's move: the bit stays 1 whatever the prover sends. -/
theorem doomed_recv {N : Type} [Nonempty N] {next : N → Game (V × Option A)}
    (h : Doomed (.recv N next)) (m : N) : Doomed (next m) :=
  h m

/-- Condition (c): at the end the bit is 0 when the ideal check accepts. -/
theorem not_doomed_end {y : V × Option A} (accepts : CommitProtocol.IdealAccepts y) :
    ¬ Doomed (.pure y) :=
  fun h => h accepts

/-- **Condition (a)**: a first message and a table outside the application relation are
doomed. The tree proves it from an `Avoids` theorem of its ideal game
(`SegmentSound.of_avoids`). -/
def SegmentSound (Rapp : S.X → S.M → Prop) : Prop :=
  ∀ x m, ¬ Rapp x m → Doomed (S.idealAt x m)

theorem SegmentSound.of_avoids {Rapp : S.X → S.M → Prop}
    (avoids : ∀ x m, (S.idealAt x m).Avoids fun y => CommitProtocol.IdealAccepts y → Rapp x m) :
    S.SegmentSound Rapp :=
  fun x m bad => (avoids x m).mono fun _ imp accepts => bad (imp accepts)

end Committed

/-- The draws on every path have the densities `es`, stage by stage: the `ε_app,t` of
ePrint 2026/1983, Theorem 10.45. -/
def Game.StageCostLe : Game γ → List ℝ → Prop
  | Game.pure _, _ => True
  | Game.draw _ _ _, [] => False
  | Game.draw C bad next, e :: es =>
      (bad.card : ℝ) / Fintype.card C ≤ e ∧ ∀ c, StageCostLe (next c) es
  | Game.recv _ next, es => ∀ m, StageCostLe (next m) es

/-! ## The propositions -/

section Propositions

variable {Ω : Type} [Fintype Ω]

namespace Committed

variable (T F) in
/-- A family of state-restoration provers of the committed game: one for each seed and each
tape of `tape` bits. -/
abbrev Provers (S : Committed Key V A) (key : List UInt8 → Key) (α : Type) (tape : ℕ) : Type :=
  ∀ seed, (Fin tape → Bool) → Restorer T F (S.real (key seed)) α

/-- A family of extractors: one for each seed, each tape and each first run. -/
abbrev Extractors {S : Committed Key V A} (R : S.Relaxed) (key : List UInt8 → Key)
    (α Sol : Type) (tape : ℕ) : Type 1 :=
  ∀ seed, (Fin tape → Bool) → S.Run (key seed) α →
    Rewinder (S.real (key seed)) α (R.Out Sol)

variable {S : Committed Key V A} (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
  (Solves : Key → Sol → Prop)

/-- The expected number of reruns, over the seed, the tape, the oracle and the coins. -/
noncomputable def reruns {tape : ℕ} (prover : S.Provers T F key α tape)
    (E : Extractors R key α Sol tape) : ℝ :=
  seedMean tape fun z r => shareMean ans
    (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r)) fun y => (y.2.2 : ℝ)

/-- The probability that extraction fails, over the seed, the tape, the oracle and the
coins. -/
noncomputable def failure (Rapp : S.X → S.M → Prop) {tape : ℕ}
    (prover : S.Provers T F key α tape) (E : Extractors R key α Sol tape) : ℝ :=
  seedMean tape fun z r => share ans
    (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
    fun _ _ y => Fails R (key (List.ofFn z)) Solves Rapp y

/-- The probability that the extractor returns a solution for the seed's key. -/
noncomputable def kernel {tape : ℕ} (prover : S.Provers T F key α tape)
    (E : Extractors R key α Sol tape) : ℝ :=
  seedMean tape fun z r => share ans
    (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
    fun _ _ y => Solved R (key (List.ofFn z)) Solves y

/-- **The class of provers**: the families that one machine within the profile `attack`
computes from the seed and the tape (`Restorer.Computes`), at the codes `wire` of the
committed game.

The class is this definition and no free predicate. The codes are still a parameter: `wire`
is a pair of `Encoding`s of the lists of events and of the moves of the committed game, and
the tree has no `Encoding` of the positions of a `Game` that is a definition, for this game
or any other (`two_slot_direct_close_poseidon_terms_seeded` takes its codes the same way).
Until the codes of a protocol's messages are defined, a statement over this class names its
`wire`, and a decoder chosen with the seed can read one string as a move that no machine
within the profile finds. -/
def machineClass (S : Committed Key V A) (key : List UInt8 → Key) (attack : MachineProfile)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) (tape : ℕ)
    (prover : S.Provers T F key α tape) : Prop :=
  Restorer.Computes (g := fun seed => S.real (key seed)) attack tape wire prover

/-- **Every family of provers is in the class at some profile**, at every codes. -/
theorem machineClass_exists [Fintype F] (S : Committed Key V A) (key : List UInt8 → Key)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) (tape : ℕ)
    (prover : S.Provers T F key α tape) :
    ∃ attack : MachineProfile, S.machineClass key attack wire tape prover :=
  Restorer.exists_computes tape wire prover

end Committed

open Committed

variable {S : Committed Key V A} (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
  (Solves : Key → Sol → Prop)

/-- **Extraction with no kernel term.** For every family of state-restoration provers of the
committed game with at most `n` restorations, with no bound on its machine, there is a family
of extractors with rewinding access such that, in the mean over the seed, the tape, the
oracle and the coins,

* the extractor reruns the prover at most `runs n` times in expectation, and
* with probability at most `err n` the verifier accepts while the extractor returns neither
  a relaxed opening of the first commitment whose table has `Rapp`, nor a solution for the
  seed's key.

It does not bound the probability that the extractor returns a solution, and it holds with no
error when every key has a solution (`opening_extraction_of_solutions`). It is half of
`opening_extraction_pair` and is not the assumption. -/
def opening_extraction (Rapp : S.X → S.M → Prop) (runs err : ℕ → ℝ) : Prop :=
  ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
    ∃ E : Extractors R key α Sol tape,
      reruns R ans key prover E ≤ runs n ∧ failure R ans key Solves Rapp prover E ≤ err n

/-- **The extractor of a family returns a solution with probability at most `δ`**: the
Module-SIS term of the bound of ePrint 2026/1983, Theorem 10.45. -/
def kernel_rare {tape : ℕ} (prover : S.Provers T F key α tape)
    (E : Extractors R key α Sol tape) (δ : ℝ) : Prop :=
  kernel R ans key Solves prover E ≤ δ

/-- **Extraction paired with the kernel term.** For every family of state-restoration provers
of the committed game with at most `n` restorations there is one family of extractors with
rewinding access that

* reruns the prover at most `runs n` times in expectation,
* fails with probability at most `err n` (`Committed.Fails`), and
* if the family of provers is in the class `machineClass key attack wire`, returns a
  solution for the seed's key with probability at most `δ n`.

The first two hold for every family, with no bound on its machine, as in the cited theorem.
The third is for the class, since the cited bound has there the advantage of a Module-SIS
algorithm that runs the prover. One extractor has all three, so an extractor that holds a
solution does not satisfy the proposition for a prover of the class (`kernel_of_solutions`). -/
def opening_extraction_pair (Rapp : S.X → S.M → Prop) (runs err : ℕ → ℝ)
    (attack : MachineProfile) (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α)
    (δ : ℕ → ℝ) : Prop :=
  ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
    ∃ E : Extractors R key α Sol tape,
      reruns R ans key prover E ≤ runs n ∧
      failure R ans key Solves Rapp prover E ≤ err n ∧
      (S.machineClass key attack wire tape prover →
        kernel_rare R ans key Solves prover E (δ n))

/-- **Soundness of the committed protocol**: what the pair gives, with no extractor in it.
A family of the class with at most `n` restorations has an accepted final path whose first
message no relaxed opening explains (`Committed.Unsound`) with mean probability at most
`ε n`. The experiment is `Restorer.replay` on the empty table. -/
def opening_sound (Rapp : S.X → S.M → Prop) (attack : MachineProfile)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) (ε : ℕ → ℝ) : Prop :=
  ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
    S.machineClass key attack wire tape prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => Unsound R (key (List.ofFn z)) Rapp y) ≤ ε n

variable (S) in
/-- **The one assumption on the opening argument.** It is ePrint 2026/1983 (revision of
2026-11-23), Theorem 10.45 and Theorem 10.46, for the tree's protocol, with the Module-SIS
term of the bound at `δ` for the provers of the class. It is assumed and not proved.

Fixed before the provers: a protocol `S` whose first message holds the committed table, the
relaxed openings `R` of its commitment, the oracle `ans`, a key `key seed` for each 32-byte
seed, the predicate `Solves` of a solution for a key, the opening argument's parameters
`tree` (the size of its tree of transcripts), `εopen` (its interactive error) and `δsetup`
(the loss of its setup), the class of provers by `attack` and `wire`, and `δ`.

The proposition: for every application relation `Rapp` and every list `es` of stage
densities, none negative, if the protocol is in the published shape (`Committed.InShape`), a first message
and a table outside `Rapp` are doomed in the ideal game (`Committed.SegmentSound`), and the
draws of the ideal game have the densities `es` (`Game.StageCostLe`), then
`opening_extraction_pair` holds at `2 (n + 2) tree` expected reruns, at the error
`(n + 1) (εopen + ∑ es) + δsetup`, and at the kernel term `δ n`.

Scope, one check a sentence. The opening argument is the field `argue` of the protocol's
`close`, a parameter: the proposition is false for an argument that accepts everything
(`accepting_not_assumption`), and says something only for the argument, the numbers and the
relaxed openings that a statement names. It gives soundness at the sum of the error and the
kernel term (`opening_assumption.no_bad_claim`). The pair holds at the error 1
(`opening_extraction_pair_one`, `opening_assumption_one`), so the content is in the numbers.
The densities are asked to be nonnegative because `Game.StageCostLe` asks nothing of an entry
of `es` past the last draw of a path: a negative entry there would make the error negative
and the proposition false for every protocol. The extractor is a tree
and nothing bounds its machine, so `δ` is assumed here and is not derived from Module-SIS:
`reduction_to_sis` is that statement and is not proved. `Solves` is free, and a statement
names it with its norm bound (`Ajtai.Solves`). The class has the codes `wire` as a parameter
(`Committed.machineClass`). The bounds are means over the seed and say nothing of one seed.
The experiment is by position, as the table of the cited definition: a position restored
twice has one answer (`Restorer.replay`), and the verifier accepts a final path whose draws
were answered at their positions (`follow`). The tree's experiment `Restorer.erase` with
`walk` accepts at least as often (`Committed.prob_accepted_view_le`). -/
def opening_assumption (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (tree : ℕ) (εopen δsetup : ℝ) (attack : MachineProfile)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) (δ : ℕ → ℝ) : Prop :=
  ∀ (Rapp : S.X → S.M → Prop) (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → S.InShape →
    S.SegmentSound Rapp → (∀ x m, (S.idealAt x m).StageCostLe es) →
    opening_extraction_pair R ans key Solves Rapp (fun n => 2 * (n + 2) * tree)
      (fun n => (n + 1) * (εopen + es.sum) + δsetup) attack wire δ

/-- **Module-SIS for the keys of the seeds, as a statement about machines. Not proved, and
no theorem takes it.** No machine within the profile `solve`, on the seed's bits and its own
tape, prints the code of a solution for the seed's key with probability above `δ`. `code` is
one code of the solutions for every seed. It has to be a definition and not a choice made
with the key: a decoder may read a seed's bits as that seed's solution. -/
def inventory_sis_hard (code : Encoding Sol) (solve : MachineProfile) (δ : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool),
    solve.Admits bits run →
    (𝔼 z : Fin 32 → UInt8, 𝔼 r : Fin (bits (seedBits (List.ofFn z)).length) → Bool,
      (open Classical in if ∃ s, code.decode (run (seedBits (List.ofFn z)) r) = some s ∧
        Solves (key (List.ofFn z)) s then (1 : ℝ) else 0)) ≤ δ

variable (S) in
/-- **The kernel term from Module-SIS. Not proved, and no theorem takes it.** Under
`inventory_sis_hard` at `δ` for the machines of `solve`, the assumption holds with the kernel
term `δ + slack n`.

It is stated with the extractor inside `opening_assumption` and not for every extractor. The
statement "every extractor that reruns a prover of the class at most `runs n` times in
expectation returns a solution with probability at most `δ + slack n`" is false when every
key has a solution: a `Rewinder` is a tree, one for each seed, and the tree that returns the
seed's solution reruns nothing (`kernel_of_solutions`). The tree has no class of extractors
that a machine computes, so the reduction for the extractor of the cited theorem cannot be
separated from that theorem yet. -/
def reduction_to_sis (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (code : Encoding Sol) (attack solve : MachineProfile)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) (tree : ℕ) (εopen δsetup : ℝ)
    (slack : ℕ → ℝ) (δ : ℝ) : Prop :=
  inventory_sis_hard key Solves code solve δ →
    opening_assumption S R ans key Solves tree εopen δsetup attack wire fun n => δ + slack n

end Propositions

/-! ## What the pair gives -/

section Consequences

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A} {R : S.Relaxed} {ans : Ω → T → F}
  {key : List UInt8 → Key} {Solves : Key → Sol → Prop}

open Committed

/-- **No extractor is needed to say what was bounded.** In the extraction experiment of any
prover and any extractor, the verifier accepts a first message that no relaxed opening
explains with probability at most that of `Fails` plus that of `Solved`. The left side is an
event of the prover's own run. -/
theorem Committed.share_unsound_le (R : S.Relaxed) (ans : Ω → T → F)
    (Solves : Key → Sol → Prop) (k : Key) (Rapp : S.X → S.M → Prop)
    (X : Restorer T F (S.real k) α)
    (E : S.Run k α → Rewinder (S.real k) α (R.Out Sol)) :
    share ans (X.replay [] []) (fun _ _ y => Unsound R k Rapp y) ≤
      share ans (experiment X E) (fun _ _ y => Fails R k Solves Rapp y) +
        share ans (experiment X E) (fun _ _ y => Solved R k Solves y) := by
  classical
  have moved : share ans (X.replay [] []) (fun _ _ y => Unsound R k Rapp y) =
      share ans (experiment X E) (fun _ _ z => Unsound R k Rapp z.1) :=
    share_congr ans fun ω =>
      (prob_seq_fst (ans ω) (Unsound R k Rapp) (fun r => (E r).against X) _).symm
  rw [moved]
  refine (share_mono ans _ fun _ _ z unsound => ?_).trans (share_or_le ans _ _ _)
  by_cases solved : Solved R k Solves z
  · exact Or.inr solved
  · exact Or.inl ⟨unsound.1, fun o _ wit => unsound.2 ⟨o, wit⟩,
      fun s out solves => solved ⟨s, out, solves⟩⟩

theorem opening_extraction_pair.extraction {Rapp : S.X → S.M → Prop} {runs err δ : ℕ → ℝ}
    {attack : MachineProfile} {wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α}
    (pair : opening_extraction_pair R ans key Solves Rapp runs err attack wire δ) :
    opening_extraction (α := α) R ans key Solves Rapp runs err :=
  fun tape n prover atMost => by
    obtain ⟨E, runs', fails, -⟩ := pair tape n prover atMost
    exact ⟨E, runs', fails⟩

/-- **The pair gives soundness**, at the sum of the error and the kernel term. -/
theorem opening_extraction_pair.sound {Rapp : S.X → S.M → Prop} {runs err δ : ℕ → ℝ}
    {attack : MachineProfile} {wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α}
    (pair : opening_extraction_pair R ans key Solves Rapp runs err attack wire δ) :
    opening_sound R ans key Rapp attack wire fun n => err n + δ n :=
  fun tape n prover inClass atMost => by
    obtain ⟨E, -, fails, solved⟩ := pair tape n prover atMost
    have each := seedMean_mono (tape := tape) fun z r =>
      share_unsound_le R ans Solves (key (List.ofFn z)) Rapp (prover (List.ofFn z) r)
        (E (List.ofFn z) r)
    rw [seedMean_add] at each
    exact each.trans (add_le_add fails (solved inClass))

/-- **The pair passes to larger numbers.** -/
theorem opening_extraction_pair.mono {Rapp : S.X → S.M → Prop} {runs err δ runs' err' δ' : ℕ → ℝ}
    {attack : MachineProfile} {wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α}
    (pair : opening_extraction_pair R ans key Solves Rapp runs err attack wire δ)
    (hruns : ∀ n, runs n ≤ runs' n) (herr : ∀ n, err n ≤ err' n) (hδ : ∀ n, δ n ≤ δ' n) :
    opening_extraction_pair R ans key Solves Rapp runs' err' attack wire δ' :=
  fun tape n prover atMost => by
    obtain ⟨E, runs₀, fails, solved⟩ := pair tape n prover atMost
    exact ⟨E, runs₀.trans (hruns n), fails.trans (herr n),
      fun inClass => (solved inClass).trans (hδ n)⟩

/-- **The bound for a claim that the application rejects.** Under soundness at `Rapp`, where
`Rapp` holds of no bad first message, a family of the class has an accepted final path with a
bad first message with mean probability at most `ε n`. -/
theorem opening_sound.bad_claim {Rapp : S.X → S.M → Prop} {ε : ℕ → ℝ}
    {attack : MachineProfile} {wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α}
    (sound : opening_sound R ans key Rapp attack wire ε) (Bad : S.X → Prop)
    (good : ∀ x m, Rapp x m → ¬ Bad x) {tape n : ℕ} (prover : S.Provers T F key α tape)
    (inClass : S.machineClass key attack wire tape prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => S.Accepted (key (List.ofFn z)) y ∧
        ∃ x com, S.first (key (List.ofFn z)) y.2.1 = some (x, com) ∧ Bad x) ≤ ε n :=
  (seedMean_mono fun z r => share_mono ans _ fun _ _ y ⟨accepted, x, com, first, bad⟩ =>
    ⟨accepted, fun ⟨o, x', com', first', _, rapp⟩ => by
      rw [first] at first'
      obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj first')
      exact good _ _ rapp bad⟩).trans (sound tape n prover inClass atMost)

/-- **The composition that soundness consumes.** Let the protocol be in the published shape,
let every ideal game with a fixed first table avoid "accepted with a bad first message" (an
`Avoids` theorem of the tree), and let its draws have the stage densities `es`, none negative. Under the
assumption, a family of the class with at most `n` restorations has an accepted final path
with a bad first message with mean probability at most
`(n + 1) (εopen + ∑ es) + δsetup + δ n`. -/
theorem opening_assumption.no_bad_claim {tree : ℕ} {εopen δsetup : ℝ} {δ : ℕ → ℝ}
    {attack : MachineProfile} {wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α}
    (holds : opening_assumption S R ans key Solves tree εopen δsetup attack wire δ)
    (shape : S.InShape) (Bad : S.X → Prop) {es : List ℝ} (nonneg : ∀ e ∈ es, 0 ≤ e)
    (avoids : ∀ x m, (S.idealAt x m).Avoids fun y => CommitProtocol.IdealAccepts y → ¬ Bad x)
    (cost : ∀ x m, (S.idealAt x m).StageCostLe es) {tape n : ℕ}
    (prover : S.Provers T F key α tape)
    (inClass : S.machineClass key attack wire tape prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => S.Accepted (key (List.ofFn z)) y ∧
        ∃ x com, S.first (key (List.ofFn z)) y.2.1 = some (x, com) ∧ Bad x) ≤
      (n + 1) * (εopen + es.sum) + δsetup + δ n :=
  (holds (fun x _ => ¬ Bad x) es nonneg shape (SegmentSound.of_avoids S avoids)
    cost).sound.bad_claim
    Bad (fun _ _ good => good) prover inClass atMost

/-- **The event in the tree's experiment.** The probability that the run on the empty table
is accepted with a view in `BadView` is at most that of `Restorer.erase` with `walk`, for the
prover that skips its repeated restorations. -/
theorem Committed.prob_accepted_view_le (O : T → F) (k : Key) (X : Restorer T F (S.real k) α)
    (BadView : V → Prop) :
    Interaction.prob O (X.replay [] [])
        (fun _ r => ∃ v, follow (S.real k) r.1 r.2.1 = some (v, true) ∧ BadView v) ≤
      Interaction.prob O ((X.memo []).erase [])
        fun _ y => ∃ v, y.2 = some (v, true) ∧ BadView v :=
  (prob_mono O _ fun _ _ ⟨v, followed, bad⟩ =>
    (⟨v, follow_walk _ _ _ _ followed, bad⟩ :
      ∃ v, walk (logOf (S.real k) _) (S.real k) _ = some (v, true) ∧ BadView v)).trans_eq
    (Restorer.prob_replay O (fun _ o => ∃ v, o = some (v, true) ∧ BadView v) X)

end Consequences

/-! ## Extractors that return at once -/

section Constant

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A} {W : Type} {g : Game γ}

open Committed

/-- The extractor that returns `w` at once ends with `w` and no rerun. -/
theorem all_experiment_out (X : Restorer T F g α) (w : W) :
    All (experiment X fun _ => Rewinder.out w) fun y => y.2 = (w, 0) :=
  All.seq _ _ (All.of_forall (fun _ => rfl) _)

theorem shareMean_experiment_out (ans : Ω → T → F) (X : Restorer T F g α) (w : W) :
    shareMean ans (experiment X fun _ => Rewinder.out w) (fun y => (y.2.2 : ℝ)) = 0 :=
  shareMean_eq_zero ans _ fun ω =>
    mean_of_all (ans ω) _ ((all_experiment_out X w).mono fun y h => by rw [h]; exact Nat.cast_zero)

variable (R : S.Relaxed) (ans : Ω → T → F) (Solves : Key → Sol → Prop) (k : Key)

theorem Committed.share_solved_out (X : Restorer T F (S.real k) α) {w : R.Out Sol}
    (none : ∀ s, w = some (.inr s) → ¬ Solves k s) :
    share ans (experiment X fun _ => Rewinder.out w) (fun _ _ y => Solved R k Solves y) = 0 :=
  share_eq_zero ans _ fun ω =>
    prob_zero_of_all (ans ω) _ ((all_experiment_out X w).mono fun _ h ⟨s, out, solves⟩ =>
      none s (((congrArg Prod.fst h).symm.trans out)) solves)

theorem Committed.share_solved_solution [Nonempty Ω] (X : Restorer T F (S.real k) α) {s : Sol}
    (solves : Solves k s) :
    share ans (experiment X fun _ => Rewinder.out (some (.inr s) : R.Out Sol))
      (fun _ _ y => Solved R k Solves y) = 1 :=
  share_const ans _ fun ω =>
    prob_one_of_all (ans ω) _ ((all_experiment_out X _).mono fun _ h =>
      ⟨s, congrArg Prod.fst h, solves⟩)

theorem Committed.share_fails_solution (Rapp : S.X → S.M → Prop)
    (X : Restorer T F (S.real k) α) {s : Sol} (solves : Solves k s) :
    share ans (experiment X fun _ => Rewinder.out (some (.inr s) : R.Out Sol))
      (fun _ _ y => Fails R k Solves Rapp y) = 0 :=
  share_eq_zero ans _ fun ω =>
    prob_zero_of_all (ans ω) _ ((all_experiment_out X _).mono fun _ h fails =>
      fails.2.2 s (congrArg Prod.fst h) solves)

end Constant

/-! ## The pair at the error 1, and with a set of seeds left out -/

section Trivial

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A}

open Committed

theorem seedMean_eq {tape : ℕ} {f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ} {c : ℝ}
    (each : ∀ z r, f z r = c) : seedMean tape f = c :=
  (congrArg (seedMean tape) (funext fun z => funext fun r => each z r)).trans
    (seedMean_const tape c)

/-- **The pair holds at the error 1**, with no rerun and no solution, for every protocol,
every relation and every class: the extractor returns nothing. -/
theorem opening_extraction_pair_one (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop) (attack : MachineProfile)
    (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α) :
    opening_extraction_pair R ans key Solves Rapp (fun _ => 0) (fun _ => 1) attack wire
      fun _ => 0 :=
  fun tape _ prover _ => ⟨fun _ _ _ => .out none,
    (seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le,
    (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le,
    fun _ => (seedMean_eq fun _ _ => share_solved_out R ans Solves _ _
      fun _ eq => absurd eq (by simp)).le⟩

/-- **The assumption holds when the setup's loss is 1**, at every nonnegative `εopen` and
kernel term: it is `opening_extraction_pair_one`. -/
theorem opening_assumption_one (S : Committed Key V A) (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (tree : ℕ) {εopen δsetup : ℝ}
    (attack : MachineProfile) (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α)
    {δ : ℕ → ℝ} (hε : 0 ≤ εopen) (hsetup : 1 ≤ δsetup) (hδ : ∀ n, 0 ≤ δ n) :
    opening_assumption S R ans key Solves tree εopen δsetup attack wire δ :=
  fun Rapp es nonneg _ _ _ =>
    (opening_extraction_pair_one R ans key Solves Rapp attack wire).mono
      (fun n => by positivity)
      (fun n => le_add_of_nonneg_of_le
        (mul_nonneg (by positivity) (add_nonneg hε (List.sum_nonneg nonneg))) hsetup)
      hδ

open Classical in
/-- **A prover that wins on few seeds does not refute the pair.** Let every family have
extractors that meet the three bounds at every seed outside `bad` and every tape. Then the
pair holds with the share of `bad` among the `2^256` seeds added to the error, whatever the
provers hold for the seeds of `bad`. -/
theorem opening_extraction_pair_of_all_but (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop)
    (attack : MachineProfile) (wire : ∀ seed, Restorer.Wire T F (S.real (key seed)) α)
    (bad : Finset (Fin 32 → UInt8)) {runs err δ : ℕ → ℝ} (hruns : ∀ n, 0 ≤ runs n)
    (herr : ∀ n, 0 ≤ err n) (hδ : ∀ n, 0 ≤ δ n)
    (off : ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      ∃ E : Extractors R key α Sol tape, ∀ z, z ∉ bad → ∀ r,
        shareMean ans (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
          (fun y => (y.2.2 : ℝ)) ≤ runs n ∧
        share ans (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
          (fun _ _ y => Fails R (key (List.ofFn z)) Solves Rapp y) ≤ err n ∧
        (S.machineClass key attack wire tape prover →
          share ans (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
            (fun _ _ y => Solved R (key (List.ofFn z)) Solves y) ≤ δ n)) :
    opening_extraction_pair R ans key Solves Rapp runs
      (fun n => err n + 1 * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8))) attack wire δ := by
  intro tape n prover atMost
  obtain ⟨E, good⟩ := off tape n prover atMost
  let E' : Extractors R key α Sol tape := fun seed r =>
    if ∃ z ∈ bad, List.ofFn z = seed then fun _ => .out none else E seed r
  have on : ∀ z, z ∈ bad → ∀ r, E' (List.ofFn z) r = fun _ => .out none := fun z mem r =>
    ite_eq_left ⟨z, mem, rfl⟩
  have out : ∀ z, z ∉ bad → ∀ r, E' (List.ofFn z) r = E (List.ofFn z) r := fun z mem r =>
    ite_eq_right fun ⟨z', mem', eq⟩ => mem (List.ofFn_injective eq ▸ mem')
  refine ⟨E', ?_, ?_, fun inClass => ?_⟩
  · refine (seedMean_mono fun z r => ?_).trans (seedMean_const tape (runs n)).le
    by_cases mem : z ∈ bad
    · rw [on z mem r, shareMean_experiment_out]
      exact hruns n
    · rw [out z mem r]
      exact (good z mem r).1
  · refine seedMean_le_of_all_but bad (herr n) (fun z mem r => ?_) fun _ _ => share_le_one _ _ _
    rw [out z mem r]
    exact (good z mem r).2.1
  · refine (seedMean_mono fun z r => ?_).trans (seedMean_const tape (δ n)).le
    by_cases mem : z ∈ bad
    · rw [on z mem r, share_solved_out R ans Solves _ _ fun _ eq => absurd eq (by simp)]
      exact hδ n
    · rw [out z mem r]
      exact (good z mem r).2.2 inClass

end Trivial

/-! ## Extraction alone is satisfied by a solver, and the pair is not -/

section Solver

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A}

open Committed

/-- The family of extractors that return the seed's solution at once. -/
def Committed.solver (R : S.Relaxed) (key : List UInt8 → Key) (α : Type)
    (sol : List UInt8 → Sol) (tape : ℕ) : Extractors R key α Sol tape :=
  fun seed _ _ => .out (some (.inr (sol seed)))

/-- **Extraction with no kernel term says nothing when every key has a solution**: the
extractor that returns the solution never fails and never reruns. This is why the assumption
is `opening_extraction_pair`. -/
theorem opening_extraction_of_solutions (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (sol : List UInt8 → Sol)
    (solves : ∀ seed, Solves (key seed) (sol seed)) (Rapp : S.X → S.M → Prop) :
    opening_extraction (α := α) R ans key Solves Rapp (fun _ => 0) fun _ => 0 :=
  fun tape _ _ _ => ⟨solver R key α sol tape,
    (seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le,
    (seedMean_eq fun _ _ => share_fails_solution R ans Solves _ Rapp _ (solves _)).le⟩

/-- **That extractor is not rare**: it returns a solution with probability 1, so it does not
give the pair for a family of the class at any kernel term below 1. -/
theorem kernel_of_solutions [Nonempty Ω] (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (sol : List UInt8 → Sol)
    (solves : ∀ seed, Solves (key seed) (sol seed)) {tape : ℕ}
    (prover : S.Provers T F key α tape) {δ : ℝ} (small : δ < 1) :
    ¬ kernel_rare R ans key Solves prover (solver R key α sol tape) δ := by
  intro rare
  have one : kernel R ans key Solves prover (solver R key α sol tape) = 1 :=
    seedMean_eq fun _ _ => share_solved_solution R ans Solves _ _ (solves _)
  have := one.ge.trans rare
  linarith

end Solver

/-! ## An opening argument that accepts everything -/

section Accepting

variable {Ω : Type} [Fintype Ω]

open Committed

/-- The protocol with one message whose ideal check rejects and whose opening argument
accepts. It is in the published shape and has condition (a) for the empty relation. -/
def Committed.accepting (Key : Type) : Committed Key Unit Empty where
  M := Unit
  X := Unit
  Com := Unit
  clear := id
  commit := fun _ _ => ()
  rest := fun _ => .close () (fun _ => .pure none) fun _ _ => .pure true

theorem Committed.accepting_inShape : (accepting Key).InShape :=
  fun _ _ => ⟨none, rfl⟩

theorem Committed.accepting_segmentSound : (accepting Key).SegmentSound fun _ _ => False :=
  fun _ _ _ accepts => Bool.false_ne_true accepts

/-- The path of the one message. -/
def Committed.acceptingPath (k : Key) : Pos ((accepting Key).real k) :=
  (some ⟨((), ()), ()⟩ : Option (Σ _ : Unit × Unit, Unit))

/-- The family of provers that name the one path with the output `a`. -/
def Committed.acceptingProver (T F : Type) (key : List UInt8 → Key) (a : α) :
    (accepting Key).Provers T F key α 0 :=
  fun seed _ => .name (acceptingPath (key seed)) a

/-- **Soundness is false for an opening argument that accepts everything**, at every error
below 1 at no restoration, for every relaxed openings and every class with the family that
names the one path. Whether the key has solutions plays no part. -/
theorem accepting_not_sound [Nonempty Ω] (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (a : α) {attack : MachineProfile}
    {wire : ∀ seed, Restorer.Wire T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack wire 0 (acceptingProver T F key a))
    {ε : ℕ → ℝ} (small : ε 0 < 1) :
    ¬ opening_sound R ans key (fun _ _ => False) attack wire ε := by
  intro sound
  have le := sound 0 0 _ inClass fun _ _ => .name _ _ _
  have one : ∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool),
      share ans ((acceptingProver T F key a (List.ofFn z) r).replay [] [])
        (fun _ _ y => Unsound R (key (List.ofFn z)) (fun _ _ => False) y) = 1 :=
    fun z r => share_done ans _ fun _ => ⟨⟨(), rfl⟩, fun ⟨_, _, _, _, _, no⟩ => no⟩
  have := (seedMean_eq one).ge.trans le
  linarith

/-- **The pair is false for an opening argument that accepts everything**, whatever the
predicate of a solution is, the one that everything satisfies included: an extractor that
returns a solution is charged to `δ`. -/
theorem accepting_not_pair [Nonempty Ω] (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (a : α) {attack : MachineProfile}
    {wire : ∀ seed, Restorer.Wire T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack wire 0 (acceptingProver T F key a))
    {runs err δ : ℕ → ℝ} (small : err 0 + δ 0 < 1) :
    ¬ opening_extraction_pair R ans key Solves (fun _ _ => False) runs err attack wire δ :=
  fun pair => accepting_not_sound R ans key a inClass small pair.sound

/-- **The assumption is false for an opening argument that accepts everything** when
`εopen + δsetup + δ 0 < 1`, at every class with the family that names the one path. -/
theorem accepting_not_assumption [Nonempty Ω] (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (a : α) {tree : ℕ}
    {εopen δsetup : ℝ} {δ : ℕ → ℝ} {attack : MachineProfile}
    {wire : ∀ seed, Restorer.Wire T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack wire 0 (acceptingProver T F key a))
    (small : εopen + δsetup + δ 0 < 1) :
    ¬ opening_assumption (accepting Key) R ans key Solves tree εopen δsetup attack wire δ :=
  fun holds => accepting_not_pair R ans key Solves a inClass
    (by simp only [Nat.cast_zero, zero_add, one_mul, List.sum_nil, add_zero]; exact small)
    (holds (fun _ _ => False) [] (fun _ mem => absurd mem List.not_mem_nil) accepting_inShape
      accepting_segmentSound fun _ _ => trivial)

/-- **At every codes some class refutes it**: the family that names the one path is in the
class at some profile, and the assumption is false there. -/
theorem accepting_not_assumption_exists [Nonempty Ω] [Fintype F] [Nonempty α]
    (R : (accepting Key).Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop)
    (wire : ∀ seed, Restorer.Wire T F ((accepting Key).real (key seed)) α) {tree : ℕ}
    {εopen δsetup : ℝ} {δ : ℕ → ℝ} (small : εopen + δsetup + δ 0 < 1) :
    ∃ attack : MachineProfile,
      ¬ opening_assumption (accepting Key) R ans key Solves tree εopen δsetup attack wire δ := by
  obtain ⟨attack, inClass⟩ := machineClass_exists (accepting Key) key wire 0
    (acceptingProver T F key (Classical.arbitrary α))
  exact ⟨attack, accepting_not_assumption R ans key Solves _ inClass small⟩

end Accepting

/-! ## The form with a target that reads the accepted path

The tree's theorems about the ideal game of the final proof have a target that reads the
accepted transcript and the tables. For such a target the extractor's table has to explain
the accepted path. That is not the statement of ePrint 2026/1983, Theorem 10.45, which
concludes a relation on the first message. -/

section Path

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A}

open Committed

/-- Some path of the game ends in `y`. -/
def Game.Reaches : Game γ → γ → Prop
  | Game.pure a, y => a = y
  | Game.draw _ _ next, y => ∃ c, Reaches (next c) y
  | Game.recv _ next, y => ∃ m, Reaches (next m) y

/-- **A relaxed opening that explains the accepted path**: it opens the first commitment,
the ideal game with its table has an accepted end with the committed verifier's view, and
the target `Q` holds there. -/
def Committed.PathWitness (R : S.Relaxed) (key : Key) (Q : S.X → S.M → V → A → Prop)
    (r : S.Run key α) (o : R.Opening) : Prop :=
  ∃ x com v a, S.first key r.2.1 = some (x, com) ∧ R.Opens key com o ∧
    follow (S.real key) r.1 r.2.1 = some (v, true) ∧
    (S.idealAt x (R.table o)).Reaches (v, some a) ∧ Q x (R.table o) v a

def Committed.FailsPath (R : S.Relaxed) (key : Key) (Solves : Key → Sol → Prop)
    (Q : S.X → S.M → V → A → Prop) (z : S.Run key α × R.Out Sol × ℕ) : Prop :=
  S.Accepted key z.1 ∧ (∀ o, z.2.1 = some (.inl o) → ¬ PathWitness R key Q z.1 o) ∧
    ∀ s, z.2.1 = some (.inr s) → ¬ Solves key s

variable (S) in
/-- **Extraction of a relaxed opening that explains the accepted path. Not proved, not in
the cited paper, and no theorem takes it.** For a protocol in the published shape whose
ideal game with every fixed first table avoids `Q`, at the reruns and the error of
`opening_assumption`. Its test reads the accepted transcript, so it needs a variant of
ePrint 2026/1983, Theorem 10.17, that nobody has written or checked. It has no kernel term,
so like `opening_extraction` it holds with no error when every key has a solution, and a
statement that takes it has to pair it with `kernel_rare`. -/
def opening_extraction_path (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (α : Type) (tree : ℕ) (εopen δsetup : ℝ) : Prop :=
  ∀ (Q : S.X → S.M → V → A → Prop) (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → S.InShape →
    (∀ x m, (S.idealAt x m).Avoids fun y => ∀ a, y.2 = some a → Q x m y.1 a) →
    (∀ x m, (S.idealAt x m).StageCostLe es) →
    ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      ∃ E : Extractors R key α Sol tape,
        reruns R ans key prover E ≤ 2 * (n + 2) * tree ∧
        seedMean tape (fun z r => share ans
            (experiment (prover (List.ofFn z) r) (E (List.ofFn z) r))
            fun _ _ y => FailsPath R (key (List.ofFn z)) Solves Q y) ≤
          (n + 1) * (εopen + es.sum) + δsetup

end Path

end ProtogaLattice.Compression
