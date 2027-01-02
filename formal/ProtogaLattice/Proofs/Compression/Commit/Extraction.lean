import ProtogaLattice.Spec.Compression.Commit.Protocol
import ProtogaLattice.Proofs.Compression.Commit.Rewind

/-!
# The assumption on the opening argument: one named rewinding strategy, with the kernel term

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

`opening_assumption` is the one open proposition on the opening argument. It has the shape of
ePrint 2026/1983 (revision of 2026-11-23), Theorem 10.45, with the extraction experiment of
Definition 10.15 and the generic Theorem 10.17. It is about one rewinding strategy `E`
(`Committed.Extractor`) that the statement names before any prover. Against every family of
state-restoration provers of the committed game, `E` reruns the prover a bounded number of
times in expectation, and fails with a bounded probability to return a relaxed opening of the
first commitment whose table has the application relation, or a solution for the key. Against
a family that one machine within a profile prints, `E` returns a solution with a
probability bounded at that profile.

It is an assumption and no step of a proof. No theorem takes it, `Claims.OpenSecurity` does
not list it, and it says nothing of the direct close's protocol
(`DirectCloseCoin.committedFirst_assumption_vacuous`): it is not connected to the final proof.

**The strategy is a free object.** The extractor of the cited theorem is not a definition in
Lean. A statement names its own `E`, and the proposition is as strong as that `E` is
concrete. A `Rewinder` is a tree of Lean functions and nothing bounds what a node computes:
for the strategy that picks a witness by choice the proposition is soundness and no more
(`chooser_pair_iff_sound`, `opening_assumption_chooser_of_sound`), and then the rerun bound
and the tree size constrain nothing. No condition on `E` is stated that excludes it: a
condition that names a function of the collected runs is met by the choice taken as that
function, and the tree has no machine model of a strategy with codes that are definitions.

What `E` returns is a relaxed opening (`Committed.Relaxed`): the cited theorems recover an
opening in the relaxed relation of the commitment and not the state that an honest committer
holds, so the table is read from the relaxed opening (`Relaxed.table`).

* `Committed.Relaxed`, `Committed.Relaxed.exact`: **the relaxed openings of the first
  commitment**, and the relation with no slack.
* `Committed.first`, `Committed.Run`, `Committed.Accepted`, `Committed.RelaxedWitness`,
  `Committed.Fails`, `Committed.Solved`, `Committed.Unsound`: the events of the experiment.
* `Committed.prob_accepted_view_le`: the tree's experiment accepts at least as often.
* `Committed.Doomed`, `Committed.SegmentSound`, `Committed.SegmentSound.of_avoids`,
  `Game.Reaches`, `Committed.RowSound`, `Game.StageCostLe`: the conditions (a) to (c) of
  Theorem 10.45 with the tree's bad sets.
* `Committed.Extractor`, `Committed.reruns`, `Committed.failure`, `Committed.kernel`: **the
  rewinding strategy** and its three numbers against a family of provers.
* `Committed.machineClass`, `Committed.machineClass_exists`,
  `Committed.machineClass_exists_name`, `Committed.machineClass_exists_of_injective`,
  `Committed.machineClass_exists_of_countable`: **the class of provers**, at codes that are a
  parameter, and that a family is in it at some profile at codes that tell its nodes apart
  and read its moves.
* `Committed.machineClass_not_of_unread`, `Committed.not_injective_move_of_tables`,
  `Committed.machineClass_none_of_tables`: a family with a move that the decoder does not
  read is in the class at no profile, and where a first message holds a table every codes
  leaves such a family.
* `opening_extraction_pair`, `opening_sound`, `opening_assumption`: **the propositions.**
* `opening_extraction_pair.sound`, `opening_sound.bad_claim`,
  `opening_assumption.no_bad_claim`: **what soundness consumes.**
* `opening_extraction_pair.mono`, `Committed.silent`, `opening_extraction_pair_one`,
  `opening_assumption_one`, `opening_extraction_pair_of_all_but`: the pair at larger numbers,
  at the error 1 for the strategy that returns nothing, and with a set of seeds left out.
* `Committed.solver`, `Committed.reruns_solver`, `Committed.failure_solver`,
  `Committed.kernel_solver`, `solver_not_pair`, `solver_not_pair_of_small`: **why the kernel
  term is part of the proposition.** `solver_pair_of_unread`: at codes that read nothing the
  kernel term asks nothing.
* `Committed.chooser`, `chooser_pair_of_sound`, `chooser_pair_iff_sound`,
  `opening_assumption_chooser_of_sound`: **the strategy by choice makes the proposition
  soundness.**
* `Committed.accepting`, `Committed.accepting_rowSound_iff`, `accepting_not_sound`,
  `accepting_not_pair`, `accepting_not_assumption`, `accepting_not_assumption_of_small`: **the
  propositions are false for an opening argument that accepts everything**, for every
  strategy.
-/

namespace ProtogaLattice.Compression

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Game.Interaction

variable {T F α γ : Type} {Key V A Sol : Type}

/-- Some path of the game ends in `y`. -/
def Game.Reaches : Game γ → γ → Prop
  | Game.pure a, y => a = y
  | Game.draw _ _ next, y => ∃ c, Reaches (next c) y
  | Game.recv _ next, y => ∃ m, Reaches (next m) y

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

/-- The end of condition (c): the bit is 0 where the ideal check accepts. `RowSound` is the
condition. -/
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

/-- **Condition (c) of ePrint 2026/1983, Theorem 10.45**: at every end of the ideal game, if
the row holds of the first clear part, the verifier's view and the table, the ideal check
accepts. So the bit of Definition 10.16 is 0 there (`not_doomed_end`).

`Row x v m` stands for the paper's "`ξ_f` passes every verifier check that it determines and
`Row_ξf(σ)` holds": the checks that the public transcript settles are part of it. It is the
row that the opening argument `argue` is declared to prove of the committed table. Lean has
no verifier of `argue`, so nothing here checks that `argue` proves it, and a statement that
names a row no argument proves, the empty one included, claims more than the cited theorem.
The condition rules out a protocol whose ideal check asks for more than the named row
(`accepting_rowSound_iff`). -/
def RowSound (Row : S.X → V → S.M → Prop) : Prop :=
  ∀ x m y, (S.idealAt x m).Reaches y → Row x y.1 m → CommitProtocol.IdealAccepts y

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

/-- **A rewinding strategy for the protocol, named before the prover.** For a key and a first
run it is a `Rewinder`: it reads the key, the first run and the runs it asks for, as the
extractor of ePrint 2026/1983, Definition 10.15, reads the auxiliary input, the statement and
the reruns. It is one object for every family of provers, every seed and every tape, and it
reads none of them.

Nothing else is asked of it. It is any function of Lean, so it may return what no algorithm
finds (`chooser`), and a proposition about it says as much as the named strategy is a
definition that a reader can check. -/
abbrev Extractor {S : Committed Key V A} (R : S.Relaxed) (α Sol : Type) : Type 1 :=
  ∀ k : Key, S.Run k α → Rewinder (S.real k) α (R.Out Sol)

variable {S : Committed Key V A} (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
  (Solves : Key → Sol → Prop)

/-- The expected number of reruns, over the seed, the tape, the oracle and the coins. -/
noncomputable def reruns {tape : ℕ} (prover : S.Provers T F key α tape)
    (E : Extractor R α Sol) : ℝ :=
  seedMean tape fun z r => shareMean ans
    (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z)))) fun y => (y.2.2 : ℝ)

/-- The probability that extraction fails, over the seed, the tape, the oracle and the
coins. -/
noncomputable def failure (Rapp : S.X → S.M → Prop) {tape : ℕ}
    (prover : S.Provers T F key α tape) (E : Extractor R α Sol) : ℝ :=
  seedMean tape fun z r => share ans
    (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z))))
    fun _ _ y => Fails R (key (List.ofFn z)) Solves Rapp y

/-- The probability that the strategy returns a solution for the seed's key: the Module-SIS
term of the bound of ePrint 2026/1983, Theorem 10.45. -/
noncomputable def kernel {tape : ℕ} (prover : S.Provers T F key α tape)
    (E : Extractor R α Sol) : ℝ :=
  seedMean tape fun z r => share ans
    (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z))))
    fun _ _ y => Solved R (key (List.ofFn z)) Solves y

/-- **The class of provers**: the families that one machine within the profile `attack`
prints from the seed and the tape (`Restorer.Prints`), at the codes `codes` of the committed
game.

The class is this definition and no free predicate. The codes are still a parameter: `codes`
is a function from the lists of events to bits and a decoder from bits to the moves of the
committed game (`Restorer.Codes`), and nothing is asked of either. The class depends on them:

* A family with a move that the decoder does not read is in the class at no profile
  (`machineClass_not_of_unread`), so at a decoder that reads nothing the class is empty and a
  statement over it says nothing.
* A decoder chosen with the seed can read one string as a move that no machine within the
  profile finds.
* A family is in the class at some profile at codes that tell its nodes apart and read its
  moves (`machineClass_exists`). Where the views and the moves have injective codes, as they
  have when the positions of the committed game are countably many
  (`Restorer.exists_injective_codes`), those give codes at which every family is
  (`machineClass_exists_of_injective`).
* Where a first message of the committed game holds a table on `ℕ`, the moves have no
  injective code, and at every codes some family with at most one restoration is in the
  class at no profile (`machineClass_none_of_tables`).

So a statement over this class names its `codes` and bounds the families that the named
decoder reads, and no other. A profile may have no machine within it, and then the class is
empty, so a bound that is asked at one profile alone can ask nothing. -/
def machineClass (S : Committed Key V A) (key : List UInt8 → Key) (attack : MachineProfile)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (tape : ℕ)
    (prover : S.Provers T F key α tape) : Prop :=
  Restorer.Prints (g := fun seed => S.real (key seed)) attack tape codes prover

/-- **A family of provers is in the class at some profile**, at codes that tell its nodes
apart (`told`) and read its moves (`coded`). -/
theorem machineClass_exists [Fintype F] (S : Committed Key V A) (key : List UInt8 → Key)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (tape : ℕ)
    (prover : S.Provers T F key α tape)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Restorer.Event F (S.real (key (List.ofFn z)))))
      (m m' : Restorer.Move T (S.real (key (List.ofFn z))) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      Restorer.Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Restorer.Event F (S.real (key (List.ofFn z)))))
      (m : Restorer.Move T (S.real (key (List.ofFn z))) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      ∃ bits, (codes (List.ofFn z)).move bits = some m) :
    ∃ attack : MachineProfile, S.machineClass key attack codes tape prover :=
  Restorer.exists_prints tape codes prover told coded

/-- **A family that names one path at each seed is in the class at some profile**, at codes
that read that move. -/
theorem machineClass_exists_name [Fintype F] (S : Committed Key V A) (key : List UInt8 → Key)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    (p : ∀ seed, Pos (S.real (key seed))) (a : α)
    (reads : ∀ z : Fin 32 → UInt8, ∃ bits,
      (codes (List.ofFn z)).move bits = some (.name (p (List.ofFn z)) a)) :
    ∃ attack : MachineProfile,
      S.machineClass key attack codes 0 fun seed _ => .name (p seed) a :=
  machineClass_exists S key codes 0 _
    (fun _ _ _ _ _ _ plays plays' _ => by cases plays; cases plays'; rfl)
    fun z _ _ _ plays => by cases plays; exact reads z

/-- **Every family of provers is in the class at some profile, at the codes of two injective
functions** of the views and of the moves. -/
theorem machineClass_exists_of_injective [Fintype F] (S : Committed Key V A)
    (key : List UInt8 → Key)
    {view : ∀ seed, List (Restorer.Event F (S.real (key seed))) → List Bool}
    {code : ∀ seed, Restorer.Move T (S.real (key seed)) α → List Bool}
    (views : ∀ seed, Function.Injective (view seed))
    (moves : ∀ seed, Function.Injective (code seed)) (tape : ℕ)
    (prover : S.Provers T F key α tape) :
    ∃ attack : MachineProfile,
      S.machineClass key attack (fun seed => .ofInjective (view seed) (code seed)) tape prover :=
  Restorer.exists_prints_of_injective tape views moves prover

/-- **Codes exist at which every family is in the class at some profile**, where the
positions of the committed game are countably many, as are the queries and the outputs, and
the answers are finitely many. -/
theorem machineClass_exists_of_countable [Countable T] [Fintype F] [Countable α]
    (S : Committed Key V A) (key : List UInt8 → Key)
    (positions : ∀ seed, Countable (Pos (S.real (key seed)))) :
    ∃ codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α,
      ∀ (tape : ℕ) (prover : S.Provers T F key α tape),
        ∃ attack : MachineProfile, S.machineClass key attack codes tape prover := by
  have answers : Countable F := Finite.to_countable
  choose view views using fun seed =>
    haveI := positions seed
    (Restorer.exists_injective_codes (T := T) (F := F) (α := α) (g := S.real (key seed))).1
  choose code moves using fun seed =>
    haveI := positions seed
    (Restorer.exists_injective_codes (T := T) (F := F) (α := α) (g := S.real (key seed))).2
  exact ⟨_, machineClass_exists_of_injective S key views moves⟩

/-- **A family with a move that the decoder does not read is in the class at no profile.** -/
theorem machineClass_not_of_unread (S : Committed Key V A) (key : List UInt8 → Key)
    {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α} {tape : ℕ}
    {prover : S.Provers T F key α tape} {z : Fin 32 → UInt8} {r : Fin tape → Bool}
    {es : List (Restorer.Event F (S.real (key (List.ofFn z))))}
    {m : Restorer.Move T (S.real (key (List.ofFn z))) α}
    (plays : Restorer.Plays (prover (List.ofFn z) r) es m)
    (unread : ∀ bits, (codes (List.ofFn z)).move bits ≠ some m) (attack : MachineProfile) :
    ¬ S.machineClass key attack codes tape prover :=
  Restorer.not_prints_of_unread plays unread attack

/-- **The moves of a committed game whose first message holds a table have no injective
code.** `emb` writes a table on `ℕ` over a type with two elements into the first message, the
clear part with the commitment. -/
theorem not_injective_move_of_tables (S : Committed Key V A) {B : Type} [Nontrivial B]
    {emb : (ℕ → B) → S.X × S.Com} (tables : Function.Injective emb) (k : Key)
    (code : Restorer.Move T (S.real k) α → List Bool) : ¬ Function.Injective code :=
  Restorer.not_injective_move_of_recv
    (fun c injective => Restorer.not_injective_of_tables (c ∘ emb) (injective.comp tables)) code

/-- **At a committed game whose first message holds a table, every codes leaves a family
outside the class at every profile.** The family has no tape and at most one restoration. So
the third bound of `opening_extraction_pair` asks nothing of that family, whatever the codes
are. -/
theorem machineClass_none_of_tables (S : Committed Key V A) {B : Type} [Nontrivial B]
    {emb : (ℕ → B) → S.X × S.Com} (tables : Function.Injective emb) (key : List UInt8 → Key)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (a : α) :
    ∃ prover : S.Provers T F key α 0, (∀ seed r, (prover seed r).AtMost 1) ∧
      ∀ attack : MachineProfile, ¬ S.machineClass key attack codes 0 prover :=
  Restorer.exists_not_prints (g := fun seed => S.real (key seed))
    (fun seed => S.not_injective_move_of_tables tables (key seed)) codes a

end Committed

open Committed

variable {S : Committed Key V A} (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
  (Solves : Key → Sol → Prop)

/-- **The named strategy meets the three bounds.** Against every family of state-restoration
provers of the committed game with at most `n` restorations, the strategy `E`

* reruns the prover at most `runs n` times in expectation,
* fails with probability at most `err n` (`Committed.Fails`), and
* at every profile `attack` at which the family is in the class
  `machineClass key attack codes`, returns a solution for the seed's key with probability at
  most `δ attack n`.

The first two hold for every family, with no bound on its machine, as in the cited theorem.
The third is asked at every profile and is bounded by a function of the profile, since the
cited bound has there the advantage of a Module-SIS algorithm whose running time grows with
the prover's (ePrint 2026/1983, equation (200)). So a profile that admits no machine removes
no instance of the third bound for a family that the codes tell apart and read: such a family
is in the class at some profile (`Committed.machineClass_exists`). A family with a move that
the decoder does not read is in the class at no profile, and the third bound asks nothing of
it (`Committed.machineClass_not_of_unread`). One strategy has all three, so a strategy that holds a
solution does not satisfy the proposition where `δ` is below 1 (`solver_not_pair`).

The oracle space is asked to be inhabited: over an empty one every probability here is
`0 / 0 = 0`. -/
def opening_extraction_pair [Nonempty Ω] (Rapp : S.X → S.M → Prop) (runs err : ℕ → ℝ)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (δ : MachineProfile → ℕ → ℝ)
    (E : Extractor R α Sol) : Prop :=
  ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      reruns R ans key prover E ≤ runs n ∧
      failure R ans key Solves Rapp prover E ≤ err n ∧
      ∀ attack : MachineProfile, S.machineClass key attack codes tape prover →
        kernel R ans key Solves prover E ≤ δ attack n

/-- **Soundness of the committed protocol**: what the pair gives, with no strategy in it.
A family of the class with at most `n` restorations has an accepted final path whose first
message no relaxed opening explains (`Committed.Unsound`) with mean probability at most
`ε n`. The experiment is `Restorer.replay` on the empty table. -/
def opening_sound [Nonempty Ω] (Rapp : S.X → S.M → Prop) (attack : MachineProfile)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (ε : ℕ → ℝ) : Prop :=
  ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
    S.machineClass key attack codes tape prover →
    (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => Unsound R (key (List.ofFn z)) Rapp y) ≤ ε n

variable (S) in
/-- **The one assumption on the opening argument.** It is ePrint 2026/1983 (revision of
2026-11-23), Theorem 10.45, for a named protocol and a named rewinding strategy, with the
Module-SIS term of the bound (208) at `δ`. It is assumed and not proved. No theorem takes it
yet, and it is not connected to the final proof: the direct close's protocol is outside its
hypotheses (`DirectCloseCoin.committedFirst_assumption_vacuous`).

Named by the statement, before the provers: a protocol `S` whose first message holds the
committed table, the relaxed openings `R` of its commitment, the oracle `ans` over an
inhabited space, a key `key seed` for each 32-byte seed, the predicate `Solves` of a solution
for a key, the application relation `Rapp`, the row `Row` that the opening argument is
declared to prove, the opening argument's numbers `tree`, `εopen` and `δsetup`, the codes
`codes`, the kernel term `δ` at each profile, and the rewinding strategy `E`.

The proposition: for every list `es` of stage densities, none negative, if

* the protocol is in the published shape (`Committed.InShape`),
* a first message and a table outside `Rapp` are doomed in the ideal game
  (`Committed.SegmentSound`, condition (a), with (b) by the definition of `Doomed`),
* the ideal check accepts wherever `Row` holds (`Committed.RowSound`, condition (c)), and
* the draws of the ideal game have the densities `es` (`Game.StageCostLe`),

then `opening_extraction_pair` holds of `E` at `2 (n + 2) tree` expected reruns, at the error
`(n + 1) (εopen + ∑ es) + δsetup`, and at the kernel term `δ attack n`.

How the numbers read. `tree` is the paper's `Tree⁰_ck(sch)` and `εopen` is `ε⁰_int(sch)`, the
values without application batching, as in the bound on the runs and in (209). `n` bounds
the restorations of a prover, which is at least the number `Q` of its queries to the
Fiat-Shamir oracle, and both bounds grow with `Q`. `δsetup` is `∆_setup`. `δ attack n` stands
for `∑_I Adv_I(B_I)`, where `B_I` runs the strategy against the prover within the time (200).
The event `Good` of the paper is taken to be sure.

**The strategy is free.** `E` is any `Committed.Extractor`. Until the extractor of the cited
theorem is a definition in Lean, a statement supplies its own `E`, and this proposition is as
strong as that `E` is concrete: for the strategy that picks a witness by choice it is
soundness and no more (`opening_assumption_chooser_of_sound`, `chooser_pair_iff_sound`), with
`tree` and the rerun bound constraining nothing.

Scope, one check a sentence. The opening argument is the field `argue` of the protocol's
`close`, a parameter with no verifier in Lean: nothing checks that it proves `Row`, and the
proposition is false for an argument that accepts everything, whatever `E` is
(`accepting_not_assumption`, `accepting_not_assumption_of_small`). It gives soundness at the
sum of the error and the kernel term (`opening_assumption.no_bad_claim`). It holds when
`δsetup` is at least 1 (`opening_assumption_one`), so the content is in the numbers. The
densities are asked to be nonnegative because `Game.StageCostLe` asks nothing of an entry of
`es` past the last draw of a path. `δ` is assumed and is not derived from Module-SIS: no
statement of that reduction is in the tree, since the solver of (200) runs a strategy that
is no machine here. `Solves` is free, and a statement names it with its norm bound
(`Ajtai.Solves`). The class has the codes `codes` as a parameter (`Committed.machineClass`),
and nothing is asked of them: the kernel term bounds the families whose moves the named
decoder reads, and at codes that read nothing the strategy that holds a solution satisfies
the pair (`solver_pair_of_unread`), so a statement has content only at codes that read the
provers it is to bound. Codes at which every family is in the class at some profile exist
where the positions of the committed game are countably many
(`Committed.machineClass_exists_of_countable`), and at no protocol whose first message holds
a table (`Committed.machineClass_none_of_tables`).
The bounds are means over the seed and say nothing of one seed. The experiment is by
position, as the table of the cited definition: a position restored twice has one answer
(`Restorer.replay`), and the verifier accepts a final path whose draws were answered at their
positions (`follow`). The tree's experiment `Restorer.erase` with `walk` accepts at least as
often (`Committed.prob_accepted_view_le`). -/
def opening_assumption [Nonempty Ω] (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop) (Row : S.X → V → S.M → Prop)
    (tree : ℕ) (εopen δsetup : ℝ) (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    (δ : MachineProfile → ℕ → ℝ) (E : Extractor R α Sol) : Prop :=
  ∀ es : List ℝ, (∀ e ∈ es, 0 ≤ e) → S.InShape → S.SegmentSound Rapp → S.RowSound Row →
    (∀ x m, (S.idealAt x m).StageCostLe es) →
    opening_extraction_pair R ans key Solves Rapp (fun n => 2 * (n + 2) * tree)
      (fun n => (n + 1) * (εopen + es.sum) + δsetup) codes δ E

end Propositions

/-! ## What the pair gives -/

section Consequences

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A} {R : S.Relaxed} {ans : Ω → T → F}
  {key : List UInt8 → Key} {Solves : Key → Sol → Prop}

open Committed

/-- **No strategy is needed to say what was bounded.** In the extraction experiment of any
prover and any strategy, the verifier accepts a first message that no relaxed opening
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

variable [Nonempty Ω]

/-- **The pair gives soundness** at every profile, at the sum of the error and the kernel
term. -/
theorem opening_extraction_pair.sound {Rapp : S.X → S.M → Prop} {runs err : ℕ → ℝ}
    {δ : MachineProfile → ℕ → ℝ} {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α}
    {E : Extractor R α Sol}
    (pair : opening_extraction_pair R ans key Solves Rapp runs err codes δ E)
    (attack : MachineProfile) :
    opening_sound R ans key Rapp attack codes fun n => err n + δ attack n :=
  fun tape n prover inClass atMost => by
    obtain ⟨-, fails, solved⟩ := pair tape n prover atMost
    have each := seedMean_mono (tape := tape) fun z r =>
      share_unsound_le R ans Solves (key (List.ofFn z)) Rapp (prover (List.ofFn z) r)
        (E (key (List.ofFn z)))
    rw [seedMean_add] at each
    exact each.trans (add_le_add fails (solved attack inClass))

/-- **The pair passes to larger numbers.** -/
theorem opening_extraction_pair.mono {Rapp : S.X → S.M → Prop} {runs err runs' err' : ℕ → ℝ}
    {δ δ' : MachineProfile → ℕ → ℝ} {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α}
    {E : Extractor R α Sol}
    (pair : opening_extraction_pair R ans key Solves Rapp runs err codes δ E)
    (hruns : ∀ n, runs n ≤ runs' n) (herr : ∀ n, err n ≤ err' n)
    (hδ : ∀ attack n, δ attack n ≤ δ' attack n) :
    opening_extraction_pair R ans key Solves Rapp runs' err' codes δ' E :=
  fun tape n prover atMost => by
    obtain ⟨runs₀, fails, solved⟩ := pair tape n prover atMost
    exact ⟨runs₀.trans (hruns n), fails.trans (herr n),
      fun attack inClass => (solved attack inClass).trans (hδ attack n)⟩

/-- **The bound for a claim that the application rejects.** Under soundness at `Rapp`, where
`Rapp` holds of no bad first message, a family of the class has an accepted final path with a
bad first message with mean probability at most `ε n`. -/
theorem opening_sound.bad_claim {Rapp : S.X → S.M → Prop} {ε : ℕ → ℝ}
    {attack : MachineProfile} {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α}
    (sound : opening_sound R ans key Rapp attack codes ε) (Bad : S.X → Prop)
    (good : ∀ x m, Rapp x m → ¬ Bad x) {tape n : ℕ} (prover : S.Provers T F key α tape)
    (inClass : S.machineClass key attack codes tape prover)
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
`Avoids` theorem of the tree), let the ideal check accept wherever the row holds, and let the
draws have the stage densities `es`, none negative. Under the assumption at the relation
"the first message is not bad", a family of the class at `attack` with at most `n`
restorations has an accepted final path with a bad first message with mean probability at
most `(n + 1) (εopen + ∑ es) + δsetup + δ attack n`. -/
theorem opening_assumption.no_bad_claim {Bad : S.X → Prop} {Row : S.X → V → S.M → Prop}
    {tree : ℕ} {εopen δsetup : ℝ} {δ : MachineProfile → ℕ → ℝ}
    {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α} {E : Extractor R α Sol}
    (holds : opening_assumption S R ans key Solves (fun x _ => ¬ Bad x) Row tree εopen δsetup
      codes δ E)
    (shape : S.InShape) {es : List ℝ} (nonneg : ∀ e ∈ es, 0 ≤ e)
    (avoids : ∀ x m, (S.idealAt x m).Avoids fun y => CommitProtocol.IdealAccepts y → ¬ Bad x)
    (row : S.RowSound Row) (cost : ∀ x m, (S.idealAt x m).StageCostLe es)
    (attack : MachineProfile) {tape n : ℕ} (prover : S.Provers T F key α tape)
    (inClass : S.machineClass key attack codes tape prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r => share ans ((prover (List.ofFn z) r).replay [] [])
      fun _ _ y => S.Accepted (key (List.ofFn z)) y ∧
        ∃ x com, S.first (key (List.ofFn z)) y.2.1 = some (x, com) ∧ Bad x) ≤
      (n + 1) * (εopen + es.sum) + δsetup + δ attack n :=
  ((holds es nonneg shape (SegmentSound.of_avoids S avoids) row cost).sound attack).bad_claim
    Bad (fun _ _ good => good) prover inClass atMost

omit [Nonempty Ω] in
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

/-! ## Strategies that return at once -/

section Constant

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A} {W : Type} {g : Game γ}

open Committed

/-- A strategy that returns a function of the first run ends with it and no rerun. -/
theorem all_experiment_read (X : Restorer T F g α) (f : List (Step g) × Pos g × α → W) :
    All (experiment X fun r => Rewinder.out (f r)) fun y => y.2 = (f y.1, 0) :=
  All.seq _ _ (All.of_forall (fun _ => rfl) _)

theorem shareMean_experiment_read (ans : Ω → T → F) (X : Restorer T F g α)
    (f : List (Step g) × Pos g × α → W) :
    shareMean ans (experiment X fun r => Rewinder.out (f r)) (fun y => (y.2.2 : ℝ)) = 0 :=
  shareMean_eq_zero ans _ fun ω =>
    mean_of_all (ans ω) _ ((all_experiment_read X f).mono fun y h => by
      rw [h]; exact Nat.cast_zero)

/-- The strategy that returns `w` at once ends with `w` and no rerun. -/
theorem all_experiment_out (X : Restorer T F g α) (w : W) :
    All (experiment X fun _ => Rewinder.out w) fun y => y.2 = (w, 0) :=
  all_experiment_read X fun _ => w

theorem shareMean_experiment_out (ans : Ω → T → F) (X : Restorer T F g α) (w : W) :
    shareMean ans (experiment X fun _ => Rewinder.out w) (fun y => (y.2.2 : ℝ)) = 0 :=
  shareMean_experiment_read ans X fun _ => w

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

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] {S : Committed Key V A}

open Committed

omit [Fintype Ω] [Nonempty Ω] in
theorem seedMean_eq {tape : ℕ} {f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ} {c : ℝ}
    (each : ∀ z r, f z r = c) : seedMean tape f = c :=
  (congrArg (seedMean tape) (funext fun z => funext fun r => each z r)).trans
    (seedMean_const tape c)

/-- The strategy that returns nothing. -/
def Committed.silent (R : S.Relaxed) (α Sol : Type) : Extractor R α Sol :=
  fun _ _ => .out none

/-- **The pair holds at the error 1** of the strategy that returns nothing, with no rerun and
no solution, for every protocol, every relation and every codes. -/
theorem opening_extraction_pair_one (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) :
    opening_extraction_pair R ans key Solves Rapp (fun _ => 0) (fun _ => 1) codes
      (fun _ _ => 0) (silent R α Sol) :=
  fun tape _ prover _ => ⟨(seedMean_eq fun _ _ => shareMean_experiment_out ans _ _).le,
    (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le,
    fun _ _ => (seedMean_eq fun _ _ => share_solved_out R ans Solves _ _
      fun _ eq => absurd eq (by simp)).le⟩

/-- **The assumption holds when the setup's loss is 1**, of the strategy that returns
nothing, at every nonnegative `εopen` and kernel term: it is `opening_extraction_pair_one`. -/
theorem opening_assumption_one (S : Committed Key V A) (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop)
    (Row : S.X → V → S.M → Prop) (tree : ℕ) {εopen δsetup : ℝ}
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) {δ : MachineProfile → ℕ → ℝ}
    (hε : 0 ≤ εopen) (hsetup : 1 ≤ δsetup) (hδ : ∀ attack n, 0 ≤ δ attack n) :
    opening_assumption S R ans key Solves Rapp Row tree εopen δsetup codes δ (silent R α Sol) :=
  fun es nonneg _ _ _ _ =>
    (opening_extraction_pair_one R ans key Solves Rapp codes).mono
      (fun n => by positivity)
      (fun n => le_add_of_nonneg_of_le
        (mul_nonneg (by positivity) (add_nonneg hε (List.sum_nonneg nonneg))) hsetup)
      hδ

/-- **A prover that wins on few seeds does not refute the pair.** Let the strategy meet the
rerun bound at every seed, and the other two bounds at every seed outside `bad` and every
tape. Then the pair holds with the share of `bad` among the `2^256` seeds added to the error
and to the kernel term, whatever the provers hold for the seeds of `bad`. -/
theorem opening_extraction_pair_of_all_but (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    (bad : Finset (Fin 32 → UInt8)) {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ}
    (E : Extractor R α Sol) (herr : ∀ n, 0 ≤ err n) (hδ : ∀ attack n, 0 ≤ δ attack n)
    (off : ∀ (tape n : ℕ) (prover : S.Provers T F key α tape),
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n) →
      (∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
        shareMean ans (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z))))
          (fun y => (y.2.2 : ℝ)) ≤ runs n) ∧
      ∀ z, z ∉ bad → ∀ r : Fin tape → Bool,
        share ans (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z))))
          (fun _ _ y => Fails R (key (List.ofFn z)) Solves Rapp y) ≤ err n ∧
        ∀ attack : MachineProfile, S.machineClass key attack codes tape prover →
          share ans (experiment (prover (List.ofFn z) r) (E (key (List.ofFn z))))
            (fun _ _ y => Solved R (key (List.ofFn z)) Solves y) ≤ δ attack n) :
    opening_extraction_pair R ans key Solves Rapp runs
      (fun n => err n + 1 * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8))) codes
      (fun attack n => δ attack n + 1 * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8))) E := by
  intro tape n prover atMost
  obtain ⟨every, good⟩ := off tape n prover atMost
  exact ⟨(seedMean_mono every).trans (seedMean_const tape (runs n)).le,
    seedMean_le_of_all_but bad (herr n) (fun z mem r => (good z mem r).1)
      fun _ _ => share_le_one _ _ _,
    fun attack inClass => seedMean_le_of_all_but bad (hδ attack n)
      (fun z mem r => (good z mem r).2 attack inClass) fun _ _ => share_le_one _ _ _⟩

end Trivial

/-! ## A strategy that holds a solution meets the first two bounds and not the third -/

section Solver

variable {Ω : Type} [Fintype Ω] {S : Committed Key V A}

open Committed

/-- The strategy that returns the key's solution `sol k` at once. -/
def Committed.solver (R : S.Relaxed) (α : Type) (sol : Key → Sol) : Extractor R α Sol :=
  fun k _ => .out (some (.inr (sol k)))

/-- It reruns nothing. -/
theorem Committed.reruns_solver (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (sol : Key → Sol) {tape : ℕ} (prover : S.Provers T F key α tape) :
    reruns R ans key prover (solver R α sol) = 0 :=
  seedMean_eq fun _ _ => shareMean_experiment_out ans _ _

/-- **Without the kernel term the bounds say nothing when every key has a solution**: the
strategy that returns the solution never fails. -/
theorem Committed.failure_solver (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop) {tape : ℕ}
    (prover : S.Provers T F key α tape) :
    failure R ans key Solves Rapp prover (solver R α sol) = 0 :=
  seedMean_eq fun _ _ => share_fails_solution R ans Solves _ Rapp _ (solves _)

variable [Nonempty Ω]

/-- **That strategy is not rare**: it returns a solution with probability 1. -/
theorem Committed.kernel_solver (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) {tape : ℕ}
    (prover : S.Provers T F key α tape) :
    kernel R ans key Solves prover (solver R α sol) = 1 :=
  seedMean_eq fun _ _ => share_solved_solution R ans Solves _ _ (solves _)

/-- **So it does not satisfy the pair** where a family is in the class at a profile whose
kernel term is below 1. -/
theorem solver_not_pair (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    {attack : MachineProfile} {codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α}
    {tape n : ℕ} (prover : S.Provers T F key α tape)
    (inClass : S.machineClass key attack codes tape prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ} (small : δ attack n < 1) :
    ¬ opening_extraction_pair R ans key Solves Rapp runs err codes δ (solver R α sol) :=
  fun pair => by
    have le := (pair tape n prover atMost).2.2 attack inClass
    rw [kernel_solver R ans key Solves sol solves prover] at le
    linarith

/-- **No profile shelters it**: with a kernel term below 1 at every profile the strategy
that holds a solution does not satisfy the pair, for every protocol with a prover, at codes
that tell the prover's nodes apart and read its moves. The profile that admits no machine is
among them. -/
theorem solver_not_pair_of_small [Fintype F] (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) {tape n : ℕ}
    (prover : S.Provers T F key α tape)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).AtMost n)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Restorer.Event F (S.real (key (List.ofFn z)))))
      (m m' : Restorer.Move T (S.real (key (List.ofFn z))) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      Restorer.Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Restorer.Event F (S.real (key (List.ofFn z)))))
      (m : Restorer.Move T (S.real (key (List.ofFn z))) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
      ∃ bits, (codes (List.ofFn z)).move bits = some m)
    {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ} (small : ∀ attack, δ attack n < 1) :
    ¬ opening_extraction_pair R ans key Solves Rapp runs err codes δ (solver R α sol) := by
  obtain ⟨attack, inClass⟩ := machineClass_exists S key codes tape prover told coded
  exact solver_not_pair R ans key Solves sol solves Rapp prover inClass atMost (small attack)

/-- **At codes that read nothing the strategy that holds a solution satisfies the pair**, with
no rerun, no error and the kernel term 0, when every key has a solution: the class is empty at
every profile, so the third bound asks nothing. The pair has content only at codes that read
the provers it is to bound. -/
theorem solver_pair_of_unread (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (view : ∀ seed, List (Restorer.Event F (S.real (key seed))) → List Bool) :
    opening_extraction_pair R ans key Solves Rapp (fun _ => 0) (fun _ => 0)
      (fun seed => ⟨view seed, fun _ => none⟩) (fun _ _ => 0) (solver R α sol) :=
  fun tape _ prover _ =>
    ⟨(reruns_solver R ans key sol prover).le,
      (failure_solver R ans key Solves sol solves Rapp prover).le,
      fun attack inClass => by
        obtain ⟨m, plays⟩ : ∃ m, Restorer.Plays
            (prover (List.ofFn fun _ : Fin 32 => (0 : UInt8)) fun _ => false) [] m := by
          cases prover (List.ofFn fun _ : Fin 32 => (0 : UInt8)) fun _ => false with
          | query t k => exact ⟨_, .query t k⟩
          | restore p next => exact ⟨_, .restore p next⟩
          | name p a => exact ⟨_, .name p a⟩
        exact absurd inClass
          (machineClass_not_of_unread S key plays (fun _ => (Option.some_ne_none m).symm) attack)⟩

end Solver

/-! ## The strategy by choice: the pair is soundness -/

section Chooser

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] {S : Committed Key V A}

open Committed

open Classical in
/-- **The strategy by choice.** It returns a witness if the first run has one, else the key's
solution `sol k` if the run is accepted, else nothing. It reruns nothing. No algorithm is
behind it: the witness is `Exists.choose`. -/
noncomputable def Committed.chooser (R : S.Relaxed) (Rapp : S.X → S.M → Prop) (sol : Key → Sol) :
    Extractor R α Sol :=
  fun k r => .out
    (if h : ∃ o, RelaxedWitness R k Rapp r o then some (.inl h.choose)
     else if S.Accepted k r then some (.inr (sol k)) else none)

omit [Fintype Ω] [Nonempty Ω] in
open Classical in
private theorem chooser_spec (R : S.Relaxed) (Solves : Key → Sol → Prop)
    (Rapp : S.X → S.M → Prop) (sol : Key → Sol) (k : Key) (solves : Solves k (sol k))
    (z : S.Run k α × R.Out Sol × ℕ)
    (h : z.2 = ((if h : ∃ o, RelaxedWitness R k Rapp z.1 o then some (.inl h.choose)
      else if S.Accepted k z.1 then some (.inr (sol k)) else none), 0)) :
    ¬ Fails R k Solves Rapp z ∧ (Solved R k Solves z → Unsound R k Rapp z.1) := by
  have out := congrArg Prod.fst h
  simp only at out
  by_cases wit : ∃ o, RelaxedWitness R k Rapp z.1 o
  · rw [dite_eq_left wit] at out
    refine ⟨fun fails => fails.2.1 _ out wit.choose_spec, fun ⟨s, eq, _⟩ => ?_⟩
    rw [out] at eq
    cases eq
  · rw [dite_eq_right wit] at out
    by_cases acc : S.Accepted k z.1
    · rw [ite_eq_left acc] at out
      exact ⟨fun fails => fails.2.2 _ out solves, fun _ => ⟨acc, wit⟩⟩
    · rw [ite_eq_right acc] at out
      refine ⟨fun fails => acc fails.1, fun ⟨s, eq, _⟩ => ?_⟩
      rw [out] at eq
      cases eq

/-- **Soundness gives the pair for the strategy by choice, with no rerun and no error**, when
every key has a solution. -/
theorem chooser_pair_of_sound (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) {ε : MachineProfile → ℕ → ℝ}
    (sound : ∀ attack, opening_sound R ans key Rapp attack codes (ε attack)) :
    opening_extraction_pair R ans key Solves Rapp (fun _ => 0) (fun _ => 0) codes ε
      (chooser R Rapp sol) := by
  classical
  intro tape n prover atMost
  have spec : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      All (experiment (prover (List.ofFn z) r) (chooser R Rapp sol (key (List.ofFn z))))
        fun y => ¬ Fails R (key (List.ofFn z)) Solves Rapp y ∧
          (Solved R (key (List.ofFn z)) Solves y → Unsound R (key (List.ofFn z)) Rapp y.1) :=
    fun z r => (all_experiment_read _ _).mono fun y h =>
      chooser_spec R Solves Rapp sol _ (solves _) y h
  refine ⟨(seedMean_eq fun _ _ => shareMean_experiment_read ans _ _).le,
    (seedMean_eq fun z r => share_eq_zero ans _ fun ω =>
      prob_zero_of_all (ans ω) _ ((spec z r).mono fun _ h => h.1)).le,
    fun attack inClass => (seedMean_mono fun z r => ?_).trans
      (sound attack tape n prover inClass atMost)⟩
  unfold share
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun ω _ => ?_) (Nat.cast_nonneg _)
  exact (prob_le_of_all (ans ω) _ ((spec z r).mono fun _ h => h.2)).trans_eq
    (prob_seq_fst (ans ω) (Unsound R (key (List.ofFn z)) Rapp)
      (fun y => (chooser R Rapp sol (key (List.ofFn z)) y).against _) _)

/-- **For the strategy by choice the pair with no rerun and no error is soundness.** So a
statement that names this strategy assumes soundness and names no extractor: the strategy has
to be a definition that a reader can check against the cited one. -/
theorem chooser_pair_iff_sound (R : S.Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (ε : MachineProfile → ℕ → ℝ) :
    opening_extraction_pair R ans key Solves Rapp (fun _ => 0) (fun _ => 0) codes ε
        (chooser (α := α) R Rapp sol) ↔
      ∀ attack, opening_sound R ans key Rapp attack codes (ε attack) :=
  ⟨fun pair attack => by simpa using pair.sound attack,
    chooser_pair_of_sound R ans key Solves sol solves Rapp codes⟩

/-- **The assumption of the strategy by choice follows from soundness**, at every tree size
and every nonnegative error, when the keys have solutions: for this strategy `tree`, `εopen`
and `δsetup` constrain nothing. -/
theorem opening_assumption_chooser_of_sound (S : Committed Key V A) (R : S.Relaxed)
    (ans : Ω → T → F) (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (Row : S.X → V → S.M → Prop) (tree : ℕ) {εopen δsetup : ℝ} (hε : 0 ≤ εopen)
    (hsetup : 0 ≤ δsetup) (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    {δ : MachineProfile → ℕ → ℝ}
    (sound : ∀ attack, opening_sound R ans key Rapp attack codes (δ attack)) :
    opening_assumption S R ans key Solves Rapp Row tree εopen δsetup codes δ
      (chooser R Rapp sol) :=
  fun _ nonneg _ _ _ _ =>
    (chooser_pair_of_sound R ans key Solves sol solves Rapp codes sound).mono
      (fun n => by positivity)
      (fun n => by have := List.sum_nonneg nonneg; positivity)
      (fun _ _ => le_rfl)

end Chooser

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

/-- **Condition (c) for that protocol is that the row never holds.** Its ideal check rejects,
so it is stricter than every row that holds somewhere, and such a row is outside the
hypotheses of the assumption. The argument accepts everything, so it proves no row but the
ones that always hold. -/
theorem Committed.accepting_rowSound_iff
    (Row : (accepting Key).X → Unit → (accepting Key).M → Prop) :
    (accepting Key).RowSound Row ↔ ∀ x m, ¬ Row x () m :=
  ⟨fun sound x m row => Bool.false_ne_true (sound x m ((), none) rfl row),
    fun never x m y reaches row => by
      cases (show ((), none) = y from reaches)
      exact absurd row (never x m)⟩

/-- The path of the one message. -/
def Committed.acceptingPath (k : Key) : Pos ((accepting Key).real k) :=
  (some ⟨((), ()), ()⟩ : Option (Σ _ : Unit × Unit, Unit))

/-- The family of provers that name the one path with the output `a`. -/
def Committed.acceptingProver (T F : Type) (key : List UInt8 → Key) (a : α) :
    (accepting Key).Provers T F key α 0 :=
  fun seed _ => .name (acceptingPath (key seed)) a

variable [Nonempty Ω]

/-- **Soundness is false for an opening argument that accepts everything**, at every error
below 1 at no restoration, for every relaxed openings and every class with the family that
names the one path. Whether the key has solutions plays no part. -/
theorem accepting_not_sound (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (a : α) {attack : MachineProfile}
    {codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack codes 0 (acceptingProver T F key a))
    {ε : ℕ → ℝ} (small : ε 0 < 1) :
    ¬ opening_sound R ans key (fun _ _ => False) attack codes ε := by
  intro sound
  have le := sound 0 0 _ inClass fun _ _ => .name _ _ _
  have one : ∀ (z : Fin 32 → UInt8) (r : Fin 0 → Bool),
      share ans ((acceptingProver T F key a (List.ofFn z) r).replay [] [])
        (fun _ _ y => Unsound R (key (List.ofFn z)) (fun _ _ => False) y) = 1 :=
    fun z r => share_done ans _ fun _ => ⟨⟨(), rfl⟩, fun ⟨_, _, _, _, _, no⟩ => no⟩
  have := (seedMean_eq one).ge.trans le
  linarith

/-- **The pair is false for an opening argument that accepts everything**, for every
strategy and whatever the predicate of a solution is, the one that everything satisfies
included: a strategy that returns a solution is charged to `δ`. -/
theorem accepting_not_pair (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (a : α) {attack : MachineProfile}
    {codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack codes 0 (acceptingProver T F key a))
    {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ} (E : Extractor R α Sol)
    (small : err 0 + δ attack 0 < 1) :
    ¬ opening_extraction_pair R ans key Solves (fun _ _ => False) runs err codes δ E :=
  fun pair => accepting_not_sound R ans key a inClass small (pair.sound attack)

/-- **The assumption is false for an opening argument that accepts everything**, for every
strategy and every row with condition (c), when `εopen + δsetup + δ attack 0 < 1` at a
profile whose class has the family that names the one path. -/
theorem accepting_not_assumption (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (a : α)
    {Row : (accepting Key).X → Unit → (accepting Key).M → Prop}
    (row : (accepting Key).RowSound Row) {tree : ℕ} {εopen δsetup : ℝ}
    {δ : MachineProfile → ℕ → ℝ} {attack : MachineProfile}
    {codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α}
    (inClass : (accepting Key).machineClass key attack codes 0 (acceptingProver T F key a))
    (E : Extractor R α Sol) (small : εopen + δsetup + δ attack 0 < 1) :
    ¬ opening_assumption (accepting Key) R ans key Solves (fun _ _ => False) Row tree εopen
      δsetup codes δ E :=
  fun holds => accepting_not_pair R ans key Solves a inClass E
    (by simp only [Nat.cast_zero, zero_add, one_mul, List.sum_nil, add_zero]; exact small)
    (holds [] (fun _ mem => absurd mem List.not_mem_nil) accepting_inShape
      accepting_segmentSound row fun _ _ => trivial)

/-- **No profile makes it true at codes that read the one move**: with
`εopen + δsetup + δ attack 0 < 1` at every profile, the assumption is false for the argument
that accepts everything, for every strategy, at codes whose decoder reads the move that names
the one path with the output `a`. That family is in the class at some profile, so a profile
that admits no machine discharges nothing. -/
theorem accepting_not_assumption_of_small [Fintype F]
    (R : (accepting Key).Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) {Row : (accepting Key).X → Unit → (accepting Key).M → Prop}
    (row : (accepting Key).RowSound Row)
    (codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α) (a : α)
    (reads : ∀ z : Fin 32 → UInt8, ∃ bits, (codes (List.ofFn z)).move bits =
      some (.name (acceptingPath (key (List.ofFn z))) a)) {tree : ℕ}
    {εopen δsetup : ℝ} {δ : MachineProfile → ℕ → ℝ} (E : Extractor R α Sol)
    (small : ∀ attack, εopen + δsetup + δ attack 0 < 1) :
    ¬ opening_assumption (accepting Key) R ans key Solves (fun _ _ => False) Row tree εopen
      δsetup codes δ E := by
  obtain ⟨attack, inClass⟩ := machineClass_exists_name (accepting Key) key codes
    (fun seed => acceptingPath (key seed)) a reads
  exact accepting_not_assumption R ans key Solves a row inClass E (small attack)

end Accepting

end ProtogaLattice.Compression
