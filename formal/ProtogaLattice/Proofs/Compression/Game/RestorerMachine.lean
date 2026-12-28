import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance

/-!
# A state-restoration prover that a machine within a profile prints

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`, section 4.

A `Restorer` is a tree, and a tree may hold in its nodes what no machine of a stated size
computes. `Restorer.Prints` bounds a family of provers, one for each seed and tape, by a
`MachineProfile`: one machine within the profile, on the seed, the tape and the bits of the
answers and coins read so far, prints at every node a string that a decoder reads as the
node's move. It is the bound of `InteractiveGame.Prover.admitted` for a prover with an oracle
and restorations.

An earlier class asked for injective codes of the views and of the moves. A position of a
game holds the messages on its path, and a message can be a table, a function on `ℕ`, so the
moves of such a game have no injective code and that class was empty there. It is deleted.

* `Restorer.Event`, `Restorer.Move`: what a prover reads and what it plays.
* `Restorer.Plays`, `Plays.unique`: the move at the node that a list of answers and coins
  reaches.
* `Restorer.not_injective_of_tables`, `Restorer.not_injective_move_of_recv`,
  `Restorer.exists_injective_codes`: **where the moves have an injective code**: at no game
  whose first message is a table, and at every game with countably many positions.
* `Restorer.Codes`, `Restorer.Prints`: **the codes, and the family that one machine within the
  profile prints.** The codes are a parameter and nothing is asked of them.
* `Restorer.exists_prints`, `Restorer.Codes.ofInjective`, `Restorer.exists_prints_of_injective`:
  **a family is printed within some profile** at codes that tell its nodes apart and read its
  moves, by a table of its moves. A bound over the class has content only at a profile below
  such a table.
* `Restorer.not_prints_of_no_control`, `Restorer.not_prints_of_unread`,
  `Restorer.Codes.exists_unread`, `Restorer.ofMove`, `Restorer.exists_not_prints`: **where the
  class is empty or leaves a family out**: at a profile with no control, for a family with a
  move that the decoder does not read, and, where the moves have no injective code, for some
  family at every codes.
* `Restorer.mapOut`, `prob_erase_mapOut`, `atMost_mapOut`, `asks_mapOut`: a prover with its
  outputs relabelled.
* `seedMean`, `seedMean_mono`, `seedMean_const`, `seedMean_add`, `seedMean_le_of_all_but`:
  the mean over a uniform 32-byte seed and a uniform tape.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance

variable {T F α β : Type}

noncomputable instance Drawn.fintype (n : Game β) : Fintype n.Drawn := by
  cases n with
  | pure _ => exact (inferInstance : Fintype Unit)
  | draw C _ _ => exact (inferInstance : Fintype C)
  | recv _ _ => exact (inferInstance : Fintype Unit)

theorem Drawn.nonempty (n : Game β) : Nonempty n.Drawn := by
  cases n with
  | pure _ => exact ⟨()⟩
  | draw C _ _ => exact (inferInstance : Nonempty C)
  | recv _ _ => exact ⟨()⟩

/-- One restoration at a node has the same probability in two experiments whose
continuations have. -/
theorem Drawn.prob_into_eq {γ γ' : Type} (O : T → F) (n : Game β)
    {k : n.Drawn → Interaction T F γ} {k' : n.Drawn → Interaction T F γ'}
    {E : List (T × F) → γ → Prop} {E' : List (T × F) → γ' → Prop}
    (each : ∀ c, Interaction.prob O (k c) E = Interaction.prob O (k' c) E') :
    Interaction.prob O (Drawn.into n k) E = Interaction.prob O (Drawn.into n k') E' := by
  cases n with
  | pure _ => exact each ()
  | draw C _ _ => exact Finset.expect_congr rfl fun c _ => each c
  | recv _ _ => exact each ()

/-- A function of two finite indices is bounded. -/
theorem exists_le_of_fintype {Z R : Type} [Fintype Z] [Fintype R] (n : Z → R → ℕ) :
    ∃ N, ∀ z r, n z r ≤ N :=
  ⟨Finset.univ.sup fun z => Finset.univ.sup fun r => n z r, fun z r =>
    (Finset.le_sup (f := fun r => n z r) (Finset.mem_univ r)).trans
      (Finset.le_sup (f := fun z => Finset.univ.sup fun r => n z r) (Finset.mem_univ z))⟩

/-- A function on a finite type that is at most `δ` off a set `bad` and at most `top` on it
has mean at most `δ + top · |bad| / |Z|`. -/
theorem expect_le_of_all_but {Z : Type} [Fintype Z] [Nonempty Z] {f : Z → ℝ} (bad : Finset Z)
    {δ top : ℝ} (hδ : 0 ≤ δ) (off : ∀ z, z ∉ bad → f z ≤ δ) (on : ∀ z, f z ≤ top) :
    𝔼 z, f z ≤ δ + top * ((bad.card : ℝ) / Fintype.card Z) := by
  classical
  have each : ∀ z, f z ≤ δ + top * (if z ∈ bad then 1 else 0) := fun z => by
    split_ifs with mem
    · linarith [on z]
    · linarith [off z mem]
  refine (Finset.expect_le_expect fun z _ => each z).trans (le_of_eq ?_)
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty, ← Finset.mul_expect,
    Game.expect_mem]

namespace Restorer

/-- **What a prover reads at one move**: the answer to a query, or the coins of a restoration
at the position it named. -/
inductive Event (F : Type) (g : Game β) : Type
  | answer (u : F)
  | coins (p : Pos g) (c : (Pos.node g p).Drawn)

/-- **A move of a prover**: a query, a position for one restoration, or the final path with
the output. -/
inductive Move (T : Type) (g : Game β) (α : Type) : Type
  | query (t : T)
  | restore (p : Pos g)
  | name (p : Pos g) (a : α)

variable {g : Game β}

/-- **The move at a node.** `Plays X es m`: the answers and coins `es`, oldest first, lead from
the root of `X` to a node, and the prover's move there is `m`. -/
inductive Plays : Restorer T F g α → List (Event F g) → Move T g α → Prop
  | query (t : T) (k : F → Restorer T F g α) : Plays (.query t k) [] (.query t)
  | answered {t : T} {k : F → Restorer T F g α} {u : F} {es : List (Event F g)}
      {m : Move T g α} (h : Plays (k u) es m) : Plays (.query t k) (.answer u :: es) m
  | restore (p : Pos g) (next : (Pos.node g p).Drawn → Restorer T F g α) :
      Plays (.restore p next) [] (.restore p)
  | drawn {p : Pos g} {next : (Pos.node g p).Drawn → Restorer T F g α}
      {c : (Pos.node g p).Drawn} {es : List (Event F g)} {m : Move T g α}
      (h : Plays (next c) es m) : Plays (.restore p next) (.coins p c :: es) m
  | name (p : Pos g) (a : α) : Plays (.name p a) [] (.name p a)

/-- A node has one move. -/
theorem Plays.unique {X : Restorer T F g α} {es : List (Event F g)} {m m' : Move T g α}
    (h : Plays X es m) (h' : Plays X es m') : m = m' := by
  induction h with
  | query t k => cases h'; rfl
  | answered _ ih => cases h' with | answered h' => exact ih h'
  | restore p next => cases h'; rfl
  | drawn _ ih => cases h' with | drawn h' => exact ih h'
  | name p a => cases h'; rfl

/-- The nodes of a prover are finitely many when the answers are: a function of the events
that lead to a node is bounded. -/
theorem Plays.exists_bound [Fintype F] : ∀ (X : Restorer T F g α) (f : List (Event F g) → ℕ),
    ∃ n, ∀ es m, Plays X es m → f es ≤ n
  | .query t k, f => by
    choose n hn using fun u => Plays.exists_bound (k u) fun es => f (.answer u :: es)
    refine ⟨max (f []) (Finset.univ.sup n), fun es m h => ?_⟩
    cases h with
    | query => exact le_max_left _ _
    | answered h =>
      exact (hn _ _ _ h).trans ((Finset.le_sup (Finset.mem_univ _)).trans (le_max_right _ _))
  | .restore p next, f => by
    choose n hn using fun c => Plays.exists_bound (next c) fun es => f (.coins p c :: es)
    refine ⟨max (f []) (Finset.univ.sup n), fun es m h => ?_⟩
    cases h with
    | restore => exact le_max_left _ _
    | drawn h =>
      exact (hn _ _ _ h).trans ((Finset.le_sup (Finset.mem_univ _)).trans (le_max_right _ _))
  | .name p a, f => ⟨f [], fun es m h => by cases h; exact le_rfl⟩

theorem seedBits_ofFn_injective :
    Function.Injective fun z : Fin 32 → UInt8 => seedBits (List.ofFn z) := fun u v same => by
  have h := congrArg readOctets same
  rw [readOctets_seedBits, readOctets_seedBits] at h
  exact List.ofFn_injective (Option.some.inj h)

/-- **A game whose first message has no injective code has moves with none**: the positions
after two first messages differ. -/
theorem not_injective_move_of_recv {M : Type} [Nonempty M] {next : M → Game β}
    (none : ∀ code : M → List Bool, ¬ Function.Injective code)
    (code : Move T (Game.recv M next) α → List Bool) : ¬ Function.Injective code :=
  fun injective =>
    none (fun m => code (.restore (some ⟨m, Pos.leaf (next m)⟩ : Option (Σ m, Pos (next m)))))
      fun _ _ same => (Sigma.mk.inj (Option.some.inj (Move.restore.inj (injective same)))).1

/-- **The views and the moves of a game with countably many positions have injective codes**,
when the queries, the answers and the outputs are countably many. -/
theorem exists_injective_codes [Countable T] [Countable F] [Countable α] [Countable (Pos g)] :
    (∃ view : List (Event F g) → List Bool, Function.Injective view) ∧
      ∃ code : Move T g α → List Bool, Function.Injective code := by
  have unary : Function.Injective fun n : ℕ => List.replicate n true := fun a b same => by
    simpa using congrArg List.length same
  have drawn : ∀ p : Pos g, Countable (Pos.node g p).Drawn := fun p => Finite.to_countable
  have events : Countable (Event F g) :=
    Function.Injective.countable
      (f := fun e : Event F g => match e with
        | .answer u => (Sum.inl u : F ⊕ Σ p : Pos g, (Pos.node g p).Drawn)
        | .coins p c => Sum.inr ⟨p, c⟩)
      fun a b same => by
        cases a <;> cases b <;> simp only [Sum.inl.injEq, Sum.inr.injEq, reduceCtorEq] at same
        · rw [same]
        · cases same; rfl
  have moves : Countable (Move T g α) :=
    Function.Injective.countable
      (f := fun m : Move T g α => match m with
        | .query t => (Sum.inl t : T ⊕ Pos g ⊕ Pos g × α)
        | .restore p => Sum.inr (Sum.inl p)
        | .name p a => Sum.inr (Sum.inr (p, a)))
      fun a b same => by
        cases a <;> cases b <;>
          simp only [Sum.inl.injEq, Sum.inr.injEq, Prod.mk.injEq, reduceCtorEq] at same
        · rw [same]
        · rw [same]
        · rw [same.1, same.2]
  obtain ⟨view, hv⟩ := exists_injective_nat (List (Event F g))
  obtain ⟨code, hc⟩ := exists_injective_nat (Move T g α)
  exact ⟨⟨_, unary.comp hv⟩, ⟨_, unary.comp hc⟩⟩

/-- **Tables have no injective code.** No function from the tables `ℕ → A` of a type with two
elements to bit strings is injective. A position of a game whose message is such a table
holds one, so the game's moves have no injective code. -/
theorem not_injective_of_tables {A : Type} [Nontrivial A] (code : (ℕ → A) → List Bool) :
    ¬ Function.Injective code := by
  classical
  intro injective
  obtain ⟨a, b, ne⟩ := exists_pair_ne A
  refine Function.cantor_injective
    (fun s : Set ℕ => Encodable.encode (code fun n => if n ∈ s then a else b)) fun s t same => ?_
  have tables := injective (Encodable.encode_injective same)
  ext n
  have at_n := congrFun tables n
  by_cases hs : n ∈ s <;> by_cases ht : n ∈ t <;> simp only [hs, ht, ite_true, ite_false] at at_n
  · exact iff_of_true hs ht
  · exact absurd at_n ne
  · exact absurd at_n.symm ne
  · exact iff_of_false hs ht

/-- **The codes by which a machine reads a prover's view and its output is read as a move.**
`view` writes the answers and coins read so far as bits. `move` reads bits as a move, and
reads nothing from a string that is no move's code. A move is read and not written because a
position can hold a table, which has no code (`not_injective_of_tables`).

Nothing is asked of the two functions. A decoder chosen with the seed can read one string as a
move that no machine within a profile finds, so a statement over `Prints` has meaning only for
codes that one machine computes from the seed. -/
structure Codes (T F : Type) (g : Game β) (α : Type) where
  view : List (Event F g) → List Bool
  move : List Bool → Option (Move T g α)

/-- **A family of provers that one machine within a profile prints.** The family has a prover
for each seed and each tape of `tape` bits, and the game may depend on the seed.

`Prints profile tape codes prover` holds when the profile's tape bound at the 256 bits of a
seed is at least `tape`, and one machine that `profile` admits (`MachineProfile.Admits`, with
no coins of its own) prints every move: for every 32-byte seed `z`, every tape `r` and every
node of the prover of `z` and `r`, reached by the answers and coins `es` and with the move
`m` (`Plays`), the machine on the seed's bits, the tape and the view's bits of `es`, framed by
`extractorInput` as `InteractiveGame.Prover.admitted` frames a path, prints a string that
`move` reads as `m`.

The class depends on the codes. A family with a move that `move` does not read is printed
within no profile (`not_prints_of_unread`). The profile bounds the control, so a table of
moves is paid for (`exists_prints`). -/
def Prints {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)} (profile : MachineProfile)
    (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) : Prop :=
  tape ≤ profile.tape.eval 256 ∧
    ∃ play : Run (fun _ => 0), profile.Admits (fun _ => 0) play ∧
      ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) (es : List (Event F (g (List.ofFn z))))
        (m : Move T (g (List.ofFn z)) α), Plays (prover (List.ofFn z) r) es m →
        (codes (List.ofFn z)).move
            (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
              ((codes (List.ofFn z)).view es)) Fin.elim0) = some m

/-- **A family is printed within some profile** at codes that tell its nodes apart and read
its moves: two nodes of one prover with one view's bits have one move (`told`), and each move
is read from some string (`coded`). The machine is a table of the family's moves, and the
profile's control pays for it. -/
theorem exists_prints [Fintype F] {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α)
    (told : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es es' : List (Event F (g (List.ofFn z)))) (m m' : Move T (g (List.ofFn z)) α),
      Plays (prover (List.ofFn z) r) es m → Plays (prover (List.ofFn z) r) es' m' →
      (codes (List.ofFn z)).view es = (codes (List.ofFn z)).view es' → m = m')
    (coded : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Event F (g (List.ofFn z)))) (m : Move T (g (List.ofFn z)) α),
      Plays (prover (List.ofFn z) r) es m → ∃ bits, (codes (List.ofFn z)).move bits = some m) :
    ∃ profile : MachineProfile, Prints profile tape codes prover := by
  classical
  let input := fun (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Event F (g (List.ofFn z)))) =>
    extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
      ((codes (List.ofFn z)).view es)
  choose n hn using fun (z : Fin 32 → UInt8) (r : Fin tape → Bool) =>
    Plays.exists_bound (prover (List.ofFn z) r) fun es => (input z r es).length
  obtain ⟨N, hN⟩ := exists_le_of_fintype n
  let table : Prefix N → List Bool := fun x =>
    if h : ∃ out, ∃ z r es m, Plays (prover (List.ofFn z) r) es m ∧ input z r es = x.val ∧
        (codes (List.ofFn z)).move out = some m then h.choose else []
  obtain ⟨-, cert, cost⟩ := table_admitted table
  refine ⟨⟨(FiniteStageAdvance.profile table).control, Polynomial.C tape,
    (FiniteStageAdvance.profile table).time⟩, Polynomial.eval_C.ge, fun xs _ => table (take N xs),
    ⟨fun _ => Nat.zero_le _, cert, cost⟩, fun z r es m plays => ?_⟩
  have le : (input z r es).length ≤ N := (hn z r es m plays).trans (hN z r)
  have whole : (take N (input z r es)).val = input z r es := List.take_of_length_le le
  obtain ⟨bits, code⟩ := coded z r es m plays
  have hit : ∃ out, ∃ z' r' es' m', Plays (prover (List.ofFn z') r') es' m' ∧
      input z' r' es' = (take N (input z r es)).val ∧
      (codes (List.ofFn z')).move out = some m' := ⟨bits, z, r, es, m, plays, whole.symm, code⟩
  show (codes (List.ofFn z)).move (table (take N (input z r es))) = some m
  simp only [table]
  rw [dite_eq_left hit]
  obtain ⟨z', r', es', m', plays', same, out⟩ := hit.choose_spec
  obtain ⟨outer, views⟩ := extractorInput_injective (same.trans whole)
  obtain ⟨seeds, tapes⟩ := extractorInput_injective outer
  obtain rfl : z' = z := seedBits_ofFn_injective seeds
  obtain rfl : r' = r := List.ofFn_injective tapes
  rw [out, told z' r' es' es m' m plays' plays views]

/-- **A profile with no control prints no family**: every machine has a state. -/
theorem not_prints_of_no_control {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (tape' time : Polynomial ℕ) (tape : ℕ) (codes : ∀ seed, Codes T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) :
    ¬ Prints ⟨0, tape', time⟩ tape codes prover := by
  rintro ⟨-, play, ⟨-, cert, cost⟩, -⟩
  have states : 0 < Nat.card cert.machine.tm.Λ :=
    Nat.card_pos_iff.mpr ⟨⟨cert.machine.tm.main⟩, @Finite.of_fintype _ cert.machine.tm.ΛFin⟩
  have size : controlSize cert.machine.tm ≤ 0 := cost
  unfold controlSize at size
  omega

/-- **A prover with a move that the codes do not read is printed within no profile.** -/
theorem not_prints_of_unread {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    {tape : ℕ} {codes : ∀ seed, Codes T F (g seed) α}
    {prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α}
    {z : Fin 32 → UInt8} {r : Fin tape → Bool} {es : List (Event F (g (List.ofFn z)))}
    {m : Move T (g (List.ofFn z)) α} (plays : Plays (prover (List.ofFn z) r) es m)
    (unread : ∀ bits, (codes (List.ofFn z)).move bits ≠ some m) (profile : MachineProfile) :
    ¬ Prints profile tape codes prover :=
  fun ⟨_, _, _, prints⟩ => unread _ (prints z r es m plays)

/-- **Where the moves have no injective code, every decoder leaves a move unread**: the
strings that are read as each move would be such a code. -/
theorem Codes.exists_unread {g : Game β}
    (none : ∀ code : Move T g α → List Bool, ¬ Function.Injective code)
    (codes : Codes T F g α) : ∃ m, ∀ bits, codes.move bits ≠ some m := by
  by_contra read
  push Not at read
  choose code reads using read
  exact none code fun m m' same =>
    Option.some.inj ((reads m).symm.trans ((congrArg codes.move same).trans (reads m')))

/-- A prover whose first move is `m`, and whose later moves name a path with the output `a`. -/
noncomputable def ofMove {g : Game β} (a : α) : Move T g α → Restorer T F g α
  | .query t => .query t fun _ => .name (Pos.leaf g) a
  | .restore p => .restore p fun _ => .name p a
  | .name p b => .name p b

theorem plays_ofMove {g : Game β} (a : α) (m : Move T g α) :
    Plays (ofMove (F := F) a m) [] m := by
  cases m <;> constructor

theorem atMost_ofMove {g : Game β} (a : α) (m : Move T g α) :
    (ofMove (F := F) a m).AtMost 1 := by
  cases m
  · exact .query fun _ => .name _ _ _
  · exact .restore fun _ => .name _ _ _
  · exact .name _ _ _

/-- **Where the moves have no injective code, at every codes some family is printed within no
profile.** The family has no tape and at most one restoration: at each seed it plays a move
that the seed's decoder leaves unread. -/
theorem exists_not_prints {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (none : ∀ seed (code : Move T (g seed) α → List Bool), ¬ Function.Injective code)
    (codes : ∀ seed, Codes T F (g seed) α) (a : α) :
    ∃ prover : ∀ seed, (Fin 0 → Bool) → Restorer T F (g seed) α,
      (∀ seed r, (prover seed r).AtMost 1) ∧
        ∀ profile : MachineProfile, ¬ Prints profile 0 codes prover := by
  choose m unread using fun seed => Codes.exists_unread (none seed) (codes seed)
  exact ⟨fun seed _ => ofMove a (m seed), fun _ _ => atMost_ofMove a _, fun profile =>
    not_prints_of_unread (z := fun _ => 0) (r := Fin.elim0) (plays_ofMove a _) (unread _)
      profile⟩

/-- **The codes of two injective functions**: the view's bits are the first, and a string is
read as the move that the second writes to it. -/
noncomputable def Codes.ofInjective {g : Game β} (view : List (Event F g) → List Bool)
    (code : Move T g α → List Bool) : Codes T F g α :=
  ⟨view, Function.partialInv code⟩

/-- **Every family is printed within some profile at the codes of two injective functions.** -/
theorem exists_prints_of_injective [Fintype F] {β : List UInt8 → Type}
    {g : ∀ seed, Game (β seed)} (tape : ℕ)
    {view : ∀ seed, List (Event F (g seed)) → List Bool}
    {code : ∀ seed, Move T (g seed) α → List Bool}
    (views : ∀ seed, Function.Injective (view seed))
    (moves : ∀ seed, Function.Injective (code seed))
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) :
    ∃ profile : MachineProfile,
      Prints profile tape (fun seed => Codes.ofInjective (view seed) (code seed)) prover :=
  exists_prints tape _ prover
    (fun z _ _ _ _ _ plays plays' same => by
      cases views _ same
      exact plays.unique plays')
    fun z _ _ m _ => ⟨code _ m, Function.partialInv_left (moves _) m⟩

/-! ## A prover with its outputs relabelled -/

variable {α' : Type}

/-- The prover with each output `a` replaced by `f a`. -/
def mapOut (f : α → α') : Restorer T F g α → Restorer T F g α'
  | .query t k => .query t fun u => (k u).mapOut f
  | .restore p next => .restore p fun c => (next c).mapOut f
  | .name p a => .name p (f a)

theorem atMost_mapOut (f : α → α') {X : Restorer T F g α} {n : ℕ} (atMost : X.AtMost n) :
    (X.mapOut f).AtMost n := by
  induction atMost with
  | query h ih => exact .query ih
  | restore h ih => exact .restore ih
  | name p a n => exact .name p (f a) n

theorem asks_mapOut (f : α → α') {X : Restorer T F g α} {n : ℕ} (asks : X.Asks n) :
    (X.mapOut f).Asks n := by
  induction asks with
  | query h ih => exact .query ih
  | restore h ih => exact .restore ih
  | name p a n => exact .name p (f a) n

/-- **Relabelling the outputs relabels the event.** -/
theorem prob_erase_mapOut (O : T → F) (f : α → α') :
    ∀ (X : Restorer T F g α) (log : Log β) (E : List (T × F) → α' × Option β → Prop),
      Interaction.prob O ((X.mapOut f).erase log) E =
        Interaction.prob O (X.erase log) fun tr y => E tr (f y.1, y.2)
  | .query t k, log, E => prob_erase_mapOut O f (k (O t)) log _
  | .restore p next, log, E => by
    show Interaction.prob O (Drawn.into (Pos.node g p) fun c =>
        ((next c).mapOut f).erase (Drawn.log (Pos.node g p) c log)) E =
      Interaction.prob O (Drawn.into (Pos.node g p) fun c =>
        (next c).erase (Drawn.log (Pos.node g p) c log)) fun tr y => E tr (f y.1, y.2)
    exact Drawn.prob_into_eq O (Pos.node g p) fun c => prob_erase_mapOut O f (next c) _ E
  | .name p a, log, E => rfl

/-- A prover has an output. -/
theorem nonempty_output [Nonempty F] : Restorer T F g α → Nonempty α
  | .query _ k => nonempty_output (k (Classical.arbitrary F))
  | .restore p next =>
    nonempty_output (next (Classical.choice (Drawn.nonempty (Pos.node g p))))
  | .name _ a => ⟨a⟩

end Restorer

/-! ## The mean over the seed and the tape -/

/-- **The mean over a uniform 32-byte seed and a uniform tape of `tape` bits.** -/
noncomputable def seedMean (tape : ℕ) (f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ) : ℝ :=
  𝔼 z : Fin 32 → UInt8, 𝔼 r : Fin tape → Bool, f z r

theorem seedMean_mono {tape : ℕ} {f f' : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ}
    (le : ∀ z r, f z r ≤ f' z r) : seedMean tape f ≤ seedMean tape f' :=
  Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun r _ => le z r

theorem seedMean_const (tape : ℕ) (c : ℝ) : seedMean tape (fun _ _ => c) = c := by
  unfold seedMean
  rw [Finset.expect_const Finset.univ_nonempty, Finset.expect_const Finset.univ_nonempty]

theorem seedMean_add (tape : ℕ) (f f' : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ) :
    seedMean tape (fun z r => f z r + f' z r) = seedMean tape f + seedMean tape f' := by
  unfold seedMean
  simp only [Finset.expect_add_distrib]

/-- **A function that is large on few seeds has a small mean**: at most `δ` off a set `bad` of
seeds and at most `top` on it, the mean is at most `δ + top · |bad| / 2^256`. -/
theorem seedMean_le_of_all_but {tape : ℕ} {f : (Fin 32 → UInt8) → (Fin tape → Bool) → ℝ}
    (bad : Finset (Fin 32 → UInt8)) {δ top : ℝ} (hδ : 0 ≤ δ)
    (off : ∀ z, z ∉ bad → ∀ r, f z r ≤ δ) (on : ∀ z r, f z r ≤ top) :
    seedMean tape f ≤ δ + top * ((bad.card : ℝ) / Fintype.card (Fin 32 → UInt8)) := by
  unfold seedMean
  exact expect_le_of_all_but bad hδ
    (fun z mem => Finset.expect_le Finset.univ_nonempty fun r _ => off z mem r)
    fun z => Finset.expect_le Finset.univ_nonempty fun r _ => on z r

end ProtogaLattice.Compression.Game
