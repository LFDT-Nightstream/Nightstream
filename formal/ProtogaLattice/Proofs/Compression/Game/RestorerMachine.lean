import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance

/-!
# A state-restoration prover that a machine within a profile computes

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

A `Restorer` is a tree, and a tree may hold in its nodes what no machine of a stated size
computes. `Restorer.Computes` bounds a family of provers, one for each seed and tape, by a
`MachineProfile`: one machine within the profile, on the seed, the tape and the answers and
coins read so far, prints the next move at every node. It is the bound of
`InteractiveGame.Prover.admitted` for a prover with an oracle and restorations.

* `Restorer.Event`, `Restorer.Move`, `Restorer.Wire`: what a prover reads, what it plays, and
  the codes of both.
* `Restorer.Plays`, `Plays.unique`: the move at the node that a list of answers and coins
  reaches.
* `Restorer.Computes`: **the family is computed by one machine within the profile.**
* `Restorer.exists_computes`: **every family is computed within some profile**, by a table of
  its moves. So the class is not empty at any wire, and a bound over it has content only at a
  profile below such a table.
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

/-- **The codes that a machine reads a prover's view by and writes its moves by.** -/
structure Wire (T F : Type) (g : Game β) (α : Type) where
  view : Encoding (List (Event F g))
  move : Encoding (Move T g α)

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

/-- **A family of provers that one machine within a profile computes.** The family has a
prover for each seed and each tape of `tape` bits, and the game may depend on the seed.

`Computes profile tape wire prover` holds when the profile's tape bound at the 256 bits of a
seed is at least `tape`, and one machine that `profile` admits (`MachineProfile.Admits`, with
no coins of its own) prints every move: for every 32-byte seed `z`, every tape `r` and every
node of the prover of `z` and `r`, reached by the answers and coins `es` and with the move
`m` (`Plays`), the machine on the seed's bits, the tape and the code of `es`, framed by
`extractorInput` as `InteractiveGame.Prover.admitted` frames a path, prints the code of `m`.

The codes `wire` are a parameter and nothing is asked of them. A decoder chosen with the seed
can read one string as a move that no machine within the profile finds, so a bound over this
class has meaning only for codes that one machine computes from the seed. The profile bounds
the control, so a table of moves is paid for (`exists_computes`). -/
def Computes {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)} (profile : MachineProfile)
    (tape : ℕ) (wire : ∀ seed, Wire T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) : Prop :=
  tape ≤ profile.tape.eval 256 ∧
    ∃ play : Run (fun _ => 0), profile.Admits (fun _ => 0) play ∧
      ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) (es : List (Event F (g (List.ofFn z))))
        (m : Move T (g (List.ofFn z)) α), Plays (prover (List.ofFn z) r) es m →
        play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
            ((wire (List.ofFn z)).view.encode es)) Fin.elim0 =
          (wire (List.ofFn z)).move.encode m

theorem _root_.ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Encoding.encode_injective {τ : Type}
    (E : Encoding τ) : Function.Injective E.encode := fun x y same =>
  Option.some.inj (((E.canonical (E.encode x) x).mpr rfl).symm.trans
    ((E.canonical (E.encode x) y).mpr same.symm))

theorem seedBits_ofFn_injective :
    Function.Injective fun z : Fin 32 → UInt8 => seedBits (List.ofFn z) := fun u v same => by
  have h := congrArg readOctets same
  rw [readOctets_seedBits, readOctets_seedBits] at h
  exact List.ofFn_injective (Option.some.inj h)

/-- **Every family of provers is computed within some profile**, at every wire, when the
answers are finitely many: the family has finitely many nodes over the 32-byte seeds and the
tapes, and the machine is a table of their moves (`FiniteStageAdvance.table_admitted`). The
table's control grows with the nodes, so it is paid for by the profile: a statement over
`Computes` at a profile that holds such a table is a statement over every tree. -/
theorem exists_computes [Fintype F] {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (tape : ℕ) (wire : ∀ seed, Wire T F (g seed) α)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α) :
    ∃ profile : MachineProfile, Computes profile tape wire prover := by
  classical
  let input := fun (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Event F (g (List.ofFn z)))) =>
    extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn r))
      ((wire (List.ofFn z)).view.encode es)
  choose n hn using fun (z : Fin 32 → UInt8) (r : Fin tape → Bool) =>
    Plays.exists_bound (prover (List.ofFn z) r) fun es => (input z r es).length
  obtain ⟨N, hN⟩ := exists_le_of_fintype n
  let table : Prefix N → List Bool := fun x =>
    if h : ∃ out, ∃ z r es m, Plays (prover (List.ofFn z) r) es m ∧ input z r es = x.val ∧
        out = (wire (List.ofFn z)).move.encode m then h.choose else []
  obtain ⟨-, cert, cost⟩ := table_admitted table
  refine ⟨⟨(FiniteStageAdvance.profile table).control, Polynomial.C tape,
    (FiniteStageAdvance.profile table).time⟩, Polynomial.eval_C.ge, fun xs _ => table (take N xs),
    ⟨fun _ => Nat.zero_le _, cert, cost⟩, fun z r es m plays => ?_⟩
  have le : (input z r es).length ≤ N := (hn z r es m plays).trans (hN z r)
  have whole : (take N (input z r es)).val = input z r es := List.take_of_length_le le
  have hit : ∃ out, ∃ z' r' es' m', Plays (prover (List.ofFn z') r') es' m' ∧
      input z' r' es' = (take N (input z r es)).val ∧
      out = (wire (List.ofFn z')).move.encode m' := ⟨_, z, r, es, m, plays, whole.symm, rfl⟩
  show table (take N (input z r es)) = _
  simp only [table]
  rw [dite_eq_left hit]
  obtain ⟨z', r', es', m', plays', same, out⟩ := hit.choose_spec
  rw [out]
  obtain ⟨outer, views⟩ := extractorInput_injective (same.trans whole)
  obtain ⟨seeds, tapes⟩ := extractorInput_injective outer
  obtain rfl : z' = z := seedBits_ofFn_injective seeds
  obtain rfl : r' = r := List.ofFn_injective tapes
  obtain rfl : es' = es := (wire (List.ofFn z')).view.encode_injective views
  rw [plays'.unique plays]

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
