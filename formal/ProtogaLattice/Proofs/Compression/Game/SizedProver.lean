import ProtogaLattice.Proofs.Compression.Game.CanonicalCodes
import ProtogaLattice.Proofs.Compression.Game.HonestRestoreWithin
import ProtogaLattice.Proofs.Compression.Game.Relabel

/-!
# Sized provers at the canonical codes

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`BitCodes.exists_prints_of_sized` prints every family of provers whose views and moves are
sized. This file gives the conditions under which a prover is sized, and an honest prover that
is.

* `BitCodes.DrawsTotal`, `BitCodes.Total`: every coin of every draw is sized, and every
  message as well.
* `BitCodes.Total.sizedPos`, `BitCodes.DrawsTotal.drawn`: then every position is sized, and
  the coins of every restoration.
* `BitCodes.sized_of_names`: **a prover that restores and names sized positions alone has
  sized views and moves**, where every draw, query, answer and output is sized.
* `BitCodes.Ensures`: the prover can ensure an end of the game with sized messages.
* `BitCodes.Total.ensures`: with every message sized, that is `CanEnsure`.
* `BitCodes.exists_honest_sized`: **an honest prover with sized positions**: it asks no query,
  restores at most `d` times, names sized positions alone, and on every oracle its final path
  ends in the ensured end with probability 1.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators
open Finset

variable {T F α β γ : Type}

namespace BitCodes

/-- **Every coin of every draw of the game is sized.** -/
def DrawsTotal : (g : Game β) → BitCodes g → Prop
  | pure _, _ => True
  | draw _ _ next, K => (∀ c, K.1.Sized c) ∧ ∀ c, DrawsTotal (next c) (K.2 c)
  | recv _ next, K => ∀ m, DrawsTotal (next m) (K.2 m)

/-- **Every coin and every message of the game is sized.** -/
def Total : (g : Game β) → BitCodes g → Prop
  | pure _, _ => True
  | draw _ _ next, K => (∀ c, K.1.Sized c) ∧ ∀ c, Total (next c) (K.2 c)
  | recv _ next, K => (∀ m, K.1.Sized m) ∧ ∀ m, Total (next m) (K.2 m)

theorem Total.draws : ∀ (g : Game β) (K : BitCodes g), Total g K → DrawsTotal g K
  | pure _, _, _ => trivial
  | draw _ _ next, K, total => ⟨total.1, fun c => Total.draws (next c) (K.2 c) (total.2 c)⟩
  | recv _ next, K, total => fun m => Total.draws (next m) (K.2 m) (total.2 m)

/-- **With every coin and message sized, every position is sized.** -/
theorem Total.sizedPos : ∀ (g : Game β) (K : BitCodes g), Total g K → ∀ p, SizedPos g K p
  | pure _, _, _, _ => trivial
  | draw _ _ _, _, _, none => trivial
  | draw _ _ next, K, total, some ⟨c, p⟩ =>
    ⟨total.1 c, Total.sizedPos (next c) (K.2 c) (total.2 c) p⟩
  | recv _ _, _, _, none => trivial
  | recv _ next, K, total, some ⟨m, p⟩ =>
    ⟨total.1 m, Total.sizedPos (next m) (K.2 m) (total.2 m) p⟩

/-- **With every draw sized, the coins of every restoration are sized.** -/
theorem DrawsTotal.drawn : ∀ (g : Game β) (K : BitCodes g), DrawsTotal g K →
    ∀ (p : Pos g) (c : (Pos.node g p).Drawn), (drawn _ (node g K p)).Sized c
  | pure _, _, _, _, _ => trivial
  | draw _ _ _, _, total, none, c => total.1 c
  | draw _ _ next, K, total, some ⟨x, p⟩, c =>
    DrawsTotal.drawn (next x) (K.2 x) (total.2 x) p c
  | recv _ _, _, _, none, _ => trivial
  | recv _ next, K, total, some ⟨m, p⟩, c =>
    DrawsTotal.drawn (next m) (K.2 m) (total m) p c

theorem Total.bind : ∀ (g : Game β) (K : BitCodes g) (f : β → Game γ)
    (L : ∀ b, BitCodes (f b)), Total g K → (∀ b, Total (f b) (L b)) →
    Total (g.bind f) (BitCodes.bind g K f L)
  | pure b, _, _, _, _, after => after b
  | draw _ _ next, K, f, L, total, after =>
    ⟨total.1, fun c => Total.bind (next c) (K.2 c) f L (total.2 c) after⟩
  | recv _ next, K, f, L, total, after =>
    ⟨total.1, fun m => Total.bind (next m) (K.2 m) f L (total.2 m) after⟩

theorem Total.ite (c : Prop) [inst : Decidable c] {g h : Game β} {K : BitCodes g}
    {L : BitCodes h} (left : Total g K) (right : Total h L) :
    Total _ (BitCodes.ite c K L) := by
  cases inst with
  | isTrue _ => exact left
  | isFalse _ => exact right

variable {g : Game β}

/-- **A prover that restores and names sized positions alone has sized views and moves**,
where every draw of the game, every query, every answer and every output is sized. -/
theorem sized_of_names (K : BitCodes g) (cT : BitCode T) (cF : BitCode F) (cA : BitCode α)
    (queries : ∀ t, cT.Sized t) (answers : ∀ u, cF.Sized u) (outputs : ∀ a, cA.Sized a)
    (draws : DrawsTotal g K) {X : Restorer T F g α} (names : X.Names (SizedPos g K))
    {es : List (Restorer.Event F g)} {m : Restorer.Move T g α} (plays : Restorer.Plays X es m) :
    (∀ e ∈ es, SizedEvent K cF e) ∧ SizedMove K cT cA m := by
  obtain ⟨events, restores, named⟩ := names.plays plays
  refine ⟨fun e member => ?_, ?_⟩
  · cases e with
    | answer u => exact answers u
    | coins p c => exact ⟨events p c member, draws.drawn g K p c⟩
  · cases m with
    | query t => exact queries t
    | restore p => exact restores p rfl
    | name p a => exact ⟨named p a rfl, outputs a⟩

/-- **The prover can ensure an end of the game with sized messages.** -/
def Ensures : (g : Game β) → BitCodes g → (β → Prop) → Prop
  | pure b, _, P => P b
  | draw _ _ next, K, P => ∀ c, Ensures (next c) (K.2 c) P
  | recv _ next, K, P => ∃ m, K.1.Sized m ∧ Ensures (next m) (K.2 m) P

/-- With every message sized, a prover that can ensure an end does so with sized messages. -/
theorem Total.ensures : ∀ (g : Game β) (K : BitCodes g) {P : β → Prop}, Total g K →
    CanEnsure g P → Ensures g K P
  | pure _, _, _, _, ensure => ensure
  | draw _ _ next, K, _, total, ensure => fun c =>
    Total.ensures (next c) (K.2 c) (total.2 c) (ensure c)
  | recv _ next, K, _, total, ensure => by
    obtain ⟨m, ensured⟩ := ensure
    exact ⟨m, total.1 m, Total.ensures (next m) (K.2 m) (total.2 m) ensured⟩

private theorem exists_sized_below (g : Game β) (K : BitCodes g) (P : β → Prop) :
    ∀ (sub : Game β) (L : BitCodes sub) (d : ℕ) (embed : Pos sub → Pos g) (log : Log β),
      sub.DrawsLe d → (∀ p, Pos.node g (embed p) = Pos.node sub p) →
      (∀ log', (∀ e ∈ log, e ∈ log') → ∀ p, walk log' g (embed p) = walk log' sub p) →
      (∀ p, SizedPos sub L p → SizedPos g K (embed p)) → DrawsTotal sub L →
      Ensures sub L P →
      ∃ X : Restorer T F g β, X.AtMost d ∧ X.Asks 0 ∧ X.Names (SizedPos g K) ∧
        ∀ O : T → F,
          Interaction.prob O (X.erase log) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 := by
  classical
  intro sub
  induction sub with
  | pure b =>
    intro L d embed log within node walks sized draws ensure
    refine ⟨.name (embed ()) b, .name _ b d, .name _ b 0, .name b (sized () trivial),
      fun O => ?_⟩
    simp only [Restorer.erase, Interaction.prob]
    exact ite_eq_left ⟨walks log (fun _ member => member) (), ensure⟩
  | draw C bad next ih =>
    intro L d embed log within node walks sized draws ensure
    have each (c : C) := ih c (L.2 c) (d - 1) (fun p => embed (some ⟨c, p⟩))
      ((Game.draw C bad next, next c) :: log) (within.2 c) (fun p => node (some ⟨c, p⟩))
      (fun log' holds p => by
        rw [walks log' (fun e member => holds e (List.mem_cons_of_mem _ member)) (some ⟨c, p⟩)]
        simp only [walk]
        exact ite_eq_left (holds _ List.mem_cons_self))
      (fun p here => sized (some ⟨c, p⟩) ⟨draws.1 c, here⟩) (draws.2 c) (ensure c)
    choose X atMost asks names sure using each
    let root : Pos (Game.draw C bad next) := none
    have rooted : Pos.node g (embed root) = Game.draw C bad next := node root
    have count : d - 1 + 1 = d := Nat.sub_add_cancel within.1
    let after : (Game.draw C bad next).Drawn → Restorer T F g β := X
    refine ⟨Restorer.restoreAs (embed root) (Game.draw C bad next) rooted after,
      count ▸ .restore fun _ => atMost _, Restorer.asks_restoreAs (embed root) _ rooted asks,
      .restore (sized root trivial) fun _ => names _, fun O => ?_⟩
    rw [Restorer.erase_restoreAs]
    exact (Finset.expect_congr rfl fun c _ => sure c O).trans
      (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
  | recv M next ih =>
    intro L d embed log within node walks sized draws ensure
    obtain ⟨m, here, ensured⟩ := ensure
    exact ih m (L.2 m) d (fun p => embed (some ⟨m, p⟩)) log (within m)
      (fun p => node (some ⟨m, p⟩)) (fun log' holds p => walks log' holds (some ⟨m, p⟩))
      (fun p below => sized (some ⟨m, p⟩) ⟨here, below⟩) (draws m) ensured

/-- **An honest prover with sized positions.** For a game in which every path has at most `d`
draws, every draw is sized, and the prover can ensure the end `P` with sized messages: some
prover with positions asks no query, restores at most `d` times on every path, restores and
names sized positions alone, and on every oracle its output is the game's result on its final
path, which is in `P`, with probability one. -/
theorem exists_honest_sized (K : BitCodes g) {P : β → Prop} {d : ℕ} (within : g.DrawsLe d)
    (draws : DrawsTotal g K) (ensure : Ensures g K P) :
    ∃ X : Restorer T F g β, X.AtMost d ∧ X.Asks 0 ∧ X.Names (SizedPos g K) ∧
      ∀ O : T → F,
        Interaction.prob O (X.erase []) (fun _ y => y.2 = some y.1 ∧ P y.1) = 1 :=
  exists_sized_below g K P g K d id [] within (fun _ => rfl) (fun _ _ _ => rfl)
    (fun _ here => here) draws ensure

end BitCodes

namespace Restorer

variable {g : Game β} {α' : Type}

theorem names_mapOut (f : α → α') {Q : Pos g → Prop} {X : Restorer T F g α}
    (names : X.Names Q) : (X.mapOut f).Names Q := by
  induction names with
  | query h ih => exact .query ih
  | restore here h ih => exact .restore here ih
  | name a here => exact .name (f a) here

end Restorer

end ProtogaLattice.Compression.Game
