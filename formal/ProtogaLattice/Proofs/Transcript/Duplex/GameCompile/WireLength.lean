import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.CodecExists
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Calls
import ProtogaLattice.Proofs.Compression.Game.CodedSumCheck

/-!
# A codec with stated lengths, and the calls of the compiled verifier under it

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Codec.exists_positive` (`Proofs.Transcript.Duplex.GameCompile.CodecExists`) chooses a codec and
bounds neither its lengths nor the verifier's calls. Here the lengths are stated on the game, and
the calls are bounded by their sum on the longest path.

* `WireLe F g n`: every path of `g` reads at most `n` elements of `F`. A message of `g` takes
  `len` elements, where its type has at most `|F|^len` values. A draw of `g` takes `k ≥ 1`
  elements, where its type has exactly `|F|^k` values.
* `WireLe.mono`, `WireLe.bind`: a larger budget, and a game followed by another.
* `WireLe.finiteRecv`, `WireLe.powerDraws`: the message types are finite and the draws have a
  power of the field's size.
* `Duplex.absorbCalls_le`, `Duplex.squeezeCalls_le`: the sponge calls the permutation at most
  once for each element.
* `WireLe.exists_codec`: **a game within `n` elements has a codec whose draws each read an
  element and under which the compiled verifier calls the permutation at most `n` times**, at
  every rate and from every position.
* `WireLe.draw_of`, `WireLe.recv_of`: a draw and a message before games within a budget.
* `WireLe.codedSumcheck`: the sum-check with encoded messages takes a round message and a
  challenge each round.

Scope. The codec's encodings are chosen: any injective map of a message type into its `len`
elements and any bijection of a draw's type with its `k` elements. The call bound counts one
call an element, and a sponge of rate `r` makes about one call for `r` elements.
-/

namespace ProtogaLattice.RoK.Duplex

variable {r : ℕ}

/-- Absorbing `n` elements calls the permutation at most `n` times. -/
theorem absorbCalls_le : ∀ (n : ℕ) (a : Fin (r + 1)), (absorbCalls a n).2 ≤ n
  | 0, _ => le_rfl
  | n + 1, a => by
    rw [absorbCalls]
    split
    · exact Nat.succ_le_succ (absorbCalls_le n _)
    · exact (absorbCalls_le n _).trans (Nat.le_succ n)

/-- Squeezing `n` elements calls the permutation at most `n` times. -/
theorem squeezeCalls_le : ∀ (n : ℕ) (p : Fin (r + 1) × Fin (r + 1)), (squeezeCalls p n).2 ≤ n
  | 0, _ => le_rfl
  | n + 1, p => by
    rw [squeezeCalls]
    split
    · exact Nat.succ_le_succ (squeezeCalls_le n _)
    · exact (squeezeCalls_le n _).trans (Nat.le_succ n)

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK

variable {α β : Type} {F : Type} [Fintype F]

/-- Every path of the game reads at most `n` elements of `F`: a message takes `len` elements
where its type has at most `|F|^len` values, and a draw takes `k ≥ 1` elements where its type
has `|F|^k` values. -/
def WireLe (F : Type) [Fintype F] : Game α → ℕ → Prop
  | pure _, _ => True
  | recv M next, n => Finite M ∧ ∃ len, len ≤ n ∧ Nat.card M ≤ Fintype.card F ^ len ∧
      ∀ m, WireLe F (next m) (n - len)
  | draw C _ next, n => ∃ k, 0 < k ∧ k ≤ n ∧ Fintype.card C = Fintype.card F ^ k ∧
      ∀ c, WireLe F (next c) (n - k)

/-- A game within `n` elements is within every larger number. -/
theorem WireLe.mono : ∀ {g : Game α} {n m : ℕ}, WireLe F g n → n ≤ m → WireLe F g m
  | pure _, _, _, _, _ => trivial
  | recv _ _, _, _, ⟨finite, len, le, size, rest⟩, hm =>
    ⟨finite, len, le.trans hm, size, fun x => (rest x).mono (Nat.sub_le_sub_right hm len)⟩
  | draw _ _ _, _, _, ⟨k, pos, le, size, rest⟩, hm =>
    ⟨k, pos, le.trans hm, size, fun c => (rest c).mono (Nat.sub_le_sub_right hm k)⟩

/-- **A game followed by another** reads at most the sum of the two. -/
theorem WireLe.bind {f : α → Game β} {m : ℕ} (after : ∀ a, WireLe F (f a) m) :
    ∀ {g : Game α} {n : ℕ}, WireLe F g n → WireLe F (g.bind f) (n + m)
  | pure a, n, _ => (after a).mono (Nat.le_add_left m n)
  | recv _ _, n, ⟨finite, len, le, size, rest⟩ =>
    ⟨finite, len, le.trans (Nat.le_add_right n m), size, fun x =>
      ((rest x).bind after).mono (by omega)⟩
  | draw _ _ _, n, ⟨k, pos, le, size, rest⟩ =>
    ⟨k, pos, le.trans (Nat.le_add_right n m), size, fun c =>
      ((rest c).bind after).mono (by omega)⟩

/-- The message types of a game within `n` elements are finite. -/
theorem WireLe.finiteRecv : ∀ {g : Game α} {n : ℕ}, WireLe F g n → FiniteRecv g
  | pure _, _, _ => trivial
  | recv _ _, _, ⟨finite, _, _, _, rest⟩ => ⟨finite, fun x => (rest x).finiteRecv⟩
  | draw _ _ _, _, ⟨_, _, _, _, rest⟩ => fun c => (rest c).finiteRecv

/-- The draws of a game within `n` elements have a power of the field's size. -/
theorem WireLe.powerDraws : ∀ {g : Game α} {n : ℕ}, WireLe F g n → PowerDraws F g
  | pure _, _, _ => trivial
  | recv _ _, _, ⟨_, _, _, _, rest⟩ => fun x => (rest x).powerDraws
  | draw _ _ _, _, ⟨k, _, _, size, rest⟩ => ⟨⟨k, size⟩, fun c => (rest c).powerDraws⟩

/-- **A game within `n` elements has a codec whose draws each read an element, under which the
compiled verifier calls the permutation at most `n` times** from every position of a sponge of
every rate. -/
theorem WireLe.exists_codec (r : ℕ) :
    ∀ {g : Game α} {n : ℕ}, WireLe F g n →
      ∃ cod : Codec F g, Codec.Positive g cod ∧ ∀ p, cod.callsFrom r g p ≤ n
  | pure _, _, _ => ⟨(), trivial, fun _ => Nat.zero_le _⟩
  | recv M next, n, ⟨finite, len, le, size, rest⟩ => by
    classical
    have := Fintype.ofFinite M
    have room : Fintype.card M ≤ Fintype.card (Fin len → F) := by
      rw [Fintype.card_fun, Fintype.card_fin, ← Nat.card_eq_fintype_card]
      exact size
    obtain ⟨enc⟩ := Function.Embedding.nonempty_of_card_le room
    choose cods positive calls using fun x => (rest x).exists_codec r
    refine ⟨⟨len, ⟨enc, enc.injective⟩, cods⟩, positive, fun p => ?_⟩
    have tail : (⨆ x, (cods x).callsFrom r (next x)
        ((Duplex.absorbCalls p.1 len).1, Fin.last r)) ≤ n - len :=
      ciSup_le fun x => calls x _
    have head := Duplex.absorbCalls_le len p.1
    show (Duplex.absorbCalls p.1 len).2 + _ ≤ n
    omega
  | draw C _ next, n, ⟨k, pos, le, size, rest⟩ => by
    classical
    obtain ⟨dec⟩ := exists_regular_dec (F := F) size 0
    choose cods positive calls using fun c => (rest c).exists_codec r
    refine ⟨⟨k + 0, dec, cods⟩, ⟨pos, positive⟩, fun p => ?_⟩
    have tail : (⨆ c, (cods c).callsFrom r (next c) (Duplex.squeezeCalls p (k + 0)).1) ≤ n - k :=
      ciSup_le fun c => calls c _
    have head := Duplex.squeezeCalls_le (k + 0) p
    show (Duplex.squeezeCalls p (k + 0)).2 + _ ≤ n
    omega

/-- A draw of `k ≥ 1` elements before games within `n`. -/
theorem WireLe.draw_of {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α}
    {k n : ℕ} (pos : 0 < k) (size : Fintype.card C = Fintype.card F ^ k)
    (rest : ∀ c, WireLe F (next c) n) : WireLe F (.draw C bad next) (k + n) :=
  ⟨k, pos, Nat.le_add_right k n, size, fun c => by
    rw [Nat.add_sub_cancel_left]
    exact rest c⟩

/-- A message of `len` elements before games within `n`. -/
theorem WireLe.recv_of {M : Type} [Nonempty M] [Finite M] {next : M → Game α} {len n : ℕ}
    (size : Nat.card M ≤ Fintype.card F ^ len) (rest : ∀ m, WireLe F (next m) n) :
    WireLe F (.recv M next) (len + n) :=
  ⟨inferInstance, len, Nat.le_add_right len n, size, fun m => by
    rw [Nat.add_sub_cancel_left]
    exact rest m⟩

/-- **The sum-check with encoded messages** reads a round message of `len` elements and a
challenge of `e` elements each round, where a round message has at most `|F|^len` values and the
field of the challenges has `|F|^e`. -/
theorem WireLe.codedSumcheck {K : Type} [Field K] [Fintype K] [DecidableEq K] {d : ℕ} (codec : RoundCodec K d)
    [Finite codec.Msg] (round : List K → Polynomial K) {len e : ℕ}
    (size : Nat.card codec.Msg ≤ Fintype.card F ^ len) (pos : 0 < e)
    (field : Fintype.card K = Fintype.card F ^ e) :
    ∀ (rounds : ℕ) (point : List K) (claim : K),
      WireLe F (Game.codedSumcheck codec round rounds point claim) (rounds * (len + e))
  | 0, _, _ => trivial
  | rounds + 1, point, claim =>
    ⟨inferInstance, len, by rw [Nat.succ_mul]; omega, size, fun m =>
      ⟨e, pos, by rw [Nat.succ_mul]; omega, field, fun c =>
        (WireLe.codedSumcheck codec round size pos field rounds _ _).mono
          (by rw [Nat.succ_mul]; omega)⟩⟩

end ProtogaLattice.Compression.Game
