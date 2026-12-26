import ProtogaLattice.Proofs.Transcript.HashTree.RootCount
import tests.V1R.AccumulationCompiledR
import tests.V1R.AccVerifierCount

/-!
# Variant R at its sizes: how few calls compute a commitment

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`rCommitCalls` (`tests.V1R.TwoSlotRHonest`) bounds the calls of `SpongeTree.commitM`, which
hashes every leaf and every node of a tree once. This file states what a computation needs
that returns a commitment of variant R on every function on the sponge's states and asks the
function forwards only. Each `def … : Prop` states one claim, and the `theorem` after it proves
it from the library.

Scope. The lower bound is not a bound on the adversaries of `V1RIdealSound`. Those are computations
that query a permutation forwards and backwards and whose claim has to be accepted on a share
of the permutations only. The bound here is for a computation with forward queries that is
right on every function, permutation or not. A computation that is right on the permutations
alone, or on a share of them, or that asks the inverse, is outside it.

* `V1RCommitLower`: **a computation of the commitments to `k` words of `n ≤ 3^16` rows, all of
  which differ in their first 12 elements, makes at least `k n` calls**, in the fresh tree and
  in an accumulator's tree, when the tree's leaf and node tags differ. One word of `2^25` such
  rows is at least 33,554,432 calls, and `2^64` calls of a computation of that kind return at
  most `2^39` such commitments (`rCommitReach`).
* `V1RCommitLowerAll`: **such a computation makes at least `k (6 n + N)` calls in the fresh
  tree and `k (n + N)` in an accumulator's**, with `N = Σ_{l < 16} ⌈n / 3^(l+1)⌉` the nodes that
  have a row below them, when the rows also differ in their first 12 elements from the zero row
  that pads a word and `k ≤ 2^200`. That is every call of every row's hash and one call a node.
  At `n = 3^16` the two bounds are 279,803,686 and 64,570,081 a word, the counts of
  `rCommitCalls`, and at `n = 2^25` they are 218,103,818 and 50,331,658 (`rCommitLowerAll_values`).
* `V1RCommitLowerAllMet`: **the hypotheses of `V1RCommitLowerAll` hold together for some
  words**, at every `k ≤ 2^63` and `n ≤ 3^16` and in both trees. Row `j` of word `i` is `j + 1`,
  then `i`, then zeros.
* `V1RCommitTight`: **at `3^16` rows the bound is met**: for every `k ≤ 2^63` the commitments
  to those `k` words are computed within `k · 279,803,686` calls in the fresh tree and
  `k · 64,570,081` in an accumulator's, by `SpongeTree.commitM`, and within no fewer.
* `V1RCommitZero`: the commitment to the zero word of any length is computed within 22 calls in
  the fresh tree and 17 in an accumulator's tree, against the 279,803,686 and 64,570,081 of
  `rCommitCalls`.

What this leaves. The lower bound is for commitments whose rows all differ in their first 12
elements, a hypothesis on the words and not a property of every run: `V1RCommitZero` shows that
the count of `rCommitCalls` is no lower bound without one. `V1RCommitLowerAll` counts the rows' calls and the
calls of the nodes above a row and no call of a node over padding alone: the padding rows are
equal, so the nodes over them are one content a level. It asks in addition that no row has the
zero row's first 12 elements, and no theorem here gives its count without that.
`V1RCommitTight` is for words of `3^16` rows. Below `3^16` rows `SpongeTree.commitM` also hashes
the nodes over padding alone, and no theorem here says whether those calls can be saved. No
theorem here bounds the calls of a computation whose claim the final verifier accepts on a
share of the permutations.
-/

namespace ProtogaLattice.Tests.TwoSlotRCommitLower

open ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.HashTree
  ProtogaLattice.RoK.Duplex ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccVerifierCount

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus

theorem card_capacity : 3 < Fintype.card (Fin 4 → ZMod Q) := by
  rw [Fintype.card_pi_const, ZMod.card]
  norm_num [Params.v1Modulus]

/-- The statement of `V1RCommitLower` at five tags: the lower bound in the fresh tree and in an
accumulator's tree, with no hypothesis on the tags. -/
def V1RCommitLowerAt (T : V1Tags) : Prop :=
  ∀ (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (k n m : ℕ), n ≤ 3 ^ 16 →
    (∀ W : Fin k → Fin n → (rCompiled S T).fresh.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => (List.ofFn (W ij.1 ij.2)).take 12) →
      Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).fresh.commit O (rCompiled S T).freshHeight (W i)) → k * n ≤ m) ∧
    (∀ W : Fin k → Fin n → (rCompiled S T).acc.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => W ij.1 ij.2) →
      Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).acc.commit O (rCompiled S T).accHeight (W i)) → k * n ≤ m)

/-- `V1RCommitLowerAt` holds at any five tags whose leaf and node tags differ in each tree. -/
theorem v1RCommitLowerAt (T : V1Tags) (hf : T.freshLeaf ≠ T.freshNode)
    (ha : T.accLeaf ≠ T.accNode) : V1RCommitLowerAt T := by
  intro S k n m hn
  refine ⟨fun W hW hC => ?_, fun W hW hC => ?_⟩
  · exact SpongeTree.le_of_computes_commits (T := (rCompiled S T).fresh) (r := 12)
      (by show 0 < 4; norm_num) (by show 4 ≤ 12; norm_num) (by show 3 * 4 ≤ 12; norm_num) hf
      card_capacity hn W hW hC
  · refine SpongeTree.le_of_computes_commits (T := (rCompiled S T).acc) (r := 12)
      (by show 0 < 4; norm_num) (by show 4 ≤ 12; norm_num) (by show 3 * 4 ≤ 12; norm_num) ha
      card_capacity hn W (fun ij ij' h => hW (List.ofFn_injective ?_)) hC
    have h' : (List.ofFn (W ij.1 ij.2)).take 12 = (List.ofFn (W ij'.1 ij'.2)).take 12 := h
    rwa [List.take_of_length_le (by simp; show 4 ≤ 12; norm_num),
      List.take_of_length_le (by simp; show 4 ≤ 12; norm_num)] at h'

/-- **A computation of `k` commitments of variant R makes at least `k n` calls** when the words
have `n` rows each and all the rows differ in their first 12 elements, in the fresh tree and in
an accumulator's tree, at the certificate tags of the parameter words. A tree's leaf and node
tags differ there (`certRoot_injective`), so no hypothesis is left on the tags. The words have
at most `3^16` rows, the leaves of a tree. The computation returns the commitments on every
function on the sponge's states and asks it forwards only (`Computes`). It is not one of the
adversaries of `V1RIdealSound`, which query a permutation in both directions and need a share of
the permutations only, and the bound says nothing of them. -/
def V1RCommitLower : Prop :=
  AtDeployed fun _ _ T => V1RCommitLowerAt T

theorem v1RCommitLower : V1RCommitLower := fun _ _ =>
  v1RCommitLowerAt _
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))

theorem card_room {k : ℕ} (hk : k ≤ 2 ^ 200) :
    k * Shape.nodeCount 3 16 * 7 + 3 ≤ Fintype.card (Fin 4 → ZMod Q) := by
  have hN : Shape.nodeCount 3 16 = 64570081 := by simp [Shape.nodeCount]
  have hle : k * 64570081 * 7 ≤ 2 ^ 200 * 64570081 * 7 :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hk)
  have hq : 2 ^ 200 * 64570081 * 7 + 3 ≤ Fintype.card (Fin 4 → ZMod Q) := by
    rw [Fintype.card_pi_const, ZMod.card]
    norm_num [Params.v1Modulus]
  rw [hN]
  exact (Nat.add_le_add_right hle 3).trans hq

/-- The statement of `V1RCommitLowerAll` at five tags, with no hypothesis on the tags. -/
def V1RCommitLowerAllAt (T : V1Tags) : Prop :=
  ∀ (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (k n m : ℕ), n ≤ 3 ^ 16 → k ≤ 2 ^ 200 →
    (∀ W : Fin k → Fin n → (rCompiled S T).fresh.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => (List.ofFn (W ij.1 ij.2)).take 12) →
      (∀ i j, (List.ofFn (W i j)).take 12 ≠
        (List.ofFn (fun _ => 0 : (rCompiled S T).fresh.Leaf)).take 12) →
      Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).fresh.commit O (rCompiled S T).freshHeight (W i)) →
      k * (n * 6 + ∑ l ∈ Finset.range 16, (n + 3 ^ (l + 1) - 1) / 3 ^ (l + 1)) ≤ m) ∧
    (∀ W : Fin k → Fin n → (rCompiled S T).acc.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => W ij.1 ij.2) →
      (∀ i j, W i j ≠ fun _ => 0) →
      Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).acc.commit O (rCompiled S T).accHeight (W i)) →
      k * (n * 1 + ∑ l ∈ Finset.range 16, (n + 3 ^ (l + 1) - 1) / 3 ^ (l + 1)) ≤ m)

/-- `V1RCommitLowerAllAt` holds at any five tags whose leaf and node tags differ in each
tree. -/
theorem v1RCommitLowerAllAt (T : V1Tags) (hf : T.freshLeaf ≠ T.freshNode)
    (ha : T.accLeaf ≠ T.accNode) : V1RCommitLowerAllAt T := by
  intro S k n m hn hk
  have hroom3 : k * Shape.nodeCount 3 16 * (hashCalls 12 65 4 + 1) + 3 ≤
      Fintype.card (Fin 4 → ZMod Q) := by
    rw [hashCalls_twelve]
    exact card_room hk
  have hroom3' : k * Shape.nodeCount 3 16 * (hashCalls 12 4 4 + 1) + 3 ≤
      Fintype.card (Fin 4 → ZMod Q) := by
    rw [hashCalls_twelve]
    exact le_trans (Nat.add_le_add_right (Nat.mul_le_mul_left _ (by norm_num)) 3) (card_room hk)
  refine ⟨fun W hW hpad hC => ?_, fun W hW hpad hC => ?_⟩
  · have key := SpongeTree.le_of_computes_commits_all (T := (rCompiled S T).fresh) (r := 12)
      (by show 0 < 4; norm_num) (by show 4 ≤ 12; norm_num) (by show 3 * 4 ≤ 12; norm_num) hf
      (h := 16) hn W hW hpad ?_ ?_ hC
    · have hw : ((rCompiled S T).fresh.width + 12 - 1) / 12 = 6 := by
        show (65 + 12 - 1) / 12 = 6
        norm_num
      rw [hw] at key
      exact key
    · exact hroom3
    · exact (Nat.add_le_add_left (show 1 ≤ 3 by norm_num) _).trans hroom3
  · have htake : ∀ x : (rCompiled S T).acc.Leaf, (List.ofFn x).take 12 = List.ofFn x :=
      fun x => List.take_of_length_le (by simp; show 4 ≤ 12; norm_num)
    have key := SpongeTree.le_of_computes_commits_all (T := (rCompiled S T).acc) (r := 12)
      (by show 0 < 4; norm_num) (by show 4 ≤ 12; norm_num) (by show 3 * 4 ≤ 12; norm_num) ha
      (h := 16) hn W (fun ij ij' h => hW (List.ofFn_injective (by
        have h' : (List.ofFn (W ij.1 ij.2)).take 12 = (List.ofFn (W ij'.1 ij'.2)).take 12 := h
        rwa [htake, htake] at h')))
      (fun i j h => hpad i j (List.ofFn_injective (by rwa [htake, htake] at h))) ?_ ?_ hC
    · have hw : ((rCompiled S T).acc.width + 12 - 1) / 12 = 1 := by
        show (4 + 12 - 1) / 12 = 1
        norm_num
      rw [hw] at key
      exact key
    · exact hroom3'
    · exact (Nat.add_le_add_left (show 1 ≤ 3 by norm_num) _).trans hroom3'

/-- **A computation of `k` commitments of variant R makes every call of every row's hash and
one call for every node above a row**: at least `k (6 n + N)` calls in the fresh tree and
`k (n + N)` in an accumulator's, with `N = Σ_{l < 16} ⌈n / 3^(l+1)⌉`, when the words have
`n ≤ 3^16` rows each, all the rows differ in their first 12 elements and from the zero row
there, and `k ≤ 2^200`, at the certificate tags of the parameter words. A row of the fresh tree
is 65 elements, six calls at rate 12, and a row of an accumulator's tree is one call. The zero
row pads a word below `3^16` rows, and the nodes over padding alone are not counted. The bound
on `k` leaves the capacity and the digest more values than the trees have contents and leaf
calls. The computation is of the kind of `V1RCommitLower`: right on every function on the
sponge's states, with forward queries only, and no adversary of `V1RIdealSound`. -/
def V1RCommitLowerAll : Prop :=
  AtDeployed fun _ _ T => V1RCommitLowerAllAt T

theorem v1RCommitLowerAll : V1RCommitLowerAll := fun _ _ =>
  v1RCommitLowerAllAt _
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))

/-- The bounds of `V1RCommitLowerAll` for one word. At `3^16` rows they are the counts of
`SpongeTree.commitM` (`rCommitCalls`), so on `3^16` rows that meet the hypotheses of
`V1RCommitLowerAll` that computation makes no call that it could save (`V1RCommitTight`). At
`2^25` rows they are 218,103,818 and 50,331,658. -/
theorem rCommitLowerAll_values :
    (3 ^ 16 * 6 + ∑ l ∈ Finset.range 16, (3 ^ 16 + 3 ^ (l + 1) - 1) / 3 ^ (l + 1) = 279803686 ∧
      3 ^ 16 * 1 + ∑ l ∈ Finset.range 16, (3 ^ 16 + 3 ^ (l + 1) - 1) / 3 ^ (l + 1) =
        64570081) ∧
    2 ^ 25 * 6 + ∑ l ∈ Finset.range 16, (2 ^ 25 + 3 ^ (l + 1) - 1) / 3 ^ (l + 1) = 218103818 ∧
    2 ^ 25 * 1 + ∑ l ∈ Finset.range 16, (2 ^ 25 + 3 ^ (l + 1) - 1) / 3 ^ (l + 1) = 50331658 := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> decide +kernel

/-- Within `2^64` calls a computation of the kind of `V1RCommitLower`, right on every function
and with forward queries only, returns at most `2^39` commitments to words of `2^25` rows that
all differ in their first 12 elements: `k · 2^25 ≤ 2^64` gives `k ≤ 2^39`. This is that
arithmetic, from the one call a row of `V1RCommitLower`, and no bound on an adversary of
`V1RIdealSound`. `V1RCommitLowerAll` counts more calls a word, 218,103,818 and 50,331,658 at
`2^25` rows, when the rows also differ from the zero row; no theorem here restates the reach at
those counts. -/
theorem rCommitReach {k : ℕ} (h : k * 2 ^ 25 ≤ 2 ^ 64) : k ≤ 2 ^ 39 := by
  omega

/-- The statement of `V1RCommitZero` at five tags. -/
def V1RCommitZeroAt (T : V1Tags) : Prop :=
  ∀ (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (n : ℕ),
    Computes 22 (fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
      (rCompiled S T).fresh.commit O (rCompiled S T).freshHeight
        fun _ : Fin n => (0 : (rCompiled S T).fresh.Leaf)) ∧
    Computes 17 (fun O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4 =>
      (rCompiled S T).acc.commit O (rCompiled S T).accHeight
        fun _ : Fin n => (0 : (rCompiled S T).acc.Leaf)) ∧
    (rCompiled S T).fresh.rootCalls 12 (rCompiled S T).freshHeight = 279803686 ∧
    (rCompiled S T).acc.rootCalls 12 (rCompiled S T).accHeight = 64570081

theorem v1RCommitZeroAt (T : V1Tags) : V1RCommitZeroAt T := by
  intro S n
  refine ⟨((rCompiled S T).fresh.computes_commit_zero (r := 12) n 16).mono ?_,
    ((rCompiled S T).acc.computes_commit_zero (r := 12) n 16).mono ?_, ?_,
    (rCompiled_decideCalls S T).1⟩
  · simp only [hashCalls_twelve]
    show (65 - 1) / 12 + (4 + 11) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 11) / 12) ≤ 22
    norm_num
  · simp only [hashCalls_twelve]
    show (4 - 1) / 12 + (4 + 11) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 11) / 12) ≤ 17
    norm_num
  · rw [SpongeTree.rootCalls_eq (rCompiled S T).fresh (show 2 ≤ 3 by norm_num)]
    simp only [hashCalls_twelve]
    show 3 ^ 16 * ((65 - 1) / 12 + (4 + 11) / 12) +
      (3 ^ 16 - 1) / (3 - 1) * ((3 * 4 - 1) / 12 + (4 + 11) / 12) = 279803686
    norm_num

/-- **The commitment to the zero word of variant R is computed within 22 calls in the fresh tree
and 17 in an accumulator's tree**, whatever the word's length: one leaf hash and one node hash a
level. `SpongeTree.commitM` is bounded at 279,803,686 and 64,570,081. -/
def V1RCommitZero : Prop :=
  AtDeployed fun _ _ T => V1RCommitZeroAt T

theorem v1RCommitZero : V1RCommitZero := fun _ _ =>
  v1RCommitZeroAt _

theorem eq_of_take_ofFn_eq {w r : ℕ} {f g : Fin w → ZMod Q}
    (h : (List.ofFn f).take r = (List.ofFn g).take r) (t : Fin w) (ht : t.val < r) :
    f t = g t := by
  have e := congrArg (fun l : List (ZMod Q) => l[t.val]?) h
  simpa [List.getElem?_take, ht, List.getElem?_ofFn] using e

theorem natCast_inj_of_le {a b : ℕ} (ha : a ≤ 2 ^ 63) (hb : b ≤ 2 ^ 63)
    (h : (a : ZMod Q) = (b : ZMod Q)) : a = b := by
  have hQ : 2 ^ 63 < Q := by
    rw [Params.v1Modulus_eq]
    norm_num
  have e := congrArg ZMod.val h
  rwa [ZMod.val_natCast_of_lt (lt_of_le_of_lt ha hQ),
    ZMod.val_natCast_of_lt (lt_of_le_of_lt hb hQ)] at e

/-- Row `j` of word `i` of the witness of `V1RCommitLowerAllMet`: the row's index plus one, then
the word's index, then zeros. -/
def countedRow (w i j : ℕ) : Fin w → ZMod Q :=
  fun t => if t.val = 0 then ((j + 1 : ℕ) : ZMod Q) else if t.val = 1 then (i : ZMod Q) else 0

theorem countedRow_zero {w : ℕ} (hw : 0 < w) (i j : ℕ) :
    countedRow w i j ⟨0, hw⟩ = ((j + 1 : ℕ) : ZMod Q) :=
  rfl

theorem countedRow_one {w : ℕ} (hw : 1 < w) (i j : ℕ) :
    countedRow w i j ⟨1, hw⟩ = (i : ZMod Q) :=
  rfl

theorem countedRow_injective {w r k n : ℕ} (hw : 2 ≤ w) (hr : 2 ≤ r) (hk : k ≤ 2 ^ 63)
    (hn : n ≤ 3 ^ 16) :
    Function.Injective fun ij : Fin k × Fin n =>
      (List.ofFn (countedRow w ij.1 ij.2)).take r := by
  rintro ⟨i, j⟩ ⟨i', j'⟩ h
  have h' : (List.ofFn (countedRow w i j)).take r = (List.ofFn (countedRow w i' j')).take r := h
  have h0 := eq_of_take_ofFn_eq h' ⟨0, by omega⟩ (by show 0 < r; omega)
  have h1 := eq_of_take_ofFn_eq h' ⟨1, by omega⟩ (by show 1 < r; omega)
  rw [countedRow_zero, countedRow_zero] at h0
  rw [countedRow_one, countedRow_one] at h1
  have hj := natCast_inj_of_le (by have := j.isLt; omega) (by have := j'.isLt; omega) h0
  have hi := natCast_inj_of_le (by have := i.isLt; omega) (by have := i'.isLt; omega) h1
  have hj' : j.val = j'.val := by omega
  exact Prod.ext (Fin.ext hi) (Fin.ext hj')

theorem countedRow_ne_zero {w r n : ℕ} (hw : 0 < w) (hr : 0 < r) (hn : n ≤ 3 ^ 16) (i : ℕ)
    (j : Fin n) :
    (List.ofFn (countedRow w i j)).take r ≠
      (List.ofFn (fun _ => 0 : Fin w → ZMod Q)).take r := by
  intro h
  have h0 := eq_of_take_ofFn_eq h ⟨0, hw⟩ hr
  rw [countedRow_zero] at h0
  have hj := natCast_inj_of_le (b := 0) (by have := j.isLt; omega) (by norm_num)
    (h0.trans Nat.cast_zero.symm)
  omega

/-- The statement of `V1RCommitLowerAllMet` at five tags. -/
def V1RCommitLowerAllMetAt (T : V1Tags) : Prop :=
  ∀ (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (k n : ℕ), k ≤ 2 ^ 63 →
    n ≤ 3 ^ 16 →
    (∃ W : Fin k → Fin n → (rCompiled S T).fresh.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => (List.ofFn (W ij.1 ij.2)).take 12) ∧
      ∀ i j, (List.ofFn (W i j)).take 12 ≠
        (List.ofFn (fun _ => 0 : (rCompiled S T).fresh.Leaf)).take 12) ∧
    ∃ W : Fin k → Fin n → (rCompiled S T).acc.Leaf,
      Function.Injective (fun ij : Fin k × Fin n => W ij.1 ij.2) ∧
      ∀ i j, W i j ≠ fun _ => 0

theorem v1RCommitLowerAllMetAt (T : V1Tags) : V1RCommitLowerAllMetAt T := by
  intro S k n hk hn
  have hwf : 2 ≤ (rCompiled S T).fresh.width := by
    show 2 ≤ 65
    norm_num
  have hwa : 2 ≤ (rCompiled S T).acc.width := by
    show 2 ≤ 4
    norm_num
  refine ⟨⟨fun i j => countedRow _ i j, countedRow_injective hwf (by norm_num) hk hn,
    fun i j => countedRow_ne_zero (by omega) (by norm_num) hn i j⟩,
    fun i j => countedRow _ i j, fun ij ij' h => ?_, fun i j h => ?_⟩
  · exact countedRow_injective (r := 12) hwa (by norm_num) hk hn
      (congrArg (fun x : (rCompiled S T).acc.Leaf => (List.ofFn x).take 12) h)
  · exact countedRow_ne_zero (r := 12) (by omega) (by norm_num) hn i j
      (congrArg (fun x : (rCompiled S T).acc.Leaf => (List.ofFn x).take 12) h)

/-- **The hypotheses of `V1RCommitLowerAll` hold together for some words**: for every
`k ≤ 2^63` and every `n ≤ 3^16` there are `k` words of `n` rows of the fresh tree, and `k` of an
accumulator's tree, whose rows all differ in their first 12 elements and differ there from the
zero row. Row `j` of word `i` is `j + 1`, then `i`, then zeros (`countedRow`). So the bound of
`V1RCommitLowerAll` is a bound on some words at every such `k` and `n`, `k = 1` and `n = 3^16`
among them. The range `k ≤ 2^63` is what this witness covers and is below the `2^200` of
`V1RCommitLowerAll`. -/
def V1RCommitLowerAllMet : Prop :=
  AtDeployed fun _ _ T => V1RCommitLowerAllMetAt T

theorem v1RCommitLowerAllMet : V1RCommitLowerAllMet := fun _ _ =>
  v1RCommitLowerAllMetAt _

/-- The statement of `V1RCommitTight` at five tags, with no hypothesis on the tags. -/
def V1RCommitTightAt (T : V1Tags) : Prop :=
  ∀ (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) (k : ℕ), k ≤ 2 ^ 63 →
    (∃ W : Fin k → Fin (3 ^ 16) → (rCompiled S T).fresh.Leaf,
      Computes (k * 279803686) (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).fresh.commit O (rCompiled S T).freshHeight (W i)) ∧
      ∀ m, Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).fresh.commit O (rCompiled S T).freshHeight (W i)) →
          k * 279803686 ≤ m) ∧
    ∃ W : Fin k → Fin (3 ^ 16) → (rCompiled S T).acc.Leaf,
      Computes (k * 64570081) (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).acc.commit O (rCompiled S T).accHeight (W i)) ∧
      ∀ m, Computes m (fun (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) i =>
        (rCompiled S T).acc.commit O (rCompiled S T).accHeight (W i)) →
          k * 64570081 ≤ m

/-- `V1RCommitTightAt` holds at any five tags whose leaf and node tags differ in each tree. -/
theorem v1RCommitTightAt (T : V1Tags) (hf : T.freshLeaf ≠ T.freshNode)
    (ha : T.accLeaf ≠ T.accNode) : V1RCommitTightAt T := by
  intro S k hk
  have hk' : k ≤ 2 ^ 200 := hk.trans (Nat.pow_le_pow_right (by norm_num) (by norm_num))
  obtain ⟨⟨Wf, hWf, hpadf⟩, Wa, hWa, hpada⟩ :=
    v1RCommitLowerAllMetAt T S k (3 ^ 16) hk le_rfl
  have hlow := fun m => v1RCommitLowerAllAt T hf ha S k (3 ^ 16) m le_rfl hk'
  refine ⟨⟨Wf, ?_, fun m hm => ?_⟩, Wa, ?_, fun m hm => ?_⟩
  · have hup := Computes.pi (k := k) fun i =>
      (Computes.of _ ((rCompiled S T).fresh.queryBound_commitM (r := 12)
        (rCompiled S T).freshHeight (Wf i))).congr
          fun O => (rCompiled S T).fresh.run_commitM O _ _
    rwa [(v1RCommitZeroAt T S 0).2.2.1] at hup
  · have key := (hlow m).1 Wf hWf hpadf hm
    rwa [rCommitLowerAll_values.1.1] at key
  · have hup := Computes.pi (k := k) fun i =>
      (Computes.of _ ((rCompiled S T).acc.queryBound_commitM (r := 12)
        (rCompiled S T).accHeight (Wa i))).congr
          fun O => (rCompiled S T).acc.run_commitM O _ _
    rwa [(v1RCommitZeroAt T S 0).2.2.2] at hup
  · have key := (hlow m).2 Wa hWa hpada hm
    rwa [rCommitLowerAll_values.1.2] at key

/-- **The bound of `V1RCommitLowerAll` is met at `3^16` rows**: for every `k ≤ 2^63` there are
`k` words of `3^16` rows of the fresh tree whose commitments are computed within
`k · 279,803,686` calls and within no fewer, and `k` words of an accumulator's tree whose
commitments are computed within `k · 64,570,081` calls and within no fewer, at the certificate
tags of the parameter words. The words are those of `V1RCommitLowerAllMet`. The upper count is
`SpongeTree.commitM` once a word (`SpongeTree.queryBound_commitM`), and the lower is
`V1RCommitLowerAll`. Both are over computations that are right on every function on the
sponge's states with forward queries only. The equality is for words of `3^16` rows that meet
the hypotheses of `V1RCommitLowerAll`; below `3^16` rows `commitM` also hashes the nodes over
padding alone, which the lower bound does not count, and no theorem here says whether those
calls can be saved. -/
def V1RCommitTight : Prop :=
  AtDeployed fun _ _ T => V1RCommitTightAt T

theorem v1RCommitTight : V1RCommitTight := fun _ _ =>
  v1RCommitTightAt _
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))
    (fun h => absurd (certRoot_injective five_lt_modulus _ h) (by decide))

#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.card_capacity
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLower
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.card_room
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAllAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAll
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.rCommitLowerAll_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.rCommitReach
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitZeroAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitZero
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.eq_of_take_ofFn_eq
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.natCast_inj_of_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.countedRow_zero
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.countedRow_one
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.countedRow_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.countedRow_ne_zero
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAllMetAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAllMet
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitTightAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitTight

end ProtogaLattice.Tests.TwoSlotRCommitLower
