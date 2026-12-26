import ProtogaLattice.Proofs.Transcript.HashTree.RootLower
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
* `V1RCommitZero`: the commitment to the zero word of any length is computed within 22 calls in
  the fresh tree and 17 in an accumulator's tree, against the 279,803,686 and 64,570,081 of
  `rCommitCalls`.

What this leaves. The lower bound is for commitments whose rows all differ in their first 12
elements, a hypothesis on the words and not a property of every run: `V1RCommitZero` shows that
the count of `rCommitCalls` is no lower bound without one. It counts one call a row: the later
calls of a row's hash and the nodes' calls are not in it, so it is `2^25` against the
344,373,767 of `rCommitCalls` for the two commitments of a certificate. No theorem here bounds
the calls of a computation whose claim the final verifier accepts on a share of the
permutations.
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

theorem v1RCommitLower : V1RCommitLower := fun params _ =>
  v1RCommitLowerAt _
    (fun h => absurd (certRoot_injective five_lt_modulus params h) (by decide))
    (fun h => absurd (certRoot_injective five_lt_modulus params h) (by decide))

/-- Within `2^64` calls a computation of the kind of `V1RCommitLower`, right on every function
and with forward queries only, returns at most `2^39` commitments to words of `2^25` rows that
all differ in their first 12 elements: `k · 2^25 ≤ 2^64` gives `k ≤ 2^39`. This is that
arithmetic and no bound on an adversary of `V1RIdealSound`. -/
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

#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.card_capacity
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLowerAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitLower
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.rCommitReach
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitZeroAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRCommitLower.v1RCommitZero

end ProtogaLattice.Tests.TwoSlotRCommitLower
