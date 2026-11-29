import NightstreamFPrime.Spec.Compression.Akita.Replay.Break30

/-! The Module-SIS term of the extractor of a row of `key30.aks` for a uniform flat setup vector
(Akita revision `d50f700`, `akita-types/src/proof/setup.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 4.3 with (35) and (36), Lemma 10.20 (i) with (168), and Theorem 10.46 with
(210); `SECURITY_MODEL.md`, `[MSIS]`; `Setup.lean` has `Setup.shared_setup_eq`, and
`Replay/Prefix.lean` has `paged_le`).

- `Setup.Solved.congr`: `Setup.Solved` reads the vector only through the views of the list.
- `Setup.finderOf list event solved` is the algorithm `B` of Akita Lemma 10.20 for an event that
  gives a solution for a view of the list: it returns an instance and a solution when the event
  holds. `Setup.event_setup`: the probability of the event for a uniform vector is the sum over
  the instances of the list of the probability of `Setup.embedded` for a uniform matrix.
- `Public.withVector pub S` is the public input with the setup array of the vector `S`. The
  replay `runProof` reads each setup prefix from this array, not from the seed.
- `tower30_solved_vector`: a witness of `R_bind` from the extractor of the tower `tower30` of
  `pub.withVector S` gives a solution of Module-SIS for a view of `S`.
- `finder30`, `break30_uniform`: for a uniform vector `S` of `2^23` cells or more and each family
  of provers, the probability that the extractor returns a witness of `R_bind` is the sum over
  the 54 views of the row of the probability of `Setup.embedded` for a uniform matrix: the terms
  `Adv_I(B_I)` of (210).
- `paged_expect_le`, `break30_paged`: the same probability for the vector of the code of 2048
  independent uniform page streams is at most this sum plus 2048 times the chance of a short
  stream: the term `Δ_setup` of (210) for the page expansion.

Lean has no statement on the hardness of an instance and no bound on the running time of an
algorithm. The byte verifier `verifyProof` reads the setup from the seed only, so these
statements are about the extractor of the tower for the vector `S`, for each prover. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

namespace Setup

open scoped BigOperators

attribute [local instance low] Classical.propDecidable

variable {N N' : ℕ} {Aux : Type} (list : List Instance)

/-- `Solved` reads the flat vector only through the views of the instances of the list. -/
theorem Solved.congr {S : Fin N → Zq} {S' : Fin N' → Zq}
    (same : ∀ I ∈ list, view I S = view I S') (solved : Solved list S) : Solved list S' := by
  obtain ⟨I, member, z⟩ := solved
  exact ⟨I, member, same I member ▸ z⟩

/-- The algorithm `B` of Akita Lemma 10.20 for an event that gives a solution for a view of the
list: when the event holds for the vector `S` and the auxiliary data, it returns an instance of
the list and a solution of Module-SIS for its view of `S`. -/
noncomputable def finderOf (event : (Fin N → Zq) → Aux → Prop)
    (solved : ∀ S aux, event S aux → Solved list S) : Finder list.get N Aux := fun S aux =>
  if holds : event S aux then
    some ⟨Classical.choose ((solved_iff list S).mp (solved S aux holds)),
      Classical.choice (Classical.choose_spec ((solved_iff list S).mp (solved S aux holds)))⟩
  else none

theorem finderOf_isSome (event : (Fin N → Zq) → Aux → Prop)
    (solved : ∀ S aux, event S aux → Solved list S) (S : Fin N → Zq) (aux : Aux) :
    (finderOf list event solved S aux).isSome ↔ event S aux := by
  by_cases holds : event S aux
  · simp [finderOf, holds]
  · simp [finderOf, holds]

/-- Akita Lemma 10.20 (i), (168), for an event that gives a solution for a view of the list: for
a uniform flat vector `S` and uniform auxiliary data that are independent of `S`, the probability
of the event is the sum over the instances `I` of the list of `Adv_I(B_I)`, the probability that
`Setup.embedded` of `finderOf` returns a solution for a uniform matrix of the instance. -/
theorem event_setup [Fintype Aux] (fits : ∀ i, (list.get i).size ≤ N)
    (event : (Fin N → Zq) → Aux → Prop) (solved : ∀ S aux, event S aux → Solved list S) :
    𝔼 S : Fin N → Zq, 𝔼 aux : Aux, (if event S aux then (1 : ℝ) else 0) =
      ∑ i, 𝔼 M : Matrix (Fin (list.get i).rows) (Fin (list.get i).cols) (Rq (list.get i).degree),
        𝔼 coins : (Fin N → Zq) × Aux,
          if (embedded fits (finderOf list event solved) i M coins).isSome then (1 : ℝ)
          else 0 := by
  rw [← shared_setup_eq fits (finderOf list event solved)]
  refine Finset.expect_congr rfl fun S _ => Finset.expect_congr rfl fun aux _ => ?_
  by_cases holds : event S aux
  · rw [ite_eq_left holds, ite_eq_left ((finderOf_isSome list event solved S aux).mpr holds)]
  · rw [ite_eq_right holds,
      ite_eq_right fun found => holds ((finderOf_isSome list event solved S aux).mp found)]

end Setup

namespace Replay

open scoped BigOperators
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replayer

attribute [local instance low] Classical.propDecidable

section Vector

variable {N : ℕ}

/-- The public input with the setup array of the flat vector `S`: the replay reads each setup
prefix of at most `N` elements from this array, not from the seed (`Public.setupFor`). -/
def Public.withVector (pub : Public) (S : Fin N → Zq) : Public :=
  { pub with setup := Array.ofFn fun p => Fq.ofNat (S p).val }

theorem size_withVector (pub : Public) (S : Fin N → Zq) : (pub.withVector S).setup.size = N :=
  Array.size_ofFn

/-- An element of the setup array of `pub.withVector S` is the entry of `S`. -/
theorem get_withVector (pub : Public) (S : Fin N → Zq) {p : ℕ} (small : p < N) :
    (Poly.get (pub.withVector S).setup p).toZq = S ⟨p, small⟩ := by
  show ((Array.ofFn fun p => Fq.ofNat (S p).val).getD p Fq.zero).toZq = _
  rw [Array.getD_eq_getD_getElem?,
    Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; exact small), Option.getD_some,
    Array.getElem_ofFn, Fq.toZq_ofNat, ZMod.natCast_zmod_val]

variable {r : Key30.Row}

/-- A cell of `prefix30` of `pub.withVector S` is the cell of `S`. -/
theorem cell_withVector (member : r ∈ Key30.rows) (pub : Public)
    (large : 2 ^ Key30.setupVars ≤ N) (S : Fin N → Zq) {p : ℕ}
    (small : p < 2 ^ Key30.setupVars) :
    Akita.Setup.cell (prefix30 r (pub.withVector S)) p = Akita.Setup.cell S p := by
  have inside : p < N := lt_of_lt_of_le small large
  rw [cell_prefix30 member _ small]
  unfold wide30 Akita.Setup.cell
  rw [setupFor_get _ (large.trans_eq (size_withVector pub S).symm) small, get_withVector pub S inside,
    dite_eq_left inside]

end Vector

section Uniform

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total N : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : Public)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- A witness of `R_bind` from the extractor of `Key30.Tower.body` for the tower `tower30` of
`pub.withVector S`, for each prover, gives a solution of Module-SIS for the view `M_I(S)` of the
vector `S` itself of one of the 54 instances of `Key30.views r` (Akita Lemma 10.20 with (35)).
`layout`: the layout of the row. `large`: the vector has the `2^23` cells of the setup prefix. -/
theorem tower30_solved_vector {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (apart : blocks.Apart) (inside : 586 < total) (kept : Common.Kept)
    (large : 2 ^ Key30.setupVars ≤ N) (S : Fin N → Zq)
    (prover : OracleComp Addr Reply (ℕ → Key30.Wire r E)) (budget : ℕ) (table : Addr → Reply)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) {broken : _}
    (result : Checkpoint.extract (blocks.body (E := E) member (pub.withVector S) total) prover
      budget table tape = some (Sum.inr broken)) :
    Akita.Setup.Solved (Key30.views r) S :=
  Akita.Setup.Solved.congr _
    (fun I listed => Akita.Setup.view_congr I fun _ small =>
      cell_withVector member pub large S
        (lt_of_lt_of_le small ((Key30.views_fit r member).1 I listed)))
    (tower30_solved member blocks (pub.withVector S) apart inside kept
      (coherent30_of_setup member _ layout (large.trans_eq (size_withVector pub S).symm)) prover
      budget table tape result)

variable {Aux : Type}

/-- The algorithm `B` of Akita Lemma 10.20 for the tower of a row of `key30.aks`. Its inputs are
the flat setup vector `S` and the auxiliary data: the data `Aux` of the prover, the table of the
oracle and the tape of the extractor. It runs the extractor of `Key30.Tower.body` for the tower
`tower30` of `pub.withVector S` on the prover `prover S aux`. When the extractor returns a
witness of `R_bind`, it returns an instance of `Key30.views r` and a solution of Module-SIS for
its view of `S` (`tower30_solved_vector`). -/
noncomputable def finder30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (apart : blocks.Apart) (inside : 586 < total) (kept : Common.Kept)
    (large : 2 ^ Key30.setupVars ≤ N)
    (prover : (Fin N → Zq) → Aux → OracleComp Addr Reply (ℕ → Key30.Wire r E)) (budget : ℕ) :
    Akita.Setup.Finder (Key30.views r).get N
      (Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total) :=
  Akita.Setup.finderOf (Key30.views r)
    (fun S aux => ∃ broken,
      Checkpoint.extract (blocks.body (E := E) member (pub.withVector S) total) (prover S aux.1)
        budget aux.2.1 aux.2.2 = some (Sum.inr broken))
    fun S aux found => tower30_solved_vector member blocks pub layout apart inside kept large S
      (prover S aux.1) budget aux.2.1 aux.2.2 found.choose_spec

/-- The Module-SIS term of Akita Theorem 10.46, (210), for a row of `key30.aks` and a uniform flat
setup vector (Akita Lemma 10.20 (i), (168), with equality). `S` is a uniform vector of `N` cells,
`2^23 ≤ N`, and the replay reads it as the setup array of `pub.withVector S`. `prover S aux` is a
prover for each vector and each auxiliary data `aux` of a finite type `Aux`. The table of the
oracle and the tape of the extractor are uniform and independent of `S`. The probability that the
extractor of `Key30.Tower.body` returns a witness of `R_bind` is the sum over the 54 views `I` of
the row of `Adv_I(B_I)`: the probability that `Setup.embedded` of `finder30` returns a solution
of Module-SIS for a uniform matrix of the view. With `Key30.views_covered` each view is below one
of the 18 instances of `Key30.instances`. -/
theorem break30_uniform [Fintype Aux] {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) (apart : blocks.Apart) (inside : 586 < total)
    (kept : Common.Kept) (large : 2 ^ Key30.setupVars ≤ N)
    (prover : (Fin N → Zq) → Aux → OracleComp Addr Reply (ℕ → Key30.Wire r E)) (budget : ℕ) :
    𝔼 S : Fin N → Zq,
        𝔼 aux : Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if ∃ broken, Checkpoint.extract (blocks.body (E := E) member (pub.withVector S) total)
            (prover S aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken)
          then (1 : ℝ) else 0) =
      ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin N → Zq) ×
            (Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total),
          if (Akita.Setup.embedded (Key30.views_fits member large)
            (finder30 (E := E) member blocks pub layout apart inside kept large prover budget)
            i M coins).isSome then (1 : ℝ) else 0 :=
  Akita.Setup.event_setup (Key30.views r) (Key30.views_fits member large) _ _

end Uniform

section Paged

variable {pages count : ℕ} {Aux : Type} [Fintype Aux]

/-- `paged_le` with auxiliary data: for independent uniform streams of `count` words for each
page and uniform auxiliary data, the probability of an event of the flat vector of the code and
the data is at most its probability for a uniform flat vector plus, for each page, the chance
`C(count, r)·(59/2^64)^r` of a short stream, `r = count − 4096 + 1`. -/
theorem paged_expect_le (enough : Setup.pageSize ≤ count)
    (event : (Fin (pages * Setup.pageSize) → Zq) → Aux → Prop) :
    𝔼 streams : Fin pages → Fin count → Word, 𝔼 aux : Aux,
        (if event (paged streams) aux then (1 : ℝ) else 0) ≤
      (𝔼 S : Fin (pages * Setup.pageSize) → Zq, 𝔼 aux : Aux,
        if event S aux then (1 : ℝ) else 0) +
        pages * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  rw [Finset.expect_comm, Finset.expect_comm (s := (Finset.univ :
    Finset (Fin (pages * Setup.pageSize) → Zq)))]
  rcases isEmpty_or_nonempty Aux with empty | inhabited
  · rw [Finset.univ_eq_empty, Finset.expect_empty, Finset.expect_empty, zero_add]
    exact mul_nonneg (Nat.cast_nonneg _) (div_nonneg (mul_nonneg (Nat.cast_nonneg _)
      (pow_nonneg (Nat.cast_nonneg _) _)) (pow_nonneg (Nat.cast_nonneg _) _))
  · refine (Finset.expect_le_expect fun aux _ => paged_le enough fun S => event S aux).trans
      (le_of_eq ?_)
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]

end Paged

section Pages

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total count : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : Public) {Aux : Type}

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The `2^23` cells of the setup prefix are the 2048 pages of 4096 elements of the code. -/
theorem pages30_large : 2 ^ Key30.setupVars ≤ 2048 * Setup.pageSize := by decide

/-- The Module-SIS term and the term `Δ_setup` of Akita Theorem 10.46, (210), for a row of
`key30.aks` and the page expansion of the code. The flat setup vector is `paged streams` for 2048
independent uniform streams of `count ≥ 4096` words of 64 bits, one for each page, with the exact
rejection of the code. The probability that the extractor of `Key30.Tower.body` returns a witness
of `R_bind` is at most the sum over the 54 views of the row of `Adv_I(B_I)` (`break30_uniform`)
plus `2048·C(count, r)·(59/2^64)^r`, `r = count − 4096 + 1`. -/
theorem break30_paged [Fintype Aux] {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) (apart : blocks.Apart) (inside : 586 < total)
    (kept : Common.Kept) (enough : Setup.pageSize ≤ count)
    (prover : (Fin (2048 * Setup.pageSize) → Zq) → Aux →
      OracleComp Addr Reply (ℕ → Key30.Wire r E)) (budget : ℕ) :
    𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 aux : Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if ∃ broken, Checkpoint.extract
            (blocks.body (E := E) member (pub.withVector (paged streams)) total)
            (prover (paged streams) aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken)
          then (1 : ℝ) else 0) ≤
      (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin (2048 * Setup.pageSize) → Zq) ×
            (Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total),
          if (Akita.Setup.embedded (Key30.views_fits member pages30_large)
            (finder30 (E := E) member blocks pub layout apart inside kept pages30_large prover
              budget) i M coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  have step := paged_expect_le (pages := 2048) (count := count)
    (Aux := Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total) enough
    fun S aux => ∃ broken,
      Checkpoint.extract (blocks.body (E := E) member (pub.withVector S) total) (prover S aux.1)
        budget aux.2.1 aux.2.2 = some (Sum.inr broken)
  rw [break30_uniform (E := E) member blocks pub layout apart inside kept pages30_large prover
    budget] at step
  exact step

end Pages

end Replay

end NightstreamFPrime.Spec.Compression.Akita
