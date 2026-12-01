import NightstreamFPrime.Spec.Compression.Akita.Replay.Uniform30

/-! The setup hybrid of the page expansion for an event of the page streams (Akita revision
`d50f700`, `akita-types/src/proof/setup.rs`; ePrint 2026/1983, revision of 2026-11-23, the paragraph
"Setup" of the proof of Theorem 10.45, which Theorem 10.46 with (210) uses, and Lemma 10.20 (i) with
(168); `SECURITY_MODEL.md`, `[KECCAK]`, `[MSIS]`; `Replay/Prefix.lean` has `paged`). The paper
answers each query to the setup domain with its law given the setup vector. So the adversary reads
the streams, not only the vector.

- `streamsOf S e` is the page streams of the flat vector `S` with the index `e`. `paged_streamsOf`:
  the vector of these streams is `S`. `sum_streams`: for a uniform vector and a uniform index they
  have the law of uniform streams that each keep 4096 words or more.
- `paged_streams_le`: for independent uniform page streams, the probability of an event of the
  streams is at most its probability for `streamsOf` of a uniform vector and a uniform index plus,
  for each page, the chance of a short stream (the term `Δ_setup` of (210)).
- `streamsFinder list event solved` is the algorithm `B` of Akita Lemma 10.20 for an event of the
  streams that gives a solution for a view of their vector: it draws the index and tests the event
  for the streams of the vector. `event_streams`: the probability of the event for uniform streams
  is at most the sum over the instances of the list of the probability of `Setup.embedded` plus the
  term `Δ_setup`. `streams_of_each`, `streams_of_each_add`: the forms for a bound that holds for
  each family of streams.
- `breakFinder30`, `break30_paged`: the Module-SIS term and the term `Δ_setup` for the extractor of
  the tower of a row of `key30.aks`, for provers that read the streams.

Lean has no statement on the hardness of an instance and no bound on the running time of an
algorithm: the choice of `streamsOf` has no running time. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

section Law

variable {count pages : ℕ}

/-- A page stream that keeps `4096` words or more. -/
abbrev Long (count : ℕ) : Type :=
  {s : Fin count → Word // ¬ StreamFallback Setup.pageSize s}

variable (count) in
/-- The streams that keep `4096` words or more are the pairs of a page and an index of its fiber. -/
theorem long_equiv : ∃ law : (Fin Setup.pageSize → Zq) ×
      Fin (startCount wordCount count Setup.pageSize) ≃ Long count,
    ∀ x, Akita.Setup.expand (N := Setup.pageSize) (law x).val = x.1 := by
  have fiber : ∀ t : Fin Setup.pageSize → Zq,
      Nonempty (Fin (startCount wordCount count Setup.pageSize) ≃
        {g : Long count // Akita.Setup.expand (N := Setup.pageSize) g.val = t}) := fun t => by
    have whole : Fintype.card {g : Long count //
        Akita.Setup.expand (N := Setup.pageSize) g.val = t} =
        startCount wordCount count Setup.pageSize := by
      rw [← card_page (count := count) t, ← Fintype.card_subtype]
      exact Fintype.card_congr (Equiv.subtypeSubtypeEquivSubtypeInter
        (fun s : Fin count → Word => ¬ StreamFallback Setup.pageSize s)
        (fun s => Akita.Setup.expand (N := Setup.pageSize) s = t))
    exact ⟨(Fintype.equivFinOfCardEq whole).symm⟩
  refine ⟨(Equiv.sigmaEquivProd _ _).symm.trans ((Equiv.sigmaCongrRight fun t =>
    (fiber t).some).trans (Equiv.sigmaFiberEquiv fun g : Long count =>
      Akita.Setup.expand (N := Setup.pageSize) g.val)), fun x => ?_⟩
  exact ((fiber x.1).some x.2).property

variable (count pages) in
/-- The index of the streams of a flat vector: for each page, the place of its stream among the
streams of `count` words that keep `4096` words or more and expand to the page. -/
abbrev StreamIndex : Type := Fin pages → Fin (startCount wordCount count Setup.pageSize)

/-- An index exists: each page has a stream of `4096` words or more that expands to it. -/
theorem streamIndex_nonempty (enough : Setup.pageSize ≤ count) :
    Nonempty (StreamIndex count pages) :=
  ⟨fun _ => ⟨0, startCount_pos (by decide) count Setup.pageSize enough⟩⟩

/-- The streams of a flat vector with an index: `paged` of them is the vector. -/
noncomputable def streamsOf (S : Fin (pages * Setup.pageSize) → Zq) (e : StreamIndex count pages) :
    Fin pages → Fin count → Word :=
  fun j => ((long_equiv count).choose (((flatten pages Setup.pageSize).symm S) j, e j)).val

/-- `streamsOf` inverts `paged`. -/
theorem paged_streamsOf (S : Fin (pages * Setup.pageSize) → Zq) (e : StreamIndex count pages) :
    paged (streamsOf S e) = S := by
  show flatten _ _ (fun j => Akita.Setup.expand (streamsOf S e j)) = S
  rw [show (fun j => Akita.Setup.expand (N := Setup.pageSize) (streamsOf S e j)) =
    (flatten pages Setup.pageSize).symm S from funext fun j => (long_equiv count).choose_spec _]
  exact Equiv.apply_symm_apply _ _

/-- The streams that each keep `4096` words or more are the pairs of a flat vector and an index: for
a uniform vector and a uniform index, `streamsOf` has their law. -/
theorem sum_streams (value : (Fin pages → Fin count → Word) → ℝ) :
    ∑ streams : Fin pages → Fin count → Word,
        (if ∃ j, StreamFallback Setup.pageSize (streams j) then 0 else value streams) =
      ∑ S : Fin (pages * Setup.pageSize) → Zq, ∑ e : StreamIndex count pages,
        value (streamsOf S e) := by
  have long : ∑ streams : Fin pages → Fin count → Word,
      (if ∃ j, StreamFallback Setup.pageSize (streams j) then 0 else value streams) =
      ∑ g : Fin pages → Long count, value fun j => (g j).val := by
    have turned : ∀ streams : Fin pages → Fin count → Word,
        (if ∃ j, StreamFallback Setup.pageSize (streams j) then 0 else value streams) =
          if ∀ j, ¬ StreamFallback Setup.pageSize (streams j) then value streams else 0 := by
      intro streams
      by_cases bad : ∃ j, StreamFallback Setup.pageSize (streams j)
      · rw [ite_eq_left bad, ite_eq_right fun all => all bad.choose bad.choose_spec]
      · rw [ite_eq_right bad, ite_eq_left fun j short => bad ⟨j, short⟩]
    rw [Finset.sum_congr rfl fun streams _ => turned streams, ← Finset.sum_filter,
      Finset.sum_subtype (p := fun streams : Fin pages → Fin count → Word =>
        ∀ j, ¬ StreamFallback Setup.pageSize (streams j)) _ (fun _ => by simp) value]
    exact Fintype.sum_equiv (Equiv.subtypePiEquivPi (β := fun _ : Fin pages => Fin count → Word)
      (p := fun _ s => ¬ StreamFallback Setup.pageSize s)) _ _ fun _ => rfl
  rw [long, ← (Equiv.piCongrRight fun _ : Fin pages => (long_equiv count).choose).sum_comp
      (fun g : Fin pages → Long count => value fun j => (g j).val),
    ← (Equiv.arrowProdEquivProdArrow (Fin pages) (fun _ => Fin Setup.pageSize → Zq)
      (fun _ => Fin (startCount wordCount count Setup.pageSize))).symm.sum_comp,
    Fintype.sum_prod_type, ← (flatten pages Setup.pageSize).symm.sum_comp]
  rfl

/-- The setup hybrid of the code for an event of the streams: the streams of a uniform vector with
a uniform index have the law of the streams, but for the chance of a short stream. -/
theorem paged_streams_le (enough : Setup.pageSize ≤ count)
    (event : (Fin pages → Fin count → Word) → Prop) :
    𝔼 streams : Fin pages → Fin count → Word, (if event streams then (1 : ℝ) else 0) ≤
      (𝔼 S : Fin (pages * Setup.pageSize) → Zq, 𝔼 e : StreamIndex count pages,
        if event (streamsOf S e) then (1 : ℝ) else 0) +
        pages * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  have positive : (0 : ℝ) < Fintype.card (Fin pages → Fin count → Word) := by
    exact_mod_cast Fintype.card_pos
  have split : ∀ streams : Fin pages → Fin count → Word,
      (if event streams then (1 : ℝ) else 0) ≤
        (if ∃ j, StreamFallback Setup.pageSize (streams j) then 0
          else if event streams then (1 : ℝ) else 0) +
          ∑ j, if StreamFallback Setup.pageSize (streams j) then 1 else 0 := by
    intro streams
    have each : 0 ≤ ∑ j, (if StreamFallback Setup.pageSize (streams j) then (1 : ℝ) else 0) :=
      Finset.sum_nonneg fun j _ => by split <;> norm_num
    by_cases bad : ∃ j, StreamFallback Setup.pageSize (streams j)
    · obtain ⟨j, short⟩ := bad
      rw [ite_eq_left (show ∃ k, StreamFallback Setup.pageSize (streams k) from ⟨j, short⟩),
        zero_add]
      have one : (1 : ℝ) ≤ ∑ k, if StreamFallback Setup.pageSize (streams k) then 1 else 0 :=
        (show (1 : ℝ) = if StreamFallback Setup.pageSize (streams j) then 1 else 0 by
          rw [ite_eq_left short]).le.trans (Finset.single_le_sum (f := fun k =>
            if StreamFallback Setup.pageSize (streams k) then (1 : ℝ) else 0)
            (fun k _ => by split <;> norm_num) (Finset.mem_univ j))
      split <;> linarith
    · rw [ite_eq_right bad]
      linarith
  have kept := sum_streams (count := count) (pages := pages)
    fun streams => if event streams then (1 : ℝ) else 0
  have total := sum_streams (count := count) (pages := pages) fun _ => (1 : ℝ)
  have chance := streamFallback_chance_le (bound := wordCount) (count := count)
    (degree := Setup.pageSize) fieldModulus_le (by decide) enough
  have chanceReal : ((Finset.univ.filter (StreamFallback Setup.pageSize (count := count)
      (bound := wordCount))).card : ℝ) / Fintype.card (Fin count → Word) ≤
      (count.choose (count - Setup.pageSize + 1) : ℝ) *
        ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
        (wordCount : ℝ) ^ (count - Setup.pageSize + 1) := by
    have cast := (Rat.cast_le (K := ℝ)).mpr chance
    simp only [Rat.cast_div, Rat.cast_mul, Rat.cast_pow, Rat.cast_natCast] at cast
    exact cast
  refine (Finset.expect_le_expect fun streams _ => split streams).trans ?_
  rw [Finset.expect_add_distrib]
  refine add_le_add ?_ ?_
  · rw [Finset.expect_eq_sum_div_card, kept, Finset.card_univ]
    rcases isEmpty_or_nonempty (StreamIndex count pages) with empty | inhabited
    · rw [Finset.sum_eq_zero fun S _ => by rw [Finset.univ_eq_empty, Finset.sum_empty], zero_div]
      exact Finset.expect_nonneg fun S _ => Finset.expect_nonneg fun e _ => by split <;> norm_num
    · have fewer : (Fintype.card (Fin (pages * Setup.pageSize) → Zq) : ℝ) *
          Fintype.card (StreamIndex count pages) ≤ Fintype.card (Fin pages → Fin count → Word) := by
        have ones : ∑ _S : Fin (pages * Setup.pageSize) → Zq,
            ∑ _e : StreamIndex count pages, (1 : ℝ) =
            Fintype.card (Fin (pages * Setup.pageSize) → Zq) *
              Fintype.card (StreamIndex count pages) := by
          simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
        have all : ∑ _streams : Fin pages → Fin count → Word, (1 : ℝ) =
            Fintype.card (Fin pages → Fin count → Word) := by simp
        rw [← ones, ← total, ← all]
        exact Finset.sum_le_sum fun streams _ => by split <;> norm_num
      have cells : (0 : ℝ) < Fintype.card (Fin (pages * Setup.pageSize) → Zq) := by
        exact_mod_cast Fintype.card_pos
      have rest : (0 : ℝ) < Fintype.card (StreamIndex count pages) := by
        exact_mod_cast Fintype.card_pos
      have nonnegative : (0 : ℝ) ≤ ∑ S : Fin (pages * Setup.pageSize) → Zq,
          ∑ e : StreamIndex count pages, if event (streamsOf S e) then (1 : ℝ) else 0 :=
        Finset.sum_nonneg fun S _ => Finset.sum_nonneg fun e _ => by split <;> norm_num
      simp only [Finset.expect_eq_sum_div_card, Finset.card_univ, ← Finset.sum_div]
      rw [div_div, div_le_div_iff₀ positive (mul_pos rest cells), mul_comm (Fintype.card
        (StreamIndex count pages) : ℝ)]
      exact mul_le_mul_of_nonneg_left fewer nonnegative
  · calc 𝔼 streams : Fin pages → Fin count → Word, ∑ j, (if StreamFallback Setup.pageSize
            (streams j) then (1 : ℝ) else 0)
        = ∑ j : Fin pages, ((Finset.univ.filter fun streams : Fin pages → Fin count → Word =>
            StreamFallback Setup.pageSize (streams j)).card : ℝ) /
            Fintype.card (Fin pages → Fin count → Word) := by
          rw [Finset.expect_sum_comm]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.expect_eq_sum_div_card, Finset.card_univ, ← Finset.sum_filter,
            Finset.sum_const, nsmul_eq_mul, mul_one]
      _ ≤ ∑ _j : Fin pages, (count.choose (count - Setup.pageSize + 1) : ℝ) *
            ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
            (wordCount : ℝ) ^ (count - Setup.pageSize + 1) :=
          Finset.sum_le_sum fun j _ => (short_fraction j).le.trans chanceReal
      _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

end Law

section Finder

variable {count pages : ℕ} {Aux : Type} (list : List Akita.Setup.Instance)

/-- The algorithm `B` of Akita Lemma 10.20 for an event of the page streams that gives a solution
for a view of their flat vector. Its inputs are the flat vector `S`, an index of its streams and
the auxiliary data. When the event holds for the streams `streamsOf S` of the index, it returns an
instance of the list and a solution of Module-SIS for its view of `S`. -/
noncomputable def streamsFinder (event : (Fin pages → Fin count → Word) → Aux → Prop)
    (solved : ∀ streams aux, event streams aux → Akita.Setup.Solved list (paged streams)) :
    Akita.Setup.Finder list.get (pages * Setup.pageSize) (StreamIndex count pages × Aux) :=
  Akita.Setup.finderOf list (fun S x => event (streamsOf S x.1) x.2)
    fun S x holds => paged_streamsOf S x.1 ▸ solved _ _ holds

variable [Fintype Aux]

/-- Akita Lemma 10.20 (i), (168), with the term `Δ_setup` of (210), for an event of the page
streams: for independent uniform streams and uniform auxiliary data, the probability of the event
is at most the sum over the instances `I` of the list of `Adv_I(B_I)` for `streamsFinder`, plus for
each page the chance `C(count, t)·(59/2^64)^t` of a short stream, `t = count − 4096 + 1`. -/
theorem event_streams (enough : Setup.pageSize ≤ count)
    (fits : ∀ i, (list.get i).size ≤ pages * Setup.pageSize)
    (event : (Fin pages → Fin count → Word) → Aux → Prop)
    (solved : ∀ streams aux, event streams aux → Akita.Setup.Solved list (paged streams)) :
    𝔼 streams : Fin pages → Fin count → Word, 𝔼 aux : Aux,
        (if event streams aux then (1 : ℝ) else 0) ≤
      (∑ i, 𝔼 M : Matrix (Fin (list.get i).rows) (Fin (list.get i).cols)
          (Rq (list.get i).degree),
        𝔼 coins : (Fin (pages * Setup.pageSize) → Zq) × (StreamIndex count pages × Aux),
            if (Akita.Setup.embedded fits (streamsFinder list event solved) i M coins).isSome
            then (1 : ℝ) else 0) +
        pages * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  unfold streamsFinder
  rw [← Akita.Setup.event_setup list fits (fun S (x : StreamIndex count pages × Aux) =>
    event (streamsOf S x.1) x.2) (fun S x holds => paged_streamsOf S x.1 ▸ solved _ _ holds)]
  have swap : ∀ S : Fin (pages * Setup.pageSize) → Zq,
      𝔼 x : StreamIndex count pages × Aux, (if event (streamsOf S x.1) x.2 then (1 : ℝ) else 0) =
        𝔼 aux : Aux, 𝔼 e : StreamIndex count pages,
          if event (streamsOf S e) aux then (1 : ℝ) else 0 := fun S => by
    rw [Finset.expect_comm, ← Finset.univ_product_univ, Finset.expect_product]
  rw [Finset.expect_comm, Finset.expect_congr rfl fun S _ => swap S, Finset.expect_comm
    (s := (Finset.univ : Finset (Fin (pages * Setup.pageSize) → Zq)))]
  rcases isEmpty_or_nonempty Aux with empty | inhabited
  · rw [Finset.univ_eq_empty, Finset.expect_empty, Finset.expect_empty, zero_add]
    positivity
  · refine (Finset.expect_le_expect fun aux _ => paged_streams_le enough fun streams =>
      event streams aux).trans (le_of_eq ?_)
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]

/-- The form for uniform page streams of a bound that holds for each family of streams, with the
term of Module-SIS as the sum of the advantages: the statement and the adversary read the
streams. -/
theorem streams_of_each (enough : Setup.pageSize ≤ count)
    (fits : ∀ i, (list.get i).size ≤ pages * Setup.pageSize)
    (event : (Fin pages → Fin count → Word) → Aux → Prop)
    (solved : ∀ streams aux, event streams aux → Akita.Setup.Solved list (paged streams))
    {X P : (Fin pages → Fin count → Word) → ℝ} {c : ℝ}
    (each : ∀ streams, X streams ≤ P streams + c +
      𝔼 aux, if event streams aux then (1 : ℝ) else 0) :
    𝔼 streams, X streams ≤ (𝔼 streams, P streams) + c +
      (∑ i, 𝔼 M : Matrix (Fin (list.get i).rows) (Fin (list.get i).cols)
          (Rq (list.get i).degree),
        𝔼 coins : (Fin (pages * Setup.pageSize) → Zq) × (StreamIndex count pages × Aux),
            if (Akita.Setup.embedded fits (streamsFinder list event solved) i M coins).isSome
            then (1 : ℝ) else 0) +
      pages * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  refine (Finset.expect_le_expect fun streams _ => each streams).trans ?_
  rw [Finset.expect_add_distrib, Finset.expect_add_distrib,
    Finset.expect_const Finset.univ_nonempty, add_assoc (_ + c)]
  exact add_le_add le_rfl (event_streams list enough fits event solved)

/-- `streams_of_each` for a bound with a term `d` after the term of Module-SIS. -/
theorem streams_of_each_add (enough : Setup.pageSize ≤ count)
    (fits : ∀ i, (list.get i).size ≤ pages * Setup.pageSize)
    (event : (Fin pages → Fin count → Word) → Aux → Prop)
    (solved : ∀ streams aux, event streams aux → Akita.Setup.Solved list (paged streams))
    {X P B : (Fin pages → Fin count → Word) → ℝ} {c d : ℝ}
    (each : ∀ streams, X streams ≤ P streams + (c + B streams + d))
    (term : ∀ streams, B streams = 𝔼 aux, if event streams aux then (1 : ℝ) else 0) :
    𝔼 streams, X streams ≤ (𝔼 streams, P streams) + (c +
      (∑ i, 𝔼 M : Matrix (Fin (list.get i).rows) (Fin (list.get i).cols)
          (Rq (list.get i).degree),
        𝔼 coins : (Fin (pages * Setup.pageSize) → Zq) × (StreamIndex count pages × Aux),
            if (Akita.Setup.embedded fits (streamsFinder list event solved) i M coins).isSome
            then (1 : ℝ) else 0) + d) +
      pages * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  have step := streams_of_each list enough fits event solved (X := X) (P := P) (c := c + d)
    fun streams => by
      rw [← term streams]
      linarith [each streams]
  linarith

end Finder

section Pages

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total count : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : Public) {Aux : Type}

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- `finder30` for a family of provers that reads the page streams: the algorithm `B` of Akita
Lemma 10.20 for the tower of a row of `key30.aks`. Its coins are an index of the streams of the
vector, the data `Aux` of the prover, the table of the oracle and the tape of the extractor. -/
noncomputable def breakFinder30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (apart : blocks.Apart) (inside : 586 < total)
    (prover : (Fin 2048 → Fin count → Word) → Aux → OracleComp Addr Reply (ℕ → Key30.Wire r E))
    (budget : ℕ) :
    Akita.Setup.Finder (Key30.views r).get (2048 * Setup.pageSize) (StreamIndex count 2048 ×
      (Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total)) :=
  streamsFinder (Key30.views r)
    (fun streams aux => ∃ broken,
      Checkpoint.extract (blocks.body (E := E) member (pub.withVector (paged streams)) total)
        (prover streams aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken))
    fun streams aux found => tower30_solved_vector member blocks pub layout apart inside
      pages30_large (paged streams) (prover streams aux.1) budget aux.2.1 aux.2.2
      found.choose_spec

/-- The Module-SIS term and the term `Δ_setup` of Akita Theorem 10.46, (210), for a row of
`key30.aks` and the page expansion of the code. The flat setup vector is `paged streams` for 2048
independent uniform streams of `count ≥ 4096` words of 64 bits, one for each page, with the exact
rejection of the code. The prover reads the streams. The probability that the extractor of
`Key30.Tower.body` returns a witness of `R_bind` is at most the sum over the 54 views of the row of
`Adv_I(B_I)` for `breakFinder30` plus `2048·C(count, t)·(59/2^64)^t`, `t = count − 4096 + 1`. -/
theorem break30_paged [Fintype Aux] {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) (apart : blocks.Apart) (inside : 586 < total)
    (enough : Setup.pageSize ≤ count)
    (prover : (Fin 2048 → Fin count → Word) → Aux → OracleComp Addr Reply (ℕ → Key30.Wire r E))
    (budget : ℕ) :
    𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 aux : Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if ∃ broken, Checkpoint.extract
            (blocks.body (E := E) member (pub.withVector (paged streams)) total)
            (prover streams aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken)
          then (1 : ℝ) else 0) ≤
      (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin (2048 * Setup.pageSize) → Zq) × (StreamIndex count 2048 ×
            (Aux × (Addr → Reply) × Tape Addr (Option Coord) (CodeSlot E) budget total)),
          if (Akita.Setup.embedded (Key30.views_fits member pages30_large)
            (breakFinder30 (E := E) member blocks pub layout apart inside prover budget) i M
            coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) :=
  event_streams (Key30.views r) enough (Key30.views_fits member pages30_large) _ _

end Pages

end NightstreamFPrime.Spec.Compression.Akita.Replay
