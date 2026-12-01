import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedCount

/-! The digest term of the joint recording prover of the interleaved adversary of the join of the
byte verifier with the final verifier over `crates/ns-compress/artifacts/key30.aks` (`SPEC.md`
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47 with (213);
`SECURITY_MODEL.md`, `[KECCAK]`).

The public input of the byte verifier is a function of the output of the interleaved adversary, so
the digest positions of a sponge key are not a fixed function of the key: they are the positions of
the public input of the entry of the session oracle in the record of the digest queries before the
key.

- `histPositions`, `blocked`, `Escaped`: the digest positions of each query for the record before
  it, and the event that the answer of a first digest query is an earlier answer or such a
  position. `escaped_le`: for a uniform digest function, its probability is at most `Q_o·V/2^ℓ`,
  `V` a bound of the different blocked strings (`Spec.RandomOracle.escape_le`).
  `histPositions_closed_card`: on a closed run, `w·Q` different positions when one chain has `w`.
- `jointPos`, `jointEscaped`: the event for the closed joint run, with the digest positions of the
  public input `pubAt` of the session entry. `joint_escaped_le`: in the joint recording prover, its
  probability is at most `(Q_P + Q_dig + 3)·(Q_P + Q_dig + 3 + 2·(Q_T + Q + s₀ + 587))/2^256`.
- `native_clean`: with no bad event of the session oracle and no `jointEscaped`, the closed joint run
  as a run of the byte verifier has no bad event of Akita Lemma 10.47 for the digest positions of
  `simPub`: the hypotheses `unique` and `fresh` of `joint_accepts`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp mass)

attribute [local instance low] Classical.propDecidable

section Escape

variable {Fs Y Msg Dg Out D' : Type} [DecidableEq Msg]

/-- The digest positions of a list of queries: each query to `H_FS` has the positions `pos` of the
record of the digest queries before it, the newest first. -/
def histPositions (pos : List (Msg × Dg) → Fs → List D') (hash : Msg → Dg) :
    List (Msg × Dg) → List (Fs ⊕ Msg) → List D'
  | _, [] => []
  | record, .inl key :: rest => pos record key ++ histPositions pos hash record rest
  | record, .inr message :: rest => histPositions pos hash ((message, hash message) :: record) rest

/-- The strings that the answer of the first digest query after the queries `pre` must avoid: the
answers of the digest queries of `pre` and the digest positions of the queries of `pre`. -/
def blocked (pos : List (Msg × Dg) → Fs → List D') (proj : Dg → D') (hash : Msg → Dg)
    (pre : List (Fs ⊕ Msg)) : List D' :=
  (pre.filterMap Sum.getRight?).map (fun message => proj (hash message)) ++
    histPositions pos hash [] pre

/-- The answer of a first digest query, projected by `proj`, is a blocked string. -/
def Escaped (fs : Fs → Y) (pos : List (Msg × Dg) → Fs → List D') (proj : Dg → D')
    (hash : Msg → Dg) (run : Digest.Run Fs Y Msg Dg Out) : Prop :=
  ∃ pre message post, run.trace fs hash = pre ++ .inr message :: post ∧ .inr message ∉ pre ∧
    proj (hash message) ∈ blocked pos proj hash pre

/-- The queries of a list before the first digest query of `target`. -/
def beforeFirst (target : Msg) : List (Fs ⊕ Msg) → List (Fs ⊕ Msg)
  | [] => []
  | .inl point :: rest => .inl point :: beforeFirst target rest
  | .inr message :: rest =>
      if message = target then [] else .inr message :: beforeFirst target rest

theorem beforeFirst_append {target : Msg} :
    ∀ {pre : List (Fs ⊕ Msg)} (post : List (Fs ⊕ Msg)), Sum.inr target ∉ pre →
      beforeFirst target (pre ++ .inr target :: post) = pre
  | [], post, _ => by
      show (if target = target then [] else _) = []
      rw [ite_eq_left rfl]
  | .inl point :: pre, post, absent => by
      show Sum.inl point :: beforeFirst target (pre ++ _) = _
      rw [beforeFirst_append post fun inside => absent (List.mem_cons_of_mem _ inside)]
  | .inr message :: pre, post, absent => by
      have other : message ≠ target := fun same => absent (by rw [same]; exact List.mem_cons_self ..)
      show (if message = target then [] else Sum.inr message :: beforeFirst target (pre ++ _)) = _
      rw [ite_eq_right other, beforeFirst_append post fun inside =>
        absent (List.mem_cons_of_mem _ inside)]

theorem beforeFirst_cutAt (target : Msg) :
    ∀ l : List (Fs ⊕ Msg), beforeFirst target (cutAt target l) = beforeFirst target l
  | [] => rfl
  | .inl point :: rest => congrArg (Sum.inl point :: ·) (beforeFirst_cutAt target rest)
  | .inr message :: rest => by
      by_cases same : message = target
      · show beforeFirst target (if message = target then _ else _) =
          (if message = target then [] else _)
        rw [ite_eq_left same, ite_eq_left same]
        show (if message = target then [] else _) = []
        rw [ite_eq_left same]
      · show beforeFirst target (if message = target then _ else _) =
          (if message = target then [] else _)
        rw [ite_eq_right same, ite_eq_right same]
        show (if message = target then [] else _) = _
        rw [ite_eq_right same, beforeFirst_cutAt target rest]

theorem beforeFirst_prefix (target : Msg) :
    ∀ l : List (Fs ⊕ Msg), ∃ rest, l = beforeFirst target l ++ rest
  | [] => ⟨[], rfl⟩
  | .inl point :: l => by
      obtain ⟨rest, parts⟩ := beforeFirst_prefix target l
      exact ⟨rest, congrArg (Sum.inl point :: ·) parts⟩
  | .inr message :: l => by
      by_cases same : message = target
      · refine ⟨Sum.inr message :: l, ?_⟩
        show _ = (if message = target then [] else _) ++ _
        rw [ite_eq_left same]
        rfl
      · obtain ⟨rest, parts⟩ := beforeFirst_prefix target l
        refine ⟨rest, ?_⟩
        show _ = (if message = target then [] else _) ++ _
        rw [ite_eq_right same]
        exact congrArg (Sum.inr message :: ·) parts

theorem not_mem_beforeFirst (target : Msg) :
    ∀ l : List (Fs ⊕ Msg), Sum.inr target ∉ beforeFirst target l
  | [] => List.not_mem_nil
  | .inl point :: l => fun inside => by
      rcases List.mem_cons.mp inside with same | later
      · cases same
      · exact not_mem_beforeFirst target l later
  | .inr message :: l => fun inside => by
      by_cases same : message = target
      · change Sum.inr target ∈ (if message = target then [] else _) at inside
        rw [ite_eq_left same] at inside
        exact List.not_mem_nil inside
      · change Sum.inr target ∈ (if message = target then [] else _) at inside
        rw [ite_eq_right same] at inside
        rcases List.mem_cons.mp inside with hit | later
        · exact same (Sum.inr.inj hit).symm
        · exact not_mem_beforeFirst target l later

variable (pos : List (Msg × Dg) → Fs → List D')

omit [DecidableEq Msg] in
theorem histPositions_append (hash : Msg → Dg) :
    ∀ (record : List (Msg × Dg)) (front back : List (Fs ⊕ Msg)),
      histPositions pos hash record (front ++ back) =
        histPositions pos hash record front ++
          histPositions pos hash ((front.filterMap fun query =>
            query.getRight?.map fun message => (message, hash message)).reverse ++ record) back
  | record, [], back => by simp [histPositions]
  | record, .inl key :: front, back => by
      show pos record key ++ histPositions pos hash record (front ++ back) = _
      rw [histPositions_append hash record front back, List.filterMap_cons_none rfl]
      simp [histPositions]
  | record, .inr message :: front, back => by
      show histPositions pos hash ((message, hash message) :: record) (front ++ back) = _
      rw [histPositions_append hash _ front back]
      simp [histPositions]

omit [DecidableEq Msg] in
/-- The positions of a query of a list are the positions of the record of the digest queries
before it, inside the positions of the list. -/
theorem mem_histPositions (hash : Msg → Dg) {front back : List (Fs ⊕ Msg)} {key : Fs}
    {d : D'} (hit : d ∈ pos (Replay.Simulate.recorded hash front) key) :
    d ∈ histPositions pos hash [] (front ++ .inl key :: back) := by
  rw [histPositions_append pos hash [] front, List.append_nil]
  refine List.mem_append_right _ ?_
  exact List.mem_append_left _ hit

theorem histPositions_update {hash : Msg → Dg} {target : Msg} (answer : Dg) :
    ∀ (record : List (Msg × Dg)) (l : List (Fs ⊕ Msg)), Sum.inr target ∉ l →
      histPositions pos (Function.update hash target answer) record l =
        histPositions pos hash record l
  | _, [], _ => rfl
  | record, .inl key :: l, absent => by
      show pos record key ++ _ = pos record key ++ _
      rw [histPositions_update answer record l fun inside => absent (List.mem_cons_of_mem _ inside)]
  | record, .inr message :: l, absent => by
      have other : message ≠ target := fun same => absent (by rw [same]; exact List.mem_cons_self ..)
      show histPositions pos _ ((message, Function.update hash target answer message) :: record) l =
        histPositions pos hash ((message, hash message) :: record) l
      rw [Function.update_of_ne other, histPositions_update answer _ l fun inside =>
        absent (List.mem_cons_of_mem _ inside)]

theorem blocked_update (proj : Dg → D') {hash : Msg → Dg} {target : Msg} (answer : Dg)
    {pre : List (Fs ⊕ Msg)} (absent : Sum.inr target ∉ pre) :
    blocked pos proj (Function.update hash target answer) pre = blocked pos proj hash pre := by
  unfold blocked
  rw [histPositions_update pos answer [] pre absent]
  congr 1
  refine List.map_congr_left fun message inside => ?_
  obtain ⟨query, member, right⟩ := List.mem_filterMap.mp inside
  rw [Sum.getRight?_eq_some_iff] at right
  subst right
  have other : message ≠ target := fun same => absent (by rw [← same]; exact member)
  rw [Function.update_of_ne other]

omit [DecidableEq Msg] in
theorem blocked_prefix (proj : Dg → D') (hash : Msg → Dg) (front back : List (Fs ⊕ Msg)) :
    ∀ d ∈ blocked pos proj hash front, d ∈ blocked pos proj hash (front ++ back) := by
  intro d inside
  unfold blocked at inside ⊢
  rw [List.filterMap_append, List.map_append, histPositions_append pos hash [] front back]
  rcases List.mem_append.mp inside with answers | positions
  · exact List.mem_append_left _ (List.mem_append_left _ answers)
  · exact List.mem_append_right _ (List.mem_append_left _ positions)

theorem mass_fst_le {α β : Type} [Fintype α] [DecidableEq α] [Fintype β] [Nonempty β]
    (targets : Finset α) :
    mass {d : α × β | d.1 ∈ targets} ≤ (targets.card : ℝ) / Fintype.card α := by
  have first : mass {d : α × β | d.1 ∈ targets} = mass {a : α | a ∈ targets.toList} := by
    unfold mass
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine Finset.expect_congr rfl fun a _ => ?_
    refine (Finset.expect_congr rfl fun i _ => Replay.indicator_congr
      (second := Finset.decidableMem a targets)
      (show (a, i) ∈ {d : α × β | d.1 ∈ targets} ↔ a ∈ targets from Iff.rfl)).trans ?_
    rw [Finset.expect_const Finset.univ_nonempty]
    exact Replay.indicator_congr (by simp)
  rw [first]
  exact (Digest.Run.mass_mem_le _).trans_eq (by rw [Finset.length_toList])

omit [DecidableEq Msg] in
theorem length_right {fs : Fs → Y} {hash : Msg → Dg} {run : Digest.Run Fs Y Msg Dg Out}
    {queries digests : ℕ} (bounded : run.Bound queries digests) :
    ((run.trace fs hash).filterMap Sum.getRight?).length ≤ digests := by
  induction bounded with
  | done output queries digests => exact Nat.zero_le _
  | challenge point next queries digests each induction => exact induction _
  | digest message next queries digests each induction =>
      exact Nat.succ_le_succ (induction _)

/-- The bad event `Escaped` has probability at most `Q_o·V/|D'|` for a uniform digest function,
when the blocked strings of the trace are at most `V` and `proj` has uniform fibres (Akita Lemma
10.47, the argument of (212) with digest positions that read the earlier digest queries). -/
theorem escaped_le [Fintype Msg] [Fintype Dg] [Nonempty Dg] [Fintype D'] [DecidableEq D']
    (fs : Fs → Y) (proj : Dg → D')
    (uniform : ∀ targets : Finset D',
      mass {d : Dg | proj d ∈ targets} ≤ (targets.card : ℝ) / Fintype.card D')
    {run : Digest.Run Fs Y Msg Dg Out} {digests : ℕ} (bounded : (run.toComp fs).QueryBound digests)
    {V : ℕ} (few : ∀ hash, (blocked pos proj hash (run.trace fs hash)).toFinset.card ≤ V) :
    𝔼 hash : Msg → Dg, (if Escaped fs pos proj hash run then (1 : ℝ) else 0) ≤
      digests * ((V : ℝ) / Fintype.card D') := by
  let bad : Msg → (Msg → Dg) → Set Dg := fun message hash =>
    {d | proj d ∈ (blocked pos proj hash (beforeFirst message (run.trace fs hash))).toFinset}
  have local_ : RandomOracle.Local bad := fun message hash answer => by
    have cut : beforeFirst message (run.trace fs (Function.update hash message answer)) =
        beforeFirst message (run.trace fs hash) := by
      rw [← beforeFirst_cutAt, ← upTo_eq_cutAt, Digest.Run.upTo_update, upTo_eq_cutAt,
        beforeFirst_cutAt]
    show {d | proj d ∈ (blocked pos proj (Function.update hash message answer)
        (beforeFirst message (run.trace fs (Function.update hash message answer)))).toFinset} =
      {d | proj d ∈ (blocked pos proj hash (beforeFirst message (run.trace fs hash))).toFinset}
    rw [cut, blocked_update pos proj answer (not_mem_beforeFirst message _)]
  have small : ∀ message hash, mass (bad message hash) ≤ (V : ℝ) / Fintype.card D' := by
    intro message hash
    refine (uniform _).trans (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _))
    obtain ⟨rest, parts⟩ := beforeFirst_prefix message (run.trace fs hash)
    refine Nat.cast_le.mpr ((Finset.card_le_card fun d inside => ?_).trans (few hash))
    rw [List.mem_toFinset] at inside ⊢
    rw [parts]
    exact blocked_prefix pos proj hash _ rest d inside
  have escape := RandomOracle.escape_le bad local_ ((V : ℝ) / Fintype.card D') small
    (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) bounded
  refine (Finset.expect_le_expect fun hash _ => ?_).trans escape
  by_cases escaped : Escaped fs pos proj hash run
  · obtain ⟨pre, message, post, split, absent, hit⟩ := escaped
    rw [ite_eq_left ⟨pre, message, post, split, absent, hit⟩]
    refine le_of_eq (ite_eq_left ⟨message, (Digest.Run.mem_queries_iff fs hash run message).mpr
      (by rw [split]; exact List.mem_append_right _ (List.mem_cons_self ..)), ?_⟩).symm
    show proj (hash message) ∈
      (blocked pos proj hash (beforeFirst message (run.trace fs hash))).toFinset
    rw [split, beforeFirst_append post absent]
    exact List.mem_toFinset.mpr hit
  · rw [ite_eq_right escaped]
    split <;> norm_num

omit [DecidableEq Msg] in
theorem histPositions_asking (hash : Msg → Dg) (record : List (Msg × Dg)) :
    ∀ (keys : List Fs) (rest : List (Fs ⊕ Msg)),
      histPositions pos hash record (keys.map Sum.inl ++ rest) =
        keys.flatMap (pos record) ++ histPositions pos hash record rest
  | [], rest => rfl
  | key :: keys, rest => by
      show pos record key ++ histPositions pos hash record (keys.map Sum.inl ++ rest) = _
      rw [histPositions_asking hash record keys rest, List.flatMap_cons, List.append_assoc]

omit [DecidableEq Msg] in
/-- On a closed run, the digest positions of its queries have at most `w·Q` different strings,
when the keys of each chain have at most `w` for each record. -/
theorem histPositions_closed_card [DecidableEq D'] (deps : Fs → List Fs) (fs : Fs → Y)
    (hash : Msg → Dg) {w : ℕ}
    (chain : ∀ record point, ((deps point ++ [point]).flatMap (pos record)).toFinset.card ≤ w)
    {run : Digest.Run Fs Y Msg Dg Out} {queries digests : ℕ} (bounded : run.Bound queries digests) :
    ∀ record, (histPositions pos hash record ((run.closed deps).trace fs hash)).toFinset.card ≤
      w * queries := by
  induction bounded with
  | done output queries digests =>
      exact fun _ => by
        show ([] : List D').toFinset.card ≤ w * queries
        simp
  | challenge point next queries digests each induction =>
      intro record
      rw [Digest.Run.trace_closed_challenge, histPositions_asking]
      show ((deps point).flatMap (pos record) ++ (pos record point ++
        histPositions pos hash record (((next (fs point)).closed deps).trace fs hash))).toFinset.card ≤ _
      rw [← List.append_assoc, List.toFinset_append, Nat.mul_succ]
      refine (Finset.card_union_le _ _).trans ?_
      rw [Nat.add_comm]
      refine Nat.add_le_add (induction (fs point) record) ?_
      have regroup : (deps point).flatMap (pos record) ++ pos record point =
          (deps point ++ [point]).flatMap (pos record) := by
        rw [List.flatMap_append, List.flatMap_singleton]
      rw [regroup]
      exact chain record point
  | digest message next queries digests each induction =>
      exact fun record => induction _ _

omit [DecidableEq Msg] in
theorem histPositions_congr {pos pos' : List (Msg × Dg) → Fs → List D'} (hash : Msg → Dg) :
    ∀ (record : List (Msg × Dg)) (l : List (Fs ⊕ Msg)),
      (∀ record key, Sum.inl key ∈ l → pos record key = pos' record key) →
      histPositions pos hash record l = histPositions pos' hash record l
  | _, [], _ => rfl
  | record, .inl key :: l, same => by
      show pos record key ++ _ = pos' record key ++ _
      rw [same record key (List.mem_cons_self ..), histPositions_congr hash record l
        fun record' key' inside => same record' key' (List.mem_cons_of_mem _ inside)]
  | record, .inr message :: l, same =>
      histPositions_congr hash _ l fun record' key' inside =>
        same record' key' (List.mem_cons_of_mem _ inside)

omit [DecidableEq Msg] in
/-- A closed run has the digest queries of the run. -/
theorem right_closed (deps : Fs → List Fs) (fs : Fs → Y) (hash : Msg → Dg)
    (run : Digest.Run Fs Y Msg Dg Out) :
    ((run.closed deps).trace fs hash).filterMap Sum.getRight? =
      (run.trace fs hash).filterMap Sum.getRight? := by
  induction run with
  | done output => rfl
  | challenge point next induction =>
      rw [Digest.Run.trace_closed_challenge, List.filterMap_append, List.filterMap_cons_none rfl]
      show _ ++ _ = ((next (fs point)).trace fs hash).filterMap Sum.getRight?
      rw [induction (fs point)]
      have none : ((deps point).map Sum.inl : List (Fs ⊕ Msg)).filterMap Sum.getRight? = [] := by
        rw [List.filterMap_eq_nil_iff]
        intro query inside
        obtain ⟨key, -, rfl⟩ := List.mem_map.mp inside
        rfl
      rw [none, List.nil_append]
  | digest message next induction =>
      show (Sum.inr message :: ((next (hash message)).closed deps).trace fs hash).filterMap
          Sum.getRight? = (Sum.inr message :: (next (hash message)).trace fs hash).filterMap
          Sum.getRight?
      rw [List.filterMap_cons_some (f := Sum.getRight?) (b := message) rfl,
        List.filterMap_cons_some (f := Sum.getRight?) (b := message) rfl, induction (hash message)]

/-- The first occurrence of an element of a list. -/
theorem first_split {α : Type} (a : α) : ∀ {l : List α}, a ∈ l → ∃ s t, l = s ++ a :: t ∧ a ∉ s
  | [], inside => absurd inside List.not_mem_nil
  | b :: l, inside => by
      by_cases same : b = a
      · exact ⟨[], l, by rw [same]; rfl, List.not_mem_nil⟩
      · have later : a ∈ l := (List.mem_cons.mp inside).resolve_left fun h => same h.symm
        obtain ⟨s, t, parts, absent⟩ := first_split a later
        refine ⟨b :: s, t, by rw [parts]; rfl, fun hit => ?_⟩
        rcases List.mem_cons.mp hit with h | h
        · exact same h.symm
        · exact absent h

/-- Two digest queries of a run with one projected answer give `Escaped`: the second first query
has the first answer as a blocked string. -/
theorem escaped_of_collision (fs : Fs → Y) (proj : Dg → D') (hash : Msg → Dg)
    {run : Digest.Run Fs Y Msg Dg Out} {message other : Msg}
    (queried : Sum.inr message ∈ run.trace fs hash) (queried' : Sum.inr other ∈ run.trace fs hash)
    (apart : message ≠ other) (same : proj (hash message) = proj (hash other)) :
    Escaped fs pos proj hash run := by
  have early : ∀ {a b : Msg}, a ≠ b → proj (hash a) = proj (hash b) →
      ∀ pre post, run.trace fs hash = pre ++ Sum.inr b :: post → Sum.inr b ∉ pre →
        Sum.inr a ∈ pre → Escaped fs pos proj hash run := by
    intro a b _ value pre post split absent inside
    refine ⟨pre, b, post, split, absent, List.mem_append_left _ ?_⟩
    rw [← value]
    exact List.mem_map.mpr ⟨a, List.mem_filterMap.mpr ⟨Sum.inr a, inside, rfl⟩, rfl⟩
  obtain ⟨pre', post', split', absent'⟩ := first_split _ queried'
  by_cases before : Sum.inr message ∈ pre'
  · exact early apart same pre' post' split' absent' before
  · obtain ⟨pre, post, split, absent⟩ := first_split _ queried
    rcases Replay.Simulate.split_append pre' pre ((split'.symm.trans split)) with
      ⟨mid, front⟩ | ⟨rest, front, tail⟩
    · exact absurd (by rw [front]; exact List.mem_append_right _ (List.mem_cons_self ..)) before
    · cases rest with
      | nil =>
          obtain ⟨hit, -⟩ := List.cons.inj tail
          exact absurd (Sum.inr.inj hit).symm apart
      | cons first rest =>
          obtain ⟨hit, -⟩ := List.cons.inj tail
          refine early (Ne.symm apart) same.symm pre post split absent ?_
          rw [front, hit]
          exact List.mem_append_right _ (List.mem_cons_self ..)

end Escape


section Joint

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public pubOf30 model30 Blocks30
  layout30)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

/-- The digest positions of a query of the closed joint run for the record of the digest queries
before it: for a sponge key, the digest positions of the public input `pubAt` of its entry of the
session oracle in the record, and none when it has no entry; none for a key of the table. -/
noncomputable def jointPos (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    (key : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) :
    List (Replay.Bytes 32) :=
  Sum.elim (fun point => ((sessionEntry setup shape point.events record).map fun entry =>
      (model30 (E := K) (Coord := Coord) member).positions (D := D)
        ((pubAt setup shape base entry.1 entry.2).withSponge Replay.Duplex.empty) fs
        (.inl point)).getD [])
    (fun _ => []) key

/-- The bad event of the digest function on the closed joint run (Akita Lemma 10.47 with (213)):
the digest part of the answer of a first digest query is the digest part of an earlier answer, or
a digest position `jointPos` of an earlier query. -/
def jointEscaped
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) : Prop :=
  Escaped fsJ (jointPos setup shape member base (Coord := Coord) fun key => (fsJ (.inl key)).1) Prod.fst hashJ
    (jointClosed setup shape base A)

/-- The entry of the session oracle reads the events of a key only through its session value. -/
theorem sessionEntry_congr {events events' : List Replay.Duplex.Event}
    (same : sessionValues events = sessionValues events')
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F)))) :
    sessionEntry setup shape events record = sessionEntry setup shape events' record := by
  unfold sessionEntry
  rw [same]

/-- A key of a chain with a session value gives this session value to the key of the chain. -/
theorem sessionValues_chain {point key : Replay.Sponge.Base L B C}
    (inside : key ∈ Replay.deps S point ++ [point]) {h : Fin 4 → F}
    (value : sessionValues key.events = [h]) : sessionValues point.events = [h] := by
  have has : h ∈ sessionValues point.events := by
    rcases List.mem_append.mp inside with dep | last
    · exact sessionValues_dep dep (by rw [value]; exact List.mem_singleton_self _)
    · rw [← List.mem_singleton.mp last, value]
      exact List.mem_singleton_self _
  have short := length_sessionValues point.events
  match hl : sessionValues point.events, short, has with
  | [x], _, hx => rw [List.mem_singleton.mp hx]

/-- The keys of one chain of the closed joint run have at most 2 different digest positions for
each record: they have the entry of the session oracle of the key of the chain, and the keys of one
chain have at most 2 for one public input (`Replay.Script.positions_chain`). -/
theorem jointPos_chain {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    (point : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) :
    ((jointDeps setup shape (S := S) point ++ [point]).flatMap
      (jointPos setup shape member base (Coord := Coord) fs record)).toFinset.card ≤ 2 := by
  cases point with
  | inr a =>
      unfold jointDeps
      rw [Sum.elim_inr, List.nil_append, List.flatMap_singleton]
      show ([] : List (Replay.Bytes 32)).toFinset.card ≤ 2
      simp
  | inl k =>
      have chainOf : ∀ q ∈ jointDeps setup shape (r := r) (t := t) (S := S) (Sum.inl k) ++
          [Sum.inl k], ∃ c, q = Sum.inl c ∧ c ∈ Replay.deps S k ++ [k] := by
        intro q inside
        unfold jointDeps at inside
        rw [Sum.elim_inl] at inside
        rcases List.mem_append.mp inside with dep | last
        · obtain ⟨c, mem, rfl⟩ := List.mem_map.mp dep
          exact ⟨c, rfl, List.mem_append_left _ mem⟩
        · exact ⟨k, List.mem_singleton.mp last, List.mem_append_right _ (List.mem_singleton_self _)⟩
      have entryOf : ∀ c ∈ Replay.deps S k ++ [k], ∀ entry,
          sessionEntry setup shape c.events record = some entry →
            sessionEntry setup shape k.events record = some entry := by
        intro c inside entry found
        obtain ⟨-, -, value⟩ := sessionEntry_mem setup shape found
        rw [sessionEntry_congr setup shape
          ((sessionValues_chain inside value).trans value.symm) record]
        exact found
      rcases hE : sessionEntry setup shape k.events record with _ | ⟨m, h⟩
      · have zero : (jointDeps setup shape (S := S) (Sum.inl k) ++ [Sum.inl k]).flatMap
            (jointPos setup shape member base (Coord := Coord) fs record) = [] := by
          refine List.flatMap_eq_nil_iff.mpr fun q inside => ?_
          obtain ⟨c, rfl, mem⟩ := chainOf q inside
          show ((sessionEntry setup shape c.events record).map _).getD [] = []
          rcases hc : sessionEntry setup shape c.events record with _ | entry
          · rfl
          · rw [entryOf c mem entry hc] at hE
            cases hE
        rw [zero]
        simp
      · obtain ⟨erased, bits⟩ := (model30 (E := K) (Coord := Coord) member).assembly
          (pubV := pubAt setup shape base m h) ⟨zMax, rice, layout⟩ scripted
        refine (Finset.card_le_card fun d inside => ?_).trans
          ((model30 (E := K) (Coord := Coord) member).positions_chain (D := D) erased bits
            (Replay.fresh _) fs k)
        rw [List.mem_toFinset] at inside ⊢
        obtain ⟨q, qIn, hit⟩ := List.mem_flatMap.mp inside
        obtain ⟨c, rfl, mem⟩ := chainOf q qIn
        refine List.mem_flatMap.mpr ⟨c, mem, ?_⟩
        change d ∈ ((sessionEntry setup shape c.events record).map _).getD [] at hit
        rcases hc : sessionEntry setup shape c.events record with _ | entry
        · rw [hc] at hit
          exact absurd hit List.not_mem_nil
        · have same := (entryOf c mem entry hc).symm.trans hE
          rw [hc, same] at hit
          exact hit

theorem jointPos_length (fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    (key : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) :
    (jointPos setup shape member base (Coord := Coord) fs record key).length ≤ 2 := by
  cases key with
  | inl point =>
      show (((sessionEntry setup shape point.events record).map _).getD []).length ≤ 2
      rcases sessionEntry setup shape point.events record with _ | entry
      · exact Nat.zero_le _
      · exact (model30 (E := K) (Coord := Coord) member).length_positions _ _ point
  | inr a => exact Nat.zero_le _

/-- The blocked strings of the closed joint run: at most `Q_P + Q_dig + 3` answers of digest
queries and `2·(Q_T + Q + s₀ + 587)` different digest positions. -/
theorem joint_few {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests)
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (blocked (jointPos setup shape member base (Coord := Coord) fun key => (fsJ (.inl key)).1) Prod.fst hashJ
        ((jointClosed setup shape base A).trace fsJ hashJ)).toFinset.card ≤
      (sessions + digests + 3) + 2 * (tables + queries + s₀ + 587) := by
  have game := jointGame_bound setup shape member base A layout bounded
  unfold blocked
  rw [List.toFinset_append]
  refine (Finset.card_union_le _ _).trans (Nat.add_le_add ?_ ?_)
  · refine (List.toFinset_card_le _).trans ?_
    rw [List.length_map]
    show (((jointGame setup shape base A).closed (jointDeps setup shape (S := S))).trace fsJ
      hashJ |>.filterMap Sum.getRight?).length ≤ _
    rw [right_closed]
    exact length_right game
  · exact histPositions_closed_card _ (jointDeps setup shape (S := S)) fsJ hashJ
      (jointPos_chain setup shape member base layout scripted _) game []


/-- `jointPos` reads the sponge part of the joint table only at the named keys of a key. -/
theorem jointPos_local {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    (f g : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (point : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
    (agreeOn : ∀ key ∈ jointDeps setup shape (S := S) point, f key = g key) :
    jointPos setup shape member base (Coord := Coord) (fun k => (f (.inl k)).1) record point =
      jointPos setup shape member base (Coord := Coord) (fun k => (g (.inl k)).1) record point := by
  cases point with
  | inr a =>
      show ([] : List (Replay.Bytes 32)) = []
      rfl
  | inl k =>
      show ((sessionEntry setup shape k.events record).map _).getD [] =
        ((sessionEntry setup shape k.events record).map _).getD []
      rcases sessionEntry setup shape k.events record with _ | entry
      · rfl
      · obtain ⟨-, bits⟩ := (model30 (E := K) (Coord := Coord) member).assembly
          (pubV := (pubAt setup shape base entry.1 entry.2).withSponge Replay.Duplex.empty)
          ⟨zMax, rice, layout⟩ scripted
        have same := (model30 (E := K) (Coord := Coord) member).positions_local (D := D)
          (pub := (pubAt setup shape base entry.1 entry.2).withSponge Replay.Duplex.empty) bits
          (fs := fun k => (f (.inl k)).1) (other := fun k => (g (.inl k)).1) (base := k)
          fun key' mem => congrArg Prod.fst (agreeOn (.inl key') (by
            unfold jointDeps
            rw [Sum.elim_inl]
            exact List.mem_map.mpr ⟨key', mem, rfl⟩))
        rw [Option.map_some, Option.getD_some, Option.map_some, Option.getD_some]
        exact same

/-- Two joint tables with the same answered queries of the closed joint run have the same digest
positions `jointPos` at the keys of the run. -/
theorem jointPos_alike {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (fsJ other : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (same : (jointClosed setup shape base A).answered fsJ hashJ =
      (jointClosed setup shape base A).answered other hashJ)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    {key : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)}
    (queried : Sum.inl key ∈ (jointClosed setup shape base A).trace fsJ hashJ) :
    jointPos setup shape member base (Coord := Coord) (fun k => (fsJ (.inl k)).1) record key =
      jointPos setup shape member base (Coord := Coord) (fun k => (other (.inl k)).1) record key := by
  exact jointPos_local setup shape member base layout scripted record fsJ other key
    fun dep inside => Digest.Run.answered_same same
      (Digest.Run.closed_named (jointDeps setup shape (S := S)) (jointDeps_closed setup shape) fsJ
        hashJ (jointGame setup shape base A) key queried dep inside)

/-- `jointEscaped` reads the joint table only through the answered queries of the closed joint
run. -/
theorem jointEscaped_congr {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (fsJ other : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (same : (jointClosed setup shape base A).answered fsJ hashJ =
      (jointClosed setup shape base A).answered other hashJ) :
    jointEscaped setup shape member base A fsJ hashJ ↔
      jointEscaped setup shape member base A other hashJ := by
  have traces : (jointClosed setup shape base A).trace fsJ hashJ =
      (jointClosed setup shape base A).trace other hashJ := by
    rw [← Digest.Run.map_answered, same, Digest.Run.map_answered]
  have blockedSame : ∀ pre post message, (jointClosed setup shape base A).trace fsJ hashJ =
      pre ++ Sum.inr message :: post →
      blocked (jointPos setup shape member base (Coord := Coord) fun k => (fsJ (.inl k)).1)
          Prod.fst hashJ pre =
        blocked (jointPos setup shape member base (Coord := Coord) fun k => (other (.inl k)).1)
          Prod.fst hashJ pre := by
    intro pre post message split
    unfold blocked
    rw [histPositions_congr
      (pos := jointPos setup shape member base (Coord := Coord) fun k => (fsJ (.inl k)).1)
      (pos' := jointPos setup shape member base (Coord := Coord) fun k => (other (.inl k)).1)
      hashJ [] pre fun record key inside =>
        jointPos_alike setup shape member base A layout scripted fsJ other hashJ same record
          (by rw [split]; exact List.mem_append_left _ inside)]
  constructor
  · rintro ⟨pre, message, post, split, absent, hit⟩
    refine ⟨pre, message, post, traces ▸ split, absent, ?_⟩
    rw [← blockedSame pre post message split]
    exact hit
  · rintro ⟨pre, message, post, split, absent, hit⟩
    refine ⟨pre, message, post, traces.symm ▸ split, absent, ?_⟩
    rw [blockedSame pre post message (traces.symm ▸ split)]
    exact hit

/-- The law of `jointEscaped` in the joint recording prover: the joint table that the algorithm sees
has the law of a uniform joint table (`Replay.Simulate.oracleDeps_law`). -/
theorem jointEscaped_law {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        (if jointEscaped setup shape member base A
            (jointSeen setup shape member base blocks A table aux hashJ) hashJ
          then (1 : ℝ) else 0) =
      𝔼 fsJ : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        (if jointEscaped setup shape member base A fsJ hashJ then (1 : ℝ) else 0) :=
  Replay.Simulate.oracleDeps_law (jointResolve setup shape member base)
    (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks)
    (back := jointBack setup shape member base fun m => (hashJ (.inr m)).2) hashJ
    (jointResolve_local setup shape member base layout scripted) (jointDeps_closed setup shape)
    (fun fs record honest point address resolved =>
      jointResolve_back setup shape member base layout scripted inside hashJ fs record honest
        point address resolved)
    (jointPhi_fibres setup shape member blocks) (jointClosed setup shape base A) [] (by simp)
    (fun fsJ => if jointEscaped setup shape member base A fsJ hashJ then (1 : ℝ) else 0)
    fun fsJ other same => Replay.indicator_congr
      (jointEscaped_congr setup shape member base A layout scripted fsJ other hashJ same)

/-- The digest term in the joint recording prover (Akita Lemma 10.47 with (213), for digest
positions that read the record of the digest queries before them): for an interleaved adversary with
at most `Q_T` queries to the table of the final verifier, `Q_P` queries to `H`, `Q` sponge queries
and `Q_dig` digest queries, with a uniform table of the final verifier, a uniform `aux` and a uniform
pair of digest oracles, the probability of `jointEscaped` on the joint table that the algorithm sees
is at most `(Q_P + Q_dig + 3)·(Q_P + Q_dig + 3 + 2·(Q_T + Q + s₀ + 587))/2^256`. -/
theorem joint_escaped_le {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests) :
    𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Bytes 32 × (Fin 4 → F),
          (if jointEscaped setup shape member base A
              (jointSeen setup shape member base blocks A table aux hashJ) hashJ
            then (1 : ℝ) else 0) ≤
      ((sessions + digests + 3 : ℕ) : ℝ) *
        ((((sessions + digests + 3) + 2 * (tables + queries + s₀ + 587) : ℕ) : ℝ) /
          Fintype.card (Replay.Bytes 32)) := by
  refine ((Finset.expect_congr rfl fun _ _ => Finset.expect_comm _ _ _).trans
    (Finset.expect_comm _ _ _)).trans_le ?_
  refine (Finset.expect_congr rfl fun hashJ _ =>
    jointEscaped_law setup shape member base blocks A layout scripted inside hashJ).trans_le ?_
  rw [Finset.expect_comm]
  refine Replay.Simulate.expect_le_const _ _ fun fsJ => ?_
  have comp : ((jointClosed setup shape base A).toComp fsJ).QueryBound (sessions + digests + 3) := by
    rw [show (jointClosed setup shape base A).toComp fsJ =
        (jointGame setup shape base A).toComp fsJ from Digest.Run.toComp_closed _ fsJ _]
    exact (jointGame_bound setup shape member base A layout bounded).toComp fsJ
  exact escaped_le (jointPos setup shape member base (Coord := Coord) fun k => (fsJ (.inl k)).1)
    fsJ Prod.fst (fun targets => mass_fst_le targets) comp
    (joint_few setup shape member base A layout scripted fsJ bounded)

/-- A key with a digest position for a public input with the session of the lanes `h` has the
session value `h`. -/
theorem sessionValues_of_positions {pub : Public} {h : Fin 4 → F}
    (session : pub.session = sessionArray h) {fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C}
    {point : Replay.Sponge.Base L B C} {d : Replay.Bytes 32}
    (hit : d ∈ (model30 (E := K) (Coord := Coord) member).positions (D := D)
      (pub.withSponge Replay.Duplex.empty) fs (.inl point)) :
    sessionValues point.events = [h] := by
  change d ∈ (model30 (E := K) (Coord := Coord) member).keyDigests
    (pub.withSponge Replay.Duplex.empty) fs point at hit
  unfold Replay.Script.keyDigests at hit
  split at hit
  · rename_i found
    obtain ⟨⟨k, proof, messages⟩, stage⟩ := found
    have read := (model30 (E := K) (Coord := Coord) member).sessionEvent_eventsAt
      (pub := (pub.withSponge Replay.Duplex.empty).reideal
        (some (Replay.Sponge.answerOf fs))) proof messages k rfl
    rw [stage.2.2.2] at read
    have same : ((pub.withSponge Replay.Duplex.empty).reideal
        (some (Replay.Sponge.answerOf fs))).session = sessionArray h := session
    rw [same] at read
    exact sessionValues_eq read
  · exact absurd hit List.not_mem_nil

/-- With no bad event of the session oracle, a sponge key of the closed joint run with the session
value of the view of `simPoint` has this view and its answer as its entry of the session oracle in
the record of the digest queries before it. -/
theorem sessionEntry_view
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (good : ¬ jointSessionBad setup shape base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ)
    {pre post : List ((Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) ⊕
      (Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)))} {key : Replay.Sponge.Base L B C}
    (split : (jointClosed setup shape base A).trace
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ =
        pre ++ Sum.inl (Sum.inl key) :: post)
    (sv : sessionValues key.events = [(hashJ (.inr
      (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2]) :
    sessionEntry setup shape key.events (Replay.Simulate.recorded hashJ pre) =
      some (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address,
        (hashJ (.inr
          (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2) := by
  have long : s₀ - 1 ≤ (simPoint setup shape member base blocks A table aux hashJ).rest.length := by
    rw [jointPoint_length]
    omega
  have longA : s₀ - 1 ≤
      (simPoint setup shape member base blocks A table aux hashJ).address.rest.length := by
    rw [Prefix.length_address]
    exact long
  have viewed := viewAt_view one₀ (simPoint setup shape member base blocks A table aux hashJ).address
    longA
  have queriedM := jointClosed_view setup shape base A
    (jointSeen setup shape member base blocks A table aux hashJ) hashJ
  have inPre : Sum.inr (Sum.inr
      (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address)) ∈ pre := by
    by_contra absent
    exact jointSession_fresh setup shape base A good queriedM split absent
      (by rw [sv]; exact List.mem_singleton_self _)
  have recM : (Sum.inr (viewAt one₀ (simPoint setup shape member base blocks A table aux
      hashJ).address), hashJ (.inr (viewAt one₀ (simPoint setup shape member base blocks A table
        aux hashJ).address))) ∈ Replay.Simulate.recorded hashJ pre :=
    Replay.Simulate.mem_recorded.mpr ⟨inPre, rfl⟩
  have found : (sessionEntry setup shape key.events (Replay.Simulate.recorded hashJ pre)).isSome := by
    unfold sessionEntry
    rw [List.findSome?_isSome_iff]
    refine ⟨_, recM, ?_⟩
    dsimp only
    rw [Sum.elim_inr, ite_eq_left ⟨viewed, sv⟩]
    rfl
  obtain ⟨⟨m, h⟩, entry⟩ := Option.isSome_iff_exists.mp found
  obtain ⟨⟨d, mem⟩, -, values⟩ := sessionEntry_mem setup shape entry
  have hh : h = (hashJ (.inr m)).2 := congrArg Prod.snd (Replay.Simulate.mem_recorded.mp mem).2
  have sameH : (hashJ (.inr m)).2 = (hashJ (.inr
      (viewAt one₀ (simPoint setup shape member base blocks A table aux hashJ).address))).2 := by
    rw [sv] at values
    exact hh.symm.trans (List.singleton_inj.mp values).symm
  have mm := jointSession_unique setup shape base A good
    (by rw [split]; exact List.mem_append_left _ (Replay.Simulate.mem_recorded.mp mem).1)
    queriedM sameH
  subst mm hh
  exact entry

/-- With no bad event of the session oracle and no `jointEscaped`, the closed joint run as a run of
the byte verifier has no bad event of Akita Lemma 10.47 for the digest positions of `simPub`: the
hypotheses `unique` and `fresh` of `joint_accepts`. -/
theorem native_clean
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (good : ¬ jointSessionBad setup shape base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ)
    (clean : ¬ jointEscaped setup shape member base A
      (jointSeen setup shape member base blocks A table aux hashJ) hashJ) :
    ¬ Digest.Run.Collided (jointFs setup shape member base blocks A table aux hashJ)
        (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ) ∧
      ¬ Digest.Run.Guessed (jointFs setup shape member base blocks A table aux hashJ)
        ((model30 (E := K) (Coord := Coord) member).positions
          ((simPub setup shape member base blocks A table aux hashJ).withSponge Replay.Duplex.empty)
          (jointFs setup shape member base blocks A table aux hashJ))
        (fun x => (hashJ (.inl x)).1) (jointNative setup shape member base blocks A table aux hashJ) := by
  have native : ∀ {x : Replay.Sponge.Str D}, Sum.inr x ∈
      (jointNative setup shape member base blocks A table aux hashJ).trace
        (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1) →
      Sum.inr (Sum.inl x) ∈ (jointClosed setup shape base A).trace
        (jointSeen setup shape member base blocks A table aux hashJ) hashJ := by
    intro x queried
    rw [trace_toNative] at queried
    obtain ⟨q, inside, mapped⟩ := List.mem_filterMap.mp queried
    rcases mem_native mapped with ⟨k, rfl, same⟩ | ⟨m, rfl, same⟩
    · cases same
    · rw [Sum.inr.inj same]
      exact inside
  refine ⟨fun ⟨x, queried, x', queried', apart, same⟩ => clean ?_, fun guessed => clean ?_⟩
  · exact escaped_of_collision _ _ Prod.fst hashJ (native queried) (native queried')
      (fun hit => apart (Sum.inl.inj hit)) same
  · obtain ⟨x, queried, hit⟩ := guessed
    obtain ⟨pre, post, split, absent⟩ := first_split _ (native queried)
    rw [upTo_eq_cutAt, trace_toNative, split, List.filterMap_append,
      List.filterMap_cons_some (f := nativeQuery) (a := Sum.inr (Sum.inl x)) (b := Sum.inr x) rfl]
      at hit
    have absentN : Sum.inr x ∉ pre.filterMap nativeQuery := by
      intro inside
      obtain ⟨q, qIn, mapped⟩ := List.mem_filterMap.mp inside
      rcases mem_native mapped with ⟨k, rfl, same⟩ | ⟨m, rfl, same⟩
      · cases same
      · exact absent (by rw [Sum.inr.inj same]; exact qIn)
    rw [cutAt_append _ absentN] at hit
    obtain ⟨q, qIn, qHit⟩ := List.mem_flatMap.mp hit
    rcases List.mem_append.mp qIn with early | late
    · obtain ⟨q', q'In, mapped⟩ := List.mem_filterMap.mp early
      rcases mem_native mapped with ⟨k, rfl, rfl⟩ | ⟨m, rfl, rfl⟩
      · obtain ⟨a, b, parts⟩ := List.append_of_mem q'In
        have sv := sessionValues_of_positions member (pub := simPub setup shape member base blocks A
          table aux hashJ) (h := (hashJ (.inr (viewAt one₀ (simPoint setup shape member base blocks
            A table aux hashJ).address))).2) rfl qHit
        have full : (jointClosed setup shape base A).trace
            (jointSeen setup shape member base blocks A table aux hashJ) hashJ =
              a ++ Sum.inl (Sum.inl k) :: (b ++ Sum.inr (Sum.inl x) :: post) := by
          rw [split, parts]
          simp
        have entry := sessionEntry_view setup shape member base blocks A table aux hashJ good full sv
        refine ⟨pre, Sum.inl x, post, split, absent, List.mem_append_right _ ?_⟩
        rw [parts]
        refine mem_histPositions _ hashJ ?_
        show (hashJ (.inl x)).1 ∈ ((sessionEntry setup shape k.events
          (Replay.Simulate.recorded hashJ a)).map _).getD []
        rw [entry]
        show (hashJ (.inl x)).1 ∈ (model30 (E := K) (Coord := Coord) member).positions (D := D)
          ((pubAt setup shape base (viewAt one₀ (simPoint setup shape member base blocks A table aux
            hashJ).address) (hashJ (.inr (viewAt one₀ (simPoint setup shape member base blocks A
              table aux hashJ).address))).2).withSponge Replay.Duplex.empty)
          (jointFs setup shape member base blocks A table aux hashJ) (.inl k)
        have long : s₀ - 1 ≤ (simPoint setup shape member base blocks A table aux hashJ).rest.length :=
          by rw [jointPoint_length]; omega
        rw [pubAt_view setup shape base _ long]
        exact qHit
      · exact absurd qHit List.not_mem_nil
    · have single : cutAt x (Sum.inr x :: post.filterMap nativeQuery) = [Sum.inr x] := by
        show (if x = x then [Sum.inr x] else _) = _
        rw [ite_eq_left rfl]
      rw [single, List.mem_singleton] at late
      subst late
      exact absurd qHit List.not_mem_nil

end Joint

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
