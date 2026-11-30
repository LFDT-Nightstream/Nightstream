import NightstreamFPrime.Export.BoundedDepth.FinalKey30Bytes

/-! The final verifier over `crates/ns-compress/artifacts/key30.aks` with the byte verifier of its
Akita opening for a sequential adversary, in the real experiment with a uniform Keccak sponge
table, and the knowledge form with the term of Module-SIS (SPEC.md Algorithm 10; Akita, ePrint
2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.47 with
(213), the paragraph "Simulation", and Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`, `[MSIS]`).

- `openAccepted_agree`: the event of the recording prover that the byte verifier accepts reads
  the table of the model only at the keys of the stages.
- `ran_bytePoint`: `Compose.Ran` on the transcript of the prefix adversary is `Compose.Ran` on
  its prefix `bytePoint`.
- `bytes_graft`: the table `byteTable` of the joined keys is a uniform table, independent of the
  prefix (`expect_graft`).
- `key30_final_bytes_law`: the probability of the real experiment (a uniform table of the final
  verifier, a uniform sponge table and a uniform digest function) that the checks before the
  batching root pass and `verifyOpen` accepts is the probability of the recording prover on
  `byteTable` (`Replay.openGame30_law` for each prefix).
- `key30_final_bytes_sound_real`: in the real experiment, this probability is at most the
  probability in the recording prover that the extractor returns an output, plus the bound of
  `key30_final_bytes_sound`.
- `key30_final_bytes_knowledge`: in the recording prover, the probability that the checks pass,
  the byte verifier accepts and the proof of the extractor fails `Verifies` is at most the
  bound of `key30_final_bytes_sound` plus the expected probability `Opening.breakChance` that the
  extractor returns a solution of Module-SIS. `key30_final_bytes_knowledge_real`: the same in the
  real experiment.
- `FinalBroken30`, `finalBroken30_solved`, `finalFinder30`, `key30_final_bytes_uniform`: for a
  uniform flat setup vector, the term `breakChance` is the sum over the 54 views of the row of
  `Adv_I(B_I)` (Akita Lemma 10.20 (i), (168)), with the algorithm `B` `finalFinder30` from the
  extractor of the final verifier. `key30_final_bytes_uniform_real`: the same in the real
  experiment.
- `key30_final_bytes_sound_real_rows`, `key30_final_bytes_knowledge_real_rows`,
  `key30_final_bytes_uniform_real_rows`: the forms for a setup whose rows are the rows of the
  packages (`FinalRows.premises_of_rows`), with the hypotheses of the claims of
  `Claims.AkitaKey30`.
- `coord30_card`, `final30_guard`: closed values for the hypotheses with closed values.

Lean has no statement on the hardness of an instance and no bound on the running time of an
algorithm. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public Blocks30 Registered30
  layout30 fold30 pubOf30 Fq model30 drawBytes30)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.RunCompleteness
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup played played_first)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

section Indicators

/-- For one outcome, the indicator of `a ∧ b` is the sum of the indicators of `a ∧ b ∧ ¬ c` and
of `a ∧ b ∧ c`. -/
theorem indicator_split {a b c : Prop} [Decidable a] [Decidable b] [Decidable c] :
    (if a ∧ b then (1 : ℝ) else 0) =
      (if a ∧ b ∧ ¬ c then (1 : ℝ) else 0) + if a ∧ b ∧ c then (1 : ℝ) else 0 := by
  by_cases ha : a <;> by_cases hb : b <;> by_cases hc : c <;> simp [ha, hb, hc]

/-- An expectation over three uniform values of zero values is zero. -/
theorem expect3_zero {X Y Z : Type} [Fintype X] [Fintype Y] [Fintype Z] (f : X → Y → Z → ℝ)
    (zero : ∀ x y z, f x y z = 0) : 𝔼 x, 𝔼 y, 𝔼 z, f x y z = 0 := by
  simp only [zero, Finset.expect_const_zero]

/-- A bound for each pair `a`, `h` of an expectation over `x` gives the bound of the
expectation over the three values. -/
theorem expect_swap_le {X A H : Type} [Fintype X] [Fintype A] [Fintype H]
    (f : X → A → H → ℝ) (g : A → H → ℝ) (each : ∀ a h, 𝔼 x, f x a h ≤ g a h) :
    𝔼 x, 𝔼 a, 𝔼 h, f x a h ≤ 𝔼 a, 𝔼 h, g a h := by
  rw [Finset.expect_comm]
  refine Finset.expect_le_expect fun a _ => ?_
  rw [Finset.expect_comm]
  exact Finset.expect_le_expect fun h _ => each a h

/-- The order of four expectations: `a`, `h`, `t`, `p` is `t`, `a`, `h`, `p`. -/
theorem expect_rotate {T A H P : Type} [Fintype T] [Fintype A] [Fintype H] [Fintype P]
    (f : T → A → H → P → ℝ) :
    𝔼 a, 𝔼 h, 𝔼 t, 𝔼 p, f t a h p = 𝔼 t, 𝔼 a, 𝔼 h, 𝔼 p, f t a h p :=
  (Finset.expect_congr rfl fun _ _ => Finset.expect_comm _ _ _).trans (Finset.expect_comm _ _ _)

/-- The expectation of a constant plus a function is the constant plus the expectation. -/
theorem expect_add_const {A H : Type} [Fintype A] [Nonempty A] [Fintype H] [Nonempty H] (c : ℝ)
    (g : A → H → ℝ) : 𝔼 a, 𝔼 h, (c + g a h) = c + 𝔼 a, 𝔼 h, g a h := by
  simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]

end Indicators

section Seen

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Replay.Model E Coord) {L B C S D t : ℕ} (blocks : M.Blocks) (pubV : Public)
  (adversary : Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C)
    (Replay.Sponge.Str D) (Replay.Bytes 32) ByteArray)
  {table table' : Address M.Wire t → Option Coord → CodeSlot E}
  (agree : ∀ a ∈ stageKeys M.toPaged (pubV.withSponge Replay.Duplex.empty) t, table a = table' a)
  (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
  (hash : Replay.Sponge.Str D → Replay.Bytes 32)

include agree in
/-- The event of the recording prover that the byte verifier accepts reads the table of the
model only at the keys of the stages. -/
theorem openAccepted_agree :
    M.openAccepted blocks pubV adversary table aux hash ↔
      M.openAccepted blocks pubV adversary table' aux hash := by
  unfold Replay.Model.openAccepted
  rw [seen_agree M blocks pubV adversary agree aux hash]

end Seen

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

section Real

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

variable (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytes : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
    // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "C₀" =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))

local notation "M₀" => model30 (E := K) (Coord := Coord) member

local notation "Ran₀" point:max =>
  Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (O₀)))
    (Key30.Tower.value (Opening.tower (O₀))) (Key30.Tower.place (Opening.tower (O₀))) point

/-- The checks `Compose.Ran` of the final verifier read the transcript of the prefix adversary
only through its prefix `bytePoint` (`ran_of_take`). -/
theorem ran_bytePoint (table : Address Wire₀ (s₀ + t) → Reply₀) :
    Ran₀ (played (relabel Subtype.val prefixer) table) ↔
      Ran₀ (bytePoint setup shape prefixer table) := by
  have root := root_eq S₀ packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))
  have pLen : (bytePoint setup shape prefixer table).rest.length = s₀ :=
    (transcript (s₀ + t) fun _ => True).stage_path _ table (Nat.le_add_right _ _)
  have prefixTake : (bytePoint setup shape prefixer table).take s₀ =
      (played (relabel Subtype.val prefixer) table).take s₀ := by
    have full : (bytePoint setup shape prefixer table).take s₀ =
        bytePoint setup shape prefixer table :=
      Prefix.ext rfl (show (bytePoint setup shape prefixer table).rest.take s₀ =
          (bytePoint setup shape prefixer table).rest from
        List.take_of_length_le (le_of_eq pLen))
    have cut : (played (relabel Subtype.val prefixer) table).take s₀ =
        bytePoint setup shape prefixer table :=
      path_take (fun _ => True) _ table (Nat.le_add_right s₀ t) le_rfl
    rw [full, cut]
  exact ⟨fun ran => ran_of_take ran (by rw [root]; exact prefixTake),
    fun ran => ran_of_take ran (by rw [root]; exact prefixTake.symm)⟩

/-- For a uniform table of the final verifier, the table `byteTable` of the joined keys of the
prefix `bytePoint` is a uniform table, independent of the prefix, for each function `F` that
reads a table of the byte verifier only at the keys of the stages of the byte verifier for the
prefix (`expect_graft`). -/
theorem bytes_graft {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (F : Prefix Wire₀ Reply₀ (s₀ + t) → (Address Wire₀ t → Reply₀) → ℝ)
    (local_ : ∀ c (U U' : Address Wire₀ t → Reply₀),
      (∀ d ∈ stageKeys (Replay.pages30 K member)
        ((pubOf30 r base session s₀ c).withSponge Replay.Duplex.empty) t, U d = U' d) →
      F c U = F c U') :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        F (bytePoint setup shape prefixer table) (byteTable setup shape prefixer table) =
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀, 𝔼 U : Address Wire₀ t → Reply₀,
        F (bytePoint setup shape prefixer table) U := by
  have pLen : ∀ table, (bytePoint setup shape prefixer table).rest.length = s₀ := fun table =>
    (transcript (s₀ + t) fun _ => True).stage_path _ table (Nat.le_add_right _ _)
  have erased : base.ops.toList.map Replay.Op.erase = Replay.skeleton (layout30 r 0 0) :=
    (Replay.table30 r member).erased (L := base.layout) ⟨zMax, rice, layout⟩ scripted
  have injective : ∀ c : {c : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) //
      c.rest.length = s₀}, Set.InjOn (joinAddress (finalRoot_pos _ _) (rootMessage s₀ c.1) c.1)
      (stageKeys (Replay.pages30 K member)
        ((pubOf30 r base session s₀ c.1).withSponge Replay.Duplex.empty) t) := fun c =>
    joinAddress_injOn30 member (pub := (pubOf30 r base session s₀ c.1).withSponge
      Replay.Duplex.empty) erased (Replay.fresh _) (finalRoot_pos _ _) c.1
  exact expect_graft
    (Point := Address (Key30.Wire r K) (s₀ + t)) (Answer := Option Coord → CodeSlot K)
    (Value := {c : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) //
      c.rest.length = s₀})
    (Part := Address (Key30.Wire r K) t)
    (fun table => ⟨bytePoint setup shape prefixer table, pLen table⟩) {x | x.rest.length < s₀}
    (fun table table' same => Subtype.ext (by
      show (transcript (s₀ + t) fun _ => True).path ((relabel Subtype.val prefixer).run table)
          table s₀ =
        (transcript (s₀ + t) fun _ => True).path ((relabel Subtype.val prefixer).run table')
          table' s₀
      have run : (relabel Subtype.val prefixer).run table =
          (relabel Subtype.val prefixer).run table' := by
        rw [run_relabel, run_relabel]
        exact congrArg (fun oracle => prefixer.run oracle) (funext fun a => same a.1 a.2)
      rw [run]
      refine ((transcript (s₀ + t) fun _ => True).path_congr _ table table' s₀
        fun earlier below => same _ ?_).symm
      show (Prefix.address _).rest.length < s₀
      have stage : ((transcript (s₀ + t) fun _ => True).path
          ((relabel Subtype.val prefixer).run table') table earlier).rest.length = earlier :=
        (transcript (s₀ + t) fun _ => True).stage_path _ table
          (show earlier ≤ s₀ + t by omega)
      rw [Prefix.length_address, stage]
      exact below))
    (fun c => joinAddress (finalRoot_pos _ _) (rootMessage s₀ c.1) c.1)
    (fun c => stageKeys (Replay.pages30 K member)
      ((pubOf30 r base session s₀ c.1).withSponge Replay.Duplex.empty) t)
    injective
    (fun c d _ => joinAddress_outside (finalRoot_pos _ _) _ (by rw [c.2]; omega) d)
    (fun c U => F c.1 U) (fun c U U' same => local_ c.1 U U' same)

/-- The law of the real experiment for the sequential adversary (Akita Lemma 10.47, the paragraph
"Simulation"): for a uniform table of the final verifier, a uniform table `fs` of the Keccak
sponge and a uniform digest function `hash`, the probability that the final verifier checks the
stages before the batching root on the transcript of `prefixer` (`Compose.Ran`) and the byte
verifier `verifyOpen` accepts the bytes of `bytes p` for `Replay.pubOf30 … p` with the oracles
`fs` and `hash`, for the prefix `p` of the transcript, is the probability of the same checks and
of `Replay.Model.openAccepted` in the recording prover on the table `byteTable` of the joined
keys, with a uniform `aux`. -/
theorem key30_final_bytes_law {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (inside : 586 < t) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) =
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash
          then (1 : ℝ) else 0) := by
  by_cases scripted : Replay.script base.layout base.plan = .ok base.ops
  · have law : ∀ table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              Replay.verifyOpen
                ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                  hash)
                ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
            then (1 : ℝ) else 0) =
        𝔼 U : Address Wire₀ t → Reply₀,
          𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          (if Ran₀ (bytePoint setup shape prefixer table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table)) U aux hash
            then (1 : ℝ) else 0) := by
      intro table
      rw [ran_bytePoint setup packageWidths step control shape member base blocks commitments
        head prefixer table]
      by_cases ran : Ran₀ (bytePoint setup shape prefixer table)
      · simp only [ran, true_and]
        exact (Replay.openGame30_law (E := K) (total := t) member blocks
          (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
          (bytes (bytePoint setup shape prefixer table)) layout (Nat.le_of_lt inside)).symm
      · simp only [ran, false_and, ↓reduceIte, Finset.expect_const_zero]
    refine (Finset.expect_congr rfl fun table _ => law table).trans
      ((bytes_graft setup shape member base session prefixer layout scripted
        (fun c U => 𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          if Ran₀ c ∧ (M₀).openAccepted blocks (pubOf30 r base session s₀ c) (bytes c) U aux hash
            then (1 : ℝ) else 0)
        (fun c U U' same => Finset.expect_congr rfl fun aux _ => Finset.expect_congr rfl
          fun hash _ => Replay.indicator_congr (and_congr Iff.rfl
            (openAccepted_agree (M₀) blocks _ (bytes c) same aux hash)))).symm.trans ?_)
    exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
      Finset.expect_congr rfl fun hash _ => Replay.indicator_congr (and_congr
        (ran_bytePoint setup packageWidths step control shape member base blocks commitments head
          prefixer table).symm Iff.rfl)
  · have real := expect3_zero (X := Address Wire₀ (s₀ + t) → Reply₀)
      (Y := Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
      (Z := Replay.Sponge.Str D → Replay.Bytes 32)
      (fun table fs hash => if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
          Replay.verifyOpen
            ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
              hash)
            ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
        then (1 : ℝ) else 0)
      fun _ _ _ => ite_eq_right fun both => scripted (by
        have found := Replay.scripted_of_accepted both.2
        exact found)
    have recorded := expect3_zero (X := Address Wire₀ (s₀ + t) → Reply₀)
      (Y := Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
      (Z := Replay.Sponge.Str D → Replay.Bytes 32)
      (fun table aux hash => if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
          (M₀).openAccepted blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table))
            (byteTable setup shape prefixer table) aux hash
        then (1 : ℝ) else 0)
      fun _ _ _ => ite_eq_right fun both => scripted (by
        have found := Replay.scripted_of_accepted both.2
        exact found)
    exact real.trans recorded.symm

/-- Soundness of the final verifier over `key30.aks` with the byte verifier of its Akita opening,
for a SEQUENTIAL adversary, in the REAL experiment (SPEC.md Algorithm 10; Akita, ePrint
2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.47 with
(213), and Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`). The adversary is the adversary of
`key30_final_bytes_sound`, in this order: `prefixer`, an oracle algorithm with at most `Q_T`
queries on the table of the final verifier at keys of the stages before the batching root, and
`bytes p`, a duplex adversary with at most `Q` sponge queries and `Q_dig` digest queries for the
public input `Replay.pubOf30 r base session finalRoot p` of the prefix `p` of its transcript. In
the real experiment, with a uniform table of the final verifier, a uniform table `fs` of the
Keccak sponge and a uniform digest function `hash`: the probability that the final verifier
checks the stages before the batching root on the transcript of `prefixer` (`Compose.Ran`) and
the byte verifier `verifyOpen` accepts the bytes of `bytes p` with the oracles `fs` and `hash`
is at most the probability, in the recording prover on the table `byteTable` of the joined keys
with a uniform `aux` and a uniform tape, that these checks pass and the extractor of the final
verifier returns an output from `finalProver`, plus the bound of `key30_final_bytes_sound`. The
hypotheses are those of `key30_final_bytes_sound`. -/
theorem key30_final_bytes_sound_real (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
                ((O₀).accepts setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                ((O₀).body setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape ≠ none
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) := by
  have bounded := key30_final_bytes_sound setup packageWidths step control shape member base blocks
    session bytes commitments head prefixer premises keyBlocks coords laid row early apart layout
    terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB positive
  have split : ∀ (table : Address Wire₀ (s₀ + t) → Reply₀)
      (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
      (hash : Replay.Sponge.Str D → Replay.Bytes 32),
      (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
          (M₀).openAccepted blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table))
            (byteTable setup shape prefixer table) aux hash
        then (1 : ℝ) else 0) =
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        ((if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
              ((O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              ((O₀).body setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape ≠ none
          then (1 : ℝ) else 0) +
        if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            Checkpoint.extract (Compose.chain C₀ (FinalVerifier.Setup.verifier S₀ shape)
              ((O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              ((O₀).body setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _))
              (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape = none
          then (1 : ℝ) else 0) := fun table aux hash =>
    (Finset.expect_const Finset.univ_nonempty _).symm.trans
      (Finset.expect_congr rfl fun tape _ => indicator_split)
  rw [key30_final_bytes_law setup packageWidths step control shape member base blocks session bytes
    commitments head prefixer layout inside]
  refine ((Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => split table aux hash).trans ?_).trans_le
      (add_le_add le_rfl bounded)
  simp only [Finset.expect_add_distrib]

/-- The knowledge form of `key30_final_bytes_sound` with the term of Module-SIS (SPEC.md
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161),
Lemma 9.1, Lemma 10.20, Lemma 10.47 with (213), and Section 10.3; `SECURITY_MODEL.md`,
`[KECCAK]`, `[MSIS]`), for the SEQUENTIAL adversary of `key30_final_bytes_sound` (`prefixer`
with at most `Q_T` queries at keys of the stages before the batching root, then `bytes p` with
at most `Q` sponge queries and `Q_dig` digest queries). In the recording prover on the table
`byteTable` of the joined keys, with a uniform table of the final verifier, a uniform `aux`, a
uniform digest function and a uniform tape of the extractor: the probability that the final
verifier checks the stages before the batching root on the transcript of `prefixer`
(`Compose.Ran`), the byte verifier accepts the bytes, and the proof `Opening.proof` that the
extractor of the final verifier gives from `finalProver` fails `Verifies` for the statement of
the first message of `prefixer` is at most
`(max (Q_T + 1) (Q + 587) + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B_1 + B_2 + B_3)/q²) +
(max (Q_T + 1) (Q + 587) + 1)·(2 + 1188 + B_1 + B_2 + B_3)/budget +
𝔼 aux 𝔼 hash breakChance + (C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/|Bytes 32|`.
`Opening.breakChance` is the probability that the extractor returns a solution of Module-SIS for
the key commitment, for a matrix of a group or of a level, or for `A_term`
(`Opening.reduced`). The hypotheses are those of `key30_final_bytes_sound`. -/
theorem key30_final_bytes_knowledge (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val prefixer) table).first).statement
              ((O₀).proof setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape)
          then (1 : ℝ) else 0) ≤
      ((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
          (1622923 / (4096 * Fintype.card K) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))) +
        ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
          (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          (O₀).breakChance setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (finalProver setup shape member base blocks session bytes prefixer aux hash) budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Replay.Bytes 32) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  by_cases scripted : Replay.script base.layout base.plan = .ok base.ops
  · have drawn := joinOpening_drawn setup packageWidths step control shape member base blocks
      commitments Extract.Page.read head laid row early apart
      (show finalRoot S₀ shape + 586 < s₀ + t by omega)
    have early' : ∀ table, ∀ key ∈ (relabel Subtype.val prefixer).queries table,
        key.rest.length < s₀ := fun table key queried => by
      rw [queries_relabel] at queried
      obtain ⟨a, -, rfl⟩ := List.mem_map.mp queried
      exact a.2
    have knowledge : ∀ (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
        (hash : Replay.Sponge.Str D → Replay.Bytes 32),
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
          𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if (O₀).accepts setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  table) ∧
              ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
                (head (played (finalProver setup shape member base blocks session bytes prefixer
                  aux hash) table).first).statement
                ((O₀).proof setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _)
                  (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  budget table tape)
            then (1 : ℝ) else 0) ≤
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
              (1622923 / (4096 * Fintype.card K) +
                ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                  (1 / (fieldModulus : ℝ) ^ 2))) +
            ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
              (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
            (O₀).breakChance setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash)
              budget := by
      intro aux hash
      have spreadB : ∀ p, (transcript t ((M₀).accepts base blocks t)).Spread
          (byteProver setup shape member base blocks session bytes aux hash p) (queries + 587) :=
        fun p => by
          obtain ⟨erased, bits⟩ := (M₀).assembly (pubV := pubOf30 r base session s₀ p)
            ⟨zMax, rice, layout⟩ scripted
          exact (M₀).closedProver_spread blocks base erased bits (Replay.fresh _) aux hash
            ((M₀).game_bound (pub := pubOf30 r base session s₀ p) ⟨zMax, rice, layout⟩
              (boundedB p))
      have spread := joinProver_spread (finalRoot_pos S₀ shape) (rootMessage s₀)
        (relabel Subtype.val prefixer) (byteProver setup shape member base blocks session bytes aux
          hash)
        ((O₀).accepts setup packageWidths step control Extract.Page.read head
          (joinTower_shared member base blocks (s₀ + t) _)) ((M₀).accepts base blocks t) early'
        ((QueryBound.relabel Subtype.val boundedT).spread _) spreadB
      exact Opening.knowledge_spread setup packageWidths step control Extract.Page.read head
        (finalProver setup shape member base blocks session bytes prefixer aux hash) premises
        keyBlocks coords drawn spread positive
    have rare := bytes_bad_le setup shape member base blocks session bytes layout scripted inside
      prefixer boundedB
    have first : ∀ (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
        (hash : Replay.Sponge.Str D → Replay.Bytes 32) (table : Address Wire₀ (s₀ + t) → Reply₀),
        (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
          table).first = (played (relabel Subtype.val prefixer) table).first :=
      fun aux hash table => (congrArg Prefix.first (played_joinProver (finalRoot_pos S₀ shape)
        (rootMessage s₀) (relabel Subtype.val prefixer)
        (byteProver setup shape member base blocks session bytes aux hash) table)).trans
        ((FinalCommon.path_first (fun _ => True) ((relabel Subtype.val prefixer).run table) table
          s₀).trans (played_first (relabel Subtype.val prefixer) table).symm)
    have split : ∀ (table : Address Wire₀ (s₀ + t) → Reply₀)
        (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
        (hash : Replay.Sponge.Str D → Replay.Bytes 32)
        (tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t)),
        (Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val prefixer) table).first).statement
              ((O₀).proof setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape)) →
        ¬ (M₀).bad blocks (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
          (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table) aux
          hash →
        ((O₀).accepts setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
              table) ∧
          ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
            (head (played (finalProver setup shape member base blocks session bytes prefixer aux
              hash) table).first).statement
            ((O₀).proof setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape)) :=
      fun table aux hash _ event clean => ⟨final_bytes_join setup packageWidths step control shape
        member base blocks session bytes commitments head prefixer table aux hash apart layout
        terminalSetup expanded rootShape registered inside sizes three fits event.1 event.2.1
        clean, by rw [first aux hash table]; exact event.2.2⟩
    refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun aux _ =>
      Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun tape _ =>
        (show _ ≤ (if (O₀).accepts setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (played (finalProver setup shape member base blocks session bytes prefixer aux hash)
              table) ∧
          ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
            (head (played (finalProver setup shape member base blocks session bytes prefixer aux
              hash) table).first).statement
            ((O₀).proof setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
              table tape) then (1 : ℝ) else 0) + (if (M₀).bad blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table)
            aux hash then (1 : ℝ) else 0) by
          split_ifs with e g <;> first
            | exact absurd (split table aux hash tape e (by assumption)) g
            | norm_num)) ?_
    simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    exact add_le_add ((expect_swap_le _ _ knowledge).trans_eq (expect_add_const _ _)) rare
  · have never : ∀ table aux hash, ¬ (M₀).openAccepted blocks
        (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
        (bytes (bytePoint setup shape prefixer table)) (byteTable setup shape prefixer table) aux
        hash := fun _ _ _ accepted => scripted (by
          have found := Replay.scripted_of_accepted accepted
          exact found)
    refine le_trans (Replay.Simulate.expect_le_const _ 0 fun table =>
      Replay.Simulate.expect_le_const _ 0 fun aux => Replay.Simulate.expect_le_const _ 0
        fun hash => Replay.Simulate.expect_le_const _ 0 fun tape =>
          le_of_eq (ite_eq_right fun both => never table aux hash both.2.1)) ?_
    have costs : 0 ≤ FinalVerifier.Setup.runCost S₀ shape := by
      rw [← FinalVerifier.Setup.costs_sum]
      refine add_nonneg (List.sum_nonneg fun cost member => ?_)
        (List.sum_nonneg (Compression.Verifier.backCosts_nonnegative _))
      rcases List.mem_append.mp member with early | last
      · exact Compression.Fresh.costs_nonnegative _ _ cost early
      · rw [List.mem_singleton.mp last]
        exact Compression.Verifier.tauError_nonneg
    refine add_nonneg (add_nonneg (add_nonneg (mul_nonneg (by positivity) (add_nonneg costs
      (by positivity))) (by positivity)) (Finset.expect_nonneg fun aux _ =>
        Finset.expect_nonneg fun hash _ => ?_)) (by positivity)
    unfold Opening.breakChance FinalAkita.breakChance
    exact Finset.expect_nonneg fun _ _ => Finset.expect_nonneg fun _ _ =>
      ite_nonneg zero_le_one le_rfl

/-- `key30_final_bytes_knowledge` in the REAL experiment, for the SEQUENTIAL adversary of
`key30_final_bytes_sound`: with a uniform table of the final verifier, a uniform table `fs` of
the Keccak sponge and a uniform digest function, the probability that the final verifier checks
the stages before the batching root on the transcript of `prefixer` and `verifyOpen` accepts the
bytes of `bytes p` is at most the probability, in the recording prover on `byteTable` with a
uniform `aux` and a uniform tape, that these checks pass and the proof `Opening.proof` of the
extractor of the final verifier satisfies `Verifies` for the statement of the first message of
`prefixer`, plus the bound of `key30_final_bytes_knowledge`. -/
theorem key30_final_bytes_knowledge_real (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step packageWidths control
                (head (played (relabel Subtype.val prefixer) table).first).statement
                ((O₀).proof setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _)
                  (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            (O₀).breakChance setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) := by
  have bounded := key30_final_bytes_knowledge setup packageWidths step control shape member base
    blocks session bytes commitments head prefixer premises keyBlocks coords laid row early apart
    layout terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB
    positive
  have split : ∀ (table : Address Wire₀ (s₀ + t) → Reply₀)
      (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
      (hash : Replay.Sponge.Str D → Replay.Bytes 32),
      (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
          (M₀).openAccepted blocks
            (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
            (bytes (bytePoint setup shape prefixer table))
            (byteTable setup shape prefixer table) aux hash
        then (1 : ℝ) else 0) =
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        ((if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val prefixer) table).first).statement
              ((O₀).proof setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape)
          then (1 : ℝ) else 0) +
        if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
              (bytes (bytePoint setup shape prefixer table))
              (byteTable setup shape prefixer table) aux hash ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val prefixer) table).first).statement
              ((O₀).proof setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape)
          then (1 : ℝ) else 0) := fun table aux hash =>
    (Finset.expect_const Finset.univ_nonempty _).symm.trans
      (Finset.expect_congr rfl fun tape _ => indicator_split.trans (add_comm _ _))
  rw [key30_final_bytes_law setup packageWidths step control shape member base blocks session bytes
    commitments head prefixer layout inside]
  refine ((Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => split table aux hash).trans ?_).trans_le
      (add_le_add le_rfl bounded)
  simp only [Finset.expect_add_distrib]

end Real

section Uniform

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord) {t N : ℕ}
  (pubF : (Fin N → Zq) → Public)

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

variable (sessionF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytesF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixerF : (Fin N → Zq) →
    OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))

local notation "S₀" => laidSetup setup shape

local notation "Of" flat:max =>
  joinOpening shape member (Replay.Public.withSetup (pubF flat) r flat) blocks commitments
    (finalRoot (laidSetup setup shape) shape + 586)

local notation "Cf" flat:max =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (Of flat))

local notation "Shf" flat:max =>
  joinTower_shared member (Replay.Public.withSetup (pubF flat) r flat) blocks
    (finalRoot (laidSetup setup shape) shape + t) (finalRoot (laidSetup setup shape) shape + 586)

local notation "Pf" flat:max aux:max hash:max =>
  finalProver setup shape member (Replay.Public.withSetup (pubF flat) r flat) blocks
    (sessionF flat) (bytesF flat) (prefixerF flat) aux hash

local notation "Ranf" flat:max point:max =>
  Compose.Ran (Cf flat) (FinalVerifier.Setup.verifier S₀ shape)
    (Key30.Tower.commit (Opening.tower (Of flat))) (Key30.Tower.value (Opening.tower (Of flat)))
    (Key30.Tower.place (Opening.tower (Of flat))) point

local notation "M₀" => model30 (E := K) (Coord := Coord) member

/-- The event of the term of Module-SIS for the flat setup vector `flat` and the coins `coins` of
the experiment (the table of the final verifier, `aux`, the digest function and the tape of the
extractor): the extractor of the final verifier for the opening of the public input
`(pubF flat).withSetup r flat` returns from `finalProver` a solution of Module-SIS (`Solved`, the
event of `Opening.breakChance`). -/
def FinalBroken30 (budget : ℕ) (flat : Fin N → Zq)
    (coins : Replay.Coins30 K Coord L B C S D (s₀ + t) r budget) : Prop :=
  ∃ out, Checkpoint.extract (Compose.chain (Cf flat) (FinalVerifier.Setup.verifier S₀ shape)
      ((Of flat).accepts setup packageWidths step control Extract.Page.read head (Shf flat))
      ((Of flat).body setup packageWidths step control Extract.Page.read head (Shf flat))
      (Of flat).tower.key (Of flat).tower.openKey Key30.mass Sum.inl)
      (Pf flat coins.2.1 coins.2.2.1) budget coins.1 coins.2.2.2 = some out ∧
    Solved ((Of flat).body setup packageWidths step control Extract.Page.read head (Shf flat))
      (Of flat).tower.key ((Of flat).honest setup)
      (((Key30.root r).fold 0).innerBound ((Key30.root r).shape 0)) out

/-- `FinalBroken30` gives a solution of Module-SIS for the view `M_I(flat)` of the flat setup
vector itself of one of the 54 instances of `Key30.views r` (Akita Lemma 10.20 with (35);
`Opening.reduced_shared`, `Replay.tower30_keys`). `layout`: the layout of the row. `large`: the
vector has the `2^23` cells of the setup prefix. -/
theorem finalBroken30_solved {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) (flat : Fin N → Zq)
    (coins : Replay.Coins30 K Coord L B C S D (s₀ + t) r budget)
    (broken : FinalBroken30 setup packageWidths step control shape member blocks pubF sessionF
      bytesF commitments head prefixerF budget flat coins) :
    Compression.Akita.Setup.Solved (Key30.views r) flat := by
  have inhabited : Nonempty Coord := blocks.inhabited
  obtain ⟨out, -, solved⟩ := broken
  have coherent := (Replay.withSetup_facts member (pubF flat) (layout flat) large flat).2.2.2
  have keys : Key30.Shared (Replay.prefix30 r ((pubF flat).withSetup r flat))
      (Of flat).tower.key (Of flat).tower.openKey (Of flat).tower.key₁ (Of flat).tower.openKey₁
      (Of flat).tower.key₂ (Of flat).tower.openKey₂ (Of flat).tower.key₃ (Of flat).tower.openKey₃
      (Of flat).tower.key₄ (Of flat).tower.openKey₄ (Of flat).tower.key₅ (Of flat).tower.openKey₅
      (Of flat).tower.key₆ (Of flat).tower.openKey₆ (Of flat).tower.terminal.matrix := by
    dsimp only [joinOpening, joinTower]
    exact Replay.tower30_keys member _ coherent
  have reduced := Opening.reduced_shared setup packageWidths step control Extract.Page.read head
    keys solved
  exact Compression.Akita.Setup.Solved.congr _
    (fun I listed => Compression.Akita.Setup.view_congr I fun _ small =>
      Replay.cell_withVector member (pubF flat) large flat
        (lt_of_lt_of_le small ((Key30.views_fit r member).1 I listed))) reduced

/-- The algorithm `B` of Akita Lemma 10.20 for the final verifier with the byte verifier: its
inputs are the flat setup vector and the coins of the experiment (`Replay.Coins30`). It runs the
extractor of the final verifier on `finalProver` for the public input
`(pubF flat).withSetup r flat`. When the extractor returns a solution of Module-SIS
(`FinalBroken30`), it returns an instance of `Key30.views r` and a solution of Module-SIS for its
view of `flat` (`finalBroken30_solved`). It is a function with no running time. -/
noncomputable def finalFinder30 {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) :
    Compression.Akita.Setup.Finder (Key30.views r).get N
      (Replay.Coins30 K Coord L B C S D (s₀ + t) r budget) :=
  Compression.Akita.Setup.finderOf (Key30.views r)
    (FinalBroken30 setup packageWidths step control shape member blocks pubF sessionF bytesF
      commitments head prefixerF budget)
    (finalBroken30_solved setup packageWidths step control shape member blocks pubF sessionF
      bytesF commitments head prefixerF layout large budget)

/-- `key30_final_bytes_knowledge` for a uniform flat setup vector, with the Module-SIS term as
the sum over the 54 views of the row (Akita Theorem 10.17 in the form (161), Lemma 9.1, Lemma
10.20 (i) with (168), Lemma 10.47 with (213), Section 4.3 with (35), and Section 10.3;
`SECURITY_MODEL.md`, `[KECCAK]`, `[MSIS]`). The experiment: `flat` is a uniform vector of `N`
cells, `2^23 ≤ N` (`large`). The public input of the byte verifier is
`(pubF flat).withSetup r flat`: its setup array is `flat`, and its setup rows are the Lean
commitment of the setup prefix (honest preprocessing). The SEQUENTIAL adversary is a function of
`flat`, so it can read the setup: `prefixerF flat` has at most `Q_T` queries on the table of the
final verifier at keys of the stages before the batching root (`boundedT`), and then
`bytesF flat p` has at most `Q` sponge queries and `Q_dig` digest queries (`boundedB`) for the
prefix `p` of its transcript; `sessionF flat` is the session function. The table, `aux`, the
digest function and the tape are uniform and independent of `flat`. The probability of the event
of `key30_final_bytes_knowledge` is at most its bound, with the expected `Opening.breakChance`
replaced by the sum over the 54 views `I` of the row of `Adv_I(B_I)`: the probability that
`Setup.embedded` of `finalFinder30` returns a solution of Module-SIS for a uniform matrix of the
view. `pubF flat` has the layout of the row (`layout`) and the statement shape `root30 r`
(`rootShape`); the setup facts and `Registered30` of the public input are theorems here
(`Replay.withSetup_facts`). The other hypotheses are those of `key30_final_bytes_sound`. -/
theorem key30_final_bytes_uniform (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (rootShape : ∀ flat, (pubF flat).root = Replay.root30 r) (large : 2 ^ Key30.setupVars ≤ N)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : ∀ flat, (prefixerF flat).QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ flat p, (bytesF flat p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq,
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table))
              (bytesF flat (bytePoint setup shape (prefixerF flat) table))
              (byteTable setup shape (prefixerF flat) table) aux hash ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
              ((Of flat).proof setup packageWidths step control Extract.Page.read head (Shf flat)
                (Pf flat aux hash) budget table tape)
          then (1 : ℝ) else 0) ≤
      ((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
          (1622923 / (4096 * Fintype.card K) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))) +
        ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
          (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) × Replay.Coins30 K Coord L B C S D (s₀ + t) r budget,
            (if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
              (finalFinder30 setup packageWidths step control shape member blocks pubF sessionF
                bytesF commitments head prefixerF layout large budget) i M coins).isSome
              then (1 : ℝ) else 0) +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Replay.Bytes 32) := by
  have each := fun flat : Fin N → Zq => key30_final_bytes_knowledge setup packageWidths step
    control shape member ((pubF flat).withSetup r flat) blocks (sessionF flat) (bytesF flat)
    commitments head (prefixerF flat) premises keyBlocks coords laid row early apart (layout flat)
    (Replay.withSetup_facts member (pubF flat) (layout flat) large flat).1.choose_spec
    (Replay.withSetup_facts member (pubF flat) (layout flat) large flat).2.1 (rootShape flat)
    (Replay.withSetup_facts member (pubF flat) (layout flat) large flat).2.2.1 inside sizes three
    fits (boundedT flat) (boundedB flat) positive
  have term := Compression.Akita.Setup.event_setup (Key30.views r) (Key30.views_fits member large)
    (FinalBroken30 setup packageWidths step control shape member blocks pubF sessionF bytesF
      commitments head prefixerF budget)
    (finalBroken30_solved setup packageWidths step control shape member blocks pubF sessionF
      bytesF commitments head prefixerF layout large budget)
  refine le_trans (Finset.expect_le_expect fun flat _ => each flat) ?_
  simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
  refine add_le_add (add_le_add le_rfl (le_of_eq (Eq.trans ?_ term))) le_rfl
  refine Finset.expect_congr rfl fun flat _ => ?_
  unfold Opening.breakChance FinalAkita.breakChance
  refine (expect_rotate _).trans (Eq.trans ?_ (Replay.expect_four fun table aux hash tape =>
    if FinalBroken30 setup packageWidths step control shape member blocks pubF sessionF bytesF
      commitments head prefixerF budget flat (table, aux, hash, tape) then (1 : ℝ) else 0))
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
      Replay.indicator_congr Iff.rfl

/-- `key30_final_bytes_uniform` in the REAL experiment, for the SEQUENTIAL adversary that is a
function of the flat setup vector: with a uniform flat setup vector `flat`, a uniform table of the
final verifier, a uniform table `fs` of the Keccak sponge and a uniform digest function, the
probability that the final verifier checks the stages before the batching root on the transcript
of `prefixerF flat` and `verifyOpen` accepts the bytes of `bytesF flat p` for the public input of
`(pubF flat).withSetup r flat` is at most the probability, in the recording prover with a uniform
`aux` and a uniform tape, that these checks pass and the proof `Opening.proof` of the extractor
of the final verifier satisfies `Verifies` for the statement of the first message of
`prefixerF flat`, plus the bound of `key30_final_bytes_uniform` (Akita Theorem 10.17 in the form
(161), Lemma 9.1, Lemma 10.20 (i) with (168), Lemma 10.47 with (213), and Section 10.3). -/
theorem key30_final_bytes_uniform_real (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (rootShape : ∀ flat, (pubF flat).root = Replay.root30 r) (large : 2 ^ Key30.setupVars ≤ N)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : ∀ flat, (prefixerF flat).QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ flat p, (bytesF flat p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq,
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            Replay.verifyOpen
              ((pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table)).withOracles fs hash)
              ((bytesF flat (bytePoint setup shape (prefixerF flat) table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq,
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                  (bytePoint setup shape (prefixerF flat) table))
                (bytesF flat (bytePoint setup shape (prefixerF flat) table))
                (byteTable setup shape (prefixerF flat) table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step packageWidths control
                (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
                ((Of flat).proof setup packageWidths step control Extract.Page.read head (Shf flat)
                  (Pf flat aux hash) budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
              (Rq ((Key30.views r).get i).degree),
            𝔼 coins : (Fin N → Zq) × Replay.Coins30 K Coord L B C S D (s₀ + t) r budget,
              (if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
                (finalFinder30 setup packageWidths step control shape member blocks pubF sessionF
                  bytesF commitments head prefixerF layout large budget) i M coins).isSome
                then (1 : ℝ) else 0) +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) := by
  have bounded := key30_final_bytes_uniform setup packageWidths step control shape member blocks
    pubF sessionF bytesF commitments head prefixerF premises keyBlocks coords laid row early apart
    layout rootShape large inside sizes three fits boundedT boundedB positive
  have split : ∀ (flat : Fin N → Zq) (table : Address Wire₀ (s₀ + t) → Reply₀)
      (aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C)
      (hash : Replay.Sponge.Str D → Replay.Bytes 32),
      (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
          (M₀).openAccepted blocks
            (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
              (bytePoint setup shape (prefixerF flat) table))
            (bytesF flat (bytePoint setup shape (prefixerF flat) table))
            (byteTable setup shape (prefixerF flat) table) aux hash
        then (1 : ℝ) else 0) =
      𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
        ((if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table))
              (bytesF flat (bytePoint setup shape (prefixerF flat) table))
              (byteTable setup shape (prefixerF flat) table) aux hash ∧
            Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
              ((Of flat).proof setup packageWidths step control Extract.Page.read head (Shf flat)
                (Pf flat aux hash) budget table tape)
          then (1 : ℝ) else 0) +
        if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            (M₀).openAccepted blocks
              (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table))
              (bytesF flat (bytePoint setup shape (prefixerF flat) table))
              (byteTable setup shape (prefixerF flat) table) aux hash ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
              ((Of flat).proof setup packageWidths step control Extract.Page.read head (Shf flat)
                (Pf flat aux hash) budget table tape)
          then (1 : ℝ) else 0) := fun flat table aux hash =>
    (Finset.expect_const Finset.univ_nonempty _).symm.trans
      (Finset.expect_congr rfl fun tape _ => indicator_split.trans (add_comm _ _))
  refine (Finset.expect_congr rfl fun flat _ => key30_final_bytes_law setup packageWidths step
    control shape member ((pubF flat).withSetup r flat) blocks (sessionF flat) (bytesF flat)
    commitments head (prefixerF flat) (layout flat) inside).trans_le ?_
  refine ((Finset.expect_congr rfl fun flat _ => Finset.expect_congr rfl fun table _ =>
    Finset.expect_congr rfl fun aux _ => Finset.expect_congr rfl fun hash _ =>
      split flat table aux hash).trans ?_).trans_le (add_le_add le_rfl bounded)
  simp only [Finset.expect_add_distrib]

end Uniform

section Rows

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
  {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
  (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
  (complete : StepExtend.Complete exports)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t N : ℕ} (pubF : (Fin N → Zq) → Public)

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

variable (session : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray)
  (sessionF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → ByteArray) {L B C S D : ℕ}
  (bytes : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (bytesF : (Fin N → Zq) → Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) →
    Digest.Run (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D)
      (Replay.Bytes 32) ByteArray)
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)
  (prefixer : OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
    // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))
  (prefixerF : (Fin N → Zq) →
    OracleComp {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)
      // a.rest.length < finalRoot (laidSetup setup shape) shape} (Option Coord → CodeSlot K)
      (ℕ → Key30.Wire r K))

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "Of" flat:max =>
  joinOpening shape member (Replay.Public.withSetup (pubF flat) r flat) blocks commitments
    (finalRoot (laidSetup setup shape) shape + 586)

local notation "Ran₀" point:max =>
  Compose.Ran (compose (laidSetup setup shape) complete.packageWidth step control shape
      Extract.Page.read head (Opening.bound setup (O₀)))
    (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (O₀)))
    (Key30.Tower.value (Opening.tower (O₀))) (Key30.Tower.place (Opening.tower (O₀))) point

local notation "Ranf" flat:max point:max =>
  Compose.Ran (compose (laidSetup setup shape) complete.packageWidth step control shape
      Extract.Page.read head (Opening.bound setup (Of flat)))
    (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (Of flat)))
    (Key30.Tower.value (Opening.tower (Of flat))) (Key30.Tower.place (Opening.tower (Of flat)))
    point

local notation "M₀" => model30 (E := K) (Coord := Coord) member

/-- `key30_final_bytes_sound_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`): the hypothesis `premises` is `rows`, and the package widths are
`complete.packageWidth`. -/
theorem key30_final_bytes_sound_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Checkpoint.extract (Compose.chain (compose (laidSetup setup shape)
                  complete.packageWidth step control shape Extract.Page.read head
                  (Opening.bound setup (O₀))) (FinalVerifier.Setup.verifier S₀ shape)
                ((O₀).accepts setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                ((O₀).body setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _))
                (O₀).tower.key (O₀).tower.openKey Key30.mass Sum.inl)
                (finalProver setup shape member base blocks session bytes prefixer aux hash) budget
                table tape ≠ none
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_sound_real setup complete.packageWidth step control shape member base blocks
    session bytes commitments head prefixer (FinalRows.premises_of_rows setup exports complete rows)
    keyBlocks coords laid row early apart layout terminalSetup expanded rootShape registered inside
    sizes three fits boundedT boundedB positive

/-- `key30_final_bytes_knowledge_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`). -/
theorem key30_final_bytes_knowledge_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
            Replay.verifyOpen
              ((pubOf30 r base session s₀ (bytePoint setup shape prefixer table)).withOracles fs
                hash)
              ((bytes (bytePoint setup shape prefixer table)).eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ran₀ (played (relabel Subtype.val prefixer) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r base session s₀ (bytePoint setup shape prefixer table))
                (bytes (bytePoint setup shape prefixer table))
                (byteTable setup shape prefixer table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step complete.packageWidth control
                (head (played (relabel Subtype.val prefixer) table).first).statement
                ((O₀).proof setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _)
                  (finalProver setup shape member base blocks session bytes prefixer aux hash)
                  budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            (O₀).breakChance setup complete.packageWidth step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (finalProver setup shape member base blocks session bytes prefixer aux hash) budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_knowledge_real setup complete.packageWidth step control shape member base
    blocks session bytes commitments head prefixer
    (FinalRows.premises_of_rows setup exports complete rows) keyBlocks coords laid row early apart
    layout terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB
    positive

/-- `key30_final_bytes_uniform_real` for a setup whose rows are the rows of the packages
(`FinalRows.premises_of_rows`). -/
theorem key30_final_bytes_uniform_real_rows
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (laid : setup.Laid shape)
    (row : (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = layout30 r zMax rice)
    (rootShape : ∀ flat, (pubF flat).root = Replay.root30 r) (large : 2 ^ Key30.setupVars ≤ N)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {queriesT : ℕ} (boundedT : ∀ flat, (prefixerF flat).QueryBound queriesT)
    {queries digests : ℕ} (boundedB : ∀ flat p, (bytesF flat p).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq,
      𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
      𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
      𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
            Replay.verifyOpen
              ((pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                (bytePoint setup shape (prefixerF flat) table)).withOracles fs hash)
              ((bytesF flat (bytePoint setup shape (prefixerF flat) table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq,
        𝔼 table : Address Wire₀ (s₀ + t) → Reply₀,
        𝔼 aux : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
        𝔼 tape : Tape (Address Wire₀ (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t),
          (if Ranf flat (played (relabel Subtype.val (prefixerF flat)) table) ∧
              (M₀).openAccepted blocks
                (pubOf30 r ((pubF flat).withSetup r flat) (sessionF flat) s₀
                  (bytePoint setup shape (prefixerF flat) table))
                (bytesF flat (bytePoint setup shape (prefixerF flat) table))
                (byteTable setup shape (prefixerF flat) table) aux hash ∧
              Verifies setup.ajtai setup.circuitKeys step complete.packageWidth control
                (head (played (relabel Subtype.val (prefixerF flat)) table).first).statement
                ((Of flat).proof setup complete.packageWidth step control Extract.Page.read head
                  (joinTower_shared member ((pubF flat).withSetup r flat) blocks (s₀ + t) _)
                  (finalProver setup shape member ((pubF flat).withSetup r flat) blocks
                    (sessionF flat) (bytesF flat) (prefixerF flat) aux hash) budget table tape)
            then (1 : ℝ) else 0)) +
        (((max (queriesT + 1) (queries + 587) : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((max (queriesT + 1) (queries + 587) : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
              (Rq ((Key30.views r).get i).degree),
            𝔼 coins : (Fin N → Zq) × Replay.Coins30 K Coord L B C S D (s₀ + t) r budget,
              (if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
                (finalFinder30 setup complete.packageWidth step control shape member blocks pubF
                  sessionF bytesF commitments head prefixerF layout large budget) i M coins).isSome
                then (1 : ℝ) else 0) +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Replay.Bytes 32)) :=
  key30_final_bytes_uniform_real setup complete.packageWidth step control shape member blocks pubF
    sessionF bytesF commitments head prefixerF
    (FinalRows.premises_of_rows setup exports complete rows) keyBlocks coords laid row early apart
    layout rootShape large inside sizes three fits boundedT boundedB positive

end Rows

section Guard

/-- The type `Replay.Coord30 r` has 40 elements or more: 28 slots and the 256 blocks of `W` at the
root. -/
theorem coord30_card (r : Key30.Row) : 40 ≤ Fintype.card (Replay.Coord30 r) := by
  have root : 256 ≤ Fintype.card (Key30.root r).Block :=
    (Fintype.card_fin 256).symm.le.trans (Fintype.card_le_of_injective
      (fun i : Fin 256 => (⟨1, i⟩ : (Key30.root r).Block))
      fun a b same => eq_of_heq (Sigma.mk.inj same).2)
  rw [Fintype.card_sum, Fintype.card_sum, Fintype.card_fin]
  omega

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)

/-- Closed values for the hypotheses with closed values of `key30_final_bytes_sound`,
`key30_final_bytes_sound_real`, `key30_final_bytes_knowledge`, `key30_final_bytes_knowledge_real`
and `key30_final_bytes_uniform` (the guard against a vacuous statement). For each row, each
`zMax`, `rice`, each message function `w` and each proof `proof`: the public input `pub` of
`Replay.uniform30_guard` has the layout of the row and the statement shape `root30 r` (`layout`
and `rootShape` of `key30_final_bytes_uniform` for the constant family, with `N = 2^23`); the
public input `base`, `Replay.Public.withSetup` of `pub` and of the zero setup vector, has the
layout of the row (`layout`), the setup facts `terminalSetup` and `expanded`, the statement shape
of the root (`rootShape`) and the premise `Registered30` of Akita Lemma 9.1 (`registered`); the
block maps `Replay.guardBlocks30 r` are apart (`apart`) on `Replay.Coord30 r`, which has 40
elements or more (`coords`); the commitments of the zero tables are fixed by the first message
(`early`); `t = 587` (`inside`); the sizes `C = 8256`, `S = 3`, `D = 4128` (`sizes`, `three`,
`fits`); the prefix adversary `done w` has no query (`boundedT`); the duplex adversary
`done proof` has no query (`boundedB`); and the budget 1 is positive (`positive`). The hypotheses
`premises`, `keyBlocks`, `laid` and `row` on the setup of the final verifier have no closed
instance here. -/
theorem final30_guard (zMax rice : ℕ) {L B : ℕ} (w : ℕ → Key30.Wire r K) (proof : ByteArray) :
    ∃ pub base : Public,
      pub.layout = layout30 r zMax rice ∧ pub.root = Replay.root30 r ∧
      2 ^ Key30.setupVars ≤ 2 ^ Key30.setupVars ∧
      base = pub.withSetup r (fun _ : Fin (2 ^ Key30.setupVars) => 0) ∧
      base.layout = layout30 r zMax rice ∧
      (∃ full, base.setupFor base.layout.terminal.setupCount = some full) ∧
      (∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome) ∧
      base.root = Replay.root30 r ∧ Registered30 r base ∧
      (Replay.guardBlocks30 r).Apart ∧ 40 ≤ Fintype.card (Replay.Coord30 r) ∧
      (∀ anchor : Prefix (Key30.Wire r K) (Option (Replay.Coord30 r) → CodeSlot K)
          (finalRoot (laidSetup setup shape) shape + 587),
        zeroCommitments member base (finalRoot (laidSetup setup shape) shape + 586) anchor 0 =
          zeroCommitments member base (finalRoot (laidSetup setup shape) shape + 586)
            (anchor.take 0) 0) ∧
      586 < 587 ∧ drawBytes30 ≤ 8256 ∧ 3 ≤ 3 ∧ 4128 ≤ 4128 ∧
      (OracleComp.done w : OracleComp {a : Address (Key30.Wire r K)
          (finalRoot (laidSetup setup shape) shape + 587) //
          a.rest.length < finalRoot (laidSetup setup shape) shape}
        (Option (Replay.Coord30 r) → CodeSlot K) (ℕ → Key30.Wire r K)).QueryBound 0 ∧
      (Digest.Run.done proof : Digest.Run (Replay.Sponge.Base L B 8256) (Replay.Sponge.Y 3 8256)
        (Replay.Sponge.Str 4128) (Replay.Bytes 32) ByteArray).Bound 0 0 ∧
      0 < 1 := by
  obtain ⟨pub, layout, rootShape, -⟩ := Replay.uniform30_guard member zMax rice (L := 0) (B := 0)
    (C := 0) (S := 0) (D := 0)
  have kept : ∀ {N : ℕ} (flat : Fin N → Zq), (pub.withSetup r flat).layout = layout30 r zMax rice ∧
      (pub.withSetup r flat).root = Replay.root30 r := fun _ => ⟨layout, rootShape⟩
  obtain ⟨layout', rootShape'⟩ := kept fun _ : Fin (2 ^ Key30.setupVars) => 0
  obtain ⟨terminalSetup, expanded, registered, -⟩ :=
    Replay.withSetup_facts member pub layout le_rfl (fun _ : Fin (2 ^ Key30.setupVars) => 0)
  obtain ⟨apart, -⟩ := Replay.sound30_guard r (L := 0) (B := 0) (C := 0) (S := 0) (D := 0)
  exact ⟨pub, pub.withSetup r fun _ : Fin (2 ^ Key30.setupVars) => 0, layout, rootShape, le_rfl,
    rfl, layout', terminalSetup, expanded, rootShape', registered, apart, coord30_card r,
    fun _ => rfl, Nat.lt_succ_self 586, Nat.le_refl 8256, Nat.le_refl 3, Nat.le_refl 4128,
    .done w 0, .done proof 0 0, Nat.one_pos⟩

end Guard

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
