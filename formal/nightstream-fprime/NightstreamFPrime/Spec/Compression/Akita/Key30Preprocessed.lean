import NightstreamFPrime.Spec.Compression.Akita.Key30Opening
import NightstreamFPrime.Spec.Compression.Akita.Extract.ComposeComplete

/-! The honest preprocessing of the opening of a row of the schedule file
`crates/ns-compress/artifacts/key30.aks` (Akita, ePrint 2026/1983, revision of 2026-11-23,
Section 9 with Lemma 9.1, "correct preprocessing", and Section 4.5).

- `Tower.preprocessed` is the data of the opening with the verifier setup of the Lean commitment
  algorithm `commit`: the setup prefix is the table `flat` with zeros after the cells of the group 0
  of level 1, and the commitment `registry` and the reference decommitment are the output of
  `commit` for `flat`. `Key30.noteTower` has this form.
- `Tower.Staged` has the hypotheses `Tower.Drawn` without `registered`: the slots of the fold
  coordinates, the stage of the terminal and its decoder. `Tower.Staged.drawn` gives
  `Tower.Drawn` for the data `Tower.preprocessed`: the premise `registered` of Akita Lemma 9.1 is a
  theorem for it. `Tower.Staged.extract_sound` and `Tower.Staged.extraction_le` are
  `Tower.extract_sound` and `Tower.extraction_le` for `Tower.preprocessed` with `Tower.Staged`.
- `prefix_pad`, `Tower.preprocessed_shared`: the views of the setup prefix read only its first
  `2^23` cells, so `Tower.Shared` holds for `Tower.preprocessed` when it holds for the data.
- `pad_keyBase`: the table of the key polynomial of `2^30` cells is the padded table of the key
  group `Shape.key30`, so `commit_certified` for this table gives a certified decommitment of
  the key commitment to the key polynomial. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key30

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Common (open64 open128 open64_fits open128_fits)

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} {total : ℕ} {r : Row} {member : r ∈ rows}
  (o : Tower r member E Wire Coord total)

/-- The data `o` with the verifier setup of the honest preprocessing (Akita Lemma 9.1): the
setup prefix is `flat` with zeros after the cells of the group 0 of level 1, and its commitment
`registry` and its reference decommitment `reference` are the output of the Lean commitment
algorithm `commit` for `flat`. -/
noncomputable def Tower.preprocessed : Tower r member E Wire Coord total :=
  { o with
    flat := ((level₁ r).shape 0).pad o.flat
    registry := (Akita.commit (o.key₁ 0) o.flat).1
    reference := (Akita.commit (o.key₁ 0) o.flat).2 }

/-- The views of the setup prefix read the cells below `2^23`, and the padded table has these
cells. -/
theorem prefix_pad (flat : Table) :
    (fun p : Fin (2 ^ setupVars) => ((level₁ r).shape 0).pad flat p) =
      fun p : Fin (2 ^ setupVars) => flat p := by
  funext p
  have small : (p : ℕ) < 8388608 := p.isLt
  show (if (p : ℕ) / (128 * 512) < 128 then flat p else 0) = flat p
  exact ite_eq_left (by omega)

omit [Degree2 E] in
/-- `Tower.Shared` for the data `Tower.preprocessed` of data with `Tower.Shared`. -/
theorem Tower.preprocessed_shared (shared : o.Shared) : o.preprocessed.Shared := by
  have same : (fun p : Fin (2 ^ setupVars) => o.preprocessed.flat p) =
      fun p : Fin (2 ^ setupVars) => o.flat p :=
    prefix_pad o.flat
  unfold Tower.Shared
  rw [same]
  exact shared

variable (shared : o.Shared) (read : Reader Wire) (start : ℕ)

local notation "code₂" =>
  (Replay.CodeSlot.open open64 open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₂ r)))))

local notation "code₃" =>
  (Replay.CodeSlot.open open64 open64_fits :
    Replay.CodeSlot E → Option (Rq (OpeningShape.carrierDegree (Common.Level.opening (level₃ r)))))

local notation "code₄" =>
  (Replay.CodeSlot.open open128 open128_fits :
    Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree))

local notation "code₅" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree))

local notation "code₆" =>
  (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree))

local notation "zeroth" =>
  offBatch o.β o.key o.openKey o.claim rootVars (And.left (root_sized r member)) 8 quotientDigits₀
    (And.left (And.right (root_sized r member))) rootBatch
    (And.left (And.right (And.right (root_sized r member)))) o.block (rootDecode E r) read mass
    (start + 1) setupVars o.flat (Tower.scan shared)

local notation "first" =>
  Tier.pinned (liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ vars₁ (And.left (level₁_sized r member))
    16 quotientDigits (And.left (And.right (level₁_sized r member))) batch₁
    (And.left (And.right (And.right (level₁_sized r member)))) o.block₁ (decode₁ E r) read mass₁
    (Tier.finish zeroth + 1)) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

local notation "second" =>
  liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Common.Level.vars (level₂ r))
    (And.left (level₂_sized r member)) quotientDigits
    (And.left (And.right (level₂_sized r member))) (Common.Level.batch (level₂ r))
    (And.left (And.right (And.right (level₂_sized r member)))) o.block₂ code₂ read 51
    (Tier.finish first)

local notation "third" =>
  Tier.tensored (liftFold o.β₃ o.key₃ o.openKey₃ o.claim₃ (Common.Level.vars (level₃ r))
    (And.left (level₃_sized r member)) quotientDigits
    (And.left (And.right (level₃_sized r member))) (Common.Level.batch (level₃ r))
    (And.left (And.right (And.right (level₃_sized r member)))) o.block₃ code₃ read 51
    (Tier.finish second)) (Common.Level.tail (level₃ r))

local notation "fourth" =>
  Tier.tensored (committedTrace (fold := level₄.fold) o.key₄ o.openKey₄ o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) o.block₄ code₄ read
    31 (Tier.finish third)) level₄.tail

local notation "fifth" =>
  Tier.tensored (committedTraceSq (fold := level₅.fold) o.key₅ o.openKey₅ o.claim₅ level₅.vars
    (And.left (tails_sized level₅ (List.mem_cons_self ..))) level₅.batch
    (And.left (And.right (tails_sized level₅ (List.mem_cons_self ..)))) o.block₅ code₅
    read 53 (Common.Squared.operator (norm₅ r)) (Common.Squared.limit (norm₅ r))
    (Tier.finish fourth)) level₅.tail

local notation "sixth" =>
  Tier.tensored (committedTraceSq (fold := level₆.fold) o.key₆ o.openKey₆ o.claim₆ level₆.vars
    (And.left (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))) level₆.batch
    (And.left (And.right (tails_sized level₆ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))))
    o.block₆ code₆ read 53 norm₆.operator norm₆.limit (Tier.finish fifth))
    level₆.tail

/-- The hypotheses `Tower.Drawn` without `registered`: the fold coordinates of each level have
different slots, the fold challenge of the terminal is the stage after the stages of the level 6
and a stage of the transcript, and the decoder of the terminal is `Replay.CodeSlot.kept64`. -/
structure Tower.Staged : Prop where
  injective : Function.Injective o.block
  injective₁ : Function.Injective o.block₁
  injective₂ : Function.Injective o.block₂
  injective₃ : Function.Injective o.block₃
  injective₄ : Function.Injective o.block₄
  injective₅ : Function.Injective o.block₅
  injective₆ : Function.Injective o.block₆
  next : Terminal.start o.terminal = Tier.finish sixth
  inside : Terminal.start o.terminal < total
  injectiveL : Function.Injective (Terminal.block o.terminal)
  decodeL : Terminal.decode o.terminal = Replay.CodeSlot.kept64

variable {o shared read start}

/-- `Tower.Drawn` for the data `Tower.preprocessed`: the premise `registered` of Akita Lemma 9.1
holds for the table `flat` of the data. -/
theorem Tower.Staged.drawn {shared : o.preprocessed.Shared}
    (staged : o.preprocessed.Staged shared read start) :
    o.preprocessed.Drawn shared read start :=
  ⟨staged.injective, staged.injective₁, ⟨o.flat, rfl, rfl, rfl⟩, staged.injective₂,
    staged.injective₃, staged.injective₄, staged.injective₅, staged.injective₆, staged.next,
    staged.inside, staged.injectiveL, staged.decodeL⟩

section Opening

variable [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]

/-- `Tower.extract_sound` for the data `Tower.preprocessed` with `Tower.Staged` (Akita
Proposition 10.44 (i) and Lemma 9.1): each output of the extractor is a certified decommitment of
the commitment of each group of the root to a table that has the claimed value at the claimed
point, or a solution of Module-SIS. -/
theorem Tower.Staged.extract_sound {shared : o.preprocessed.Shared}
    (staged : o.preprocessed.Staged shared read 0) (slots : 28 ≤ Fintype.card Coord)
    (prover : OracleComp (Address Wire total) (Option Coord → Replay.CodeSlot E) (ℕ → Wire))
      (budget : ℕ)
    (table : Address Wire total → Option Coord → Replay.CodeSlot E)
    (tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
      (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.stages) :
    ∀ out ∈ Checkpoint.extract (o.preprocessed.body shared read 0
        (o.preprocessed.accepts shared read)) prover budget table tape,
      o.preprocessed.accepts shared read ((o.preprocessed.body shared read 0
          (o.preprocessed.accepts shared read)).protocol.final prover table) ∧
        Sum.elim
          (fun certificate => OpensAt 0 o.commit o.value o.place o.key mass
            ((o.preprocessed.body shared read 0
              (o.preprocessed.accepts shared read)).protocol.input prover table 0)
            ((o.preprocessed.body shared read 0
              (o.preprocessed.accepts shared read)).witness certificate))
          (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).breaks out :=
  Tower.extract_sound staged.drawn slots prover budget table tape

/-- `Tower.extraction_le` for the data `Tower.preprocessed` with `Tower.Staged` (Akita
Theorem 10.17 in the form (161) and Lemma 9.1). -/
theorem Tower.Staged.extraction_le [Finite Wire] {shared : o.preprocessed.Shared}
    (staged : o.preprocessed.Staged shared read 0) (slots : 28 ≤ Fintype.card Coord)
    (prover : OracleComp (Address Wire total) (Option Coord → Replay.CodeSlot E) (ℕ → Wire))
      {queries : ℕ}
    (bounded : prover.QueryBound queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (Replay.CodeSlot E) budget
          (o.preprocessed.body shared read 0 (o.preprocessed.accepts shared read)).protocol.stages,
        (if o.preprocessed.accepts shared read ((o.preprocessed.body shared read 0
              (o.preprocessed.accepts shared read)).protocol.final prover table) ∧
          Checkpoint.extract (o.preprocessed.body shared read 0
            (o.preprocessed.accepts shared read)) prover budget table tape = none
            then (1 : ℝ) else 0) ≤
      (queries + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget :=
  Tower.extraction_le staged.drawn slots prover bounded positive

end Opening

/-- The table of the key polynomial is the padded table of the key group `Shape.key30` of
`2^30` cells, when the point of the key polynomial has 30 coordinates. -/
theorem pad_keyBase {F : Type} {P : Verifier.Params Zq F} (rows : P.rows ≤ 2 ^ P.rowVars)
    (vars : P.laneVars + P.keyBlockVars + P.rowVars = 30) (r : Row) :
    ((root r).shape 0).pad (keyBase P) = keyBase P := by
  funext cell
  unfold Shape.pad
  split
  · rfl
  · next outside =>
    have large : 1073741824 ≤ cell := by
      change ¬ cell / (1024 * 2048) < 512 at outside
      omega
    refine (Compose.keyBase_zero rows ?_).symm
    rw [vars]
    exact large

end NightstreamFPrime.Spec.Compression.Akita.Key30
