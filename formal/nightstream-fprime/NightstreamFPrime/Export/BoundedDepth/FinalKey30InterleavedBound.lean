import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedEscape
import NightstreamFPrime.Export.BoundedDepth.FinalKey30Real

/-! The joined bound of the final verifier over `crates/ns-compress/artifacts/key30.aks` with the
byte verifier of its Akita opening for an INTERLEAVED adversary, in the real experiment (`SPEC.md`
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161),
Lemma 9.1, Lemma 10.20, Lemma 10.47 with (212) and (213), and Section 10.3; `SECURITY_MODEL.md`,
`[SPONGE]` under `[P2-PERM]`, `[KECCAK]`, `[MSIS]`).

- `interleaved_split`: the pointwise split of the event of the joint recording prover: the checks
  pass and the extractor proves the statement, or the final verifier accepts the transcript of
  `jointProver` and the extractor does not prove it, or a bad event of the session oracle, or a bad
  event of the digest function.
- `key30_final_bytes_knowledge_interleaved`: the bound in the real experiment with four uniform
  tables (the table `T` of the final verifier, the session oracle `H`, the Keccak sponge and the
  digest function). -/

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
open FinalCommon (laidSetup played)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}
  (commitments : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K)
    (finalRoot (laidSetup setup shape) shape + t) → (g : Fin 2) →
      ((Key30.root r).shape g.succ).Payload)
  (head : Key30.Wire r K → First logicalWidth publicFits)

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

local notation "S₀" => laidSetup setup shape

local notation "O₀" =>
  joinOpening shape member base blocks commitments (finalRoot (laidSetup setup shape) shape + 586)

local notation "C₀" =>
  compose (laidSetup setup shape) packageWidths step control shape Extract.Page.read head
    (Opening.bound setup (O₀))

local notation "Ran₀" point:max =>
  Compose.Ran C₀ (FinalVerifier.Setup.verifier S₀ shape) (Key30.Tower.commit (Opening.tower (O₀)))
    (Key30.Tower.value (Opening.tower (O₀))) (Key30.Tower.place (Opening.tower (O₀))) point

/-- The split of an indicator of `e₁ ∧ e₂` into four indicators, when `e₁`, `e₂`, `¬ v`, `¬ s` and
`¬ g` give `a`. -/
theorem split_four {e₁ e₂ v a s g : Prop} [Decidable (e₁ ∧ e₂)] [Decidable (e₁ ∧ e₂ ∧ v)]
    [Decidable (a ∧ ¬ v)] [Decidable s] [Decidable g]
    (step : e₁ → e₂ → ¬ v → ¬ s → ¬ g → a ∧ ¬ v) :
    (if e₁ ∧ e₂ then (1 : ℝ) else 0) ≤
      (if e₁ ∧ e₂ ∧ v then (1 : ℝ) else 0) + (if a ∧ ¬ v then (1 : ℝ) else 0) +
        (if s then (1 : ℝ) else 0) + (if g then (1 : ℝ) else 0) := by
  have h1 : (0 : ℝ) ≤ if e₁ ∧ e₂ ∧ v then 1 else 0 := by split <;> norm_num
  have h2 : (0 : ℝ) ≤ if a ∧ ¬ v then 1 else 0 := by split <;> norm_num
  have h3 : (0 : ℝ) ≤ if s then 1 else 0 := by split <;> norm_num
  have h4 : (0 : ℝ) ≤ if g then 1 else 0 := by split <;> norm_num
  by_cases e : e₁ ∧ e₂
  · rw [ite_eq_left e]
    by_cases hv : v
    · have : (if e₁ ∧ e₂ ∧ v then (1 : ℝ) else 0) = 1 := ite_eq_left ⟨e.1, e.2, hv⟩
      linarith
    · by_cases hs : s
      · have : (if s then (1 : ℝ) else 0) = 1 := ite_eq_left hs
        linarith
      · by_cases hg : g
        · have : (if g then (1 : ℝ) else 0) = 1 := ite_eq_left hg
          linarith
        · have : (if a ∧ ¬ v then (1 : ℝ) else 0) = 1 := ite_eq_left (step e.1 e.2 hv hs hg)
          linarith
  · rw [ite_eq_right e]
    linarith

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

/-- The pointwise split of the event of the joint recording prover (Akita Lemma 10.47, the
paragraph "Acceptance", and Section 10.3): when the checks before the batching root pass on
`simPoint` and the byte verifier accepts the bytes of the adversary for `simPub`, either the proof of
the extractor satisfies `Verifies`, or the final verifier accepts the transcript of `jointProver`
and the proof does not satisfy `Verifies`, or a bad event of the session oracle or of the digest
function occurs (`joint_accepts`, `native_clean`). -/
theorem interleaved_split (apart : blocks.Apart) {zMax rice : ℕ}
    (layout : base.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) {budget : ℕ}
    (tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget (s₀ + t)) :
    (if Ran₀ (simPoint setup shape member base blocks A table aux hashJ) ∧
        Replay.verifyOpen ((simPub setup shape member base blocks A table aux hashJ).withOracles
          (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
          (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
            hashJ).2 = .verdict .accept
      then (1 : ℝ) else 0) ≤
      (if Ran₀ (simPoint setup shape member base blocks A table aux hashJ) ∧
          Replay.verifyOpen ((simPub setup shape member base blocks A table aux hashJ).withOracles
            (jointFs setup shape member base blocks A table aux hashJ) (fun x => (hashJ (.inl x)).1))
            (jointOut setup shape A (jointSeen setup shape member base blocks A table aux hashJ)
              hashJ).2 = .verdict .accept ∧
          Verifies setup.ajtai setup.circuitKeys step packageWidths control
            (head (played (jointProver setup shape member base blocks A aux hashJ) table).first).statement
            ((O₀).proof setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (jointProver setup shape member base blocks A aux hashJ) budget table tape)
        then (1 : ℝ) else 0) +
      (if (O₀).accepts setup packageWidths step control Extract.Page.read head
            (joinTower_shared member base blocks (s₀ + t) _)
            (played (jointProver setup shape member base blocks A aux hashJ) table) ∧
          ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
            (head (played (jointProver setup shape member base blocks A aux hashJ) table).first).statement
            ((O₀).proof setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (jointProver setup shape member base blocks A aux hashJ) budget table tape)
        then (1 : ℝ) else 0) +
      (if jointSessionBad setup shape base A
          (jointSeen setup shape member base blocks A table aux hashJ) hashJ then (1 : ℝ) else 0) +
      (if jointEscaped setup shape member base A
          (jointSeen setup shape member base blocks A table aux hashJ) hashJ then (1 : ℝ) else 0) := by
  refine split_four fun ran accepted proven good clean => ?_
  obtain ⟨unique, fresh⟩ := native_clean setup shape member base blocks A table aux hashJ good clean
  exact ⟨joint_accepts setup packageWidths step control shape member base blocks commitments head A
    apart layout terminalSetup expanded rootShape registered scripted inside sizes three fits table
    aux hashJ ran accepted good unique fresh, proven⟩

/-- Soundness of the final verifier over `key30.aks` with the byte verifier of its Akita opening for
an INTERLEAVED adversary, in the REAL experiment, in the knowledge form with the term of Module-SIS
(`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form
(161), Lemma 9.1, Lemma 10.20, Lemma 10.47 with (212) and (213), and Section 10.3;
`SECURITY_MODEL.md`, `[SPONGE]` under `[P2-PERM]`, `[KECCAK]`, `[MSIS]`). The adversary `A` is one
algorithm with four oracles in any order: the table `T` of the final verifier at keys of the stages
before the batching root, the session oracle `H`, the Keccak sponge and the digest function, with at
most `Q_T`, `Q_P`, `Q` and `Q_dig` queries (`bounded`). It gives the wires `w` and the bytes. In the
real experiment with four uniform tables, the probability that the final verifier checks the stages
before the batching root on the stage input `p` of the root of the transcript of `w`
(`Compose.Ran`) and `verifyOpen` accepts the bytes for `pubOf30 r base (sessionOf one H) s₀ p` is at
most the probability, in the joint recording prover with a uniform table of the final verifier, a
uniform `aux`, a uniform pair of digest oracles and a uniform tape, that these checks pass and the
proof `Opening.proof` of the extractor from `jointProver` satisfies `Verifies` for the statement of
the first message, plus
`(Q' + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q' + 1)·(2 + 1188 + B_1 + B_2 + B_3)/budget + 𝔼 aux 𝔼 hashJ breakChance +
(Q_P + Q_dig + 3)·(Q_P + Q_dig + 3 + 2·Q')/2^256 + (C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`,
with `Q' = Q_T + Q + s₀ + 587`. The hypotheses are those of `key30_final_bytes_knowledge_real`. -/
theorem key30_final_bytes_knowledge_interleaved
    (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart) {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {full : Array Fq} (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Replay.root30 r) (registered : Registered30 r base)
    (inside : 586 < t) (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 T : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
        𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            (if Ran₀ (pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T) ∧
                Replay.verifyOpen ((pubOf30 r base (sessionOf one₀ H) s₀
                  (pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T)).withOracles fs
                    hash)
                  (A.eval (fun point => T point.val) H fs hash).2 = .verdict .accept
              then (1 : ℝ) else 0) ≤
      (𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
          𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
              Replay.Bytes 32 × (Fin 4 → F),
            𝔼 tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget
                (s₀ + t),
              (if Ran₀ (simPoint setup shape member base blocks A table aux hashJ) ∧
                  Replay.verifyOpen ((simPub setup shape member base blocks A table aux
                      hashJ).withOracles (jointFs setup shape member base blocks A table aux hashJ)
                      (fun x => (hashJ (.inl x)).1))
                    (jointOut setup shape A (jointSeen setup shape member base blocks A table aux
                      hashJ) hashJ).2 = .verdict .accept ∧
                  Verifies setup.ajtai setup.circuitKeys step packageWidths control
                    (head (played (jointProver setup shape member base blocks A aux hashJ)
                      table).first).statement
                    ((O₀).proof setup packageWidths step control Extract.Page.read head
                      (joinTower_shared member base blocks (s₀ + t) _)
                      (jointProver setup shape member base blocks A aux hashJ) budget table tape)
                then (1 : ℝ) else 0)) +
        (((tables + queries + s₀ + 587 : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
            (1622923 / (4096 * Fintype.card K) +
              ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                (1 / (fieldModulus : ℝ) ^ 2))) +
          ((tables + queries + s₀ + 587 : ℕ) + 1) *
            (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
          𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
              Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
            𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
                Replay.Bytes 32 × (Fin 4 → F),
              (O₀).breakChance setup packageWidths step control Extract.Page.read head
                (joinTower_shared member base blocks (s₀ + t) _)
                (jointProver setup shape member base blocks A aux hashJ) budget +
          ((sessions + digests + 3 : ℕ) : ℝ) *
            ((((sessions + digests + 3) + 2 * (tables + queries + s₀ + 587) : ℕ) : ℝ) /
              Fintype.card (Replay.Bytes 32)) +
          (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
            (fieldModulus : ℝ) ^ 4) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  have costs : 0 ≤ FinalVerifier.Setup.runCost S₀ shape := by
    rw [← FinalVerifier.Setup.costs_sum]
    refine add_nonneg (List.sum_nonneg fun cost member => ?_)
      (List.sum_nonneg (Compression.Verifier.backCosts_nonnegative _))
    rcases List.mem_append.mp member with early | last
    · exact Compression.Fresh.costs_nonnegative _ _ cost early
    · rw [List.mem_singleton.mp last]
      exact Compression.Verifier.tauError_nonneg
  have breaks : 0 ≤ 𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
        Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
      𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
        (O₀).breakChance setup packageWidths step control Extract.Page.read head
          (joinTower_shared member base blocks (s₀ + t) _)
          (jointProver setup shape member base blocks A aux hashJ) budget := by
    refine Finset.expect_nonneg fun aux _ => Finset.expect_nonneg fun hashJ _ => ?_
    unfold Opening.breakChance FinalAkita.breakChance
    exact Finset.expect_nonneg fun _ _ => Finset.expect_nonneg fun _ _ =>
      ite_nonneg zero_le_one le_rfl
  have proven : 0 ≤ 𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Bytes 32 × (Fin 4 → F),
          𝔼 tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget
              (s₀ + t),
            (if Ran₀ (simPoint setup shape member base blocks A table aux hashJ) ∧
                Replay.verifyOpen ((simPub setup shape member base blocks A table aux
                    hashJ).withOracles (jointFs setup shape member base blocks A table aux hashJ)
                    (fun x => (hashJ (.inl x)).1))
                  (jointOut setup shape A (jointSeen setup shape member base blocks A table aux
                    hashJ) hashJ).2 = .verdict .accept ∧
                Verifies setup.ajtai setup.circuitKeys step packageWidths control
                  (head (played (jointProver setup shape member base blocks A aux hashJ)
                    table).first).statement
                  ((O₀).proof setup packageWidths step control Extract.Page.read head
                    (joinTower_shared member base blocks (s₀ + t) _)
                    (jointProver setup shape member base blocks A aux hashJ) budget table tape)
              then (1 : ℝ) else 0) :=
    Finset.expect_nonneg fun _ _ => Finset.expect_nonneg fun _ _ => Finset.expect_nonneg
      fun _ _ => Finset.expect_nonneg fun _ _ => ite_nonneg zero_le_one le_rfl
  have rest : 0 ≤ ((tables + queries + s₀ + 587 : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
        (1622923 / (4096 * Fintype.card K) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))) +
      ((tables + queries + s₀ + 587 : ℕ) + 1) *
        (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
      ((sessions + digests + 3 : ℕ) : ℝ) *
        ((((sessions + digests + 3) + 2 * (tables + queries + s₀ + 587) : ℕ) : ℝ) /
          Fintype.card (Replay.Bytes 32)) +
      (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
        (fieldModulus : ℝ) ^ 4 :=
    add_nonneg (add_nonneg (add_nonneg (mul_nonneg (by positivity) (add_nonneg costs
      (by positivity))) (by positivity)) (by positivity)) (by positivity)
  by_cases possible : Replay.script base.layout base.plan = .ok base.ops ∧ setup.Laid shape ∧
      (FinalVerifier.Setup.params S₀ shape).witnessVars = r.vars
  · obtain ⟨scripted, laid, row⟩ := possible
    have law := interleaved_law setup shape member base blocks layout scripted inside A
      (fun o => if Ran₀ o.2.1 ∧ o.2.2 = .verdict .accept then (1 : ℝ) else 0)
    refine le_trans (le_of_eq law.symm) ?_
    have event : ∀ table aux hashJ,
        (if Ran₀ (Replay.Simulate.simulateDeps (jointResolve setup shape member base)
            (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
            (jointClosed setup shape base A) (fun _ => none) []).1.2.1 ∧
          (Replay.Simulate.simulateDeps (jointResolve setup shape member base)
            (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
            (jointClosed setup shape base A) (fun _ => none) []).1.2.2 = .verdict .accept
          then (1 : ℝ) else 0) =
        𝔼 tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget
            (s₀ + t),
          (if Ran₀ (simPoint setup shape member base blocks A table aux hashJ) ∧
              Replay.verifyOpen ((simPub setup shape member base blocks A table aux
                  hashJ).withOracles (jointFs setup shape member base blocks A table aux hashJ)
                  (fun x => (hashJ (.inl x)).1))
                (jointOut setup shape A (jointSeen setup shape member base blocks A table aux
                  hashJ) hashJ).2 = .verdict .accept
            then (1 : ℝ) else 0) := by
      intro table aux hashJ
      rw [Finset.expect_const Finset.univ_nonempty, Replay.Simulate.simulateDeps_oracle,
        Digest.Run.eval_closed, jointGame_eval]
    refine le_trans (le_of_eq (Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl
      fun aux _ => Finset.expect_congr rfl fun hashJ _ => event table aux hashJ)) ?_
    refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun aux _ =>
      Finset.expect_le_expect fun hashJ _ => Finset.expect_le_expect fun tape _ =>
        interleaved_split setup packageWidths step control shape member base blocks commitments head
          A apart layout terminalSetup expanded rootShape registered scripted inside sizes three
          fits table aux hashJ tape) ?_
    simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    have drawn := joinOpening_drawn setup packageWidths step control shape member base blocks
      commitments Extract.Page.read head laid row early apart
      (show finalRoot S₀ shape + 586 < s₀ + t by omega)
    have knowledge : ∀ (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
        (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F)),
        𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
          𝔼 tape : Tape (Address (Key30.Wire r K) (s₀ + t)) (Option Coord) (CodeSlot K) budget
              (s₀ + t),
            (if (O₀).accepts setup packageWidths step control Extract.Page.read head
                  (joinTower_shared member base blocks (s₀ + t) _)
                  (played (jointProver setup shape member base blocks A aux hashJ) table) ∧
                ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
                  (head (played (jointProver setup shape member base blocks A aux hashJ)
                    table).first).statement
                  ((O₀).proof setup packageWidths step control Extract.Page.read head
                    (joinTower_shared member base blocks (s₀ + t) _)
                    (jointProver setup shape member base blocks A aux hashJ) budget table tape)
              then (1 : ℝ) else 0) ≤
          ((tables + queries + s₀ + 587 : ℕ) + 1) * (FinalVerifier.Setup.runCost S₀ shape +
              (1622923 / (4096 * Fintype.card K) +
                ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                  (1 / (fieldModulus : ℝ) ^ 2))) +
            ((tables + queries + s₀ + 587 : ℕ) + 1) *
              (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
            (O₀).breakChance setup packageWidths step control Extract.Page.read head
              (joinTower_shared member base blocks (s₀ + t) _)
              (jointProver setup shape member base blocks A aux hashJ) budget := fun aux hashJ =>
      Opening.knowledge_spread setup packageWidths step control Extract.Page.read head
        (jointProver setup shape member base blocks A aux hashJ) premises keyBlocks coords drawn
        (jointProver_spread setup shape member base blocks A layout scripted aux hashJ _ bounded)
        positive
    have knowledgeAll := (expect_swap_le _ _ knowledge).trans_eq (expect_add_const _ _)
    have session := session_bad_sim_le setup shape member base blocks A layout scripted inside
      bounded
    have escape := joint_escaped_le setup shape member base blocks A layout scripted inside bounded
    linarith
  · refine le_trans (Replay.Simulate.expect_le_const _ 0 fun T =>
      Replay.Simulate.expect_le_const _ 0 fun H => Replay.Simulate.expect_le_const _ 0 fun fs =>
        Replay.Simulate.expect_le_const _ 0 fun hash => le_of_eq (ite_eq_right fun both =>
          possible ⟨by
            have found := Replay.scripted_of_accepted both.2
            exact found, laid_of_ran setup packageWidths step control shape Extract.Page.read head _
              both.1, row_of_ran setup packageWidths step control shape member base blocks
              commitments head _ both.1⟩)) ?_
    linarith

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
