import ProtogaLattice.Spec.Compression.Transfer.Lane
import ProtogaLattice.Implementation.Compression.Akita.Root.Key30Instances
import ProtogaLattice.Proofs.Compression.Akita.Transcript.AbsorbedWords

/-!
# Checkpoint-coupling transfer and AkitaKnowledge discharge over key30 breaks

Adapts the checkpoint-opening decomposition of SuperNeo PR #296 (`FinalAkita.final_sound`
and `Key30.Tower.extraction_le` at `5fd5f2ae`, Apache-2.0, see `NOTICE`) onto ProtogaLattice's
v1 lane compression verifier:
- `AkitaKey30Break` classifies extractor breaks into concrete Keccak digest collisions,
  concrete Keccak-f[1600] capacity collisions, concrete terminal L2 Module-SIS kernel vectors
  within the squared Euclidean bound `61,877,599,001,600` on the fixed-seed matrix loaded
  by `AkitaTerminalCheck.loadMatrix`. The other catalog entries describe parameters only.
- Transfer assumes a checkpoint coupling, its real acceptance law and bounds on the four loss events.
-/

namespace ProtogaLattice.Exec.IVC.Lane.SeededCheckpointTransfer

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open scoped BigOperators

attribute [local instance] fact_nonSquare_v1

structure TerminalMsisWitness where
  budget : ℕ
  A : AkitaTerminalCheck.Matrix
  v : AkitaTerminalCheck.Z
  loaded : AkitaTerminalCheck.loadMatrix budget = some A
  nz : v ≠ 0
  kernel : ∀ i, AkitaTerminalCheck.matVec A v i = 0
  energy : AkitaTerminalEnergy.vectorEnergy v ≤ 61877599001600

/-- Structured cryptographic break produced by an Akita `key30` checkpoint extractor. -/
inductive AkitaKey30Break where
  | digestCollision (left right : CompressedArgument.Bytes)
      (witness : AkitaTerminalFork.collision left right)
  | capacityCollision (left right : Array UInt64)
      (leftSize : left.size = 25) (rightSize : right.size = 25)
      (ne : left ≠ right)
      (cap : AkitaAbsorbedWords.CapacityEq (Keccak.keccakF left) (Keccak.keccakF right))
  | terminalMsis (witness : TerminalMsisWitness)

def AkitaKey30Break.IsDigest : AkitaKey30Break → Prop
  | .digestCollision .. => True
  | _ => False

def AkitaKey30Break.IsCapacity : AkitaKey30Break → Prop
  | .capacityCollision .. => True
  | _ => False

def AkitaKey30Break.IsMsis : AkitaKey30Break → Prop
  | .terminalMsis .. => True
  | _ => False

def AkitaKey30Break.msisInstance : AkitaKey30Break → Option AkitaKey30Instances.Instance
  | .terminalMsis .. => some ⟨64, 8, 256, true, 61877599001600⟩
  | _ => none

/-- An MSIS outcome supplies the terminal matrix and its short nonzero kernel witness.
`Below` compares the witness parameters with a catalog entry. -/
theorem AkitaKey30Break.pareto_dominated (b : AkitaKey30Break) (h : b.IsMsis) :
    ∃ w : TerminalMsisWitness, b = .terminalMsis w ∧
      ∃ inst, b.msisInstance = some inst ∧
        ∃ P ∈ AkitaKey30Instances.paretoInstances, inst.Below P := by
  cases b with
  | digestCollision => cases h
  | capacityCollision => cases h
  | terminalMsis w =>
      exact ⟨w, rfl, ⟨64, 8, 256, true, 61877599001600⟩, rfl,
        AkitaKey30Instances.terminalPareto,
        AkitaKey30Instances.key30_instances.2.2.2.2.2.2.2,
        AkitaKey30Instances.key30_instances.2.2.2.2.2.2.1⟩

def DigestBreak {α Cert : Type} {ideal : Game α} {queries : ℕ}
    (c : CheckpointOpening ideal queries Cert AkitaKey30Break) (ω : c.Tape) : Prop :=
  ∃ b : AkitaKey30Break, c.outcome ω = some (.inr b) ∧ b.IsDigest

def CapacityBreak {α Cert : Type} {ideal : Game α} {queries : ℕ}
    (c : CheckpointOpening ideal queries Cert AkitaKey30Break) (ω : c.Tape) : Prop :=
  ∃ b : AkitaKey30Break, c.outcome ω = some (.inr b) ∧ b.IsCapacity

def MsisBreak {α Cert : Type} {ideal : Game α} {queries : ℕ}
    (c : CheckpointOpening ideal queries Cert AkitaKey30Break) (ω : c.Tape) : Prop :=
  ∃ b : AkitaKey30Break, c.outcome ω = some (.inr b) ∧ b.IsMsis

theorem collision_le_split {α Cert : Type} {ideal : Game α} {queries : ℕ}
    (c : CheckpointOpening ideal queries Cert AkitaKey30Break) :
    @chance _ c.finite c.Collision ≤
      @chance _ c.finite (DigestBreak c) +
      @chance _ c.finite (CapacityBreak c) +
      @chance _ c.finite (MsisBreak c) := by
  classical
  let := c.finite
  unfold chance
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro ω _
  by_cases hc : c.Collision ω
  · simp only [hc, ↓reduceIte]
    obtain ⟨b, hb⟩ := hc
    cases b with
    | digestCollision l r w =>
        have hd : DigestBreak c ω := ⟨_, hb, trivial⟩
        simp only [hd, ↓reduceIte]
        have h1 : (0 : ℝ) ≤ if CapacityBreak c ω then 1 else 0 := by split <;> norm_num
        have h2 : (0 : ℝ) ≤ if MsisBreak c ω then 1 else 0 := by split <;> norm_num
        linarith
    | capacityCollision l r hl hr hne hcap =>
        have hk : CapacityBreak c ω := ⟨_, hb, trivial⟩
        simp only [hk, ↓reduceIte]
        have h1 : (0 : ℝ) ≤ if DigestBreak c ω then 1 else 0 := by split <;> norm_num
        have h2 : (0 : ℝ) ≤ if MsisBreak c ω then 1 else 0 := by split <;> norm_num
        linarith
    | terminalMsis w =>
        have hm : MsisBreak c ω := ⟨_, hb, trivial⟩
        simp only [hm, ↓reduceIte]
        have h1 : (0 : ℝ) ≤ if DigestBreak c ω then 1 else 0 := by split <;> norm_num
        have h2 : (0 : ℝ) ≤ if CapacityBreak c ω then 1 else 0 := by split <;> norm_num
        linarith
  · simp only [hc, ↓reduceIte]
    have h1 : (0 : ℝ) ≤ if DigestBreak c ω then 1 else 0 := by split <;> norm_num
    have h2 : (0 : ℝ) ≤ if CapacityBreak c ω then 1 else 0 := by split <;> norm_num
    have h3 : (0 : ℝ) ≤ if MsisBreak c ω then 1 else 0 := by split <;> norm_num
    linarith

theorem win_le_split {α Cert : Type} {ideal : Game α} {queries : ℕ}
    (c : CheckpointOpening ideal queries Cert AkitaKey30Break)
    (event : Option α → Prop) (reject : ¬ event none) :
    @chance _ c.finite (fun ω => event (c.actual ω)) ≤
      prob c.strategy (restore ideal queries []) event +
        (@chance _ c.finite c.Miss +
          @chance _ c.finite (DigestBreak c) +
          @chance _ c.finite (CapacityBreak c) +
          @chance _ c.finite (MsisBreak c)) := by
  have h1 := c.win_le event reject
  have h2 := collision_le_split c
  linarith

theorem falseHistory_reject {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ}
    [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (c : Fin k) :
    ¬ FalseHistory (X := X) c none := by
  rintro ⟨o, h, _⟩
  cases h

/-- Discharges `LaneFinal.AkitaKnowledge` from a family of `CheckpointOpening` couplings into
`AkitaKey30Break`, separating accepted extractor misses, digest collisions, Keccak capacity
collisions, and short nonzero kernel witnesses for the fixed terminal matrix. -/
theorem akita_knowledge_of_checkpoint
    {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {Real Cert : Type} {winsOf : Real → ℝ}
    (S : CompressSetup X) (event : Option (Option (Outcome X)) → Prop)
    (reject : ¬ event none) (queries : ℕ)
    (εMiss εDigest εCap εMsis : ℝ)
    (couple : Real → CheckpointOpening S.game queries Cert AkitaKey30Break)
    (realLaw : ∀ real, winsOf real =
      @chance _ (couple real).finite (fun ω => event ((couple real).actual ω)))
    (miss : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ εMiss)
    (digest : ∀ real, @chance _ (couple real).finite (DigestBreak (couple real)) ≤ εDigest)
    (cap : ∀ real, @chance _ (couple real).finite (CapacityBreak (couple real)) ≤ εCap)
    (msis : ∀ real, @chance _ (couple real).finite (MsisBreak (couple real)) ≤ εMsis) :
    AkitaKnowledge winsOf S event queries (εMiss + εDigest + εCap + εMsis) := by
  intro real
  refine ⟨(couple real).strategy, ?_⟩
  rw [realLaw real]
  have h := win_le_split (couple real) event reject
  have hm := miss real
  have hd := digest real
  have hc := cap real
  have hs := msis real
  linarith

open Classical in
/-- Compressed knowledge soundness given a checkpoint coupling with the real acceptance law and bounds on its miss, digest, capacity and Module-SIS events. -/
theorem v1_compressed_knowledge_of_checkpoint
    {ℓz k : ℕ} {h8 : 4 + 4 < 2 ^ ℓz}
    (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Span) (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (S : CompressSetup (v1Runs h8 seed B spans))
    (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result (v1Runs h8 seed B spans)) → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) Admitted StageAdmitted Efficient)
    {Cert : Type} (Q : ℕ)
    (cp : CheckpointOpening S.game Q Cert AkitaKey30Break)
    (hs : StageAdmitted ((S.adversary cp.strategy Q c).stageSplit
      (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)))
    (history εMiss εDigest εCap εMsis : ℝ)
    (realLaw : history = @chance _ cp.finite (fun ω => FalseHistory c (cp.actual ω)))
    (miss : @chance _ cp.finite cp.Miss ≤ εMiss)
    (digest : @chance _ cp.finite (DigestBreak cp) ≤ εDigest)
    (cap : @chance _ cp.finite (CapacityBreak cp) ≤ εCap)
    (msis : @chance _ cp.finite (MsisBreak cp) ≤ εMsis) :
    ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme
        (v1LaneRelations h8 seed (B c) (spans c))
        ((S.adversary cp.strategy Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        history ≤ 63 * ε + Q * (1 / 2 ^ 120) + (εMiss + εDigest + εCap + εMsis) +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape := by
  have hakita : history ≤ prob cp.strategy (restore S.game Q []) (FalseHistory c) +
      (εMiss + εDigest + εCap + εMsis) := by
    rw [realLaw]
    have h := win_le_split cp (FalseHistory c) (falseHistory_reject c)
    linarith
  exact v1Lane_knowledgeSound_compressed_real (h8 := h8) seed B spans hB S prem c hA hcl
    cp.strategy Q hs history (εMiss + εDigest + εCap + εMsis) hakita

/-- Fixed-seed `CompressedOpeningTransfer` discharged by a genuine `CheckpointOpening`
coupling into `AkitaKey30Break` for every admitted attacker. -/
theorem fixed_transfer_of_checkpoint
    {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ)
    {Cert : Type} (εMiss εDigest εCap εMsis : ℝ)
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      ∃ cp : CheckpointOpening S.game queries Cert AkitaKey30Break,
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c
          (A (seedBits (List.ofFn seed)) r)) =
          @chance _ cp.finite (fun ω => FalseHistory c (cp.actual ω)) ∧
        @chance _ cp.finite cp.Miss ≤ εMiss ∧
        @chance _ cp.finite (DigestBreak cp) ≤ εDigest ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ εCap ∧
        @chance _ cp.finite (MsisBreak cp) ≤ εMsis) :
    CompressedOpeningTransfer h8 seed B spans S verify c attackCost queries
      (εMiss + εDigest + εCap + εMsis) := by
  intro bits A adm
  obtain ⟨cp, hlaw, hmiss, hdig, hcap, hmsis⟩ := couple bits A adm
  refine ⟨cp.strategy, ?_⟩
  rw [hlaw]
  have h := win_le_split cp (FalseHistory c) (falseHistory_reject c)
  linarith

/-- Seeded `SeededCompressedOpeningTransfer` discharged by per-seed `CheckpointOpening`
couplings into `AkitaKey30Break` whose average miss, digest-collision, capacity-collision,
and fixed-terminal-matrix Module-SIS break probabilities across all `2^256` seeds are bounded by
`εMiss`, `εDigest`, `εCap`, and `εMsis`. -/
theorem seeded_transfer_of_checkpoint
    {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : (seed : Fin 32 → UInt8) → CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : (seed : Fin 32 → UInt8) → List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ)
    {Cert : Type} (εMiss εDigest εCap εMsis : ℝ)
    (nontrivial : ∀ seed, ∃ raw runs, verify seed raw = some runs)
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      ∃ cp : (seed : Fin 32 → UInt8) → CheckpointOpening (S seed).game queries Cert AkitaKey30Break,
        (∀ seed,
          chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans (verify seed) c
            (A (seedBits (List.ofFn seed)) r)) =
            @chance _ (cp seed).finite (fun ω => FalseHistory c ((cp seed).actual ω))) ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (cp seed).Miss) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εMiss ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (DigestBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εDigest ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (CapacityBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εCap ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (MsisBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εMsis) :
    SeededCompressedOpeningTransfer h8 B spans S verify c attackCost queries
      (εMiss + εDigest + εCap + εMsis) := by
  refine ⟨nontrivial, ?_⟩
  intro bits A adm
  obtain ⟨cp, hlaw, hmiss, hdig, hcap, hmsis⟩ := couple bits A adm
  refine ⟨fun seed => (cp seed).strategy, ?_⟩
  let N : ℝ := (Fintype.card (Fin 32 → UInt8) : ℝ)
  have hN : 0 ≤ N := Nat.cast_nonneg _
  have hpoint (seed : Fin 32 → UInt8) :
      chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans (verify seed) c
        (A (seedBits (List.ofFn seed)) r)) ≤
      prob (cp seed).strategy (restore (S seed).game queries []) (FalseHistory c) +
        (@chance _ (cp seed).finite (cp seed).Miss +
          @chance _ (cp seed).finite (DigestBreak (cp seed)) +
          @chance _ (cp seed).finite (CapacityBreak (cp seed)) +
          @chance _ (cp seed).finite (MsisBreak (cp seed))) := by
    rw [hlaw seed]
    exact win_le_split (cp seed) (FalseHistory c) (falseHistory_reject c)
  have hsum := Finset.sum_le_sum fun seed (_ : seed ∈ (Finset.univ : Finset (Fin 32 → UInt8))) =>
    hpoint seed
  have hdiv :
      (∑ seed : Fin 32 → UInt8,
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans (verify seed) c
          (A (seedBits (List.ofFn seed)) r))) / N ≤
      (∑ seed : Fin 32 → UInt8,
        (prob (cp seed).strategy (restore (S seed).game queries []) (FalseHistory c) +
          (@chance _ (cp seed).finite (cp seed).Miss +
            @chance _ (cp seed).finite (DigestBreak (cp seed)) +
            @chance _ (cp seed).finite (CapacityBreak (cp seed)) +
            @chance _ (cp seed).finite (MsisBreak (cp seed))))) / N :=
    div_le_div_of_nonneg_right hsum hN
  simp only [Finset.sum_add_distrib, add_div] at hdiv
  change _ / N ≤ _ / N + _
  linarith

end ProtogaLattice.Exec.IVC.Lane.SeededCheckpointTransfer
