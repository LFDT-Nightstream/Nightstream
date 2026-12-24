import ProtogaLattice.Proofs.IVC.Scheme.V2Key28
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # Open security obligations for the rank-16 recursive lane

These declarations state the open computational obligations for the key28 profile without
proving them. As in `Claims/Security/Open/Security.lean`, `verifyOpening`, `δ`, `ε`, and the
cost profiles are caller-supplied parameters: an always-rejecting `verifyOpening` callback or an
oversized error budget satisfies the propositions vacuously, and concrete key28 Akita opening
verification remains unformalized in Lean. -/

namespace ProtogaLattice.Claims.OpenSecurity

open Exec Exec.Circuit Exec.IVC Exec.IVC.AdaptiveFoldGame Math Protocols.IVC Compression.Game
open scoped BigOperators

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)

/-- For the specified honest input distribution, charge four eight-bit searches per frame,
including the base. The excess over the uniform-draw bound is the Poseidon2 loss. -/
def bounded_nonce_poseidon2_completeness {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (start : Ω → (v2Key28LaneIVC h8 seed B spans).types.State)
    (history : Ω → List (v2Key28LaneIVC h8 seed B spans).types.Witness)
    (depth : ℕ) (δ : ℝ) : Prop :=
  V2Key28LaneFits h8 B spans → B.FitsSpans spans → depth ≤ 64 →
  (∀ ω, (v2Key28LaneScheme h8 seed B spans).ValidRun (start ω) (history ω) ∧ (history ω).length ≤ depth) →
  chance (fun ω => Key28.NoncesFound (v2Key28LaneIVC h8 seed B spans) (start ω)
    (Circuit.Key28.write (v2Key28LaneBase h8 seed B spans)) (history ω) = false) ≤
    ((4 * (depth + 1) : ℕ) : ℝ) / ((2 ^ 128 : ℕ) : ℝ) + δ

/-- Bound adaptive hits on a preselected bad set per transcript using the actual five-word
Poseidon2 draw. The caller fixes the transcript distribution, admitted strategies and loss. -/
def bounded_nonce_poseidon2_grinding {Ω Tr : Type} [Fintype Ω] [Nonempty Ω]
    (requests : Ω → Tr → Fin 5 → Fin Params.v1Modulus) (bad : Tr → Finset (NegaQ Params.v1Modulus 64))
    (admitted : (Ω → RoK.OracleComp (Tr × Fin 256) (Fin 5 → Fin Params.v1Modulus) Unit) → Prop)
    (queries bound : ℕ) (δ : ℝ) : Prop :=
  (∀ t, (bad t).card ≤ bound) → ∀ A, admitted A → (∀ ω, (A ω).QueryBound queries) →
    chance (fun ω => (A ω).Escapes (fun t _ => badDraws (bad t.1))
      (fun t => boundedNonceDraw (Duplex.bytesOfElems (List.ofFn (requests ω t.1)))
        (Fin.ofNat Params.v1Modulus t.2.val))) ≤
      queries * ((1 + 1 / ((2 ^ 171 : ℕ) : ℝ)) * bound / ((5 ^ 64 : ℕ) : ℝ) : ℝ) + δ

open Exec.IVC.Lane

variable {k : ℕ} (c : Fin k) (commitment prefixes : List UInt8)
  (verifyOpening : Key28File.VerifyOpening)

/-- Transfer false histories to restoration on the selected row and the same proof bytes.
The simulator's split stage must satisfy fold admission. -/
def key28_compressed_opening_transfer (st : Fin k → Key28File.Statement)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ)
    (admitted : Stage (Key28.types (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans))
      (Key28.Result (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans) k) → Prop) : Prop :=
  let X := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans
  let S := v2Key28LaneScheme h8 ScheduledFile.pinnedSeed B spans
  let R := v2Key28LaneRelations h8 ScheduledFile.pinnedSeed B spans
  ∀ row, Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) = some row →
  ∀ bits (A : Run bits), budget.Admits bits A →
    let submit := fun r => A (seedBits ScheduledFile.pinnedSeed) r
    let game := fun r => Key28File.stockSetup st commitment prefixes h8 B spans row (submit r)
    ∃ sim : (Fin (bits (seedBits ScheduledFile.pinnedSeed).length) → Bool) → Strategy (Key28.Result X k),
      (∀ r, admitted ((Key28.adversary X c (game r) (sim r) queries).stageSplit S R
        (Key28.extractOf X c (game r)))) ∧
      chance (fun r =>
        let raw := submit r
        ∃ runs : Lane.Runs (Key28.lanes X k),
          Key28File.verifyStockRegisteredBits st commitment prefixes h8 B spans verifyOpening raw = some runs ∧
          ¬ ∃ ws : List X.types.Witness, ws.length = (runs c).steps ∧ S.ValidRun (runs c).z0 ws ∧
            ws.foldl X.F (runs c).z0 = (runs c).zn) ≤
        (∑ r, prob (sim r) (restore (game r).game queries []) (Key28.FalseHistory X c)) /
          Fintype.card (Fin (bits (seedBits ScheduledFile.pinnedSeed).length) → Bool) + ε

/-- One extractor per attacker must recover histories across all submitted batches.
Each submission encodes the statements and proof together. -/
def key28_history_recovery (submission : Encoding ((Fin k → Key28File.Statement) × List Bool))
    (history : Encoding (List (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans).types.Witness))
    (attackCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  let X := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans
  let S := v2Key28LaneScheme h8 ScheduledFile.pinnedSeed B spans
  ∀ bits (A : Run bits), attackCost.Admits bits A →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      (𝔼 r, loss (fun _ raw out =>
        ∃ st proof, ∃ runs : Lane.Runs (Key28.lanes X k),
          submission.decode raw = some (st, proof) ∧
          Key28File.verifyStockRegisteredBits st commitment prefixes h8 B spans verifyOpening proof = some runs ∧
          ¬ ∃ ws : List X.types.Witness, history.decode out = some ws ∧ ws.length = (runs c).steps ∧
            S.ValidRun (runs c).z0 ws ∧ ws.foldl X.F (runs c).z0 = (runs c).zn)
        A E ScheduledFile.pinnedSeed r) ≤ ε

end ProtogaLattice.Claims.OpenSecurity
