import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Security.ModuleSIS.BreakOnly
import ProtogaLattice.Implementation.IVC.Verifier.Clear.HistoryBudget
import ProtogaLattice.Proofs.History.Extraction.DeterministicHistory
import ProtogaLattice.Proofs.History.Extraction.Capacity
import ProtogaLattice.Proofs.History.Extraction.SourceHistory

/-! # Keyed extraction and history budgets -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

/-- At the capped terminal-table profiles, the hash premise need only bound collisions
whose first preimage carries the verified setup key. The second key comes from the opening. -/
theorem adaptive_history_keyed (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) (δhash δmsis : ℚ)
    (hash : KeyedStateHash.state_hash_advantage wire (TerminalReduction.jointProfile (min depth 64) wire attack) δhash)
    (msis : OpenSecurity.msis_advantage wire (TerminalReduction.jointProfile (min depth 64) wire attack) δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile (min depth 64) wire attack)
      (δhash + δmsis) :=
  KeyedStateHash.adaptive_history_any_depth depth wire attack δhash δmsis hash msis

/-- Witness recovery at the capped table profiles from keyed Poseidon2 and seeded Module-SIS
bounds on the 32-byte setup distribution. The capped reporter table exceeds `2^256` control so
each advantage floor is at least 1 (`PrimitiveSecurity.framed_history_budget_limit`), and the
unkeyed accumulator branch admits a polytime non-uniform break
(`PrimitiveSecurity.keyed_structured_polytime_limit`). Prefer `PrimitiveSecurity.compact_keyed_history`. -/
theorem adaptive_history_from_keyed_primitives (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (enc : Encoding SpongePair) (attack hashProfile msisProfile : MachineProfile) (δhash δmsis : ℚ)
    (hashCost : ProjectedWithin (spongeOutput wire enc)
      (TerminalReduction.jointProfile (min depth 64) wire attack) hashProfile)
    (msisCost : ProjectedWithin (vectorOutput wire)
      (TerminalReduction.jointProfile (min depth 64) wire attack) msisProfile)
    (hash : BoundedSuccess (KeyedStateHash.domainCollision enc) hashProfile δhash)
    (msis : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS) msisProfile δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile (min depth 64) wire attack)
      (δhash + δmsis) :=
  KeyedStateHash.adaptive_history_from_keyed_primitives
    depth wire enc attack hashProfile msisProfile δhash δmsis hashCost msisCost hash msis

/-- A fixed collision frame wins the setup-key game exactly when it wins the ordinary collision
game and its first key equals the embedded application's key at the sampled setup. -/
theorem framed_keyed_collision (base : Exec.IVC.AdaptiveFoldGame.Wire)
    (header : Encoding FramedStateHash.Header) (seed : List UInt8) (metadata : FramedStateHash.Header)
    (data : FramedStateHash.Data × FramedStateHash.Data) :
    let bytes := FramedStateHash.encode header (FramedStateHash.unpack [] metadata data)
    KeyedStateHash.wins (FramedStateHash.wire base header) seed bytes ↔
      collisionWins (FramedStateHash.wire base header) [] bytes ∧
        data.1.1 = (metadata.1.scheme seed).key :=
  KeyedStateHash.framed_win_iff base header seed metadata data

/-- A table wide enough to report a seeded Module-SIS solution for each supported positive
claim needs only the Module-SIS bound at the charged reporter profile. It returns the empty
history for accepted zero-step claims. -/
theorem adaptive_history_break_only (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) (width : ℕ) (δ : ℚ)
    (fits : BreakOnly.width wire attack ≤ width)
    (msis : OpenSecurity.msis_advantage wire (TerminalTable.jointProfile attack 0 width) δ) :
    OpenSecurity.adaptive_ivc depth wire attack (TerminalTable.extractProfile attack 0 width) δ :=
  BreakOnly.adaptive_history depth wire attack width δ fits msis

/-- With framed Module-SIS evidence, one positive-step statement decoded within the attack
cap makes a complete per-seed solution table fit the break-only reporter profile.
Every Module-SIS advantage bound at that profile is then at least one. -/
theorem break_only_framed_limit (base : Exec.IVC.AdaptiveFoldGame.Wire) (app : Encoding Application)
    (attack : MachineProfile) (z : OutputSupport.Seed) (raw : List Bool)
    (size : raw.length ≤ OutputSupport.cap attack) (a : Application)
    (c : TerminalReduction.ClaimAt a (List.ofFn z))
    (decoded : (base.statement (List.ofFn z)).decode raw = some ⟨a,c⟩)
    (positive : 0 < c.steps) (width : ℕ) (δ : ℚ)
    (fits : BreakOnly.width (FramedMSIS.wire base app) attack ≤ width)
    (msis : OpenSecurity.msis_advantage (FramedMSIS.wire base app) (TerminalTable.jointProfile attack 0 width) δ) :
    1 ≤ δ :=
  BreakOnly.framed_limit base app attack z raw size a c decoded positive width δ fits msis

/-- At the charged table budget, witness-only extraction through any finite depth has
loss at most ε exactly when accepted claims with no valid witness history have probability at most ε. -/
theorem adaptive_history_iff_unattainable (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) (ε : ℚ) :
    OpenSecurity.adaptive_ivc depth wire attack (HistorySelection.profile depth wire attack) ε ↔
      BoundedSuccess (HistorySelection.unattainable depth wire) attack ε :=
  HistorySelection.characterization depth wire attack ε

/-- For a decoded application implementing F, the witness-only obstruction is acceptance
within the depth bound with an endpoint different from the stated iterate of F. -/
theorem deterministic_history_failure
    {F : (Fin 4 → Fin Params.v1Modulus) → Fin 4 → Fin Params.v1Modulus}
    (a : Application) (A : AppCircuit Params.v1Modulus 4 F) (same : a.block = A.block)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (raw : List Bool)
    (decoded : (wire.statement seed).decode raw = some ⟨a,c⟩) :
    HistorySelection.unattainable depth wire seed raw ↔
      c.steps ≤ depth ∧ (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧ c.zn ≠ F^[c.steps] c.z0 :=
  DeterministicHistory.unattainable_iff a A same seed c depth wire raw decoded

/-- The adaptive witness selector searches the rows of any decoded fitting block. Success
returns a valid history of exactly the claimed length. Failure rules out every such history. -/
theorem block_history_search (a : Application) (seed : List UInt8) (c : BlockHistoryGame.Statement a seed) :
    (∀ ws, BlockHistoryGame.recover a seed c = some ws → (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c) ∧
    (BlockHistoryGame.recover a seed c = none ↔ ¬ ∃ ws, (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c) :=
  BlockHistoryGame.recovery a seed c

/-- For each admitted attacker a deterministic pre-setup table can return at most the
specified number of bits. Its loss is exactly the probability of acceptance without a
valid history whose encoding fits that width. -/
theorem adaptive_history_fitting_output (depth width : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack : MachineProfile) {b : ℕ → ℕ} (A : Run b) (ok : attack.Admits b A) :
    ∃ E : Run (fun _ => 0), (TerminalTable.extractProfile attack 0 width).Admits (fun _ => 0) E ∧
      HistoryCapacity.FitsOutputs width b E ∧
      advantage 32 (missingHistory wire depth) A E = evidenceChance 32 A (HistoryCapacity.noFittingHistory depth width wire) ∧
      ∀ {e : ℕ → ℕ} (other : Run e), HistoryCapacity.FitsOutputs width b other →
        advantage 32 (missingHistory wire depth) A E ≤ advantage 32 (missingHistory wire depth) A other :=
  HistoryCapacity.best depth width wire attack A ok

/-- Any admitted randomized extractor pays for statements with no fitting history
through its missing-history probability or its expected output capacity on the actual framed input. -/
theorem adaptive_history_output_floor (depth width : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (extract : MachineProfile) {b e : ℕ → ℕ} (A : Run b) (E : Run e) (ok : extract.Admits e E) :
    evidenceChance 32 A (HistoryCapacity.noFittingHistory depth width wire) ≤ advantage 32 (missingHistory wire depth) A E +
      (meanOutputBudget extract (framedLength 256 (b 256)) : ℚ) / (width+1) :=
  HistoryCapacity.budget_loss depth width wire extract A E ok

/-- For a decoded block compiled from a source program, the obstruction is acceptance
within the depth bound when no sequence of private advice reaches the claimed endpoint. -/
theorem compiled_history_failure (a : Application) (p : Exec.IVC.CompilerModel.Source)
    (same : a.block = Exec.IVC.CompilerModel.LaneBlockCompiler.block p.val)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire) (raw : List Bool)
    (decoded : (wire.statement seed).decode raw = some ⟨a,c⟩) :
    HistorySelection.unattainable depth wire seed raw ↔
      c.steps ≤ depth ∧ (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
      ¬ SourceHistory.Executes p c.steps c.z0 c.zn :=
  SourceHistory.unattainable_iff a p same seed c depth wire raw decoded

/-- On the framed clear-proof wire, an attacker that cannot emit the tagged positive
proof has zero witness-only loss at every depth with the 14-unit empty-history extractor. -/
theorem clear_history_output_cutoff (base : Exec.IVC.AdaptiveFoldGame.Wire)
    (header : Encoding ClearHistoryBudget.Header) (depth : ℕ) (attack : MachineProfile)
    (small : OutputSupport.cap attack < ClearHistoryBudget.payloadBits) :
    OpenSecurity.adaptive_ivc depth (ClearHistoryBudget.wire base header) attack ZeroDepth.profile 0 :=
  ClearHistoryBudget.short base header depth attack small

/-- Charging the mean output capacity gives a bound for every attack profile on the same clear-proof wire. -/
theorem clear_history_output_budget (base : Exec.IVC.AdaptiveFoldGame.Wire)
    (header : Encoding ClearHistoryBudget.Header) (depth : ℕ) (attack : MachineProfile) :
    OpenSecurity.adaptive_ivc depth (ClearHistoryBudget.wire base header) attack ZeroDepth.profile
      ((meanOutputBudget attack 256 : ℚ) / ClearHistoryBudget.payloadBits) :=
  ClearHistoryBudget.mean base header depth attack

end ProtogaLattice.Claims.Security
