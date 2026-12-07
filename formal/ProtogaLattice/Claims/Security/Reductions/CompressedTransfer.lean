import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Compression.History.Search
import ProtogaLattice.Proofs.IVC.Verifier.Registered.RegisteredDeterministic

/-! # Transfer to compressed verification -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit ProtogaLattice.Compression.Game

/-- A security bound carries to the reference verifier when every file it accepts also
passes the model with the same run length and endpoints on the same input bits. -/
theorem compressed_transfer_of_coverage {e k : ℕ} (h8 : 4+4<2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (reference model : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ)
    (covers : CompressedTransferSupport.CoversStatements h8 seed B spans reference model c)
    (transfer : OpenSecurity.compressed_opening_transfer h8 seed B spans S model c budget queries ε) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S reference c budget queries ε :=
  CompressedTransferSupport.transfer_of_coverage h8 seed B spans S c budget queries ε reference model covers transfer

/-- At a fixed registered kind-15 statement, a bound on real acceptance versus ideal
recovery of that statement is sufficient for compressed false-history transfer. -/
theorem kind15_transfer_from_recovery {e k : ℕ} (h8 : 4+4<2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span) (st : Fin k → CompressedPrefix.Statement)
    (valid : CompressedArgument.Bytes → Bool) (verify : (ℕ × ℕ) → Runs (v1Runs h8 (List.ofFn seed) B spans) →
      CompressedArgument.Argument (CompressedPrefix.Statement.steps ∘ st) valid → Bool)
    (c : Fin k) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (nonneg : 0≤ε)
    (estimate : ∀ (b : ℕ → ℕ) (A : Run b), budget.Admits b A →
      ∃ s : ProtogaLattice.Compression.Game.Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)), ¬ScheduledFile.hasHistory h8 seed B spans st c →
        chance (fun r => (ScheduledFile.checkedBits h8 seed B spans st valid verify (A (seedBits (List.ofFn seed)) r)).isSome) ≤
          prob s (restore S.game queries []) (ScheduledFile.recovered h8 seed B spans st c) + ε) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S (ScheduledFile.checkedBits h8 seed B spans st valid verify) c budget queries ε :=
  ScheduledFile.transfer h8 seed B spans st valid verify c S budget queries ε nonneg estimate

/-- The ideal v1 verifier requires at least 27k+9 logged draws for a batch of k runs.
Below that threshold transfer at a fixed registration bounds the real false-history event directly. -/
theorem compressed_query_floor_transfer {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (short : queries < k*27 + 9) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries ε ↔
      ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) r)) ≤ ε :=
  CompressedTransferSupport.below_floor_iff h8 seed B spans S verify c budget queries ε short

/-- Below the ideal query floor, count exactly the attack tapes whose accepted selected run
has no row-valid block history. The denominator is the number of tapes on the fixed seed. -/
theorem compressed_false_tape_count {e k : ℕ} (h8 : 4+4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (verify : CompressedHistorySearch.Files h8 seed B spans) (c : Fin k) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (short : queries < k*27+9) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries ε ↔ ∀ (bits : ℕ → ℕ) (A : Run bits),
      budget.Admits bits A → (CompressedHistorySearch.count h8 seed B spans verify c A : ℝ) ≤ ε * 2^(bits 256) :=
  CompressedHistorySearch.below_floor h8 seed B spans verify c S budget queries ε short

/-- If the finite verifier-and-history check passes for every bit string within the
attacker's bit-length cap, the selected run has zero transfer loss at every query allowance. -/
theorem compressed_history_certificate {e k : ℕ} (h8 : 4+4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (verify : CompressedHistorySearch.Files h8 seed B spans) (c : Fin k) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (budget : MachineProfile) (queries width : ℕ) (cap : OutputSupport.cap budget ≤ width)
    (checked : CompressedHistorySearch.certified h8 seed B spans verify c width = true) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries 0 :=
  CompressedHistorySearch.transfer_of_certified h8 seed B spans verify c S budget queries width cap checked

/-- Subunit transfer below the query floor forces that finite check to pass up to every
width the attacker can submit as a constant, including the constant machine's overhead. -/
theorem compressed_history_certificate_required {e k : ℕ} (h8 : 4+4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (verify : CompressedHistorySearch.Files h8 seed B spans) (c : Fin k) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (budget : MachineProfile) (queries width : ℕ) (ε : ℝ) (short : queries < k*27+9) (small : ε < 1)
    (space : width+14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n)
    (transfer : OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries ε) :
    CompressedHistorySearch.certified h8 seed B spans verify c width = true :=
  CompressedHistorySearch.certified_of_transfer h8 seed B spans verify c S budget queries width ε short small space time transfer

/-- Below the ideal query floor, subunit transfer loss gives a history for the selected run
of every file accepted by the supplied verifier within the stated machine budget. -/
theorem compressed_file_history {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (short : queries < k*27 + 9) (small : ε < 1)
    (transfer : OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries ε)
    (raw : List Bool) (space : raw.length + 14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n)
    {runs : Runs (v1Runs h8 (List.ofFn seed) B spans)} (accepted : verify raw = some runs) :
    ∃ ws : List ((v1Runs h8 (List.ofFn seed) B spans) c).types.Witness, ws.length = (runs c).steps ∧
      ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.ValidRun (runs c).z0 ws ∧
      ws.foldl ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.step (runs c).z0 = (runs c).zn :=
  CompressedTransferSupport.below_floor_file h8 seed B spans S verify c budget queries ε short small transfer raw space time accepted

/-- At a fixed registration, subunit transfer loss for every budget and query allowance
is equivalent to semantic validity of the selected run of every file accepted by the verifier. -/
theorem compressed_all_budgets_iff {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k)
    (ε : ℝ) (nonneg : 0 ≤ ε) (small : ε < 1) :
    (∀ p q, OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c p q ε) ↔
      ∀ raw runs, verify raw = some runs →
        ∃ ws : List ((v1Runs h8 (List.ofFn seed) B spans) c).types.Witness, ws.length = (runs c).steps ∧
          ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.ValidRun (runs c).z0 ws ∧
          ws.foldl ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.step (runs c).z0 = (runs c).zn :=
  CompressedTransferSupport.all_budgets_iff h8 seed B spans S verify c ε nonneg small

open Exec.IVC CompressedOneStepLoss CompressedArgument CompressedVerifiedFile

/-- For a nonempty batch of fixed blocks and public statements, one run represents the
whole-file false-history event for every setup seed, opening verifier, and submitted file.
A probability bound for that run applies to the batch under any joint distribution of seeds
and submissions. The choice of run is existential. -/
theorem kind15_any_false_history {k : ℕ} (nonempty : 0 < k) (B : Fin k → Block Params.v1Modulus 4)
    (st : Fin k → CompressedPrefix.Statement) :
    ∃ c : Fin k, ∀ {e} (K : Registry e k), K.blocks = B → K.statements = st → ∀ raw,
      (∃ i, verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify i raw) ↔
        verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c raw :=
  CompressedHistorySearch.across_registrations nonempty B st

/-- For a deterministic registered block, an accepted kind-15 file has a false history
exactly when the registered endpoint differs from the function iterated for the registered step count. -/
theorem kind15_deterministic_history {e k : ℕ} (K : Registry e k) (c : Fin k)
    (F : RegisteredDeterministic.State → RegisteredDeterministic.State) (A : AppCircuit Params.v1Modulus 4 F)
    (same : K.blocks c = A.block) (raw : List Bool) :
    verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c raw ↔ (K.verify raw).isSome ∧
      (K.statements c).zn ≠ F^[(K.statements c).steps] (K.statements c).z0 :=
  RegisteredDeterministic.real_event K c F A same raw

/-- At a registration with the correct deterministic endpoint the selected run has zero
false-history loss for every attack budget and query allowance. -/
theorem kind15_deterministic_transfer {e k : ℕ} (K : Registry e k) (c : Fin k)
    (F : RegisteredDeterministic.State → RegisteredDeterministic.State) (A : AppCircuit Params.v1Modulus 4 F)
    (same : K.blocks c = A.block) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (endpoint : (K.statements c).zn = F^[(K.statements c).steps] (K.statements c).z0)
    (budget : MachineProfile) (queries : ℕ) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries 0 :=
  RegisteredDeterministic.transfer K c F A same seed registered endpoint budget queries

/-- Below the ideal query floor, a single accepted file that fits the constant-output budget
makes subunit transfer equivalent to the correctness of the registered deterministic endpoint. -/
theorem kind15_deterministic_transfer_iff {e k : ℕ} (K : Registry e k) (c : Fin k)
    (F : RegisteredDeterministic.State → RegisteredDeterministic.State) (A : AppCircuit Params.v1Modulus 4 F)
    (same : K.blocks c = A.block) (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (short : queries < k*27+9)
    (nonneg : 0 ≤ ε) (small : ε < 1) (raw : List Bool) (accepted : (K.verify raw).isSome)
    (space : raw.length+14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n) :
    OpenSecurity.compressed_opening_transfer K.h8 seed K.blocks K.spans
      (CompressedOneStepTransfer.setupAt K registered) (CompressedOneStepTransfer.verifyAt K registered) c budget queries ε ↔
      (K.statements c).zn = F^[(K.statements c).steps] (K.statements c).z0 :=
  RegisteredDeterministic.below_floor_iff K c F A same seed registered budget queries ε short nonneg small raw accepted space time

end ProtogaLattice.Claims.Security
