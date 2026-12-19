import ProtogaLattice.Proofs.Compression.Batch.WholeFile

/-! # Ten-bit joint error for the affine batch protocol -/

namespace ProtogaLattice.Claims.CompressedHistory

open RoK.Batch RoK.Batch.Gates RoK.Batch.Profile Exec.IVC.Lane Finset
open scoped Classical BigOperators RoK.Batch
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096
attribute [local irreducible] Check verify decode Profile.Verify

variable {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
  {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Prover k)
  (s : Tape → SampleSpace (Row k) → Request k)

/-- For a fixed registration and encoding, draw the private tape, matrix and oracle
independently and uniformly. Each tape selects a circuit before setup. The statement may
depend on all three draws. Failure means accepting any lane with no valid execution. -/
theorem affine_ten (adm : ∀ r, Admitted (A r) (2^72))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    (𝔼 r, 𝔼 M, 𝔼 O, if P.Verify enc M O (s r (M,O)) (A r (M,O)) ∧
        ∃ c, let S := (v1Runs P.h8 ScheduledFile.pinnedSeed P.app P.spans c).scheme
             let u := s r (M,O) c
             ¬∃ ws, ws.length = u.steps ∧ S.ValidRun u.z0 ws ∧ ws.foldl S.step u.z0 = u.zn
      then (1:ℝ) else 0) < 1/2^10 :=
  RoK.Batch.affine_ten P enc A s adm (@hard)

/-- The reader and reporter share the original execution and private replays. Loss is
joint acceptance and failure to open the outer tags, recover all active v1 fresh
and running openings, or recover a valid history for each submitted lane. The circuit
returns the original proof bits, raw tables, kernel candidate, application witness
coordinates and masks. The mathematical openings also fill the registered ideal tables.
Each requested length selects the corresponding active prefix. -/
theorem affine_recovery (adm : ∀ r, Admitted (A r) (2^72))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    (∀ r (T : Fin (2^42) → Coins), Build id ∅ (P.extract (A r) T) (2^116)) ∧
    (𝔼 r, 𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins,
      if P.Lost enc (A r) (s r (M,O)) (M,O) T then (1:ℝ) else 0) ≤ replayError + 1/2^12 ∧
    replayError + 1/2^12 < 1/2^10 :=
  RoK.Batch.affine_recovery P enc A s adm (@hard)

/-- Sizes are averaged over private tapes. Each tape's size covers every setup and
oracle, including any preprocessing that uses them. -/
theorem affine_mean_ten (size : Tape → ℕ) (adm : ∀ r, Admitted (A r) (size r))
    (small : meanSize size ≤ 2^61) (hard : MatrixMSIS (2^116) (1/2^12)) :
    P.success enc A s ≤ replayError + 1/2^12 + meanSize size / (2^72+1) ∧
    P.success enc A s < 1/2^10 :=
  RoK.Batch.affine_mean_ten P enc A s size adm small (@hard)

/-- The caller can supply any byte string, even as a function of the full setup,
oracle and tape. Acceptance requires an exact public header and the original proof
bits under the explicit affine layout. The work bound prices the producer. -/
theorem affine_bytes (header : Tape → SampleSpace (Row k) → List UInt8)
    (size : Tape → ℕ) (adm : ∀ r, Admitted (A r) (size r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.Posted M O (header r (M,O)) (A r (M,O)) s ∧ P.Invalid s
      then (1:ℝ) else 0
    (p - (replayError + 1/2^12)) * (2^72+1) ≤ meanSize size ∧
    (meanSize size ≤ 2^61 → p < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize size) :=
  RoK.Batch.affine_bytes P A header size adm (@hard)

/-- Local gates and oracle calls have separate mean budgets. A tape selects both
bounds before setup. Every overrun costs one full failure. Otherwise we charge
acceptance with any missing opening or history on the original public header.
The matrix solver pays for simulating all calls and private copies. -/
theorem affine_queries (header : Tape → SampleSpace (Row k) → List UInt8)
    (gates calls : Tape → ℕ)
    (adm : ∀ r, Meter (Query k) ∅ (A r) (gates r) (calls r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.Posted M O (header r (M,O)) (A r (M,O)) s ∧ P.Invalid s
      then (1:ℝ) else 0
    let loss := 𝔼 r, P.deliveryLoss (A r) (header r) (n r)
    (∀ r, n r ≤ 2^76 → ∀ T : Fin (planFor (n r)).attempts → Coins,
      Build id ∅ (P.extract (A r) T) (2^116)) ∧
    p ≤ loss ∧
    loss ≤ replayError + 1/2^12 + (meanSize gates + meanSize calls * 2^53) / 2^76 ∧
    (meanSize gates ≤ 2^63 → meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize gates + meanSize calls) :=
  RoK.Batch.affine_queries P A header gates calls adm (@hard)

/-- The verifier checks one arbitrary byte string for exact encoding. The circuit
produces Packet.body on every setup and oracle. For pricing, Packet.byteRead
zero-fills missing bits and ignores excess bits. Header and length are free
subject to this constraint. Loss includes every overrun and each accepted file
missing an original opening or a valid application history across the batch. -/
theorem affine_file
    (file : Tape → SampleSpace (Row k) → List UInt8) (gates calls : Tape → ℕ)
    (adm : ∀ r, Meter (Query k) ∅ (fun ω => Packet.body k (file r ω)) (gates r) (calls r))
    (hard : MatrixMSIS (2^116) (1/2^12)) :
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.verifyFile M O (file r (M,O)) = some s ∧ P.Invalid s
      then (1:ℝ) else 0
    let loss := 𝔼 r, P.fileLoss (file r) (n r)
    (∀ r, n r ≤ 2^76 → ∀ T : Fin (planFor (n r)).attempts → Coins,
      Build id ∅ (P.extract (fun ω => Packet.body k (file r ω)) T) (2^116)) ∧
    p ≤ loss ∧ loss ≤ replayError + 1/2^12 + (meanSize gates + meanSize calls * 2^53) / 2^76 ∧
    (meanSize gates ≤ 2^63 → meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ meanSize gates + meanSize calls) :=
  RoK.Batch.affine_file P file gates calls adm (@hard)

open Reference in
theorem affine_reference (z : Starts) :
    let code := profile.encoding
    let honest := prover z code
    Meter (Query 32) ∅ honest (2^55) 1 ∧ Admitted honest (2^55) ∧
    (𝔼 M, 𝔼 O, if profile.Verify code M O (publicInputs z) (honest (M,O))
      then (1:ℝ) else 0) = 1 ∧
    (∀ M O, profile.Recovered code (publicInputs z) M O (honest (M,O))
      (readTables honest (M,O) distinctTrials)) ∧
    (𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins, if readTables honest (M,O) T ≠
      profile.tables (runs z) then (1:ℝ) else 0) ≤ replayError :=
  RoK.Batch.affine_reference z

end ProtogaLattice.Claims.CompressedHistory
