import ProtogaLattice.Proofs.History.Extraction.Adaptive.HistorySelection
import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge

/-!
# The depth accepted by the v1 clear verifier

The positive branch of `LaneIVC.verify` uses `index_lt_of_laneFsCheck` on
the last fold's index, one less than the claimed step count.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ClearVerifierDepth

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

theorem accepted_steps (a : Application) (seed : List UInt8)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (accepted : clearAccepts a seed c) : c.steps ≤ 64 := by
  let X := a.lane seed
  rcases c with ⟨n,z0,zn,p⟩
  change X.verify n z0 zn p = .ok () at accepted
  change n ≤ 64
  cases p with
  | none =>
    by_cases zero : n = 0
    · omega
    · simp only [LaneIVC.verify,zero,false_and,↓reduceIte] at accepted
      cases accepted
  | some p =>
    by_cases zero : n = 0
    · omega
    simp only [LaneIVC.verify,zero,↓reduceIte] at accepted
    split at accepted
    · cases accepted
    · cases fold : laneFsCheck X.xof X.dk.cs X.b X.L X.idx X.bits
          ⟨X.pp,n-1,p.running,p.fresh.1,p.fresh.2⟩ (encodeStackProof p.proof) with
      | error _ => rw [fold] at accepted; cases accepted
      | ok _ =>
        have index : n - 1 < X.L := index_lt_of_laneFsCheck fold
        change n - 1 < 64 at index
        omega

theorem missing_iff (wire : Wire) (depth : ℕ) (seed : List UInt8) (raw output : List Bool) :
    missingHistory wire depth seed raw output ↔ missingHistory wire (min depth 64) seed raw output := by
  constructor
  · rintro ⟨a,c,decoded,within,accepted,absent⟩
    exact ⟨a,c,decoded,le_min within (accepted_steps a seed c accepted),accepted,absent⟩
  · rintro ⟨a,c,decoded,within,accepted,absent⟩
    exact ⟨a,c,decoded,within.trans (Nat.min_le_left ..),accepted,absent⟩

theorem unattainable_iff (wire : Wire) (depth : ℕ) (seed : List UInt8) (raw : List Bool) :
    HistorySelection.unattainable depth wire seed raw ↔
      HistorySelection.unattainable (min depth 64) wire seed raw := by
  constructor
  · rintro ⟨a,c,decoded,within,accepted,absent⟩
    exact ⟨a,c,decoded,le_min within (accepted_steps a seed c accepted),accepted,absent⟩
  · rintro ⟨a,c,decoded,within,accepted,absent⟩
    exact ⟨a,c,decoded,within.trans (Nat.min_le_left ..),accepted,absent⟩

theorem missing_eq (wire : Wire) (depth : ℕ) :
    missingHistory wire depth = missingHistory wire (min depth 64) :=
  funext fun seed => funext fun raw => funext fun out => propext (missing_iff wire depth seed raw out)

theorem advantage_eq (wire : Wire) (depth : ℕ) {aBits eBits : ℕ → ℕ}
    (A : Run aBits) (E : Run eBits) :
    advantage 32 (missingHistory wire depth) A E =
      advantage 32 (missingHistory wire (min depth 64)) A E := by
  rw [missing_eq wire depth]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ClearVerifierDepth
