import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.Security.StateHash.Profile

/-! # Setup seeds in the framed v1 state-hash evidence game

DR-018 A2. The frame supplies both full hash inputs, including their public-parameter
words and the high parts of their counters. The evidence predicate checks the two
counters and applies the v1 hash directly to the supplied inputs.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash

open Protocols.IVC

theorem collisionWins_seed_iff (base : Wire) (header : Encoding Header) (seed : List UInt8) (raw : List Bool) :
    collisionWins (wire base header) seed raw ↔ collisionWins (wire base header) [] raw := by
  rfl

/-- The prover still reads the sampled seed. The predicate applied to its output can use the empty seed. -/
theorem evidenceChance_seed_law (base : Wire) (header : Encoding Header) (n : ℕ)
    {bits : ℕ → ℕ} (A : Run bits) :
    evidenceChance n A (collisionWins (wire base header)) =
      evidenceChance n A (fun _ raw => collisionWins (wire base header) [] raw) := rfl

theorem winning_width (base : Wire) (header : Encoding Header) (seed : List UInt8) (raw : List Bool)
    (winner : collisionWins (wire base header) seed raw) :
    ∃ a, raw.length = evidenceWidth header a := by
  obtain ⟨a,x,y,read,left,right,_,_⟩ := winner
  refine ⟨a,?_⟩
  rw [← (canonical seed header raw ⟨a,x,y⟩).mp read, encode, FramedMSIS.frame_length,
    seedBits_length, payload_size, evidenceWidth]
  simp only [pack, parts, Nat.div_eq_of_lt left, Nat.div_eq_of_lt right]

theorem winning_widths_iff (base : Wire) (header : Encoding Header) (seed : List UInt8) (width : ℕ) :
    (∃ raw : List Bool, raw.length = width ∧ collisionWins (wire base header) seed raw) ↔
    ∃ a, evidenceWidth header a = width := by
  constructor
  · rintro ⟨raw,rfl,win⟩
    obtain ⟨a,h⟩ := winning_width base header seed raw win
    exact ⟨a,h.symm⟩
  · rintro ⟨a,rfl⟩
    obtain ⟨raw,len,win⟩ := common_evidence base header a
    exact ⟨raw,len,win seed⟩

theorem chance_zero_of_misses (base : Wire) (header : Encoding Header) {bits : ℕ → ℕ} (A : Run bits) (n : ℕ)
    (miss : ∀ (z : Fin n → UInt8) r, ¬collisionWins (wire base header) [] (A (seedBits (List.ofFn z)) r)) :
    evidenceChance n A (collisionWins (wire base header)) = 0 := by
  classical
  rw [evidenceChance_seed_law]
  have empty (z : Fin n → UInt8) :
      (Finset.univ.filter fun r => collisionWins (wire base header) [] (A (seedBits (List.ofFn z)) r)) = ∅ :=
    Finset.filter_eq_empty_iff.mpr (fun r _ => miss z r)
  simp only [evidenceChance, empty, Finset.card_empty, Nat.cast_zero, zero_div, Finset.sum_const_zero]

theorem budget_zero (base : Wire) (header : Encoding Header) (p : MachineProfile)
    (short : ∀ a, OutputSupport.cap p < evidenceWidth header a) :
    BoundedSuccess (collisionWins (wire base header)) p 0 := by
  intro bits A admitted
  apply le_of_eq
  apply chance_zero_of_misses
  intro z r win
  obtain ⟨a,width⟩ := winning_width base header [] _ win
  have limit := OutputSupport.output_le admitted (List.ofFn z) (by simp) r
  exact (short a).not_ge (width ▸ limit)

open Classical in
theorem constant_chance (base : Wire) (header : Encoding Header) (raw : List Bool) :
    evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) (collisionWins (wire base header)) =
      if collisionWins (wire base header) [] raw then 1 else 0 := by
  by_cases win : collisionWins (wire base header) [] raw
  · rw [ite_eq_left win]
    exact chance_of_common (fun seed => (collisionWins_seed_iff base header seed raw).mpr win)
  · rw [ite_eq_right win]
    exact chance_zero_of_misses base header _ 32 (fun _ _ => win)

/-- Exact control threshold for the repository's constant-output program, whose implementation
charges one unit per output bit plus fourteen. Every admitted reporter here pays that charge. -/
theorem constant_reporter_iff (base : Wire) (header : Encoding Header) (p : MachineProfile)
    (time : ∀ n, n+2 ≤ p.time.eval n) :
    (∃ raw : List Bool, raw.length+14 ≤ p.control ∧
      p.Admits (fun _ => 0) (fun _ _ => raw) ∧
      evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) (collisionWins (wire base header)) = 1) ↔
    ∃ a, evidenceWidth header a + 14 ≤ p.control := by
  classical
  constructor
  · rintro ⟨raw,space,_,chance⟩
    rw [constant_chance] at chance
    by_cases win : collisionWins (wire base header) [] raw
    · obtain ⟨a,len⟩ := winning_width base header [] raw win
      exact ⟨a,len ▸ space⟩
    · simp [win] at chance
  · rintro ⟨a,room⟩
    obtain ⟨raw,len,win⟩ := common_evidence base header a
    have space := len.symm ▸ room
    exact ⟨raw,space,ConstantOutput.admitted_within raw p space time,chance_of_common win⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash
