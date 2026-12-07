import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Output
import ProtogaLattice.Proofs.IVC.Scheme.Update.Size

/-!
# Header length of the online v1 verifier with a digest verification key
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierWireSize

open CompilerModel Circuit

theorem digest_length (s : KeyInput) : s.lane.pp.length = 32 := by
  rw [KeyDigestOutput.digest,length_bytesOfElems,List.length_ofFn]

theorem words_length (xs : List ℕ) (k : ℕ) (pos : 0 < k) (bound : ∀ x ∈ xs, x < 2^k) :
    (bits xs).length ≤ xs.length * (k+1) := by
  induction xs with
  | nil => simp [bits]
  | cons x xs ih =>
    have hd : (Nat.toDigits 2 x).length ≤ k := (Nat.length_toDigits_le_iff (by decide) pos).mpr (bound x (by simp))
    have tl := ih (fun y hy => bound y (List.mem_cons_of_mem _ hy))
    simp only [bits,List.flatMap_cons,List.length_append,List.length_map,List.length_nil,List.length_cons,
      Nat.succ_mul] at tl ⊢
    omega

theorem framed_length (s : KeyInput) : (framed s.lane.pp).length = 39 := by
  rw [framed,List.length_append,digest_length]
  decide

set_option maxRecDepth 10000 in
theorem length_le (c : Check) : (c.bytes c.1.lane.pp).length ≤ 25095 + c.2.message.length := by
  obtain ⟨s,c⟩ := c
  have small := words_length [c.index.val] 7 (by decide) (by intro x hx; simp only [List.mem_singleton] at hx; subst x; have := c.index.isLt; omega)
  have fields := words_length (fieldWords c.fresh.2) 64 (by decide) (by
    intro x hx; obtain ⟨y,_,rfl⟩ := List.mem_map.mp hx; exact lt_of_lt_of_le y.isLt (by decide))
  have len : (fieldWords c.fresh.2).length = 8 := by rw [fieldWords,List.length_map,List.length_ofFn]; rfl
  have acc : (laneAccBytes c.running).length = 15824 := by rw [accumulator_size]
  have fresh : (RqC.encodeVec c.fresh.1).length = 8704 := by rw [RqC.length_encodeVec]
  simp only [len,List.length_singleton] at small fields
  change (framed s.lane.pp ++ bits (c.index.val :: fieldWords c.fresh.2) ++ laneAccBytes c.running ++ RqC.encodeVec c.fresh.1 ++ c.message).length ≤ _
  have split : bits (c.index.val :: fieldWords c.fresh.2) = bits [c.index.val] ++ bits (fieldWords c.fresh.2) := by simp [bits]
  rw [split]
  simp only [List.length_append,framed_length,acc,fresh]
  omega

end ProtogaLattice.Exec.IVC.LaneCost.VerifierWireSize
