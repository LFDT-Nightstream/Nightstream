import K30RomSealRepackPacket

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm

open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open K30V29W29 (level₃ level₄ level₅ level₆ norm₃ norm₄ norm₅ norm₆)

noncomputable section

private theorem sum_bound {I : Type} (s : Finset I) (f : I → Zq) :
    magnitude (∑ i ∈ s, f i) ≤ ∑ i ∈ s, magnitude (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha,Finset.sum_insert ha]
    exact (magnitude_add_le _ _).trans (Nat.add_le_add_left ih _)

private theorem squares {I : Type} [Fintype I] (f : I → Zq) :
    magnitude (∑ i, f i) ^ 2 ≤ Fintype.card I * ∑ i, magnitude (f i) ^ 2 := by
  apply (Nat.pow_le_pow_left (sum_bound Finset.univ f) 2).trans
  simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : I => (1 : ℕ))
    (fun i => magnitude (f i))

theorem vec_sum {I J : Type} [Fintype I] [Fintype J] {d : ℕ} [NeZero d]
    (x : I → J → Rq d) :
    vecNormSq (∑ i, x i) ≤ Fintype.card I * ∑ i, vecNormSq (x i) := by
  unfold vecNormSq normSq
  rw [Finset.sum_comm (s := Finset.univ (α := I)), Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  rw [Finset.sum_comm (s := Finset.univ (α := I)), Finset.mul_sum, Finset.sum_apply]
  apply Finset.sum_le_sum
  intro k _
  rw [coeff_sum]
  exact squares _

def energy {S : Shape} (v : Fin S.blocks → S.Source) := ∑ i, vecNormSq (v i)

theorem response_bound {S : Shape} (v : Fin S.blocks → S.Source)
    (c : Fin S.blocks → Rq S.innerDegree) (op : ℕ) (valid : ∀ i, MulBound op (c i)) :
    vecNormSq (traceResponse c v) ≤ S.blocks * (op^2 * energy v) := by
  refine (vec_sum (fun i => c i • v i)).trans ?_
  rw [Fintype.card_fin,energy,Finset.mul_sum (a := op^2)]
  exact Nat.mul_le_mul_left _ (Finset.sum_le_sum fun i _ => (valid i).vecNormSq_smul_le _)

theorem kept64 (kept : Key20.Kept) (slot : Replay.CodeSlot E) :
    MulBound 18 ((Replay.CodeSlot.kept64 slot).getD 0) := by
  have mem := Replay.kept64_mem (Extract.decoded (Replay.kept64_isSome kept slot))
  exact (TrigTable.filtered_code (d := 64) (by decide) 18).mulBound (by decide) mem.2

theorem kept128 (kept : Key20.Kept) (slot : Replay.CodeSlot E) :
    MulBound 13 ((Replay.CodeSlot.kept128 slot).getD 0) := by
  have mem := Replay.kept128_mem (Extract.decoded (Replay.kept128_isSome kept slot))
  exact (TrigTable.filtered_code (d := 128) (by decide) 13).mulBound (by decide) mem.2


theorem trace₃ (kept : Key20.Kept) (v : Fin level₃.shape.blocks → level₃.shape.Source)
    (slots : Fin level₃.shape.blocks → Replay.CodeSlot E) (small : energy v ≤ 178666) :
    vecNormSq (traceResponse (S := level₃.shape)
      (fun i => (Replay.CodeSlot.kept128 (slots i)).getD 0) v) ≤ norm₃.limit := by
  refine (response_bound v _ 13 (fun i => kept128 kept (slots i))).trans ?_
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ small)).trans (by decide)

theorem trace₄ (kept : Key20.Kept) (v : Fin level₄.shape.blocks → level₄.shape.Source)
    (slots : Fin level₄.shape.blocks → Replay.CodeSlot E) (small : energy v ≤ 663689) :
    vecNormSq (traceResponse (S := level₄.shape)
      (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) ≤ norm₄.limit := by
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ small)).trans (by decide)

theorem trace₅ (kept : Key20.Kept) (v : Fin level₅.shape.blocks → level₅.shape.Source)
    (slots : Fin level₅.shape.blocks → Replay.CodeSlot E) (small : energy v ≤ 704649) :
    vecNormSq (traceResponse (S := level₅.shape)
      (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) ≤ norm₅.limit := by
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ small)).trans (by decide)

theorem trace₆ (kept : Key20.Kept) (v : Fin level₆.shape.blocks → level₆.shape.Source)
    (slots : Fin level₆.shape.blocks → Replay.CodeSlot E) (small : energy v ≤ 1345050) :
    vecNormSq (traceResponse (S := level₆.shape)
      (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) ≤ norm₆.limit := by
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ small)).trans (by decide)

theorem terminal (kept : Key20.Kept) (v : Fin Key30.terminal.blocks → Key30.terminal.Source)
    (slots : Fin Key30.terminal.blocks → Replay.CodeSlot E) (small : energy v ≤ 1492033) :
    vecNormSq (traceResponse (S := Key30.terminal)
      (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) ≤ Key30.normTerminal.limit := by
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ small)).trans (by decide)

theorem encode {I : Type} [Fintype I] {d b δ : ℕ} [NeZero d] {z : I → Rq d}
    (two : 2 ≤ b) (low : vecNormSq z ≤ ((b / 2 - 1) * ∑ u ∈ Finset.range δ, b ^ u)^2) :
    Encodable b δ z := by
  apply encodable_of_magnitude two
  intro i k hk
  apply (Nat.pow_le_pow_iff_left (by decide : 2 ≠ 0)).mp
  have col : normSq (z i) ≤ vecNormSq z :=
    Finset.single_le_sum (f := fun j => normSq (z j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
  exact le_trans (Finset.single_le_sum (f := fun j => magnitude (coeff (z i) j)^2)
    (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hk)) (col.trans low)

theorem encode₃ (kept : Key20.Kept) (v : Fin level₃.shape.blocks → level₃.shape.Source)
    (slots : Fin level₃.shape.blocks → Replay.CodeSlot E) (low : energy v ≤ 72) :
    Encodable level₃.fold.responseBase level₃.fold.responseDigits
      (traceResponse (S := level₃.shape) (fun i => (Replay.CodeSlot.kept128 (slots i)).getD 0) v) := by
  apply encode (by decide)
  refine (response_bound v _ 13 (fun i => kept128 kept (slots i))).trans ?_
  refine (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ low)).trans ?_
  change _ ≤ ((32 / 2 - 1) * ∑ u ∈ Finset.range 2, 32 ^ u : ℕ)^2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero]
  decide

theorem encode₄ (kept : Key20.Kept) (v : Fin level₄.shape.blocks → level₄.shape.Source)
    (slots : Fin level₄.shape.blocks → Replay.CodeSlot E) (low : energy v ≤ 55419) :
    Encodable level₄.fold.responseBase level₄.fold.responseDigits
      (traceResponse (S := level₄.shape) (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) := by
  apply encode (by decide)
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  refine (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ low)).trans ?_
  change _ ≤ ((32 / 2 - 1) * ∑ u ∈ Finset.range 3, 32 ^ u : ℕ)^2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero]
  decide

theorem encode₅ (kept : Key20.Kept) (v : Fin level₅.shape.blocks → level₅.shape.Source)
    (slots : Fin level₅.shape.blocks → Replay.CodeSlot E) (low : energy v ≤ 1790) :
    Encodable level₅.fold.responseBase level₅.fold.responseDigits
      (traceResponse (S := level₅.shape) (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) := by
  apply encode (by decide)
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  refine (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ low)).trans ?_
  change _ ≤ ((64 / 2 - 1) * ∑ u ∈ Finset.range 2, 64 ^ u : ℕ)^2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero]
  decide

theorem encode₆ (kept : Key20.Kept) (v : Fin level₆.shape.blocks → level₆.shape.Source)
    (slots : Fin level₆.shape.blocks → Replay.CodeSlot E) (low : energy v ≤ 1790) :
    Encodable level₆.fold.responseBase level₆.fold.responseDigits
      (traceResponse (S := level₆.shape) (fun i => (Replay.CodeSlot.kept64 (slots i)).getD 0) v) := by
  apply encode (by decide)
  refine (response_bound v _ 18 (fun i => kept64 kept (slots i))).trans ?_
  refine (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ low)).trans ?_
  change _ ≤ ((64 / 2 - 1) * ∑ u ∈ Finset.range 2, 64 ^ u : ℕ)^2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero]
  decide

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.vec_sum
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.energy
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.response_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.kept64
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.kept128
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.trace₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.trace₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.trace₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.trace₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.encode
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.encode₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.encode₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.encode₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Norm.encode₆
