import ProtogaLattice.Proofs.FPrime.Key28Circuit

/-! # Dimensions of the radix-7 augmented circuit -/

namespace ProtogaLattice.Exec.Circuit.Key28

open FormalCircuit
open RoK.Duplex (callsFrom)

local notation "Q" => Params.v1Modulus
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

theorem lanePubSize_linked_key28 {q : ℕ} [Fact q.Prime] {z : ℕ} (hwidth : 9 ≤ 2 ^ z) :
    (∑ l : Fin 4, lanePubSize 6 18
      (((linkedCCS (q := q) (2 ^ (6 + 18)) 4 [] (2 ^ z)).mats l).filter
        fun c => (linkedCCS (q := q) (2 ^ (6 + 18)) 4 [] (2 ^ z)).isPub c.col)) = 70 := by
  let C := linkedCCS (q := q) (2 ^ (6 + 18)) 4 [] (2 ^ z)
  have hrow (l : Fin 4) (c : FqCell q (2 ^ (6 + 18)) (2 ^ z)) (hc : c ∈ C.mats l) :
      c.row.val < 2 ^ 6 := by
    let rs := linkRows (q := q) 4 ++ ([] : List (Row q)).map (Row.shift 9)
    have bound (f : Row q → Lin q)
        (h : c ∈ Poseidon2.formRows 0 (rs.map fun a => (f a).toForm (2 ^ z))) : c.row.val < 2 ^ 6 := by
      have := (Poseidon2.row_mem_formRows h).2
      simp only [List.length_map, rs, List.map_nil, List.append_nil, linkRows, List.length_map,
        List.length_range, Nat.zero_add] at this
      omega
    fin_cases l
    · exact bound Row.a hc
    · exact bound Row.b hc
    · exact bound Row.c hc
    · exact bound Row.s hc
  have low (l : Fin 4) :
      (((C.mats l).filter fun c => C.isPub c.col).all fun c => c.row.val < 2 ^ 6) = true := by
    apply List.all_eq_true.mpr
    intro c hc
    exact decide_eq_true (hrow l c (List.mem_filter.mp hc).1)
  change (∑ l : Fin 4, lanePubSize 6 18 ((C.mats l).filter fun c => C.isPub c.col)) = 70
  simp only [lanePubSize, usePublicPrefix, low, Bool.and_true, C,
    pubCells_linkedCCS (by decide : 4 + 4 + 1 ≤ 2 ^ (6 + 18)) hwidth, Fin.sum_univ_four]
  decide

theorem gadget_sized (ys : List (Lin Q)) (a : Fin 1 → Lin Q) :
    (gadget ys a).Sized 1606 1651 := by
  let ts := boundedNonceSeed ys
  let hb : 2 ^ 8 < Q := by decide
  let chain := challengeBindFC boundedNonceTag ts (a 0) 8 hb
  have hash : (hashFC (rootForms boundedNonceTag) (ts ++ [a 0]) 5).Sized 150 150 := by
    refine (hashFC_sized _ _ _).congr ?_ ?_ <;>
      simp only [ts, boundedNonceSeed, List.length_append, List.length_ofFn, List.length_singleton] <;>
      decide
  have sized : chain.Sized (8 + (150 + 616)) (9 + (150 + 628)) := by
    refine (rangeCircuit_sized _ _ _).andThen fun _ => ?_
    exact hash.andThen fun _ => CompactSampler.drawFC_sized _
  intro n
  change width (chain.main.ops n ++ (spectralBatch _ _).ops _) = _ ∧
    (rows (chain.main.ops n ++ (spectralBatch _ _).ops _)).length = _
  rw [width_append, rows_append, List.length_append, (sized n).1, (sized n).2, spectralBatch,
    width_batch, rows_batch, spectral32Rows_length]
  exact ⟨rfl, rfl⟩

variable {ℓz : ℕ} (X : Key28Shape ℓz)

def stepCalls (kh w : ℕ) :=
  callsFrom ((0 : Fin 13), Fin.last 12)
    (boundedStackOps (fun (_ : Fin 4) (_ : Fin 1) => ()) (stackStmtShape 64 16 w)
      (msgsShape 6 18 kh kh) (List.replicate (6 * 2 + 6 * 2) ())
      (List.replicate (2 * 64 + 2 * 64) ()) (List.replicate 64 ()) 6 24 3)

theorem erase_ops {α : Type} (a : Fin 4 → Fin 1 → α) (stmt msgs : List (List α))
    (values claims F : List α) :
    callsFrom ((0 : Fin 13), Fin.last 12) (boundedStackOps a stmt msgs values claims F 6 24 3) =
      callsFrom ((0 : Fin 13), Fin.last 12)
        (boundedStackOps (fun (_ : Fin 4) (_ : Fin 1) => ())
          (stmt.map fun l => List.replicate l.length ()) (msgs.map fun l => List.replicate l.length ())
          (List.replicate values.length ()) (List.replicate claims.length ())
          (List.replicate F.length ()) 6 24 3) := by
  rw [← RoK.Duplex.callsFrom_erase, ← RoK.Duplex.callsFrom_erase _ (boundedStackOps
    (fun (_ : Fin 4) (_ : Fin 1) => ()) _ _ _ _ _ _ _ _)]
  congr 1
  simp [boundedStackOps, RoK.SpongeOp.erase, List.map_flatMap, List.flatMap_map,
    Function.comp_def, List.map_const', List.ofFn_succ]

set_option maxRecDepth 20000 in
theorem calls_shape {w kh : ℕ} (x : LLaneStatement Q 64 16 6 18 4 3 1 w) (dig : List (Lin Q))
    (hdig : dig.length = 4) (π : LStackProof Q 64 6 18 kh kh 6 1) :
    callsFrom ((0 : Fin 13), Fin.last 12)
      (boundedStackOps (aux X) (laneStmtForms x dig) (stackMsgForms π) (stackValueForms π)
        (stackClaimForms π) (vecForms π.F) 6 24 3) = stepCalls kh w := by
  rw [erase_ops, stepCalls]
  congr 3
  · unfold laneStmtForms stackStmtShape
    by_cases hw : w = 0 <;> simp [hw, hdig, vecForms_length]
  · simp [stackMsgForms, msgsShape, List.map_ofFn, Function.comp_def, eForms, List.length_flatMap]

theorem transcript_sized (inp : LaneFInput X) (dig : List (Lin Q)) (hdig : dig.length = 4) :
    (transcript X inp dig).Sized
      (150 * stepCalls (mergedKh X.b X.dk.cs.degree) X.dk.cs.w + 4 * 1606)
      (150 * stepCalls (mergedKh X.b X.dk.cs.degree) X.dk.cs.w + 4 * 1651) := by
  rw [← calls_shape X inp.stmt dig hdig inp.π]
  unfold transcript
  refine (opsFC_sized _ _).andThen (w₂ := 4 * 1606) (k₂ := 4 * 1651) fun _ => ?_
  refine (gadget_sized _ _).andThen (w₂ := 3 * 1606) (k₂ := 3 * 1651) fun _ => ?_
  refine (gadget_sized _ _).andThen (w₂ := 2 * 1606) (k₂ := 2 * 1651) fun _ => ?_
  refine (gadget_sized _ _).andThen (w₂ := 1606) (k₂ := 1651) fun _ => ?_
  exact (gadget_sized _ _).mapOut _

set_option maxRecDepth 100000 in
theorem verifier_sized (hcs : X.dk.cs = linkedCCS (2 ^ (6 + 18)) 4 [] (2 ^ ℓz))
    (hb : X.b = 4) (inp : LaneFInput X) (dig : List (Lin Q)) (hdig : dig.length = 4) (e : Lin Q) :
    (verifier X inp dig e).Sized 43696 43882 := by
  have h8 := X.dk.two_w_lt
  rw [hcs] at h8
  have hp : (∑ l : Fin 4, lanePubSize 6 18 ((X.dk.cs.mats l).filter
      fun c => X.dk.cs.isPub c.col)) = 70 := by
    rw [hcs]
    exact lanePubSize_linked_key28 h8
  unfold verifier
  let v := laneValuesSize 64 6 18 4 3 1 X.b (∑ i, (inp.π.msgs i).length)
    (∑ l : Fin 4, lanePubSize 6 18 ((X.dk.cs.mats l).filter fun c => X.dk.cs.isPub c.col))
    (3 * (X.dk.cs.terms.map fun T => T.2.length - 1).sum)
  refine ((transcript_sized X inp dig hdig).andThen
    (w₂ := v + 36 + 2540) (k₂ := v + 42 + 2540) fun _ => ?_).congr ?_ ?_
  · refine (laneCheckFC_sized 2 (v1_twoN_lt le_rfl) X.idx X.bits (by decide) X.b X.dk.cs e
      _ _ _ _ _ _ _ _ _ _ _ _).andThen (w₂ := 2540) (k₂ := 2540) fun _ => ?_
    exact laneFoldFC_sized (v1_twoN_lt le_rfl) le_rfl _ _ _ _ _ _ _ _ _ _ _ _ _ _
  all_goals
    unfold v
    rw [stackMsgs_length_sum, hp, hb, hcs]
  · change 150 * stepCalls 8 4 + 4 * 1606 +
      (laneValuesSize 64 6 18 4 3 1 4 192 70 21 + 36 + 2540) = 43696
    decide +kernel
  · change 150 * stepCalls 8 4 + 4 * 1651 +
      (laneValuesSize 64 6 18 4 3 1 4 192 70 21 + 42 + 2540) = 43882
    decide +kernel

set_option maxRecDepth 100000 in
theorem sized (hcs : X.dk.cs = linkedCCS (2 ^ (6 + 18)) 4 [] (2 ^ ℓz))
    (hb : X.b = 4) (hz : X.zw = 4) (inp : LaneFInput X) :
    (circuit X inp).Sized 94217 94420 := by
  unfold circuit
  refine (iterGuardFC_sized _ _ _).andThen (w₂ := 94208) (k₂ := 94410) fun n => ?_
  have f : ∀ zf, (foldStep X inp zf).Sized 69608 69794 := by
    intro zf
    unfold foldStep
    refine (laneAccDigestFC_sized' _ _).andThen (w₂ := 45608) (k₂ := 45794) fun i => ?_
    refine (verifier_sized X hcs hb inp _ (laneAccDigestFC_length _ _ i) _).andThen
      (w₂ := 1912) (k₂ := 1912) fun _ => ?_
    exact (laneAccScaleFC_sized _ _).mapOut _
  refine (f _).andThen (w₂ := 24600) (k₂ := 24616) fun i => ?_
  have hd : ∀ zf, ((foldStep X inp zf).main.output i).1.length = 4 := by
    intro zf
    unfold foldStep
    simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
    exact laneAccDigestFC_length _ _ _
  refine (laneHashesFC_sized X inp _ _ (hd _) _).congr ?_ ?_ <;> rw [hz, hcs] <;> rfl

end ProtogaLattice.Exec.Circuit.Key28
