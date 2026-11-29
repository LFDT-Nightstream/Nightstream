import LaneCanonical
import NightstreamFPrime.Spec.Compression.Claim.Slot

open Aeneas Aeneas.Std Result nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.LaneConjugate

private def negWord (x : U64) : U64 := if x = 0#u64 then 0#u64 else neo_math.field.Q.wrapping_sub x

private theorem neg_run (x : U64) : neo_math.field.Fq.Insts.CoreOpsArithNegFq.neg x = .ok (negWord x) := by
  unfold neo_math.field.Fq.Insts.CoreOpsArithNegFq.neg negWord
  split <;> simp [lift]

theorem raw_negation (x : U64) :
    neo_math.field.Fq.Insts.CoreOpsArithNegFq.neg x =
      .ok ⟨if (0#64).usubOverflow x.bv then ((0#64)-x.bv) + neo_math.field.Q.bv else (0#64)-x.bv⟩ := by
  rw [neg_run, Result.ok.injEq]
  apply (UScalar.eq_equiv_bv_eq _ _).mpr
  unfold negWord
  split
  · next h => subst x; rfl
  · next h =>
      have ne : x.bv ≠ 0#64 := by intro hz; apply h; exact (UScalar.eq_equiv_bv_eq _ _).mpr hz
      change neo_math.field.Q.bv - x.bv = _
      generalize neo_math.field.Q.bv = q
      generalize x.bv = w at ne ⊢
      have pos : 0 < w.toNat := Nat.pos_of_ne_zero (by
        intro hz
        apply ne
        apply BitVec.eq_of_toNat_eq
        exact hz)
      simp only [BitVec.usubOverflow, BitVec.toNat_zero, decide_eq_true pos, ite_true,
        BitVec.sub_eq_add_neg, BitVec.zero_add]
      exact BitVec.add_comm _ _

private theorem neg_value (x : U64) (h : x.val < fieldModulus) : ((negWord x).val : F) = -(x.val : F) := by
  unfold negWord
  split
  · next hx => subst x; simp
  · have q : neo_math.field.Q.val = fieldModulus := by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide
    have eqn : (neo_math.field.Q.wrapping_sub x).val = fieldModulus - x.val := by
      rw [U64.wrapping_sub_val_eq, q]
      have bound : fieldModulus < UScalar.size .U64 := by rw [UScalar.size_def]; decide
      rw [show fieldModulus + (UScalar.size .U64 - x.val) =
        (fieldModulus-x.val) + UScalar.size .U64 by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [eqn, Nat.cast_sub h.le]
    have zero : (fieldModulus : F) = 0 := by decide
    rw [zero, zero_sub]

private def negated (x : Native) : Native :=
  ⟨Array.make 2#usize [negWord x.value.val[0]!, negWord x.value.val[1]!], ()⟩

private theorem decoded (x : Native) (ok : Canonical x) : decodeNative (negated x) = - decodeNative x := by
  rw [neg_eq]
  change K.mk ((negWord x.value.val[0]!).val : F) ((negWord x.value.val[1]!).val : F) =
    K.mk (-(x.value.val[0]!.val : F)) (-(x.value.val[1]!.val : F))
  rw [neg_value _ ok.1, neg_value _ ok.2]

private theorem ix {T : Type} {n : Usize} (s : Array T n) (i : Usize) (h : i.val < s.val.length) :
    s.index_usize i = .ok s.val[i.val] := by simp [Array.index_usize, getElem?_pos s.val i.val h]

private noncomputable def atLane (s : Lanes) (j : Nat) : K := ((s.val[j]?).map decodeNative).getD 0

private abbrev operation := ring.conjugate.closure.Insts.CoreOpsFunctionFnMutTupleUsizeBinomialExtensionFieldFqFq2

private theorem callback (s : Lanes) (i : Usize) (small : i.val < 64)
    (can : ∀ j < 64, ∀ x, s.val[j]? = some x → Canonical x) :
    ∃ x, operation.call_mut s i = .ok (x,s) ∧ decodeNative x = Algebra.conjugate 64 (atLane s) i.val := by
  simp only [ring.conjugate.closure.Insts.CoreOpsFunctionFnMutTupleUsizeBinomialExtensionFieldFqFq2.call_mut]
  by_cases zero : i = 0#usize
  · subst i
    have room : (0#usize).val < s.val.length := s.property ▸ (by decide)
    refine ⟨s.val[0], ?_, ?_⟩
    · simp only [ite_true, ix s 0#usize room, bind_ok]
      rfl
    · simp [Algebra.conjugate, atLane]
  · have nonzero : i.val ≠ 0 := by intro h; exact zero ((UScalar.eq_equiv _ _).mpr h)
    let j := neo_math.ring.D.wrapping_sub i
    have jval : j.val = 64-i.val := by
      unfold j neo_math.ring.D
      rw [Usize.wrapping_sub_val_eq]
      have size : 64 < UScalar.size .Usize := (64#usize).hSize
      change (64 + (UScalar.size .Usize - i.val)) % _ = _
      rw [show 64 + (UScalar.size .Usize - i.val) = (64-i.val)+UScalar.size .Usize by omega,
        Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have hj : j.val < 64 := by rw [jval]; omega
    have room : j.val < s.val.length := s.property ▸ hj
    let x := s.val[j.val]
    have read : s.val[j.val]? = some x := getElem?_pos s.val j.val room
    have len := x.value.property
    refine ⟨negated x, ?_, ?_⟩
    · simp only [ite_eq_right zero, lift, bind_ok, ← show j = neo_math.ring.D.wrapping_sub i from rfl,
        ix s j room]
      change (do let a ← neo_math.field.coefficients x; let re ← a.index_usize 0#usize
                 let im ← a.index_usize 1#usize
                 let r ← neo_math.field.Fq.Insts.CoreOpsArithNegFq.neg re
                 let t ← neo_math.field.Fq.Insts.CoreOpsArithNegFq.neg im
                 let v ← p3_field.extension.binomial_extension.BinomialExtensionField.new neo_math.field.Fq
                     (Array.make 2#usize [r,t])
                 ok (v,s)) = _
      simp [neo_math.field.coefficients, Array.index_usize, len, Array.make_val, neg_run, negated,
        p3_field.extension.binomial_extension.BinomialExtensionField.new, massert, show 2#usize > 1#usize by decide]
    · rw [decoded x (can _ hj _ read), Algebra.conjugate, ite_eq_right nonzero, ← jval]
      simp [atLane, read]

theorem conjugate {s out : Lanes} (can : ∀ j < 64, ∀ x, s.val[j]? = some x → Canonical x)
    (run : ring.conjugate s = .ok out) :
    ∀ j < 64, atLane out j = Algebra.conjugate 64 (atLane s) j := by
  let post := fun j (r : Native × Lanes) => decodeNative r.1 = Algebra.conjugate 64 (atLane s) j ∧ r.2 = s
  have spec := core.array.from_fn.spec_stateless 64#usize operation s (post := post)
    (by intro i hi; obtain ⟨v, step, h⟩ := callback s i hi can; rw [step, WP.spec_ok]; exact ⟨h,rfl⟩)
    (by intro _ _ h; exact h.2)
  unfold ring.conjugate at run
  rw [run, WP.spec_ok] at spec
  intro j hj
  have room : j < out.val.length := out.property ▸ hj
  simpa only [atLane, getElem?_pos out.val j room, Option.map_some, Option.getD_some] using (spec j room).1

theorem from_form {d : Native} {p : Slice Native} {s out : Lanes} (formed : weights.prefix.lane_form d p = .ok s)
    (run : ring.conjugate s = .ok out) :
    ∀ j < 64, ((out.val[j]?).map decodeNative).getD 0 =
      Algebra.conjugate 64 (Algebra.lanes 64 (decodeNative d) (Lib.eqAt (p.val.map decodeNative))) j := by
  intro j hj
  have result := conjugate (laneForm formed) run j hj
  change atLane out j = _
  rw [result]
  apply Claim.conjugate_congr hj
  exact TerminalKey.laneForm formed

open Lean Elab Command in
run_cmd
  let logic := [``propext, ``Classical.choice, ``Quot.sound]
  for decl in [``raw_negation, ``laneForm, ``conjugate, ``from_form] do
    let axioms ← liftCoreM <| collectAxioms decl
    let bad := axioms.toList.filter (fun dep => !logic.contains dep)
    unless bad.isEmpty do throwError "{decl} depends on unexpected axioms {bad}"

end Nightstream.LaneConjugate
