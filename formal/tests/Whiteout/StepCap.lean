import tests.Whiteout.StepPlan
import tests.Whiteout.BoundTransport

/-! # Admissible create responses and packed challenge lifts -/

namespace Whiteout.StepCap
noncomputable section

run_cmd do
  for m in [`StepChart,`StepFactor,`StepPlan,`LawNonce,`BindingLift,`BoundTransport] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def within (t : Ticket) (linf l2sq : ℕ) (x : Space) : Prop :=
  let c := actual (axis t) 64 x
  (∀ i, |c i| ≤ 31) ∧ (∀ e, value (autocorrelation c) e ≤ limit) ∧
  (∀ i, (x.2 i).natAbs ≤ linf) ∧ (∑ i, (x.2 i).natAbs^2) ≤ l2sq

private def admissible (t : Ticket) (x : Space) : Prop :=
  within t 234183 913991147879040 x

private theorem quotient {t : Ticket} {x : Space} (h : admissible t x) (i : Index) :
    -8 ≤ x.1 i ∧ x.1 i ≤ 7 := by
  have bound : |actual (axis t) 64 x i| ≤ 31 := h.1 i
  rw [abs_le] at bound
  delta actual at bound
  delta offsets at bound
  rw [ite_eq_left i.isLt] at bound
  omega

private theorem finite (t : Ticket) : {x | within t zLinf zL2Sq x}.Finite := by
  let lifts := Fintype.piFinset fun _ : Index => Finset.Icc (-8 : ℤ) 7
  let responses := Fintype.piFinset fun _ : Fin 1410304 => Finset.Icc (-234183 : ℤ) 234183
  rw [z_linf_bound,z_l2_sq_bound]
  refine (lifts ×ˢ responses).finite_toSet.subset ?_
  intro x hx
  change admissible t x at hx
  rw [Finset.mem_coe,Finset.mem_product,Fintype.mem_piFinset,Fintype.mem_piFinset]
  refine ⟨fun i => Finset.mem_Icc.mpr (quotient hx i),?_⟩
  intro i
  have b := hx.2.2.1 i
  rw [Finset.mem_Icc]
  omega

private def cap (t : Ticket) : Finset Space := (finite t).toFinset

private theorem mem (t : Ticket) (x : Space) : x ∈ cap t ↔ admissible t x := by
  delta cap admissible
  rw [Set.Finite.mem_toFinset,Set.mem_ofPred_eq,z_linf_bound,z_l2_sq_bound]

private def nibble (x : Space) (j : Index) := (x.1 j + 8).toNat

private def byte (x : Space) (i : Fin 32) : UInt8 :=
  let low := nibble x ⟨2*i.val,by omega⟩
  let high := nibble x ⟨2*i.val+1,by omega⟩
  UInt8.ofNat (low ||| (high <<< 4))

private def packed (x : Space) : Opening.Octets 32 := List.Vector.ofFn (byte x)

private theorem digit_eq {t : Ticket} {x : Space} (h : admissible t x) (j : Index) :
    (OracleLabel.digit (packed x) j).val = nibble x j := by
  have fits (i : Index) : nibble x i < 2^4 := by
    have := quotient h i
    delta nibble
    omega
  let lo : Index := ⟨2*(j.val/2),by omega⟩
  let hi : Index := ⟨2*(j.val/2)+1,by omega⟩
  have get : (packed x).get ⟨j.val / 2,by change _ < 32; omega⟩ =
      byte x ⟨j.val/2,by omega⟩ := List.Vector.get_ofFn (byte x) _
  delta OracleLabel.digit
  simp only [get]
  change (UInt8.ofNat (nibble x lo ||| (nibble x hi <<< 4))).toNat /
    2^(4*(j.val%2)) % 16 = _
  rw [UInt8.toNat_ofNat',Nat.or_comm,← Nat.shiftLeft_add_eq_or_of_lt (fits lo),Nat.shiftLeft_eq]
  have := fits hi
  have := fits lo
  rcases Nat.mod_two_eq_zero_or_one j.val with e | e
  · have eq : lo = j := Fin.ext (by dsimp [lo]; omega)
    rw [e,← eq]
    omega
  · have eq : hi = j := Fin.ext (by dsimp [hi]; omega)
    rw [e,← eq]
    omega

private theorem accepted {t : Ticket} {x : Space} (hx : x ∈ cap t) :
    OracleLabel.lifted t.2.2 (packed x) = actual (axis t) 64 x ∧
    liftCheck (respond t) (packed x) = true := by
  have h := (mem t x).mp hx
  have eq : OracleLabel.lifted t.2.2 (packed x) = actual (axis t) 64 x := by
    funext i
    have := quotient h i
    delta OracleLabel.lifted actual axis
    delta offsets
    rw [digit_eq h,ite_eq_left i.isLt]
    delta nibble
    omega
  refine ⟨eq,?_⟩
  rw [liftCheck_iff,passing_reply]
  dsimp only
  rw [eq]
  exact ⟨h.1,h.2.1⟩

end
end Whiteout.StepCap
