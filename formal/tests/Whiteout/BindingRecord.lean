import tests.Whiteout.BindingSponge

/-! # Constructing the 241 verifier fields from recomputed challenges -/

namespace Whiteout.BindingRecord
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.Completion
attribute [local instance] Circuit.fact_nonSquare_v1

private def record (p : Opening.Payload) (c : Challenges) : Chunk 241 := fun i =>
  if h : i.val < 5 then c.product ⟨i.val,h⟩
  else if i.val = 5 then productClaim p c
  else if h : i.val < 27 then c.fused ⟨i.val-6,by omega⟩
  else if h : i.val < 187 then c.weights ⟨i.val-27,by omega⟩
  else if h : i.val < 208 then c.tauPad ⟨i.val-187,by omega⟩
  else if h : i.val < 229 then c.tauAux ⟨i.val-208,by omega⟩
  else if i.val = 229 then c.bEta
  else if i.val = 230 then c.gamma
  else if i.val = 231 then c.zeta
  else if i.val = 232 then c.tauGroup
  else if i.val = 233 then c.projectionAt
  else if i.val = 234 then c.linearZ
  else if i.val = 235 then c.linearAux
  else if i.val = 236 then fusedInput p c
  else if i.val = 237 then zPad c
  else if i.val = 238 then auxPad c
  else if i.val = 239 then auxEq c
  else fusedClaim p c

private theorem read_product (p : Opening.Payload) (c : Challenges) :
    (capture (record p c)).product = c.product := by
  funext i
  change record p c ⟨i.val,by omega⟩ = _
  rw [record,
    dite_eq_left (show i.val < 5 by omega)]

private theorem read_fused (p : Opening.Payload) (c : Challenges) :
    (capture (record p c)).fused = c.fused := by
  funext i
  change record p c ⟨6 + i.val,by omega⟩ = _
  rw [record,
    dite_eq_right (show ¬6 + i.val < 5 by omega),
    ite_eq_right (show 6 + i.val ≠ 5 by omega),
    dite_eq_left (show 6 + i.val < 27 by omega)]
  apply congrArg
  apply Fin.ext
  simp

private theorem read_weights (p : Opening.Payload) (c : Challenges) :
    (capture (record p c)).weights = c.weights := by
  funext i
  change record p c ⟨27 + i.val,by omega⟩ = _
  rw [record,
    dite_eq_right (show ¬27 + i.val < 5 by omega),
    ite_eq_right (show 27 + i.val ≠ 5 by omega),
    dite_eq_right (show ¬27 + i.val < 27 by omega),
    dite_eq_left (show 27 + i.val < 187 by omega)]
  apply congrArg
  apply Fin.ext
  simp

private theorem read_tauPad (p : Opening.Payload) (c : Challenges) :
    (capture (record p c)).tauPad = c.tauPad := by
  funext i
  change record p c ⟨187 + i.val,by omega⟩ = _
  rw [record,
    dite_eq_right (show ¬187 + i.val < 5 by omega),
    ite_eq_right (show 187 + i.val ≠ 5 by omega),
    dite_eq_right (show ¬187 + i.val < 27 by omega),
    dite_eq_right (show ¬187 + i.val < 187 by omega),
    dite_eq_left (show 187 + i.val < 208 by omega)]
  apply congrArg
  apply Fin.ext
  simp

private theorem read_tauAux (p : Opening.Payload) (c : Challenges) :
    (capture (record p c)).tauAux = c.tauAux := by
  funext i
  change record p c ⟨208 + i.val,by omega⟩ = _
  rw [record,
    dite_eq_right (show ¬208 + i.val < 5 by omega),
    ite_eq_right (show 208 + i.val ≠ 5 by omega),
    dite_eq_right (show ¬208 + i.val < 27 by omega),
    dite_eq_right (show ¬208 + i.val < 187 by omega),
    dite_eq_right (show ¬208 + i.val < 208 by omega),
    dite_eq_left (show 208 + i.val < 229 by omega)]
  apply congrArg
  apply Fin.ext
  simp

private theorem roundtrip (p : Opening.Payload) (c : Challenges) :
    capture (record p c) = c := by
  have h := read_product p c
  have f := read_fused p c
  have w := read_weights p c
  have t := read_tauPad p c
  have u := read_tauAux p c
  cases c
  unfold capture
  congr 1

private theorem consistent (p : Opening.Payload) (c : Challenges) :
    Consistent p (record p c) := by
  unfold Consistent
  rw [roundtrip]
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

end Whiteout.BindingRecord
