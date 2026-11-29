import AtomStack

open Aeneas Aeneas.Std Result compiler_delivery nightstream_fprime bounded_depth atoms CompressionTrace
open NightstreamFPrime.Export.Codec

namespace Nightstream.AtomParser

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem checked {n : Nat} {w : U64} (h : Option.ofResult (UScalar.tryMk .U64 n) = some w) : w.val = n := by
  unfold UScalar.tryMk UScalar.tryMkOpt at h
  split at h
  · cases h; simp
  · cases h

private theorem flushedNumber (s : State) : (flush s).number = none := by
  cases e : s.number <;> simp [flush,e,emit]; split <;> rfl

private theorem punctuation {r out : Reader} {s : State} (m : Matches r s) (empty : s.number = none) (b : U8)
    (h : r.punctuation b = .ok (.Ok (),out)) :
    Matches out (if b.val = 91 then {s with frames := []::s.frames} else if b.val = 93 then close s else s) := by
  unfold Reader.punctuation at h
  split at h
  · obtain ⟨new,up,h⟩ := returned h
    cases Result.ok.injEq.mp h
    exact opened m up
  · exact closed m empty h
  all_goals first | (cases Result.ok.injEq.mp h; exact m) | (cases Result.ok.injEq.mp h)

theorem readByte {r out : Reader} {s : State} (m : Matches r s) (b : U8)
    (h : r.read b = .ok (.Ok (),out)) : Matches out (step s b.val) := by
  let d := core.num.U8.wrapping_sub b 48#u8
  have delta : d.val = (b.val+208)%256 := by
    change (b.wrapping_sub 48#u8).val = _
    rw [U8.wrapping_sub_val_eq,UScalar.size_def]; rfl
  have bound : b.val < 256 := by have lim := b.hSize; rw [UScalar.size_def] at lim; exact lim
  have isDigit : d < 10#u8 ↔ 48 ≤ b.val ∧ b.val < 58 := by change d.val < 10 ↔ _; omega
  unfold Reader.read at h
  simp only [lift,bind_ok] at h
  split at h
  next digit =>
    have range := isDigit.mp digit
    have sub : d.val = b.val-48 := by omega
    let n := core.option.Option.unwrap_or r.number 0#u64
    have base : n.val = s.number.getD 0 := by rw [←m.number]; unfold n; cases r.number <;> rfl
    cases hm : U64.checked_mul n 10#u64 with
    | none => simp only [n] at hm; simp [hm,core.option.Option.ok_or] at h
    | some x =>
      have product : x.val = n.val * 10 := checked hm
      simp only [n] at hm
      simp only [hm,core.option.Option.ok_or,bind_ok,core.result.Result.Insts.CoreOpsTry.branch] at h
      let add := core.convert.num.FromU64U8.from d
      have cast : add.val = d.val := by
        change (UScalar.cast .U64 d).val = _
        rw [UScalar.cast_val_eq,Nat.mod_eq_of_lt]; exact lt_trans d.hSize (by rw [UScalar.size_def]; decide)
      cases ha : U64.checked_add x add with
      | none =>
        simp only [add,d] at ha
        simp [ha] at h
      | some y =>
        have sum : y.val = x.val + add.val := checked ha
        simp only [add,d] at ha
        simp [ha] at h
        subst out
        rw [step,ite_eq_left range]
        exact ⟨m.depth,m.storage,congrArg some (by rw [sum,product,cast,base,sub]),m.done⟩
  next non =>
    rw [step,ite_eq_right (fun e => non (isDigit.mpr e))]
    obtain ⟨⟨res,t⟩,done,h⟩ := returned h
    cases res with
    | Err e => simp at h
    | Ok u =>
      cases u
      have mt := flushed m done
      exact punctuation mt (flushedNumber s) b (by simpa using h)

end Nightstream.AtomParser
