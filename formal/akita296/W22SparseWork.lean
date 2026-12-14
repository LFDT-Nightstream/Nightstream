import W22NativeReads
import W22ReplayKey
import W24ReplayWorkTable

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

namespace Work

private abbrev sk := skeleton (layout22 0 0)

def bits (stage : ℕ) : ℕ := (planBits Registered.layout).getD (stage - 71) 0

private theorem positive : ∀ b ∈ planBits Registered.layout, 1 ≤ b := by decide +kernel

private theorem word : ∀ b ∈ planBits Registered.layout, b ≤ 64 := by decide +kernel

theorem bits_le (k : ℕ) : bits k ≤ 64 := by
  unfold bits List.getD
  cases found : (planBits Registered.layout)[k - 71]? with
  | none => exact Nat.zero_le _
  | some b => exact word b (List.mem_of_getElem? found)

private def responseAt (level : ℕ) : Op → Bool
  | .foldNonce i _ => i == level
  | _ => false

private theorem adjacent (level : Fin 7) :
    (sk[index (start level) - 1]?).any (responseAt level) = true := by
  fin_cases level <;> decide +kernel

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  (layout : pub.layout = Registered.layout)
  (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted in
theorem responseOp (level : Fin 7) :
    pub.ops[index (start level) - 1]? = some (.foldNonce level 12) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have near := adjacent level
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at near
  cases found : pub.ops[index (start level) - 1]? with
  | none => rw [found] at near; cases near
  | some op =>
    rw [found] at near
    cases op with
    | foldNonce i w =>
      have same : i = level := beq_iff_eq.mp near
      rw [Fresh24.W24Link.NonceWidth.of_script scripted found, same]
      rfl
    | _ => cases near

include layout scripted in
theorem workOp (k : ℕ) (lo : 71 ≤ k) (hi : k < 507) :
    1 ≤ bits k ∧ bits k ≤ 64 ∧
    ∃ site level, pub.ops[index k]? = some (.work site level (bits k)) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have eq : indices = ((pub.ops.toList.zipIdx).filter fun x => isWorkOp x.1).map Prod.snd := by
    change (sk.zipIdx.filter fun x => isWorkOp x.1).map Prod.snd = _
    rw [← erased, workIndices_erase]
  have inside : k - 71 < indices.length := by rw [stageCount]; omega
  have found : indices[k - 71]? = some (index k) := by simp [index, List.getD, inside]
  rw [eq] at found
  obtain ⟨_, site, level, g, op, entry⟩ := work_bits_at pub.ops.toList 0 (k - 71) (index k) found
  rw [script_bits (layout ▸ scripted)] at entry
  have mem := List.mem_of_getElem? entry
  have equal : bits k = g := by simp [bits, List.getD, entry]
  rw [equal]
  rw [Nat.sub_zero, Array.getElem?_toList] at op
  exact ⟨positive _ mem, word _ mem, site, level, op⟩

include layout scripted in
theorem response_lt (ran : (replay pub pub.ops proof messages).1 = none) (level : Fin 7) :
    Fresh24.W24Link.Work.nonce messages
      (stateBefore pub proof messages pub.ops (index (start level) - 1)) < responseTries :=
  Fresh24.W24Link.Work.lowResponse
    (replay_step_ok pub proof messages ran (responseOp layout scripted level)).2

end Work

#audit_axioms ProtogaLattice.Akita.W22.Native.Work.bits_le
#audit_axioms ProtogaLattice.Akita.W22.Native.Work.responseOp
#audit_axioms ProtogaLattice.Akita.W22.Native.Work.workOp
#audit_axioms ProtogaLattice.Akita.W22.Native.Work.response_lt

end
end ProtogaLattice.Akita.W22.Native
