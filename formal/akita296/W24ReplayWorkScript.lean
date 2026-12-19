import W24ReplayWorkWidth

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

namespace Work

private abbrev sk := skeleton (layout24 0 0)

def indices : List ℕ := (sk.zipIdx.filter fun op => isWorkOp op.1).map Prod.snd

def index (stage : ℕ) : ℕ := indices.getD (stage - 75) 0

def bits (stage : ℕ) : ℕ := tierWork.flatten.getD (stage - 75) 0

def start (level : Fin 7) : ℕ := ![75, 150, 223, 310, 395, 473, 567] level

private theorem length : indices.length = 493 := by decide +kernel

private theorem positive : ∀ b ∈ tierWork.flatten, 1 ≤ b := by decide +kernel

private theorem word : ∀ b ∈ tierWork.flatten, b ≤ 64 := by decide +kernel

private def responseAt (level : ℕ) : Op → Bool
  | .foldNonce i _ => i == level
  | _ => false

private theorem adjacent (level : Fin 7) :
    (sk[index (start level) - 1]?).any (responseAt level) = true := by
  fin_cases level <;> decide +kernel

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice)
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
      rw [NonceWidth.of_script scripted found, same]
      rfl
    | _ => cases near

include layout scripted in
theorem workOp (k : ℕ) (lo : 75 ≤ k) (hi : k < 568) :
    1 ≤ bits k ∧ bits k ≤ 64 ∧
    ∃ site level, pub.ops[index k]? = some (.work site level (bits k)) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have eq : indices = ((pub.ops.toList.zipIdx).filter fun x => isWorkOp x.1).map Prod.snd := by
    unfold indices
    rw [← erased, workIndices_erase]
  have inside : k - 75 < indices.length := by rw [length]; omega
  have found : indices[k - 75]? = some (index k) := by simp [index, List.getD, inside]
  rw [eq] at found
  obtain ⟨_, site, level, g, op, entry⟩ := work_bits_at pub.ops.toList 0 (k - 75) (index k) found
  rw [grindingMatchesTierWork (layout ▸ scripted)] at entry
  have mem := List.mem_of_getElem? entry
  have equal : bits k = g := by simp [bits, List.getD, entry]
  rw [equal]
  rw [Nat.sub_zero, Array.getElem?_toList] at op
  exact ⟨positive _ mem, word _ mem, site, level, op⟩

end Work

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.responseOp
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.workOp

end
end ProtogaLattice.Akita.Fresh24.W24Link
