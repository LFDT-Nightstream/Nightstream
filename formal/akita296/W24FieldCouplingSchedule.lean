import W24WorkLawProduct
import W24ReplayWorkTiers
import Fresh24Framing
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (index bits start)

private abbrev sk := skeleton (layout24 0 0)

def width : ℕ → ℕ
  | 77 => 24 | 78 => 4 | 149 => 2
  | 152 => 22 | 153 => 5
  | 225 => 20 | 226 => 4
  | 312 => 19 | 313 => 4
  | 397 => 18 | 398 => 3
  | 475 => 17 | 476 => 4
  | _ => 1

def IsField (k : ℕ) := ∀ j : Fin 7, k ≠ start j

instance (k : ℕ) : Decidable (IsField k) := by unfold IsField; infer_instance

private def check (x : ℕ × ℕ) : Bool :=
  let k := 75 + x.2
  if IsField k then
    match sk[x.1 + 1]? with
    | some (.challenge _ n) => n == width k && x.1 + 2 ≤ 1576
    | _ => false
  else true

private theorem verified : Work.indices.zipIdx.all check = true := by decide +kernel

theorem fields : ((List.range 493).filter fun i => decide (IsField (75 + i))).length = 486 := by
  decide +kernel

theorem bounds (k : ℕ) : 1 ≤ width k ∧ width k ≤ Fintype.card Coord := by
  rw [Fintype.card_fin]
  unfold width
  split <;> decide

theorem vectorWidths (level : Fin 6) :
    width (start level.castSucc + 2) = (fold24 level).vars ∧
    width (start level.castSucc + 3) = (fold24 level).batch := by
  fin_cases level <;> decide +kernel

theorem weight :
    sk[index 149 + 1]? = some (.challenge ⟨1, "row_coefficients", none⟩ 2) := by rfl

private theorem atIndex {k : ℕ} (lo : 75 ≤ k) (hi : k < 568) (field : IsField k) :
    index k + 2 ≤ 1576 ∧ ∃ key, sk[index k + 1]? = some (.challenge key (width k)) := by
  have len : Work.indices.length = 493 := by decide +kernel
  have inside : k - 75 < Work.indices.length := by omega
  have entry : (index k, k - 75) ∈ Work.indices.zipIdx :=
    List.mem_zipIdx_iff_getElem?.mpr (by simp [index, List.getD, inside])
  have h := List.all_eq_true.mp verified _ entry
  simp only [check, Nat.add_sub_of_le lo, field, ite_true] at h
  split at h
  · rename_i key n found
    obtain ⟨rfl, le⟩ := (show n = width k ∧ index k + 2 ≤ 1576 by simpa using h)
    exact ⟨le, key, found⟩
  · contradiction

theorem scalar_count :
    ((List.range 493).filter fun i => decide (IsField (75 + i)) && width (75 + i) == 1).length = 473 := by
  decide +kernel

private theorem challenge_of_script {pub : Public} {zMax rice : ℕ}
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    {i count : ℕ} {key : Replay.Key} (found : sk[i]? = some (.challenge key count)) :
    pub.ops[i]? = some (.challenge key count) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at found
  obtain ⟨op, at_, same⟩ := Option.map_eq_some_iff.mp found
  rw [at_, Op.erase_draw rfl same]

variable {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted

theorem rowCoefficients :
    pub.ops[index 149 + 1]? = some (.challenge ⟨1, "row_coefficients", none⟩ 2) :=
  challenge_of_script layout scripted weight

theorem operations {k : ℕ} (lo : 75 ≤ k) (hi : k < 568) (field : IsField k) :
    1 ≤ bits k ∧ bits k ≤ 64 ∧ index k + 2 ≤ 1576 ∧
    ∃ site level key, pub.ops[index k]? = some (.work site level (bits k)) ∧
      pub.ops[index k + 1]? = some (.challenge key (width k)) := by
  obtain ⟨pos, small, site, level, found⟩ := Work.workOp layout scripted k lo hi
  obtain ⟨cut, key, draw⟩ := atIndex lo hi field
  exact ⟨pos, small, cut, site, level, key, found, challenge_of_script layout scripted draw⟩

theorem framed {k : ℕ} (lo : 75 ≤ k) (hi : k < 568) (field : IsField k)
    (proof : ByteArray) (messages : Array Message) (s : Replayer) :
    Framing.framedRun pub proof messages (pub.ops.zipIdx.toList.take (index k + 2)) s =
      runFrom pub proof messages (pub.ops.zipIdx.toList.take (index k + 2)) s :=
  Framing.before_payload (layout ▸ scripted) proof messages _ (atIndex lo hi field).1 s

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.fields
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.scalar_count
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.bounds
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.vectorWidths
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.rowCoefficients
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.operations
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.framed

end ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
