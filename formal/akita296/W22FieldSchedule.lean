import W22NativeReads
import W22ReplayKey

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2500000

namespace ProtogaLattice.Akita.W22.Native.FieldDraw
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev sk := skeleton (layout22 0 0)

def IsField (k : ℕ) := ∀ j : Fin 7, start j ≠ k

instance (k : ℕ) : Decidable (IsField k) := by unfold IsField; infer_instance

private def check (x : ℕ × ℕ) : Bool :=
  let k := 71 + x.2
  if IsField k then
    match sk[x.1 + 1]? with
    | some (.challenge _ n) => n == width k && x.1 + 2 ≤ 1396
    | _ => false
  else true

private theorem verified : indices.zipIdx.all check = true := by decide +kernel

theorem fields : ((List.range 436).filter fun i => decide (IsField (71 + i))).length = 429 := by
  decide +kernel

theorem bounds (k : ℕ) : 1 ≤ width k ∧ width k ≤ Fintype.card Coord := by
  rw [Fintype.card_fin]
  unfold width
  split <;> decide

theorem atIndex {k : ℕ} (lo : 71 ≤ k) (hi : k < 507) (field : IsField k) :
    index k + 2 ≤ 1396 ∧ ∃ key, sk[index k + 1]? = some (.challenge key (width k)) := by
  have len := stageCount
  have inside : k - 71 < indices.length := by omega
  have entry : (index k, k - 71) ∈ indices.zipIdx :=
    List.mem_zipIdx_iff_getElem?.mpr (by simp [index, List.getD, inside])
  have h := List.all_eq_true.mp verified _ entry
  simp only [check, Nat.add_sub_of_le lo, field, ite_true] at h
  split at h
  · rename_i key n found
    obtain ⟨rfl, le⟩ := (show n = width k ∧ index k + 2 ≤ 1396 by simpa using h)
    exact ⟨le, key, found⟩
  · contradiction

theorem scalar_count :
    ((List.range 436).filter fun i => decide (IsField (71 + i)) && width (71 + i) == 1).length = 417 := by
  decide +kernel

theorem challenge_of_script {pub : Public}
    (layout : pub.layout = Registered.layout) (scripted : script pub.layout pub.plan = .ok pub.ops)
    {i count : ℕ} {key : Replay.Key} (found : sk[i]? = some (.challenge key count)) :
    pub.ops[i]? = some (.challenge key count) := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at found
  obtain ⟨op, at_, same⟩ := Option.map_eq_some_iff.mp found
  rw [at_, Op.erase_draw rfl same]

theorem interval : ∀ (l : Fin 6) (j : Fin (start l.succ - (start l.castSucc + 1))),
    IsField (start l.castSucc + 1 + j.val) := by decide +kernel

#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.fields
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.bounds
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.atIndex
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.scalar_count
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.challenge_of_script
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.interval

end ProtogaLattice.Akita.W22.Native.FieldDraw
