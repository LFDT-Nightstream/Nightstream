import W22SparseWork
import W24EventCountReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2500000

namespace ProtogaLattice.Akita.W22.Native.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Timeline (count charge stateCount)
open Fresh24.W24Link.Work (state)

abbrev Stage := Fin 436
def stage (i : Stage) := 71 + i.val
def offset (i : Stage) := 2 * i.val

private abbrev ops := skeleton (layout22 0 0)
private def charges := (ops.map charge).scanl (· + ·) 0
private def rows := (ops.zip (charges.zip (charges.drop 1))).zipIdx.filter fun x => isWorkOp x.1.1

private theorem aligned : rows.map Prod.snd = indices := by decide +kernel

private def pairOK : ((Op × ℕ × ℕ) × ℕ) × ℕ → Bool
  | (((_, w, c), _), i) => w == 2 * i && c == 2 * i + 1

private theorem verified : rows.zipIdx.all pairOK = true := by decide +kernel

private theorem zipped {α β : Type} {xs : List α} {ys : List β} {k : ℕ} {x : α} {y : β}
    (h : (xs.zip ys)[k]? = some (x, y)) : xs[k]? = some x ∧ ys[k]? = some y := by
  rw [List.zip_eq_zipWith, List.getElem?_zipWith] at h
  split at h
  · rename_i a b ha hb
    cases h
    exact ⟨ha, hb⟩
  · contradiction

private theorem position (i : Stage) (d : ℕ) (hd : d ≤ 1) :
    charges[index (stage i) + d]? = some (offset i + d) := by
  have inside : i.val < indices.length := stageCount.symm ▸ i.isLt
  have seen : indices[i.val]? = some (index (stage i)) := by
    simp [index, stage, List.getD, inside]
  rw [← aligned, List.getElem?_map] at seen
  obtain ⟨⟨⟨op, w, c⟩, j⟩, row, eq⟩ := Option.map_eq_some_iff.mp seen
  change j = index (stage i) at eq
  subst j
  have ok := List.all_eq_true.mp verified (((op, w, c), index (stage i)), i.val)
    (List.mem_zipIdx_iff_getElem?.mpr row)
  have mem := (List.mem_filter.mp (List.mem_of_getElem? row)).1
  obtain ⟨first, second⟩ := zipped (zipped (List.mem_zipIdx_iff_getElem?.mp mem)).2
  rw [List.getElem?_drop, Nat.add_comm] at second
  simp [pairOK] at ok
  interval_cases d
  · simpa [offset, ok.1] using first
  · simpa [offset, ok.2] using second

theorem coverage (n : Fin 872) :
    ∃! p : Stage × Fin 2, offset p.1 + p.2.val = n.val := by
  refine ⟨(⟨n.val / 2, by omega⟩, ⟨n.val % 2, by omega⟩), ?_, ?_⟩
  · simp only [offset]
    omega
  · rintro ⟨i, j⟩ h
    simp only [offset] at h
    exact Prod.ext (Fin.ext (by dsimp; omega)) (Fin.ext (by dsimp; omega))

variable {pub : Public} (layout : pub.layout = Registered.layout)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
include layout scripted

theorem workPositive : ∀ site level bits, Op.work site level bits ∈ pub.ops.toList → bits ≠ 0 := by
  intro site level bits member
  have seen : bits ∈ planBits Registered.layout := by
    rw [← script_bits (layout ▸ scripted)]
    exact List.mem_flatMap.mpr ⟨_, member, by simp [Op.bits]⟩
  exact (show ∀ b ∈ planBits Registered.layout, b ≠ 0 by decide +kernel) _ seen

theorem squeezeCount : ((pub.ops.toList.map Op.erase).map charge).sum = 872 := by
  rw [script_erase (layout ▸ scripted)]
  exact (show (ops.map charge).sum = 872 by decide +kernel)

theorem squeezeOffset (i : Stage) (d : ℕ) (hd : d ≤ 1) :
    (((pub.ops.toList.map Op.erase).take (index (stage i) + d)).map charge).sum =
      offset i + d := by
  have erased : pub.ops.toList.map Op.erase = ops := by rw [script_erase (layout ▸ scripted)]; rfl
  rw [erased, List.map_take, List.sum_eq_foldl]
  have found := position i d hd
  rw [charges, List.getElem?_scanl] at found
  split at found
  · exact Option.some.inj found
  · contradiction

variable {proof : ByteArray} {messages : Array Message} (empty : pub.sponge.events = [])
  (replayed : (replay pub pub.ops proof messages).1 = none)
include empty replayed

theorem stateOffset (i : Stage) (d : ℕ) (hd : d ≤ 1) :
    (state pub proof messages (index (stage i) + d)).sponge.ideal = pub.sponge.ideal ∧
    count (state pub proof messages (index (stage i) + d)).sponge.events = offset i + d := by
  obtain ⟨kept, eq⟩ := stateCount pub proof messages empty replayed (workPositive layout scripted)
    (index (stage i) + d)
  exact ⟨kept, eq.trans (squeezeOffset layout scripted i d hd)⟩

theorem stateTotal :
    count (state pub proof messages pub.ops.size).sponge.events = 872 := by
  have eq := (stateCount pub proof messages empty replayed (workPositive layout scripted) pub.ops.size).2
  rw [eq, List.take_of_length_le (by simp)]
  exact squeezeCount layout scripted

end ProtogaLattice.Akita.W22.Native.Timeline

#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.coverage
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.stateOffset
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.stateTotal
