import W24Timeline
import W24EventCount

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work.Law (Stage stage)

private abbrev sk := skeleton (layout24 0 0)

private def charges := (sk.map charge).scanl (· + ·) 0

private def triples := charges.zip ((charges.drop 1).zip (charges.drop 2))

private def rows := ((sk.zip triples).zipIdx.filter fun x => isWorkOp x.1.1)

private theorem aligned : rows.map Prod.snd = Work.indices := by decide +kernel

private def check : ((Op × ℕ × ℕ × ℕ) × ℕ) × ℕ → Bool
  | (((_, x, y, z), _), i) =>
    let n := 2 * i + if 75 < i then 1 else 0
    x == n && y == n + 1 && (i != 75 || z == n + 2)

private theorem verified : rows.zipIdx.all check = true := by decide +kernel

private theorem total : (sk.map charge).sum = 987 := by decide +kernel

private theorem zipped {α β : Type} {xs : List α} {ys : List β} {k : ℕ} {x : α} {y : β}
    (h : (xs.zip ys)[k]? = some (x, y)) : xs[k]? = some x ∧ ys[k]? = some y := by
  rw [List.zip_eq_zipWith, List.getElem?_zipWith] at h
  split at h
  · rename_i a b ha hb
    cases h
    exact ⟨ha, hb⟩
  · contradiction

private theorem position (i : Stage) (d : ℕ) (hd : Valid i d) :
    charges[Work.index (stage i) + d]? = some (offset i + d) := by
  have len : Work.indices.length = 493 := by decide +kernel
  have inside : i.val < Work.indices.length := len.symm ▸ i.isLt
  have atI : Work.indices[i.val]? = some (Work.index (stage i)) := by
    simp [Work.index, stage, List.getD, inside]
  rw [← aligned, List.getElem?_map] at atI
  obtain ⟨⟨⟨op, x, y, z⟩, j⟩, row, eq⟩ := Option.map_eq_some_iff.mp atI
  change j = Work.index (stage i) at eq
  subst j
  have cert := List.all_eq_true.mp verified (((op, x, y, z), Work.index (stage i)), i.val)
    (List.mem_zipIdx_iff_getElem?.mpr row)
  have mem := (List.mem_filter.mp (List.mem_of_getElem? row)).1
  have got := (zipped (List.mem_zipIdx_iff_getElem?.mp mem)).2
  have first := (zipped got).1
  obtain ⟨second, third⟩ := zipped (zipped got).2
  rw [List.getElem?_drop, Nat.add_comm] at second third
  simp [check, Bool.and_eq_true] at cert
  unfold Valid stage at hd
  unfold offset
  rcases hd with small | ⟨extra, rfl⟩
  · interval_cases d
    · simpa [cert.1.1] using first
    · simpa [cert.1.2] using second
  · have same : i.val = 75 := by omega
    have last := cert.2.resolve_left (by simp [same])
    simpa [last] using third

theorem offset_lt (i : Stage) (d : ℕ) (hd : Valid i d) : offset i + d < 987 := by
  unfold Valid stage at hd
  unfold offset
  split <;> omega

theorem offset_coverage (n : Fin 987) :
    ∃! p : Stage × ℕ, Valid p.1 p.2 ∧ offset p.1 + p.2 = n.val := by
  have small : locate n.val < 493 := by unfold locate; split <;> omega
  let i : Stage := ⟨locate n.val, small⟩
  let d := n.val - offset i
  have fits : Valid i d ∧ offset i + d = n.val := by
    simp only [Valid, stage, offset, d, i, locate]
    split_ifs <;> omega
  refine ⟨(i, d), fits, ?_⟩
  rintro ⟨j, e⟩ ⟨ok, eq⟩
  change offset j + e = n.val at eq
  have same : j = i := Fin.ext (by
    change j.val = locate n.val
    rw [← eq, locate_offset j e ok])
  subst j
  exact Prod.ext rfl (Nat.add_left_cancel (eq.trans fits.2.symm))

variable {pub : Public} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted

theorem workPositive : ∀ site level bits, Op.work site level bits ∈ pub.ops.toList → bits ≠ 0 := by
  intro site level bits member
  have h : bits ∈ tierWork.flatten := by
    rw [← grindingMatchesTierWork (layout ▸ scripted)]
    exact List.mem_flatMap.mpr ⟨_, member, by simp [Op.bits]⟩
  exact (show ∀ b ∈ tierWork.flatten, b ≠ 0 by decide +kernel) _ h

theorem squeezeCount : ((pub.ops.toList.map Op.erase).map charge).sum = 987 := by
  rw [script_erase (layout ▸ scripted)]
  exact total

theorem squeezeOffset (i : Stage) (d : ℕ) (hd : Valid i d) :
    (((pub.ops.toList.map Op.erase).take (Work.index (stage i) + d)).map charge).sum =
      offset i + d := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  rw [erased, List.map_take, List.sum_eq_foldl]
  have found := position i d hd
  rw [charges, List.getElem?_scanl] at found
  split at found
  · exact Option.some.inj found
  · contradiction

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.offset_lt
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.offset_coverage
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.workPositive
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.squeezeCount
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.squeezeOffset

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline
