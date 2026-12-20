import W24PageRead

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pages
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Akita
open AjtaiSetupV1.Rejection
open Replay (Fq)

attribute [local irreducible] Replay.Setup.page block

private def firstPages (seed : ByteArray) (k : ℕ) : Option (Array Fq) :=
  (List.range k).foldlM (fun out j => do
    let page ← Replay.Setup.page seed j (min Replay.Setup.pageSize (2 ^ 20 - j * Replay.Setup.pageSize))
    return out ++ page) (Array.emptyWithCapacity (2 ^ 20))

private theorem step (seed : ByteArray) (k : ℕ) (lt : k < 256) :
    firstPages seed (k+1) = ((firstPages seed k).bind fun out =>
      (Replay.Setup.page seed k 4096).bind fun page => some (out ++ page)) := by
  have size : min Replay.Setup.pageSize (2 ^ 20 - k * Replay.Setup.pageSize) = 4096 := by
    unfold Replay.Setup.pageSize
    omega
  unfold firstPages
  rw [List.range_succ, List.foldlM_append]
  simp only [List.foldlM_cons, List.foldlM_nil, bind_pure, size]
  rfl

private theorem success (seed : ByteArray) (k : ℕ) (le : k ≤ 256) :
    (∃ out, firstPages seed k = some out) ↔
      ∀ j < k, ¬StreamFallback 4096 (block seed j 4096) := by
  induction k with
  | zero => exact iff_of_true ⟨_, rfl⟩ (fun _ h => False.elim (Nat.not_lt_zero _ h))
  | succ k ih =>
    rw [step seed k le]
    simp only [Option.bind_eq_some_iff, Option.some.injEq]
    constructor
    · rintro ⟨_, out, read, page, last, _⟩ j hj
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with inside | rfl
      · exact (ih (by omega)).mp ⟨_, read⟩ _ inside
      · exact (page_iff seed _ _).mp ⟨_, last⟩
    · intro h
      obtain ⟨out, read⟩ := (ih (by omega)).mpr fun j hj => h j (by omega)
      obtain ⟨page, last⟩ := (page_iff seed k 4096).mpr (h k (by omega))
      exact ⟨_, out, read, page, last, rfl⟩

theorem expand_iff (seed : ByteArray) :
    (∃ out, Replay.Setup.expand seed (2 ^ 20) = some out) ↔ Good (blocks seed) := by
  change (∃ out, firstPages seed 256 = some out) ↔ _
  rw [success _ _ le_rfl]
  exact ⟨fun h j => h j j.isLt, fun h j hj => h ⟨j,hj⟩⟩

private structure Part (seed : ByteArray) (k : ℕ) (out : Array Fq) : Prop where
  size : out.size = k * 4096
  value : ∀ i : Fin (2 ^ 20), ∀ h : i.val < out.size,
    (out[i.val]'h).word.toNat = (vector (blocks seed) i).val

private theorem part {seed : ByteArray} (k : ℕ) (le : k ≤ 256) {out : Array Fq}
    (read : firstPages seed k = some out) : Part seed k out := by
  induction k generalizing out with
  | zero =>
    change some (Array.emptyWithCapacity (2 ^ 20)) = some out at read
    cases read
    exact ⟨rfl, fun _ h => False.elim (Nat.not_lt_zero _ h)⟩
  | succ k ih =>
    rw [step seed k le] at read
    simp only [Option.bind_eq_some_iff, Option.some.injEq] at read
    obtain ⟨init, first, last, found, rfl⟩ := read
    have lhs := ih (by omega) first
    have rhs := page_result found
    have before := lhs.size
    have width := rhs.size
    refine ⟨by rw [Array.size_append, before, width, Nat.succ_mul], fun i h => ?_⟩
    by_cases small : i.val < init.size
    · rw [Array.getElem_append_left small]
      exact lhs.value i small
    · rw [Array.size_append] at h
      have div : i.val / 4096 = k := by omega
      have mod : i.val % 4096 = i.val - init.size := by omega
      rw [Array.getElem_append_right (by omega)]
      have piece := rhs.value ⟨i.val - init.size, by omega⟩
      rw [piece]
      unfold vector blocks
      simp only [div, mod]
      rfl

structure Result (seed : ByteArray) (out : Array Fq) : Prop where
  size : out.size = 2 ^ 20
  value : ∀ i : Fin (2 ^ 20), (out[i.val]'(by rw [size]; exact i.isLt)).word.toNat = (vector (blocks seed) i).val

theorem expand_result {seed : ByteArray} {out : Array Fq}
    (read : Replay.Setup.expand seed (2 ^ 20) = some out) : Result seed out := by
  have h := part (seed := seed) 256 le_rfl (out := out) read
  exact ⟨h.size, fun i => h.value i _⟩

theorem Result.lift {seed : ByteArray} {out : Array Fq}
    (h : Result seed out) (i : Fin (2 ^ 20)) :
    (out[i.val]'(by rw [h.size]; exact i.isLt)).toZq = vector (blocks seed) i := by
  rw [Fq.toZq, h.value i, ZMod.natCast_zmod_val]

theorem Result.canonical {seed : ByteArray} {out : Array Fq}
    (h : Result seed out) (i : Fin (2 ^ 20)) :
    (out[i.val]'(by rw [h.size]; exact i.isLt)).word.toNat < fieldModulus := by
  rw [h.value i]
  exact ZMod.val_lt _

theorem Result.position {seed : ByteArray} {out : Array Fq} (h : Result seed out)
    (j : Fin 256) (i : Fin 4096) :
    (out[j.val * 4096 + i.val]'(by rw [h.size]; omega)).toZq = Setup.expand (blocks seed j) i := by
  have got := h.lift ⟨j.val * 4096 + i.val, by omega⟩
  simpa only [vector, Setup.index_div i.isLt, Setup.index_mod i.isLt, Fin.eta] using got

def project (out : Array Fq) (i : Fin (2 ^ 20)) : Zq := (out[i.val]?.getD Fq.zero).toZq

theorem Result.project_eq {seed : ByteArray} {out : Array Fq} (h : Result seed out) :
    project out = vector (blocks seed) := by
  funext i
  rw [project, Array.getElem?_eq_getElem (by rw [h.size]; exact i.isLt), Option.getD_some]
  exact h.lift i

def replay (seed : ByteArray) : Option (Fin (2 ^ 20) → Zq) :=
  (Replay.Setup.expand seed (2 ^ 20)).map project

theorem replay_iff {seed : ByteArray} {x : Fin (2 ^ 20) → Zq} :
    replay seed = some x ↔ Good (blocks seed) ∧ vector (blocks seed) = x := by
  rw [replay, Option.map_eq_some_iff]
  constructor
  · rintro ⟨out, read, rfl⟩
    exact ⟨(expand_iff seed).mp ⟨_, read⟩, (expand_result read).project_eq.symm⟩
  · rintro ⟨good, rfl⟩
    obtain ⟨out, read⟩ := (expand_iff seed).mpr good
    exact ⟨out, read, (expand_result read).project_eq⟩

theorem replay_none {seed : ByteArray} :
    replay seed = none ↔ ∃ j, StreamFallback 4096 (blocks seed j) := by
  rw [replay, Option.map_eq_none_iff]
  rw [← not_iff_not, ← ne_eq, ← Option.isSome_iff_ne_none, Option.isSome_iff_exists, expand_iff]
  exact (not_exists).symm

theorem tasks_eq (seed : ByteArray) :
    (Replay.Setup.expandTasks seed (2 ^ 20)).map project = replay seed := by
  rw [Replay.Setup.expandTasks_eq]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.Result.position
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.Result.lift
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.Result.canonical
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.replay_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.replay_none
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.tasks_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.expand_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.expand_result

end ProtogaLattice.Akita.Fresh24.Pages
