import ProtogaLattice.Implementation.Compression.Akita.Recursive.Groups
import Mathlib.Data.List.Nodup

/-!
# Coefficient bounds for the sparse recursive Akita sampler
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCandidateBounds

open AkitaRecursiveGroups

theorem complement_length (d : Nat) (ones : List Nat) (unique : ones.Nodup) (inside : ∀ j ∈ ones, j < d) :
    ((List.range d).filter fun j => j ∉ ones).length = d - ones.length := by
  let rest := (List.range d).filter fun j => j ∉ ones
  have nr : rest.Nodup := (List.nodup_range).filter _
  have nd : (ones ++ rest).Nodup := List.nodup_append.mpr ⟨unique,nr,by
    intro a ha b hb eq
    subst b
    exact (by simpa [rest] using hb : a < d ∧ a ∉ ones).2 ha⟩
  have perm : (ones ++ rest).Perm (List.range d) := (List.perm_ext_iff_of_nodup nd List.nodup_range).mpr (by
    intro a
    simp only [List.mem_append,rest,List.mem_filter,List.mem_range,decide_eq_true_eq]
    by_cases h : a ∈ ones <;> simp_all)
  have len := perm.length_eq
  simp only [List.length_append,List.length_range] at len
  change rest.length = _
  omega

theorem positions_unique (d a b rank : Nat) (bound : rank < d.choose a * (d-a).choose b) :
    let ones := (AkitaSparseGroup.unrank d a (rank % d.choose a)).reverse
    let slots := (AkitaSparseGroup.unrank (d-a) b (rank / d.choose a)).reverse
    let unused := (List.range d).filter fun j => j ∉ ones
    (ones ++ slots.map fun j => unused[j]!).Nodup := by
  dsimp only
  let ones := (AkitaSparseGroup.unrank d a (rank % d.choose a)).reverse
  let slots := (AkitaSparseGroup.unrank (d-a) b (rank / d.choose a)).reverse
  let unused := (List.range d).filter fun j => j ∉ ones
  have positive : 0 < d.choose a := Nat.pos_of_ne_zero fun z => by simp_all
  obtain ⟨olen,oi,op,_⟩ := AkitaSparseGroup.unrank_spec d a _ (Nat.mod_lt rank positive)
  obtain ⟨_,si,sp,_⟩ := AkitaSparseGroup.unrank_spec (d-a) b _ ((Nat.div_lt_iff_lt_mul positive).mpr (by simpa [Nat.mul_comm] using bound))
  have on : ones.Nodup := List.nodup_reverse.mpr (op.imp fun h => Nat.ne_of_gt h)
  have sn : slots.Nodup := List.nodup_reverse.mpr (sp.imp fun h => Nat.ne_of_gt h)
  have un : unused.Nodup := List.nodup_range.filter _
  have ul : unused.length = d-a := by
    rw [show unused.length = d - ones.length from complement_length _ _ on (fun j h => oi j (List.mem_reverse.mp h))]
    simp [ones,olen]
  have fit : ∀ j ∈ slots, j < unused.length := fun j h => ul ▸ si j (List.mem_reverse.mp h)
  apply List.nodup_append.mpr
  refine ⟨on,List.Nodup.map_on (l := slots) ?_ sn,?_⟩
  · intro i hi j hj eqn
    apply un.getElem_inj_iff.mp (show unused[i]'(fit i hi) = unused[j]'(fit j hj) from ?_)
    change unused[i]! = unused[j]! at eqn
    simpa only [getElem!_pos (c := unused) i (fit i hi),getElem!_pos (c := unused) j (fit j hj)] using eqn
  · intro a ha b hb eqn
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hb
    have hu : unused[j]! ∈ unused := by rw [getElem!_pos (c := unused) j (fit j hj)]; exact List.getElem_mem _
    exact ((by simpa [unused] using hu : unused[j]! < d ∧ unused[j]! ∉ ones).2 (eqn ▸ ha))

theorem candidate_bounds (shell : Shell) (code : Nat) (xs : Support) (decoded : candidate shell code = some xs) :
    (xs.map Prod.fst).Nodup ∧ ∀ e ∈ xs, e.2.natAbs ≤ 2 := by
  simp only [candidate,guard] at decoded
  split at decoded
  next bound =>
    cases decoded
    constructor
    · simp only [List.map_map,Function.comp_def,List.zipIdx_map_fst]
      exact positions_unique _ _ _ _ bound
    · intro e mem
      obtain ⟨⟨_,i⟩,_,rfl⟩ := List.mem_map.mp mem
      split <;> split <;> norm_num
  next => contradiction

theorem candidate_inside (shell : Shell) (code : Nat) (xs : Support) (decoded : candidate shell code = some xs) :
    ∀ e ∈ xs, e.1 < shell.dimension := by
  simp only [candidate,guard] at decoded
  split at decoded
  next h =>
    cases decoded
    intro e member
    obtain ⟨⟨p,i⟩,mem,rfl⟩ := List.mem_map.mp member
    have where_ := List.fst_mem_of_mem_zipIdx mem
    rcases List.mem_append.mp where_ with one | two
    · have pos : 0 < shell.dimension.choose shell.countOne := Nat.pos_of_ne_zero fun z => by simp_all
      exact (AkitaSparseGroup.unrank_spec _ _ _ (Nat.mod_lt _ pos)).2.1 p (List.mem_reverse.mp one)
    · obtain ⟨j,_,eqn⟩ := List.mem_map.mp two
      dsimp only at eqn
      subst p
      generalize hu : (List.range shell.dimension).filter _ = unused
      by_cases inside : j < unused.length
      · rw [getElem!_pos (c := unused) j inside]
        have all : ∀ x ∈ unused, x < shell.dimension := by
          intro x hx
          rw [← hu,List.mem_filter] at hx
          exact List.mem_range.mp hx.1
        exact all _ (List.getElem_mem inside)
      · rw [getElem!_neg (c := unused) j inside]
        change 0 < shell.dimension
        cases shell <;> decide
  next => contradiction

end ProtogaLattice.Exec.IVC.Lane.AkitaCandidateBounds
