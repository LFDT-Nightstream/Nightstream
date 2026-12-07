import ProtogaLattice.Implementation.Compression.Akita.Setup.PrefixTable

/-! # Fixed public matrix for the level-one direct scan

Akita d50f700 `setup_projection.rs::natural_field_len` and
`setup_contribution/scan/mod.rs::evaluate_direct`. All six first-child plans
use 2,097,152 consecutive words of the same page-addressed SHAKE256 stream.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveMatrixSetup

open AkitaSetupPage

abbrev Pages := Vector (Vector Coefficient pageSize) 512
def words := 512 * pageSize

def matrix (pages : Pages) : Array Coefficient :=
  Array.ofFn fun i : Fin words =>
    pages[i.val / pageSize]'(by have := i.isLt; simp only [words,pageSize] at *; omega)
      |>.get ⟨i.val % pageSize,Nat.mod_lt _ (by decide)⟩

theorem matrix_word (ps : Pages) (i : Fin 512) (j : Fin pageSize) :
    (matrix ps)[i.val*pageSize+j.val]? = some ps[i][j] := by
  have hi := i.isLt
  have hj := j.isLt
  have h : i.val*pageSize+j.val < words := by simp only [words,pageSize] at *; omega
  have hd : (i.val*pageSize+j.val)/pageSize = i.val := by simp only [pageSize] at *; omega
  simp [matrix,h,hd,Nat.mod_eq_of_lt j.isLt,Vector.get]

def derive (budget : Nat) : Option (Array Coefficient) := do
  let ps ← collect (Vector.ofFn fun i : Fin 512 => page fixedSeed i.val.toUInt64 budget ⟨pageSize,by omega⟩)
  return matrix ps

theorem derive_iff {budget : Nat} {v : Array Coefficient} :
    derive budget = some v ↔ ∃ ps : Pages,
      (∀ i : Fin 512, page fixedSeed i.val.toUInt64 budget ⟨pageSize,by omega⟩ = some ps[i]) ∧ matrix ps = v := by
  simp [derive,Option.bind_eq_some_iff,collect_iff]

theorem root_prefix (v : Array Coefficient) (budget : Nat) (h : derive budget = some v) :
    ∃ r, deployed budget = some r ∧ ∀ i : Fin 16, ∀ j : Fin pageSize, r[i.val*pageSize+j.val]? = v[i.val*pageSize+j.val]? := by
  obtain ⟨ps,hp,rfl⟩ := derive_iff.mp h
  let first : Vector (Vector Coefficient pageSize) 16 := Vector.ofFn (fun i => ps[i.val]'(by omega))
  refine ⟨flatten first,deployed_iff.mpr ⟨first,?_,rfl⟩,?_⟩
  · intro i
    simpa [first] using hp ⟨i.val,by omega⟩
  · intro i j
    rw [flatten_get]
    have hw := matrix_word ps (⟨i.val,by omega⟩ : Fin 512) j
    simpa [first] using hw.symm

theorem slot_prefix (s : AkitaStageThree.Slot) (budget : Nat) (ps : AkitaSetupPrefixTable.Pages s)
    (derived : AkitaSetupPrefixTable.derive s budget = some ps) :
    ∃ v, derive budget = some v ∧ ∀ i : Fin 512, ∀ j : Fin pageSize,
      v[i.val*pageSize+j.val]? = some (ps.get ⟨i.val,by
        have low : 512 ≤ AkitaSetupPrefixTable.pageCount s := by cases s <;> decide
        exact i.isLt.trans_le low⟩)[j] := by
  have low : 512 ≤ AkitaSetupPrefixTable.pageCount s := by cases s <;> decide
  let prefixPages : Pages := Vector.ofFn fun i => ps.get ⟨i.val,i.isLt.trans_le low⟩
  refine ⟨matrix prefixPages,derive_iff.mpr ⟨prefixPages,?_,rfl⟩,?_⟩
  · intro i
    simpa [prefixPages,Vector.get] using (AkitaSetupPrefixTable.derived_iff s budget ps).mp derived ⟨i.val,i.isLt.trans_le low⟩
  · intro i j
    rw [matrix_word]
    simp [prefixPages]

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveMatrixSetup
