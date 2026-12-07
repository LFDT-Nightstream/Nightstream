import ProtogaLattice.Implementation.Compression.Akita.Setup.PrefixTable

/-! # Uniqueness of the SHAKE-derived setup opening

Akita d50f700, `setup.rs::derive_public_matrix_prefix`. Increasing a page’s SHAKE
window preserves its accepted coefficients, so every successful derivation agrees.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixTable

open AkitaSetupPage CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

theorem squeeze_prefix {n m : ℕ} (h : n ≤ m) (state : Array UInt64) :
    Keccak.squeeze 136 n state <+: Keccak.squeeze 136 m state := by
  induction n generalizing m state with
  | zero => simp [Keccak.squeeze]
  | succ n ih =>
    cases m with
    | zero => omega
    | succ m =>
      obtain ⟨suffix,he⟩ := ih (by omega : n ≤ m) (Keccak.keccakF state)
      exact ⟨suffix, by simp only [Keccak.squeeze,he,List.append_assoc]⟩

theorem shake_length (bs : List UInt8) (n : ℕ) : (shake256 bs n).length = n := by
  simp [shake256, Keccak.shake, Keccak.shake256Rate, squeeze_length]
  omega

theorem shake_prefix (bs : List UInt8) {n m : ℕ} (h : n ≤ m) :
    shake256 bs n <+: shake256 bs m := by
  rw [List.prefix_iff_eq_take,shake_length]
  unfold shake256 Keccak.shake
  simp only [Keccak.shake256Rate, List.take_take, min_eq_left h]
  set state := List.foldl (fun s k => Keccak.absorbBlock 136 s _ (k * 136)) _ _
  have bounds : (n + 136 - 1) / 136 ≤ (m + 136 - 1) / 136 := by omega
  obtain ⟨suffix,hsuffix⟩ := squeeze_prefix bounds state
  rw [← hsuffix, List.take_append_of_le_length]
  rw [squeeze_length]
  omega

theorem loadLane_prefix {bs cs : List UInt8} (raw : bs <+: cs)
    (offset : ℕ) (fit : offset + 8 ≤ bs.length) :
    Keccak.loadLane bs.toArray offset = Keccak.loadLane cs.toArray offset := by
  unfold Keccak.loadLane
  have go (ks : List ℕ) (within : ∀ k ∈ ks, k < 8) (v : UInt64) :
      ks.foldl (fun w k => w ||| (bs.toArray[offset+k]!.toUInt64 <<< (8*k).toUInt64)) v =
      ks.foldl (fun w k => w ||| (cs.toArray[offset+k]!.toUInt64 <<< (8*k).toUInt64)) v := by
    induction ks generalizing v with
    | nil => rfl
    | cons k tail ih =>
      have ib : offset + k < bs.length := by have := within k (by simp); omega
      have ic : offset + k < cs.length := ib.trans_le raw.length_le
      have words := List.prefix_iff_getElem?.mp raw (offset+k) ib
      simp only [List.getElem?_eq_getElem ic,Option.some.injEq] at words
      have eq : bs.toArray[offset+k]! = cs.toArray[offset+k]! := by
        rw [getElem!_pos bs.toArray (offset+k) (by simpa using ib),
          getElem!_pos cs.toArray (offset+k) (by simpa using ic),
          List.getElem_toArray,List.getElem_toArray,words]
      simp only [List.foldl_cons,eq]
      exact ih (fun j hj => within j (by simp [hj])) _
  exact go _ (by simp) _

theorem wordWindow_prefix (seed : Seed) (index : UInt64) {a b : ℕ} (h : a ≤ b) :
    wordWindow seed index a <+: wordWindow seed index b := by
  apply List.prefix_iff_getElem?.mpr
  intro i hi
  have indexA : i < a := by simpa only [wordWindow_length] using hi
  have indexB := indexA.trans_le h
  have values := loadLane_prefix
    (shake_prefix (input seed index) (show 8*a ≤ 8*b by omega)) (8*i)
    (by rw [shake_length]; omega)
  simp [wordWindow, shake_length, indexB, values]

theorem page_budget_unique {seed : Seed} {index : UInt64} {a b : ℕ}
    {count : Fin (pageSize + 1)} {x y : Vector Coefficient count.val}
    (ha : page seed index a count = some x) (hb : page seed index b count = some y) :
    x = y := by
  wlog ordered : a ≤ b generalizing a b x y
  · exact (this hb ha (by omega)).symm
  have p := (wordWindow_prefix seed index ordered).filterMap
    (fun n => if h : n < Params.v1Modulus then some (⟨n,h⟩ : Coefficient) else none)
  have pref : x.toList <+: y.toList := by
    rw [(page_iff.mp ha).2, (page_iff.mp hb).2]
    exact p.take count.val
  exact Vector.toList_inj.mp (pref.eq_of_length (by simp))

theorem derivation_unique {s : AkitaStageThree.Slot} {a b : ℕ} {x y : Pages s}
    (ha : derive s a = some x) (hb : derive s b = some y) : x = y := by
  apply Vector.ext
  intro i hi
  exact page_budget_unique ((derived_iff s a x).mp ha ⟨i,hi⟩) ((derived_iff s b y).mp hb ⟨i,hi⟩)

/-- The point must have the selected slot width in variables, and every SHAKE page
must have a sufficient finite rejection-sampling window. -/
def publicValue (s : AkitaStageThree.Slot) (point : List E) (v : E) : Prop :=
  ∃ budget, evaluate s budget point = some v

theorem public_value_unique {s : AkitaStageThree.Slot} {point : List E} {x y : E}
    (hx : publicValue s point x) (hy : publicValue s point y) : x = y := by
  obtain ⟨a,ha⟩ := hx
  obtain ⟨b,hb⟩ := hy
  obtain ⟨_,pa,da,ea⟩ := (evaluated_iff s a point x).mp ha
  obtain ⟨_,pb,db,eb⟩ := (evaluated_iff s b point y).mp hb
  rw [derivation_unique da db] at ea
  exact ea.symm.trans eb

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixTable
