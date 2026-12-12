import ProtogaLattice.Implementation.Nebula.Circuit.JointEncoding

/-!
# Compiling a fixed ROM into the joint witness layout

DR-038. The ROM fixes the record values and the program digest at both boundaries.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified

abbrev Rom (p : Geometry) := Fin p.romSize → Fin (2^32)

def Matches {p : Geometry} (rom : Rom p) (m : Machine) : Prop :=
  ∀ i : Fin p.romSize, (m.memory i.val).value = (rom i).val

variable {p : Geometry} {a : AppShape} {rom : Rom p}

def programDigest (rom : Rom p) : List F :=
  digest 0x50474c52414d02 (List.ofFn fun i => natWord (rom i).val)

theorem Matches.digest_eq {m : Machine} (h : Matches rom m) :
    romDigest p m = programDigest rom := by
  unfold romDigest programDigest
  apply congrArg (digest _)
  have len : (List.ofFn (image p m)).length = p.romSize + p.ramSize := List.length_ofFn
  apply List.ext_getElem (by rw [List.length_map,List.length_take,len,List.length_ofFn]; omega)
  intro i _ hi
  have lt : i < p.romSize := by simpa using hi
  simp only [List.getElem_map,List.getElem_take,List.getElem_ofFn,image,h ⟨i,lt⟩]

namespace Layout

def compactCount (p : Geometry) (a : AppShape) :=
  columnCount p a - p.romSize * 32 - p.romSize * p.wTs - 4

theorem rom_end (p : Geometry) (a : AppShape) :
    beforeBase p a + p.romSize * 32 ≤ stampBase p a ∧
      stampBase p a + p.romSize * p.wTs ≤ rootBase p a := by
  constructor
  · have h := (ordered p a).2.2.1
    unfold ramBase Geometry.cells at h
    omega
  · exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)) _

theorem compactCount_eq (p : Geometry) (a : AppShape) :
    compactCount p a + p.romSize * 32 + p.romSize * p.wTs + 4 = columnCount p a := by
  have := rom_end p a
  unfold compactCount columnCount switchBase
  omega

def compactWire (a : AppShape) (rom : Rom p) : ℕ → Expr :=
  let root := programDigest rom
  fun i =>
    if i < beforeBase p a then .var i
    else if i < beforeBase p a + p.romSize * 32 then
      .const (matrix (fun j => natBits 32 (rom j).val) (i - beforeBase p a))
    else if i < stampBase p a then .var (i - p.romSize * 32)
    else if i < stampBase p a + p.romSize * p.wTs then .const 0
    else if i < rootBase p a then .var (i - p.romSize * 32 - p.romSize * p.wTs)
    else if i < switchBase p a then .const (root.getD (i - rootBase p a) 0)
    else .var (i - p.romSize * 32 - p.romSize * p.wTs - 4)

def expand (a : AppShape) (rom : Rom p) (v : Env) : Env :=
  fun i => (compactWire a rom i).eval v

theorem expand_initial (a : AppShape) (rom : Rom p) (v : Env)
    (i : Fin p.cells) (hi : i.val < p.romSize) :
    (values p a (expand a rom v)).initial i = natBits 32 (rom ⟨i,hi⟩).val := by
  funext k
  change expand a rom v (beforeBase p a + i.val * 32 + k.val) = _
  unfold expand compactWire
  rw [ite_eq_right (by omega),ite_eq_left (by omega),Expr.eval]
  exact matrix_at (fun j => natBits 32 (rom j).val) ⟨i,hi⟩ k

theorem expand_matches (a : AppShape) (rom : Rom p) (v : Env) :
    Matches rom (values p a (expand a rom v)).before := by
  intro i
  have lt : i.val < p.cells := i.isLt.trans_le (Nat.le_add_right _ _)
  change image p _ ⟨i,lt⟩ = _
  simp only [Inputs.image_before]
  rw [expand_initial a rom v _ i.isLt]
  exact bitsNat_natBits (rom i).isLt

theorem expand_opens (a : AppShape) (rom : Rom p) (v : Env) :
    (values p a (expand a rom v)).Opens := by
  intro k
  have := rom_end p a
  rw [(expand_matches a rom v).digest_eq]
  change _ = expand a rom v (rootBase p a + k.val)
  unfold expand compactWire
  rw [ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),
    ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_left (by unfold switchBase; omega),
    Expr.eval,Nat.add_sub_cancel_left]

def project (p : Geometry) (a : AppShape) (v : Env) : Env := fun i =>
  if i < beforeBase p a then v i
  else if i + p.romSize * 32 < stampBase p a then v (i + p.romSize * 32)
  else if i + p.romSize * 32 + p.romSize * p.wTs < rootBase p a then
    v (i + p.romSize * 32 + p.romSize * p.wTs)
  else v (i + p.romSize * 32 + p.romSize * p.wTs + 4)

theorem project_zero {v : Env} (zero : ∀ i, columnCount p a ≤ i → v i = 0) :
    ∀ i, compactCount p a ≤ i → project p a v i = 0 := by
  intro i hi
  have := rom_end p a
  have count := compactCount_eq p a
  have bound : rootBase p a + 4 ≤ columnCount p a := Nat.le_add_right _ _
  rw [project,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega)]
  exact zero _ (by omega)

theorem expand_project {v : Env} (bits : (values p a v).Bits)
    (opens : (values p a v).Opens) (same : Matches rom (values p a v).before)
    (cleared : ∀ i, stampBase p a ≤ i → i < stampBase p a + p.romSize * p.wTs → v i = 0) :
    expand a rom (project p a v) = v := by
  funext i
  have endRom := rom_end p a
  have sw : switchBase p a = rootBase p a + 4 := rfl
  unfold expand compactWire
  split
  · next h => rw [Expr.eval,project,ite_eq_left h]
  split
  · next h =>
    let j : Fin p.romSize := ⟨(i - beforeBase p a) / 32,by omega⟩
    let k : Fin 32 := ⟨(i - beforeBase p a) % 32,by omega⟩
    let cell : Fin p.cells := ⟨j,j.isLt.trans_le (Nat.le_add_right _ _)⟩
    have atCell : i = beforeBase p a + j.val * 32 + k.val := by
      simp only [j,k]; omega
    have eq : image p (values p a v).before cell = (rom j).val := same j
    rw [Inputs.image_before] at eq
    rw [Expr.eval,atCell,matrix_at,← eq,canonical_bits (bits.initial cell)]
    rfl
  split
  · rw [Expr.eval,project,ite_eq_right (by omega),ite_eq_left (by omega),
      Nat.sub_add_cancel (by omega)]
  split
  · exact (cleared i (by omega) (by omega)).symm
  split
  · rw [Expr.eval,project,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_left (by omega)]
    congr 1
    omega
  split
  · next h =>
    let k : Fin 4 := ⟨i - rootBase p a, by omega⟩
    rw [Expr.eval,← same.digest_eq]
    refine (opens k).trans ?_
    change v (rootBase p a + (i - rootBase p a)) = _
    rw [Nat.add_sub_of_le (by omega)]
  rw [Expr.eval,project,ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega)]
  congr 1
  omega

def compactRows (p : Geometry) (prog : Program) (rom : Rom p) : List Expr :=
  let rows := (equations p prog).drop (p.romSize * 32)
  let ramBits := p.ramSize * 32 * 2
  (rows.take ramBits ++ (rows.drop ramBits).drop (p.romSize * p.wTs)).map
    (Expr.subst (compactWire prog.toAppShape rom))

theorem compactRows_iff (prog : Program) (rom : Rom p) (v : Env) :
    ConstraintsHold v (compactRows p prog rom) ↔
      ConstraintsHold (expand prog.toAppShape rom v) (equations p prog) := by
  let a := prog.toAppShape
  let rows := fun i => (List.ofFn (initial p a i)).map bitRow
  let first := ((List.finRange p.cells).take p.romSize).flatMap rows
  have len : first.length = p.romSize * 32 := by
    simp [first,List.length_flatMap,rows,List.map_const',Geometry.cells]
  have holds : ConstraintsHold (expand a rom v) first := by
    rw [hold_flatMap]
    intro i hi
    obtain ⟨j,hj,e⟩ := List.mem_iff_getElem.mp hi
    simp only [List.getElem_take,List.getElem_finRange] at e
    subst i
    have lt : j < p.romSize := by simp at hj; omega
    unfold rows
    rw [hold_bits,List.map_ofFn,List.forall_mem_ofFn_iff]
    intro k
    change IsBit ((values p a (expand a rom v)).initial ⟨j, _⟩ k)
    rw [expand_initial a rom v _ lt]
    exact bitWord_isBit _
  let stampRows := fun i => (List.ofFn (stamp p a i)).map bitRow
  let stamps := ((List.finRange p.cells).take p.romSize).flatMap stampRows
  let ram := ((List.finRange p.cells).drop p.romSize).flatMap rows ++ bitRows (finalRam p a)
  have stampLen : stamps.length = p.romSize * p.wTs := by
    simp [stamps,List.length_flatMap,stampRows,List.map_const',Geometry.cells]
  have ramLen : ram.length = p.ramSize * 32 * 2 := by
    simp [ram,bitRows,List.length_flatMap,rows,List.map_const',Geometry.cells]
    omega
  have stampHolds : ConstraintsHold (expand a rom v) stamps := by
    rw [hold_flatMap]
    intro i hi
    obtain ⟨j,hj,e⟩ := List.mem_iff_getElem.mp hi
    simp only [List.getElem_take,List.getElem_finRange] at e
    subst i
    have lt : j < p.romSize := by simp at hj; omega
    unfold stampRows
    rw [hold_bits,List.map_ofFn,List.forall_mem_ofFn_iff]
    intro k
    have := slot_lt lt k.isLt
    have pos := rom_end p a
    left
    change expand a rom v (stampBase p a + j * p.wTs + k.val) = 0
    unfold expand compactWire
    rw [ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),
      ite_eq_left (by omega),Expr.eval]
  have start : ∃ tail, equations p prog = first ++ (ram ++ (stamps ++ tail)) := by
    unfold equations localRows imageRows
    have splitBits (n : ℕ) (f : Fin p.cells → Fin n → Expr) :
        bitRows f = ((List.finRange p.cells).take p.romSize).flatMap
          (fun i => (List.ofFn (f i)).map bitRow) ++
          ((List.finRange p.cells).drop p.romSize).flatMap (fun i => (List.ofFn (f i)).map bitRow) := by
      rw [← List.flatMap_append,List.take_append_drop]
      rfl
    rw [splitBits 32 (initial p a),splitBits p.wTs (stamp p a)]
    simp only [ram,List.append_assoc]
    exact ⟨_,rfl⟩
  obtain ⟨tail,e⟩ := start
  rw [compactRows,e,← len,List.drop_left,← ramLen,List.take_left,List.drop_left,
    ← stampLen,List.drop_left,hold_append,and_iff_right holds,hold_map]
  rw [hold_append,hold_append _ stamps tail,and_iff_right stampHolds]
  rw [← hold_append]
  simp only [Expr.eval_subst,ConstraintsHold]
  rfl

end Layout
end ProtogaLattice.Exec.Memory.Joint
