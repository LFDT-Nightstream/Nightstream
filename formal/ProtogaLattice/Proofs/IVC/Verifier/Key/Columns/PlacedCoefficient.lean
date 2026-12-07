import ProtogaLattice.Proofs.IVC.Verifier.Key.Columns.FormCoefficient

/-!
# Local coefficients contributing to a global column of the assembled v1 matrix
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyPlacedCoefficient

open Circuit CompilerModel

def global (i : ℕ) := if i=0 then 0 else blockColumn 4 17 (v1LaneFirstColumn-9) i + 9

def localIndex (j : ℕ) : Option ℕ :=
  if j=0 then some 0 else if 26≤j ∧ j<34 then some (j-25) else
    if v1LaneFirstColumn ≤ j then some (9+(j-v1LaneFirstColumn)) else none

def placed (w : ℕ) (f : Lin Params.v1Modulus) :=
  (f.place w (blockColumn 4 17 (v1LaneFirstColumn-9))).shift 9

theorem inverse (i j : ℕ) : localIndex j = some i ↔ global i = j := by
  unfold localIndex global blockColumn v1LaneFirstColumn
  split_ifs <;> simp_all <;> omega

theorem global_zero (i : ℕ) : global i=0 ↔ i=0 := by simpa only [localIndex,ite_true,Option.some.injEq,eq_comm] using (inverse i 0).symm

def projected (w j : ℕ) (f : Lin Params.v1Modulus) : F :=
  (localIndex j).elim 0 (fun i => if i<w then f.coeffAt i else 0)

theorem add_term (w j i : ℕ) (a x : F) (xs : List (ℕ × F)) :
    (placed w ⟨a,(i,x)::xs⟩).coeffAt j = (placed w ⟨a,xs⟩).coeffAt j +
      (if i<w ∧ global i=j ∨ i=0 ∧ j=0 then x else 0) := by
  by_cases iz : i=0 <;> by_cases jz : j=0 <;> by_cases fit : i<w <;>
    by_cases dest : blockColumn 4 17 (v1LaneFirstColumn-9) i+9=j <;>
      simp [placed,Lin.coeffAt,Lin.place,Lin.shift,global,iz,jz,fit,dest] <;> first | omega | ac_rfl

theorem local_add (i k : ℕ) (a x : F) (xs : List (ℕ × F)) :
    (⟨a,(k,x)::xs⟩ : Lin Params.v1Modulus).coeffAt i =
      (⟨a,xs⟩ : Lin Params.v1Modulus).coeffAt i + (if k=i then x else 0) := by
  by_cases eq : k=i <;> simp [Lin.coeffAt,eq]; ac_rfl

theorem mapped (w j : ℕ) (hw : 0<w) (f : Lin Params.v1Modulus) : (placed w f).coeffAt j = projected w j f := by
  obtain ⟨a,xs⟩ := f
  induction xs with
  | nil =>
    by_cases zero : j=0
    · subst j; simp [placed,projected,localIndex,Lin.place,Lin.shift,Lin.coeffAt,hw]
    · have nz : localIndex j ≠ some 0 := fun eq => zero ((inverse 0 j).mp eq).symm
      cases idx : localIndex j with
      | none => simp [projected,placed,idx,Lin.place,Lin.shift,Lin.coeffAt,zero]
      | some i =>
        have pos : i ≠ 0 := by rintro rfl; contradiction
        simp [placed,projected,idx,Lin.place,Lin.shift,Lin.coeffAt,zero,pos]
  | cons p xs ih =>
    obtain ⟨i,x⟩ := p
    rw [add_term,ih]
    have match_iff : (i<w ∧ global i=j ∨ i=0 ∧ j=0) ↔ i<w ∧ localIndex j=some i := by
      rw [inverse]
      constructor
      · rintro (yes|⟨rfl,rfl⟩)
        · exact yes
        · exact ⟨hw,rfl⟩
      · exact Or.inl
    simp only [match_iff,projected]
    cases idx : localIndex j with
    | none => simp
    | some k =>
      simp only [Option.elim_some,Option.some.injEq]
      by_cases eq : i=k <;> by_cases fit : k<w <;> simp [local_add,eq,fit,eq_comm]

theorem selected (s : KeyInput) (r : Row Params.v1Modulus) (l : Fin 4) (j : ℕ) :
    (KeyCCSAssembly.select l ((r.place s.app.block.width (blockColumn 4 17 (v1LaneFirstColumn-9))).shift 9)).coeffAt j =
    projected s.app.block.width j (KeyCCSAssembly.select l r) := by
  have shape : KeyCCSAssembly.select l ((r.place s.app.block.width (blockColumn 4 17 (v1LaneFirstColumn-9))).shift 9) =
      placed s.app.block.width (KeyCCSAssembly.select l r) := by fin_cases l <;> rfl
  rw [shape,mapped]
  unfold Block.width
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyPlacedCoefficient
