import ProtogaLattice.Proofs.Cost.Update.Table
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Encoding
import ProtogaLattice.Implementation.Folding.Lane.Prover.Context.Codec

/-!
# Recovering the normalized CCS from an update coefficient table
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Circuit CompilerModel CompilerCCS FoldProverSetup
open KeyCellEnumeration (rowCap slots)

def circuitTable (u : Update) := table rowCap (2^25) u

theorem width_bound (a : AcceptedUpdate) : a.val.1.block.width ≤ 2^25 := by
  have h := occupied_fits (UpdateInput.key a)
  change v1LaneFirstColumn + a.val.1.block.k ≤ 2^25 at h
  unfold v1LaneFirstColumn at h
  change 1+4+4+a.val.1.block.k ≤ 2^25
  omega

theorem projected_eq (a b : AcceptedUpdate) (kw : a.val.1.block.k=b.val.1.block.k)
    (same : circuitTable a.val=circuitTable b.val) (l : Fin 4) (i : Fin rowCap) (j : ℕ) :
    KeyPlacedCoefficient.projected a.val.1.block.width j (formAt l i.val a.val) =
    KeyPlacedCoefficient.projected b.val.1.block.width j (formAt l i.val b.val) := by
  have coeff := congrFun (congrFun (table_readback rowCap (2^25) a.val b.val same) l) i
  have widths : a.val.1.block.width=b.val.1.block.width := by simp only [Block.width,kw]
  unfold KeyPlacedCoefficient.projected
  cases ix : KeyPlacedCoefficient.localIndex j with
  | none => rfl
  | some c =>
    simp only [Option.elim_some,← widths]
    by_cases fits : c<a.val.1.block.width
    · simp only [ite_eq_left fits]
      exact congrFun coeff ⟨c,fits.trans_le (width_bound a)⟩
    · simp only [ite_eq_right fits]

theorem cells_injective {n M : ℕ} (xs ys : List (FqCell Params.v1Modulus n M))
    (h : xs.flatMap MatrixReader.cellBytes = ys.flatMap MatrixReader.cellBytes) : xs=ys := by
  rw [← ShapeMatrix.cell_bytes,← ShapeMatrix.cell_bytes] at h
  have hs := congrArg readWords h
  rw [readWords_bits,readWords_bits] at hs
  clear h
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all
  | cons c xs ih =>
    cases ys with
    | nil => simp at hs
    | cons d ys =>
      simp only [List.flatMap_cons,List.cons_append,List.nil_append,List.cons.injEq] at hs
      rcases c with ⟨cr,cc,cv⟩
      rcases d with ⟨dr,dc,dv⟩
      exact congrArg₂ List.cons (by congr 1 <;> apply Fin.ext <;> tauto) (ih _ hs.2.2.2)

def normalized (a : AcceptedUpdate) := clipped (UpdateInput.key a)

theorem slot_eq (a b : AcceptedUpdate) (kw : a.val.1.block.k=b.val.1.block.k)
    (same : circuitTable a.val=circuitTable b.val) (l : Fin 4) (i : ℕ) (hi : i<rowCap) (j : ℕ) :
    slots (normalized a) l i j=slots (normalized b) l i j := by
  rw [KeyCellEnumeration.at_coordinate _ l hi,KeyCellEnumeration.at_coordinate _ l hi]
  exact congrArg (KeyCellEnumeration.writeValue (v1LaneFirstRow+i) j) (projected_eq a b kw same l ⟨i,hi⟩ j)

theorem app_eq (a b : AcceptedUpdate) (kw : a.val.1.block.k=b.val.1.block.k)
    (same : circuitTable a.val=circuitTable b.val) (l : Fin 4) :
    KeyCCSWriter.application (normalized a) l = KeyCCSWriter.application (normalized b) l := by
  rw [← KeyCellEnumeration.slots_in_order (normalized a) l,← KeyCellEnumeration.slots_in_order (normalized b) l]
  apply List.flatMap_congr
  intro i hi
  apply List.flatMap_congr
  exact fun j _ => slot_eq a b kw same l i (List.mem_range.mp hi) j

theorem matrix_eq (a b : AcceptedUpdate) (kw : a.val.1.block.k=b.val.1.block.k)
    (same : circuitTable a.val=circuitTable b.val) (l : Fin 4) :
    (FoldProverContext.circuit (UpdateInput.key a)).mats l = (FoldProverContext.circuit (UpdateInput.key b)).mats l := by
  let A := (normalized a).val
  let B := (normalized b).val
  have app : KeyCCSAssembly.appCells A l = KeyCCSAssembly.appCells B l :=
    cells_injective (M:=2^25) _ _ (app_eq a b kw same l)
  change A.lane.dk.cs.mats l = B.lane.dk.cs.mats l
  rw [KeyCCSAssembly.matrix A,KeyCCSAssembly.matrix B,app]
  let pinned := (v1LaneAlone (ℓz:=17) (by decide)).padCols (by decide : 2^17≤2^25)
  have pkg (s : AcceptedUpdate) : KeyCCSAssembly.package (normalized s).val = pinned := rfl
  have first := congrArg (fun ccs : FqCCS Params.v1Modulus (2^25) (2^25) 4 => ccs.mats l) ((pkg a).trans (pkg b).symm)
  exact congrArg₂ (List.append (α:=FqCell Params.v1Modulus (2^25) (2^25))) first rfl


theorem circuit_eq (a b : AcceptedUpdate) (kw : a.val.1.block.k=b.val.1.block.k)
    (same : circuitTable a.val=circuitTable b.val) :
    FoldProverContext.circuit (UpdateInput.key a) = FoldProverContext.circuit (UpdateInput.key b) := by
  have ext {q n M s : ℕ} {X Y : FqCCS q n M s} (m : X.mats=Y.mats) (t : X.terms=Y.terms) (w : X.w=Y.w) : X=Y := by
    cases X; cases Y; simp_all
  have terms (u : AcceptedUpdate) : (FoldProverContext.circuit (UpdateInput.key u)).terms =
      [(1,[0,1]),(-1,[2]),(1,[3,3,3,3,3,3,3])] := rfl
  have width (u : AcceptedUpdate) : (FoldProverContext.circuit (UpdateInput.key u)).w=4 := rfl
  exact ext (X:=FoldProverContext.circuit (UpdateInput.key a)) (Y:=FoldProverContext.circuit (UpdateInput.key b))
    (funext (matrix_eq a b kw same)) ((terms a).trans (terms b).symm) ((width a).trans (width b).symm)

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
