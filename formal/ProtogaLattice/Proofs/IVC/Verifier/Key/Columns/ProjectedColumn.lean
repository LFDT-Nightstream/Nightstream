import ProtogaLattice.Implementation.IVC.Verifier.Key.Input.Column
import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoice

/-!
# Computing one global matrix coefficient from a selected raw form in a v1 request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyProjectedColumn

open Turing Protocols.IVC BytePipeline BytePolynomial CompilerModel CompilerCCS Circuit
open MatrixReader (word)
open KeyPlacedCoefficient (global localIndex projected)
open KeyPreparation (input)

def keep : Program Unit Unit Unit := ⟨(),(),(),fun _ => .halt⟩

theorem keep_time (bytes : List UInt8) : Nonempty (TM2OutputsInTime keep.tm bytes (some bytes) 1) := by
  refine ⟨{steps:=1,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩
  apply congrArg some; apply congrArg (TM2.Cfg.mk _ _); funext u; cases u; rfl

def guarded := ByteChoice.program (DimensionWriter.constant (word 0)) keep
def flag (b : Bool) : UInt8 := if b then 1 else 0

theorem mask : Computes (fun p : Bool × F => flag p.1 :: word p.2.val)
    (fun p => word (if p.1 then p.2.val else 0)) := by
  refine ⟨⟨guarded⟩,Polynomial.X+5,fun p => ?_⟩
  rcases p with ⟨b,x⟩; cases b
  · have h := ByteChoice.choose_left (DimensionWriter.constant (word 0)) keep _ _ _
      (DimensionWriter.constant_time (word 0) (word x.val))
    obtain ⟨r⟩ := h
    refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
    simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,List.length_cons]; omega
  · have h := ByteChoice.choose_right (DimensionWriter.constant (word 0)) keep _ _ _ (keep_time (word x.val))
    obtain ⟨r⟩ := h
    refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
    simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,List.length_cons]; omega

theorem coefficient (f : BoundedKeyInput → Lin Params.v1Modulus) (j : ℕ)
    (row : Computes input (fun s => bits (linWords (f s)))) :
    Computes input (fun s => word (projected s.val.app.block.width j (f s)).val) := by
  cases idx : localIndex j with
  | none =>
    simp only [projected,idx,Option.elim_none,Fin.val_zero]
    exact KeyCCSWriter.constant_output (word 0)
  | some i =>
    have v := row.follow ((KeyFormCoefficient.machine i).on f)
    let p (s : BoundedKeyInput) : Bool × F := (decide (i<s.val.app.block.width),(f s).coeffAt i)
    have bytes : Computes input (fun s => flag (p s).1 :: word (p s).2.val) := by
      simpa only [flag,p,decide_eq_true_eq,List.singleton_append] using (KeyInputColumn.fits i).append v
    have out (s : BoundedKeyInput) : (if (p s).1 then (p s).2.val else 0) = (projected s.val.app.block.width j (f s)).val := by
      by_cases h : i<s.val.app.block.width <;> simp [p,projected,idx,h]
    simpa only [out] using bytes.follow (mask.on p)

theorem inside (s : KeyInput) (i : ℕ) (bound : i<s.app.block.width) : global i < KeyCCSAssembly.Cols s := by
  have fit := ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.1
  change v1LaneFirstColumn+s.app.block.k ≤ KeyCCSAssembly.Cols s at fit
  change i < 9+s.app.block.k at bound
  unfold global blockColumn
  unfold v1LaneFirstColumn at *
  split_ifs <;> omega

theorem outside (s : KeyInput) (j : ℕ) (h : KeyCCSAssembly.Cols s ≤ j) (f : Lin Params.v1Modulus) :
    projected s.app.block.width j f = 0 := by
  unfold projected
  cases idx : localIndex j with
  | none => rfl
  | some i =>
    have dest := (KeyPlacedCoefficient.inverse i j).mp idx
    have miss : ¬i<s.app.block.width := fun hi => by have := inside s i hi; omega
    simp [miss]

theorem missing (w j : ℕ) : projected w j (0 : Lin Params.v1Modulus) = 0 := by
  unfold projected
  cases localIndex j with
  | none => rfl
  | some i =>
    have coeff : (0 : Lin Params.v1Modulus).coeffAt i=0 := by
      change (if i=0 then 0 else 0) + (([] : List F).sum) = 0
      simp
    simp [coeff]

end ProtogaLattice.Exec.IVC.LaneCost.KeyProjectedColumn
