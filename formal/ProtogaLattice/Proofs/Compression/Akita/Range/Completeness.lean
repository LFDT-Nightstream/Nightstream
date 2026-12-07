import ProtogaLattice.Proofs.Compression.Game.Completeness
import ProtogaLattice.Spec.Compression.Akita.Integer.Game

/-! # Honest reports in the terminal integer norm game
Akita d50f700, `stages/{stage1,physical_l2_norm,stage2}.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRangeCompleteness
open Compression Compression.Game Compression.Lib CompressedArgument AkitaFactoredCombination AkitaTerminalRangeTree AkitaRangeLayers
attribute [local instance] Circuit.fact_nonSquare_v1

theorem factored_complete {d : Nat} (term : List E → E) (poly : List E → Polynomial E) (taus point : List E)
    (model : AkitaFactored.Models d term poly taus point) : CanEnsure
    (AkitaFactored.game d poly taus point (AkitaFactored.truth term taus point))
    (fun out => out.1.length = point.length + taus.length ∧ out.2 = term out.1) := by
  induction taus generalizing point with
  | nil => exact ⟨rfl,rfl⟩
  | cons tau rest ih =>
    let msg := fun i : Fin d => (poly point).coeff (i.val+1)
    refine ⟨msg,fun r => ?_⟩
    have h0 := model.2.1 0
    have h1 := model.2.1 1
    dsimp only [msg]
    rw [AkitaFactored.advance_eq,AkitaFactored.truth,← h0,← h1,AkitaFactored.recover_polynomial _ model.1,model.2.1 r]
    exact (ih (point ++ [r]) (model.2.2 r)).mono fun out h => ⟨by simp_all [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm],h.2⟩

def Exact {k : Nat} (tabs : Fin (k+1) → Nat → E) (n : Nat) (r : Option Output) : Prop :=
  ∃ o, r = some o ∧ o.point.length = n ∧ o.claim = AkitaFactored.horner (List.ofFn (tableAt tabs o.point)) o.gamma

theorem layer_complete {k d : Nat} (tabs : Fin (k+1) → Nat → E) (comb : MvPolynomial (Fin (k+1)) E)
    (degree : comb.totalDegree ≤ d) (taus : List E) (claim : E) (correct : claim = AkitaFactored.truth (terminal tabs comb) taus []) :
    CanEnsure (layer d tabs comb taus claim) (Exact tabs taus.length) := by
  rw [layer,correct]
  apply (factored_complete (terminal tabs comb) _ taus [] (models tabs comb degree taus taus [] rfl)).bind
  intro out checked
  refine ⟨tableAt tabs out.1,?_⟩
  dsimp only
  have size : out.1.length=taus.length := by simpa only [List.length_nil,Nat.zero_add] using checked.1
  rw [ite_eq_left ⟨size,checked.2⟩]
  exact fun g => ⟨_,rfl,size,rfl⟩

theorem range_complete (digits : Nat → E) (n : Nat) (valid : ∀ j < 2^n, AkitaPhysicalNorm.roots 32 (digits j) = 0) :
    CanEnsure (rangeGame digits n) (Exact (qTables digits) n) := by
  intro tau
  have correct : 0 = AkitaFactored.truth (terminal (hTables digits) productComb) (List.ofFn tau) [] := by
    rw [product_initial,mle_congr _ (u := fun _ => 0) (fun i hi => valid i (by simpa only [List.length_ofFn] using hi)),mle_const]
  apply (layer_complete _ _ productComb_degree _ _ correct).bind
  intro out result
  obtain ⟨o,rfl,width,equal⟩ := result
  have next : o.claim = AkitaFactored.truth (terminal (qTables digits) (quarticComb o.gamma)) o.point [] := by
    simpa only [quarter_initial,pair_batch,tableAt] using equal
  have size : o.point.length = n := by simpa only [List.length_ofFn] using width
  simpa only [size] using layer_complete _ _ (quarter_degree o.gamma) _ _ next

open AkitaPhysicalTerminal AkitaPhysicalStageTwo AkitaIntegerGame AkitaTerminalPhysicalRange

noncomputable def other (t : AkitaStageTwoRelation.Tables E) : Messages := fun p _ _ =>
  (AkitaStageTwoRelation.otherClaim t p.length,0)

theorem cubic_complete (t : AkitaStageTwoRelation.Tables E) (point : List E) (width : point.length = 17) :
    let tabs := physicalTables t terminalShape 64
    let sums : Claims := ⟨mle point tabs.image,mle point tabs.response,AkitaStageTwoRelation.otherClaim t point.length,0⟩
    CanEnsure (AkitaPhysicalStageTwo.game t terminalShape 64 point sums) (· = true) := by
  classical
  dsimp only
  intro draws
  let tables := augmented t terminalShape 64 point draws.1
  have fits : terminalShape.count ≤ 2^point.length := by rw [width]; decide
  have inside := address_lt (shape := terminalShape) (stride := 64) (by decide) (by decide)
    (by rw [width]; decide : terminalShape.count*terminalShape.digits ≤ 2^point.length)
  have model := AkitaStageTwoRelation.model tables point draws.2
  have correct : Claims.input ⟨mle point (physicalTables t terminalShape 64).image,mle point (physicalTables t terminalShape 64).response,
        AkitaStageTwoRelation.otherClaim t point.length,0⟩ draws.1 draws.2 = AkitaStageTwoRelation.truth tables point draws.2 [] := by
    rw [AkitaPhysicalStageTwo.initial t terminalShape 64 point draws.1 draws.2 fits inside]
    simp [Claims.input,AkitaStageTwoRelation.input,physicalTables,mul_comm]
  dsimp only
  rw [correct]
  apply (sumcheck_complete model point.length [] (by simp)).bind
  rintro _ ⟨p,rfl,len⟩
  change decide (AkitaStageTwoRelation.Checks tables point draws.2 (some (p,AkitaStageTwoRelation.truth tables point draws.2 p))) = true
  exact decide_eq_true ⟨p,_,rfl,len,AkitaStageTwoRelation.final tables point p draws.2 len⟩

theorem two_stage_complete (t : AkitaStageTwoRelation.Tables E) (o : Output) (width : o.point.length = 17)
    (value : o.claim = AkitaFactored.horner (List.ofFn (tableAt (qTables t.witness) o.point)) o.gamma)
    (reported : Nat) (norm : (reported : E) = (physicalTables t terminalShape 64).norm 17) :
    CanEnsure (twoStage t terminalShape 64 (leaf o) 8 (reported : E) (other t)) (· = true) := by
  let tabs := physicalTables t terminalShape 64
  intro merge
  have correct : (leaf o).input + merge*(reported : E) = AkitaPhysicalSumcheck.truth tabs o.point 8 o.gamma merge [] := by
    rw [AkitaPhysicalSumcheck.initial,norm,width]
    exact congrArg (·+merge*tabs.norm 17) (value.trans (leaf_initial t.witness o.point o.gamma))
  dsimp only
  rw [correct]
  apply (sumcheck_complete (AkitaPhysicalSumcheck.model tabs o.point 8 o.gamma merge) o.point.length [] (by simp)).bind
  rintro _ ⟨next,rfl,len⟩
  have lenNext : next.length = o.point.length := len
  simp only [continuation,leaf,lenNext,eq_self,ite_true]
  refine ⟨(mle next tabs.image,mle next tabs.response),?_⟩
  dsimp only
  have endEq := AkitaPhysicalSumcheck.final tabs o.point next 8 o.gamma merge len
  simp only [endEq,eq_self,ite_true]
  exact cubic_complete t next (len.trans width)

attribute [local irreducible] rangeGame twoStage

theorem honest_report (t : AkitaStageTwoRelation.Tables E) (cap reported : Nat)
    (within : reported ≤ cap) (canonical : reported < Params.v1Modulus)
    (valid : ∀ j < 2^17, AkitaPhysicalNorm.roots 32 (t.witness j) = 0)
    (norm : (reported : E) = (physicalTables t terminalShape 64).norm 17) :
    CanEnsure (AkitaIntegerGame.game t cap) (· = some reported) := by
  unfold AkitaIntegerGame.game
  apply (range_complete t.witness 17 valid).bind
  rintro _ ⟨o,rfl,width,value⟩
  refine ⟨(reported,other t),?_⟩
  dsimp only
  rw [ite_eq_left ⟨within,canonical⟩]
  apply (two_stage_complete t o width value reported norm).bind
  rintro _ rfl
  rfl

theorem perfect (t : AkitaStageTwoRelation.Tables E) (cap reported : Nat)
    (within : reported ≤ cap) (canonical : reported < Params.v1Modulus)
    (valid : ∀ j < 2^17, AkitaPhysicalNorm.roots 32 (t.witness j) = 0)
    (norm : (reported : E) = (physicalTables t terminalShape 64).norm 17) :
    ∃ strategy : Strategy (Option Nat), prob strategy (AkitaIntegerGame.game t cap) (· = some reported) = 1 :=
  ⟨_,(honest_report t cap reported within canonical valid norm).prob_one⟩

open AkitaPhysicalNorm in
theorem unit_norm (cap : Nat) (admitted : 1 ≤ cap) :
    let t : AkitaStageTwoRelation.Tables E := ⟨fun j => if j = 0 then 1 else 0,fun _ => 0,fun _ => 0⟩
    ∃ strategy : Strategy (Option Nat), prob strategy (AkitaIntegerGame.game t cap) (· = some 1) = 1 := by
  dsimp only
  let t : AkitaStageTwoRelation.Tables E := ⟨fun j => if j=0 then 1 else 0,fun _ => 0,fun _ => 0⟩
  apply perfect t cap 1 admitted (by decide)
  · intro j _
    rw [roots_iff]
    change ∃ d : Int, -(32 : Int) ≤ d ∧ d < 32 ∧ (if j=0 then (1:E) else 0) = (d : E)
    by_cases zero : j=0
    · exact ⟨1,by decide,by decide,by simp [zero]⟩
    · exact ⟨0,by decide,by decide,by simp [zero]⟩
  · have value : (physicalTables t terminalShape 64).norm 17 = terminalShape.fieldNorm (digitsAt terminalShape 64 t.witness) :=
      AkitaPhysicalSumcheck.padded_norm terminalShape _ _ 17 (by decide)
    rw [value]
    have addr (i d : Nat) : address 64 2 i d = 0 ↔ i=0 ∧ d=0 := by unfold address; omega
    have digit (i : Fin 16384) (d : Fin 2) :
        digitsAt terminalShape 64 t.witness i d = if i.val=0 ∧ d.val=0 then 1 else 0 := by
      simp only [digitsAt,t,terminalShape,addr]
    have entry (i : Fin 16384) :
        (∑ d, digitsAt terminalShape 64 t.witness i d * (terminalShape.basis : E)^d.val) =
        if i=0 then 1 else 0 := by
      change (∑ d : Fin 2, _) = _
      rw [Fin.sum_univ_two,digit i 0,digit i 1]
      by_cases zero : i=0
      · subst i; simp
      · have nz : i.val ≠ 0 := fun eqn => zero (Fin.ext eqn)
        simp [nz,zero]
    change (1:E) = ∑ i : Fin 16384, (∑ d : Fin 2, digitsAt terminalShape 64 t.witness i d * (terminalShape.basis : E)^d.val)^2
    calc
      (1:E) = ∑ i : Fin 16384, (if i=0 then (1:E) else 0) := by simp
      _ = _ := by
        apply Finset.sum_congr rfl
        intro i _
        calc
          _ = (if i=0 then (1:E) else 0)^2 := by split <;> simp
          _ = _ := congrArg (fun v : E => v^2) (entry i).symm

end ProtogaLattice.Exec.IVC.Lane.AkitaRangeCompleteness
