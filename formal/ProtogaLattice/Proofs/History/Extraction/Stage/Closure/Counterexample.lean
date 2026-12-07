import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Obstruction

/-!
# A canonical stage-result encoding for which recursive closure fails
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageClosureCounterexample

open Protocols.IVC

open Classical in
private noncomputable def padded {α : Type} (enc : Encoding α) (old : α) (n : ℕ) (x : α) : List Bool :=
  if x = old then [] else true :: (List.replicate n false ++ enc.encode x)

theorem injective {α : Type} (enc : Encoding α) (old : α) (n : ℕ) :
    Function.Injective (padded enc old n) := by
  classical
  intro x y eq
  by_cases hx : x=old <;> by_cases hy : y=old <;> simp [padded,hx,hy] at eq
  · exact hx.trans hy.symm
  · exact Option.some.inj (((enc.canonical _ x).mpr eq).symm.trans ((enc.canonical _ y).mpr rfl))

open Classical in
private noncomputable def codec {α : Type} (enc : Encoding α) (old : α) (n : ℕ) : Encoding α where
  encode := padded enc old n
  decode s := if h : ∃ a, padded enc old n a = s then some h.choose else none
  canonical s a := by
    split
    next h =>
      rw [Option.some.injEq]
      exact ⟨fun eq => (congrArg (padded enc old n) eq.symm).trans h.choose_spec,
        fun eq => injective enc old n (h.choose_spec.trans eq.symm)⟩
    next h => exact ⟨nofun,fun eq => False.elim (h ⟨a,eq⟩)⟩

private def pendingStage {T : Types} (c : Claim T T.RunningWitness) (f : FoldClaim T) : Stage T T.RunningWitness where
  Tape := Unit
  claim _ := c
  pending _ := .fold 1 c.z0 c.zn [] f

private def report {T : Types} (st : Stage T T.RunningWitness) (b : T.Break) : NifsExtractor st.nifs where
  Coins := Fin 0 → Bool
  run _ _ := .inr b

/-- The unrestricted recursive-closure rule fails on a canonical stage-result encoding.
The current stage has one pending fold and the efficient extractor always returns the same value in the break branch. -/
theorem fails {T : Types} (S : Scheme T) (R : Relations T) (base : StageWire T)
    (c : Claim T T.RunningWitness) (f : FoldClaim T) (b : T.Break) (p foldCost : MachineProfile)
    (emptyOK : p.Admits (fun _ => 0) (fun _ _ => [])) :
    ∃ wire : StageWire T, ¬ Closed S R (foldAdmitted foldCost wire) (stageAdmitted p wire)
      (extractorEfficient (ConstantOutput.profile (base.opening.encode (.inr b)).length) wire) := by
  classical
  let st := pendingStage c f
  let E := report st b
  let d : (st.next S R E).Tape := ((),Fin.elim0)
  let x := (base.tape (st.next S R E).Tape).encode d
  let n := meanOutputBudget p x.length
  let old := (st.claim (),st.pending ())
  let wire : StageWire T := {base with stage := codec base.stage old n}
  refine ⟨wire,?_⟩
  have before : stageAdmitted p wire st :=
    ⟨fun _ _ => [],emptyOK,fun t => by cases t; simp [wire,codec,padded,old]⟩
  have eff : extractorEfficient (ConstantOutput.profile (base.opening.encode (.inr b)).length) wire st.nifs E :=
    ⟨0,Equiv.refl _,fun _ _ => base.opening.encode (.inr b),ConstantOutput.admitted _,fun _ _ => rfl⟩
  intro closed
  obtain ⟨run,cost,correct⟩ := closed.next st E before eff
  have hs := correct d
  change run x Fin.elim0 = padded base.stage old n (c,.done (.broken b)) at hs
  have different : (c,Pending.done (.broken b)) ≠ old := by
    intro eq
    have no := congrArg Prod.snd eq
    change Pending.done (.broken b) = Pending.fold 1 c.z0 c.zn [] f at no
    contradiction
  rw [padded,ite_eq_right different] at hs
  have total := output_sum_le cost x
  have one := Finset.single_le_sum (f:=fun t => (run x t).length) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ (Fin.elim0 : Fin 0 → Bool))
  have bound := one.trans total
  rw [hs] at bound
  change _ ≤ n*2^0 at bound
  simp only [List.length_cons,List.length_append,List.length_replicate,pow_zero,Nat.mul_one] at bound
  omega

open Circuit

attribute [local instance] fact_nonSquare_v1

/-- At any v1 setup, a stage profile admitting the empty-output machine can fail recursive
closure with an extractor profile admitting one fixed value in the break branch. -/
theorem v1 (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
    (p foldCost : MachineProfile) (emptyOK : p.Admits (fun _ => 0) (fun _ _ => [])) :
    ∃ wire : StageWire (a.lane seed).types,
      ¬ Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire) (stageAdmitted p wire)
        (extractorEfficient (ConstantOutput.profile (base.opening.encode (.inr 0)).length) wire) := by
  let c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness := ⟨1,0,0,none⟩
  let f : FoldClaim (a.lane seed).types :=
    ⟨0,laneInitAcc,(0,0),(a.lane seed).zeroProof,laneInitAcc,0⟩
  exact fails (a.scheme seed) (a.relation seed) base c f 0 p foldCost emptyOK

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageClosureCounterexample
