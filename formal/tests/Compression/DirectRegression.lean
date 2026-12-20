import ProtogaLattice.Claims.Compression.History.Direct
import tests.Meta.AxiomAudit

/-! # Original tapes, table decoding and challenge-dependent bad sets -/

namespace ProtogaLattice.Tests.DirectRegression

open Compression.Game Compression.Lib Exec.IVC.Lane CompressedArgument TableRead ReplayWork
open scoped Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

theorem tapeBoundary :
    Readback.swap (show 2 ≤ 3 by decide) (![true,false], ![false,true,true]) =
      (![false,true], ![true,false,true]) := by decide

theorem tableBoundary :
    entry [true,false,true] 0 = 5 ∧
    entry (List.replicate 64 false ++ [true,true]) 1 = 3 ∧
    entry (List.replicate 64 true) 0 = 58 ∧ entry [] 1 = 0 := by decide

theorem shortHeader (raw : List Bool) (short : raw.length < 576) :
    (ClaimSource.supplied (k := 1)).read raw = none := by
  cases h : (ClaimSource.supplied (k := 1)).read raw with
  | none => rfl
  | some s =>
    have n := RegisteredLayout.supplied_length s h
    omega

theorem exactFile (x : Fin 1 → ClaimSource.Words) (bs : List UInt8) :
    ClaimSource.supplied.read (Exec.IVC.AdaptiveFoldGame.seedBits ((ClaimSource.header 1).encode x ++ bs)) =
      some ⟨ClaimSource.statement ∘ x,bs⟩ :=
  (ClaimSource.supplied_iff _ _).mpr ⟨x,rfl,rfl⟩

open BatchHistory AkitaCheckpoint Exec.IVC.InteractiveGame.Checkpoint in
theorem allLanes :
    let upper := successBound 32 (2^21) (2^34) 137 118
      (jointFold (2^21) (2^34)) (jointAkita (2^21) (2^34)) (2^22)
    95868/10^8 < upper ∧ upper < 95869/10^8 ∧ upper < 1/2^10 := by
  norm_num [successBound,fixedLoss,BatchHistory.slope,sharedLoss,adaptiveRate,Adaptive.lossBound,
    Params.v1Modulus_eq,jointFold,jointAkita,replayFold,replayAkita,foldWork,bindingWork]

open Exec.IVC.AdaptiveFoldGame in
theorem malformedKernel {Ω : Type} [Fintype Ω] (reported : Ω → Prop) :
    let em : Paired Ω := ⟨resubmit [true],Equiv.refl _⟩
    let wins := keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed
    chance (fun r => wins (em.solver.output r)) = 0 ∧ em.solverLoss reported wins = chance reported := by
  intro em wins
  have invalid : ¬ wins [true] := by
    rintro ⟨v,h,_⟩
    rw [show readOctets [true] = none from rfl,Option.bind_none] at h
    contradiction
  have zero : chance (fun r => wins (em.solver.output r)) = 0 := by
    simp [chance,em,resubmit_output,invalid]
  refine ⟨zero,?_⟩
  rw [Paired.solverLoss,zero,zero_add]
  have miss (t : Ω × em.solver.Coins) : ¬ wins (em.output t) := by
    change ¬ wins ((resubmit [true]).output t.2)
    rw [resubmit_output]
    exact invalid
  simp only [miss,not_false_eq_true,and_true]
  exact first_marginal reported

def cube : Trial Bool where
  Domain := Bool
  bad := {true}
  sample := id
  uniform s := by
    rw [chance,Fintype.expect_eq_sum_div_card]
    simp only [id_eq]
    unfold density
    congr 1
    have size := Finset.sum_boole (R := ℝ) (fun x => x ∈ s) Finset.univ
    rw [Finset.filter_mem_eq_inter,Finset.univ_inter] at size
    refine Eq.trans ?_ size
    exact Finset.sum_congr rfl fun x _ => by by_cases h : x ∈ s <;> simp [h]

def swapTest : Comparison Bool 1 where
  Aux := Bool
  trial _ _ := cube
  perm _ := Equiv.prodComm Bool Bool

theorem matched : chance (swapTest.gap (fun x p => p = observe {true} x)) = 0 := by
  have never (t : swapTest.Tape) : ¬swapTest.gap (fun x p => p = observe {true} x) t := by
    rintro ⟨p,rfl,_,miss⟩
    exact miss ⟨0,rfl⟩
  simp [chance,never]

theorem chosenAfter {Q : ℕ} (C : Comparison E Q) :
    1 - (Q:ℝ) / Fintype.card E ≤ chance (C.gap (fun x p => p = observe {x} x)) := by
  have small (t : E) (p : Observation) (h : p = observe {t} t) : p.risk ≤ 1 / Fintype.card E := by
    cases h
    simp only [Observation.risk,observe,density,Finset.card_singleton,Nat.cast_one]
    exact le_rfl
  have bound := C.bound (fun x p => p = observe {x} x) (fun _ => True) (by positivity) small
    (fun t _ => ⟨_,rfl,Finset.mem_singleton_self _⟩)
  rw [sub_le_iff_le_add,add_comm,div_eq_mul_one_div]
  simpa only [chance,ite_true,Fintype.expect_const] using bound

end ProtogaLattice.Tests.DirectRegression

#audit_axioms ProtogaLattice.Tests.DirectRegression.tapeBoundary
#audit_axioms ProtogaLattice.Tests.DirectRegression.tableBoundary
#audit_axioms ProtogaLattice.Tests.DirectRegression.matched
#audit_axioms ProtogaLattice.Tests.DirectRegression.chosenAfter
#audit_axioms ProtogaLattice.Tests.DirectRegression.shortHeader
#audit_axioms ProtogaLattice.Tests.DirectRegression.exactFile
#audit_axioms ProtogaLattice.Tests.DirectRegression.allLanes
#audit_axioms ProtogaLattice.Tests.DirectRegression.malformedKernel
