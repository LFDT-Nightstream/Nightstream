import ProtogaLattice.Implementation.Compression.Akita.Terminal.Range.Integer

/-! # Sequential product and quartic games for terminal radix-64 digit checks
Akita d50f700, `stages/{stage1,physical_l2_norm}.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRangeLayers
open Compression Compression.Game Compression.Lib CompressedArgument AkitaTerminalRangeTree AkitaFactoredCombination
attribute [local instance] Circuit.fact_nonSquare_v1

structure Output where
  point : List E
  gamma : E
  claim : E

noncomputable def layer {k : Nat} (d : Nat) (tabs : Fin (k+1) → Nat → E) (comb : MvPolynomial (Fin (k+1)) E)
    (taus : List E) (claim : E) : Game (Option Output) :=
  (AkitaFactored.game d (round tabs comb taus) taus [] claim).bind fun out =>
    .recv (Fin (k+1) → E) fun children =>
      if out.1.length = taus.length ∧ out.2 = MvPolynomial.eval children comb then
        .draw E (batchRoots children (tableAt tabs out.1)) fun gamma =>
          .pure (some ⟨out.1,gamma,AkitaFactored.horner (List.ofFn children) gamma⟩)
      else .pure none

def Wrong {k : Nat} (tabs : Fin (k+1) → Nat → E) (width : Nat) : Option Output → Prop
  | none => True
  | some o => o.point.length = width ∧ o.claim ≠ AkitaFactored.horner (List.ofFn (tableAt tabs o.point)) o.gamma

theorem avoids {k d : Nat} (tabs : Fin (k+1) → Nat → E) (comb : MvPolynomial (Fin (k+1)) E)
    (degree : comb.totalDegree ≤ d) (taus : List E) (claim : E)
    (bad : claim ≠ AkitaFactored.truth (terminal tabs comb) taus []) : (layer d tabs comb taus claim).Avoids (Wrong tabs taus.length) := by
  rw [layer,avoids_bind]
  apply (AkitaFactored.avoids (terminal tabs comb) (round tabs comb taus) taus [] claim (models tabs comb degree taus taus [] rfl) bad).mono
  intro out incorrect children
  dsimp only
  split
  · rename_i passed
    intro gamma outside
    refine ⟨passed.1,fun same => outside (batch_hit ?_ gamma same)⟩
    intro equal
    exact incorrect (passed.2.trans (congrArg (fun v => MvPolynomial.eval v comb) equal))
  · trivial

theorem cost {k d : Nat} (tabs : Fin (k+1) → Nat → E) (comb : MvPolynomial (Fin (k+1)) E)
    (degree : comb.totalDegree ≤ d) (taus : List E) (claim : E) :
    (layer d tabs comb taus claim).CostLe ((taus.length : ℝ)*(d/(Fintype.card E : ℝ))+k/(Fintype.card E : ℝ)) := by
  apply costLe_bind (AkitaFactored.cost (terminal tabs comb) (round tabs comb taus) taus [] claim (models tabs comb degree taus taus [] rfl))
  intro out children
  dsimp only
  split
  · refine ⟨0,?_,fun _ => le_rfl⟩
    simpa only [add_zero] using density_le _ _ (batch_card children (tableAt tabs out.1))
  · change 0 ≤ (k : ℝ) / Fintype.card E
    positivity

def Width (n : Nat) : Option Output → Prop
  | none => True
  | some o => o.point.length = n

theorem width {k : Nat} (d : Nat) (tabs : Fin (k+1) → Nat → E) (comb : MvPolynomial (Fin (k+1)) E)
    (taus : List E) (claim : E) : (layer d tabs comb taus claim).Ends (Width taus.length) := by
  rw [layer,ends_bind]
  apply Ends.of_forall
  intro out children
  dsimp only
  split
  · rename_i passed
    exact fun _ => passed.1
  · trivial

open Classical in
noncomputable def rangeGame (digits : Nat → E) (n : Nat) : Game (Option Output) :=
  .draw (Fin n → E) (Finset.univ.filter fun tau => AkitaTerminalInteger.InitialMiss digits (List.ofFn tau)) fun tau =>
    (layer 2 (hTables digits) productComb (List.ofFn tau) 0).bind fun
      | none => .pure none
      | some out => layer 4 (qTables digits) (quarticComb out.gamma) out.point out.claim

theorem range_width (digits : Nat → E) (n : Nat) : (rangeGame digits n).Ends (Width n) := by
  intro tau
  rw [ends_bind]
  apply (width 2 (hTables digits) productComb (List.ofFn tau) 0).mono
  rintro (_ | o) size
  · trivial
  · have len : o.point.length = n := by simpa only [Width,List.length_ofFn] using size
    simpa only [← len] using width 4 (qTables digits) (quarticComb o.gamma) o.point o.claim

theorem range_avoids (digits : Nat → E) (n : Nat) (invalid : ∃ j < 2^n, AkitaPhysicalNorm.roots 32 (digits j) ≠ 0) :
    (rangeGame digits n).Avoids (Wrong (qTables digits) n) := by
  classical
  intro tau outside
  have bad : 0 ≠ AkitaFactored.truth (terminal (hTables digits) productComb) (List.ofFn tau) [] := by
    rw [product_initial,ne_comm]
    intro zero
    apply outside
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,by simpa only [AkitaTerminalInteger.InitialMiss,List.length_ofFn] using And.intro invalid zero⟩
  rw [avoids_bind]
  apply (avoids (hTables digits) productComb productComb_degree _ _ bad).mono
  rintro (_ | o) result
  · trivial
  · obtain ⟨len,different⟩ := result
    have next : o.claim ≠ AkitaFactored.truth (terminal (qTables digits) (quarticComb o.gamma)) o.point [] := by
      simpa only [pair_batch,tableAt,quarter_initial] using different
    have size : o.point.length = n := by simpa only [List.length_ofFn] using len
    rw [← size]
    exact avoids _ _ (quarter_degree _) o.point o.claim next

theorem range_cost (digits : Nat → E) (n : Nat) :
    (rangeGame digits n).CostLe ((7*(n : ℝ)+8) / Fintype.card E) := by
  classical
  let q := (Fintype.card E : ℝ)
  let rest := (n : ℝ)*(2/q)+1/q + ((n : ℝ)*(4/q)+7/q)
  refine ⟨rest,?_,?_⟩
  · have start : density (Finset.univ.filter fun tau : Fin n → E => AkitaTerminalInteger.InitialMiss digits (List.ofFn tau)) ≤ n/q := by
      simpa only [q,E,Fq2.card,Nat.cast_pow] using AkitaTerminalInteger.initial_miss_loss digits n
    change density _ + rest ≤ (7*(n : ℝ)+8)/q
    calc
      _ ≤ (n : ℝ)/q + rest := add_le_add_left start rest
      _ = _ := by unfold rest; ring
  · intro tau
    apply costLe_bind_of (by simpa only [q,List.length_ofFn,Nat.cast_ofNat,Nat.cast_one] using cost (hTables digits) productComb productComb_degree (List.ofFn tau) 0)
      (width 2 (hTables digits) productComb (List.ofFn tau) 0)
    rintro (_ | o) size
    · change 0 ≤ (n : ℝ)*(4/q)+7/q
      dsimp [q]; positivity
    · have len : o.point.length = n := by simpa only [Width,List.length_ofFn] using size
      simpa only [q,len,Nat.cast_ofNat] using cost (qTables digits) (quarticComb o.gamma) (quarter_degree _) o.point o.claim

end ProtogaLattice.Exec.IVC.Lane.AkitaRangeLayers
