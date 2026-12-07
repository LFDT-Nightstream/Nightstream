import ProtogaLattice.Proofs.Compression.Akita.Terminal.Range.RangeTree

/-! # Classification of the reported integer norm on the terminal radix-64 path
Akita d50f700, `stages/{stage1,physical_l2_norm,stage2}.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInteger
open Compression.Lib CompressedArgument AkitaTerminalPhysicalRange AkitaPhysicalTerminal AkitaPhysicalNorm AkitaPhysicalStageTwo
  AkitaPhysicalRoundRoots AkitaTerminalRangeTree AkitaTerminalCubicOutput AkitaRecursiveStageOne
attribute [local instance] Circuit.fact_nonSquare_v1

def IntegerReport (witness : Nat → E) (leaf : Leaf) (cap : Nat) : Prop :=
  ∃ z : Fin terminalShape.count → Fin terminalShape.digits → Int,
    (∀ i d, -32 ≤ z i d ∧ z i d < 32 ∧ digitsAt terminalShape 64 witness i d = (z i d : E)) ∧
    terminalShape.squaredNorm z = wordValue (leaf.remaining.take 16) ∧ terminalShape.squaredNorm z ≤ cap

def InitialMiss (witness : Nat → E) (eq : List E) : Prop :=
  (∃ j < 2^eq.length, roots 32 (witness j) ≠ 0) ∧ mle eq (fun j => roots 32 (witness j)) = 0

open Finset Classical in
theorem initial_miss_loss (witness : Nat → E) (n : Nat) :
    density (univ.filter fun tau : Fin n → E => InitialMiss witness (List.ofFn tau)) ≤
      n / (Params.v1Modulus : ℝ)^2 := by
  by_cases invalid : ∃ j < 2^n, roots 32 (witness j) ≠ 0
  · have bound := density_mle_zero_le n (fun j => roots 32 (witness j)) invalid
    apply le_trans _ (by simpa only [E,Fq2.card,Nat.cast_pow] using bound)
    apply density_mono
    intro tau hit
    simp only [mem_filter,mem_univ,true_and,InitialMiss,List.length_ofFn] at hit ⊢
    exact hit.2
  · simp only [InitialMiss,List.length_ofFn,invalid,false_and,filter_false,density_empty]
    positivity

def Classified (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared) (sw : AkitaTerminalWitness.Checkpoint)
    (product : Product) (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint) : Prop :=
  let eq := equality sw.tau0.point
  IntegerReport witness leaf cap ∨ InitialMiss witness eq ∨ TreeHit witness eq product leaf ∨
    NativeTargets (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
      (p.fields.openingClaim sw.tau1.point)

theorem classify_report (row : Nat × Nat) (reg : row ∈ CompressedSchedule.rows) (witness baseWeight : Nat → E)
    (p : AkitaTerminalRawRelation.Prepared) (sw : AkitaTerminalWitness.Checkpoint) (product : Product)
    (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (productRead : readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some product)
    (quarticRead : readQuartic product = some leaf) (direct : readDirect leaf cap = some range)
    (leafLen : leaf.point.length = 17) (rangeLen : range.point.length = 17)
    (cubic : AkitaTerminalHandoff.read range.batch.state range.batch.remaining
      (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c)
    (matrix : E) (weights : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (opened : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    Classified witness baseWeight p sw product leaf cap range c := by
  classical
  let t := rawTables witness baseWeight
  let tabs := physicalTables t terminalShape 64
  let eq := equality sw.tau0.point
  let coords := digitsAt terminalShape 64 witness
  let norm := wordValue (leaf.remaining.take 16)
  have finalHit (bad : leaf.input ≠ tabs.rangeClaim leaf.point 8 leaf.gamma ∨ (norm : E) ≠ tabs.norm leaf.point.length) :
      NativeTargets t leaf cap range c (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point) :=
    restored_native _ _ _ _ _ _ _ direct rangeLen cubic
      (terminal_inputs witness baseWeight p sw leaf cap range c direct rangeLen cubic bad matrix weights opened checked)
  by_cases value : (norm : E) = terminalShape.fieldNorm coords
  · by_cases valid : ∀ i d, roots 32 (coords i d) = 0
    · obtain ⟨r,read,_⟩ := Option.bind_eq_some_iff.mp direct
      have profile : registered row 6 = some terminalShape := by simp [registered,reg,terminalShape]
      exact Or.inl (accepted_integer_norm row 6 terminalShape profile leaf 8 cap r read coords valid value)
    · push Not at valid
      obtain ⟨i,d,bad⟩ := valid
      obtain ⟨tr,_,_,_,rounds,_,_,_,leafEq⟩ := quartic_checked product leaf quarticRead
      have n := ((AkitaSumcheckWire.readRounds_iff ..).mp rounds).1
      have m := ((AkitaSumcheckWire.readRounds_iff ..).mp ((readProduct_iff ..).mp productRead).1).1
      have eqLen : eq.length = 17 := by
        rw [leafEq,List.length_map] at leafLen
        simp only [List.length_map] at n
        exact m.symm.trans (n.symm.trans leafLen)
      by_cases zero : mle eq (fun j => roots 32 (witness j)) = 0
      · exact Or.inr (Or.inl ⟨⟨_,address_lt (shape := terminalShape) (stride := 64) (by decide) (by decide)
            (by rw [eqLen]; decide) i d,bad⟩,zero⟩)
      · rcases AkitaTerminalRangeTree.classify witness eq _ _ product leaf productRead quarticRead zero with tree | miss
        · exact Or.inr (Or.inr (Or.inl tree))
        · exact Or.inr (Or.inr (Or.inr (finalHit (Or.inl miss))))
  · apply Or.inr ∘ Or.inr ∘ Or.inr
    apply finalHit ∘ Or.inr
    rwa [show tabs.norm leaf.point.length = terminalShape.fieldNorm coords from
      AkitaPhysicalSumcheck.padded_norm terminalShape coords _ _ (by rw [leafLen]; decide)]

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalInteger
