import ProtogaLattice.Proofs.Compression.Akita.Physical.StageTwo

/-! # The sequential fused and cubic physical norm games
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs`. The prover chooses the two endpoint
evaluations after the fused rounds and before the two fresh uniform batching challenges. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo

open Compression Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaPhysicalSumcheck
attribute [local instance] Circuit.fact_nonSquare_v1

def physicalTables (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) : AkitaPhysicalSumcheck.Tables :=
  ⟨fun j => AkitaDigitRange.image (t.witness j),virtualTable shape stride t.witness⟩

open Compression.Game Classical in
noncomputable def continuation (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat)
    (leaf : AkitaTerminalPhysicalRange.Leaf) (quartets : Nat) (merge : E)
    (other : List E → E → E → E × E) : Option (List E × E) → Game Bool
  | none => .pure false
  | some (next,value) =>
    if next.length = leaf.point.length then .recv (E × E) fun pair =>
      let image := pair.1
      let virtual := pair.2
      if value = eqEval leaf.point next * AkitaTerminalPhysicalRange.leafValueAt quartets leaf.gamma image +
          merge * virtual^2 then
        let extra := other next image virtual
        game t shape stride next ⟨image,virtual,extra.1,extra.2⟩
      else .pure false
    else .pure false

open Compression.Game in
noncomputable def twoStage (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat)
    (leaf : AkitaTerminalPhysicalRange.Leaf) (quartets : Nat) (reported : E) (other : List E → E → E → E × E) : Game Bool :=
  let tables := physicalTables t shape stride
  .draw E (AkitaPhysicalSumcheck.batchRoots tables leaf.point quartets leaf.gamma leaf.input reported) fun merge =>
    (sumcheck 5 (AkitaPhysicalSumcheck.rounds tables leaf.point quartets leaf.gamma merge) leaf.point.length []
      (leaf.input+merge*reported)).bind (continuation t shape stride leaf quartets merge other)

open Compression.Game in
theorem two_stage_avoids (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat)
    (leaf : AkitaTerminalPhysicalRange.Leaf) (quartets : Nat) (reported : E)
    (other : List E → E → E → E × E)
    (wrong : leaf.input ≠ (physicalTables t shape stride).rangeClaim leaf.point quartets leaf.gamma ∨
      reported ≠ (physicalTables t shape stride).norm leaf.point.length) :
    (twoStage t shape stride leaf quartets reported other).Avoids (· = false) := by
  classical
  let tables := physicalTables t shape stride
  intro merge outside
  rw [avoids_bind]
  apply (AkitaPhysicalSumcheck.rounds_avoid tables leaf.point quartets leaf.gamma merge _
    (fun eqn => outside (AkitaPhysicalSumcheck.inputs_root _ _ _ _ _ _ _ wrong eqn))).mono
  intro out unchecked
  cases out with
  | none => rfl
  | some result =>
    obtain ⟨next,value⟩ := result
    simp only [continuation]
    split
    · rename_i len
      intro pair
      dsimp only
      split
      · rename_i passed
        apply avoids
        by_contra no
        simp only [Wrong,not_or,not_not] at no
        exact unchecked ⟨next,value,rfl,len,by simpa only [tables,physicalTables,← no.1,← no.2] using passed⟩
      · rfl
    · rfl

open Compression.Game in
theorem two_stage_cost (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat)
    (leaf : AkitaTerminalPhysicalRange.Leaf) (quartets : Nat) (reported : E)
    (other : List E → E → E → E × E)
    (fits : shape.count ≤ 2^leaf.point.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^leaf.point.length) :
    (twoStage t shape stride leaf quartets reported other).CostLe ((2+8*(leaf.point.length : ℝ))/Fintype.card E) := by
  classical
  let tables := physicalTables t shape stride
  let n := leaf.point.length
  let q := (Fintype.card E : ℝ)
  let first := (n : ℝ)*(5/q)
  let second := (1 + 3*(n : ℝ))/q
  refine ⟨first+second,?_,?_⟩
  · have charge : density (AkitaPhysicalSumcheck.batchRoots tables leaf.point quartets leaf.gamma leaf.input reported) ≤
        1 / q := density_linePoly_le ..
    exact (add_le_add_left charge (first+second)).trans_eq (by unfold first second; ring)
  · intro merge
    have room : ([] : List E).length + n ≤ n := by simp
    have firstCost := sumcheck_costLe 5 _ _ (AkitaPhysicalSumcheck.model tables leaf.point quartets leaf.gamma merge).degree
      _ [] (leaf.input+merge*reported) room
    apply costLe_bind firstCost
    intro out
    have pos : 0 ≤ second := by dsimp [second,q]; positivity
    cases out with
    | none => exact pos
    | some result =>
      obtain ⟨next,value⟩ := result
      simp only [continuation]
      split
      · rename_i len
        intro pair
        dsimp only
        split
        · simpa only [second,n,q,len] using cost t shape stride next
            ⟨pair.1,pair.2,(other next pair.1 pair.2).1,(other next pair.1 pair.2).2⟩ (len ▸ fits) (len ▸ inside)
        · exact pos
      · exact pos

open Compression.Game in
theorem two_stage_loss (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat)
    (leaf : AkitaTerminalPhysicalRange.Leaf) (quartets : Nat) (reported : E)
    (other : List E → E → E → E × E) (strategy : Strategy Bool)
    (fits : shape.count ≤ 2^leaf.point.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^leaf.point.length)
    (wrong : reported ≠ (physicalTables t shape stride).norm leaf.point.length) :
    prob strategy (twoStage t shape stride leaf quartets reported other) (· = true) ≤
      (2 + 8 * (leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 := by
  simpa only [Bool.not_eq_false,E,Fq2.card,Nat.cast_pow] using prob_not_le strategy _ _ _
    (two_stage_avoids t shape stride leaf quartets reported other (Or.inr wrong))
    (two_stage_cost t shape stride leaf quartets reported other fits inside)

def registeredStride (level : Nat) := if level = 3 then 128 else 64

theorem address_lt {shape : Shape} {stride n : Nat} (positive : 0 < stride) (aligned : stride ∣ shape.count)
    (room : shape.count * shape.digits ≤ 2^n) (i : Fin shape.count) (d : Fin shape.digits) :
    address stride shape.digits i d < 2^n := by
  have block : i.val/stride < shape.count/stride := (Nat.div_lt_iff_lt_mul positive).mpr (by
    rw [Nat.div_mul_cancel aligned]
    exact i.isLt)
  have low := Nat.mod_lt i.val positive
  have next := Nat.add_le_add_left d.isLt (i.val/stride*shape.digits)
  have enough := Nat.mul_le_mul_right shape.digits block
  calc
    address stride shape.digits i d < stride*(i.val/stride*shape.digits+d.val+1) := by
      unfold address; rw [Nat.mul_succ]; omega
    _ ≤ stride*((i.val/stride+1)*shape.digits) := by
      apply Nat.mul_le_mul_left
      rw [Nat.succ_mul]
      omega
    _ ≤ stride*((shape.count/stride)*shape.digits) := Nat.mul_le_mul_left _ enough
    _ = shape.count*shape.digits := by rw [← Nat.mul_assoc,Nat.mul_div_cancel' aligned]
    _ ≤ _ := room

theorem registered_room (row : Nat × Nat) (level : Nat) (shape : Shape) (g : AkitaRecursiveSwitch.Shape)
    (profile : registered row level = some shape) (switch : AkitaRecursiveSwitch.Shape.forLevel row level = some g) :
    registeredStride level ∣ shape.count ∧ shape.count ≤ 2^g.tau0Vars ∧ shape.count*shape.digits ≤ 2^g.tau0Vars := by
  have member : row ∈ CompressedSchedule.rows := by
    by_contra h
    simp [registered,h] at profile
  have levels : level = 3 ∨ level = 4 ∨ level = 5 ∨ level = 6 := by
    unfold registered at profile
    split at profile <;> try contradiction
    split at profile <;> simp_all
  simp only [CompressedSchedule.rows,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases levels with rfl|rfl|rfl|rfl <;> rcases member with rfl|rfl|rfl|rfl|rfl|rfl <;>
    first | contradiction | (cases profile; cases switch; decide)

open Compression.Game AkitaTerminalPhysicalRange in
theorem registered_integer_or_loss (row : Nat × Nat) (level : Nat) (shape : Shape) (g : AkitaRecursiveSwitch.Shape)
    (profile : registered row level = some shape) (switch : AkitaRecursiveSwitch.Shape.forLevel row level = some g)
    (leaf : Leaf) (arity : leaf.point.length = g.tau0Vars) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (t : AkitaStageTwoRelation.Tables E)
    (rangeValid : ∀ i d, roots (shape.basis/2) (digitsAt shape (registeredStride level) t.witness i d) = 0)
    (other : List E → E → E → E × E) (strategy : Strategy Bool) :
    let reported := wordValue (leaf.remaining.take 16)
    let stride := registeredStride level
    (∃ z : Fin shape.count → Fin shape.digits → Int,
      (∀ i d, -((shape.basis/2 : Nat) : Int) ≤ z i d ∧ z i d < (shape.basis/2 : Nat) ∧
        digitsAt shape stride t.witness i d = (z i d : E)) ∧ shape.squaredNorm z = reported ∧ shape.squaredNorm z ≤ cap) ∨
    prob strategy (twoStage t shape stride leaf quartets reported other) (· = true) ≤
      (2 + 8*(leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 := by
  dsimp only
  obtain ⟨aligned,fits,room⟩ := registered_room row level shape g profile switch
  rw [← arity] at fits room
  let digits := digitsAt shape (registeredStride level) t.witness
  by_cases same : (wordValue (leaf.remaining.take 16) : E) = shape.fieldNorm digits
  · exact Or.inl (accepted_integer_norm row level shape profile leaf quartets cap out accepted digits rangeValid same)
  · apply Or.inr
    apply two_stage_loss _ _ _ _ _ _ _ _ fits (address_lt (by unfold registeredStride; split <;> decide) aligned room)
    rwa [show (physicalTables t shape (registeredStride level)).norm leaf.point.length = shape.fieldNorm digits from
      padded_norm shape digits _ _ fits]

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalStageTwo
