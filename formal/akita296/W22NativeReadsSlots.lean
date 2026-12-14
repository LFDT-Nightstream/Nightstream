import W22NativeReadsAll

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

def slotAt (k : ℕ) : Option (Fin 6 × ℕ) :=
  if k ≤ 71 then none
  else if k ≤ 123 then some (0, k - 72)
  else if k ≤ 171 then some (1, k - 124)
  else if k ≤ 237 then some (2, k - 172)
  else if k ≤ 318 then some (3, k - 238)
  else if k ≤ 412 then some (4, k - 319)
  else if k ≤ 506 then some (5, k - 413)
  else none

theorem slotAt_none (k : ℕ) : slotAt k = none ↔ k ≤ 71 ∨ 506 < k := by
  unfold slotAt
  split_ifs <;> simp only [true_iff, false_iff] <;> omega

theorem startBounds : ∀ l : Fin 6, 71 ≤ start l.castSucc ∧ start l.castSucc < start l.succ ∧
    start l.succ ≤ 506 := by decide

theorem slotAt_level (l : Fin 6) {j : ℕ} (bound : j ≤ start l.succ - (start l.castSucc + 1)) :
    slotAt (start l.castSucc + 1 + j) = some (l, j) := by
  fin_cases l <;> simp [start, slotAt] at bound ⊢ <;> split_ifs <;> first | omega | exact ⟨by omega, rfl⟩

theorem slotAt_bounds {k : ℕ} {l : Fin 6} {j : ℕ} (hit : slotAt k = some (l, j)) :
    k = start l.castSucc + 1 + j ∧ j ≤ start l.succ - (start l.castSucc + 1) := by
  unfold slotAt at hit
  split_ifs at hit <;> cases hit <;> simp [start] <;> omega

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

def globalCells (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (early : List Move)
    (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :
    Fin 4 → Cell E 33 3029804899 :=
  if k ≤ 71 then Extract.cellsOf early k
  else match slotAt k with
    | some (l, j) => stageCells pub proof messages E l j
    | none => Extract.cellsOf [] 0

theorem globalCells_early (early : List Move) {k : ℕ} (bound : k ≤ 71) :
    globalCells E early pub proof messages k = Extract.cellsOf early k := by
  rw [globalCells, ite_eq_left bound]

theorem globalCells_terminal (early : List Move) :
    globalCells E early pub proof messages 507 = Extract.cellsOf [] 0 := rfl

variable [Fintype E] [DecidableEq E] {full : Array Fq} {z : Array ℤ}
  (cp : Checkpoints E pub proof messages full z)

include cp

theorem globalCells_stage (early : List Move) (l : Fin 6) (j : ℕ)
    (bound : j ≤ countDraws (stageMoves pub proof messages E l)) :
    globalCells E early pub proof messages (start l.castSucc + 1 + j) =
      Extract.cellsOf (stageMoves pub proof messages E l) j := by
  rw [stageDraws cp] at bound
  have lo := (startBounds l).1
  rw [globalCells, ite_eq_right (by omega), slotAt_level l bound]
  rfl

theorem globalCells_message (early : List Move) {k j slot : ℕ} {l : Fin 6}
    (atSlot : slotAt k = some (l, j)) {M : Type} [Nonempty M] {x : M}
    (hit : (segments (stageMoves pub proof messages E l) j)[slot]? = some (.recv x)) :
    ∃ h : slot < 4, (globalCells E early pub proof messages k ⟨slot, h⟩).message M = x := by
  obtain ⟨rfl, bound⟩ := slotAt_bounds atSlot
  rw [← stageDraws cp] at bound
  rw [globalCells_stage cp early l j bound]
  exact stageCells_message cp.layout cp.scripted cp.replayed l j slot hit

theorem work_split {k : ℕ} (lo : 71 ≤ k) (hi : k < 507) :
    (∃ l : Fin 7, k = start l) ∨
    ∃ (l : Fin 6) (j : ℕ), slotAt k = some (l, j) ∧
      j < countDraws (stageMoves pub proof messages E l) := by
  cases found : slotAt k with
  | none =>
    have := (slotAt_none k).mp found
    exact .inl ⟨0, show k = 71 by omega⟩
  | some p =>
    obtain ⟨l, j⟩ := p
    obtain ⟨eq, bound⟩ := slotAt_bounds found
    rcases bound.lt_or_eq with lt | last
    · exact .inr ⟨l, j, rfl, by rw [stageDraws cp]; exact lt⟩
    · have := (startBounds l).2.1
      exact .inl ⟨l.succ, by omega⟩

#audit_axioms ProtogaLattice.Akita.W22.Native.slotAt_none
#audit_axioms ProtogaLattice.Akita.W22.Native.startBounds
#audit_axioms ProtogaLattice.Akita.W22.Native.slotAt_level
#audit_axioms ProtogaLattice.Akita.W22.Native.slotAt_bounds
#audit_axioms ProtogaLattice.Akita.W22.Native.globalCells_early
#audit_axioms ProtogaLattice.Akita.W22.Native.globalCells_terminal
#audit_axioms ProtogaLattice.Akita.W22.Native.globalCells_stage
#audit_axioms ProtogaLattice.Akita.W22.Native.globalCells_message
#audit_axioms ProtogaLattice.Akita.W22.Native.work_split

end
end ProtogaLattice.Akita.W22.Native
