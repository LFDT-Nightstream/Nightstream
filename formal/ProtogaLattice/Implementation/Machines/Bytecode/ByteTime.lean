import ProtogaLattice.Implementation.Machines.Bytecode.ByteWindow

/-!
# Input-dependent running times for finite byte programs in the v1 cost model
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.ByteTime

open Turing Protocols.IVC BytePipeline

def Timed {α : Type} (c : ℕ) (t : α → ℕ) (input output : α → List UInt8) : Prop :=
  ∃ r : Routine, controlSize r.machine ≤ c ∧ ∀ x, Nonempty (TM2OutputsInTime r.machine (input x) (some (output x)) (t x))

theorem constant {α : Type} {c t : ℕ} {src dst : α → List UInt8} (h : Feasible c t src dst) : Timed c (fun _ => t) src dst := h

theorem Timed.thenRun {α : Type} {c d : ℕ} {t u : α → ℕ} {src mid dst : α → List UInt8}
    (before : Timed c t src mid) (after : Timed d u mid dst) : Timed (c+d+6) (fun x => t x+u x+2) src dst := by
  obtain ⟨a,hc,ha⟩ := before
  obtain ⟨b,hd,hb⟩ := after
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  let := b.kDec
  let := b.kFin
  let := b.lFin
  let := b.vFin
  refine ⟨⟨BytePipeline.thenRun a.program b.program⟩,(thenRun_control a.program b.program).trans (Nat.add_le_add_right (Nat.add_le_add hc hd) 6),fun x => ?_⟩
  exact thenRun_time a.program b.program _ _ _ _ _ (ha x) (hb x)

theorem Timed.enlarge {α : Type} {c : ℕ} {t u : α → ℕ} {src dst : α → List UInt8}
    (h : Timed c t src dst) (larger : ∀ x, t x ≤ u x) : Timed c u src dst := by
  obtain ⟨r,hc,hr⟩ := h
  refine ⟨r,hc,fun x => ?_⟩
  obtain ⟨z⟩ := hr x
  exact ⟨{z with steps_le_m := z.steps_le_m.trans (larger x)}⟩

theorem Timed.realizes {α : Type} {c : ℕ} {t : α → ℕ} {src dst : α → List UInt8}
    (h : Timed c t src dst) : computesWithin c src dst t := by
  obtain ⟨r,bound,run⟩ := h
  refine ⟨⟨r.machine,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),bound,fun x => ?_⟩
  change Nonempty (TM2OutputsInTime r.machine ((src x).map id) (some ((dst x).map id)) (t x))
  erw [List.map_id,List.map_id]; exact run x

end ProtogaLattice.Exec.IVC.LaneCost.ByteTime
