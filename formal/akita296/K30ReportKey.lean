import K30Opening
import K30Report
import NightstreamFPrime.Spec.Compression.Akita.Shapes

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.K30.Schedule

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Fresh24.W24 (groupBound)

noncomputable section

variable {N : ℕ} (a : Schedule) (s : Fin N → Zq) (T : Table)

def keys (g : Fin 3) := Key.ofSetup s (a.root.shape g)

def registeredKey := (commit (a.keys s 0) T).1

def keyBreak (opening : Option a.root.Weak) : a.Break s :=
  Sum.inl (opening.bind fun w =>
    Batch.pinBreak (B := a.root) (a.keys s) (Batch.OpenKey.ofSetup s a.root) (groupBound a.root)
      0 (commit (a.keys s 0) T).2 w)

theorem key_pad (shape : a.root.shape 0 = Shape.key30)
    (fits : ∀ i ≥ 2 ^ 30, T i = 0) :
    (a.root.shape 0).pad T = T := by
  rw [shape]
  funext i
  change (if i / (1024 * 2048) < 512 then T i else 0) = T i
  split
  · rfl
  · exact (fits i (by omega)).symm

variable {payload : (g : Fin 3) → (a.root.shape g).Payload} {opening : Option a.root.Weak}

/-- Akita Corollary 10.25. The key and the offloaded setup are separate
commitments. A disagreement with the registered key produces a root kernel. -/
theorem key_eq (shape : a.root.shape 0 = Shape.key30) (fold : a.root.fold 0 = Descriptor.key30)
    (fits : ∀ i ≥ 2 ^ 30, T i = 0)
    (pin : payload 0 = a.registeredKey s T)
    (h : Decommits (B := a.root) (a.keys s) (fun _ => 31) (· ≠ 2) payload opening)
    (safe : ¬ a.Held s (a.keyBreak s T opening)) : Batch.tablesOf opening 0 = T := by
  obtain ⟨w, rfl, opened⟩ := h
  have cert := opened 0 (by decide)
  rw [pin] at cert
  have honest : (a.root.shape 0).Honest := shape.symm ▸ Shape.key30_honest
  have registered := Batch.registered_commit honest (a.keys s 0) T
  rw [a.key_pad T shape fits] at registered
  have covers : (a.root.fold 0).sourceBound (a.root.shape 0) +
      62 * ((a.root.shape 0).sourceBase / 2) ≤ groupBound a.root 0 := by
    unfold Fresh24.W24.groupBound
    rw [shape, fold]
    exact Descriptor.key30_covers
  by_contra different
  apply safe
  change (Batch.pinBreak (B := a.root) (a.keys s) (Batch.OpenKey.ofSetup s a.root)
    (groupBound a.root) 0 (commit (a.keys s 0) T).2 w).isSome
  rw [Batch.pinBreak, Batch.groupBreak, Option.isSome_map]
  exact collision_isSome cert registered.opens registered.short covers different

end
end ProtogaLattice.Akita.K30.Schedule

#audit_axioms ProtogaLattice.Akita.K30.Schedule.key_pad
#audit_axioms ProtogaLattice.Akita.K30.Schedule.key_eq
