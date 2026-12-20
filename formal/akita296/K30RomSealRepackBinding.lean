import K30RomSealRepack

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.W24 (Solution Located)
open Setup (Instance)

noncomputable section

variable (s : V29W29.Supply)

private def extend {d m n b : ℕ} [NeZero d] (le : m ≤ n)
    (z : Solution s ⟨d,1,m,false,b⟩) : Solution s ⟨d,1,n,false,b⟩ := by
  refine ShortKernel.carry id (Fin.castLEEmb le) ?_ le_rfl z
  intro i j
  have e : i = 0 := Subsingleton.elim _ _
  subst i
  simp [Setup.view]

def originalIndex (i : Fin schedule.views.length) : Fin V29W29.schedule.views.length :=
  if i.val = 16 ∨ i.val = 23 then ⟨1,by decide⟩ else
  if i.val = 27 ∨ i.val = 30 then ⟨5,by decide⟩ else ⟨i.val,i.isLt⟩

private theorem unchanged (i : Fin schedule.views.length)
    (a : i.val ≠ 15) (b : i.val ≠ 16) (c : i.val ≠ 23) (d : i.val ≠ 27) (e : i.val ≠ 30) :
    schedule.views.get i = V29W29.schedule.views.get (originalIndex i) := by
  suffices h : (schedule.views.get i).key =
      (V29W29.schedule.views.get (originalIndex i)).key by
    have inj : Function.Injective Instance.key := by
      intro x y e
      cases x
      cases y
      simp [Instance.key] at e
      obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := e
      rfl
    exact inj h
  revert i
  decide

def original (z : Located s schedule.views) : Located s V29W29.schedule.views := by
  obtain ⟨i,x⟩ := z
  refine ⟨originalIndex i,?_⟩
  by_cases a : i.val = 15
  · have e : i = ⟨15,by decide⟩ := Fin.ext a
    subst i
    exact extend (d := 1024) (m := 448) (n := 768) (b := 24117156) s (by decide) x
  by_cases b : i.val = 16
  · have e : i = ⟨16,by decide⟩ := Fin.ext b
    subst i
    exact extend (d := 256) (m := 11264) (n := 22528) (b := 7) s (by decide) x
  by_cases c : i.val = 23
  · have e : i = ⟨23,by decide⟩ := Fin.ext c
    subst i
    exact extend (d := 256) (m := 11000) (n := 22528) (b := 7) s (by decide) x
  by_cases d : i.val = 27
  · have h : i = ⟨27,by decide⟩ := Fin.ext d
    subst i
    exact extend (d := 128) (m := 10032) (n := 22528) (b := 7) s (by decide) x
  by_cases e : i.val = 30
  · have h : i = ⟨30,by decide⟩ := Fin.ext e
    subst i
    exact extend (d := 128) (m := 1672) (n := 22528) (b := 7) s (by decide) x
  rw [← unchanged i a b c d e]
  exact x

def report (z : schedule.Break s) := (schedule.report s z).map (original s)

theorem report_iff (z : schedule.Break s) :
    (report s z).isSome ↔ schedule.Held s z := by
  rw [report, Option.isSome_map, Schedule.report_iff]

def keys (g : Fin 2) := Key.ofSetup s (batch.shape g)

def registry := commit (keys s 0) (V29W29.flat s)

theorem registered : Batch.Registered (keys s 0) (registry s).1 (V29W29.flat s)
    (registry s).2 := by
  have h := Batch.registered_commit honest (keys s 0) (V29W29.flat s)
  rw [pad] at h
  exact h

def discrepancy (w : batch.Weak) : schedule.Break s :=
  .inr (.inl (Batch.pinBreak (B := batch) (keys s) (Batch.OpenKey.ofSetup s batch)
    (batchBound batch 23) 0 (registry s).2 w))

theorem pinned {F : Type} [CommRing F] [Module Zq F]
    (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq F)
    (w : batch.Weak) (claim : batch.Claim F)
    (opens : (Batch.method (B := batch) β (keys s) (Batch.OpenKey.ofSetup s batch)
      (fun _ => 23)).Opens w claim)
    (safe : report s (discrepancy s w) = none) :
    Batch.Pinned (B := batch) 0 (registry s).1 (V29W29.flat s) w claim := by
  by_contra different
  have h := Batch.pin_fixed (B := batch) (β := β) (key := keys s)
    (openKey := Batch.OpenKey.ofSetup s batch) (mass := fun _ => 23) (g := 0)
    (registered s).opens (registered s).short (by decide) w claim opens different
  have hit := (report_iff s (discrepancy s w)).mpr h
  rw [safe] at hit
  contradiction

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.originalIndex
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.original
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.report
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.report_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.keys
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.registry
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.discrepancy
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.pinned
