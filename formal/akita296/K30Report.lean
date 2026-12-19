import W24Report

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Setup (Instance)
open Fresh24.W24 (Located before after first inner outer opening batchOpening reorder
  levelViews squaredBound coefficientBound)

noncomputable section

structure Level where
  data : Key20.Level
  squared : Bool
  bound : ℕ

def Level.coefficient (l : Key20.Level) (weight : ℕ) : Level :=
  ⟨l, false, coefficientBound l weight⟩

def Level.euclidean (l : Key20.Level) (norm : Key20.Squared) : Level :=
  ⟨l, true, squaredBound norm⟩

structure Schedule where
  root : Batch (Fin 3)
  offload : Batch (Fin 2)
  levels : List Level
  terminal : Shape
  norm : Key20.Squared

def batchBound {n : ℕ} (B : Batch (Fin n)) (mass : ℕ) (g : Fin n) :=
  2 * (2 * mass) * (B.fold g).sourceBound (B.shape g)

def groupViews {n : ℕ} (B : Batch (Fin n)) (mass : ℕ) (g : Fin n) :=
  (B.shape g).instances false (batchBound B mass g)

def rootViews (B : Batch (Fin 3)) :=
  (groupViews B 31 0 ++ (groupViews B 31 1 ++ groupViews B 31 2)) ++ B.openInstances

def offloadViews (B : Batch (Fin 2)) :=
  let mass := (B.fold 0).challengeMass
  (groupViews B mass 0 ++ groupViews B mass 1) ++ B.openInstances

variable {N : ℕ} (s : Fin N → Zq)

/-- Akita Definition 10.15. A successful binding output names an instance
and a nonzero short kernel for that occurrence on the same public vector. -/
structure Report (views : List Instance) where
  Break : Type
  held : Break → Prop
  read : Break → Option (Located s views)
  checked : ∀ z, (read z).isSome ↔ held z

namespace Report

variable {left right : List Instance}

def single {B : Type} (locate : B → Located s left) : Report s left :=
  ⟨Option B, fun z => z.isSome = true, Option.map locate, fun z => by rw [Option.isSome_map]⟩

def append (a : Report s left) (b : Report s right) : Report s (left ++ right) where
  Break := a.Break ⊕ b.Break
  held := Sum.elim a.held b.held
  read := Sum.elim (fun z => (a.read z).map before) (fun z => (b.read z).map after)
  checked z := by
    cases z with
    | inl x => simpa only [Sum.elim_inl, Option.isSome_map] using a.checked x
    | inr y => simpa only [Sum.elim_inr, Option.isSome_map] using b.checked y

def batch {n : ℕ} (B : Batch (Fin n)) (mass : ℕ) {groups : List Instance}
    (place : ∀ g, Located s (groupViews B mass g) → Located s groups) :
    Report s (groups ++ B.openInstances) :=
  single s (B := (Σ g, ShortKernel (Key.ofSetup s (B.shape g)).inner (batchBound B mass g)) ⊕
      (Σ g, OuterBreak (Key.ofSetup s (B.shape g))) ⊕ B.OpenBreak (Batch.OpenKey.ofSetup s B))
    fun
    | .inl ⟨g, v⟩ => before (place g (inner s _ false _ v))
    | .inr (.inl ⟨g, v⟩) => before (place g (outer s _ false _ v))
    | .inr (.inr v) => after (batchOpening s B v)

def root (B : Batch (Fin 3)) :
    Report s (rootViews B) :=
  batch s B 31 (Fin.cases before (Fin.cases (after ∘ before)
    (Fin.cases (after ∘ after) (fun i => Fin.elim0 i))))

def offload (B : Batch (Fin 2)) :
    Report s (offloadViews B) :=
  batch s B (B.fold 0).challengeMass (Fin.cases before (Fin.cases after (fun i => Fin.elim0 i)))

def level (l : Level) : Report s (levelViews l.data l.squared l.bound) :=
  let key := Key.ofSetup s l.data.shape
  single s (B := cond l.squared (ShortKernelSq key.inner l.bound)
      (ShortKernel key.inner l.bound) ⊕ OuterBreak key ⊕
      OpenBreak (OpeningKey.ofSetup s l.data.opening))
    fun
    | .inl v => before (inner s l.data.shape l.squared l.bound v)
    | .inr (.inl v) => before (outer s l.data.shape l.squared l.bound v)
    | .inr (.inr v) => after (opening s l.data.opening v)

def last (t : Shape) (n : Key20.Squared) : Report s [t.innerInstance true (squaredBound n)] :=
  single s (B := ShortKernelSq (Key.ofSetup s t).inner (squaredBound n)) fun v =>
    first (reorder s t.innerDegree t.innerRank t.innerSetupCode true (squaredBound n) v)

def tailViews (t : Shape) (n : Key20.Squared) : List Level → List Instance
  | [] => [t.innerInstance true (squaredBound n)]
  | l :: ls => levelViews l.data l.squared l.bound ++ tailViews t n ls

def tail (t : Shape) (n : Key20.Squared) : (ls : List Level) → Report s (tailViews t n ls)
  | [] => last s t n
  | l :: ls => append s (level s l) (tail t n ls)

end Report

namespace Schedule

variable (a : Schedule)

def views : List Instance :=
  rootViews a.root ++ (offloadViews a.offload ++ Report.tailViews a.terminal a.norm a.levels)

def binding : Report s a.views :=
  Report.append s (Report.root s a.root) (Report.append s (Report.offload s a.offload)
    (Report.tail s a.terminal a.norm a.levels))

abbrev Break := (a.binding s).Break
def Held : a.Break s → Prop := (a.binding s).held
def report : a.Break s → Option (Located s a.views) := (a.binding s).read

theorem report_iff (z : a.Break s) : (a.report s z).isSome ↔ a.Held s z :=
  (a.binding s).checked z

end Schedule
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Report.single
#audit_axioms ProtogaLattice.Akita.K30.Report.append
#audit_axioms ProtogaLattice.Akita.K30.Report.root
#audit_axioms ProtogaLattice.Akita.K30.Report.offload
#audit_axioms ProtogaLattice.Akita.K30.Report.level
#audit_axioms ProtogaLattice.Akita.K30.Report.last
#audit_axioms ProtogaLattice.Akita.K30.Schedule.report
#audit_axioms ProtogaLattice.Akita.K30.Schedule.report_iff
