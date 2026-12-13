import Extraction
import W24ReportView

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Setup (Instance)

noncomputable section

abbrev SetupVector := Fin (2 ^ 20) → Zq

variable {n : ℕ} (B : Batch (Fin n))

def groupBound (g : Fin n) := 2 * (2 * 31) * (B.fold g).sourceBound (B.shape g)

def groupViews (g : Fin n) := (B.shape g).instances false (groupBound B g)

def rootViews := groupViews root 0 ++ root.openInstances

def offloadViews := (groupViews offload 0 ++ groupViews offload 1) ++ offload.openInstances

-- SuperNeo #296 (68b0b0d), Akita.Key20.levelViews.
def levelViews (level : Key20.Level) (euclidean : Bool) (bound : ℕ) : List Instance :=
  level.shape.instances euclidean bound ++ level.opening.instances

def coefficientBound (L : Key20.Level) (weight : ℕ) :=
  2 * (2 * weight) * L.fold.sourceBound L.shape

def squaredBound (norm : Key20.Squared) := 64 * norm.operator ^ 2 * norm.limit

/-- Akita Table 3 and (176), (182). Repeated views keep distinct indices, so each
embedding is charged separately. -/
def views : List Instance :=
  rootViews ++ (offloadViews ++
    (levelViews packing false (coefficientBound packing 51) ++
    (levelViews trace₃ true (squaredBound norm₃) ++
    (levelViews trace₄ false (coefficientBound trace₄ 31) ++
    (levelViews trace₅ true (squaredBound norm₅) ++
    [terminal.innerInstance true (squaredBound normTerminal)])))))

theorem occurrences : views.length = 39 := by decide

theorem views_fit : (∀ I ∈ views, I.size ≤ 2 ^ 20) ∧ ∃ I ∈ views, I.size = 2 ^ 20 := by
  decide

abbrev Index := Fin views.length

theorem fits (i : Index) : (views.get i).size ≤ 2 ^ 20 :=
  views_fit.1 _ (List.get_mem _ _)

variable (S : SetupVector)

abbrev BatchBreak :=
  B.LevelBreak (fun g => Key.ofSetup S (B.shape g)) (Batch.OpenKey.ofSetup S B) (groupBound B)

abbrev LevelFailure (L : Key20.Level) (sq : Bool) (bound : ℕ) :=
  cond sq (ShortKernelSq (Key.ofSetup S L.shape).inner bound)
    (ShortKernel (Key.ofSetup S L.shape).inner bound) ⊕
    OuterBreak (Key.ofSetup S L.shape) ⊕ OpenBreak (OpeningKey.ofSetup S L.opening)

abbrev Break :=
  BatchBreak root S ⊕ BatchBreak offload S ⊕
  Option (LevelFailure S packing false (coefficientBound packing 51)) ⊕
  Option (LevelFailure S trace₃ true (squaredBound norm₃)) ⊕
  Option (LevelFailure S trace₄ false (coefficientBound trace₄ 31)) ⊕
  Option (LevelFailure S trace₅ true (squaredBound norm₅)) ⊕
  Option (ShortKernelSq (Key.ofSetup S terminal).inner (squaredBound normTerminal))

def Held : Break S → Prop :=
  Sum.elim (fun z => z.isSome = true) (Sum.elim (fun z => z.isSome = true)
    (Sum.elim (fun z => z.isSome = true) (Sum.elim (fun z => z.isSome = true)
    (Sum.elim (fun z => z.isSome = true) (Sum.elim (fun z => z.isSome = true)
      (fun z => z.isSome = true))))))

private def batch {groups : List Instance}
    (place : ∀ g, Located S (groupViews B g) → Located S groups)
    (z : BatchBreak B S) : Option (Located S (groups ++ B.openInstances)) :=
  z.map fun
    | .inl ⟨g, v⟩ => before (place g (inner S _ false _ v))
    | .inr (.inl ⟨g, v⟩) => before (place g (outer S _ false _ v))
    | .inr (.inr v) => after (batchOpening S B v)

private def placeRoot (g : Fin 1) : Located S (groupViews root g) → Located S (groupViews root 0) :=
  Fin.cases id (fun i => Fin.elim0 i) g

private def placeOffload (g : Fin 2) : Located S (groupViews offload g) →
    Located S (groupViews offload 0 ++ groupViews offload 1) :=
  Fin.cases before (Fin.cases after (fun i => Fin.elim0 i)) g

private def level (L : Key20.Level) (sq : Bool) (bound : ℕ)
    (z : Option (LevelFailure S L sq bound)) : Option (Located S (levelViews L sq bound)) :=
  z.map fun
    | .inl v => before (inner S L.shape sq bound v)
    | .inr (.inl v) => before (outer S L.shape sq bound v)
    | .inr (.inr v) => after (opening S L.opening v)

private def last (z : Option (ShortKernelSq (Key.ofSetup S terminal).inner (squaredBound normTerminal))) :
    Option (Located S [terminal.innerInstance true (squaredBound normTerminal)]) :=
  z.map fun v => first (reorder S terminal.innerDegree terminal.innerRank
    terminal.innerSetupCode true (squaredBound normTerminal) v)

private def combine {A B : Type} {left right : List Instance}
    (f : A → Option (Located S left)) (g : B → Option (Located S right)) :
    A ⊕ B → Option (Located S (left ++ right)) :=
  Sum.elim (fun a => (f a).map before) (fun b => (g b).map after)

/-- Return the actual kernel from the selected summand of the W24 checkpoint.
An empty summand produces no report. -/
def report : Break S → Option (Located S views) :=
  combine S (batch root S (placeRoot S))
    (combine S (batch offload S (placeOffload S))
    (combine S (level S packing false (coefficientBound packing 51))
    (combine S (level S trace₃ true (squaredBound norm₃))
    (combine S (level S trace₄ false (coefficientBound trace₄ 31))
    (combine S (level S trace₅ true (squaredBound norm₅)) (last S))))))

theorem report_iff (z : Break S) : (report S z).isSome ↔ Held S z := by
  rcases z with z | z | z | z | z | z | z <;>
    cases z <;> rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.occurrences
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.views_fit
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.report
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.report_iff

end
end ProtogaLattice.Akita.Fresh24.W24
