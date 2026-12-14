import W22Shapes
import W24Report

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.W22
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Setup (Instance)
open Fresh24.W24 (Located before after first inner outer opening batchOpening reorder
  levelViews coefficientBound squaredBound)

noncomputable section

variable {n : ℕ} (B : Batch (Fin n))

def groupBound (g : Fin n) := 2 * (2 * 51) * (B.fold g).sourceBound (B.shape g)

def groupViews (g : Fin n) := (B.shape g).instances false (groupBound B g)

def rootViews := groupViews root 0 ++ root.openInstances

/-- Akita Table 3 and (176), (182). Repeated views keep distinct indices, so each
embedding is charged separately. -/
def views : List Instance :=
  rootViews ++ (levelViews level₁ false (coefficientBound level₁ 31) ++
    (levelViews level₂ false (coefficientBound level₂ 51) ++
    (levelViews trace₃ true (squaredBound norm₃) ++
    (levelViews trace₄ true (squaredBound norm₄) ++
    (levelViews trace₅ true (squaredBound norm₅) ++
    [terminal.innerInstance true (squaredBound normTerminal)])))))

theorem occurrences : views.length = 35 := by decide

theorem views_fit : (∀ I ∈ views, I.size ≤ 2 ^ 24) := by
  decide

abbrev Index := Fin views.length

theorem fits (i : Index) : (views.get i).size ≤ 2 ^ 24 :=
  views_fit _ (List.get_mem _ _)

variable (S : Supply)

abbrev BatchBreak :=
  B.LevelBreak (fun g => Key.ofSetup S (B.shape g)) (Batch.OpenKey.ofSetup S B) (groupBound B)

abbrev LevelFailure (L : Key20.Level) (sq : Bool) (bound : ℕ) :=
  cond sq (ShortKernelSq (Key.ofSetup S L.shape).inner bound)
    (ShortKernel (Key.ofSetup S L.shape).inner bound) ⊕
    OuterBreak (Key.ofSetup S L.shape) ⊕ OpenBreak (OpeningKey.ofSetup S L.opening)

abbrev Break :=
  BatchBreak root S ⊕ Option (LevelFailure S level₁ false (coefficientBound level₁ 31)) ⊕
  Option (LevelFailure S level₂ false (coefficientBound level₂ 51)) ⊕
  Option (LevelFailure S trace₃ true (squaredBound norm₃)) ⊕
  Option (LevelFailure S trace₄ true (squaredBound norm₄)) ⊕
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

def report : Break S → Option (Located S views) :=
  combine S (batch root S (placeRoot S))
    (combine S (level S level₁ false (coefficientBound level₁ 31))
    (combine S (level S level₂ false (coefficientBound level₂ 51))
    (combine S (level S trace₃ true (squaredBound norm₃))
    (combine S (level S trace₄ true (squaredBound norm₄))
    (combine S (level S trace₅ true (squaredBound norm₅)) (last S))))))

theorem report_iff (z : Break S) : (report S z).isSome ↔ Held S z := by
  rcases z with z | z | z | z | z | z | z <;>
    cases z <;> rfl

#audit_axioms ProtogaLattice.Akita.W22.occurrences
#audit_axioms ProtogaLattice.Akita.W22.views_fit
#audit_axioms ProtogaLattice.Akita.W22.report
#audit_axioms ProtogaLattice.Akita.W22.report_iff

end
end ProtogaLattice.Akita.W22
