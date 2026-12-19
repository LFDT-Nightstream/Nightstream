import K30RomAjtaiBounds

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
open Fresh24 K30Challenges

noncomputable section

local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩

attribute [local irreducible] tauBad

abbrev Main := Targets × Values
abbrev Middle := Main × (Fin 4 → Fresh.F)

variable (A : Fresh.Key)

def lead (x : Main) (W : Table) : Compression.Game (Option Middle) :=
  .draw (Fin 4 → Fresh.F) (tauBad (layout A) W) fun t => .pure (some (x,t))

def stable (W : Table) (m : Middle) : Prop :=
  m.2 ∉ tauBad (layout A) W → Valid A m.1.1 m.1.2 W

variable {Wire : Type} (header : Wire → Main)

def layer : Layer E Wire Middle where
  lead w := lead A (header w)
  post m W V := Split.post (verifier A) (statement A m.1.1 m.1.2) W V m.2
  key := Split.registered (layout A)
  good w W := Valid A (header w).1 (header w).2 W
  stable := stable A
  before := 1
  after := 56

private theorem avoids_of_forall {α : Type} {P : α → Prop} (g : Compression.Game α)
    (h : ∀ x, P x) : g.Avoids P := by
  induction g with
  | pure => exact h _
  | recv _ _ ih => exact fun x => ih x
  | draw _ _ _ ih => exact fun x _ => ih x

theorem avoids (m : Middle) (W V : Table) :
    (Split.post (verifier A) (statement A m.1.1 m.1.2) W V m.2).Avoids fun out =>
      ∀ r, out = some r → Split.Opens ![Split.registered (layout A), W, V] r → stable A W m := by
  have main : (afterTables (verifier A) (statement A m.1.1 m.1.2) W).Avoids fun res =>
      ∀ a, res = some a → Relation (layout A) a.1 a.2 :=
    Compression.Verifier.game_avoids (verifier A) (wellFormed A) (countsNonzero A)
      (matrixSpec A) le_rfl (by change 17 ≤ 2^5; decide) (fun _ => le_rfl) _ W
  by_cases bad : m.2 ∈ tauBad (layout A) W
  · apply avoids_of_forall
    intro _ _ _ _
    exact fun safe => False.elim (safe bad)
  exact (Split.avoids _ _ _ _ _ main bad).mono fun _ sound r ended opened _ => sound r ended opened

theorem sound : (layer A header).Sound K30Challenges.Reply where
  lead_sound _ _ := by
    intro t safe m eq ok
    cases eq
    exact ok safe
  post_sound := avoids A
  lead_uniform _ _ _ := .draw fun _ => .done rfl
  post_uniform _ _ _ _ _ := Split.align ..
  lead_staged w W := by
    have h := ((Compression.Verifier.game_densityLe (verifier A) (wellFormed A)).mono
      (error_le A) (statement A (header w).1 (header w).2) W).1
    exact Early.staged (n := 1) (g := lead A (header w) W)
      ⟨by decide, exists_fair_base (layout A) rfl, fun _ => trivial⟩ ⟨h, fun _ => trivial⟩
  post_staged m W V := by
    exact Early.staged
      (Split.fits (verifier A) (statement A m.1.1 m.1.2) W V m.2
        (exists_fair_challenges _ rfl (by change 4 ≤ 32; decide) (by change 27 ≤ 30; decide)) ⟨_, fair_scalar⟩
        ⟨_, fair_fields (by change 2 ≤ 2048; decide)⟩)
      (Split.density _ _ _ _ _ (((Compression.Verifier.game_densityLe _ (wellFormed A)).mono
        (error_le A) _ _)))
  first := Nat.zero_lt_one
  second := by change 0 < 56; decide

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Main
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Middle
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.lead
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.stable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.layer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.avoids
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.sound
