import W24FieldReadoutGames

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot)

def atStage (E : Type) (k : ℕ) : Type :=
  if FieldCoupling.width k = 1 then E else Fin (FieldCoupling.width k) → E

def schedule (E : Type) (a b : ℕ) := (List.range' (a+1) (b - (a+1))).map (atStage E)

def Scheduled (E : Type) [Fintype E] {Block : Type} {Ring : Block → Type}
    {Stmt Brk Wit Weak Wire Result : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
    (a b : ℕ) :=
  ∀ wire c table, Success (T.check wire c table) (schedule E a b)

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (Fresh24.root.shape g).Payload)

theorem tier₀_schedule : Scheduled E (tier₀ s read d payload) 75 149 := by
  intro wire c t
  have h : schedule E 75 149 = shape E 24 4 70 := by rfl
  rw [h]
  exact root ..

theorem tier₁_schedule : Scheduled E (tier₁ s read d) 150 223 := by
  intro wire c t
  have h : schedule E 150 223 = shape E 22 5 69 := by rfl
  rw [h]
  exact fold ..

theorem tier₂_schedule : Scheduled E (tier₂ s read d) 223 310 := by
  intro wire c t
  have h : schedule E 223 310 = shape E 20 4 83 := by rfl
  rw [h]
  exact joined (fold ..) _ _

theorem tier₃_schedule : Scheduled E (tier₃ s read d) 310 395 := by
  intro wire c t
  have h : schedule E 310 395 = shape E 19 4 81 := by rfl
  rw [h]
  exact joined (foldSq ..) _ _

theorem tier₄_schedule : Scheduled E (tier₄ s read d) 395 473 := by
  intro wire c t
  have h : schedule E 395 473 = shape E 18 3 74 := by rfl
  rw [h]
  exact joined (fold ..) _ _

theorem tier₅_schedule : Scheduled E (tier₅ s read d) 473 567 := by
  intro wire c t
  have h : schedule E 473 567 = shape E 17 4 90 := by rfl
  rw [h]
  exact joined (foldSq ..) _ _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₀_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₁_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₂_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₃_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₄_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tier₅_schedule

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
