import W24Chain
import W24LaneHashState

/-! DR-008 and DR-029. None of these four tests takes acceptance, a row
certificate or the truth of a Starstream statement as input. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Starstream
open Fin.CommRing

variable {Id : Type} (registry : Id → Statement)

def LaneWin (p : Packet registry) : Prop :=
  ∃ c : Fin 3, LaneHash.LaneWin (registry p.1) c (p.2 c)

def StateWin (p : Packet registry) : Prop :=
  ∃ c : Fin 3, LaneHash.StateWin (registry p.1) c (p.2 c)

def EtaWin (p : Packet registry) : Prop :=
  ∃ c : Fin 3, Application.RoundHit (memory (registry p.1) c) (p.2 c)

theorem primitive_cases (p : Packet registry) (hit : HasHit registry p) :
    LaneWin registry p ∨ StateWin registry p ∨ ChainWin registry p ∨ EtaWin registry p := by
  obtain ⟨w, cleared, same, c, failed⟩ := hit
  rcases failed with lane | state | chain | round
  · refine .inl ⟨c, ?_⟩
    rw [same] at lane ⊢
    exact LaneHash.laneOfReports _ c cleared lane
  · exact .inr (.inl ⟨c, LaneHash.stateHit _ c _ state⟩)
  · exact .inr (.inr (.inl (chain_win registry p c chain)))
  · exact .inr (.inr (.inr ⟨c, round⟩))

theorem primitive_reports (out : Option (Option (Packet registry)))
    (hit : ∃ p, out = some (some p) ∧ HasHit registry p) :
    (∃ p, out = some (some p) ∧ LaneWin registry p) ∨
    (∃ p, out = some (some p) ∧ StateWin registry p) ∨
    (∃ p, out = some (some p) ∧ ChainWin registry p) ∨
    (∃ p, out = some (some p) ∧ EtaWin registry p) := by
  obtain ⟨p, hp, bad⟩ := hit
  rcases primitive_cases registry p bad with lane | state | chain | eta
  · exact .inl ⟨p, hp, lane⟩
  · exact .inr (.inl ⟨p, hp, state⟩)
  · exact .inr (.inr (.inl ⟨p, hp, chain⟩))
  · exact .inr (.inr (.inr ⟨p, hp, eta⟩))

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.primitive_cases
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.primitive_reports

end ProtogaLattice.Akita.Fresh24.Starstream
