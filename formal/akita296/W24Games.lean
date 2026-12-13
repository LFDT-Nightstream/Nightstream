import W24Chain
import W24Round
import W24LaneHashState

/-! DR-008 and DR-029. None of these four tests takes acceptance, a row
certificate or the truth of a Starstream statement as input. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Starstream

variable {Id : Type} (registry : Id → Statement)

def LaneWin (p : Packet registry) : Prop :=
  ∃ c : Fin 3, LaneHash.LaneWin (registry p.1) c (p.2 c)

def StateWin (p : Packet registry) : Prop :=
  ∃ c : Fin 3, LaneHash.StateWin (registry p.1) c (p.2 c)

theorem primitive_cases (p : Packet registry) (hit : HasHit registry p) :
    LaneWin registry p ∨ StateWin registry p ∨ ChainWin registry p ∨ Round.RoundWin registry p := by
  obtain ⟨w, cleared, same, c, failed⟩ := hit
  rcases failed with lane | state | chain | round
  · refine .inl ⟨c, ?_⟩
    rw [same] at lane ⊢
    exact LaneHash.laneOfReports _ c cleared lane
  · exact .inr (.inl ⟨c, LaneHash.stateHit _ c _ state⟩)
  · exact .inr (.inr (.inl (chain_win registry p c chain)))
  · exact .inr (.inr (.inr ⟨c, round⟩))

structure Tests {A : Type} [Registration A] [Execution A] (family : Id → A) where
  lane : Packet family → Prop
  state : Packet family → Prop
  chain : Packet family → Prop
  eta : Packet family → Prop
  cover : ∀ p, HasHit family p → lane p ∨ state p ∨ chain p ∨ eta p

def fullTests : Tests registry where
  lane := LaneWin registry
  state := StateWin registry
  chain := ChainWin registry
  eta := Round.RoundWin registry
  cover := primitive_cases registry

theorem Tests.reports {A : Type} [Registration A] [Execution A] {registry : Id → A}
    (t : Tests registry) (out : Option (Option (Packet registry)))
    (hit : ∃ p, out = some (some p) ∧ HasHit registry p) :
    (∃ p, out = some (some p) ∧ t.lane p) ∨
    (∃ p, out = some (some p) ∧ t.state p) ∨
    (∃ p, out = some (some p) ∧ t.chain p) ∨
    (∃ p, out = some (some p) ∧ t.eta p) := by
  obtain ⟨p, hp, bad⟩ := hit
  rcases t.cover p bad with lane | state | chain | eta
  · exact .inl ⟨p, hp, lane⟩
  · exact .inr (.inl ⟨p, hp, state⟩)
  · exact .inr (.inr (.inl ⟨p, hp, chain⟩))
  · exact .inr (.inr (.inr ⟨p, hp, eta⟩))

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.primitive_cases
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Tests.reports

end ProtogaLattice.Akita.Fresh24.Starstream
