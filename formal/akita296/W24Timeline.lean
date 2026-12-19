import W24CouplingReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Work.Law (Stage stage)

noncomputable section

def offset (i : Stage) : ℕ := 2 * i.val + if 75 < i.val then 1 else 0

def locate (n : ℕ) := if n < 152 then n / 2 else (n - 1) / 2

def Valid (i : Stage) (d : ℕ) := d ≤ 1 ∨ stage i = 150 ∧ d = 2

theorem locate_offset (i : Stage) (d : ℕ) (h : Valid i d) : locate (offset i + d) = i.val := by
  unfold Valid stage at h
  unfold locate offset
  split_ifs <;> omega

def payload : (c : Coupling.Kind) → c.Bytes → ℕ → ByteArray
  | .field .., u, 0 => Bytes.array u.1
  | .field .., u, 1 => Bytes.array u.2
  | .field .., _, _ + 2 => ByteArray.empty
  | .sparse _, u, 0 => Bytes.array u.1
  | .sparse j, u, g + 1 =>
    if h : g < SparseCoupling.count j then Bytes.array (SparseCoupling.drawBytes j u.2 ⟨g, h⟩)
    else ByteArray.empty

def atIndex (y : Coupling.Y) (n : ℕ) : ByteArray :=
  if h : locate n < 493 then
    let i : Stage := ⟨locate n, h⟩
    payload (Coupling.route i) (y i) (n - offset i)
  else ByteArray.empty

theorem at_offset (y : Coupling.Y) (i : Stage) (d : ℕ) (h : Valid i d) :
    atIndex y (offset i + d) = payload (Coupling.route i) (y i) d := by
  unfold atIndex
  rw [locate_offset i d h, dite_eq_left i.isLt]
  simp only [Fin.eta, Nat.add_sub_cancel_left]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.locate_offset
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.at_offset

end
end ProtogaLattice.Akita.Fresh24.W24Link.Timeline
