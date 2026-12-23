import ProtogaLattice.Implementation.Folding.TwoSlot.Blocks

/-! # Recovering and checking an opening from one mixed output -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params
set_option maxRecDepth 6000

inductive Mode where
  | light
  | refresh (coins : Block 10)

def Mode.kind : Mode → CircuitKind
  | .light => .light
  | .refresh _ => .refresh

def Mode.valid : Mode → Bool
  | .light => true
  | .refresh coins => (List.finRange 10).all fun i => coins[i].isChallenge

variable {m κ : ℕ}

def Mode.seed (mode : Mode) (parent : Block m) : Block m :=
  match mode with
  | .light => parent
  | .refresh coins => rebase coins parent

structure Frame (κ : ℕ) where
  source : CircuitKind
  mode : Mode
  challenge : Word
  fresh : Block κ
  post : Block κ

structure Cursor (m : ℕ) where
  schedule : Schedule
  slots : Slots (Block m)

def initial (m : ℕ) : Cursor m :=
  let z := Vector.replicate m (0 : Word)
  ⟨base, ⟨z, z⟩⟩

def Cursor.parent (s : Cursor m) := s.slots.get s.schedule.previous

def Cursor.next (s : Cursor m) (cap : ℕ) (out : Block m) : Cursor m :=
  ⟨s.schedule.advance cap, s.slots.replace s.schedule.previous out⟩

def Cursor.aligned (s : Cursor m) (cap : ℕ) (f : Frame κ) : Bool :=
  decide (f.source = s.schedule.previous ∧ f.mode.kind = s.schedule.kind cap)

def Frame.inputs (f : Frame κ) (parent : Block m) : Bool :=
  f.mode.valid && f.challenge.isChallenge && decide (f.challenge ≠ 0) && bounded parent 29524

def Frame.outputs (f : Frame κ) (A : Key κ m) (fresh out : Block m) : Bool :=
  bounded fresh 1 && bounded out 29524 &&
  decide (commit A fresh = f.fresh) && decide (commit A out = f.post)

def Frame.fold (f : Frame κ) (parent fresh : Block m) : Block m :=
  combine (f.mode.seed parent) f.challenge fresh

def decode (A : Key κ m) (f : Frame κ) (parent out : Block m) : Option (Block m) :=
  if f.inputs parent then
    let fresh := recover (f.mode.seed parent) f.challenge out
    if f.outputs A fresh out then some fresh else none
  else none

def read (A : Key κ m) (cap : ℕ) (s : Cursor m) (f : Frame κ) (out : Block m) :
    Option (Block m) :=
  if s.aligned cap f then decode A f s.parent out else none

structure Step (A : Key κ m) (cap : ℕ) (s : Cursor m) (f : Frame κ)
    (out fresh : Block m) : Prop where
  selected : f.source = s.schedule.previous
  scheduled : f.mode.kind = s.schedule.kind cap
  inputs : f.inputs s.parent = true
  outputs : f.outputs A fresh out = true
  equation : f.fold s.parent fresh = out

theorem Frame.usable (f : Frame κ) (w : Block m) (ok : f.inputs w = true) :
    f.challenge.isChallenge = true ∧ f.challenge ≠ 0 := by
  simp only [inputs, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨ok.1.1.2, ok.1.2⟩

theorem decode_iff (A : Key κ m) (f : Frame κ) (parent out fresh : Block m) :
    decode A f parent out = some fresh ↔
      f.inputs parent = true ∧ f.outputs A fresh out = true ∧ f.fold parent fresh = out := by
  by_cases valid : f.inputs parent = true
  · obtain ⟨short, nz⟩ := f.usable parent valid
    constructor
    · simp only [decode, valid, ↓reduceIte]
      split
      · rename_i checked
        intro h
        cases Option.some.inj h
        exact ⟨trivial, checked, combine_recover _ _ _ short nz⟩
      · simp
    · rintro ⟨_, checked, h⟩
      subst out
      unfold Frame.fold at *
      simp only [decode, valid, ↓reduceIte, recover_combine _ _ _ short nz, checked]
  · simp [decode, valid]

theorem read_iff (A : Key κ m) (cap : ℕ) (s : Cursor m) (f : Frame κ)
    (out fresh : Block m) :
    read A cap s f out = some fresh ↔ Step A cap s f out fresh := by
  constructor
  · unfold read
    split
    · rename_i ok
      simp only [Cursor.aligned, decide_eq_true_eq] at ok
      rw [decode_iff]
      rintro ⟨good, checked, eq⟩
      exact ⟨ok.1, ok.2, good, checked, eq⟩
    · simp
  · intro h
    have ok : s.aligned cap f = true := decide_eq_true ⟨h.selected, h.scheduled⟩
    rw [read, ite_eq_left ok, decode_iff]
    exact ⟨h.inputs, h.outputs, h.equation⟩

theorem Step.openings {A : Key κ m} {cap : ℕ} {s : Cursor m} {f : Frame κ}
    {out fresh : Block m} (h : Step A cap s f out fresh) :
    bounded fresh 1 = true ∧ bounded out 29524 = true ∧
    commit A fresh = f.fresh ∧ commit A out = f.post := by
  have ok := h.outputs
  simp only [Frame.outputs, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨ok.1.1.1, ok.1.1.2, ok.1.2, ok.2⟩

theorem Cursor.self_refresh (s : Cursor m) (cap : ℕ) (out : Block m)
    (selected : s.schedule.previous = .refresh) (full : s.schedule.depths.refresh = cap) :
    s.next cap out = ⟨⟨.refresh, ⟨s.schedule.depths.light, 0⟩⟩, ⟨s.slots.light, out⟩⟩ := by
  rw [next, s.schedule.self_refresh cap selected full, selected]
  rfl

end ProtogaLattice.Exec.TwoSlot
