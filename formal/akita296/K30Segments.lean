import K30Split

/-! Akita Definition 10.16 (v)–(vii). Based on SuperNeo #296 at 68b0b0d,
Extract.Compose (Apache-2.0, see NOTICE). -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Fresh24
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local notation "PG" => ProtogaLattice.Compression.Game
local notation "NG" => NightstreamFPrime.Spec.Compression.Game

noncomputable section

theorem bare_eq {α : Type} {p q : NG α} (h : Early.Align Eq p q) : bare p = bare q := by
  induction h with
  | done eq => rw [eq]
  | @read M _ _ _ _ ih => exact congrArg (NightstreamFPrime.Spec.Compression.Game.recv M) (funext ih)
  | @draw C _ _ _ _ _ _ _ ih => exact congrArg (NightstreamFPrime.Spec.Compression.Game.draw C ∅) (funext ih)

def rate : ℝ := 1 / 2^120

theorem rate_pos : 0 < rate := by unfold rate; positivity

structure Layer (E Wire Mid : Type) where
  lead : Wire → Table → PG (Option Mid)
  post : Mid → Table → Table → PG (Option (Requests E))
  key : Table
  good : Wire → Table → Prop
  stable : Table → Mid → Prop
  before : ℕ
  after : ℕ

namespace Layer
variable {Wire Mid E : Type} [Field E] [Algebra Zq E]

structure Sound (C : Layer E Wire Mid) (Reply : Type) [Fintype Reply] : Prop where
  lead_sound : ∀ w W, (C.lead w W).Avoids fun out =>
    ∀ m, out = some m → C.stable W m → C.good w W
  post_sound : ∀ m W V, (C.post m W V).Avoids fun out =>
    ∀ r, out = some r → Split.Opens ![C.key, W, V] r → C.stable W m
  lead_uniform : ∀ w W U, Early.Align Eq (Early.game (C.lead w W)) (Early.game (C.lead w U))
  post_uniform : ∀ m W V U T,
    Early.Align Eq (Early.game (C.post m W V)) (Early.game (C.post m U T))
  lead_staged : ∀ w W, Staged Reply (Early.game (C.lead w W)) (List.replicate C.before rate)
  post_staged : ∀ m W V, Staged Reply (Early.game (C.post m W V)) (List.replicate C.after rate)
  first : 0 < C.before
  second : 0 < C.after

end Layer

structure Track (B : Batch (Fin 3)) (Wire Coord Slot E Mid : Type) (total : ℕ) where
  layer : Layer E Wire Mid
  read : Reader Wire
  bound : Prefix Wire (Option Coord → Slot) total → (g : Fin 3) → (B.shape g).Payload

namespace Track

variable {B : Batch (Fin 3)} {Wire Coord Slot E Mid : Type} {total : ℕ}
  [Field E] [Algebra Zq E] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
  (C : Track B Wire Coord Slot E Mid total)

def front : Segment Wire Coord Slot (Option Mid) (Table × Table) total where
  start := 0
  costs := List.replicate C.layer.before rate
  bits := List.replicate (List.replicate C.layer.before rate).length 0
  read := C.read
  check anchor tables := Early.game (C.layer.lead (anchor.wire 0) tables.2)
  passes _ tables result := tables.1 = C.layer.key → ∃ m, result = some m ∧ C.layer.stable tables.2 m
  test anchor tables := tables.1 = C.layer.key → C.layer.good (anchor.wire 0) tables.2

def ran (point : Prefix Wire (Option Coord → Slot) total) : Option Mid :=
  finished (C.front.game 0 point)

omit [Field E] [Algebra Zq E] [Nonempty Slot] in
theorem ran_take (point : Prefix Wire (Option Coord → Slot) total) :
    C.ran (point.take C.front.finish) = C.ran point := by
  unfold ran
  rw [Segment.game_take_finish]

def backCheck (tables : Fin 3 → Table) : Option Mid → NG (Option (Requests E))
  | none => .pure none
  | some m => Early.game (C.layer.post m (tables 1) (tables 2))

def back : Segment Wire Coord Slot (Option (Requests E)) (Fin 3 → Table) total where
  start := C.front.finish
  costs := List.replicate C.layer.after rate
  bits := List.replicate (List.replicate C.layer.after rate).length 0
  read := C.read
  check anchor tables := C.backCheck tables (C.ran anchor)
  passes _ tables result := ∃ claims, result = some claims ∧
    (tables 0 = C.layer.key → Split.Opens tables claims)
  test anchor tables := tables 0 = C.layer.key → ∃ m, C.ran anchor = some m ∧ C.layer.stable (tables 1) m

def root := C.front.finish + (List.replicate C.layer.after rate).length

omit [Field E] [Algebra Zq E] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot] in
theorem root_eq : C.root = C.layer.before + C.layer.after := by
  simp only [root, Segment.finish, front, List.length_replicate, zero_add]

structure Sized : Prop where
  sound : C.layer.Sound (Coord → Slot)
  early : ∀ point g, g ≠ 2 → C.bound point g = C.bound (point.take 0) g
  fits : C.root ≤ total

variable {C}

private theorem replicate_pos {n : ℕ} (h : 0 < n) : List.replicate n rate ≠ [] := by
  intro eq
  have := congrArg List.length eq
  simp only [List.length_replicate, List.length_nil] at this
  omega

omit [Nonempty Slot] in
theorem front_valid (sized : C.Sized) : C.front.Valid where
  sound _ _ failed := (Early.avoids (sized.sound.lead_sound _ _)).mono fun _ truth passed => by
    obtain ⟨m, ok, stable⟩ := passed (not_imp.mp failed).1
    exact (not_imp.mp failed).2 (truth m ok stable)
  staged _ _ := sized.sound.lead_staged _ _
  nonnegative _ mem := (List.eq_of_mem_replicate mem).symm ▸ rate_pos.le
  draws := replicate_pos sized.sound.first
  aligned := List.length_replicate ..

omit [Nonempty Slot] in
theorem back_valid (sized : C.Sized) : C.back.Valid where
  sound anchor tables failed := by
    show (C.backCheck tables (C.ran anchor)).Avoids _
    rcases found : C.ran anchor with _ | m
    · rintro ⟨claims, ended, -⟩
      cases ended
    · exact (Early.avoids (sized.sound.post_sound m (tables 1) (tables 2))).mono
        fun _ truth passed => by
          obtain ⟨claims, ended, opened⟩ := passed
          have key := (not_imp.mp failed).1
          have eq : ![C.layer.key, tables 1, tables 2] = tables := by
            funext g
            fin_cases g
            · exact key.symm
            · rfl
            · rfl
          exact (not_imp.mp failed).2 ⟨m, found, truth claims ended (eq.symm ▸ opened key)⟩
  staged anchor tables := by
    show Staged _ (C.backCheck tables (C.ran anchor)) _
    rcases C.ran anchor with _ | m
    · trivial
    · exact sized.sound.post_staged _ _ _
  nonnegative _ mem := (List.eq_of_mem_replicate mem).symm ▸ rate_pos.le
  draws := replicate_pos sized.sound.second
  aligned := List.length_replicate ..

omit [Nonempty Slot] in
theorem front_game (sized : C.Sized) (tables : Table × Table)
    {point : Prefix Wire (Option Coord → Slot) total} {result : Option Mid}
    (ended : C.front.game 0 point = .pure result) : C.front.game tables point = .pure result :=
  ended_of_bare C.read (bare_eq (sized.sound.lead_uniform _ _ _)) ended

omit [Nonempty Slot] in
theorem back_game (sized : C.Sized) (tables other : Fin 3 → Table)
    {point : Prefix Wire (Option Coord → Slot) total} {result : Option (Requests E)}
    (ended : C.back.game other point = .pure result) : C.back.game tables point = .pure result := by
  apply ended_of_bare C.read _ ended
  show bare (C.backCheck other (C.ran (point.take C.front.finish))) = bare (C.backCheck tables (C.ran (point.take C.front.finish)))
  cases C.ran (point.take C.front.finish) with
  | none => rfl
  | some => exact bare_eq (sized.sound.post_uniform _ _ _ _ _)

end Track
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.bare_eq
#audit_axioms ProtogaLattice.Akita.K30.rate_pos
#audit_axioms ProtogaLattice.Akita.K30.Track.ran_take
#audit_axioms ProtogaLattice.Akita.K30.Track.root_eq
#audit_axioms ProtogaLattice.Akita.K30.Track.front_valid
#audit_axioms ProtogaLattice.Akita.K30.Track.back_valid
#audit_axioms ProtogaLattice.Akita.K30.Track.front_game
#audit_axioms ProtogaLattice.Akita.K30.Track.back_game
