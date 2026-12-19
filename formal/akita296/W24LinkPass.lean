import W24LinkStrict

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game

abbrev RunPath (Wire Slot : Type) := Prefix Wire (Reply Slot) 568
abbrev Moves (Wire Slot : Type) := List (Reply Slot × Wire)

variable {Wire Slot : Type} {a b c : ℕ} {x y z : Wire}
  {P Q : RunPath Wire Slot → Prop}

def Pass (a b : ℕ) (x y : Wire) (P : RunPath Wire Slot → Prop) : Prop :=
  ∃ moves : Moves Wire Slot, a + moves.length = b ∧ ∀ (p : RunPath Wire Slot) pre post,
    pre.length = a → p.wire a = x → p.rest = pre ++ moves ++ post → p.wire b = y ∧ P p

theorem Pass.join (left : Pass a b x y P) (right : Pass b c y z Q) :
    Pass a c x z (fun p => P p ∧ Q p) := by
  obtain ⟨m, hm, l⟩ := left
  obtain ⟨n, hn, r⟩ := right
  refine ⟨m ++ n, by rw [List.length_append, ← Nat.add_assoc, hm, hn], ?_⟩
  intro p pre post len first body
  obtain ⟨mid, ok⟩ := l p pre (n ++ post) len first (by simp [body])
  obtain ⟨last, ok'⟩ := r p (pre ++ m) post (by rw [List.length_append, len, hm]) mid (by simp [body])
  exact ⟨last, ok, ok'⟩

theorem Pass.map (pass : Pass a b x y P)
    (f : ∀ p, p.wire a = x → p.wire b = y → P p → Q p) : Pass a b x y Q := by
  obtain ⟨moves, len, run⟩ := pass
  refine ⟨moves, len, fun p pre post size first shape => ?_⟩
  obtain ⟨last, ok⟩ := run p pre post size first shape
  exact ⟨last, f p first last ok⟩

theorem Pass.single (a : ℕ) (x y : Wire) (r : Reply Slot) :
    Pass a (a+1) x y (fun p => p.reply a = some r) := by
  refine ⟨[(r, y)], rfl, fun p pre post len _ shape => ?_⟩
  rw [List.append_assoc, List.singleton_append] at shape
  exact ⟨p.wire_of shape (congrArg (· + 1) len.symm), p.reply_of shape len.symm⟩

theorem Pass.extend (pass : Pass a 568 x y P) (p : RunPath Wire Slot)
    (length : p.rest.length = a) (first : p.wire a = x) :
    ∃ q : RunPath Wire Slot, q.rest.length = 568 ∧ q.take a = p ∧ P q := by
  obtain ⟨moves, len, run⟩ := pass
  have length' : (p.rest ++ moves).length = 568 := by rw [List.length_append, length, len]
  let q : RunPath Wire Slot := ⟨p.first, p.rest ++ moves, length'.le⟩
  have kept : q.take a = p := Prefix.ext rfl (by simp [q, Prefix.take, ← length])
  have start := (Prefix.wire_take le_rfl q : (q.take a).wire a = q.wire a)
  rw [kept] at start
  exact ⟨q, length', kept, (run q p.rest [] length (start.symm.trans first)
    (by rw [List.append_nil])).2⟩

section
variable {X D : Type} [Fintype Slot]
  {read : Reader Wire} {d : Wire → D} {fits : (M : Type) → M → Prop} {slots : ℕ}
  {g : Game (Option X)} {count : ℕ} {goal : X → Prop}

theorem carryPath (carries : Carries fits slots read d)
    (positive : 0 < count)
    (wins : WinsAt fits slots g count 0 fun r _ _ => ∃ x, r = some x ∧ goal x)
    (start : D) (finish : X → D) (r : Reply Slot) :
    ∃ first moves out, moves.length = count ∧ goal out ∧ d first = start ∧
      d (lastWire first moves) = finish out ∧ read.nonce (lastWire first moves) < responseTries ∧
      (∀ m ∈ moves, m.1 = r) ∧
      position read g first (moves.map fun m => (view m.1, m.2)) = .pure (some out) := by
  let data : ℕ → Game (Option X) → D
    | 0, _ => start
    | _ + 1, .pure (some out) => finish out
    | _ + 1, _ => start
  let inv := fun (first : Wire) (moves : Moves Wire Slot) =>
    d first = start ∧ (∀ m ∈ moves, m.1 = r) ∧
    read.nonce (lastWire first moves) < responseTries ∧
    d (lastWire first moves) =
      data moves.length (position read g first (moves.map fun m => (view m.1, m.2)))
  have init : ∀ first, d first = data 0 (settle read first g 0) →
      read.nonce first < responseTries → inv first [] :=
    fun _ h low => ⟨h, by simp, low, h⟩
  have step : ∀ first moves w, moves.length < count → inv first moves →
      d w = data (moves.length + 1) (position read g first
        ((moves ++ [(r,w)]).map fun m => (view m.1, m.2))) →
      read.nonce w < responseTries → inv first (moves ++ [(r,w)]) := by
    intro first moves w _ held sent low
    refine ⟨held.1, ?_, by rw [lastWire_concat]; exact low, ?_⟩
    · intro m inside
      rcases List.mem_append.mp inside with before | after
      · exact held.2.1 m before
      · rw [List.mem_singleton.mp after]
    · rw [lastWire_concat, List.length_append]
      exact sent
  obtain ⟨first, moves, _, len, ⟨held, same, low, sent⟩, ran, out, rfl, good⟩ :=
    play_carried view carries wins data (fun _ _ => r) inv init step
  refine ⟨first, moves, out, len, good, held, ?_, low, same, ran⟩
  rw [ran, len] at sent
  cases count
  · contradiction
  · exact sent
end

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Pass.extend
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.carryPath

section
variable {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak X D : Type}
  [Fintype Slot] {slots : ℕ} {fits : (M : Type) → M → Prop} {d : Wire → D}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option X) Table)

def Ready (r : Reply Slot) (c : (b : Block) → Ring b) : Prop :=
  r none ∈ workZeros Slot 57 ∧ ∀ b, T.decode b (r (T.block b)) = some (c b)

theorem passFold {r : Reply Slot} {c : (b : Block) → Ring b} {source : Table} {goal : X → Prop}
    (carries : Carries fits slots T.read d)
    (pos : 0 < T.costs.length) (capped : T.Capped)
    (low : T.read.nonce x < responseTries) (ready : Ready T r c)
    (strict : Strict Slot (T.check x c (fun _ => 0)) T.costs)
    (same : bare (T.check x c source) = bare (T.check x c (fun _ => 0)))
    (wins : WinsAt fits slots (T.check x c source) T.costs.length 0
      fun o _ _ => ∃ out, o = some out ∧ goal out)
    (initial : D) (final : X → D) :
    ∃ y out, goal out ∧ d y = final out ∧ T.read.nonce y < responseTries ∧
      Pass T.start T.finish x y (fun p => verifyFold T p T.start T.finish out ∧
        d (p.wire (T.start + 1)) = initial) := by
  obtain ⟨first, moves, out, len, good, held, sent, nonce, copies, ran⟩ :=
    carryPath carries pos wins initial final r
  have run := drive_complete T.read strict len (ended_of_bare T.read same ran)
  refine ⟨_, out, good, sent, nonce, (r,first) :: moves, ?_, ?_⟩
  · rw [List.length_cons, len, T.finish_eq]
  intro p pre post size wire shape
  have finish : T.finish = (pre ++ (r,first) :: moves).length := by
    rw [List.length_append, size, List.length_cons, len, T.finish_eq]
  have endWire : p.wire T.finish = lastWire first moves := by
    rw [finish, Prefix.wire_length shape, lastWire_append_cons]
  rw [List.append_assoc, List.cons_append] at shape
  have next := p.wire_of shape (congrArg (· + 1) size.symm)
  refine ⟨endWire, ?_, by rw [next]; exact held⟩
  have width : T.finish - (T.start + 1) = moves.length := by
    rw [len, Tier.finish, Nat.add_sub_cancel_left]
  have drop : p.rest.drop (T.start + 1) = moves ++ post := by
    rw [shape, ← size, ← List.drop_drop, List.drop_left]
    rfl
  unfold verifyFold
  rw [wire, width, next, drop, List.take_left]
  refine ⟨low, ?_, r, p.reply_of shape size.symm, workZeros_anti Slot capped.1 ready.1,
    c, ready.2, run⟩
  intro i inside
  refine ⟨r, ?_, workZeros_anti Slot (capped.getD i) ready.1⟩
  unfold Prefix.reply
  rw [← List.getElem?_drop, drop, List.getElem?_append_left inside, List.getElem?_eq_getElem inside,
    Option.map_some, copies _ (List.getElem_mem inside)]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.passFold
end
end
end ProtogaLattice.Akita.Fresh24.W24Link
