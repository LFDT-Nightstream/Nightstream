import Fresh24Fork

namespace ProtogaLattice.Akita.Fresh24
open NightstreamFPrime.Spec.Compression.Akita.Replay

theorem changedSqueeze (s : Duplex) {n : Nat} (positive : n ≠ 0)
    (concrete : s.ideal = none) (answer : List Duplex.Event → Nat → ByteArray)
    (changed : answer s.events n ≠ (s.squeezed n).1) :
    let fork := { s with ideal := some answer }
    (fork.squeeze n).1 ≠ (s.squeeze n).1 ∧
      (fork.squeeze n).2.events = (s.squeeze n).2.events := by
  dsimp only
  constructor
  · simpa [Duplex.squeeze, positive, concrete] using changed
  · simp only [Duplex.squeeze_events]

abbrev ByteOracle := List Duplex.Event → Nat → ByteArray

theorem malformedBeforeFork (pub : Public) (shaped : pub.shaped = true)
    {ops : Array Op} (scripted : script pub.layout pub.plan = .ok ops)
    {proof : ByteArray} {failure : Malformed} (bad : decode ops proof = .error failure)
    (oracle : ByteOracle) :
    verifyProof (pub.withSponge { Duplex.empty with ideal := some oracle }) proof = .malformed failure := by
  let input := pub.withSponge { Duplex.empty with ideal := some oracle }
  have valid : input.shaped = true := shaped
  change verifyProof input proof = _
  rw [verifyProof, ite_eq_left valid]
  exact (verifyProof_malformed input.sealed proof scripted failure).mpr bad

#audit_axioms ProtogaLattice.Akita.Fresh24.malformedBeforeFork

private def padded {C : Nat} (reply : ByteArray) (i : Fin C) : Fin 256 :=
  let u := reply[i.val]?.getD 0
  ⟨u.toNat, u.toNat_lt⟩

def groupAnswers {L B C S : Nat} (answer : ByteOracle)
    (base : Sponge.Base L B C) (sub : Sponge.Sub S C) : Bytes C :=
  padded (answer (sub.events ++ base.events) sub.count)

private theorem prefix_padded {C n : Nat} (bound : n ≤ C) (reply : ByteArray)
    (size : reply.size = n) :
    Bytes.array (Sponge.take bound (padded reply)) = reply := by
  apply ByteArray.ext
  apply Array.ext
  · simpa [Bytes.array] using size.symm
  · intro i left right
    simp only [Bytes.array, Array.getElem_ofFn, Sponge.take, padded, Fin.val_castLE]
    have small : i < reply.size := right
    simp only [Bytes.byte, UInt8.ofNatLT_toNat]
    rw [getElem?_pos reply i small]
    rfl

theorem answerOf_groupAnswers {L B C S : Nat} (answer : ByteOracle)
    (base : Sponge.Base L B C) (sub : Sponge.Sub S C)
    (size : (answer (sub.events ++ base.events) sub.count).size = sub.count) :
    Sponge.answerOf (groupAnswers (L := L) (B := B) (C := C) (S := S) answer) (sub.events ++ base.events) sub.count =
      answer (sub.events ++ base.events) sub.count := by
  have found : Sponge.split (sub.events ++ base.events) sub.count = some (base, sub) :=
    Sponge.split_eq_some.mpr ⟨rfl, rfl⟩
  rw [Sponge.answerOf_some _ found]
  exact prefix_padded _ _ size

theorem groupAnswers_other {L B C S : Nat} (a b : ByteOracle)
    (base : Sponge.Base L B C) (sub : Sponge.Sub S C)
    (agree : ∀ es n, (es, n) ≠ Sponge.key (base, sub) → a es n = b es n)
    (other : Sponge.Base L B C) (different : other ≠ base) :
    groupAnswers (S := S) a other = groupAnswers b other := by
  funext slot
  unfold groupAnswers
  rw [agree]
  intro eq
  exact different (congrArg Prod.fst (Sponge.key_injective (show
    Sponge.key (other, slot) = Sponge.key (base, sub) from eq)))

private def eqEvent : Duplex.Event → Duplex.Event → Bool
  | .absorb a, .absorb b => a == b
  | .squeeze a, .squeeze b => a == b
  | _, _ => false

def sameEvents (history es : List Duplex.Event) : Bool :=
  List.isEqv history es eqEvent

def atFork (h : List Duplex.Event) (count : Nat) (es : List Duplex.Event) (n : Nat) : Bool :=
  n == count && h.length == es.length && sameEvents h es

private theorem sameEvents_iff (x y : List Duplex.Event) : sameEvents x y = true ↔ x = y := by
  have event (a b : Duplex.Event) : eqEvent a b = true ↔ a = b := by
    cases a <;> cases b <;> simp [eqEvent]
  induction x generalizing y with
  | nil => cases y <;> simp [sameEvents, List.isEqv]
  | cons a xs ih =>
    cases y with
    | nil => simp [sameEvents, List.isEqv]
    | cons b ys =>
      change (eqEvent a b && sameEvents xs ys) = true ↔ a :: xs = b :: ys
      simp only [Bool.and_eq_true, event, ih, List.cons.injEq]

private theorem atFork_iff (h : List Duplex.Event) (count : Nat) (es : List Duplex.Event) (n : Nat) :
    atFork h count es n = true ↔ (es, n) = (h, count) := by
  simp only [atFork, Bool.and_eq_true, beq_iff_eq, sameEvents_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨hn, _⟩, he⟩
    exact ⟨he.symm, hn⟩
  · rintro ⟨rfl, rfl⟩
    exact ⟨⟨rfl, rfl⟩, rfl⟩

def replaceAnswer (shared : ByteOracle) (history : List Duplex.Event) (width : Nat)
    (replacement : ByteArray) : ByteOracle := fun es n =>
  if atFork history width es n then replacement else shared es n

theorem replaceAnswer_atGroup {L B C S : Nat} (shared : ByteOracle)
    (base : Sponge.Base L B C) (sub : Sponge.Sub S C) (replacement : ByteArray)
    (size : replacement.size = sub.count) :
    let updated := replaceAnswer shared (sub.events ++ base.events) sub.count replacement
    Sponge.answerOf (groupAnswers (L := L) (B := B) (C := C) (S := S) updated)
      (sub.events ++ base.events) sub.count = replacement := by
  have atKey : atFork (sub.events ++ base.events) sub.count (sub.events ++ base.events) sub.count = true :=
    (atFork_iff _ _ _ _).mpr rfl
  dsimp only
  rw [answerOf_groupAnswers _ base sub]
  · simp [replaceAnswer, atKey]
  · simpa [replaceAnswer, atKey] using size

theorem replaceAnswer_otherGroup {L B C S : Nat} (shared : ByteOracle)
    (base : Sponge.Base L B C) (sub : Sponge.Sub S C) (replacement : ByteArray)
    (other : Sponge.Base L B C) (different : other ≠ base) :
    groupAnswers (S := S) (replaceAnswer shared (sub.events ++ base.events) sub.count replacement) other =
      groupAnswers shared other := by
  apply groupAnswers_other _ _ base sub _ other different
  intro es n ne
  have outside : ¬ atFork (sub.events ++ base.events) sub.count es n = true := by
    exact fun h => ne ((atFork_iff _ _ _ _).mp h)
  simp [replaceAnswer, outside]

#audit_axioms ProtogaLattice.Akita.Fresh24.replaceAnswer_atGroup
#audit_axioms ProtogaLattice.Akita.Fresh24.replaceAnswer_otherGroup
#audit_axioms ProtogaLattice.Akita.Fresh24.changedSqueeze
#audit_axioms ProtogaLattice.Akita.Fresh24.answerOf_groupAnswers
#audit_axioms ProtogaLattice.Akita.Fresh24.groupAnswers_other
end ProtogaLattice.Akita.Fresh24
