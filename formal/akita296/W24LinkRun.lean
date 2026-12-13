import W24LinkData

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression (Game)

variable {Wire Slot Result : Type} [Fintype Slot] (read : Reader Wire)

abbrev Reply (Slot : Type) := Option Coord → Slot

/-- Read exactly one answer per draw. An exhausted game with remaining answers,
a missing draw, or an unfinished game at the end of the slice all fail. -/
def drive : List (Reply Slot × Wire) → Game Result → Option Result
  | [], .pure x => some x
  | (reply, w) :: rest, @Game.draw _ C finite nonempty _ next =>
    drive rest (settle read w (next (@sample (Coord → Slot) _ C finite nonempty (view reply))) 0)
  | _, _ => none

theorem drive_sound {moves : List (Reply Slot × Wire)} {g : Game Result} {x : Result}
    (ok : drive read moves g = some x) :
    (moves.map fun m => (view m.1, m.2)).foldl
      (fun game move => settle read move.2 (advance move.1 game) 0) g = .pure x := by
  induction moves generalizing g with
  | nil =>
    cases g <;> simp [drive] at ok
    exact congrArg Game.pure ok
  | cons m rest ih =>
    obtain ⟨r, w⟩ := m
    cases g with
    | pure | recv => cases ok
    | draw C bad next =>
      simp only [List.map_cons, List.foldl_cons, advance]
      exact ih ok

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak : Type}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
  (p : Prefix Wire (Reply Slot) 568)

/-- Akita Figure 4. Check the fold nonce and its indexed answer, then execute
the public checks with a zero placeholder for the table. Each subsequent
answer has a separate work slot. The table affects only the bad sets. -/
def verifyFold (start stop : ℕ) (output : Result) : Prop :=
  T.read.nonce (p.wire start) < responseTries ∧
  (∀ i < stop - (start + 1), ∃ reply, p.reply (start + 1 + i) = some reply ∧
    reply none ∈ workZeros Slot (T.bits.getD i 0)) ∧
  ∃ reply, p.reply start = some reply ∧ reply none ∈ workZeros Slot T.foldBits ∧
    ∃ c : (b : Block) → Ring b, (∀ b, T.decode b (reply (T.block b)) = some (c b)) ∧
      drive T.read ((p.rest.drop (start + 1)).take (stop - (start + 1)))
        (settle T.read (p.wire (start + 1)) (T.check (p.wire start) c (fun _ => 0)) 0) =
          some (some output)

theorem verifyFold_sound {start stop : ℕ} {output : Result} (a : start = T.start)
    (b : stop = T.finish) (ok : verifyFold T p start stop output) :
    T.Decodes p ∧ T.game (fun _ => 0) p = .pure (some output) := by
  subst start stop
  obtain ⟨nonce, work, reply, answer, zero, c, decoded, run⟩ := ok
  have width : T.finish - (T.start + 1) = T.costs.length := Nat.add_sub_cancel_left _ _
  rw [width] at work
  have challenge : T.challenge p = c := by
    funext i
    simp only [Tier.challenge, challengeAt, answer, Option.bind_some, decoded, Option.getD_some]
  refine ⟨⟨⟨reply, answer, zero, fun i => by rw [decoded]; rfl⟩, ?_, nonce⟩, ?_⟩
  · intro i inside r found
    obtain ⟨r', eq, passed⟩ := work i inside
    exact Option.some.inj (eq.symm.trans found) ▸ passed
  · unfold Tier.game position
    rw [challenge, List.drop_take]
    exact drive_sound T.read run

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.drive_sound
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.verifyFold_sound
end
end ProtogaLattice.Akita.Fresh24.W24Link
