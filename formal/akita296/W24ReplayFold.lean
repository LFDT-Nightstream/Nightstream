import W24FactoredRunPath
import W24LinkChecks
import Fresh24Checkpoints

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Game (Move)

noncomputable section
variable {Wire Slot Result : Type} [Fintype Slot]
  {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak : Type}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
  (p : Prefix Wire (Reply Slot) 568)

structure PresentsFold (start stop : ℕ) (c : (b : Block) → Ring b) (path : List Move) : Prop where
  nonce : T.read.nonce (p.wire start) < responseTries
  work : ∀ i < stop - (start + 1), ∃ reply, p.reply (start + 1 + i) = some reply ∧
    reply none ∈ workZeros Slot (T.bits.getD i 0)
  decoded : ∃ reply, p.reply start = some reply ∧ reply none ∈ workZeros Slot T.foldBits ∧
    ∀ b, T.decode b (reply (T.block b)) = some (c b)
  presented : pathOf T.read (T.check (p.wire start) c (fun _ => 0)) (p.wire (start + 1)) 0
    (Factored.inputs ((p.rest.drop (start + 1)).take (stop - (start + 1)))) = path

theorem verifyFold_of_run {start stop : ℕ} {c : (b : Block) → Ring b} {path : List Move}
    {output : Result} (complete : p.rest.length = 568) (within : stop ≤ 568)
    (slice : PresentsFold T p start stop c path)
    (draws : Factored.count path = stop - (start + 1))
    (run : (T.check (p.wire start) c (fun _ => 0)).Runs path (some output)) :
    verifyFold T p start stop output := by
  obtain ⟨reply, answered, paid, decoded⟩ := slice.decoded
  refine ⟨slice.nonce, slice.work, reply, answered, paid, c, decoded, (Factored.drive_path ..).mpr ?_⟩
  rw [slice.presented]
  refine ⟨run, ?_⟩
  rw [draws, List.length_take, List.length_drop, complete, Nat.min_eq_left (by omega)]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.verifyFold_of_run

end
end ProtogaLattice.Akita.Fresh24.W24Link
