import W22DriveTensor

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Game (Move)

open Fresh24.W24Link (Reply)
open Fresh24
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

section Slice

variable {Wire Slot Result : Type} [Fintype Slot]
  {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak : Type}
  (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot (Option Result) Table)
  (p : Prefix Wire (Reply Slot) 507)

structure PresentsFold (start stop : ℕ) (c : (b : Block) → Ring b) (path : List Move) : Prop where
  nonce : T.read.nonce (p.wire start) < responseTries
  work : ∀ i < stop - (start + 1), ∃ reply, p.reply (start + 1 + i) = some reply ∧
    reply none ∈ workZeros Slot (T.bits.getD i 0)
  decoded : ∃ reply, p.reply start = some reply ∧ reply none ∈ workZeros Slot T.foldBits ∧
    ∀ b, T.decode b (reply (T.block b)) = some (c b)
  presented : pathOf T.read (T.check (p.wire start) c (fun _ => 0)) (p.wire (start + 1)) 0
    (Factored.inputs ((p.rest.drop (start + 1)).take (stop - (start + 1)))) = path

theorem verifyFold_of_run {start stop : ℕ} {c : (b : Block) → Ring b} {path : List Move}
    {output : Result} (complete : p.rest.length = 507) (within : stop ≤ 507)
    (slice : PresentsFold T p start stop c path)
    (draws : W24Link.DrawCount.Success (T.check (p.wire start) c (fun _ => 0)) (stop - (start + 1)))
    (run : (T.check (p.wire start) c (fun _ => 0)).Runs path (some output)) :
    verifyFold T p start stop output := by
  obtain ⟨reply, answered, paid, decoded⟩ := slice.decoded
  refine ⟨slice.nonce, slice.work, reply, answered, paid, c, decoded, (Factored.drive_path ..).mpr ?_⟩
  rw [slice.presented]
  refine ⟨run, ?_⟩
  rw [W24Link.DrawCount.Exact.count draws run (by simp), List.length_take, List.length_drop, complete, Nat.min_eq_left (by omega)]

end Slice

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (s : Supply) (read : Reader Wire) (d : Wire → Data E)
    (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
    (p : Path E Wire) (pub : Public) (state : Fin 6 → Replayer) (last : Replayer)

structure FoldPresentation : Prop where
  complete : p.rest.length = 507
  slice₀ : PresentsFold (tier₀ s read d payload) p 71 123
    (fun b => rootChallenge (state 0) b.1 b.2) (foldMovesAt E pub state 0)
  slice₁ : PresentsFold (tier₁ s read d) p 123 171
    (packingChallenge .first (state 1)) (foldMovesAt E pub state 1)
  slice₂ : PresentsFold (tier₂ s read d) p 171 237
    (packingChallenge .second (state 2)) (joinedMovesAt E pub state last (some .third))
  slice₃ : PresentsFold (tier₃ s read d) p 237 318
    (traceChallenge (state 3) 3 trace₃.shape) (joinedMovesAt E pub state last (some .fourth))
  slice₄ : PresentsFold (tier₄ s read d) p 318 412
    (traceChallenge (state 4) 4 trace₄.shape) (joinedMovesAt E pub state last (some .fifth))
  slice₅ : PresentsFold (tier₅ s read d) p 412 506
    (traceChallenge (state 5) 5 trace₅.shape) (joinedMovesAt E pub state last none)

end
end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.verifyFold_of_run
