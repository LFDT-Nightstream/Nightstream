import W22ByteProof

/-! # Public W22 verification of an accepted byte replay with matching oracle replies -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Fresh24.Factored.Small.Ideal.Pages (request frame path_frame)

variable {d : Authorized.Setup} {a : Seed} {s : W22.Supply} {v : Result}
    {ms : Array Message} {full : Array Fq} {z : Array ℤ} {b : Last} {raw : ByteArray}

private theorem slot_body
    (cp : Checkpoints K (pub s v) v.reading.packet.source.opening ms full z)
    {k : ℕ} (lo : 71 ≤ k) :
    (slot s v k).body = BodyCodec.pack
      ⟨globalCells K [] (pub s v) v.reading.packet.source.opening ms k,
        Stage.nonce32 (pub s v) v.reading.packet.source.opening ms k⟩ := by
  simp only [slot, dite_eq_right (Nat.not_lt.mpr lo), (Short.replay_values cp).1]

theorem checked
    (table : W22.Public.Oracle ((registry d).direct a) BodyCodec.width)
    (accepted : Accepted d a s v)
    (cp : Checkpoints K (pub s v) v.reading.packet.source.opening ms full z)
    (ev : Stage.TerminalEvidence K (pub s v)
      (lastState (pub s v) v.reading.packet.source.opening ms) full z b)
    (parsed : parse d a raw = some v.reading.packet)
    (prefixAnswers : ∀ i : Fin 71, v.reading.fields i =
      PrefixLaw.read i (table (request 507 (pages d a s v) i.val)))
    (openingReads : ∀ i : Timeline.Stage,
      Coupling.Reads i (table (request 507 (pages d a s v) (Timeline.stage i))) (v.reading.opening i)) :
    W22.Public.verify ((registry d).direct a) ((registry d).shape a) (registry d).tx
      BodyCodec.reader s (typed d a s v) table := by
  refine ⟨Authorized.Packet.terminal d a (Transaction.reads (ROM.parsed parsed).1).2, ?_⟩
  let fmt := DirectReplay.directFormat d a
  change fmt.Accept s ((Extract.transcript 507 (fmt.Accept s)).path (pages d a s v) table 507)
  rw [path_frame]
  let p : W22.Path K (DirectReplay.DirectWire d a) := frame (pages d a s v) table
  have sent {k : ℕ} (hi : k ≤ 507) :
      p.wire k = (signals d a v.reading.packet, slot s v k) :=
    (Fresh24.Factored.Small.Ideal.Pages.wire _ table hi).trans (page d a s v hi)
  change fmt.Accept s p
  constructor
  · let r : DirectReplay.Replies := fun i => table (request 507 (pages d a s v) i.val)
    have decoded := PrefixLaw.decoded v.reading.fields r prefixAnswers
    refine DirectReplay.presentedPrefix d a v.reading.packet.source.packet.output
      v.reading.packet.source.file v.reading.packet.source.rounds r p ?_ ?_ ?_ ?_ ?_ ?_
    · rw [← decoded]
      exact accepted.1
    · exact fun i => Fresh24.Factored.Small.Ideal.Pages.reply _ table (by omega : i.val < 507)
    · exact congrArg Prod.fst (sent (k := 0) (by decide))
    · rw [sent (k := 71) (by decide)]
      rfl
    · rw [← decoded]
      rw [sent (k := 71) (by decide)]
      rfl
    · intro i
      refine ⟨0, ?_⟩
      rw [sent (by omega)]
      simp only [slot, dite_eq_left i.isLt, earlyBody, PrefixLaw.cells, decoded]
      rfl
  · rw [sent (k := 71) (by decide), sent (k := 0) (by decide)]
    rfl
  · refine Native.openingChecks ((registry d).shape a) (p := p) (s := s) cp ?_ (group s v)
      (Fresh24.Factored.Small.Ideal.Pages.complete (pages d a s v) table) ?_ ?_ ?_ ev ?_ ?_ ?_
      (y := v.reading.opening) ?_ ?_
    · simp only [pub, base, Replay.Public.withDigest]
    · rw [sent (by decide)]
      rfl
    · rw [sent (by decide)]
      rfl
    · rw [sent (by decide)]
      rfl
    · intro k hi
      rw [sent hi]
      exact Short.hidden_pages accepted.2.2 cp ev (row v.reading.packet v.reading.fields) k
    · intro k lo hi
      rw [sent (by omega)]
      exact ⟨_, slot_body cp (by omega : 71 ≤ k)⟩
    · intro j
      have bounds : 71 ≤ Native.start j ∧ Native.start j ≤ 507 := by fin_cases j <;> decide
      rw [sent bounds.2]
      dsimp only
      rw [slot_body cp bounds.1, BodyCodec.nonce_pack]
    · rfl
    · intro i reply got
      have hi : Timeline.stage i < 507 := Nat.add_lt_add_left i.isLt 71
      have eq := Option.some.inj (got.symm.trans
        (Fresh24.Factored.Small.Ideal.Pages.reply (pages d a s v) table hi))
      exact eq.symm ▸ openingReads i

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.checked
