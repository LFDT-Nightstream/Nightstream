import W22ByteHeader

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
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

open Fresh24.Factored.Small.Ideal.Pages (request)
open Native.Timeline (stage)

private theorem messages_other (p : Replay.Public) (proof : ByteArray) (y : Coupling.Y)
    (digest : ByteArray → ByteArray) :
    Short.messages (PartialReplay.other p y digest) proof = Short.messages p proof := rfl

private theorem erase_slot {r : Early.Registered} (sig : Early.Signals r)
    (w : W22.Public.Slot BodyCodec.width) (src : Stage.Source K) {j : ℕ} (hi : j < 507)
    (data : w.data = Stage.pages src j) :
    Short.erase j (sig, {w with data := Stage.pages {src with hidden := blank, z := #[]} j}) =
      Short.erase j (sig, w) := by
  refine (Short.erase_pages (sig, w) src blank hi).symm.trans ?_
  dsimp only
  erw [← data]

variable {d : Authorized.Setup} {a : Seed} {s : W22.Supply} {v : Result}
    {ms : Array Message} {full : Array Fq} {z : Array ℤ} {b : Last}
    (ok : Accepted d a s v)
    (cp : Checkpoints K (pub s v) v.reading.packet.source.opening ms full z)
    (ev : Stage.TerminalEvidence K (pub s v)
      (lastState (pub s v) v.reading.packet.source.opening ms) full z b)

include ok cp ev in
theorem suffix_eq
    (i : Timeline.Stage) (y : Coupling.Y) (same : ∀ j, j < i → v.reading.opening j = y j) :
    suffix d a s v.reading.packet v.reading.fields i y =
      Short.masked (request 507 (pages d a s v) (stage i)) v.e v.t := by
  let x := v.reading.packet
  let u := v.reading.fields
  let proof := x.source.opening
  let digest := (base s x u y).digest
  let p := PartialReplay.other (pub s v) y digest
  have changePub : base s v.reading.packet v.reading.fields y = p := by
    simp only [p, digest, x, u, pub, base, Replay.Public.withDigest, PartialReplay.other]
  have lo : 71 ≤ stage i := Nat.le_add_right _ _
  have hi : stage i < 507 := by unfold stage; omega
  have initial : (pub s v).sponge = Timeline.sponge v.reading.opening := rfl
  have agree : ∀ j, stage j < stage i → v.reading.opening j = y j :=
    fun j lt => same j (Nat.lt_of_add_lt_add_left lt)
  have parsed : Short.messages p proof = ms :=
    (messages_other (pub s v) proof y digest).trans (Short.replay_values cp).1
  unfold suffix
  rw [changePub]
  dsimp only
  apply Short.masked_congr _ _ _ hi.le
  · intro j le
    have valid := le.trans_lt hi
    rw [page d a s v valid.le]
    by_cases early : j < 71
    · rw [priorSlot, ite_eq_left early, head_eq s v early]
    have start := Nat.le_of_not_lt early
    let src : Stage.Source K := ⟨foldState (pub s v) proof ms, lastState (pub s v) proof ms,
      row x u, b, z⟩
    have data : (slot s v j).data = Stage.pages src j :=
      Short.hidden_pages ok.2.2 cp ev (row x u) j
    refine Eq.trans ?_ (erase_slot (signals d a x) (slot s v j) src valid data)
    have cells : (if j = 71 then Extract.cellsOf [] 71 else CausalCells.prefixCells K p proof ms j) =
        globalCells K [] (pub s v) proof ms j := by
      split
      · subst j
        exact (PartialReplay.first K _ _ _).symm
      · exact PartialReplay.cells cp initial lo hi agree digest (by omega) le
    rw [priorSlot, ite_eq_right early]
    dsimp only
    rw [parsed, cells, PartialReplay.pages cp initial lo hi agree digest (row x u) blank le,
      PartialReplay.nonce cp initial lo hi agree digest le]
    simp only [slot, ite_eq_left start, dite_eq_right early, (Short.replay_values cp).1]
    rfl
  · intro le
    unfold tailTag
    rw [parsed, PartialReplay.eDigest cp initial lo hi agree digest le]
    exact (digest_tags ev).1
  · intro le
    unfold tailTag
    rw [parsed, PartialReplay.tDigest cp initial lo hi agree digest le]
    exact (digest_tags ev).2

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.suffix_eq
