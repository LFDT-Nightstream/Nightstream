import W22BytePacket
import W22PartialReplay
import W22MaskedPages
import W22ShortAnswers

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
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Fresh24.Factored.Small.Ideal.Pages (request)
open Native.Timeline (stage)

def blank : Last := ⟨0, fun _ => 0⟩

def emptyStage : Stage.Source K :=
  let empty : Replayer := ⟨.empty, 0, {}, {}, {}, {}⟩
  ⟨fun _ => empty, empty, Fresh24.W24Link.blank K, blank, #[]⟩

def row (x : Packet) (u : PrefixLaw.Y) :=
  Stage.rootRow (List.ofFn (PrefixLaw.decode u).main) x.source.file.witnessValue

def rootCommit (x : Packet) := Stage.rootPayload ⟨x.source.file.witnessCommitment.val.2.val.toArray⟩

def signals (d : Authorized.Setup) (a : Seed) (x : Packet) :=
  W22.Public.words ((registry d).direct a) (DirectReplay.output d a x.source.packet.output)
    (DirectReplay.input d a x.source.file)

def earlyBody (x : Packet) (u : PrefixLaw.Y) (j : Fin 71) :=
  BodyCodec.pack ⟨PrefixLaw.cells x.source.file x.source.rounds u j, 0⟩

def headSlot (x : Packet) (u : PrefixLaw.Y) (k : ℕ) : W22.Public.Slot BodyCodec.width :=
  ⟨rootCommit x, 0, 0, Stage.pages emptyStage k, earlyBody x u (if h : k < 71 then ⟨k, h⟩ else 0)⟩

def source (s : W22.Supply) (v : Result) : Stage.Source K :=
  let p := pub s v
  let proof := v.reading.packet.source.opening
  ⟨foldState p proof (Short.messages p proof), Short.before p proof,
    row v.reading.packet v.reading.fields, Short.hidden p proof, Short.response p proof⟩

def slot (s : W22.Supply) (v : Result) (k : ℕ) : W22.Public.Slot BodyCodec.width :=
  let x := v.reading.packet
  let u := v.reading.fields
  let p := pub s v
  let proof := x.source.opening
  let ms := Short.messages p proof
  ⟨rootCommit x, if 71 ≤ k then (PrefixLaw.decode u).main else 0,
    if 71 ≤ k then x.source.file.witnessValue else 0,
    Stage.pages (source s v) k,
    if h : k < 71 then earlyBody x u ⟨k, h⟩
    else BodyCodec.pack ⟨globalCells K [] p proof ms k, Stage.nonce32 p proof ms k⟩⟩

def typed (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (v : Result) :
    W22.Public.Proof ((registry d).direct a) BodyCodec.width :=
  ⟨DirectReplay.output d a v.reading.packet.source.packet.output,
    DirectReplay.input d a v.reading.packet.source.file, fun i => slot s v i.val⟩

def pages (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (v : Result) :=
  W22.Public.stream ((registry d).direct a) (typed d a s v)

theorem page (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (v : Result)
    {k : ℕ} (hi : k ≤ 507) :
    pages d a s v k = (signals d a v.reading.packet, slot s v k) := by
  refine Prod.ext ?_ ?_
  · rfl
  · exact W22.Public.readback ((registry d).direct a) (typed d a s v) ⟨k, Nat.lt_succ_of_le hi⟩

def priorSlot (p : Replay.Public) (x : Packet) (u : PrefixLaw.Y) (k : ℕ) : W22.Public.Slot BodyCodec.width :=
  if k < 71 then headSlot x u k
  else
    let proof := x.source.opening
    let ms := Short.messages p proof
    let cells := if k = 71 then Extract.cellsOf [] 71 else CausalCells.prefixCells K p proof ms k
    ⟨rootCommit x, (PrefixLaw.decode u).main, x.source.file.witnessValue,
      Stage.localPages p proof ms (row x u) blank k, BodyCodec.pack ⟨cells, Stage.nonce32 p proof ms k⟩⟩

def header (d : Authorized.Setup) (a : Seed) (x : Packet) (i : Fin 71) (u : PrefixLaw.Y) :=
  Short.masked (request 507 (fun j => (signals d a x, headSlot x u j)) i.val) 0 0

def tailTag (p : Replay.Public) (x : Packet) (k : ℕ) :=
  Replayer.terminalMessagesIn
    (Stage.localLast p x.source.opening (Short.messages p x.source.opening) k) 6

def suffix (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (x : Packet) (u : PrefixLaw.Y)
    (i : Timeline.Stage) (y : Coupling.Y) :=
  let p := base s x u y
  Short.masked (request 507 (fun j => (signals d a x, priorSlot p x u j)) (stage i))
    (digestTag (tailTag p x 506).eDigest) (digestTag (tailTag p x 413).tDigest)

def config (d : Authorized.Setup) (a : Seed) (s : W22.Supply) :
    Short.Config ((registry d).direct a) Packet :=
  ⟨parse d a, header d a, suffix d a s, blocks s⟩

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.page
