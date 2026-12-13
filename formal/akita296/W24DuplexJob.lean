import W24DuplexRead
import W24ShortSuffix

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open Replayer
open Short (Job Point masked current mapKey erase page)
open W24Link
open W24Link.Work.Law (Stage stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

section
variable (pub : Public) (proof : ByteArray)

private theorem record_sponge (ms : Array Message) (d : Duplex)
    (ops : List (Op × ℕ)) (s : Replayer) :
    record (pub.withSponge d) proof ms ops s = record pub proof ms ops s := by
  induction ops generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [record, step_withSponge, ih]

def tape : Coupling.Y :=
  let body := pub.sealed
  let bs := record body proof (Raw.Input.messages body proof) body.ops.zipIdx.toList
    (channelStart (body.withSponge Duplex.empty))
  Timeline.capture (fun i => bs[i]?.getD ByteArray.empty)

private theorem concrete (p : Public) :
    (channelStart (p.withSponge Duplex.empty)).sponge.ideal = none := by
  simp only [channelStart, channel, Duplex.absorb_ideal, Public.withSponge]
  rfl

private theorem initial (p : Public) (y : Coupling.Y) :
    let q := channelStart (p.withSponge (Timeline.sponge y))
    q.sponge.ideal = some (Timeline.answer y) ∧ Timeline.count q.sponge.events = 0 := by
  simp only [channelStart, channel, Duplex.absorb_events, Timeline.count,
    Duplex.absorb_ideal, Public.withSponge]
  exact ⟨rfl, rfl⟩

theorem tape_agrees {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice) :
    Agree (pub.withSponge (Timeline.sponge (tape pub proof))) proof := by
  intro _ ops scripted ms rest decoded
  let p := pub.sealed
  let y := tape pub proof
  have script_eq : script p.layout p.plan = .ok ops := scripted
  have eq : p.ops = ops := by rw [Public.ops, script_eq]
  subst ops
  have msgs : Raw.Input.messages p proof = ms := by
    rw [Raw.Input.messages, decoded]
  have shape : p.layout = layout24 zMax rice := layout
  have yes := initial p y
  change Along (p.withSponge (Timeline.sponge y)) proof ms p.ops.zipIdx.toList
    (channelStart (p.withSponge Duplex.empty)) (channelStart (p.withSponge (Timeline.sponge y)))
  refine record_along _ _ _ _ _ _ y (concrete p) ?_ yes.1 ?_
  · rw [Timeline.script_zip]
    exact Timeline.workPositive shape script_eq
  · rw [record_sponge, yes.2]
    simp only [Nat.zero_add]
    have sizes := record_sizes p proof ms p.ops.zipIdx.toList _ (concrete p)
    rw [Timeline.script_zip] at sizes
    have replay := Timeline.recorded shape script_eq _ sizes
    unfold y tape
    change ∀ n b, _ → Timeline.atIndex (Timeline.capture (fun i =>
      (record p proof (Raw.Input.messages p proof) p.ops.zipIdx.toList
       (channelStart (p.withSponge Duplex.empty)))[i]?.getD ByteArray.empty)) n = b
    rw [msgs]
    exact replay

end

variable {Id : Type}

def response (p : Point Id) : Coupling.Y := answers (current p.base).requests

theorem response_masked (sub : Factored.Small.Submission Id) (i : Stage) (e t : Short.DigestValue) :
    response (masked (request sub (stage i)) e t) = answers (sub.pages (stage i)).requests := by
  have high : stage i ≤ 568 := by unfold stage; omega
  change answers (current (mapKey erase (request sub (stage i)))).requests = _
  rw [current, Short.mapKey_length, Short.page_mapKey _ _ le_rfl]
  change answers (current (Pages.request 568 sub.pages (stage i))).requests = _
  rw [Short.current_request _ high]

variable (x : Job Id) (digest : ByteArray → ByteArray)

theorem response_suffix (i : Stage) (u : Coupling.Y) :
    let pub := (x.publicFor Keccak.sha3_256 u).sealed
    let qs := inputs pub x.proof (Raw.Input.messages pub x.proof)
    response (x.suffix digest i u) = answers (block qs i) := by
  have lower : ¬stage i < 75 := by unfold stage; omega
  simp only [Job.suffix, response_masked, Job.pending, ite_eq_right lower, at_stage]
  rfl

theorem agrees (y : Coupling.Y)
    (read : ∀ i : Stage, ∃ u, y i = response (x.suffix digest i u) i) :
    Agree (x.publicFor Keccak.sha3_256 y) x.proof := by
  intro shaped ops scripted
  let plain := (x.publicFor Keccak.sha3_256 y).withSponge Duplex.empty
  let p := plain.sealed
  have script_eq : script p.layout p.plan = .ok ops := scripted
  have ran : script p.layout p.plan = .ok p.ops := by
    rw [Public.ops, script_eq]
  have shape : p.layout = layout24 x.plan.zMax x.plan.rice := rfl
  have equal : y = tape plain x.proof := by
    funext i
    obtain ⟨u, same⟩ := read i
    rw [same, response_suffix]
    exact answers_record p x.proof (Raw.Input.messages p x.proof) i shape ran rfl
  have yes := tape_agrees plain x.proof (zMax := x.plan.zMax) (rice := x.plan.rice) rfl
  rw [← equal] at yes
  exact yes shaped ops scripted

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.response_masked
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.response_suffix
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.agrees
