import Fresh24NativePool
import Fresh24Framing

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.NativeDrawRun
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def nativeStep (pub : Public) (proof : ByteArray) (ms : Array Message) (i : Nat) : Op → ReplayM Unit
  | .challenge key count => do
      let some width := NativeWidths.returns[count]? | throw (.noWork i key.site)
      let some values := NativePool.decode (← squeeze width) count | throw (.noWork i key.site)
      record key values
      modify fun s => { s with derived := { s.derived with
        challenges := s.derived.challenges.push (key, values) } }
  | op => Framing.framedStep pub proof ms i op

def nativeRun (pub : Public) (proof : ByteArray) (ms : Array Message) :
    List (Op × Nat) → Replayer → Except Stop Unit × Replayer
  | [], s => (.ok (), s)
  | (op,i) :: tail, s =>
    match ((nativeStep pub proof ms i op).run).run s with
    | (.ok _, next) => nativeRun pub proof ms tail next
    | (.error stop, next) => (.error stop, next)

variable {pub : Public} {zMax rice : Nat}
variable (generated : script (layout24 zMax rice) pub.plan = .ok pub.ops)
variable (proof : ByteArray) (ms : Array Message)

include generated

private theorem challenge_agreement {key : Key} {count : Nat}
    (present : Op.challenge key count ∈ pub.ops.toList) (i : Nat) (s : Replayer)
    (ran : (((nativeStep pub proof ms i (.challenge key count)).run).run s).1 = .ok ()) :
    ((nativeStep pub proof ms i (.challenge key count)).run).run s =
      ((Framing.framedStep pub proof ms i (.challenge key count)).run).run s := by
  simp only [nativeStep, NativeWidths.all_field_widths generated present,
    Framing.framedStep, step, run_bind, run_squeeze, NativePool.schedule_decode generated present]
    at ran ⊢
  by_cases size : (s.sponge.squeeze (poolBytes (2 * count))).1.size = poolBytes (2 * count)
  · simp only [size, ite_true]
    cases decodePool (s.sponge.squeeze (poolBytes (2 * count))).1 count <;> rfl
  · simp only [size, ite_false, run_throw] at ran
    cases ran

attribute [local irreducible] step Framing.framedStep

theorem step_agreement {op : Op} (present : op ∈ pub.ops.toList) (i : Nat) (s : Replayer)
    (ran : (((nativeStep pub proof ms i op).run).run s).1 = .ok ()) :
    ((nativeStep pub proof ms i op).run).run s = ((Framing.framedStep pub proof ms i op).run).run s := by
  cases op <;> first | rfl | exact challenge_agreement generated proof ms present i s ran

/-- Any successful list of registered operations reaches the same state with native framing. -/
theorem framed_agreement (xs : List (Op × Nat)) (s : Replayer)
    (registered : ∀ x ∈ xs, x.1 ∈ pub.ops.toList)
    (ran : (nativeRun pub proof ms xs s).1 = .ok ()) :
    nativeRun pub proof ms xs s = Framing.framedRun pub proof ms xs s := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨op,i⟩ := x
    rw [nativeRun] at ran ⊢
    rw [Framing.framedRun]
    cases one : ((nativeStep pub proof ms i op).run).run s with
    | mk result next =>
      rw [one] at ran
      cases result with
      | error stop => cases ran
      | ok u =>
        cases u
        have eq := step_agreement generated proof ms (registered (op,i) List.mem_cons_self)
          i s (by rw [one])
        rw [← eq, one]
        exact ih next (fun x hx => registered x (List.mem_cons_of_mem _ hx)) ran

omit generated in
theorem take_ok (xs : List (Op × Nat)) (s : Replayer) (n : Nat)
    (ran : (nativeRun pub proof ms xs s).1 = .ok ()) :
    (nativeRun pub proof ms (xs.take n) s).1 = .ok () := by
  induction xs generalizing n s with
  | nil => simp [nativeRun]
  | cons x xs ih =>
    obtain ⟨op,i⟩ := x
    cases n with
    | zero => rfl
    | succ n =>
      simp only [List.take_succ_cons, nativeRun] at ran ⊢
      cases one : ((nativeStep pub proof ms i op).run).run s with
      | mk result next =>
        rw [one] at ran
        cases result with
        | error stop => cases ran
        | ok _ => exact ih next n ran

omit generated in
private theorem registered (x : Op × Nat) (hx : x ∈ pub.ops.zipIdx.toList) :
    x.1 ∈ pub.ops.toList := by
  obtain ⟨i,hi,rfl⟩ := List.mem_iff_getElem.mp hx
  simp

theorem prefix_framed (s : Replayer) (cut : Nat)
    (ran : (nativeRun pub proof ms (pub.ops.zipIdx.toList.take cut) s).1 = .ok ()) :
    nativeRun pub proof ms (pub.ops.zipIdx.toList.take cut) s =
      Framing.framedRun pub proof ms (pub.ops.zipIdx.toList.take cut) s :=
  framed_agreement generated proof ms _ s (fun x hx => registered x (List.mem_of_mem_take hx)) ran

/-- A successful prefix before the bounded payload has the same complete duplex state and
query history, irrespective of the outcome of later operations. -/
theorem prefix_agreement_of_ok (s : Replayer) (cut : Nat) (beforePayload : cut ≤ 1576)
    (ran : (nativeRun pub proof ms (pub.ops.zipIdx.toList.take cut) s).1 = .ok ()) :
    nativeRun pub proof ms (pub.ops.zipIdx.toList.take cut) s =
      runFrom pub proof ms (pub.ops.zipIdx.toList.take cut) s :=
  (prefix_framed generated proof ms s cut ran).trans
    (Framing.before_payload generated proof ms cut beforePayload s)

theorem prefix_agreement (s : Replayer) (cut : Nat) (beforePayload : cut ≤ 1576)
    (ran : (nativeRun pub proof ms pub.ops.zipIdx.toList s).1 = .ok ()) :
    nativeRun pub proof ms (pub.ops.zipIdx.toList.take cut) s =
      runFrom pub proof ms (pub.ops.zipIdx.toList.take cut) s :=
  prefix_agreement_of_ok generated proof ms s cut beforePayload (take_ok proof ms _ s cut ran)

theorem result (s : Replayer)
    (ran : (nativeRun pub proof ms pub.ops.zipIdx.toList s).1 = .ok ()) :
    let a := nativeRun pub proof ms pub.ops.zipIdx.toList s
    let b := runFrom pub proof ms pub.ops.zipIdx.toList s
    a.1 = b.1 ∧ a.2.derived = b.2.derived := by
  dsimp only
  rw [framed_agreement generated proof ms _ s registered ran]
  exact Framing.result generated proof ms s

/-- Every successful registered run makes the same squeeze queries, in order, with the same
pre-query absorption/squeeze history and requested width. -/
theorem squeeze_addresses_eq (s : Replayer)
    (ran : (nativeRun pub proof ms pub.ops.zipIdx.toList s).1 = .ok ()) :
    Framing.squeezeAddresses (nativeRun pub proof ms pub.ops.zipIdx.toList s).2.sponge.events =
      Framing.squeezeAddresses (runFrom pub proof ms pub.ops.zipIdx.toList s).2.sponge.events := by
  rw [framed_agreement generated proof ms _ s registered ran]
  exact Framing.squeeze_addresses_eq generated proof ms s

theorem verdict_eq (checks : Array Message → Verdict)
    (ran : (nativeRun pub proof ms pub.ops.zipIdx.toList (channelStart pub)).1 = .ok ()) :
    verdictOf (match (nativeRun pub proof ms pub.ops.zipIdx.toList (channelStart pub)).1 with
        | .ok () => none | .error stop => some stop) checks ms =
      verdict pub pub.ops proof checks ms := by
  rw [framed_agreement generated proof ms _ _ registered ran]
  exact Framing.verdict_eq generated proof ms checks

#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.step_agreement
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.framed_agreement
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.prefix_agreement
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.squeeze_addresses_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.result
#audit_axioms ProtogaLattice.Akita.Fresh24.NativeDrawRun.verdict_eq
end ProtogaLattice.Akita.Fresh24.NativeDrawRun
