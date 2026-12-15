import K30RomPacket

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 190000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Pin

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC Exec.IVC.Lane Live
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

noncomputable section

abbrev Digest := { bytes : List UInt8 // bytes.length = 32 }

variable (a : Application) (seed : List UInt8)

def pin (ω : Gate.Advice a seed) : Digest :=
  ⟨(a.lane seed).xof.digest (Start.acc a seed ω), by
    rw [LaneIVC.xof, laneHash, Circuit.length_bytesOfElems, length_hash]⟩

def challenge (d : Digest) (fresh : (a.lane seed).types.Fresh) (msg : Point.Round a seed) :
    Fq2 Params.v1Modulus 2 :=
  let X := a.lane seed
  let st : LaneStatement Params.v1Modulus 2 64 17 6 19 4 3 1 X.dk.cs.w :=
    ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), 1, laneInitAcc, fresh.1, fresh.2⟩
  let H := X.xof.toFS.oracle
  let before := LaneGammaFork.before { X.xof with digest := fun _ => d.val } st
  let tr := (before.squeeze H "sum/gamma" kindE 1 16).2
  sampleE Params.v1Modulus 2 ((tr.absorb "sum/round" (encodeRound msg)).squeeze H "sum/r" kindE 1 16).1

abbrev Check (Root Proof Link : Type) :=
  Fresh.Key → Fresh.Image → Fresh.PCS.Roots Root Link → Fresh.F → Fresh.Values → Proof × Proof → Bool

variable {Root Proof Link : Type}

def inspect (d : Digest) (check : Check Root Proof Link) (scope : Fresh.Scope)
    (h : Gate.Table Root Proof Link) (terminal : (a.lane seed).types.Running)
    (x : Gate.Extra a seed Root Proof Link) : Prop :=
  let V := Fresh.target a seed x.fresh
  let ps := Fresh.points V x.receipt
  terminal.r 0 = challenge a seed d x.fresh x.msg ∧
    (Function.Injective (Fresh.point ∘ ps) ∧ ∀ i,
      ((decide ((ps i).1.2.1 = scope) && check (Fresh.key a seed) V (ps i).1.2.2
        (Fresh.point (ps i)) (Fresh.values (ps i)) (ps i).2.2.2) = true ∧
      Fresh.rangeCheck (Fresh.point (ps i)) (Fresh.values (ps i)))) ∧
    Fresh.paid h V x.receipt

theorem check_iff (ω : Gate.Advice a seed) (P : Fresh.PCS.Commitment Root Proof Link)
    (scope : Fresh.Scope) (h : Gate.Table Root Proof Link) (terminal : (a.lane seed).types.Running)
    (x : Gate.Extra a seed Root Proof Link) :
    Gate.check a seed ω P scope h terminal x ↔ Gate.registered a seed ω ∧
      inspect a seed (pin a seed ω) (Fresh.PCS.test P).check scope h terminal x := by
  simp only [Gate.check, Gate.Frame.value, Gate.latest, Point.challenge, inspect, challenge,
    LaneGammaFork.before, LaneHash.toFS, laneStatementTranscript, laneStatementAbsorbs, pin, Fresh.admissible,
    Fresh.eligible, Fresh.valid, Fresh.scopedTest, Fresh.points]
  rfl

variable (b : Setup) (s : Seed) (h : Gate.Table Root Proof Link)

def cached (digests : Fin 4 → Digest) (checks : Fin 4 → Check Root Proof Link)
    (supply : Supply) (packet : Packet b Root Proof Link s) (test : Serialized.Test)
    (fs : Serialized.Oracle b s) (hash : Compact.Hash) : Prop :=
  Serialized.observed b (fun i u v => test i u v ∧ ∀ c,
    inspect (b.programs.app c) (List.ofFn s) (digests c) (checks c) (s,c) h
      ((Filter.state b s v.packet).names c).running (packet.2 c)) s supply
    ((Compact.verify (Serialized.config b s supply) packet.1).eval fs hash)

theorem verifier_iff (reg : Registry b Root Proof Link)
    (ok : ∀ c, Gate.registered (b.programs.app c) (List.ofFn s) (reg.first c))
    (supply : Supply) (packet : Packet b Root Proof Link s) (test : Serialized.Test)
    (fs : Serialized.Oracle b s) (hash : Compact.Hash) :
    Rom.verifier b reg s h supply packet test fs hash ↔
      cached b s h (fun c => pin (b.programs.app c) (List.ofFn s) (reg.first c))
        (fun c => (Fresh.PCS.test (reg.commitment s c)).check) supply packet test fs hash := by
  unfold Rom.verifier cached
  cases (Compact.verify (Serialized.config b s supply) packet.1).eval fs hash with
  | none => exact Iff.rfl
  | some v =>
    refine and_congr_right fun _ => and_congr_right fun _ => forall_congr' fun c => ?_
    exact (check_iff _ _ _ _ _ _ _ _).trans (and_iff_right (ok c))

end
end ProtogaLattice.Akita.K30.Change.Rom.Pin

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.Digest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.pin
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.challenge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.Check
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.inspect
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.check_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.cached
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Pin.verifier_iff
