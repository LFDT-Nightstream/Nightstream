import W22Opening
import W22Checkpoint
import W24OpeningSuffixCost
import W24Witness

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Exec
open Fresh24.W24.Opening (afterPrefix opens_original)
open Fresh24.Starstream (finalWire)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section
attribute [local instance low] Classical.propDecidable

abbrev Prover (Wire : Type) := Fresh24.W24.Prover Wire Coord 507
abbrev Coins (Wire : Type) (budget : ℕ) := Fresh24.W24.Coins Wire Coord 507 budget

structure Format (Wire : Type) where
  read : Reader Wire
  registered : Wire → Early.Descriptor
  shape : ∀ w, Early.Shape (registered w)
  data : Wire → Data E
  payload : Wire → (g : Fin 1) → (root.shape g).Payload
  point : Wire → Fin 1 → List E
  value : Wire → Fin 1 → E

namespace Format

variable {Wire : Type} {b : ℕ} (f : Format Wire) (s : Supply)

structure Accept (path : Path E Wire) : Prop where
  presented : Early.PresentedPrefix f.read f.registered f.value f.point path
  bound : f.payload (path.wire 71) = f.payload (path.wire 0)
  checked : Checks s f.read f.data f.payload f.value f.point path

def Accepted (w : ℕ → Wire) (table : Address Wire 507 → Option Coord → Slot) : Prop :=
  f.Accept s ((transcript 507 (f.Accept s)).final (.done w) table)

noncomputable def opening := engine s f.read f.data f.payload f.value f.point (f.Accept s) fun _ ok => ok.checked

noncomputable def body :=
  let tail := (f.opening s).body
  (Early.segment f.read f.registered).over (f.Accept s) tail
    (fun cert => Batch.tablesOf (tail.witness cert) 0)
    (fun x y => Sum.inl (Batch.collide (keys s) (Batch.OpenKey.ofSetup s root) _
      (tail.witness x) (tail.witness y)))
    (Early.RegisteredWitness f.registered (keys s) f.payload)

theorem suffix :
    Tier.Suffix (f.Accept s) 0 (Early.RegisteredWitness f.registered (keys s) f.payload)
      (f.body s) (71 * (32 / (Fintype.card E : ℝ)) + towerError E) 226 71217709056 :=
  Early.suffix f.read f.registered (Batch.OpenKey.ofSetup s root) Sum.inl
    f.shape (by rw [Fintype.card_fin]; decide) (by decide)
    (fun _ ok => ok.bound) (fun _ ok => ok.presented)
    (fun z hit => (congrFun (f.opening s).binding (.inl z)).mpr hit)
    (f.opening s).suffix

theorem locality : Fresh24.W24.Meter.Local (f.body s) :=
  Fresh24.W24.Meter.segment_local (f.opening s).localRule

noncomputable def tape (budget : ℕ) :
    Tape (Address Wire 507) (Option Coord) Slot budget 507 ≃
    Tape (Address Wire 507) (Option Coord) Slot budget (f.body s).protocol.stages :=
  Equiv.cast (congrArg (Tape (Address Wire 507) (Option Coord) Slot budget)
    (congrArg Protocol.stages (f.suffix s).protocol).symm)

variable (p : Prover Wire)

noncomputable def output (coins : Coins Wire b) :=
  NightstreamFPrime.Spec.Checkpoint.extract (afterPrefix (f.body s) 0) p b coins.1
    (f.tape s b coins.2)

noncomputable def runs (coins : Coins Wire b) : ℕ :=
  extractRuns (afterPrefix (f.body s) 0) p b coins.1 (f.tape s b coins.2)

noncomputable def solve (coins : Coins Wire b) : Option (Fresh24.W24.Located s views) :=
  (f.output s p coins).bind fun z => z.getRight?.bind (report s)

noncomputable def openingOf (coins : Coins Wire b) : Option root.Weak :=
  (f.output s p coins).bind fun z => z.getLeft?.bind (f.body s).witness

noncomputable def recover (coins : Coins Wire b) : Table := Batch.tablesOf (f.openingOf s p coins) 0

def Good (coins : Coins Wire b) : Prop :=
  Decommits (keys s) (fun _ => 51) (fun _ => True) (f.payload (p.run coins.1 0))
    (f.openingOf s p coins) ∧
  Early.ClearedRows (f.registered (p.run coins.1 0)) (f.recover s p coins)

def Skipped (coins : Coins Wire b) : Prop :=
  f.Accepted s (p.run coins.1) coins.1 ∧ f.output s p coins = none

theorem result (coins : Coins Wire b) (out) (got : f.output s p coins = some out) :
    f.Accepted s (p.run coins.1) coins.1 ∧
    (f.Good s p coins ∨ (f.solve s p coins).isSome) := by
  obtain ⟨passed, cert⟩ := opens_original (f.suffix s) (Nat.zero_le _) p b coins.1
    (f.tape s b coins.2) out got
  rw [(f.suffix s).protocol] at passed cert
  refine ⟨passed, ?_⟩
  rcases out with y | z
  · left
    let protocol := transcript 507 (f.Accept s)
    have cut := protocol.cut_input p coins.1 (level := 0) (deep := 507) (Nat.zero_le _) le_rfl
    have same : protocol.input p coins.1 0 = (protocol.final p coins.1).take 0 :=
      (transcript_cut cut).2
    have wire : (protocol.final p coins.1).wire 0 = p.run coins.1 0 :=
      finalWire (f.Accept s) (p.run coins.1) coins.1 0 (Nat.zero_le _)
    simp only [Sum.elim_inl, Early.RegisteredWitness] at cert
    rw [same, Prefix.wire_take le_rfl, wire] at cert
    simpa only [Good, recover, openingOf, got, Option.bind_some, Sum.getLeft?] using cert
  · right
    have held := (congrFun (f.opening s).binding z).mp cert
    simpa only [solve, got, Option.bind_some, Sum.getRight?] using (report_iff s z).mpr held

end Format
end
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.Format.Accept
#audit_axioms ProtogaLattice.Akita.W22.Format.Accepted
#audit_axioms ProtogaLattice.Akita.W22.Format.suffix
#audit_axioms ProtogaLattice.Akita.W22.Format.locality
#audit_axioms ProtogaLattice.Akita.W22.Format.result
