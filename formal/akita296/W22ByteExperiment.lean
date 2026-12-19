import W22ByteHeader
import W22SubmittedLoss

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

open Ledger
open W22.BodyCodec (reader)
open Fresh24.Factored.Small.Ideal.Pages (request)
attribute [local instance low] Classical.propDecidable

variable (d : Authorized.Setup)
local notation "reg" => registry d

abbrev Producers (Tape : Type) := Submitted.Experiments d Tape Short.Block ByteArray
abbrev Test := Seed → W22.Supply → Result → Prop

variable {Tape : Type} (p : Producers d Tape)

def Bounded : Prop := ∀ a s z, (p a s z).Bound (2^20) (2^20)

def run : Submitted.Experiments d Tape Short.Block (Option Result) :=
  fun a s z => Short.check (config d a s) (p a s z)

theorem bound (lim : Bounded d p) : Submitted.Bounded d (run d p) :=
  fun a s z => Short.check_bound (config d a s) (lim a s z)

def project : Submitted.Mask d Short.Block := fun _ => Short.project

theorem fibres : Submitted.Fibres d (project d) :=
  fun _ key value => Short.project_fibres key value

def present (pad : Padding reg BodyCodec.width) : Submitted.Output d (Option Result) :=
  fun a s v => match v with
  | none => pad a none
  | some result => typed d a s result

def observed (test : Test) : Submitted.Bad (Option Result) :=
  fun a s v => ∃ r, v = some r ∧ Accepted d a s r ∧ test a s r

def falseOutput : Test :=
  fun a _ v => ¬∃ w, Realizes reg schedule
    (directOutput reg a (DirectReplay.output d a v.reading.packet.source.packet.output)) w

def family (pad : Padding reg BodyCodec.width) :=
  Submitted.family d (run d p) (project d) (present d pad)

def probability [Fintype Tape] [Nonempty Tape] (test : Test) :=
  Submitted.mean d (run d p) (observed d test)

theorem original (a : Seed) (s : W22.Supply) (z : Tape)
    (fs : Short.Oracle ((reg).direct a)) (hash : Short.Hash) {v : Result}
    (found : (run d p a s z).eval fs hash = some v) :
    ((p a s z).eval fs hash).data.toList =
      Transaction.encode v.reading.packet.source.packet.encode ∧
    v.reading = (Short.inspect (config d a s) v.reading.packet).run fs ∧
    v.queried (config d a s) hash := by
  obtain ⟨parsedOK, rest⟩ := Short.original (config d a s) (p a s z) fs hash found
  exact ⟨(Transaction.reads (parsed parsedOK).1).1, rest⟩

variable {d} {a : Seed} {s : W22.Supply} {v : Result} {ms : Array Message} {full : Array Fq}
  {z : Array ℤ} {b : Last}
  (ok : Accepted d a s v)
  (cp : Checkpoints K (pub s v) v.reading.packet.source.opening ms full z)
  (ev : Stage.TerminalEvidence K (pub s v)
    (lastState (pub s v) v.reading.packet.source.opening ms) full z b)

include ok cp ev in
theorem hidden_at {j : ℕ} (hi : j < 507) :
    (506 ≤ j → Short.eOf (pages d a s v j) = (v.reading.blocks (config d a s)).1) ∧
    (413 ≤ j → Short.tOf (pages d a s v j) = (v.reading.blocks (config d a s)).2) := by
  let src : Stage.Source K :=
    ⟨foldState (pub s v) v.reading.packet.source.opening ms,
      lastState (pub s v) v.reading.packet.source.opening ms,
      row v.reading.packet v.reading.fields, b, z⟩
  have data : (pages d a s v j).2.data = Stage.pages src j := by
    rw [page d a s v hi.le]
    exact Short.hidden_pages ok.2.2 cp ev _ _
  have same : v.reading.blocks (config d a s) =
      (b.e, fun i : Fin W22.terminal.innerRank => b.t i) := queried_blocks ok cp ev
  rw [same]
  exact ⟨fun h => Short.eOf_pages (w := pages d a s v j) (src := src) data h,
    fun h => Short.tOf_pages (w := pages d a s v j) (src := src) data h⟩

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.bound
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.fibres
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.original
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.hidden_at
