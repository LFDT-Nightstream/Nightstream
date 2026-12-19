import W24ShortVerifier

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal W24Link
open Replay.Simulate
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] compact masked resolve Bytes.array

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita.Extract (cellsOf)
open Raw.Input (response completeLog)

/-- A single DR-034 opening after all 75 application draws, including
the path used to address the first Akita request. -/
structure Job (Id : Type) where
  entry : Id
  raw : ByteArray
  witness : ByteArray
  proof : ByteArray
  point : Fin 24 → K
  value : K
  early : List Move
  plan : Schedule
  session : Fin 4 → Zq

namespace Job
variable (x : Job Id) (digest : ByteArray → ByteArray) (y : Coupling.Y)

def payload : Starstream.Payload := fun i =>
  payloadOf (root.shape i).chain _ _ (commitmentRows x.witness (payloadCoefficients (root.shape i)))

def row : W24Link.Row K 3 7 7 7 := CanonicalData.unpack (List.ofFn x.point, x.value)

theorem row_result : x.row.result = (List.ofFn x.point, x.value) :=
  CanonicalData.unpack_result _ (by simp)

def publicFor : Public :=
  { layout := layout24 x.plan.zMax x.plan.rice
    plan := x.plan.plan
    session := sessionBytes x.session
    descriptor := x.plan.descriptor
    groups := #[openingGroup x.witness (List.ofFn x.point) x.value]
    slot := offloadSlot
    setupRows := verifierRows
    seed := Replay.Setup.sampleSeed
    root := x.plan.root
    sponge := Timeline.sponge y
    digest := digest }

def assemble (pub : Public) (ms : Array Replay.Message) (log : Log) (z : Array ℤ) : Submission Id where
  raw := x.raw
  pages k :=
    ⟨((x.entry, x.payload), CanonicalData.fromLog pub x.proof ms log z x.row k),
      Canonical.cells K x.early pub x.proof ms k, CanonicalData.nonce32 pub x.proof ms k,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms k⟩

def restored : Submission Id :=
  let pub := (x.publicFor digest y).sealed
  let ms := messages pub x.proof
  x.assemble pub ms (completeLog pub x.proof) (response pub x.proof ms)

def initialPages : Submission Id where
  raw := x.raw
  pages k := ⟨((x.entry, x.payload), CanonicalData.initial (blank K)), cellsOf x.early k, 0, fun _ => none⟩

def pending (log : Log) : Submission Id where
  raw := x.raw
  pages k :=
    if k < 75 then x.initialPages.pages k
    else
      let pub := (x.publicFor digest y).sealed
      let ms := messages pub x.proof
      ⟨((x.entry, x.payload), CanonicalData.fromLog pub x.proof ms log #[] x.row k),
        Raw.nextCells x.early pub x.proof ms k, CanonicalData.nonce32 pub x.proof ms k,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms k⟩

def blocks :=
  let pub := (x.publicFor digest y).sealed
  inputs pub (before pub x.proof (messages pub x.proof)) (fullSetup pub)

def suffix (i : Stage) (u : Coupling.Y) : Point Id :=
  let pub := (x.publicFor digest u).sealed
  let ms := messages pub x.proof
  let e := (terminalMessagesIn (atStage pub x.proof ms 492) 6).eDigest
  let t := (terminalMessagesIn (atStage pub x.proof ms 399) 6).tDigest
  masked (request (x.pending digest u []) (stage i)) (tag e) (tag t)

def replies (e t : DigestValue) (input : ByteArray) := Bytes.array (if input.size = 544 then e else t)

theorem restore_eq {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ}
    (cp : Checkpoints K (x.publicFor digest y).sealed x.proof ms full z) :
    let pub := (x.publicFor digest y).sealed
    x.restored digest y = x.assemble pub ms (completion pub (before pub x.proof ms) full) z := by
  have seen : messages (x.publicFor digest y).sealed x.proof = ms := by rw [messages, cp.decoded]
  have setup : fullSetup (x.publicFor digest y).sealed = full := by rw [fullSetup, cp.terminalSetup]; rfl
  have final : response (x.publicFor digest y).sealed x.proof ms = z := by
    unfold Raw.Input.response W24Terminal.before
    rw [cp.response]
    rfl
  dsimp only [restored, completeLog]
  rw [seen, setup, final]

theorem initial_eq (j : ℕ) (lt : j < 75) :
    x.initialPages.pages j = (x.restored digest y).pages j := by
  let pub := (x.publicFor digest y).sealed
  let ms := messages pub x.proof
  have parts := Canonical.slices (E := K) x.early pub x.proof ms
  have none : ¬ ∃ i : Fin 7, Work.start i = j := by
    rintro ⟨i, rfl⟩
    fin_cases i <;> contradiction
  have clear : CanonicalData.nonce32 pub x.proof ms j = 0 := ite_eq_right none
  change (⟨_, _, _, _⟩ : Starstream.Message Id) =
    (⟨((x.entry, x.payload), _), Canonical.cells K x.early pub x.proof ms j,
      CanonicalData.nonce32 pub x.proof ms j,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms j⟩ : Starstream.Message Id)
  rw [parts.prefixCells j lt.le, clear]
  simp only [CanonicalData.fromLog, Transaction.Wire.Native.Responses.atPage, ite_eq_left lt]

end Job

def job (x : Raw.Input cfg) (d : DirectBytes.Draws) : Job Id :=
  ⟨x.entry, x.raw, x.body.witness.payload, x.proof, d.main, x.body.value, x.early d,
    cfg.schedule x.entry, cfg.session x.entry (x.body.beforeOpening .compact) d⟩

theorem job_restored (x : Raw.Input cfg) (d : DirectBytes.Draws) (y : Coupling.Y) :
    (job x d).restored cfg.digest y = x.restored d y := rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.row_result
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.restore_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.initial_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.job_restored
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
