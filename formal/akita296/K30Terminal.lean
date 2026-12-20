import K30Submission

set_option autoImplicit false
set_option maxRecDepth 512
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Terminal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

open Fin.CommRing Fresh24.Transaction
open HeterogeneousCreate (Run)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)

variable (d : Deployment) (Msg : Type)

structure Payload (H : Type) (r : K30Schedule.Registered) (Body : Type) where
  header : H
  opening : Readers.Message r E
  body : Body

abbrev Value (c : Fin 3) :=
  Payload (Header ((d.program.lane c).lane 0)) ((d.program.admitted c).row none) Msg

structure Word where
  claims : Option (Typed.ClaimsOf d)
  packet : ∀ c, Value d Msg c

instance [Finite Msg] {c : Fin 3} : Finite (Value d Msg c) :=
  Finite.of_injective (fun x => (x.header, x.opening, x.body))
    fun x y h => by cases x; cases y; simp_all

instance [Finite Msg] : Finite (Word d Msg) :=
  Finite.of_injective (fun x => (x.claims, x.packet))
    fun x y h => by cases x; cases y; simp_all

instance [Nonempty Msg] : Nonempty (Word d Msg) :=
  ⟨⟨none, fun _ => ⟨Classical.choice inferInstance, Readers.Message.zero _,
    Classical.choice inferInstance⟩⟩⟩

abbrev Parsing := Fin 3 → Reader Msg
abbrev Prover := Bundle.Joint (Fin 3) (Word d Msg) Coord (Replay.CodeSlot E) maxStages
abbrev Coins := Bundle.Sample (Fin 3) (Word d Msg) Coord (Replay.CodeSlot E) maxStages retries
abbrev Output := Fin 3 → ℕ → Word d Msg
abbrev Submission := Fin 3 → Fin (maxStages + 1) → Word d Msg
abbrev Oracle := Fin 3 → Address (Word d Msg) maxStages → Packet.Word E

variable {Msg} (parse : Parsing Msg) (s : Supply) (p : Prover d Msg) (t : Coins d Msg)

def decoder (c : Fin 3) :
    Decoder (d.program.lane c).lane ((d.program.admitted c).row none) (Word d Msg) where
  names a _ := (a.packet c).header.statement (d.prior c + 1)
  read := {
    message := fun M _ a idx => (parse c).message M (a.packet c).body idx
    nonce := fun a => (parse c).nonce (a.packet c).body
  }
  data a := (a.packet c).opening

def packet (c : Fin 3) :=
  ((decoder d parse c).format s).packet ((d.program.admitted c).plan none)

theorem submitted (a : Word d Msg) (c : Fin 3) :
    let names := (decoder d parse c).names a
    stepsOf names = ((d.program.admitted c).plan none).steps ∧
      (names 0).steps = d.prior c + 1 ∧ Header.fields (names 0) = (a.packet c).header ∧
      ((packet d parse s c).root s).commit a = (a.packet c).opening.commit :=
  ⟨rfl, rfl, rfl, ((decoder d parse c).submitted s ((d.program.admitted c).plan none) a).1⟩

noncomputable def original : Output d Msg := p.run (Bundle.table t)

def headerOf (out : Output d Msg) (c : Fin 3) := ((out c 0).packet c).header

def header := headerOf d (original d p t)

def claims (a : Word d Msg) : Option Claims := a.claims.map fun cs c => (cs c).claim

def Valid (cs : Claims) : Prop :=
  ∀ c, (cs c).steps.toNat = d.prior c + 1 ∧
    PieceWire.ClaimChecks Run.wireDigest ((d.run c).wireStart d.seed (d.initial c)) (cs c)

def signals (cs : Claims) (ok : Valid d cs) : d.program.Signals :=
  fun c => (d.run c).ofWire d.seed (d.initial c) (cs c) (ok c).2 (ok c).1

def endpoints (cs : Claims) : Endpoints where
  initial := d.initial
  final c := (cs c).finalState

def Pre (out : Output d Msg) : Prop :=
  ∃ cs, claims d (out 0 0) = some cs ∧ Valid d cs ∧
    (∀ c, (headerOf d out c).initial = (cs c).z0 ∧ (headerOf d out c).final = (cs c).zn) ∧
    check d.tx (endpoints d cs) = true

def Accepted : Prop :=
  Pre d (original d p t) ∧
    ∀ c, (packet d parse s c).Accepted s (original d p t c) (t c).1

theorem boundary (ok : Accepted d parse s p t) :
    ∃ xs, (original d p t 0 0).claims = some xs ∧
      (∀ c, (xs c).steps.toNat = d.prior c + 1 ∧
        (xs c).initial = Run.wireDigest (d.initial c) (d.run c).startWords ∧
        (xs c).final = Run.wireDigest (List.ofFn (xs c).state) (xs c).carry ∧
        (header d p t c).initial = (xs c).initial ∧ (header d p t c).final = (xs c).final) ∧
      ∃ roots io, Boundary ⟨d.initial, fun c => List.ofFn (xs c).state⟩ roots io ∧
        io = commitment d.tx roots := by
  obtain ⟨cs, found, valid, linked, checked⟩ := ok.1
  unfold claims at found
  obtain ⟨xs, eq, rfl⟩ := Option.map_eq_some_iff.mp found
  exact ⟨xs, eq, fun c => ⟨(valid c).1, (valid c).2.2.2.1, (valid c).2.2.2.2.1, linked c⟩,
    (check_iff ..).mp checked⟩

def capture (out : Output d Msg) : Submission d Msg := fun c k => out c k

def stream (proof : Submission d Msg) : Output d Msg := fun c k =>
  if h : k ≤ maxStages then proof c ⟨k, Nat.lt_succ_of_le h⟩ else proof c 0

theorem roundtrip (proof : Submission d Msg) : capture d (stream d proof) = proof := by
  funext c k
  simp only [capture, stream, dite_eq_left (Nat.le_of_lt_succ k.isLt)]

noncomputable def publicOracle : Oracle d Msg := fun c => (t c).1

def checkSubmission (proof : Submission d Msg) (oracle : Oracle d Msg) : Prop :=
  Pre d (stream d proof) ∧ ∀ c, (packet d parse s c).Accepted s (stream d proof c) (oracle c)

theorem finite [Finite Msg] : Finite (Submission d Msg) := inferInstance

theorem size (proof : Submission d Msg) :
    (List.ofFn fun c => List.ofFn (proof c)).length = 3 ∧
    ∀ c, (List.ofFn (proof c)).length = 2049 :=
  ⟨List.length_ofFn, fun _ => List.length_ofFn⟩

theorem accepted_iff :
    Accepted d parse s p t ↔
      checkSubmission d parse s (capture d (original d p t)) (publicOracle d t) := by
  let out := original d p t
  refine and_congr Iff.rfl (forall_congr' fun c => ?_)
  have same : ∀ k ≤ maxStages, out c k = stream d (capture d out) c k :=
    fun k hk => by simp only [stream, capture, dite_eq_left hk]
  have path := transcript_prefix ((packet d parse s c).Accept s) _ _ same (t c).1 maxStages
  exact iff_of_eq (congrArg ((packet d parse s c).Accept s) path)

end
end ProtogaLattice.Akita.K30.Terminal

#audit_axioms ProtogaLattice.Akita.K30.Terminal.submitted
#audit_axioms ProtogaLattice.Akita.K30.Terminal.boundary
#audit_axioms ProtogaLattice.Akita.K30.Terminal.roundtrip
#audit_axioms ProtogaLattice.Akita.K30.Terminal.size
#audit_axioms ProtogaLattice.Akita.K30.Terminal.finite
#audit_axioms ProtogaLattice.Akita.K30.Terminal.accepted_iff
