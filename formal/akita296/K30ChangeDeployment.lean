import K30JointDeployment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change

open Exec Exec.IVC Exec.IVC.Lane
open CompressedSchedule
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

structure Deployment where
  seed : List UInt8
  cols : ℕ
  room : 4 + 4 < 2 ^ cols
  block : Fin 4 → Circuit.Block Params.v1Modulus 4
  spans : Fin 4 → List Span
  fits : ∀ c, Circuit.V1LaneFits room (block c) (spans c)

namespace Deployment

variable (d : Deployment)

def app (c : Fin 4) : AdaptiveFoldGame.Application :=
  ⟨d.cols, d.room, d.block c, d.spans c, d.fits c⟩

def lane (c : Fin 4) := (d.app c).lane d.seed

def prior (_ : Deployment) (_ : Fin 4) : ℕ := 2

def steps (c : Fin 4) := d.prior c + 1

def row (_ : Deployment) : K30Schedule.Registered := .v29w29

theorem legal (c : Fin 4) : 0 < d.steps c ∧ d.steps c ≤ 64 := by
  change 0 < 3 ∧ 3 ≤ (64 : ℕ)
  decide

theorem selected : Layout.Selected d.row d.steps := by
  change pick [3, 3, 3, 3] = some (29, 29)
  rfl

theorem choice : Admitted.chooseRow d.steps = some d.row := by
  unfold Admitted.chooseRow
  rw [show pick _ = _ from d.selected, Option.bind_some]
  exact (K30Schedule.Registered.ofWidths_iff ..).mpr rfl

noncomputable def plan : Manifest d.lane d.row :=
  manifest d.room d.seed d.block d.spans d.steps (fun _ _ => True) d.legal d.selected

end Deployment

variable (d : Deployment) (X : Type)

structure PublicState where
  steps : Fin 4 → UInt32
  output : X
  header : ∀ c, Header (d.lane c)

namespace PublicState

instance [Finite X] : Finite (PublicState d X) :=
  Finite.of_injective (fun s => (fun c => (s.steps c).toFin, s.output, s.header))
    fun x y h => by
      cases x
      cases y
      simp only [Prod.mk.injEq] at h
      obtain ⟨eq, rfl, rfl⟩ := h
      exact congrArg (fun a => PublicState.mk a _ _) (funext fun c =>
        UInt32.toFin_inj.mp (congrFun eq c))

variable {d X} (a : PublicState d X)

def names : Runs (ℓ₀ := 6) d.lane :=
  fun c => (a.header c).statement (d.steps c)

end PublicState

abbrev Signals := ∀ c, (d.lane c).types.Running × (d.lane c).types.Fresh

instance : Finite (Signals d) :=
  Finite.of_injective (fun h c => (⟨0, 0, (h c).1, (h c).2⟩ : Header (d.lane c))) fun _ _ h =>
    funext fun c => Prod.ext (congrArg Header.running (congrFun h c))
      (congrArg Header.fresh (congrFun h c))

def signals {X : Type} (a : PublicState d X) : Signals d :=
  fun c => ((a.header c).running, (a.header c).fresh)

def deciderRuns (h : Signals d) : Runs (ℓ₀ := 6) d.lane :=
  fun c => ⟨d.steps c, 0, 0, (h c).1, (h c).2⟩

variable (Msg : Type)

abbrev Word := Joint.Envelope (Signals d) (Readers.Message d.row E) Msg

instance [Finite Msg] : Finite (Word d Msg) :=
  Finite.of_injective (fun x => (x.state, x.opening, x.body))
    fun x y h => by cases x; cases y; simp_all

instance [Nonempty Msg] : Nonempty (Word d Msg) := by
  obtain ⟨body⟩ := ‹Nonempty Msg›
  exact ⟨⟨fun _ => (laneInitAcc, (0, 0)), Readers.Message.zero _, body⟩⟩

abbrev Submission := Joint.TerminalProof (PublicState d X) (Readers.Message d.row E × Msg)

abbrev Key := Address (Word d Msg) maxStages
abbrev Coins := Packet.Coins (Word d Msg) E maxStages retries
abbrev Prover := OracleComp (Key d Msg) (Packet.Word E) (Submission d X Msg)
abbrev Family (Tape : Type) := Supply → Tape → Prover d X Msg
abbrev Event (Tape : Type) := Supply → Tape → Coins d Msg → Prop

variable {X Msg} (parse : Reader Msg)

noncomputable def decoder : Decoder d.lane d.row (Word d Msg) where
  names w := deciderRuns d w.state
  read := {
    message := fun M _ a idx => parse.message M a.body idx
    nonce := fun a => parse.nonce a.body
  }
  data w := w.opening

noncomputable def packet (s : Supply) := ((decoder d parse).format s).packet d.plan

def stream (proof : Submission d X Msg) (k : ℕ) : Word d Msg :=
  let i : Fin 2049 := if h : k < 2049 then ⟨k, h⟩ else 0
  ⟨signals d proof.state, (proof.data i).1, (proof.data i).2⟩

def toPacket (p : Prover d X Msg) : Packet.Prover (Word d Msg) E maxStages :=
  match p with
  | .done proof => .done (stream d proof)
  | .query key next => .query key fun v => toPacket (next v)

noncomputable def original (p : Prover d X Msg) (t : Coins d Msg) := p.run t.1

variable (p : Prover d X Msg) (o : Key d Msg → Packet.Word E)

theorem packet_run : (toPacket d p).run o = stream d (p.run o) := by
  induction p with
  | done => rfl
  | query key next ih => exact ih (o key)

theorem packet_queries : (toPacket d p).queries o = p.queries o := by
  induction p with
  | done => rfl
  | query key next ih => exact congrArg (key :: ·) (ih (o key))

theorem packet_bound {q : ℕ} (h : p.QueryBound q) : (toPacket d p).QueryBound q := by
  induction h with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

end ProtogaLattice.Akita.K30.Change

#audit_axioms ProtogaLattice.Akita.K30.Change.Deployment.legal
#audit_axioms ProtogaLattice.Akita.K30.Change.Deployment.choice
#audit_axioms ProtogaLattice.Akita.K30.Change.Deployment.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.packet_run
#audit_axioms ProtogaLattice.Akita.K30.Change.packet_queries
#audit_axioms ProtogaLattice.Akita.K30.Change.packet_bound
