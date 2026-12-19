import K30TerminalExtraction
import ProtogaLattice.Proofs.Compression.History.JointRun

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.JointHistory
open CompressedSchedule
open Fresh24.Transaction
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

structure Deployment where
  seed : List UInt8
  tx : Create
  cols : ℕ
  run : Fin 3 → RunSpec cols
  prior : Fin 3 → ℕ
  depth : ∀ c, prior c + 1 ≤ 64

namespace Deployment

variable (d : Deployment)

def steps (c : Fin 3) := d.prior c + 1

def lane (c : Fin 3) := (d.run c).app.lane d.seed

theorem legal (c : Fin 3) : 0 < d.steps c ∧ d.steps c ≤ 64 :=
  ⟨Nat.succ_pos _, d.depth c⟩

theorem eligible : Layout.Eligible d.steps := by
  have long : (longRuns (List.ofFn d.steps)).length ≤ 3 :=
    (List.length_filter_le _ _).trans_eq List.length_ofFn
  refine ⟨by decide, ?_⟩
  split
  · decide
  · exact ⟨(claimCount_le _).trans (by decide), long.trans (by decide)⟩

theorem choice :
    ∃ r, Admitted.chooseRow d.steps = some r ∧ Layout.Selected r d.steps := by
  obtain ⟨r, selected⟩ := (Layout.selection_iff _ d.legal).mpr d.eligible
  refine ⟨r, ?_, selected⟩
  unfold Admitted.chooseRow
  rw [show pick _ = _ from selected, Option.bind_some]
  exact (K30Schedule.Registered.ofWidths_iff ..).mpr rfl

def row := (Admitted.chooseRow d.steps).get (by
  obtain ⟨_, eq, _⟩ := d.choice
  rw [eq]
  rfl)

theorem selected : Layout.Selected d.row d.steps := by
  obtain ⟨a, found, ok⟩ := d.choice
  have eq : d.row = a := Option.get_of_eq_some _ found
  exact eq.symm ▸ ok

noncomputable def plan : Manifest d.lane d.row :=
  manifest (d.run 0).room d.seed (fun c => (d.run c).block) (fun c => (d.run c).spans)
    d.steps (fun _ _ => True) d.legal d.selected

end Deployment

variable (d : Deployment)

structure PublicState where
  steps : Fin 3 → UInt32
  output : ∀ c, (d.run c).Output
  header : ∀ c, Header (d.lane c)

namespace PublicState

instance : Finite (PublicState d) :=
  Finite.of_injective (fun s => (fun c => (s.steps c).toFin, s.output, s.header))
    fun x y h => by
      cases x
      cases y
      simp only [Prod.mk.injEq] at h
      obtain ⟨eq, rfl, rfl⟩ := h
      exact congrArg (fun a => PublicState.mk a _ _) (funext fun c =>
        UInt32.toFin_inj.mp (congrFun eq c))

instance : Nonempty (PublicState d) :=
  ⟨⟨fun _ => 0, fun _ => Classical.choice inferInstance, fun _ => Classical.choice inferInstance⟩⟩

variable {d} (a : PublicState d)

def endpoints : Endpoints :=
  ⟨fun c => List.ofFn (d.run c).initial, fun c => List.ofFn (a.output c).final⟩

def names : Runs (ℓ₀ := 6) d.lane :=
  fun c => (a.header c).statement (d.steps c)

def Matches (c : Fin 3) : Prop :=
  let st := (d.run c).statement (d.steps c) (a.output c)
  (a.steps c).toNat = d.steps c ∧ (a.header c).initial = st.start ∧
    (a.header c).final = st.finish

def Pre : Prop := (∀ c, a.Matches c) ∧ check d.tx a.endpoints = true

end PublicState

abbrev Signals := ∀ c, (d.lane c).types.Running × (d.lane c).types.Fresh

instance : Finite (Signals d) :=
  Finite.of_injective (fun h c => (⟨0, 0, (h c).1, (h c).2⟩ : Header (d.lane c))) fun _ _ h =>
    funext fun c => Prod.ext (congrArg Header.running (congrFun h c))
      (congrArg Header.fresh (congrFun h c))

def signals (a : PublicState d) : Signals d :=
  fun c => ((a.header c).running, (a.header c).fresh)

def deciderRuns (h : Signals d) : Runs (ℓ₀ := 6) d.lane :=
  fun c => ⟨d.steps c, 0, 0, (h c).1, (h c).2⟩

variable (Msg : Type)

structure Envelope (State Opening Body : Type) where
  state : State
  opening : Opening
  body : Body

abbrev Word := Envelope (Signals d) (Readers.Message d.row E) Msg

instance [Finite Msg] : Finite (Word d Msg) :=
  Finite.of_injective (fun x => (x.state, x.opening, x.body))
    fun x y h => by cases x; cases y; simp_all

instance [Nonempty Msg] : Nonempty (Word d Msg) :=
  ⟨⟨signals d (Classical.choice inferInstance), Readers.Message.zero _, Classical.choice inferInstance⟩⟩

structure TerminalProof (State Slot : Type) where
  state : State
  data : Fin 2049 → Slot

abbrev Submission := TerminalProof (PublicState d) (Readers.Message d.row E × Msg)

abbrev Key := Address (Word d Msg) maxStages
abbrev Coins := Packet.Coins (Word d Msg) E maxStages retries
abbrev Prover := OracleComp (Key d Msg) (Packet.Word E) (Submission d Msg)
abbrev Family (Tape : Type) := Supply → Tape → Prover d Msg
abbrev Event (Tape : Type) := Supply → Tape → Coins d Msg → Prop

variable {Msg} (parse : Reader Msg)

noncomputable def decoder : Decoder d.lane d.row (Word d Msg) where
  names w := deciderRuns d w.state
  read := {
    message := fun M _ a idx => parse.message M a.body idx
    nonce := fun a => parse.nonce a.body
  }
  data w := w.opening

noncomputable def packet (s : Supply) := ((decoder d parse).format s).packet d.plan

def stream (proof : Submission d Msg) (k : ℕ) : Word d Msg :=
  let i : Fin 2049 := if h : k < 2049 then ⟨k, h⟩ else 0
  ⟨signals d proof.state, (proof.data i).1, (proof.data i).2⟩

def toPacket (p : Prover d Msg) : Packet.Prover (Word d Msg) E maxStages :=
  match p with
  | .done proof => .done (stream d proof)
  | .query key next => .query key fun v => toPacket (next v)

noncomputable def original (p : Prover d Msg) (t : Coins d Msg) := p.run t.1

variable (p : Prover d Msg) (o : Key d Msg → Packet.Word E)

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

end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.legal
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.eligible
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.choice
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.selected
#audit_axioms ProtogaLattice.Akita.K30.Joint.packet_run
#audit_axioms ProtogaLattice.Akita.K30.Joint.packet_queries
#audit_axioms ProtogaLattice.Akita.K30.Joint.packet_bound
