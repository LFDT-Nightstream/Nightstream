import W24LinkCertified
import W24ReportExperiment
import DirectProofBytes
import NightstreamFPrime.Spec.Compression.Akita.Extract.Page

/-! DR-034 Small, kind 16. Akita Theorem 10.45 fixes the statement and first
commitment before the application draws. Wire 75 supplies the opening row. -/

set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open W24Link (Coord)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

structure Policy (frame : Frame) where
  profile : DirectProfile (lanes frame)
  layout : Small512Layout frame profile
  support : Supports frame profile small512
  uncovered : ∀ c, ∃ col, profile.isLane c col = true
  arity : ∀ c t, t ∈ (lanes frame c).dk.cs.terms → t.2.length ≤ 7

def Statement := (claims : WholeRunClaims) × claims.Input × Policy claims.frame

def Statement.claims (st : Statement) : WholeRunClaims := st.1

def Statement.inputs (st : Statement) : st.claims.Input := st.2.1

def Statement.policy (st : Statement) : Policy st.claims.frame := st.2.2

def Statement.registered (st : Statement) : Registered :=
  st.claims.register st.inputs st.policy.profile st.policy.layout st.policy.support
    st.policy.uncovered st.policy.arity

class Registration (A : Type) where
  rows : A → Early.ApplicationRows
  cleared : A → Table → Prop
  certified : ∀ a w, Early.CheckedRows (rows a) w → cleared a w

instance : Registration Statement where
  rows a := Early.full a.registered
  cleared a := Early.ClearedRows a.registered
  certified a w := Early.checkedFull a.registered w

class SystemRows (A : Type) where
  model : A → Early.ProtocolRows
  cleared : A → Table → Prop
  certified : ∀ a w, (model a).checked w → cleared a w

instance {A : Type} [Registration A] : SystemRows A where
  model a := Early.application (Registration.rows a)
  cleared := Registration.cleared
  certified := Registration.certified

abbrev Payload := (g : Fin 1) → (root.shape g).Payload
abbrev Message (Id : Type) := Page ((Id × Payload) × W24Link.Data E) E 4 33 3029804899
abbrev Transcript (Id : Type) := W24Link.Path E (Message Id)
abbrev Producer (Id : Type) := W24.Prover (Message Id) Coord 568

variable {Id : Type} {A : Type} (registry : Id → A)

def registered [Registration A] (w : Message Id) : Early.ApplicationRows := Registration.rows (registry w.data.1.1)

variable [SystemRows A] (s : W24.SetupVector)

def statement (p : Transcript Id) : A := registry (p.wire 0).data.1.1
def encoded (w : Message Id) : Early.ProtocolRows := SystemRows.model (registry w.data.1.1)
def commitment (w : Message Id) : Payload := w.data.1.2
def opening (w : Message Id) := w.data.2
def value (w : Message Id) (_ : Fin 1) := (opening w).row₀.value
def point (w : Message Id) (_ : Fin 1) := (opening w).row₀.coords

def application (p : Transcript Id) : Option Bool :=
  let start := (encoded registry (p.wire 0)).publicGame (point (p.wire 75) 0)
    (value (p.wire 75) 0)
  W24Link.drive Page.read (p.rest.take 75) (settle Page.read (p.wire 0) (Early.game start) 0)

/-- A single adaptive, typed proof. The public registry is fixed before setup.
The prover selects an entry and the commitment in the first message. -/
structure Accepted (p : Transcript Id) : Prop where
  equations : application registry p = some true
  sameCommitment : commitment (p.wire 75) = commitment (p.wire 0)
  suffix : W24Link.Checks s Page.read opening commitment value point p

theorem prefixAccepted (p : Transcript Id) (ok : Accepted registry s p) :
    Early.PublicRun Page.read (encoded registry) value point p :=
  W24Link.drive_sound Page.read ok.equations

theorem rejects_changed_commitment {p : Transcript Id}
    (altered : commitment (p.wire 75) ≠ commitment (p.wire 0)) :
    ¬ Accepted registry s p := fun ok => altered ok.sameCommitment

private def package {Inner CandT KeyT : Type} {accept : Transcript Id → Prop}
    {inputs : Message Id → Early.ProtocolRows} {error : ℝ}
    (c : {a : W24.BoundCreate (Inner := Inner) (CandT := CandT) (KeyT := KeyT)
       s accept inputs commitment error // Early.CarriesOpening a.row.checkpoint
         (OpensAt 75 commitment value point (W24.rootKey s) (fun _ => 31))}) :
    {e : W24.Experiment (Message Id) Coord 568 s // Early.CarriesOpening e.create.row.checkpoint
      (OpensAt 75 commitment value point (W24.rootKey s) (fun _ => 31))} :=
  ⟨c.val.experiment, c.property⟩

def applicationCertificate :=
  package s (W24Link.certified s Page.read opening commitment value point
    (Accepted registry s) (fun _ ok => ok.suffix) (encoded registry) commitment
    (fun _ ok => ok.sameCommitment) (prefixAccepted registry s))

def experiment : W24.Experiment (Message Id) Coord 568 s :=
  (applicationCertificate registry s).val

theorem retained :
    Early.CarriesOpening (experiment registry s).create.row.checkpoint
      (OpensAt 75 commitment value point (W24.rootKey s) (fun _ => 31)) := by
  unfold experiment
  exact (applicationCertificate registry s).property

theorem verifier (p : Transcript Id) :
    (experiment registry s).accept p ↔ Accepted registry s p := Iff.rfl

theorem stages : (experiment registry s).error = towerError E Replay.CodeSlot.kept64 := rfl

theorem originalHeader (registry : Id → Statement) (p : Transcript Id) (c : Fin 3) :
    let st := statement registry p
    let h := (registered registry (p.wire 0)).header c
    h.z0 = (st.claims.claim c).z0 ∧ h.zn = (st.claims.claim c).zn ∧
    ∀ i, h.state (Fin.castAdd _ i) = st.inputs c i :=
  ⟨rfl, rfl, fun i => (statement registry p).claims.inputWords (statement registry p).inputs c i⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.retained
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.prefixAccepted
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.rejects_changed_commitment
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.verifier
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.stages
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.originalHeader

end
end ProtogaLattice.Akita.Fresh24.Starstream
