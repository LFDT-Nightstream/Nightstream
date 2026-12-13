import W24ReplayNext
import W24OracleProgram
import W24TerminalPair

/-! DR-034. The verifier makes 75 application queries and 493 opening
queries. A successful run has the same table entries as its restored pages. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24

namespace Adaptive.Run
variable {Key A B : Type} {Values : Key → Type}

theorem queries_bind (p : Run Key Values A) (f : A → Run Key Values B) (fs : Table Values) :
    (p.bind f).queries fs = p.queries fs ++ (f (p.run fs)).queries fs := by
  induction p with
  | done => rfl
  | query a _ ih => exact congrArg (a :: ·) (ih (fs a))

end Adaptive.Run

namespace Factored.Small.Ideal.Raw
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer W24Link
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

private theorem stream_eq {a b : Submission Id} {i : Stage} (fs : Source Id)
    (same : request a (stage i) = request b (stage i)) : stream fs a i = stream fs b i := by
  suffices general : ∀ (x y : Key Id) (e : draw x = .opening i) (f : draw y = .opening i),
      x = y → cast (congrArg Draw.Values e) (fs x) = cast (congrArg Draw.Values f) (fs y) from
    general _ _ (suffix_tag a i) (suffix_tag b i) same
  rintro x _ _ _ rfl
  rfl

namespace Input
variable (x : Input cfg) (d : Draws) (log : Log)

def nextKey (i : Stage) (u : Coupling.Y) := request (x.pending d log u) (stage i)

def toBytes (i : Stage) (u : Coupling.Y) (v : Values (x.nextKey d log i u)) : Coupling.BytesFor i :=
  cast (congrArg Draw.Values (suffix_tag (x.pending d log u) i)) v

def secondPass : Adaptive.Run (Ideal.Key Id) Values Coupling.Y :=
  Adaptive.Run.gather (x.nextKey d log) (x.toBytes d log) (fun _ => Classical.arbitrary _)

def collect : Ideal.Strategy Id :=
  x.firstPass.bind fun u =>
    let ds := PrefixLaw.decode u
    (x.secondPass ds log).bind fun y => .done (x.restored ds y)

theorem collect_bound : (x.collect log).Bound 568 := by
  refine Adaptive.Run.Bound.bind (n := 75) (m := 493) x.firstBound fun u => ?_
  exact Adaptive.Run.Bound.bind (n := 493) (m := 0) (Adaptive.Run.gather_bound ..)
    (fun _ => .done _ 0)

variable (fs : Source Id)

theorem collect_queries : ((x.collect log).queries fs).length = 568 := by
  simp only [collect, Adaptive.Run.queries_bind, List.length_append, firstPass, secondPass,
    Adaptive.Run.gather_queries, Adaptive.Run.queries, List.length_nil]

def answers := (x.secondPass (x.draws fs) log).run fs

theorem collected :
    (x.collect log).run fs = x.restored (x.draws fs) (x.answers log fs) := by
  simp only [collect, Adaptive.Run.run_bind, Adaptive.Run.run]
  rfl

def Verified : Prop :=
  let ds := x.draws fs
  let y := x.answers log fs
  compact (cfg.registry x.entry) x.raw = some x.body ∧
    x.body.Checked (cfg.registry x.entry).rows ds ∧
    verifyProof (x.publicFor ds y) x.proof = .verdict .accept ∧ log = x.finalLog ds y

theorem suffix_reads (ok : x.Verified log fs) :
    stream fs (x.restored (x.draws fs) (x.answers log fs)) = x.answers log fs := by
  funext i
  obtain ⟨u, earlier, answer⟩ := Adaptive.Run.gather_reads (x.nextKey (x.draws fs) log)
    (x.toBytes (x.draws fs) log) (fun _ => Classical.arbitrary _) fs i
  exact (stream_eq fs (x.pending_request _ log u _ ok.2.2.1 ok.2.2.2 i earlier)).symm.trans answer.symm

theorem consistent {s : Supply} (pin : Sealed.Pinned s) (y : Coupling.Y)
    (accepted : verifyProof (x.publicFor d y) x.proof = .verdict .accept) :
    Consistent s (x.restored d y) (x.publicFor d y).sealed x.proof := by
  let plan := cfg.schedule x.entry
  let pub := x.publicFor d y
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay K pub x.proof layout accepted
  intro ms' full' z' decoded setup response
  have cp := h.checkpoints
  rw [cp.decoded] at decoded
  cases decoded
  rw [cp.terminalSetup] at setup
  cases setup
  unfold W24Terminal.before at response
  rw [cp.response] at response
  cases response
  exact x.display d y pin accepted h

theorem accepts {s : Supply} (pin : Sealed.Pinned s) (ok : x.Verified log fs) :
    Accepts cfg s ((x.collect log).run fs) fs := by
  rw [x.collected]
  let ds := x.draws fs
  let y := x.answers log fs
  have pub : publicInput cfg (x.restored ds y) fs x.body ds = x.publicFor ds y := by
    change x.publicFor ds (stream fs (x.restored ds y)) = x.publicFor ds y
    rw [x.suffix_reads log fs ok]
  refine ⟨x.body, ds, x.checked fs y ok.1 ok.2.1, ?_⟩
  rw [pub]
  exact ⟨ok.2.2.1, x.consistent ds pin y ok.2.2.1⟩

end Input
end
end Factored.Small.Ideal.Raw

#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.queries_bind
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.collect_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.collect_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.collected
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.suffix_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.consistent
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.accepts
end ProtogaLattice.Akita.Fresh24
