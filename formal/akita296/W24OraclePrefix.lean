import W24OracleDraws
import W24SealedSubmission
import W24SparseReadout

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open Replayer
open Starstream (Oracle Transcript)
open W24Link
open Work.Law (Stage stage)

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
noncomputable section
local notation "K" => PrefixLaw.K
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} (registry : Id → Compact.Statement)
  (sub : Submission Id) (aux : Source Id) (table : Oracle Id)

abbrev ArgumentOf (sub : Submission Id) :=
  Argument sub.raw (widths (registry (sub.pages 0).data.1.1).rows) tails

private theorem transfer {first : Starstream.Message Id}
    {xs ys : List (Ideal.Reply × Starstream.Message Id)} {short : xs.length ≤ 568} {short' : ys.length ≤ 568}
    {raw : ByteArray} {draws : DirectBytes.Draws}
    {a : Argument raw (widths (registry first.data.1.1).rows) tails}
    (h : PrefixLaw.Same (⟨first, xs, short⟩ : Transcript Id) ⟨first, ys, short'⟩)
    (checks : PrefixChecks registry ⟨first, xs, short⟩ a draws) :
    PrefixChecks registry ⟨first, ys, short'⟩ a draws := by
  have wires := h.1 75 le_rfl
  refine ⟨checks.parsed, checks.first, ?_, ?_, ?_, ?_, checks.equations⟩
  · rw [← wires]; exact checks.last
  · rw [← wires]; exact checks.pointAt
  · rw [← wires]; exact checks.valueAt
  · exact (PrefixLaw.presented_iff a (registry first.data.1.1).rows draws h).mp checks.pages

theorem prefix_checks (a : ArgumentOf registry sub) (draws : DirectBytes.Draws)
    (checks : PrefixChecks registry (frame sub (initial (feed aux table))) a draws) :
    PrefixChecks registry (frame sub table) a draws := by
  exact transfer registry (same sub aux table) checks

variable {pub : Public} {proof : ByteArray} {messages : Array Replay.Message}

def Inputs (sub : Submission Id) (fs : Source Id) (pub : Public) (proof : ByteArray)
    (messages : Array Replay.Message) : Prop :=
  ∀ i : Stage, Coupling.Squeezes pub proof messages i (stream fs sub i)

def Nonces (sub : Submission Id) (pub : Public) (proof : ByteArray)
    (messages : Array Replay.Message) : Prop :=
  ∀ j : Fin 6, Page.read.nonce (sub.pages (Work.start j.castSucc)) =
    Work.nonce messages (Work.state pub proof messages (Work.index (Work.start j.castSucc) - 1))

theorem sampled (i : Stage) (r : Ideal.Reply) (got : (frame sub table).reply (stage i) = some r) :
    Coupling.Reads i r (stream (feed aux table) sub i) := by
  rw [reply sub table (show stage i < 568 from Nat.add_lt_add_left i.isLt 75)] at got
  rw [← Option.some.inj got]
  exact read_stream sub aux table i

theorem work {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)
    (nonce : Nonces sub pub proof messages)
    (inputs : Inputs sub (feed aux table) pub proof messages) :
    Work.Match Page.read (frame sub table) pub proof messages ∧
      ∀ i : Stage, ∀ r, (frame sub table).reply (stage i) = some r →
        Coupling.Decoded pub proof messages i r := by
  apply Coupling.workMatch layout scripted replayed
  · intro j
    have le : Work.start j.castSucc ≤ 568 := by fin_cases j <;> decide
    rw [wire sub table le]
    exact nonce j
  · exact fun i r got => ⟨_, sampled sub aux table i r got, inputs i⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.prefix_checks
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.sampled
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.work

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
