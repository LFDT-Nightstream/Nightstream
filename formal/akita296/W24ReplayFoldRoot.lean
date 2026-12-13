import W24ReplayFoldPacking
import W24FactoredRun
import RootReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

private theorem rootSegments (r : Row K 3 7 7 7) (i : Fin 1) :
    Point.ofSegments (root.opening i) (r.coords.drop 17) ((r.coords.drop 10).take 7)
      (r.coords.take 3) ((r.coords.drop 3).take 7) = r.segment (root.opening i) := by
  have cut (n : ℕ) (f : Fin n → K) (xs : List K) :
      (List.ofFn f ++ xs).take n = List.ofFn f ∧ (List.ofFn f ++ xs).drop n = xs :=
    by simp
  have a := cut 3 r.pack (List.ofFn r.tail ++ (List.ofFn r.position ++ List.ofFn r.block))
  have b := cut 7 r.tail (List.ofFn r.position ++ List.ofFn r.block)
  have c := cut 7 r.position (List.ofFn r.block)
  rw [show r.coords.drop 17 = (r.coords.drop 10).drop 7 by simp,
    show r.coords.drop 10 = (r.coords.drop 3).drop 7 by simp]
  unfold Row.coords Row.segment
  rw [a.1, a.2, b.1, b.2, c.1, c.2]

variable {Wire : Type} (s : Supply) (d : Wire → Data K)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload) (w : Wire)

theorem rootClaim_eq {commitment : ByteArray} {rho : List K} {v : K} {openingPayload : Array Fq}
    (committed : payload w = fun i => payloadOf (root.shape i).chain _ _
      (commitmentRows commitment (payloadCoefficients (root.shape i))))
    (opened : (d w).opening₀ = payloadOf root.chain _ _ openingPayload)
    (point : (d w).row₀.coords = rho) (value : (d w).row₀.value = v) :
    groupClaim (openingGroup commitment rho v) openingPayload = claim₀ d payload w := by
  subst rho v
  unfold groupClaim claim₀
  simp [openingGroup, Function.comp_def, openingWord_into, into_dot_one, committed, opened,
    rootSegments]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootClaim_eq

def rootOpening (pub : Public) (proof : ByteArray) (messages : Array Message) : root.Payload :=
  payloadOf root.chain _ _ (((foldState pub proof messages 0).fields.get?
    ⟨0, "opening_payload", none⟩).getD #[])

structure RootKeys (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  key : ((rootStatementIn pub proof messages K).over s).key = keys s
  openKey : ((rootStatementIn pub proof messages K).over s).openKey = Batch.OpenKey.ofSetup s root

private theorem fromClaim (st : root.Statement K) (c : root.Claim K)
    (eq : st = c.statement st.key st.openKey) :
    st.over s = c.statement (st.over s).key (st.over s).openKey :=
  congrArg (fun t : root.Statement K => t.over s) eq

theorem rootStatement_of_group {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} (decoded : decode pub.ops proof = .ok (messages, 0))
    {commitment : ByteArray} {rho : List K} {v : K}
    (group : pub.groups = #[openingGroup commitment rho v])
    (key : RootKeys s pub.sealed proof messages)
    (committed : payload w = fun i => payloadOf (root.shape i).chain _ _
      (commitmentRows commitment (payloadCoefficients (root.shape i))))
    (opened : (d w).opening₀ = rootOpening pub.sealed proof messages)
    (point : (d w).row₀.coords = rho) (value : (d w).row₀.value = v) :
    (rootStatementIn pub.sealed proof messages K).over s =
      (claim₀ d payload w).statement (keys s) (Batch.OpenKey.ofSetup s root) := by
  have eq := rootClaim_eq d payload w committed
    (openingPayload := ((foldState pub.sealed proof messages 0).fields.get?
      ⟨0, "opening_payload", none⟩).getD #[]) opened point value
  rw [← eq, ← key.key, ← key.openKey]
  exact fromClaim s (rootStatementIn pub.sealed proof messages K) _
    (rootStatement pub proof layout accepted decoded group (foldSetup pub.sealed 0))

open DirectBytes (Widths Draws)
open Starstream (Registration Transcript opening)

theorem rootStatement_of_linked {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} (decoded : decode pub.ops proof = .ok (messages, 0))
    {raw : ByteArray} {widths : Widths} {tails : Factored.Tails}
    {a : Factored.Argument raw widths tails} {draws : Draws}
    {Id A : Type} [Registration A] {registry : Id → A} {p : Transcript Id} {version : Factored.Version}
    (link : a.Linked draws registry p version)
    (group : pub.groups = #[(a.expand draws).statement draws])
    (key : RootKeys s pub.sealed proof messages)
    (opened : (opening (p.wire 75)).opening₀ = rootOpening pub.sealed proof messages) :
    (rootStatementIn pub.sealed proof messages K).over s =
      (claim₀ opening Starstream.commitment (p.wire 75)).statement (keys s) (Batch.OpenKey.ofSetup s root) :=
  rootStatement_of_group s opening Starstream.commitment (p.wire 75) pub proof layout accepted decoded
    (commitment := a.witness.payload) (rho := List.ofFn draws.main) (v := a.value)
    group key link.last opened link.pointAt link.valueAt

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootStatement_of_group
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootStatement_of_linked

end
end ProtogaLattice.Akita.Fresh24.W24Link
