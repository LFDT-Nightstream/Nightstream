import W24CreateEvents

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 680000

namespace ProtogaLattice.Akita.Fresh24.Transaction

open NightstreamFPrime.Spec.Compression.Akita.Digest.Run (eval_congr)
open Factored.Small.Ideal.Short (encoding DigestValue)
open Starstream.Work.Bytes (compile probability_eq)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Factored.Small.compact NightstreamFPrime.Spec.Compression.Akita.Replay.Bytes.array

noncomputable section

abbrev Tapes (Seed : Type) := Starstream.Work.Bytes.Coins Seed DigestValue

variable {Id Seed : Type} {n : ℕ} [Finite Id] [Fintype Seed] (tx : Id → Create)

namespace Small

open Factored.Small.Ideal (Protocol feed)
open Factored.Small.Ideal.Short

theorem sampled (cfg : Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector) :
    falseAcceptance tx cfg a s =
      𝔼 x : Sample Id (Tapes Seed),
        if BadCreate tx cfg (trial cfg (compile encoding a) s x.1.1 (feed x.1.2 x.2.1))
        then (1 : ℝ) else 0 := by
  refine (probability_eq encoding a (verify cfg) (BadCreate tx cfg) s).trans ?_
  let b := compile encoding a
  refine Eq.trans ?_ (lift (fun c fs => if BadCreate tx cfg (trial cfg b s c fs) then 1 else 0))
  refine recorded_law cfg b s (fun seed hash fs =>
    if BadCreate tx cfg ((run cfg b s seed).eval fs hash) then 1 else 0) ?_
  intro seed hash fs other same
  rw [eval_congr same]

end Small

namespace Linked

open Pieces.V2.Linked.Verifier
open Factored.Small.Ideal.Paired (feed)

theorem sampled (cfg : Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector) :
    falseAcceptance tx cfg a s =
      𝔼 x : Sample Id (Tapes Seed),
        if BadCreate tx cfg (trial cfg (compile encoding a) s x.1.1 (feed x.1.2 x.2.1))
        then (1 : ℝ) else 0 := by
  refine (probability_eq encoding a (verify cfg) (BadCreate tx cfg) s).trans ?_
  let b := compile encoding a
  refine Eq.trans ?_ (lift (fun c fs => if BadCreate tx cfg (trial cfg b s c fs) then 1 else 0))
  refine recorded_law (run cfg b s) (fun seed hash fs =>
    if BadCreate tx cfg ((run cfg b s seed).eval fs hash) then 1 else 0) ?_
  intro seed hash fs other same
  rw [eval_congr same]

end Linked

namespace Multi

open History
open Pieces.V2.Linked.Verifier (lift recorded_law)

theorem sampled (cfg : Policy Id n) (a : ByteProducer Id Seed n) (s : SetupVector) :
    falseAcceptance tx cfg a s =
      𝔼 x : Sample Id (Tapes Seed) n,
        if BadCreate tx cfg (result cfg (compile encoding a) s x) then (1 : ℝ) else 0 := by
  refine (probability_eq encoding a (verifyBundle cfg) (BadCreate tx cfg) s).trans ?_
  let b := compile encoding a
  refine Eq.trans ?_ (lift (fun c fs => if BadCreate tx cfg (trial cfg b s c fs) then 1 else 0))
  refine recorded_law (run cfg b s) (fun seed hash fs =>
    if BadCreate tx cfg ((run cfg b s seed).eval fs hash) then 1 else 0) ?_
  intro seed hash fs other same
  rw [eval_congr same]

end Multi

end
end ProtogaLattice.Akita.Fresh24.Transaction

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Small.sampled
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Linked.sampled
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Multi.sampled
