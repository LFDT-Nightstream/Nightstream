import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.CanonicalUpdate

/-!
# Reattaching the inherited witness to the predecessor proof
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPriorBytes

open Protocols.IVC PhysicalBitProgram PhysicalUpdateFields PhysicalOpeningParts PhysicalCanonicalUpdate
open FoldProjectionMachine (frame)
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types

def body (f : FoldClaim (T a seed)) := seedBits (laneAccBytes f.running ++ RqC.encodeVec f.fresh.1 ++
  encodeFn (fun x : Fin Params.v1Modulus => wordBytes 8 x.val) _ f.fresh.2 ++ encodeStackProof f.proof)

def prior (f : FoldClaim (T a seed)) :=
  frame (frame ((CanonicalStageWire.running a seed).encode f.folded) (body a seed f))
    (CanonicalStageWire.nat.encode f.folds)

noncomputable def restore (W p : Expr) := Expr.frame (.frame p.fst.fst (PhysicalOpeningParts.append p.fst.snd W)) p.snd

theorem restore_eval (W p : Expr) (xs : List Bool) (f : FoldClaim (T a seed))
    (old : p.eval xs = prior a seed f) (witness : W.eval xs = vecBytes f.witness) :
    (restore W p).eval xs = (CanonicalStageWire.foldClaim a seed).encode f := by
  rw [PhysicalStageLayout.foldClaim_encode]
  simp only [restore,Expr.eval.eq_4,append_eval,Expr.eval.eq_2,Expr.eval.eq_3,old,witness,prior,
    Split.fst_frame,Split.snd_frame]
  unfold PhysicalStageLayout.clearFields LaneIVC.clearProofBytes
  simp only [body,vecBytes,seedBits,List.flatMap_append]

noncomputable def rewriteLast (W : Expr) : Nat → Expr → Expr
  | 0,p => restore W p
  | n+1,p => .frame p.fst (rewriteLast W n p.snd)

def spine (fields : List (List Bool)) (last : List Bool) := fields.foldr frame last

attribute [local irreducible] frame CanonicalStageWire.foldClaim prior body

theorem rewrite_spine (W p : Expr) (xs : List Bool) (fields : List (List Bool)) (f : FoldClaim (T a seed))
    (old : p.eval xs = spine fields (prior a seed f)) (witness : W.eval xs = vecBytes f.witness) :
    (rewriteLast W fields.length p).eval xs = spine fields ((CanonicalStageWire.foldClaim a seed).encode f) := by
  induction fields generalizing p with
  | nil =>
    simp only [spine,List.foldr_nil,List.length_nil,rewriteLast] at old ⊢
    exact restore_eval a seed W p xs f old witness
  | cons b bs ih =>
    have h : p.eval xs = frame b (spine bs (prior a seed f)) := old
    have tail : p.snd.eval xs = spine bs (prior a seed f) := by simp only [Expr.eval.eq_3,h,Split.snd_frame]
    simp only [List.length_cons,rewriteLast,Expr.eval.eq_4,Expr.eval.eq_2,h,Split.fst_frame,ih _ tail]
    rfl

def partialSummary (r : Opened (T a seed)) := spine (summaryFields a seed r) (prior a seed r.predecessor)

theorem fullSummary (r : Opened (T a seed)) : summary a seed (.inl r) =
    false :: spine (summaryFields a seed r) ((CanonicalStageWire.foldClaim a seed).encode r.predecessor) := by simp only [summary,spine]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPriorBytes
