import K30Unmix
import K30Walk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Raw

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
open Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

structure PrefixData (T : Types) where
  folds : ℕ
  running : T.Running
  fresh : T.Fresh
  proof : T.Proof

abbrev Prefix := PrefixData (a.lane seed).types

def «prefix» : Prefix a seed := ⟨f.folds, f.running, f.fresh, f.proof⟩

structure InputData (T : Types) where
  pre : PrefixData T
  z : Unmix.Vector

abbrev Input := InputData (a.lane seed).types

structure Point where
  c : NegaQ Params.v1Modulus 64
  z : Unmix.Vector

abbrev Pair := Point × Point
abbrev Project := Input a seed → Option Pair

noncomputable section

def input : Input a seed := ⟨«prefix» a seed f, fun j => RqC.toRq (f.witness j)⟩

def claim (pre : Prefix a seed) : FoldClaim (a.lane seed).types :=
  ⟨pre.folds, pre.running, pre.fresh, pre.proof, pre.running, fun _ => RqC.ofRq 0⟩

def actual (i : Input a seed) : Point :=
  ⟨RqC.toRq ((a.lane seed).foldChallenge (claim a seed i.pre)), i.z⟩

def Valid (pre : Prefix a seed) (point : Point) : Prop :=
  point.c ∈ Params.nega64ChallengeSet.C ∧
  (negaNorm Params.v1Modulus 64).vecNorm point.z ≤ 16384 ∧
  ((a.lane seed).key.map RqC.toRq) *ᵥ point.z =
    (fun j => RqC.toRq (pre.running.cm j)) + point.c • (fun j => RqC.toRq (pre.fresh.1 j))

def Good (pre : Prefix a seed) (r : Pair) : Prop :=
  Valid a seed pre r.1 ∧ Valid a seed pre r.2 ∧ r.1.c ≠ r.2.c

def Ready (i : Input a seed) : Prop :=
  Valid a seed i.pre (actual a seed i) ∧
  (negaNorm Params.v1Modulus 64).vecNorm i.z ≤ 16256

def Gap (i : Input a seed) (reply : Option Pair) : Prop :=
  Ready a seed i ∧ ¬ ∃ r, reply = some r ∧ Good a seed i.pre r

def openings (r : Pair) : WitnessPair := interpolate r.1.c r.2.c r.1.z r.2.z

def Root (pre : Prefix a seed) (r : Pair) : Prop :=
  Good a seed pre r ∧ Unmix.Target a seed (claim a seed pre) (openings r)

def delta (r : Pair) (p : Point) : Unmix.Vector :=
  (r.1.c - r.2.c) • p.z + (r.2.c - p.c) • r.1.z + (p.c - r.1.c) • r.2.z

end

#audit_axioms ProtogaLattice.Akita.K30.Raw.PrefixData
#audit_axioms ProtogaLattice.Akita.K30.Raw.Prefix
#audit_axioms ProtogaLattice.Akita.K30.Raw.«prefix»
#audit_axioms ProtogaLattice.Akita.K30.Raw.InputData
#audit_axioms ProtogaLattice.Akita.K30.Raw.Input
#audit_axioms ProtogaLattice.Akita.K30.Raw.Point
#audit_axioms ProtogaLattice.Akita.K30.Raw.Pair
#audit_axioms ProtogaLattice.Akita.K30.Raw.Project
#audit_axioms ProtogaLattice.Akita.K30.Raw.input
#audit_axioms ProtogaLattice.Akita.K30.Raw.claim
#audit_axioms ProtogaLattice.Akita.K30.Raw.actual
#audit_axioms ProtogaLattice.Akita.K30.Raw.Valid
#audit_axioms ProtogaLattice.Akita.K30.Raw.Good
#audit_axioms ProtogaLattice.Akita.K30.Raw.Ready
#audit_axioms ProtogaLattice.Akita.K30.Raw.Gap
#audit_axioms ProtogaLattice.Akita.K30.Raw.openings
#audit_axioms ProtogaLattice.Akita.K30.Raw.Root
#audit_axioms ProtogaLattice.Akita.K30.Raw.delta

end ProtogaLattice.Akita.K30.Raw
