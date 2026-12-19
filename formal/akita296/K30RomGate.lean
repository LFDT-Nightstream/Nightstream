import K30RomPoint
import K30RomStart
import K30RomTickets

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Gate

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev Ticket (Root Proof Link : Type) := Fresh.PCS.Input Root Proof Link
abbrev Table (Root Proof Link : Type) := Ticket Root Proof Link → Fin (2 ^ 20)
abbrev Slip (Root Proof Link : Type) := Fresh.Receipt (Fresh.PCS.Tag Root Link) (Proof × Proof)

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

abbrev Advice := Fin (a.lane seed).ww → Fin Params.v1Modulus
abbrev Claim := FoldClaim T

section

attribute [local irreducible] Application.lane

structure Frame where
  running : (T).Running
  fresh : (T).Fresh
  msg : Point.Round a seed

end

namespace Frame

def fromClaim (f : Claim a seed) : Frame a seed :=
  ⟨f.running, f.fresh, Point.round a seed f.proof⟩

def first (ω : Advice a seed) : Frame a seed :=
  let ps := Start.ps a seed ω
  ⟨ps.run.acc, ps.fresh, Point.round a seed ((a.lane seed).fold ps).1⟩

def value (k : ℕ) (x : Frame a seed) :=
  Point.challenge a seed k x.running x.fresh x.msg

def agrees (x y : Frame a seed) : Prop :=
  x.running.r 0 = y.running.r 0 ∧ x.fresh.1 = y.fresh.1

def collision (k : ℕ) (x y : Frame a seed) : Prop :=
  value a seed k x = value a seed k y ∧ ¬ agrees a seed x y

theorem compare (k : ℕ) (x : Frame a seed) (f : Claim a seed)
    (pos : f.folds = k) (ok : f.Accepted (a.scheme seed) (a.relation seed))
    (pin : f.folded.r 0 = value a seed k x) :
    agrees a seed (fromClaim a seed f) x ∨ collision a seed k (fromClaim a seed f) x := by
  by_cases same : agrees a seed (fromClaim a seed f) x
  · exact .inl same
  refine .inr ⟨?_, same⟩
  subst k
  exact (Point.verified a seed _ _ _ _ _ ok.1).symm.trans pin

end Frame

section

attribute [local irreducible] Application.lane

structure Extra (Root Proof Link : Type) where
  fresh : (T).Fresh
  msg : Point.Round a seed
  receipt : Slip Root Proof Link

end

variable {Root Proof Link : Type} (ω : Advice a seed)
  (P : Fresh.PCS.Commitment Root Proof Link) (scope : Fresh.Scope)
  (h : Table Root Proof Link) (log : List (Ticket Root Proof Link))

def latest (x : Extra a seed Root Proof Link) : Frame a seed :=
  ⟨Start.acc a seed ω, x.fresh, x.msg⟩

def registered : Prop :=
  Raw.ShortFresh a seed (Start.pre a seed ω) (Start.witness a seed ω) ∧
  (Start.acc a seed ω).r 0 = Frame.value a seed 0 (Frame.first a seed ω)

theorem register (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω) :
    registered a seed ω := by
  refine ⟨Start.short a seed ω spans valid, ?_⟩
  unfold Frame.value Frame.first
  dsimp only
  exact Point.verified a seed 0 (Start.ps a seed ω).run.acc (Start.ps a seed ω).fresh
    ((a.lane seed).fold (Start.ps a seed ω)).1 (Start.acc a seed ω) (Start.verify a seed ω spans valid)

def check (terminal : (T).Running) (x : Extra a seed Root Proof Link) : Prop :=
  registered a seed ω ∧
  terminal.r 0 = Frame.value a seed 1 (latest a seed ω x) ∧
  Fresh.admissible (Fresh.scopedTest (Fresh.PCS.test P) scope) (Fresh.key a seed)
    (Fresh.target a seed x.fresh) x.receipt ∧
  Fresh.paid h (Fresh.target a seed x.fresh) x.receipt

def read (x : Extra a seed Root Proof Link) (f : Claim a seed) : Unmix.Vector :=
  if f.folds = 0 then Start.witness a seed ω
  else Fresh.opener (Fresh.scopedTest (Fresh.PCS.test P) scope) (Fresh.key a seed) log
    (Fresh.target a seed x.fresh) x.receipt

def missing (opener : Claim a seed → Unmix.Vector) (slot : Option (Claim a seed)) : Prop :=
  ∃ f, slot = some f ∧ f.Accepted (a.scheme seed) (a.relation seed) ∧
    ¬ Raw.ShortFresh a seed (Raw.input a seed f).pre (opener f)

end
end ProtogaLattice.Akita.K30.Change.Rom.Gate

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Ticket
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Table
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Slip
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Advice
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Claim
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.fromClaim
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.value
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.agrees
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.collision
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Frame.compare
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.Extra
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.latest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.register
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.check
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.read
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.missing
