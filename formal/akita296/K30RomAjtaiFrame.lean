import K30RomPin
import K30RomReach

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols Protocols.IVC Math Relations
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (a : Application) (seed : List UInt8) (ω : Gate.Advice a seed)
local notation "T" => LaneIVC.types (a.lane seed)

section

attribute [local irreducible] Application.lane

structure Line where
  fresh : (T).Fresh
  msg : Point.Round a seed

end

def frame (x : Line a seed) : Gate.Frame a seed :=
  ⟨Start.acc a seed ω, x.fresh, x.msg⟩

def choose (v : Unmix.Vector) (f : Gate.Claim a seed) : Unmix.Vector :=
  if f.folds = 0 then Start.witness a seed ω else v

theorem challenge_eq (x : Line a seed) :
    Gate.Frame.value a seed 1 (frame a seed ω x) =
      Pin.challenge a seed (Pin.pin a seed ω) x.fresh x.msg := by
  simp only [Gate.Frame.value, frame, Point.challenge, Pin.challenge, LaneGammaFork.before,
    LaneHash.toFS, laneStatementTranscript, laneStatementAbsorbs, Pin.pin]

variable (ω' : Gate.Advice a seed)
local notation "s₂" => Start.second a seed ω ω'

def honestLine : Line a seed :=
  ⟨(s₂).fresh, Point.round a seed ((a.lane seed).fold s₂).1⟩

theorem honestLine_pin (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω)
    (next : (a.lane seed).valid (Start.ps a seed ω).zi ω') :
    let x := honestLine a seed ω ω'
    ((a.lane seed).fold s₂).2.acc.r 0 = Pin.challenge a seed (Pin.pin a seed ω) x.fresh x.msg := by
  have mem : ∀ x ∈ negaChallenges Params.v1Modulus 64 2,
      x ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C]
    exact fun _ hx => hx
  have ok := Start.second_honest a seed ω spans valid ω' next
  have verified := Point.verified a seed 1 (s₂).run.acc (s₂).fresh ((a.lane seed).fold s₂).1
    ((a.lane seed).fold s₂).2.acc (LaneIVC.fold_honest (X := a.lane seed) (by decide) (by decide)
      le_rfl (le_refl 2) Params.nega64ChallengeSet mem 0 ok (by decide) (by change 2 ≤ 64; decide)).1
  rw [Start.second_acc] at verified
  dsimp only
  rw [← challenge_eq]
  unfold Gate.Frame.value frame honestLine
  dsimp only
  exact verified

private theorem transfer (f : Gate.Claim a seed) (expected : Gate.Frame a seed) (v : Unmix.Vector)
    (same : Gate.Frame.agrees a seed (Gate.Frame.fromClaim a seed f) expected)
    (solved : Fresh.solves (Fresh.key a seed) (Fresh.target a seed expected.fresh) v) :
    Raw.ShortFresh a seed (Raw.input a seed f).pre v := by
  refine ⟨solved.1, solved.2.trans ?_⟩
  exact funext fun j => congrArg RqC.toRq (congrFun same.2.symm j)

theorem reduce (x : Line a seed) (v : Unmix.Vector)
    (terminal : RunProof (ℓ₀ := 6) (a.lane seed))
    (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Walk.Solver T) (k : ℕ)
    (steps : terminal.steps = 3)
    (guard : ∀ g ans, solver g = some ans → g.Accepted (a.scheme seed) (a.relation seed))
    (reg : Gate.registered a seed ω)
    (pin : terminal.running.r 0 = Pin.challenge a seed (Pin.pin a seed ω) x.fresh x.msg)
    (solved : Fresh.solves (Fresh.key a seed) (Fresh.target a seed x.fresh) v)
    (miss : Gate.missing a seed (choose a seed ω v)
      (Walk.reached a seed 2 terminal W w solver k)) :
    let reach := Walk.reached a seed 2 terminal W w solver
    Gate.conflict a seed 1 (frame a seed ω x) (reach 1) ∨
    Gate.conflict a seed 0 (Gate.Frame.first a seed ω) (reach 0) := by
  obtain ⟨f, hit, accepted, absent⟩ := miss
  obtain ⟨pos, path⟩ := reached_provenance a seed terminal W w solver steps guard hit
  have compareLatest (g : Gate.Claim a seed) (one : g.folds = 1)
      (valid : g.Accepted (a.scheme seed) (a.relation seed)) (eq : g.folded = terminal.running) :=
    Gate.Frame.compare a seed 1 (frame a seed ω x) g one valid (by rw [eq, challenge_eq]; exact pin)
  rcases path with ⟨rfl, eq⟩ | ⟨rfl, g, parent, one, eq, valid, prev⟩
  · rcases compareLatest f pos accepted eq with same | clash
    · apply False.elim
      apply absent
      simp only [choose, pos, Nat.one_ne_zero, ↓reduceIte]
      exact transfer a seed f (frame a seed ω x) v same solved
    · exact .inl ⟨f, hit, clash⟩
  · rcases compareLatest g one valid eq with same | clash
    · have first : f.folded.r 0 = Gate.Frame.value a seed 0 (Gate.Frame.first a seed ω) := by
        rw [prev]
        exact same.1.trans reg.2
      rcases Gate.Frame.compare a seed 0 (Gate.Frame.first a seed ω) f pos accepted first with agree | collision
      · apply False.elim
        apply absent
        simp only [choose, pos, ↓reduceIte]
        exact transfer a seed f (Gate.Frame.first a seed ω) _ agree reg.1
      · exact .inr ⟨f, hit, collision⟩
    · exact .inl ⟨g, parent, clash⟩

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Line
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.frame
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.choose
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.challenge_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.honestLine
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.honestLine_pin
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.reduce
