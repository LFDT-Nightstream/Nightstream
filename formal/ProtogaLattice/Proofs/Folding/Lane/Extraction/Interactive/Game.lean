import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec
import ProtogaLattice.Proofs.Folding.Stack.Count
import ProtogaLattice.Spec.Parameters.Ring

/-!
# The public-coin v1 lane extraction experiment

HyperNova Definition 7 and DR-030. A strategy fixes its running and fresh instance after seeing
the seed. The types of its round functions restrict each reply to earlier challenges. The
extractor can replay the prover with its original tape and sees the accepting path's challenges.
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Relations ProtogaLattice.Exec.IVC.AdaptiveFoldGame

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

abbrev Path := (StackPath E 6 25 3 × R) × R × R × R

noncomputable def paths : Finset Path :=
  let field := Finset.univ.image fun v : Fin Q × Fin Q => (⟨v.1, v.2⟩ : E)
  stepTuples (stackPaths field 6 25 3 ×ˢ Params.nega64ChallengeSet.C) Params.nega64ChallengeSet.C

theorem paths_nonempty : paths.Nonempty := by
  have ringSet : Params.nega64ChallengeSet.C.Nonempty := by
    apply Finset.card_pos.mp
    rw [Params.nega64ChallengeSet_C, Params.card_nega64Challenges]
    positivity
  have fieldSet := (Finset.univ_nonempty (α := Fin Q × Fin Q)).image
    (fun v => (⟨v.1, v.2⟩ : E))
  unfold paths stepTuples stackPaths mergedPaths
  refine Finset.Nonempty.product (Finset.Nonempty.product ?_ ringSet)
    (ringSet.product (ringSet.product ringSet))
  exact (fieldSet.piFinset_const.product (fieldSet.piFinset_const.product
    (fieldSet.product fieldSet.piFinset_const))).product fieldSet.piFinset_const

structure Instances (T : Types) where
  folds : ℕ
  running : T.Running
  fresh : T.Fresh

abbrev Statement (seed : List UInt8) := (a : Application) × Instances (a.lane seed).types

abbrev Strategy := StackStepProver R E 6 25 3 6 2 (2 ^ 19) 1

structure Transcript where
  rounds : Fin 25 → Polynomial E
  freshValues : Fin 6 → E
  runningValues : Fin 6 → E
  freshClaims : Fin 2 → R
  runningClaims : Fin 2 → R
  foldCoefficients : Fin 1 → R
  foldPolynomial : MvPolynomial (Fin 1) R
  opening : RelWit R (2 ^ 19)

def transcript (pr : Strategy) (y : Path) : Transcript :=
  let ⟨⟨⟨⟨α, β, γ, pt⟩, lam⟩, σ⟩, δ, f, c⟩ := y
  let front := pr.rp 0
  let back := pr.fold fun _ => (((α, β, γ, pt), lam), σ)
  ⟨(front.sc α β γ).msgs pt, front.v1 α β γ pt, front.v0 α β γ pt,
    front.Y1 α β γ pt lam, front.Y0 α β γ pt lam, back.F δ, back.G δ f,
    back.out δ f (fun _ => c)⟩

def accepts (seed : List UInt8) (s : Statement seed) (pr : Strategy) (y : Path) : Prop :=
  let X := s.1.lane seed
  s.2.folds < X.L ∧
    LaneStepAccepts (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Q 64)
      (binEquiv 19) (X.lay.span.toLayout Q) X.bits (negaNorm Q 64) (X.key.map RqC.toRq)
      X.b (v1LaneGamma (s.2.folds + 1)) X.dk.cs.toSpec X.dk.cs.pubSet
      (X.dk.cs.pubVals s.2.fresh.2) (toLaneAcc X.idx X.bits s.2.running)
      (fun i => RqC.toRq (s.2.fresh.1 i)) pr y

structure Wire where
  statement : (seed : List UInt8) → Encoding (Statement seed)
  path : Encoding Path
  transcript : Encoding Transcript

structure Prover (bits : ℕ → ℕ) where
  statement : (seed : List UInt8) → (Fin (bits (seedBits seed).length) → Bool) → Statement seed
  strategy : (seed : List UInt8) → (Fin (bits (seedBits seed).length) → Bool) → Strategy

def Prover.admitted {bits : ℕ → ℕ} (A : Prover bits) (wire : Wire)
    (chooseCost playCost : MachineProfile) : Prop :=
  (∃ choose : Run bits, chooseCost.Admits bits choose ∧
    ∀ seed r, choose (seedBits seed) r = (wire.statement seed).encode (A.statement seed r)) ∧
  (∃ play : Run (fun _ => 0), playCost.Admits (fun _ => 0) play ∧
    ∀ seed r y, play (extractorInput (extractorInput (seedBits seed) (List.ofFn r))
      (wire.path.encode y)) Fin.elim0 = wire.transcript.encode (transcript (A.strategy seed r) y))

def recovered (seed : List UInt8) (s : Statement seed) (raw : List Bool) : Prop :=
  ∃ o, openingEncoding.decode raw = some o ∧
    match o with
    | .inl (W, w) => (s.1.relation seed).running s.2.folds s.2.running W ∧
        (s.1.relation seed).fresh s.2.fresh w
    | .inr b => (s.1.relation seed).breaks b

open Classical in
noncomputable def failure {aBits eBits : ℕ → ℕ} (wire : Wire) (A : Prover aBits)
    (extract : Run eBits) (seed : List UInt8) (r : Fin (aBits (seedBits seed).length) → Bool)
    (y : Path) : ℚ :=
  let input := extractorInput (extractorInput (seedBits seed) (List.ofFn r)) (wire.path.encode y)
  let bad := Finset.univ.filter fun coins => accepts seed (A.statement seed r) (A.strategy seed r) y ∧
    ¬ recovered seed (A.statement seed r) (extract input coins)
  (bad.card : ℚ) / (2 ^ eBits input.length)

noncomputable def advantage {aBits eBits : ℕ → ℕ} (wire : Wire) (A : Prover aBits)
    (extract : Run eBits) : ℚ :=
  (∑ z : Fin 32 → UInt8, let seed := List.ofFn z
    (∑ r, (∑ y ∈ paths, failure wire A extract seed r y) / paths.card) /
      2 ^ aBits (seedBits seed).length) / Fintype.card (Fin 32 → UInt8)

end ProtogaLattice.Exec.IVC.InteractiveGame
