import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.LightBaseRecovery

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding
open NightstreamFPrime.Spec.Folding.PiRLC.PaperForkAlgebra
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.HyperNova.Construction2.BoundedDepth (circuitStep)
open NightstreamFPrime.Spec.HyperNova.Construction2.BoundedDepthFolds (freshToLight)
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open IvcWalk (WalkAttempt WalkExtracted WalkSucceeds)
open PublicFoldOracle (FreshWitness)

variable {width : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}
  (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))

noncomputable def rho (a : WalkAttempt width fits) : RingF :=
  LightFork.challenge Fidelity.spongeOracle (freshToLight a.link.fold.fresh) (LightFork.proofOf a.link.fold.proof)

noncomputable def freshFromZero (a : WalkAttempt width fits) (inverse : RingF) : FreshWitness width fits :=
  (lightExtraction ajtai).assignmentModule.smul inverse a.witness

private theorem runningFromFresh_zero (a : WalkAttempt width fits) (inv : RingF)
    (unit : ringFMul (rho a) inv = ringFOne) :
    PublicFoldOracle.runningFromFresh ajtai a (freshFromZero ajtai a inv) =
      (lightExtraction ajtai).assignmentModule.zero := by
  let laws := lightExtraction ajtai
  change laws.assignmentModule.sub a.witness (laws.assignmentModule.smul (rho a)
    (laws.assignmentModule.smul inv a.witness)) = _
  rw [← laws.assignmentLaws.mul_smul, show laws.ring.mul (rho a) inv = laws.ring.one from unit,
    laws.assignmentLaws.one_smul]
  exact laws.assignmentLaws.add_neg _

private theorem default_evaluations (a : WalkAttempt width fits) (base : a.link.fold.input = defaultSlot) :
    (semantics ajtai).evaluations (a.link.fold.key.system ajtai) (lightExtraction ajtai).assignmentModule.zero
      a.link.fold.input.point = #[a.link.fold.input.evaluations] := by
  rw [base]
  exact (StepExtend.defaultSlot_holds (ajtai := ajtai) a.link.fold.key).2.2

theorem rho_unit_of_nonzero (a : WalkAttempt width fits) (nonzero : rho a ≠ ringFZero) :
    ∃ inv : RingF, ringFMul (rho a) inv = ringFOne := by
  have zero : RingRelation.PiRLCAlgebra.Challenge.challengeValid ringFZero :=
    ⟨fun _ => ⟨2,by decide⟩, rfl⟩
  have valid : RingRelation.PiRLCAlgebra.Challenge.challengeValid (rho a) := Fork.readRho_valid _
  let u := LightFork.strongSet.differenceUnit valid zero nonzero
  have eq : RingRelation.PiRLCAlgebra.ForkStrongSet.ring.sub (rho a) ringFZero = rho a := by
    funext i
    change (rho a i + -(0 : F)) = rho a i
    simp
  exact ⟨u.inverse, ((congrArg (fun r => ringFMul r u.inverse) eq).symm).trans u.mul_inverse⟩

private theorem deployed_game (a : WalkAttempt width fits)
    (light : circuitStep a.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai a) :
    (LightFork.game ajtai a.link.fold.key).Succeeds Fidelity.spongeOracle a := by
  have rom := (RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed a).mpr accepted
  change _ = _ ∧ _
  refine ⟨rfl, ?_⟩
  exact (RomModel.succeeds_congr ajtai (by rw [light]; rfl)).mpr rom

private theorem fresh_opening (a : WalkAttempt width fits) (inv : RingF) (unit : ringFMul (rho a) inv = ringFOne)
    (base : a.link.fold.input = defaultSlot) (light : circuitStep a.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai a) :
    (semantics ajtai).commit (freshFromZero ajtai a inv) = a.link.fold.fresh.commitments ⟨0,by decide⟩ ∧
    (semantics ajtai).projectPublicInput (freshFromZero ajtai a inv) = a.link.fold.fresh.publicInputs ⟨0,by decide⟩ := by
  let laws := lightExtraction ajtai
  let fresh := a.link.fold.fresh
  let start := a.link.start.1
  let weights := Light.Rlc.pair (rho a) laws.ring.one
  have startEq : start = defaultSlot := accepted.2.1.symm.trans base
  have holds := (LightFork.succeeds_holds ajtai (deployed_game ajtai a light accepted)).2.2.1
  have c : (semantics ajtai).commit a.witness = linearCombination laws.ring laws.commitmentModule weights
      (Light.Rlc.pair (fresh.commitments ⟨0,by decide⟩) start.commitment) :=
    holds.1.trans (laws.combineCommitment_eq _ _)
  have x : (semantics ajtai).projectPublicInput a.witness = linearCombination laws.ring laws.publicInputModule weights
      (Light.Rlc.pair (fresh.publicInputs ⟨0,by decide⟩) start.publicInput) :=
    holds.2.1.trans (laws.combinePublicInput_eq _ _)
  have left : laws.ring.mul inv (rho a) = laws.ring.one := (laws.ringLaws.mul_comm _ _).trans unit
  change (semantics ajtai).commit (laws.assignmentModule.smul inv a.witness) = _ ∧
    (semantics ajtai).projectPublicInput (laws.assignmentModule.smul inv a.witness) = _
  have cm : (semantics ajtai).commit (laws.assignmentModule.smul inv a.witness) =
      laws.commitmentModule.smul inv ((semantics ajtai).commit a.witness) := laws.commitMap.map_smul _ _
  have xm : (semantics ajtai).projectPublicInput (laws.assignmentModule.smul inv a.witness) =
      laws.publicInputModule.smul inv ((semantics ajtai).projectPublicInput a.witness) := laws.publicInputMap.map_smul _ _
  rw [cm, xm, c, x, startEq]
  dsimp only [weights]
  rw [Light.Rlc.linearCombination_pair, Light.Rlc.linearCombination_pair,
    show (defaultSlot (logicalWidth := width) (publicFits := fits)).commitment = laws.commitmentModule.zero from rfl,
    show (defaultSlot (logicalWidth := width) (publicFits := fits)).publicInput = laws.publicInputModule.zero from rfl,
    laws.commitmentLaws.smul_zero, laws.publicInputLaws.smul_zero,
    laws.commitmentLaws.add_zero, laws.publicInputLaws.add_zero, laws.commitmentLaws.add_zero,
    laws.publicInputLaws.add_zero, ← laws.commitmentLaws.mul_smul, ← laws.publicInputLaws.mul_smul,
    left, laws.commitmentLaws.one_smul, laws.publicInputLaws.one_smul]
  exact ⟨rfl, rfl⟩

def FreshChecks (a : WalkAttempt width fits) (fresh : FreshWitness width fits) : Prop :=
  (semantics ajtai).normBounded productionGlobalParams.b fresh ∧
  (semantics ajtai).ccsSatisfied (freshStatement a.link.fold.key.relation a.link.fold.fresh).constraintSystem fresh

theorem default_extract_iff (a : WalkAttempt width fits) (inv : RingF)
    (unit : ringFMul (rho a) inv = ringFOne) (base : a.link.fold.input = defaultSlot)
    (light : circuitStep a.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai a) :
    WalkExtracted ajtai a ((lightExtraction ajtai).assignmentModule.zero, freshFromZero ajtai a inv) ↔
      FreshChecks ajtai a (freshFromZero ajtai a inv) := by
  have eq := PublicFoldOracle.straight_line_light_iff ajtai a (freshFromZero ajtai a inv) light accepted
  rw [runningFromFresh_zero ajtai a inv unit] at eq
  rw [eq, and_iff_left (default_evaluations ajtai a base)]
  have opens := fresh_opening ajtai a inv unit base light accepted
  exact ⟨fun h => ⟨h.1.2.2, h.2⟩, fun h => ⟨⟨opens.1, opens.2, h.1⟩, h.2⟩⟩

open RingRelation.EvaluationHomomorphism
open Polynomial

attribute [local implicit_reducible] ZMod fieldModulus
local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩
private abbrev P := Polynomial (ZMod fieldModulus)

private noncomputable def cofactor (p m : P) :=
  (1 / EuclideanDomain.gcd p m) * EuclideanDomain.gcdA p m

noncomputable def inverse (a : WalkAttempt width fits) : RingF :=
  let p := RingFPolynomial.toPolynomial (rho a)
  fun i => ((cofactor p RingFPolynomial.modulus) %ₘ RingFPolynomial.modulus).coeff i.val

private theorem bounded_repr (f : P) (small : f.degree < (ringDegree : WithBot ℕ)) :
    RingFPolynomial.toPolynomial (fun i => f.coeff i.val) = f := by
  ext n
  by_cases inside : n < ringDegree
  · rw [RingFPolynomial.coeff_toPolynomial _ ⟨n, inside⟩]
  · have lower : (ringDegree : WithBot ℕ) ≤ n := by exact_mod_cast Nat.le_of_not_gt inside
    rw [coeff_eq_zero_of_degree_lt (small.trans_le lower)]
    apply coeff_eq_zero_of_degree_lt
    exact (degree_sum_fin_lt (R := ZMod fieldModulus) _).trans_le lower

theorem inverse_spec (a : WalkAttempt width fits) (nonzero : rho a ≠ ringFZero) :
    ringFMul (rho a) (inverse a) = ringFOne := by
  let m := RingFPolynomial.modulus
  let p := RingFPolynomial.toPolynomial (rho a)
  let g := EuclideanDomain.gcd p m
  obtain ⟨v, vr⟩ := rho_unit_of_nonzero a nonzero
  let w := RingFPolynomial.toPolynomial v
  have remainder : (p * w) %ₘ m = 1 := by
    exact (RingFPolynomial.toPolynomial_ringFMul_mod (rho a) v).symm.trans
      ((congrArg RingFPolynomial.toPolynomial vr).trans RingFPolynomial.toPolynomial_one)
  have gd : g ∣ 1 := by
    rw [← remainder, modByMonic_eq_sub_mul_div]
    exact dvd_sub (dvd_mul_of_dvd_left (EuclideanDomain.gcd_dvd_left p m) _) (dvd_mul_of_dvd_left
      (EuclideanDomain.gcd_dvd_right p m) _)
  have normalized : (1 / g) * g = 1 := by
    simpa only [mul_comm g, EuclideanDomain.mod_eq_zero.mpr gd, add_zero] using EuclideanDomain.div_add_mod (1 : P) g
  have bezout : p * cofactor p m + m * ((1/g) * EuclideanDomain.gcdB p m) = 1 := by
    unfold cofactor
    calc
      _ = (1/g) * (p * EuclideanDomain.gcdA p m + m * EuclideanDomain.gcdB p m) := by ring
      _ = 1 := by rw [← EuclideanDomain.gcd_eq_gcd_ab]; exact normalized
  apply RingFPolynomial.toPolynomial_injective
  rw [RingFPolynomial.toPolynomial_ringFMul_mod, RingFPolynomial.toPolynomial_one]
  have small : ((cofactor p m) %ₘ m).degree < (ringDegree : WithBot ℕ) := by
    rw [← RingFPolynomial.degree_modulus]
    exact degree_modByMonic_lt _ RingFPolynomial.modulus_monic
  have repr : RingFPolynomial.toPolynomial (inverse a) = (cofactor p m) %ₘ m := bounded_repr _ small
  change (p * RingFPolynomial.toPolynomial (inverse a)) %ₘ m = 1
  rw [repr]
  have divides : m ∣ p * (cofactor p m %ₘ m) - 1 := by
    refine ⟨-p * (cofactor p m /ₘ m) - (1/g) * EuclideanDomain.gcdB p m, ?_⟩
    rw [modByMonic_eq_sub_mul_div]
    linear_combination bezout
  rw [modByMonic_eq_of_dvd_sub RingFPolynomial.modulus_monic divides]
  apply (modByMonic_eq_self_iff RingFPolynomial.modulus_monic).mpr
  rw [degree_one, RingFPolynomial.degree_modulus]
  exact_mod_cast (show 0 < ringDegree by decide)

section History

open StepRelation TerminalBridge HyperNova.ReverseStages

variable {relation : ProductionKey.LogicalRelation width fits} (keys : Fin 2 → CircuitKey width fits)
  {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth width ≤ 2 ^ cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)

noncomputable def baseAnswer (v : IvcWalk.Visit width fits) : IvcWalk.Answer width fits :=
  let zero := (lightExtraction ajtai).assignmentModule.zero
  match IvcWalk.attemptOf ajtai keys exports v with
  | none => (zero, zero)
  | some a => (zero, freshFromZero ajtai a (inverse a))

noncomputable def answers (v : IvcWalk.Visit width fits) : List (FreshWitness width fits) → List (IvcWalk.Answer width fits)
  | [] => [baseAnswer ajtai keys exports v]
  | w :: tail =>
      let z := PublicFoldOracle.witnessAnswer ajtai keys exports v w
      z :: answers (IvcWalk.back ajtai keys exports v z) tail

noncomputable def ChecksFrom (v : IvcWalk.Visit width fits) : List (FreshWitness width fits) → Prop
  | [] => ∀ a, IvcWalk.attemptOf ajtai keys exports v = some a →
      circuitStep a.link.fold.circuit = .light ∧ a.link.fold.input = defaultSlot ∧
      rho a ≠ ringFZero ∧ FreshChecks ajtai a (freshFromZero ajtai a (inverse a))
  | w :: tail => (∀ a, IvcWalk.attemptOf ajtai keys exports v = some a →
      circuitStep a.link.fold.circuit = .light ∧ PublicFoldOracle.WitnessChecks ajtai a w) ∧
      ChecksFrom (IvcWalk.back ajtai keys exports v (PublicFoldOracle.witnessAnswer ajtai keys exports v w)) tail

private theorem answer_length (v : IvcWalk.Visit width fits) (tape : List (FreshWitness width fits)) :
    (answers ajtai keys exports v tape).length = tape.length + 1 := by
  induction tape generalizing v with
  | nil => rfl
  | cons _ _ ih => simp only [answers, List.length_cons, ih]

private theorem checked_rows (v : IvcWalk.Visit width fits) (tape : List (FreshWitness width fits))
    (checked : ChecksFrom ajtai keys exports v tape) :
    ∀ j < (answers ajtai keys exports v tape).length,
      ¬ StageFails (IvcWalk.attemptOf ajtai keys exports) (IvcWalk.back ajtai keys exports)
        (WalkSucceeds ajtai) (WalkExtracted ajtai) v (answers ajtai keys exports v tape) j := by
  induction tape generalizing v with
  | nil =>
    intro j bound
    have eq : j = 0 := by change j < 1 at bound; omega
    subst j
    rintro ⟨a,z,found,given,wins,failed⟩
    change IvcWalk.attemptOf ajtai keys exports v = some a at found
    obtain ⟨light, base, nonzero, valid⟩ := checked a found
    change some (baseAnswer ajtai keys exports v) = some z at given
    have result := (default_extract_iff ajtai a (inverse a) (inverse_spec a nonzero) base light wins).mpr valid
    rw [← Option.some.inj given] at failed
    exact failed (by simpa [baseAnswer, found] using result)
  | cons w tail ih =>
    intro j bound
    cases j with
    | zero =>
      rintro ⟨a,z,found,given,wins,failed⟩
      change IvcWalk.attemptOf ajtai keys exports v = some a at found
      have good := checked.1 a found
      change some (PublicFoldOracle.witnessAnswer ajtai keys exports v w) = some z at given
      rw [← Option.some.inj given] at failed
      exact failed (by simpa [PublicFoldOracle.witnessAnswer, found] using
        (PublicFoldOracle.straight_line_light_iff ajtai a w good.1 wins).mpr good.2)
    | succ i =>
      change ¬ StageFails _ _ _ _ _ (_ :: _) (i+1)
      rw [stageFails_cons]
      exact ih _ checked.2 i (by simpa [answers] using bound)

theorem checked_history (keysShaped : ∀ k, (keys k).digest.length = 4)
    (control : AppState → AppWitness → Fin 2) (out : IvcSecurity.Output width fits)
    (accepted : Terminal.HoldsFor ajtai keys step control out.1 out.2) (tape : List (FreshWitness width fits))
    (depth : out.1.iteration ≤ tape.length + 2) (checked : ChecksFrom ajtai keys exports (IvcWalk.initial out) tape) :
    IvcWalk.Reaches exports.program out.1 ∨
      ∃ j ≤ tape.length + 1, j < out.1.iteration ∧ IvcWalk.WalkCollision ajtai keys exports
        (visitAfter (IvcWalk.back ajtai keys exports) (IvcWalk.initial out)
          ((answers ajtai keys exports (IvcWalk.initial out) tape).take j)) := by
  let v := IvcWalk.initial out
  let zs := answers ajtai keys exports v tape
  have len : zs.length = tape.length + 1 := answer_length ajtai keys exports v tape
  apply or_iff_not_imp_right.mpr
  intro clear
  have leads := IvcWalk.walk_leads_at_base ajtai keys exports keysShaped zs v
    (IvcWalk.initial_relaxed ajtai keys control out accepted) (by
      change out.1.iteration ≤ zs.length + 1
      rw [len]
      exact depth)
    (fun j bound active collision => clear ⟨j, len ▸ bound, active, collision⟩)
    (checked_rows ajtai keys exports v tape checked)
  exact IvcWalk.reaches_of_leads _ _ _ leads (IvcWalk.trail_lengths ajtai keys exports v zs)

end History

end NightstreamFPrime.Export.BoundedDepth.LightBaseRecovery
