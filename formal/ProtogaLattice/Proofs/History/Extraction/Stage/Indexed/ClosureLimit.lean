import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Realization
import ProtogaLattice.Proofs.History.Extraction.Stage.Tape.Extent

/-! # Necessary output budget for unrestricted recursive closure on indexed tapes

DR-018 A4. An efficient extractor may return any typed break report. The closure rule
requires the resulting stage machine to serialize that report even when it fails the
break predicate. Each constant reporter uses a singleton coin type.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedClosureLimit

open Protocols.IVC

def singleton {T : Types} (c : Claim T T.RunningWitness) (f : FoldClaim T) : Stage T T.RunningWitness where
  Tape := Unit
  claim _ := c
  pending _ := .fold 1 c.z0 c.zn [] f

def reporter {T : Types} (st : Stage T T.RunningWitness) (b : T.Break) : NifsExtractor st.nifs where
  Coins := Fin 0 → Bool
  run _ _ := .inr b

variable (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
local notation "wire" => StageIndexedTape.wire base

noncomputable def reporterCost := ConstantOutput.profile (StageIndexedRealization.openingWidth a seed base)

theorem efficient (st : Stage (a.lane seed).types (a.lane seed).types.RunningWitness) (b : (a.lane seed).types.Break) :
    extractorEfficient (reporterCost a seed base) wire st.nifs (reporter st b) := by
  let bs := base.opening.encode (.inr b)
  refine ⟨0, Equiv.refl _, fun _ _ => bs, ConstantOutput.admitted_within bs _ ?_ ?_, fun _ _ => rfl⟩
  · exact Nat.add_le_add_right (StageIndexedRealization.opening_le a seed base (.inr b)) 14
  · simp [reporterCost,ConstantOutput.profile]

theorem report_length (stageCost foldCost : MachineProfile)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types) (before : stageAdmitted stageCost wire (singleton c f))
    (closed : Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (stageAdmitted stageCost wire) (extractorEfficient (reporterCost a seed base) wire))
    (b : (a.lane seed).types.Break) :
    (base.stage.encode (c, .done (.broken b))).length ≤ meanOutputBudget stageCost 0 := by
  let st := singleton c f
  let E := reporter st b
  let next := st.next (a.scheme seed) (a.relation seed) E
  let d : next.Tape := ((),Fin.elim0)
  let x := ((StageIndexedTape.wire base).tape next.Tape).encode d
  obtain ⟨run, admissible, result⟩ := closed.next st E before (efficient a seed base st b)
  have exactOutput : run x Fin.elim0 = base.stage.encode (c,.done (.broken b)) := result d
  have input : x.length = 0 := by
    change ((StageIndexedTape.codec (Unit × (Fin 0 → Bool))).encode d).length = 0
    rw [StageIndexedTape.length_eq (Unit × (Fin 0 → Bool)) d]
    simp
  have sum := output_sum_le admissible x
  have one := Finset.single_le_sum (f := fun t => (run x t).length) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ (Fin.elim0 : Fin 0 → Bool))
  simpa only [exactOutput,input,pow_zero,Nat.mul_one] using one.trans sum

theorem report_count (stageCost foldCost : MachineProfile)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types) (before : stageAdmitted stageCost wire (singleton c f))
    (closed : Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (stageAdmitted stageCost wire) (extractorEfficient (reporterCost a seed base) wire)) :
    Params.v1Modulus ^ (64 * 2^19) < 2 ^ (meanOutputBudget stageCost 0 + 1) := by
  let Bits := FiniteStageAdvance.Prefix (meanOutputBudget stageCost 0)
  let pack (b : Fin (2^19) → Fin 64 → Fin Params.v1Modulus) : Bits :=
    ⟨base.stage.encode (c,.done (.broken (fun i => RqC.ofFn (b i)))),
      report_length a seed base stageCost foldCost c f before closed _⟩
  have inj : Function.Injective pack := by
    intro x y same
    have eq := StageTapeExtent.encode_injective base.stage (congrArg Subtype.val same)
    change (c, Pending.done (T := (a.lane seed).types) (.broken (fun i => RqC.ofFn (x i)))) =
      (c, Pending.done (T := (a.lane seed).types) (.broken (fun i => RqC.ofFn (y i)))) at eq
    have body := Extraction.broken.inj (Pending.done.inj (Prod.mk.inj eq).2)
    funext i j
    simpa [RqC.ofFn,RqC.coeff] using congrArg (fun h : (a.lane seed).types.Break => (h i).coeff j) body
  have count := Fintype.card_le_of_injective pack inj
  simp only [Fintype.card_fun,Fintype.card_fin,←pow_mul,Bits] at count
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_of_le count) (FiniteStageChain.prefix_count _).le

theorem half_capacity {q F n : ℕ} (positive : 0 < F)
    (half : 1 ≤ 2 * (1 + (n : ℚ) * ((q : ℚ) / F - 1))) : F^n ≤ 2*q^n := by
  have ratio : 0 ≤ (q : ℚ)/F := by positivity
  have bernoulli := one_add_mul_sub_le_pow (show -1 ≤ (q : ℚ)/F by linarith) n
  have h := half.trans (mul_le_mul_of_nonneg_left bernoulli (by norm_num))
  rw [div_pow, ← mul_div_assoc] at h
  have products := (le_div_iff₀ (show 0 < (F : ℚ)^n by positivity)).mp h
  rw [one_mul] at products
  exact_mod_cast products

theorem bits_required {k q N b : ℕ} (half : (2^k)^N ≤ 2*q^N) (bound : q^N < 2^(b+1)) :
    k*N ≤ b+1 := by
  rw [←pow_mul] at half
  have below : 2^(k*N) < 2^(b+1+1) := by
    rw [pow_succ']
    exact half.trans_lt (Nat.mul_lt_mul_of_pos_left bound (by decide))
  exact Nat.le_of_lt_succ ((Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp below)

theorem necessary_budget (stageCost foldCost : MachineProfile)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types)
    (before : stageAdmitted stageCost wire (singleton c f))
    (closed : Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (stageAdmitted stageCost wire) (extractorEfficient (reporterCost a seed base) wire)) :
    2147483647 ≤ meanOutputBudget stageCost 0 := by
  have half := half_capacity (q := Params.v1Modulus) (F := 2^64) (n := 64*2^19) (by decide)
    (by norm_num [Params.v1Modulus])
  have bound := bits_required half (report_count a seed base stageCost foldCost c f before closed)
  norm_num at bound
  omega

theorem fails_if_short (foldCost : MachineProfile)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types)
    (short : 2 * (base.stage.encode (c,.fold 1 c.z0 c.zn [] f)).length + 29 < 2147483647) :
    let stageCost := ConstantOutput.profile (base.stage.encode (c,.fold 1 c.z0 c.zn [] f)).length
    ¬ Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (stageAdmitted stageCost wire) (extractorEfficient (reporterCost a seed base) wire) := by
  let bs := base.stage.encode (c,.fold 1 c.z0 c.zn [] f)
  intro stageCost closed
  have before : stageAdmitted (ConstantOutput.profile bs.length) wire (singleton c f) :=
    ⟨fun _ _ => bs, ConstantOutput.admitted bs, fun _ => rfl⟩
  have bound := necessary_budget a seed base _ foldCost c f before closed
  simp only [meanOutputBudget,ConstantOutput.profile,Polynomial.eval_add,
    Polynomial.eval_X,Polynomial.eval_ofNat] at bound
  dsimp only [bs] at bound
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedClosureLimit
