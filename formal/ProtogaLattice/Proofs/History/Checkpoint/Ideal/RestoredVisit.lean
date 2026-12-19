import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialVisit
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RestoredInitial
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Average

/-! # Restoring the first verifier moves after a clean accepted file exposes its input -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointInitialBlock (rawInput)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialAverage (Worlds capLoss restrict_mean)
open CheckpointInitialResample (Completion Reference)
open CheckpointRestoredInitial (splitCompletion withGamma)
open CheckpointGamma (E)
open CheckpointRoundCausal (ch)
open RoK.PermQuery (answer)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (p : World) (r : Submission a seed)
local notation "x₀" => rawInput a seed (Prod.fst r) p
local notation "log₀" => Prod.snd (visitKey a seed A p x₀)
local notation "P" => forward (checkedProgram a seed A)
local notation "cs₀" => profile p x₀

theorem retain (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p) :
    RoK.Agrees p log₀ ∧ x₀ ∉ (log₀).map Prod.fst ∧
      ∀ q : World, RoK.Agrees q log₀ →
        rawInput a seed r.1 q = x₀ ∧ visitKey a seed A p x₀ = visitKey a seed A q x₀ := by
  have accepted := (verified_row a seed p A r).mp ((original_result a seed A p).symm.trans hit)
  obtain ⟨s,site,ag,fresh,_,_,stable⟩ :=
    CheckpointInitialBlock.accepted_history a seed p A r accepted.1 accepted.2 clean
  change (inspect x₀ P []).run (answer p) = .found s at site
  have eq : log₀ = s.before := by simp only [visitKey,site]
  rw [eq]
  refine ⟨ag,fresh,fun q agree => ⟨(stable q agree).1,?_⟩⟩
  have prev := site
  rw [inspect,ite_eq_right (by simp)] at prev
  have same : (inspect x₀ P []).run (answer q) = .found s := by
    rw [inspect,ite_eq_right (by simp)]
    exact locate_stable _ _ _ p q s prev agree
  simp only [visitKey,site,same]

abbrev Test := (Fin 25 → E) → (Fin 6 → E) → E → ℝ

noncomputable def score (test : Test) (q : World) :=
  let v := ch a seed (leafOracle a seed q) r.1
  test v.α v.βlo v.γ

noncomputable def uniform (test : Test) := 𝔼 α, 𝔼 β, 𝔼 γ, test α β γ

theorem joint (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (test : Test) (cs) (good : FreshProfile log₀ x₀ cs) (inh : Nonempty (CheckpointInitialResample.Completion log₀ x₀ cs)) :
    (𝔼 q : CheckpointInitialResample.Completion log₀ x₀ cs, score a seed r test q.val) = uniform test := by
  have original := (retain a seed A p r hit clean).2.2
  let : Nonempty (CheckpointInitialResample.Reference log₀ x₀ cs) := inh.map fun w => (splitCompletion good w).1
  have eq (q : CheckpointInitialResample.Completion log₀ x₀ cs) :
      score a seed r test q.val = test ((splitCompletion good q).2.1)
        ((splitCompletion good q).2.2.1) ((splitCompletion good q).2.2.2.1) := by
    obtain ⟨ha,hb,hg⟩ := CheckpointRestoredInitial.file_challenges good a seed r.1 q
      (original q.val q.property.1).1
    unfold score
    dsimp only
    rw [ha,hb,hg]
  rw [CheckpointRestoredInitial.mean good]
  simp only [eq,CheckpointRestoredInitial.restore,Equiv.apply_symm_apply,Fintype.expect_const,uniform]

theorem distance (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (N : ℕ) (size : (log₀).length ≤ N) (room : N+6 ≤ Params.v1Modulus^12)
    (test : Test) (bounds : ∀ α β γ, test α β γ ∈ Set.Icc (0:ℝ) 1) :
    |(𝔼 q : Worlds log₀, score a seed r test q.val) - uniform test| ≤ capLoss N := by
  obtain ⟨ag,fresh,_⟩ := retain a seed A p r hit clean
  let : Nonempty (Worlds log₀) := ⟨⟨p,ag⟩⟩
  have range : uniform test ∈ Set.Icc (0:ℝ) 1 := by
    exact ⟨expect_nonneg fun _ _ => expect_nonneg fun _ _ => expect_nonneg fun _ _ => (bounds ..).1,
      expect_le univ_nonempty fun _ _ => expect_le univ_nonempty fun _ _ =>
        expect_le univ_nonempty fun _ _ => (bounds ..).2⟩
  have obs (q : World) : score a seed r test q ∈ Set.Icc (0:ℝ) 1 := bounds ..
  rw [abs_sub_le_iff]
  constructor
  · rw [← show (𝔼 _ : Worlds log₀, uniform test) = uniform test from Fintype.expect_const _,←expect_sub_distrib]
    simpa only [zero_add,one_mul] using restrict_mean ⟨p,ag⟩ fresh
      (fun q => score a seed r test q.val - uniform test) 0 le_rfl 1 zero_le_one N size room
      (fun cs good inh => by
        let := inh
        rw [expect_sub_distrib,Fintype.expect_const,joint a seed A p r hit clean test cs good inh,sub_self])
      (fun q _ => (sub_le_self _ range.1).trans (obs q.val).2)
  · rw [← show (𝔼 _ : Worlds log₀, uniform test) = uniform test from Fintype.expect_const _,←expect_sub_distrib]
    simpa only [zero_add,one_mul] using restrict_mean ⟨p,ag⟩ fresh
      (fun q => uniform test - score a seed r test q.val) 0 le_rfl 1 zero_le_one N size room
      (fun cs good inh => by
        let := inh
        rw [expect_sub_distrib,Fintype.expect_const,joint a seed A p r hit clean test cs good inh,sub_self])
      (fun q _ => (sub_le_self _ (obs q.val).1).trans range.2)

local notation "old" => StackChallenges.γ (ch a seed (leafOracle a seed p) (Prod.fst r))

def Returns (x : Block) (q : World) : Prop :=
  ∃ t : Submission a seed, result A (environment a seed q) = some t ∧
    ¬escape a seed A q ∧ rawInput a seed t.1 q = x

private theorem distinct_rate (test : E → Prop) (u : E) (at_u : test u) :
    (𝔼 g : E, indicator (test g ∧ g ≠ u)) = (𝔼 g : E, indicator (test g)) - 1 / (Params.v1Modulus:ℝ)^2 := by
  have point : (𝔼 g : E, if u = g then (1:ℝ) else 0) = 1/(Params.v1Modulus:ℝ)^2 := by
    rw [Fintype.expect_ite_eq u (fun _ => (1:ℝ)),Fq2.card]
    simp [NNRat.smul_def]
  rw [←point,←expect_sub_distrib]
  refine expect_congr rfl fun g _ => ?_
  by_cases eq : u = g
  · have ok : test g := eq ▸ at_u
    have no : ¬(test g ∧ g ≠ u) := fun h => h.2 eq.symm
    rw [indicator,indicator,ite_eq_right no,ite_eq_left ok,ite_eq_left eq,sub_self]
  · rw [indicator,indicator,ite_eq_right eq,sub_zero,and_iff_left (Ne.symm eq)]

theorem gamma (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (good : FreshProfile log₀ x₀ cs₀) :
    ∃ rerun : E → World, rerun old = p ∧
      (𝔼 g : E, indicator (Returns a seed A x₀ (rerun g) ∧ g ≠ old)) =
        (𝔼 g : E, indicator (Returns a seed A x₀ (rerun g))) - 1/(Params.v1Modulus:ℝ)^2 ∧
      ∀ g, let q := rerun g; RoK.Agrees q log₀ ∧ visitKey a seed A p x₀ = visitKey a seed A q x₀ ∧
      (∀ i : Fin 5, CheckpointInitialWalk.path q x₀ i.castSucc = CheckpointInitialWalk.path p x₀ i.castSucc) ∧
      (let c := ch a seed (leafOracle a seed p) r.1
       let d := ch a seed (leafOracle a seed q) r.1
       d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g) ∧
      ∀ t : Submission a seed, result A (environment a seed q) = some t →
        ¬escape a seed A q → rawInput a seed t.1 q = x₀ →
        let c := ch a seed (leafOracle a seed p) r.1
        let d := ch a seed (leafOracle a seed q) t.1
        d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧
          (statement a seed r.1 = statement a seed t.1 ∨
            CheckpointTerminalRows.DigestCollision a seed r.1 t.1) := by
  obtain ⟨ag,_,stable⟩ := retain a seed A p r hit clean
  let base : CheckpointInitialResample.Completion log₀ x₀ cs₀ := ⟨p,ag,rfl⟩
  let rerun := fun g => (withGamma good base g).val
  have back : rerun old = p := by
    have original := (CheckpointRestoredInitial.file_challenges good a seed r.1 base rfl).2.2
    change (withGamma good base old).val = base.val
    apply congrArg Subtype.val
    apply (splitCompletion good).injective
    rw [(CheckpointRestoredInitial.gamma_read good base old).2.2]
    change old = _ at original
    rw [original]
  have again : Returns a seed A x₀ (rerun old) := by
    rw [back]
    exact ⟨r,hit,clean,rfl⟩
  refine ⟨rerun,back,distinct_rate _ _ again,fun g => ?_⟩
  let q := withGamma good base g
  obtain ⟨same,visit⟩ := stable q.val q.property.1
  have restored := CheckpointRestoredInitial.gamma_challenges good a seed base g r.1 r.1 rfl same
  refine ⟨q.property.1,visit,CheckpointRestoredInitial.gamma_prefix good base g,restored.2,?_⟩
  intro t accepted safe key
  obtain ⟨_,ha,hb,hg⟩ := CheckpointRestoredInitial.gamma_challenges good a seed base g r.1 t.1 rfl key
  exact ⟨ha,hb,hg,visit_match a seed A p r q.val t hit accepted clean safe (by rw [key]; exact visit)⟩

theorem cap_at_target : capLoss (2^100) < 1/2^152 := by
  unfold capLoss
  rw [Params.v1Modulus_eq]
  norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
