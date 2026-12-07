import ProtogaLattice.Proofs.Compression.Akita.Query.Transfer
import Mathlib.Data.Fintype.Prod

/-!
# Exact matches against fixed Akita squeeze bytes

Each uncached reply in the comparison log has nine independent uniform 64-bit words.
The deployed squeeze is a deterministic function of the full absorb string (DR-028 §7).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaQueryMatchLimit

open Circuit CompressedArgument AkitaPoolCount AkitaRootQueries AkitaRootSponge
open CompressedVerifiedFile CompressedOneStepLoss AkitaRootVerifier AkitaQueryCoverage Compression.Game
open scoped BigOperators

attribute [local irreducible] squeezeState Keccak.rateBytes AkitaRootVerifier.read AkitaReplayedRoot.draw

theorem reply_bytes_injective : Function.Injective Reply.bytes := by
  rintro ⟨w,t⟩ ⟨v,u⟩ eq
  have first := congrArg (fun b : Bytes => wordValue (b.take 8)) eq
  have rest := congrArg (fun b : Bytes => b.drop 8) eq
  simp only [Reply.bytes,List.take_left' (length_wordBytes 8 _),wordValue_wordBytes_val (show Params.v1Modulus + 59 ≤ 2^64 by decide)] at first
  simp only [Reply.bytes,List.drop_left' (length_wordBytes 8 _)] at rest
  refine Prod.ext (Fin.ext first) (funext fun i => Fin.ext ?_)
  have slot := congrArg (fun b : Bytes => wordValue ((b.drop (8 * i.val)).take 8)) rest
  simp only [bytes,take_drop_flatMap_wordBytes _ _ (show i.val < (List.ofFn t).length by simp),
    take_drop_flatMap_wordBytes _ _ (show i.val < (List.ofFn u).length by simp),List.getElem_ofFn,
    wordValue_wordBytes_val (show Params.v1Modulus + 59 ≤ 2^64 by decide)] at slot
  exact slot

theorem reply_card : Fintype.card Reply = 2^576 := by
  unfold Reply Tape Word
  simp only [Fintype.card_prod,Fintype.card_fun,Fintype.card_fin]
  change 2^64 * (2^64)^8 = (2:ℕ)^576
  rw [← pow_mul,← pow_add]

attribute [local irreducible] Reply.bytes

def Matched (target : Bytes → Bytes) (log : History) : Prop :=
  ∃ key a, (key,a) ∈ log ∧ a.bytes = target key

open Classical in
noncomputable def answersFor (bs : Bytes) : Finset Reply :=
  Finset.univ.filter fun a => a.bytes = bs

theorem mem_answersFor (a : Reply) (bs : Bytes) : a ∈ answersFor bs ↔ a.bytes = bs := by
  simp only [answersFor,Finset.mem_filter,Finset.mem_univ,true_and]

attribute [local irreducible] answersFor

theorem match_density (bs : Bytes) :
    ((answersFor bs).card : ℝ) / Fintype.card Reply ≤ 1 / ((2^576 : ℕ) : ℝ) := by
  have card : (answersFor bs).card ≤ 1 := by
    apply Finset.card_le_one.mpr
    intro x hx y hy
    exact reply_bytes_injective (((mem_answersFor x bs).mp hx).trans ((mem_answersFor y bs).mp hy).symm)
  have h := density_le (answersFor bs) 1 card
  simpa only [reply_card,Nat.cast_one] using h

theorem adaptive_match (target : Bytes → Bytes) (predict : Bytes → Weights)
    (ask : History → Option Bytes) (s : Strategy History) (q : ℕ) (log : History) (clear : ¬ Matched target log) :
    prob s (queries predict ask q log) (Matched target) ≤ q / ((2^576 : ℕ) : ℝ) := by
  classical
  induction q generalizing log with
  | zero => simp only [queries,prob,ite_eq_right clear,Nat.cast_zero,zero_div,le_refl]
  | succ q ih =>
    have next : (q : ℝ) / ((2^576 : ℕ) : ℝ) ≤ (q+1 : ℕ) / ((2^576 : ℕ) : ℝ) :=
      div_le_div_of_nonneg_right (by exact_mod_cast Nat.le_succ q) (Nat.cast_nonneg _)
    simp only [queries]
    split
    · simp only [prob,ite_eq_right clear]
      exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    · rename_i key _
      have safe (a : Reply) (ne : a.bytes ≠ target key) : ¬ Matched target ((key,a)::log) := by
        rintro ⟨k,b,inside,matched⟩
        rcases List.mem_cons.mp inside with eq | old
        · cases eq; exact ne matched
        · exact clear ⟨k,b,old,matched⟩
      split
      · rename_i a cached
        have found := List.lookup_eq_some_iff.mp cached
        obtain ⟨pre,post,eq,_⟩ := found
        exact (ih _ (safe a (fun matched => clear ⟨key,a,by rw [eq]; simp,matched⟩))).trans next
      · let hits := answersFor (target key)
        have each (a : Reply) :
            prob s (queries predict ask q ((key,a)::log)) (Matched target) ≤
              (if a ∈ hits then (1 : ℝ) else 0) + q / ((2^576 : ℕ) : ℝ) := by
          by_cases mem : a ∈ hits
          · rw [ite_eq_left mem]
            exact (prob_le_one ..).trans (le_add_of_nonneg_right (by positivity))
          · rw [ite_eq_right mem,zero_add]
            exact ih _ (safe a (fun h => mem ((mem_answersFor a _).mpr h)))
        simp only [prob]
        apply (Finset.expect_le_expect fun a _ => each a).trans
        rw [Finset.expect_add_distrib,Fintype.expect_const,Finset.expect_eq_sum_div_card,Finset.sum_boole,Finset.card_univ]
        simp only [Finset.filter_mem_eq_inter,Finset.univ_inter]
        have bound := match_density (target key)
        change (hits.card : ℝ) / Fintype.card Reply ≤ _ at bound
        rw [Nat.cast_add,Nat.cast_one,add_div,add_comm ((q : ℝ) / ((2^576 : ℕ) : ℝ))]
        exact add_le_add_left bound _

def deployedBytes (key : Bytes) : Bytes :=
  ((squeezeState key).map (Keccak.rateBytes 72)).getD []

variable {e k : ℕ} (K : Registry e k)

theorem accepted_cases (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    (raw : List Bool) (f : File K.statements) (decoded : K.decode raw = some f) (log : History) :
    Unmatched K f log ∨ Matched deployedBytes log := by
  obtain ⟨bs,_,checked⟩ := Option.bind_eq_some_iff.mp decoded
  obtain ⟨_,pass⟩ := Option.filter_eq_some_iff.mp checked
  simp only [CompressedVerifiedFile.accepted,Bool.and_eq_true] at pass
  have verified := pass.2
  rw [fixed] at verified
  obtain ⟨_,r,d,parsed,drawn,_,_⟩ := (AkitaReplayedRoot.accepted ..).mp verified
  have replayed := drawn
  unfold AkitaReplayedRoot.draw at replayed
  obtain ⟨desc,registered,replayed⟩ := Option.bind_eq_some_iff.mp replayed
  let key := keyBytes f.draws.sessionBytes desc r d
  by_cases hit : Matches log key d
  · obtain ⟨a,member,same⟩ := hit
    have state := ((replay_iff ..).mp replayed).2.1
    exact Or.inr ⟨key,a,member,by simpa only [deployedBytes,key,keyBytes,state,Option.map_some,Option.getD_some] using same⟩
  · exact Or.inl ⟨r,d,desc,parsed,registered,drawn,hit⟩

theorem selected_le_unmatched (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    {Ω : Type} [Fintype Ω] (raw : Ω → List Bool) (log : Ω → History)
    (predict : Bytes → Weights) (ask : History → Option Bytes) (s : Strategy History) (q : ℕ)
    (selected : Ω → File K.statements → Prop)
    (law : ∀ event, chance (fun t => event (log t)) = prob s (queries predict ask q []) event) :
    chance (fun t => K.OnAccepted (raw t) (selected t)) ≤
      chance (fun t => K.OnAccepted (raw t) fun f => selected t f ∧ Unmatched K f (log t)) + q / ((2^576 : ℕ) : ℝ) := by
  classical
  have small := adaptive_match deployedBytes predict ask s q [] (by simp [Matched])
  rw [← law] at small
  apply LE.le.trans _ (add_le_add_right small _)
  unfold chance
  rw [← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  have cases : K.OnAccepted (raw t) (selected t) →
      K.OnAccepted (raw t) (fun f => selected t f ∧ Unmatched K f (log t)) ∨ Matched deployedBytes (log t) := by
    rintro ⟨f,ok,select⟩
    exact (accepted_cases K remaining fixed _ _ ok _).imp_left (fun h => ⟨f,ok,select,h⟩)
  split_ifs <;> norm_num
  tauto

theorem coupled_limit (remaining : AkitaReplayedRoot.RemainingVerifier)
    (fixed : K.verifyOpening = verify (AkitaReplayedRoot.checkDraw remaining))
    {Coins : Type} [Fintype Coins] (raw : Coins → List Bool) (selected : Coins → File K.statements → Prop)
    (q : ℕ) (joint : AkitaQueryTransfer.Coupling Coins q) :
    chance (fun t => K.OnAccepted (raw t) (selected t)) ≤
      (𝔼 p, chance (fun t => K.OnAccepted (raw (joint.coins p t)) fun f =>
        selected (joint.coins p t) f ∧ Unmatched K f (joint.log p t))) + q / ((2^576 : ℕ) : ℝ) := by
  rw [← joint.coins_law (fun t => K.OnAccepted (raw t) (selected t))]
  have h := Finset.expect_le_expect (s := Finset.univ) fun p _ =>
    selected_le_unmatched K remaining fixed (raw ∘ joint.coins p) (joint.log p)
      (joint.predict p) (joint.ask p) (joint.strategy p) q (selected ∘ joint.coins p) (joint.log_law p)
  rwa [Finset.expect_add_distrib,Fintype.expect_const] at h

end ProtogaLattice.Exec.IVC.Lane.AkitaQueryMatchLimit
