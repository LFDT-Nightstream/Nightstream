import ProtogaLattice.Proofs.Folding.Lane.Extraction.ShortTape.Extraction
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Density

/-!
# Loss of the short-tape extractor in the original v1 experiment
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction

open AdaptiveFoldGame Protocols.IVC Finset Fintype
open scoped BigOperators

set_option maxRecDepth 3000

attribute [local irreducible] paths prefixes Params.nega64ChallengeSet

local notation "C" => Params.nega64ChallengeSet.C

open Classical in
noncomputable def indicator (p : Prop) : ℝ := if p then 1 else 0

theorem indicator_le {p q : Prop} (h : p → q) : indicator p ≤ indicator q := by
  classical
  by_cases hp : p
  · simp [indicator,hp,h hp]
  · by_cases hq : q <;> simp [indicator,hp,hq]

theorem indicator_mean {α : Type} [Fintype α] (p : α → Prop) [DecidablePred p] :
    (𝔼 x, indicator (p x)) = ((univ.filter p).card : ℝ)/Fintype.card α := by
  classical
  rw [Fintype.expect_eq_sum_div_card]
  apply congrArg (· / (Fintype.card α : ℝ))
  rw [Finset.natCast_card_filter]
  apply Finset.sum_congr rfl; intro i _
  by_cases h : p i <;> simp [indicator,h]

theorem indicator_cast (p : Prop) [Decidable p] : indicator p = ((if p then 1 else 0 : ℚ) : ℝ) := by
  by_cases h : p <;> simp [indicator,h]

theorem miss_cast (good : Finset ↥paths) (t : RetryBlocks.Tape paths.card) :
    indicator (∀ e i, RetryBlocks.pathAt t e i ∉ good) = (RetryBlocks.miss good t : ℝ) := by
  classical
  unfold RetryBlocks.miss
  exact indicator_cast _

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

noncomputable def failureAt (y : Path) (b : Coins) : ℝ :=
  indicator (accepts seed s pr y ∧ ¬ recovered seed s (onPath seed s pr y b))

theorem sparse :
    (𝔼 y : ↥paths, 𝔼 b, failureAt seed s pr y.val b) ≤ (acceptanceRate seed s pr : ℝ) := by
  classical
  have upper : (𝔼 y : ↥paths, 𝔼 b, failureAt seed s pr y.val b) ≤
      𝔼 y : ↥paths, indicator (accepts seed s pr y.val) := by
    apply expect_le_expect; intro y _
    rw [← Fintype.expect_const (ι := Coins) (indicator (accepts seed s pr y.val))]
    exact expect_le_expect fun b _ => indicator_le And.left
  apply upper.trans_eq
  rw [indicator_mean,RetryBlocks.selected_card paths (accepts seed s pr),Fintype.card_coe]
  simp only [acceptanceRate,Rat.cast_div,Rat.cast_natCast]

noncomputable def error : ℝ := 1/2^121+1/2^128

theorem retry_point (p : Prefix) (x : Fin (Finset.card C)) (won : Cycle.wins seed s pr p x)
    (cap : s.2.folds<64) (b : Coins) :
    failureAt seed s pr (join p x) b ≤
      (RetryBlocks.miss (RetryBlocks.opportunities seed s pr (Cycle.rewind p x)) (privateTape b) : ℝ) := by
  classical
  let t := Cycle.rewind p x
  let good := RetryBlocks.opportunities seed s pr t
  have search (e : Fin 121) (i : Fin 122 → Bool) (hit : RetryBlocks.pathAt (privateTape b) e i ∈ good) :
      recovered seed s (output seed s pr t b) := by
    let n := drawIndex.symm (e,i)
    have atN : retry b n = RetryBlocks.pathAt (privateTape b) e i := by
      simp only [n,retry,Equiv.apply_symm_apply]
    have sol := RetryBlocks.opportunity_break seed s pr p x won (RetryBlocks.pathAt (privateTape b) e i) hit
    apply from_break seed s pr t b cap
    refine ⟨n,?_⟩
    unfold candidate; rw [atN]; exact sol
  rw [failureAt,on_join seed s pr p x ⟨cap,won.1⟩ won b]
  change indicator _ ≤ (RetryBlocks.miss good (privateTape b) : ℝ)
  let outside := ∀ (e : Fin 121) (i : Fin 122 → Bool), RetryBlocks.pathAt (privateTape b) e i ∉ good
  calc
    _ ≤ indicator outside := indicator_le (fun h e i hit => h.2 (search e i hit))
    _ = _ := miss_cast good (privateTape b)

theorem dense_point (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr)
    (p : Prefix) (x : Fin (Finset.card C)) :
    (𝔼 b, failureAt seed s pr (join p x) b) ≤ indicator (x ∈ Cycle.missed seed s pr p) + error := by
  classical
  have nonneg : 0 ≤ error := by unfold error; positivity
  have ind : 0 ≤ indicator (x ∈ Cycle.missed seed s pr p) := by unfold indicator; split <;> norm_num
  by_cases accepted : accepts seed s pr (join p x)
  · by_cases won : Cycle.wins seed s pr p x
    · by_cases valid : validPair seed s pr (Cycle.rewind p x)
      · have good (b : Coins) := from_pair seed s pr (Cycle.rewind p x) b accepted.1 valid
        have z (b : Coins) : failureAt seed s pr (join p x) b = 0 := by
          rw [failureAt,on_join seed s pr p x accepted won b]; simp [indicator,good b]
        simp only [z,expect_const_zero]; linarith
      · have bound := RetryBlocks.collision_miss seed s pr p x accepted.1 won valid dense
        have hit := expect_le_expect (s := (univ : Finset Coins)) fun b _ => retry_point seed s pr p x won accepted.1 b
        exact (hit.trans bound).trans (le_add_of_nonneg_left ind)
    · have here : x ∈ Cycle.missed seed s pr p := mem_filter.mpr ⟨mem_univ _,accepted.2,won⟩
      have ceiling : (𝔼 b, failureAt seed s pr (join p x) b) ≤ (1:ℝ) := by
        rw [← Fintype.expect_const (ι := Coins) (1:ℝ)]
        apply expect_le_expect; intro b _
        unfold failureAt indicator; split <;> norm_num
      rw [indicator,ite_eq_left here]; linarith
  · have z (b : Coins) : failureAt seed s pr (join p x) b = 0 := by simp [failureAt,indicator,accepted]
    simp only [z,expect_const_zero]; linarith

theorem dense_row (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) (p : Prefix) :
    (𝔼 x : Fin (Finset.card C), 𝔼 b, failureAt seed s pr (join p x) b) ≤ (1:ℝ)/5^64 + error := by
  classical
  let bad := Cycle.missed seed s pr p
  have small := (Cycle.row_bounds seed s pr p).2
  have ht := expect_le_expect (s := (univ : Finset (Fin (Finset.card C)))) fun x _ => dense_point seed s pr dense p x
  have : Nonempty (Fin (Finset.card C)) := Fin.pos_iff_nonempty.mp (by rw [Cycle.count]; positivity)
  have badMean {α : Type} [Fintype α] [DecidableEq α] (ss : Finset α) :
      (𝔼 x : α, indicator (x ∈ ss)) = (ss.card : ℝ)/(Fintype.card α) := by
    rw [indicator_mean]; simp
  have mean := badMean bad
  rw [Fintype.card_fin] at mean
  have den := congrArg (fun k : ℕ => (bad.card : ℝ)/(k:ℝ)) Cycle.count
  have fixed := mean.trans den
  simp only [Nat.cast_pow,Nat.cast_ofNat] at fixed
  change (𝔼 x : Fin (Finset.card C), 𝔼 b, failureAt seed s pr (join p x) b) ≤
    (𝔼 x : Fin (Finset.card C), (indicator (x ∈ bad)+error)) at ht
  rw [expect_add_distrib,Fintype.expect_const,fixed] at ht
  have cast : (bad.card : ℝ) ≤ 1 := by exact_mod_cast small
  exact ht.trans (add_le_add (div_le_div_of_nonneg_right cast (by positivity : (0:ℝ) ≤ 5^64)) le_rfl)

theorem row_path (z : ↥prefixes × Fin (Finset.card C)) : (rows.symm z).val = join z.1.val z.2 := by
  rcases z with ⟨⟨⟨g,a,f⟩,mem⟩,x⟩; rfl

theorem mean_product {α β : Type} [Fintype α] [Fintype β] (f : α × β → ℝ) :
    (𝔼 z, f z) = 𝔼 a, 𝔼 b, f (a,b) := by rw [← univ_product_univ,expect_product]

theorem dense_mean (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) :
    (𝔼 y : ↥paths, 𝔼 b, failureAt seed s pr y.val b) ≤ (1:ℝ)/5^64+error := by
  let test (y : ↥paths) := 𝔼 b, failureAt seed s pr y.val b
  let pair (z : ↥prefixes × Fin (Finset.card C)) := 𝔼 b, failureAt seed s pr (join z.1.val z.2) b
  have equal : (𝔼 z, pair z) = (𝔼 y, test y) := Fintype.expect_equiv rows.symm pair test (fun z => by simp only [pair,test,row_path])
  change (𝔼 y, test y) ≤ _
  rw [← equal,mean_product pair]
  have : Nonempty ↥prefixes := paths_nonempty.to_subtype.map (fun y : ↥paths => (rows y).1)
  exact (expect_le_expect (s := (univ : Finset ↥prefixes)) (fun z _ => dense_row seed s pr dense z.val)).trans_eq (Fintype.expect_const _)

def loss : ℚ := max (Params.v1BindThreshold 236) (1/(5:ℚ)^64+1/2^121+1/2^128)

theorem mean_bound :
    (𝔼 y : ↥paths, 𝔼 b, failureAt seed s pr y.val b) ≤ (loss : ℝ) := by
  by_cases d : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr
  · have le : (1/(5:ℚ)^64+1/2^121+1/2^128) ≤ loss := le_max_right ..
    have r := (Rat.cast_le (K := ℝ)).mpr le
    push_cast at r
    apply (dense_mean seed s pr d).trans
    simpa only [error,add_assoc] using r
  · have le : acceptanceRate seed s pr ≤ loss := (le_of_not_ge d).trans (le_max_left ..)
    exact (sparse seed s pr).trans ((Rat.cast_le (K := ℝ)).mpr le)

theorem loss_eq : loss = Params.v1BindThreshold 236 := by
  apply max_eq_left
  rw [Params.v1BindThreshold,Params.v1_bindStepError]
  norm_num [Params.v1Modulus]

theorem loss_lt : loss < 1/2^119 := by
  rw [loss_eq]
  exact (Params.v1_bindThreshold_le (U := 236) (by decide)).2.2.1.trans (by norm_num : (3/2^121 : ℚ) < 1/2^119)

theorem bit_mean {n : ℕ} (f : (Fin n → Bool) → Prop) [DecidablePred f] :
    ((((univ.filter f).card : ℚ)/2^n : ℚ) : ℝ) = 𝔼 b, indicator (f b) := by
  rw [indicator_mean]; simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Rat.cast_div,Rat.cast_natCast,
    Rat.cast_pow,Rat.cast_ofNat,Nat.cast_pow,Nat.cast_ofNat]

theorem failure_eq {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (r : Fin (bits (seedBits seed).length) → Bool)
    (y : Path) : (failure wire A (extract wire A) seed r y : ℝ) =
    𝔼 b, failureAt seed (A.statement seed r) (A.strategy seed r) y b := by
  classical
  let st := A.statement seed r
  let prv := A.strategy seed r
  let input := extractorInput (extractorInput (seedBits seed) (List.ofFn r)) (wire.path.encode y)
  let f (b : Coins) := accepts seed st prv y ∧ ¬ recovered seed st (extract wire A input b)
  calc
    _ = 𝔼 b, indicator (f b) := bit_mean f
    _ = _ := Finset.expect_congr rfl fun b _ =>
      congrArg (fun o => indicator (accepts seed st prv y ∧ ¬recovered seed st o)) (replay seed wire A r y b)

theorem set_mean {α : Type} (fs : Finset α) (f : α → ℚ) :
    (((∑ y ∈ fs, f y)/(fs.card : ℚ) : ℚ) : ℝ) = 𝔼 y : ↥fs, (f y.val : ℝ) := by
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_coe_sort fs (fun y => (f y : ℝ)),Fintype.card_coe]
  push_cast; rfl

theorem path_average {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (r : Fin (bits (seedBits seed).length) → Bool) :
    (∑ y ∈ paths, failure wire A (extract wire A) seed r y)/paths.card ≤ loss := by
  apply (Rat.cast_le (K := ℝ)).mp
  calc
    _ = 𝔼 y : ↥paths, (failure wire A (extract wire A) seed r y.val : ℝ) := set_mean paths _
    _ = 𝔼 y : ↥paths, 𝔼 b, failureAt seed (A.statement seed r) (A.strategy seed r) y.val b :=
      Finset.expect_congr rfl fun y _ => failure_eq seed wire A r y.val
    _ ≤ _ := mean_bound seed (A.statement seed r) (A.strategy seed r)

/-- The public-coin extractor replays each prover on its original setup, tape and public path.
Its private tape is shorter than 2^27 bits. The loss bound includes rejected and sparse rows. -/
theorem advantage_bound {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) : advantage wire A (extract wire A) ≤ loss := by
  unfold advantage
  apply (div_le_iff₀ (by positivity)).mpr
  calc
    _ ≤ ∑ _ : Fin 32 → UInt8, loss := by
      apply sum_le_sum; intro z _
      dsimp only
      apply (div_le_iff₀ (by positivity)).mpr
      calc _ ≤ ∑ _ : Fin (bits (seedBits (List.ofFn z)).length) → Bool, loss :=
              sum_le_sum fun r _ => path_average _ wire A r
           _ = _ := by simp [mul_comm]
    _ = _ := by rw [sum_const,card_univ,nsmul_eq_mul,mul_comm]

theorem advantage_lt {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) :
    advantage wire A (extract wire A) < 1/2^119 := (advantage_bound wire A).trans_lt loss_lt

/-- Admission charges the full work of decoding the short private tape, replaying the
prover and checking candidate evidence. -/
def Within (wire : Wire) (choose play cost : MachineProfile) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
    cost.Admits (fun _ => width) (extract wire A)

theorem interactive_of_cost (wire : Wire) (choose play cost : MachineProfile) (admitRun : Within wire choose play cost) :
    ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), cost.Admits eBits E ∧ advantage wire A E ≤ loss := by
  intro bits A ok; exact ⟨_,_,admitRun bits A ok,advantage_bound wire A⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction
