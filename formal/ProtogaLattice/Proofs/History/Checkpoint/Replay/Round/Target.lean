import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Order
import ProtogaLattice.Proofs.Security.Oracle.OrderedReplies

/-! # Joint probability of six sumcheck replies matching a preset target -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundOrder
open AdaptiveFoldGame CheckpointPermutation CheckpointChainOrigin CheckpointRoundBlock CheckpointPresetReturn
open RoK PermQuery Finset
open scoped Classical BigOperators
local notation "Q" => Params.v1Modulus
local notation "E" => CheckpointGamma.E
attribute [local irreducible] Params.v1Modulus

private noncomputable def fiber (e : E) := univ.filter fun b : Block => decode b = e

private theorem width (e : E) : (fiber e).card ≤ Q^14 := by
  let tail (b : Block) : (Fin 10 → Fin Q) × (Fin 4 → Fin Q) :=
    (fun i => b.1 ⟨i.val+2,by have := i.isLt; change _ < 12; omega⟩, b.2)
  have inj : Set.InjOn tail ↑(fiber e) := by
    intro x hx y hy eq
    have de := (mem_filter.mp hx).2.trans (mem_filter.mp hy).2.symm
    apply Prod.ext
    · funext i
      have first := congrArg (fun e : E => e.re) de
      have second := congrArg (fun e : E => e.im) de
      have rest (j : Fin 10) := congrArg (fun z => (z : (Fin 10 → Fin Q) × (Fin 4 → Fin Q)).1 j) eq
      fin_cases i <;> first | exact first | exact second | exact rest 0 | exact rest 1 | exact rest 2 | exact rest 3 | exact rest 4 | exact rest 5 | exact rest 6 | exact rest 7 | exact rest 8 | exact rest 9
    · exact congrArg (fun z : (Fin 10 → Fin Q) × (Fin 4 → Fin Q) => z.2) eq
  have bound := card_le_card_of_injOn tail (t := univ) (fun _ _ => mem_univ _) inj
  simpa [Fintype.card_prod,← pow_add] using bound

private theorem captured (h : History) (tr : Trace) (xs : List E)
    (sub : xs.Sublist ((newForward h tr).map readWords)) :
    OrderedReplies.ordered (xs.map fiber) h tr := by
  induction tr generalizing h xs with
  | nil => cases sub; rfl
  | cons pair tr ih =>
    obtain ⟨t,u⟩ := pair
    cases xs with
    | nil => trivial
    | cons v vs =>
      cases t with
      | inr y => exact Or.inl (ih _ _ sub)
      | inl x =>
        by_cases old : Known h (.inl x)
        · simp only [newForward,old,↓reduceIte] at sub
          exact Or.inl (ih _ _ sub)
        · simp only [newForward,old,↓reduceIte,List.map_cons] at sub
          cases sub with
          | cons _ hs => exact Or.inl (ih _ _ hs)
          | cons_cons _ hs =>
            exact Or.inr ⟨⟨_,rfl,old⟩,mem_filter.mpr ⟨mem_univ _,rfl⟩,ih _ _ hs⟩

theorem fixed_target {α : Type} (h : History) (A : OracleComp (PermQuery Block) Block α)
    (n : ℕ) (budget : A.QueryBound n) (xs : List E) (room : (dom h).card + n < Q^16) :
    (#{p : Equiv.Perm Block | Agrees p h ∧ xs.Sublist ((newForward h (A.trace (answer p))).map readWords)} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h} ≤ (n.choose xs.length : ℚ) *
        ((Q^14 : ℕ) / ((Q^16 - (dom h).card - n : ℕ) : ℚ))^xs.length := by
  let d := Q^16 - (dom h).card - n
  have wd (F : Finset Block) (hm : F ∈ xs.map fiber) : #F ≤ Q^14 := by
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hm
    exact width v
  have count := OrderedReplies.rate budget h (xs.map fiber) (Q^14) d wd (by dsimp [d]; omega)
    (by rw [CheckpointLambdaUniform.block_card]; dsimp [d]; omega)
    (by rw [CheckpointLambdaUniform.block_card]; dsimp [d]; omega)
  simp only [List.length_map] at count
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_)) (Nat.cast_nonneg _)) count
  intro p hp
  obtain ⟨agree,sub⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,agree,captured _ _ _ sub⟩
open Kind14History Protocols.IVC LaneCost CheckpointSetupProjection

def WindowHit (start count : ℕ) {α : Type} (preset : History) (z : Seed) (A : OracleComp (PermQuery Block) Block α)
    (targets : Finset (List E)) (p : Equiv.Perm Block) : Prop :=
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ known preset (A.trace (answer p))) ∧
    ∃ f : FoldClaim k.lane.types,
      (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ known preset (A.trace (answer p))) ∧ ((List.ofFn (verifierRho k f p)).drop start).take count ∈ targets

abbrev TargetHit {α : Type} (preset : History) (z : Seed) (A : OracleComp (PermQuery Block) Block α)
    (targets : Finset (List E)) (p : Equiv.Perm Block) := WindowHit 2 6 preset z A targets p

theorem window_rate (start count : ℕ) {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (targets : Finset (List E)) (lengths : ∀ xs ∈ targets, xs.length = count) (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ WindowHit start count h z (A z) targets p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      #targets * ((n.choose count : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^count) := by
  let D := (#{p : Equiv.Perm Block | Agrees p h} : ℚ)
  let b := (n.choose count : ℚ) * ((Q^14 : ℕ) / ((Q^16-(dom h).card-n : ℕ) : ℚ))^count
  let miss := fun z => univ.filter fun p => Agrees p h ∧ OrderFailure h z (A z) p
  have step (z : Seed) :
      (#{p : Equiv.Perm Block | Agrees p h ∧ WindowHit start count h z (A z) targets p} : ℚ)/D ≤
        (#(miss z) : ℚ)/D + #targets*b := by
    let atTarget := fun xs : List E => univ.filter fun p => Agrees p h ∧
      xs.Sublist ((newForward h ((A z).trace (answer p))).map readWords)
    have cover : (univ.filter fun p => Agrees p h ∧ WindowHit start count h z (A z) targets p) ⊆
        miss z ∪ targets.biUnion atTarget := by
      intro p hp
      obtain ⟨agree,a,setup,f,logged,hit⟩ := (mem_filter.mp hp).2
      let k : KeyInput := ⟨z,a⟩
      by_cases sub : (((List.ofFn (verifierRho k f p)).drop start).take count).Sublist ((newForward h ((A z).trace (answer p))).map readWords)
      · exact mem_union_right _ (mem_biUnion.mpr ⟨_,hit,mem_filter.mpr ⟨mem_univ _,agree,sub⟩⟩)
      · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,agree,a,setup,f,roundSuffix k f,logged,fun ordered => sub ((List.take_sublist ..).trans ((List.drop_sublist ..).trans ((physical_rounds k f p).trans (ordered.map readWords))))⟩)
    have cards := ((card_le_card cover).trans (card_union_le _ _)).trans
      (Nat.add_le_add_left (card_biUnion_le (s := targets) (t := atTarget)) _)
    calc
      _ ≤ ((#(miss z) + ∑ xs ∈ targets, #(atTarget xs) : ℕ) : ℚ)/D :=
        div_le_div_of_nonneg_right (by exact_mod_cast cards) (Nat.cast_nonneg _)
      _ = _ + ∑ xs ∈ targets, (#(atTarget xs) : ℚ)/D := by push_cast; rw [add_div,sum_div]
      _ ≤ _ + ∑ _xs ∈ targets, b := by
        apply add_le_add_right
        apply sum_le_sum
        intro xs hm
        simpa only [lengths xs hm] using fixed_target h (A z) n (budget z) xs room
      _ = _ := by simp
  dsimp only
  apply (expect_le_expect (fun z _ => step z)).trans
  rw [expect_add_distrib,Fintype.expect_const]
  exact add_le_add_left (fold_order h ref consistent A n budget) _

theorem target_rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (targets : Finset (List E)) (lengths : ∀ xs ∈ targets, xs.length = 6) (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ TargetHit h z (A z) targets p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      #targets * ((n.choose 6 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^6) :=
  window_rate 2 6 h ref consistent A n budget targets lengths room

end ProtogaLattice.Exec.IVC.CheckpointRoundOrder
