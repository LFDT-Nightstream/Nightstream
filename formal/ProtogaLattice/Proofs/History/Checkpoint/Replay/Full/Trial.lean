import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block

/-! # Fixed-width output retries with a file-selected address and an alternative report test -/

namespace ProtogaLattice.Exec.IVC.CheckpointFullTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFullOutput
  CheckpointBlockChosen CheckpointFullRetry Finset Fintype
open CheckpointNestedBlock (win)
open scoped BigOperators
local notation "Q" => Params.v1Modulus
abbrev Coin (slack : ℕ) := Fin (1024+slack) → Bool
abbrev Log := Hist Block

def padding (h : Log) (slack : ℕ) := 1024 - InteractiveGame.sampleWidth (plan blockCodec h).1 0 + slack

theorem width (h : Log) (free : Nonempty (Unused h)) (slack : ℕ) :
    InteractiveGame.sampleWidth (plan blockCodec h).1 (padding h slack) = 1024+slack := by
  have block_card : Fintype.card Block = Q^16 := (Fintype.card_congr blockCodec.symm).trans (Fintype.card_fin _)
  have le : (plan blockCodec h).1 ≤ Q^16 := (size blockCodec h).le.trans ((Fintype.card_subtype_le _).trans_eq block_card)
  have lt : (plan blockCodec h).1 < 2^1024 := le.trans_lt (by decide +kernel)
  have digits := (Nat.log_lt_iff_lt_pow (by decide : 1 < 2) (positive blockCodec h free).ne').2 lt
  unfold padding InteractiveGame.sampleWidth
  omega

def coins (h : Log) (free : Nonempty (Unused h)) (n slack : ℕ) :
    Retry.Tape (Coin slack) n ≃ Retry.Tape (Fin (InteractiveGame.sampleWidth (plan blockCodec h).1 (padding h slack)) → Bool) n :=
  Equiv.cast (by rw [width h free slack])

theorem bias (h : Log) (slack : ℕ) : (1:ℝ)/2^padding h slack ≤ 1/2^slack := by
  apply one_div_le_one_div_of_le (by positivity)
  exact pow_le_pow_right₀ (by norm_num) (by unfold padding; omega)

variable {V : Type} (address : V → World → Block) (bad : World → V → Block → Bool)
open scoped Classical in
noncomputable def readAt (x : Block) (child : World → Option V) (p : World) :=
  (child p).filter fun out => decide (address out p = x)

theorem accepted (x : Block) (child : World → Option V) (p : World) (out : V) :
    readAt address x child p = some out ↔ child p = some out ∧ address out p = x := by
  classical
  simp only [readAt,Option.filter_eq_some_iff,decide_eq_true_eq]

variable {x : Block} {h : Log} (fresh : x ∉ h.map Prod.fst) (child : World → Option V)
include fresh in
theorem unused (p : Completion h) : Nonempty (Unused h) := ⟨⟨p.val x,current_unused fresh p⟩⟩

noncomputable def attempts (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) :=
  pairRun blockCodec fresh (unused fresh p) (readAt address x child) p n (padding h slack) (coins h (unused fresh p) n slack bits)

noncomputable def run (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Option (V × World × V) := do
  let (orig,q,alt) ← (attempts address fresh child p n slack bits).1
  if bad q.val alt (p.val x) then none else some (orig,q.val,alt)

noncomputable def calls (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) :=
  (attempts address fresh child p n slack bits).2

noncomputable def counted (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Option (V × World × V) × ℕ :=
  let (pair,cost) := attempts address fresh child p n slack bits
  let kept := do
    let (orig,q,alt) ← pair
    if bad q.val alt (p.val x) then none else some (orig,q.val,alt)
  (kept,cost)

theorem counted_result (p : Completion h) (n slack : ℕ) (bits) :
    (counted address bad fresh child p n slack bits).1 = run address bad fresh child p n slack bits := rfl

theorem counted_calls (p : Completion h) (n slack : ℕ) (bits) :
    (counted address bad fresh child p n slack bits).2 = calls address fresh child p n slack bits := rfl

theorem count_le (p : Completion h) (n slack : ℕ) (bits) : calls address fresh child p n slack bits ≤ n := by
  unfold calls attempts pairRun
  cases orig : readAt address x child p.val with
  | none => exact Nat.zero_le _
  | some _ =>
    change (CheckpointPathProbe.firstValue _ n _).2 ≤ n
    rw [(CheckpointFullRetry.stats _ _ _).2]
    exact CheckpointNestedBlock.search_calls_le ..

theorem run_result (p : Completion h) (n slack : ℕ) (bits) (orig alt : V) (q : World)
    (hit : run address bad fresh child p n slack bits = some (orig,q,alt)) :
    child p.val = some orig ∧ child q = some alt ∧ address orig p.val = x ∧
    address alt q = x ∧ RoK.Agrees q h ∧
      bad q alt (p.val x) = false := by
  unfold run at hit
  cases raw : (attempts address fresh child p n slack bits).1 with
  | none => simp [raw] at hit
  | some pair =>
    obtain ⟨v,w,u⟩ := pair
    rw [raw] at hit
    change (if bad w.val u (p.val x) then none else some (v,w.val,u)) = some (orig,q,alt) at hit
    by_cases lose : bad w.val u (p.val x) = true
    · simp [lose] at hit
    · have eq : (v,w.val,u) = (orig,q,alt) := Option.some.inj (by simpa only [ite_eq_right lose] using hit)
      obtain ⟨rfl,rfl,rfl⟩ := eq
      obtain ⟨one,two,agree⟩ := pair_result blockCodec fresh (unused fresh p) (readAt address x child) raw
      obtain ⟨first,addr⟩ := (accepted address _ _ _ _).mp one
      obtain ⟨second,other⟩ := (accepted address _ _ _ _).mp two
      exact ⟨first,second,addr,other,agree,Bool.eq_false_iff.mpr lose⟩

theorem outcome (p : Completion h) (n slack : ℕ) (bits) :
    win (readAt address x child p.val) - win (run address bad fresh child p n slack bits) =
      flag (failure blockCodec fresh (unused fresh p) (readAt address x child)
        (fun alt old => bad alt.1.val alt.2 old) p n (padding h slack) (coins h (unused fresh p) n slack bits)) := by
  rw [failure_pair]
  change _ = flag ((readAt address x child p.val).isSome && ((attempts address fresh child p n slack bits).1.elim true _))
  cases raw : (attempts address fresh child p n slack bits).1 with
  | none => cases ok : readAt address x child p.val <;> simp [run,raw,win,flag]
  | some pair =>
    obtain ⟨orig,q,alt⟩ := pair
    have origOk := (pair_result blockCodec fresh (unused fresh p) (readAt address x child) raw).1
    cases b : bad q.val alt (p.val x) <;> simp [run,raw,origOk,win,b,flag]

theorem fixed_rate (p₀ : Completion h) (n slack : ℕ) (δ : ℝ) (nonneg : 0 ≤ δ)
    (rare : ∀ q : Completion h, ∀ v, readAt address x child q.val = some v →
      (𝔼 old : Unused h, flag (bad q.val v old.val)) ≤ δ) :
    (𝔼 p : Completion h, win (readAt address x child p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (run address bad fresh child p n slack bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^slack) + δ := by
  let free := unused fresh p₀
  let keep := readAt address x child
  let wrong := fun (alt : Completion h × V) old => bad alt.1.val alt.2 old
  let e := coins h free n slack
  have gate (p : Completion h) : win (keep p.val) - (𝔼 bits, win (run address bad fresh child p n slack bits)) =
      𝔼 bs, flag (failure blockCodec fresh free keep wrong p n (padding h slack) bs) := by
    calc
      _ = 𝔼 bits : Retry.Tape (Coin slack) n, (win (keep p.val) - win (run address bad fresh child p n slack bits)) := by
        rw [expect_sub_distrib,Fintype.expect_const]
      _ = _ := Fintype.expect_equiv e _ _ (fun bits => outcome address bad fresh child p n slack bits)
  have ideal := finite_loss blockCodec fresh free keep wrong p₀ n (padding h slack) δ nonneg rare
  change (𝔼 p : Completion h, win (keep p.val)) - _ ≤ _
  rw [←expect_sub_distrib]
  simp_rw [gate]
  exact ideal.trans (add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left (bias h slack) (by positivity))) le_rfl)

theorem fixed_work (p₀ : Completion h) (n slack : ℕ) :
    (𝔼 p : Completion h, 𝔼 bits, ((calls address fresh child p n slack bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n slack := by
  let free := unused fresh p₀
  let keep := readAt address x child
  have changeCoins (p : Completion h) :
      (𝔼 bits, ((calls address fresh child p n slack bits) : ℝ)) =
        𝔼 bs, ((pairRun blockCodec fresh free keep p n (padding h slack) bs).2 : ℝ) :=
    Fintype.expect_equiv (coins h free n slack) _ _ (fun _ => rfl)
  simp_rw [changeCoins]
  have coarse := finite_work blockCodec fresh free keep p₀ n (padding h slack)
  refine coarse.trans (add_le_add (le_refl 1) ?_)
  unfold CheckpointSampledWork.workBias
  apply mul_le_mul_of_nonneg_left (bias h slack)
  cases n with
  | zero => simp
  | succ n => simp only [Nat.cast_succ,add_sub_cancel_right]; positivity

end ProtogaLattice.Exec.IVC.CheckpointFullTrial
