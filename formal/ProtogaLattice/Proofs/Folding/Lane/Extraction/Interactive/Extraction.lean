import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Sampling

/-!
# Witness extraction using the original v1 public-coin interaction
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open AdaptiveFoldGame Protocols.IVC Finset
open scoped BigOperators

def readFrame (input : List Bool) : Option (List Bool × List Bool) :=
  let n := (input.takeWhile id).length
  let tail := input.drop (n + 1)
  if input[n]? = some false ∧ n ≤ tail.length then some (tail.take n, tail.drop n) else none

theorem readFrame_encode (x tail : List Bool) : readFrame (extractorInput x tail) = some (x, tail) := by
  have n : ((extractorInput x tail).takeWhile id).length = x.length := by simp [extractorInput, List.append_assoc]
  have dataTail : (extractorInput x tail).drop (x.length + 1) = x ++ tail := by
    unfold extractorInput
    rw [List.append_assoc (List.replicate x.length true ++ [false]) x tail]
    exact List.drop_left' (by simp)
  have marker : (extractorInput x tail)[x.length]? = some false := by simp [extractorInput, List.append_assoc]
  simp only [readFrame, n, dataTail, marker]
  simp

open Classical in
noncomputable def rewindOutput (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : BindTape) :
    List Bool :=
  let pair := pairEvidence seed s pr t.1
  if validPair seed s pr t.1 then openingEncoding.encode pair else
  if h : ∃ i, concreteBreak seed s (collisionVector seed s pr t.1 (t.2 i)) then
    openingEncoding.encode (breakEvidence (collisionVector seed s pr t.1 (t.2 (Fin.find _ h))))
  else []

theorem rewindOutput_recovered (seed : List UInt8) (s : Statement seed) (pr : Strategy)
    (cap : s.2.folds < 64) (t : ↥bindTapes) (win : bindWin seed s pr t.val) :
    recovered seed s (rewindOutput seed s pr t.val) := by
  classical
  have good := (bind_game_bounds seed s pr cap).1
  unfold rewindOutput
  split
  · exact valid_pair_recovered seed s pr cap _ (by assumption)
  · rename_i bad
    have found : ∃ i, concreteBreak seed s (collisionVector seed s pr t.val.1 (t.val.2 i)) := by
      with_reducible exact (good t.val t.property win).resolve_left bad
    rw [dite_eq_left found]
    exact break_recovered seed s _ (Fin.find_spec found)

noncomputable def rewindRun {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) :
    Run (fun _ => sampleWidth privateTapes.card 128) := fun input coins =>
  (do
    let (inner, pathBits) ← readFrame input
    let (setupBits, tapeBits) ← readFrame inner
    let seed ← readOctets setupBits
    let y ← wire.path.decode pathBits
    let r := fun i : Fin (bits (seedBits seed).length) => tapeBits.getD i.val false
    let privateTape := sampleSet privateTapes_nonempty enumerate 128 coins
    return rewindOutput seed (A.statement seed r) (A.strategy seed r) (joinTape y privateTape.val)).getD []

theorem rewindRun_replay {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) (coins : Fin (sampleWidth privateTapes.card 128) → Bool) :
    rewindRun wire A enumerate (extractorInput (extractorInput (seedBits seed) (List.ofFn r))
      (wire.path.encode y)) coins =
      rewindOutput seed (A.statement seed r) (A.strategy seed r)
        (joinTape y (sampleSet privateTapes_nonempty enumerate 128 coins).val) := by
  have tape : (fun i : Fin (bits (seedBits seed).length) => (List.ofFn r).getD i.val false) = r := by
    funext i
    simp [List.getD_eq_getElem?_getD]
  simp only [rewindRun, readFrame_encode, Option.bind_eq_bind, Option.bind_some, readOctets_seedBits,
    (wire.path.canonical _ _).mpr rfl, tape, Option.pure_def, Option.getD_some]

theorem uniform_path_miss (enumerate : Fin privateTapes.card ≃ privateTapes)
    (seed : List UInt8) (s : Statement seed) (pr : Strategy) :
    (𝔼 path : ↥paths, 𝔼 coins, missIndicator seed s pr (sampleRewind enumerate 128 path coins)) ≤
      (Params.v1BindThreshold 236 : ℝ) + 1 / 2 ^ 128 := by
  classical
  by_cases cap : s.2.folds < 64
  · let test := missIndicator seed s pr
    have : Nonempty ↥paths := paths_nonempty.to_subtype
    have h := mean_bias (fun p : ↥paths => 𝔼 b, test (sampleRewind enumerate 128 p b))
      (fun p => 𝔼 c : ↥privateTapes, test (splitTape.symm (p,c))) _
      (fun p => sampleRewind_bias enumerate 128 p test
        (fun _ => by unfold test missIndicator; split <;> norm_num)
        (fun _ => by unfold test missIndicator; split <;> norm_num))
    have eqn : (𝔼 t, test t) = 𝔼 p : ↥paths, 𝔼 c : ↥privateTapes, test (splitTape.symm (p,c)) := by
      rw [Fintype.expect_equiv splitTape test (fun z => test (splitTape.symm z)) (fun t => (congrArg test (splitTape.symm_apply_apply t)).symm),
        ← Finset.univ_product_univ, Finset.expect_product]
    rw [← eqn, ideal_miss_mean seed s pr cap] at h
    have threshold := (capped_recovery seed s pr cap).2.1
    have pay : (acceptanceRate seed s pr : ℝ) - (bindWinRate seed s pr : ℝ) ≤
        (Params.v1BindThreshold 236 : ℝ) := by exact_mod_cast threshold
    linarith [(abs_le.mp h).2]
  · have reject : ∀ y, ¬ accepts seed s pr y := fun _ h => cap h.1
    simp only [missIndicator, reject, false_and, ite_false, Finset.expect_const_zero]
    norm_num [Params.v1BindThreshold, Params.v1_bindStepError, Params.v1Modulus]

theorem replay_failure_le {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : ↥paths) :
    (failure wire A (rewindRun wire A enumerate) seed r y.val : ℝ) ≤
      𝔼 coins, missIndicator seed (A.statement seed r) (A.strategy seed r) (sampleRewind enumerate 128 y coins) := by
  classical
  let s := A.statement seed r
  let pr := A.strategy seed r
  let fail := fun coins => accepts seed s pr y.val ∧
    ¬ recovered seed s (rewindRun wire A enumerate
      (extractorInput (extractorInput (seedBits seed) (List.ofFn r)) (wire.path.encode y.val)) coins)
  have prob : (failure wire A (rewindRun wire A enumerate) seed r y.val : ℝ) =
      𝔼 coins, if fail coins then (1 : ℝ) else 0 := by
    simp only [failure, fail, s, pr, Fintype.expect_eq_sum_div_card, Finset.sum_boole,
      Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Rat.cast_div, Rat.cast_natCast,
      Rat.cast_pow, Rat.cast_ofNat, Nat.cast_pow, Nat.cast_ofNat]
  rw [prob]
  refine Finset.expect_le_expect fun coins _ => ?_
  let t := sampleRewind enumerate 128 y coins
  by_cases h : fail coins
  · have accept := h.1
    have absent := h.2
    rw [rewindRun_replay] at absent
    have miss : ¬ bindWin seed s pr t.val := fun win =>
      absent (rewindOutput_recovered seed s pr accept.1 t win)
    rw [ite_eq_left h]
    change 1 ≤ (if accepts seed s pr y.val ∧ ¬ bindWin seed s pr t.val then (1 : ℝ) else 0)
    rw [ite_eq_left ⟨accept, miss⟩]
  · simp only [h, ite_false, missIndicator]
    split <;> norm_num

theorem path_average_failure {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) :
    (∑ y ∈ paths, failure wire A (rewindRun wire A enumerate) seed r y) / paths.card ≤
      Params.v1BindThreshold 236 + 1 / 2 ^ 128 := by
  have per := Finset.expect_le_expect (s := Finset.univ) (fun y _ => replay_failure_le wire A enumerate seed r y)
  have limit := per.trans (uniform_path_miss enumerate seed (A.statement seed r) (A.strategy seed r))
  rw [Fintype.expect_eq_sum_div_card, Finset.sum_coe_sort paths (fun y => (failure wire A (rewindRun wire A enumerate) seed r y : ℝ)), Fintype.card_coe] at limit
  apply (Rat.cast_le (K := ℝ)).mp
  push_cast
  exact limit

/-- One map on framed bit strings recovers witnesses or a short solution for every chosen
setup and prover tape. The bound is for the original public-path experiment and its canonical
output codec. The map uses finite evidence search and the supplied permutation enumeration. -/
theorem rewind_advantage {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) :
    advantage wire A (rewindRun wire A enumerate) ≤ Params.v1BindThreshold 236 + 1 / 2 ^ 128 := by
  let bound := Params.v1BindThreshold 236 + 1 / 2 ^ 128
  unfold advantage
  apply (div_le_iff₀ (by positivity)).mpr
  calc
    _ ≤ ∑ _ : Fin 32 → UInt8, bound := by
      apply Finset.sum_le_sum
      intro z _
      dsimp only
      apply (div_le_iff₀ (by positivity)).mpr
      calc _ ≤ ∑ _ : Fin (bits (seedBits (List.ofFn z)).length) → Bool, bound :=
                Finset.sum_le_sum fun r _ => path_average_failure wire A enumerate _ r
           _ = _ := by simp [mul_comm]
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

theorem rewind_advantage_lt {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits)
    (enumerate : Fin privateTapes.card ≃ privateTapes) :
    advantage wire A (rewindRun wire A enumerate) < 1 / 2 ^ 119 := by
  apply (rewind_advantage wire A enumerate).trans_lt
  have h := (Params.v1_bindThreshold_le (U := 236) (by decide)).2.2.1
  linarith [show (3 / 2 ^ 121 + 1 / 2 ^ 128 : ℚ) < 1 / 2 ^ 119 by norm_num]

/-- Machine admission for this particular bit extractor. The budget must cover its random
tape and the work of decoding it, replaying the prover and finding the evidence. -/
def RewindWithin (wire : Wire) (enumerate : Fin privateTapes.card ≃ privateTapes)
    (choose play extract : MachineProfile) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
    extract.Admits (fun _ => sampleWidth privateTapes.card 128) (rewindRun wire A enumerate)

theorem interactive_of_rewind_cost (wire : Wire) (enumerate : Fin privateTapes.card ≃ privateTapes)
    (choose play extract : MachineProfile) (cost : RewindWithin wire enumerate choose play extract) :
    ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
      ∃ (eBits : ℕ → ℕ) (E : Run eBits), extract.Admits eBits E ∧
        advantage wire A E ≤ Params.v1BindThreshold 236 + 1 / 2 ^ 128 := by
  intro bits A admitted
  exact ⟨_, _, cost bits A admitted, rewind_advantage wire A enumerate⟩

end ProtogaLattice.Exec.IVC.InteractiveGame
