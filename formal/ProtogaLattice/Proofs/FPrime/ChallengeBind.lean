import ProtogaLattice.Proofs.Transcript.BoundedNonce
import ProtogaLattice.Proofs.FPrime.SamplerHook
import ProtogaLattice.Implementation.Circuits.Gadgets.Sponge
import ProtogaLattice.Implementation.Circuits.Gadgets.Range

/-!
# Binding a bounded nonce to the five transcript words in F′
-/

namespace ProtogaLattice.Exec.Circuit

open Finset ProtogaLattice.Math

local notation "Q" => Params.v1Modulus

private theorem five_le_q : 5 ≤ Q := by norm_num [Params.v1Modulus]

theorem toRq_challengeOfDraw_drawDigits (x : Fin 5 → Fin Q) :
    RqC.toRq (challengeOfDraw x) = challengeOfDigits (q := Q) (drawDigits x) :=
  toRq_challengeOfDraw five_le_q x

/-- A draw's challenge is accepted exactly when its digits pass the integer Q15 check. -/
theorem challengeOfDraw_mem_boxQ15ChallengeSet_iff {T : ℕ} (hT : 1 ≤ T) (x : Fin 5 → Fin Q) :
    RqC.toRq (challengeOfDraw x) ∈ (boxQ15ChallengeSet T hT).C ↔ drawDigits x ∈ boxQ15Accept T := by
  rw [toRq_challengeOfDraw_drawDigits, challengeOfDigits_mem_boxQ15ChallengeSet]

/-- Coefficient columns that hold a draw's challenge hold its centered digits. -/
theorem toZ_challenge_columns (env : Env Q) (cCol : ℕ) (x : Fin 5 → Fin Q)
    (h : RqC.ofFn (fun i : Fin 64 => env (cCol + i.val)) = challengeOfDraw x) (j : Fin 64) :
    toZ (env (cCol + j.val)) = ((boxCoeffs (drawDigits x) j : ℤ) : ZMod Q) := by
  have hd := toRq_challengeOfDraw_drawDigits x
  rw [RqC.toRq_eq_iff, challengeOfDigits, cf_negaOfIntCoeffs, ← h, RqC.zcoeff_ofFn] at hd
  exact congrFun hd j

theorem challenge_columns_eq (env : Env Q) (cCol : ℕ) (x : Fin 5 → Fin Q)
    (h : RqC.ofFn (fun i : Fin 64 => env (cCol + i.val)) = challengeOfDraw x) (j : Fin 64) :
    env (cCol + j.val) = ofInt (boxCoeffs (drawDigits x) j) :=
  toZ_injective (by rw [toZ_challenge_columns env cCol x h j, toZ_ofInt])

/-- The five words squeezed from the sponge under `tag` after the transcript values `τ` and the
nonce `ν`. -/
def challengeWords (tag : Fin Q × Fin Q) (τ : List (Fin Q)) (ν : Fin Q) : Fin 5 → Fin Q :=
  let words := Duplex.hash Duplex.v1 tag (τ ++ [ν]) 5
  fun k => words.getD k.val 0

/-- The challenge bound to the transcript values `τ` and the nonce `ν`. -/
noncomputable def boundChallenge (tag : Fin Q × Fin Q) (τ : List (Fin Q)) (ν : Fin Q) : NegaQ Q 64 :=
  RqC.toRq (challengeOfDraw (challengeWords tag τ ν))

/-- The chain of `F'`: the nonce is below `2^b`, the sponge absorbs the transcript forms and the
nonce, and the five squeezed words are decoded into 64 coefficient columns. -/
def challengeBindFC (tag : Fin Q × Fin Q) (ts : List (Lin Q)) (nonce : Lin Q) (b : ℕ)
    (hb : 2 ^ b < Q) : FormalCircuit Q (Fin 64 → Lin Q) :=
  (rangeCircuit nonce b hb).andThen fun _ =>
    (hashFC (rootForms tag) (ts ++ [nonce]) 5).andThen fun ys =>
      CompactSampler.drawFC fun k => ys.getD k.val 0

/-- The first of the 64 coefficient columns of `challengeBindFC` from the start `n`. -/
def challengeCol (tag : Fin Q × Fin Q) (ts : List (Lin Q)) (nonce : Lin Q) (b : ℕ)
    (hb : 2 ^ b < Q) (n : ℕ) : ℕ :=
  (hashFC (rootForms tag) (ts ++ [nonce]) 5).main.next ((rangeCircuit nonce b hb).main.next n) + 330

section Chain

variable (tag : Fin Q × Fin Q) (ts : List (Lin Q)) (nonce : Lin Q) (b : ℕ) (hb : 2 ^ b < Q)

theorem challengeBindFC_output (n : ℕ) :
    (challengeBindFC tag ts nonce b hb).main.output n =
      fun h => .var (challengeCol tag ts nonce b hb n + h) := by
  rw [challengeBindFC, FormalCircuit.andThen_output, FormalCircuit.andThen_output,
    CompactSampler.drawFC_output]
  rfl

theorem challengeBindFC_next (n : ℕ) :
    (challengeBindFC tag ts nonce b hb).main.next n = challengeCol tag ts nonce b hb n + 286 := by
  show (hashFC (rootForms tag) (ts ++ [nonce]) 5).main.next
    ((rangeCircuit nonce b hb).main.next n) + 66 + 66 + 66 + 66 + 66 + 286 = _
  rw [challengeCol]

theorem le_challengeCol (n : ℕ) : n ≤ challengeCol tag ts nonce b hb n := by
  have h1 := (rangeCircuit nonce b hb).le_next n
  have h2 := (hashFC (rootForms tag) (ts ++ [nonce]) 5).le_next
    ((rangeCircuit nonce b hb).main.next n)
  rw [challengeCol]
  omega

theorem challengeBindFC_assumptions {n : ℕ} (hts : ∀ x ∈ ts, x.DependsBelow n)
    (hnonce : nonce.DependsBelow n) : (challengeBindFC tag ts nonce b hb).Assumptions n := by
  have hle := (rangeCircuit nonce b hb).le_next n
  have hx : ∀ x ∈ ts ++ [nonce], x.DependsBelow ((rangeCircuit nonce b hb).main.next n) :=
    fun x hx => by
      rcases List.mem_append.mp hx with h | h
      · exact (hts x h).mono hle
      · rw [List.mem_singleton.mp h]
        exact hnonce.mono hle
  refine (FormalCircuit.andThen_assumptions _ _ n).mpr ⟨hnonce,
    (FormalCircuit.andThen_assumptions _ _ _).mpr ⟨hashFC_assumptions tag _ 5 _ hx, ?_⟩⟩
  refine (CompactSampler.drawFC_assumptions fun k => ?_).1
  rcases lt_or_ge k.val ((hashFC (rootForms tag) (ts ++ [nonce]) 5).main.output
    ((rangeCircuit nonce b hb).main.next n)).length with h | h
  · rw [List.getD_eq_getElem _ _ h]
    exact hashFC_depends tag _ 5 _ hx _ (List.getElem_mem h)
  · rw [List.getD_eq_default _ _ h]
    exact Lin.dependsBelow_zero _

/-- The chain's meaning: the nonce is below `2^b` and the coefficient columns hold the draw of the
words squeezed after the transcript and the nonce. -/
theorem challengeBindFC_sound (n : ℕ) (env : Env Q)
    (h : (challengeBindFC tag ts nonce b hb).Spec n env) :
    (nonce.eval env).val < 2 ^ b ∧
      RqC.ofFn (fun i : Fin 64 => env (challengeCol tag ts nonce b hb n + i.val)) =
        challengeOfDraw (challengeWords tag (ts.map (·.eval env)) (nonce.eval env)) := by
  obtain ⟨hr, hrest⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
  obtain ⟨hh, hd⟩ := (FormalCircuit.andThen_spec _ _ _ env).mp hrest
  refine ⟨hr, ?_⟩
  have hs := hashFC_sound tag (ts ++ [nonce]) 5 _ env hh
  have hdraw := CompactSampler.drawFC_sound _ _ env hd
  rw [CompactSampler.drawFC_output] at hdraw
  simp only [Lin.eval_var] at hdraw
  rw [challengeCol, hdraw]
  congr 1
  funext k
  have hmap := List.getD_map ((hashFC (rootForms tag) (ts ++ [nonce]) 5).main.output
    ((rangeCircuit nonce b hb).main.next n)) (0 : Lin Q) (n := k.val) (·.eval env)
  simp only [Lin.eval_zero] at hmap
  rw [← hmap, hs, List.map_append, List.map_singleton, challengeWords]

end Chain

/-- **`F'` transcript-to-challenge soundness.** When the rows of `challengeBindFC` and the Q15
spectral rows over its coefficient columns hold, the nonce is below `2^b`, the columns hold the
challenge of the transcript and the nonce, and that challenge is in `boxQ15ChallengeSet T`. -/
theorem fprime_challenge_bind_sound (tag : Fin Q × Fin Q) (ts : List (Lin Q)) (nonce : Lin Q)
    (b : ℕ) (hb : 2 ^ b < Q) (T : ℕ) (hT : 1 ≤ T) (numDigits aux : ℕ)
    (hBq : q15ThresholdSq T < Q) (hfit : 2 ^ 45 + 3 ^ numDigits < Q) (n : ℕ) (env : Env Q)
    (hts : ∀ x ∈ ts, x.DependsBelow n) (hnonce : nonce.DependsBelow n)
    (hrows : RowsHold env (rows ((challengeBindFC tag ts nonce b hb).main.ops n)))
    (hspec : RowsHold env
      (spectral32Rows (challengeCol tag ts nonce b hb n) aux numDigits (q15ThresholdSq T))) :
    (nonce.eval env).val < 2 ^ b ∧
    RqC.ofFn (fun i : Fin 64 => env (challengeCol tag ts nonce b hb n + i.val)) =
      challengeOfDraw (challengeWords tag (ts.map (·.eval env)) (nonce.eval env)) ∧
    boundChallenge tag (ts.map (·.eval env)) (nonce.eval env) ∈ (boxQ15ChallengeSet T hT).C ∧
    exactL2NormModel.opNorm (boundChallenge tag (ts.map (·.eval env)) (nonce.eval env)) ≤ T := by
  obtain ⟨hν, hcols⟩ := challengeBindFC_sound tag ts nonce b hb n env
    ((challengeBindFC tag ts nonce b hb).sound n env
      (challengeBindFC_assumptions tag ts nonce b hb hts hnonce) hrows)
  have hmem : boundChallenge tag (ts.map (·.eval env)) (nonce.eval env) ∈
      (boxQ15ChallengeSet T hT).C :=
    (challengeOfDraw_mem_boxQ15ChallengeSet_iff hT _).mpr (mem_boxQ15Accept.mpr fun k =>
      spectral32Rows_q15_of_coeffs env _ aux numDigits _ hBq hfit _ (boxCoeffs_abs_le _)
        (toZ_challenge_columns env _ _ hcols) hspec k)
  exact ⟨hν, hcols, hmem, boxQ15ChallengeSet_opNorm_le T hT hmem⟩

/-- **`F'` transcript-to-challenge completeness.** For a nonce below `2^b` whose challenge is in
`boxQ15ChallengeSet T`, the prover's assignment satisfies the rows of `challengeBindFC` and the Q15
spectral rows, and keeps every column below the start. -/
theorem fprime_challenge_bind_complete (tag : Fin Q × Fin Q) (ts : List (Lin Q)) (nonce : Lin Q)
    (b : ℕ) (hb : 2 ^ b < Q) (T : ℕ) (hT : 1 ≤ T) (aux : ℕ)
    (hB3 : q15ThresholdSq T < 3 ^ 25) (n : ℕ) (env : Env Q)
    (hts : ∀ x ∈ ts, x.DependsBelow n) (hnonce : nonce.DependsBelow n)
    (hν : (nonce.eval env).val < 2 ^ b)
    (haux : (challengeBindFC tag ts nonce b hb).main.next n ≤ aux)
    (hacc : boundChallenge tag (ts.map (·.eval env)) (nonce.eval env) ∈
      (boxQ15ChallengeSet T hT).C) :
    let ops := (challengeBindFC tag ts nonce b hb).main.ops n
    let extra := (spectralBatch (challengeCol tag ts nonce b hb n) (q15ThresholdSq T)).ops aux
    AgreesOutside env (fill ops env) n (width ops) ∧
      RowsHold (fill extra (fill ops env)) (rows ops ++ rows extra) := by
  dsimp only
  have ha := challengeBindFC_assumptions tag ts nonce b hb hts hnonce
  have hpre : (challengeBindFC tag ts nonce b hb).Pre n env :=
    (FormalCircuit.andThen_pre _ _ n env).mpr ⟨hν,
      (FormalCircuit.andThen_pre _ _ _ _).mpr ⟨hashFC_pre tag _ 5 _ _, trivial⟩⟩
  obtain ⟨hag, hrows⟩ := (challengeBindFC tag ts nonce b hb).complete n env ha hpre
  obtain ⟨env₁, henv₁⟩ : ∃ env₁ : Env Q,
      env₁ = fill ((challengeBindFC tag ts nonce b hb).main.ops n) env := ⟨_, rfl⟩
  rw [← henv₁] at hag hrows ⊢
  have hbelow : ∀ i < n, env₁ i = env i := fun i hi => hag i (Or.inl hi)
  have hnonce_eq : nonce.eval env₁ = nonce.eval env := hnonce _ _ hbelow
  have hts_eq : ts.map (·.eval env₁) = ts.map (·.eval env) :=
    List.map_congr_left fun x hx => hts x hx _ _ hbelow
  obtain ⟨_, hcols⟩ := challengeBindFC_sound tag ts nonce b hb n env₁
    ((challengeBindFC tag ts nonce b hb).sound n env₁ ha hrows)
  rw [hnonce_eq, hts_eq] at hcols
  have hnext := challengeBindFC_next tag ts nonce b hb n
  have hsq := mem_boxQ15Accept.mp ((challengeOfDraw_mem_boxQ15ChallengeSet_iff hT _).mp hacc)
  refine ⟨hag, ?_⟩
  rw [rowsHold_append, spectralBatch_fill env₁ _ _ _ _
    (lt_trans hB3 (by decide)) hsq (toZ_challenge_columns env₁ _ _ hcols)]
  constructor
  · refine ((challengeBindFC tag ts nonce b hb).local_rows n ha _ _ fun i hi => ?_).mp hrows
    rw [← (challengeBindFC tag ts nonce b hb).next_eq] at hi
    rw [spectralAuxFill_below (by omega)]
  · rw [spectralBatch, rows_batch]
    exact spectral32Rows_fill_complete env₁ _ aux 25 _ _ (by omega) hB3 hsq
      (challenge_columns_eq env₁ _ _ hcols)

/-- At `T = 21`, `26` and `27` the threshold fits 25 base-3 digits with no wraparound, so the
spectral check takes `32 · 27 = 864` rows. -/
theorem bounded_nonce_q15_rows :
    (q15ThresholdSq 21 < 3 ^ 25 ∧ q15ThresholdSq 26 < 3 ^ 25 ∧ q15ThresholdSq 27 < 3 ^ 25) ∧
    (q15ThresholdSq 21 < Q ∧ q15ThresholdSq 26 < Q ∧ q15ThresholdSq 27 < Q) ∧
    2 ^ 45 + 3 ^ 25 < Q ∧ 2 ^ 20 < Q ∧
    ∀ cCol aux B : ℕ, (spectral32Rows cCol aux 25 B).length = 864 := by
  refine ⟨by decide, by decide, by decide, by decide, fun cCol aux B => ?_⟩
  rw [spectral32Rows_length]

def boundedNonceLabel : String := "ProtogaLattice/v2/sampler/bounded_nonce"

def boundedNoncePattern : List (Bool × ℕ) := [(true, 6), (false, 5)]

/-- DR-008 encodes the unlabeled word counts as an absorb and a field-element squeeze. -/
def boundedNonceTag : Fin Q × Fin Q :=
  Duplex.tag boundedNonceLabel [2] (boundedNoncePattern.map fun (absorb, count) =>
    if absorb then Duplex.absorbPattern "" count else Duplex.squeezePattern "" kindF count)

def boundedNonceSeed (ys : List (Lin Q)) : List (Lin Q) :=
  List.ofFn fun k : Fin 5 => ys.getD k 0

/-- The caller supplies the forty little-endian bytes of five canonical seed words. -/
def boundedNonceDraw (bytes : List UInt8) (nonce : Fin Q) : Fin 5 → Fin Q :=
  challengeWords boundedNonceTag (Duplex.elemsOfBytes bytes) nonce

theorem boundedNonceSeed_eval (ys : List (Lin Q)) (env : Env Q) :
    Duplex.elemsOfBytes (q := Q) (drawBytes (ys.map (·.eval env))) =
      (boundedNonceSeed ys).map (·.eval env) := by
  rw [drawBytes, elemsOfBytes_bytesOfElems modulus_le_pow64, boundedNonceSeed, List.map_ofFn]
  congr 1
  funext k
  simpa only [Lin.eval_zero, Function.comp_apply] using List.getD_map ys (0 : Lin Q) (n := k.val) (·.eval env)

theorem boundedNonceSeed_depends {ys : List (Lin Q)} {m : ℕ}
    (hy : ∀ y ∈ ys, y.DependsBelow m) : ∀ y ∈ boundedNonceSeed ys, y.DependsBelow m := by
  intro y h
  obtain ⟨k, rfl⟩ := List.mem_ofFn.mp h
  by_cases hk : k.val < ys.length
  · rw [List.getD_eq_getElem _ _ hk]
    exact hy _ (List.getElem_mem hk)
  · rw [List.getD_eq_default _ _ (le_of_not_gt hk)]
    exact Lin.dependsBelow_zero _

section Gadget

variable (T b : ℕ) (hb : 2 ^ b < Q) (ts : List (Lin Q)) (nonce : Lin Q)

local notation "chain" => challengeBindFC boundedNonceTag ts nonce b hb
local notation "col" => challengeCol boundedNonceTag ts nonce b hb
local notation "batch" n => spectralBatch (col n) (q15ThresholdSq T)

def boundedNonceProgram : Program Q (RLin Q 64) := fun n =>
  let aux := (chain).main.next n
  ((chain).main.output n, aux + 832, (chain).main.ops n ++ ((batch n).ops aux))

theorem boundedNonceProgram_next (n : ℕ) :
    (boundedNonceProgram T b hb ts nonce).next n =
      n + width ((boundedNonceProgram T b hb ts nonce).ops n) := by
  change (chain).main.next n + 832 = n + width ((chain).main.ops n ++
    (batch n).ops ((chain).main.next n))
  rw [width_append, spectralBatch, width_batch, ← Nat.add_assoc, ← (chain).next_eq]

def boundedNonceFC (hT : 1 ≤ T) (hfit : q15ThresholdSq T < 3 ^ 25) :
    FormalCircuit Q (RLin Q 64) where
  main := boundedNonceProgram T b hb ts nonce
  Assumptions n := (∀ x ∈ ts, x.DependsBelow n) ∧ nonce.DependsBelow n
  Spec n env :=
    (nonce.eval env).val < 2 ^ b ∧
    (RLin.eval ((chain).main.output n) env =
      challengeOfDraw (challengeWords boundedNonceTag (ts.map (·.eval env)) (nonce.eval env))) ∧
    boundChallenge boundedNonceTag (ts.map (·.eval env)) (nonce.eval env) ∈
      (boxQ15ChallengeSet T hT).C
  Pre _ env := (nonce.eval env).val < 2 ^ b ∧
    drawDigits (challengeWords boundedNonceTag (ts.map (·.eval env)) (nonce.eval env)) ∈ boxQ15Accept T
  next_eq := boundedNonceProgram_next T b hb ts nonce
  sound n env ha h := by
    change RowsHold env (rows ((chain).main.ops n ++ (batch n).ops ((chain).main.next n))) at h
    rw [rows_append, rowsHold_append, spectralBatch, rows_batch] at h
    obtain ⟨hr, hcols, hm, _⟩ := fprime_challenge_bind_sound boundedNonceTag ts nonce b hb T hT
      25 _ (lt_trans hfit (by decide)) (by decide) n env ha.1 ha.2 h.1 h.2
    rw [challengeBindFC_output, RLin.eval]
    simp only [Lin.eval_var]
    exact ⟨hr, hcols, hm⟩
  complete n env ha hp := by
    obtain ⟨hag, hr⟩ := fprime_challenge_bind_complete boundedNonceTag ts nonce b hb T hT
      ((chain).main.next n) hfit n env ha.1 ha.2 hp.1 le_rfl
        ((challengeOfDraw_mem_boxQ15ChallengeSet_iff hT _).mpr hp.2)
    let ops := (chain).main.ops n ++ (batch n).ops ((chain).main.next n)
    change AgreesOutside env (fill ops env) n (width ops) ∧ RowsHold (fill ops env) (rows ops)
    unfold ops
    rw [fill_append, width_append, rows_append]
    refine ⟨hag.trans ?_, hr⟩
    rw [← (chain).next_eq]
    exact agreesOutside_batch _ _ _ _ _ _
  rows_depend n ha r hr := by
    rw [← boundedNonceProgram_next]
    change r.DependsBelow ((chain).main.next n + 832)
    change r ∈ rows ((chain).main.ops n ++ (batch n).ops ((chain).main.next n)) at hr
    rw [rows_append, spectralBatch, rows_batch] at hr
    rcases List.mem_append.mp hr with h | h
    · refine ((chain).rows_depend n (challengeBindFC_assumptions _ _ _ _ _ ha.1 ha.2) r h).mono ?_
      rw [← (chain).next_eq]
      omega
    · exact spectral32Rows_depends _ _ _ (by rw [challengeBindFC_next]; omega) r h

end Gadget

set_option maxHeartbeats 800000 in
/-- Each invocation reads one nonce below the start column.
Completeness requires that the nonce is in range and the resulting draw passes the Q15 check. -/
noncomputable def boundedNonceSamplerContract (T b : ℕ) (hT : 1 ≤ T) (hb : 2 ^ b < Q)
    (hT_max : q15ThresholdSq T < 3 ^ 25) : SamplerContract where
  auxWidth := 1
  gadget ys aux := boundedNonceFC T b hb (boundedNonceSeed ys) (aux 0) hT hT_max
  sample bytes aux := challengeOfDraw (boundedNonceDraw bytes (aux 0))
  honest bytes aux := (aux 0).val < 2 ^ b ∧ drawDigits (boundedNonceDraw bytes (aux 0)) ∈ boxQ15Accept T
  challenges := boxQ15ChallengeSet T hT
  sound ys aux m env h := by
    dsimp only
    rw [boundedNonceDraw, boundedNonceSeed_eval]
    refine ⟨h.2.1, ?_⟩
    change RqC.toRq (RLin.eval
      ((challengeBindFC boundedNonceTag (boundedNonceSeed ys) (aux 0) b hb).main.output m) env) ∈ _
    rw [h.2.1]
    exact h.2.2
  dependencies ys aux m hy ha := by
    refine ⟨⟨boundedNonceSeed_depends hy, ha 0⟩, ?_⟩
    let ts := boundedNonceSeed ys
    change RLin.DependsBelow ((challengeBindFC boundedNonceTag ts (aux 0) b hb).main.output m)
      ((challengeBindFC boundedNonceTag ts (aux 0) b hb).main.next m + 832)
    rw [challengeBindFC_output, challengeBindFC_next]
    intro i
    exact Lin.dependsBelow_var (by omega)
  pre ys aux m env h := by
    rw [boundedNonceDraw, boundedNonceSeed_eval] at h
    exact h

noncomputable def v2SamplerT27B8 : SamplerContract :=
  boundedNonceSamplerContract 27 8 (by decide) (by decide) (by decide)

noncomputable def v2SamplerT21B9 : SamplerContract :=
  boundedNonceSamplerContract 21 9 (by decide) (by decide) (by decide)

open ProtogaLattice.Relations ProtogaLattice.Exec.IVC

namespace SamplerContract

variable (S : SamplerContract) {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
  (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

def ReplayBound (T : ℕ) (ch : StackChallenges Q r 64 ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  exactL2OpNorm ch.σ.toRq ≤ T ∧ exactL2OpNorm ch.δ.toRq ≤ T ∧
  exactL2OpNorm ch.αF.toRq ≤ T ∧ exactL2OpNorm ch.c.toRq ≤ T

theorem sampledTranscriptFC_bound (aux : S.Advice (Lin Q)) (inp : LaneFInput X)
    (dig : List (Lin Q)) (m : ℕ) (env : Env Q)
    (h : (S.sampledTranscriptFC X aux inp.stmt dig inp.π).Spec m env)
    (hdig : dig.map (·.eval env) = laneAccDigest r X.params (laneAccEval r inp.U env)) :
    ReplayBound S.opNormBound (S.replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂)
      (S.readAdvice aux env) (S.requests X (S.readAdvice aux env) (inp.stmt.eval r env) (inp.π.eval r env))) := by
  rw [← S.sampledTranscriptFC_sound X aux inp.stmt dig inp.π m env h hdig]
  unfold sampledTranscriptFC at h ⊢
  obtain ⟨_, hσ, hδ, hα, hc⟩ := h
  simp only [FormalCircuit.andThen_output, FormalCircuit.mapOut_output, ReplayBound,
    LStackChallenges.eval]
  exact ⟨(S.sound_bound _ _ _ env hσ).2, (S.sound_bound _ _ _ env hδ).2,
    (S.sound_bound _ _ _ env hα).2, (S.sound_bound _ _ _ env hc).2⟩

/-- A valid step with the configured sponge and iteration limit gives the lane transition
and bounds all four replayed ring challenges under the circuit specification. -/
def BoundedTransition (S : SamplerContract) (T : ℕ) : Prop :=
  ∀ {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
    (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (aux : S.Advice (Lin Q))
    (k : ℕ) (hk : 2 ^ k + 1 < Q), X.sponge = Duplex.v1 → 1 ≤ t → X.L = 2 ^ k →
    ∀ (inp : LaneFInput X) (m : ℕ) (env : Env Q), (S.fPrimeFC X aux k hk inp).Spec m env →
    ∀ ω : Fin X.ww → Fin Q, X.valid (inp.eval env ω).zi ω →
    X.F (inp.eval env ω).zi ω = (fun j => (inp.zNext j).eval env) →
    (S.scheme X (S.readAdvice aux env)).Transition (inp.eval env ω)
      (((S.fPrimeFC X aux k hk inp).main.output m).eval env) ∧
    ReplayBound T (S.replay (r := r) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂)
      (S.readAdvice aux env) (S.requests X (S.readAdvice aux env) (inp.stmt.eval r env) (inp.π.eval r env)))

set_option maxRecDepth 20000 in
theorem boundedTransition : S.BoundedTransition S.opNormBound := by
  intro r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t _ X aux k hk hX ht hL inp m env h ω hω hF
  refine ⟨(S.transition X aux k hk hX ht hL inp m env h ω hω hF).1, ?_⟩
  unfold fPrimeFC at h
  obtain ⟨_, hf, _⟩ := h
  unfold foldStepFC at hf
  obtain ⟨hd, hv, _⟩ := hf
  unfold sampledVerifierFC at hv
  exact S.sampledTranscriptFC_bound X aux inp _ _ env hv.1
    (laneAccDigestFC_sound X.params r inp.U _ env hd)

def BoundedProfile (S : SamplerContract) (T : ℕ) : Prop :=
  S.auxWidth = 1 ∧ S.opNormBound = T ∧ S.BoundedTransition T ∧
  (∀ {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
    (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (aux : S.Advice (Lin Q))
    (k : ℕ) (hk : 2 ^ k + 1 < Q) (inp : LaneFInput X) (m : ℕ) (env : Env Q),
    let f := S.fPrimeFC X aux k hk inp
    let ops := f.main.ops m
    f.Assumptions m →
      (RowsHold env (rows ops) → f.Spec m env) ∧
      (f.Pre m env →
        AgreesOutside env (fill ops env) m (width ops) ∧ RowsHold (fill ops env) (rows ops))) ∧
  ∀ (ys : List (Lin Q)) (aux : Fin S.auxWidth → Lin Q) (m : ℕ) (env : Env Q),
    (∀ y ∈ ys, y.DependsBelow m) → (∀ j, (aux j).DependsBelow m) →
    let g := S.gadget ys aux
    let ops := g.main.ops m
    let bytes := drawBytes (ys.map (·.eval env))
    let advice := fun j => (aux j).eval env
    (RowsHold env (rows ops) →
      (g.main.output m).eval env = S.sample bytes advice ∧
      exactL2OpNorm (RqC.toRq ((g.main.output m).eval env)) ≤ T) ∧
    (S.honest bytes advice →
      AgreesOutside env (fill ops env) m (width ops) ∧ RowsHold (fill ops env) (rows ops))

theorem boundedProfile (S : SamplerContract) (T : ℕ) (ha : S.auxWidth = 1)
    (ht : S.opNormBound = T) (hx : S.BoundedTransition T) : S.BoundedProfile T := by
  refine ⟨ha, ht, hx, ?_, fun ys aux m env hy hd => ⟨fun hr => ?_, S.complete ys aux m env hy hd⟩⟩
  · intro r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t _ X aux k hk inp m env f _ hassume
    exact ⟨f.sound m env hassume, f.complete m env hassume⟩
  have h := (S.gadget ys aux).sound m env (S.dependencies ys aux m hy hd).1 hr
  exact ⟨(S.sound_bound ys aux m env h).1, (S.sound_bound ys aux m env h).2.trans_eq ht⟩

end SamplerContract

theorem v2SamplerT27B8_transition : v2SamplerT27B8.BoundedTransition 27 :=
  v2SamplerT27B8.boundedTransition

theorem v2SamplerT21B9_transition : v2SamplerT21B9.BoundedTransition 21 :=
  v2SamplerT21B9.boundedTransition

end ProtogaLattice.Exec.Circuit
