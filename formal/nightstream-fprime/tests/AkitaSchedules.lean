import Mathlib.Data.Nat.Choose.Basic
import NightstreamFPrime.Spec.Compression.Akita
import NightstreamFPrime.Spec.Compression.Rust.Soundness
import NightstreamFPrime.Spec.Nebula.SegmentGate
import NightstreamFPrime.Lifecycle.RandomOracle.ByteWords

/-! Check the root polynomial dimensions, the Lean rows and the compression key of SPEC.md
Algorithms 9 to 11. Lake does not track the artifact files, so `scripts/validate.sh` runs these
checks again. -/

namespace AkitaSchedules

open Lean (Json)
open NightstreamFPrime.Spec.Compression.Akita

def field (value : Json) (path : List String) : Except String Json :=
  path.foldlM (·.getObjVal? ·) value

def named {α : Type} (value : Json) (names : List (String × α)) : Except String α :=
  match names.find? (value == .str ·.1) with
  | some (_, found) => pure found
  | none => throw s!"{value} is not one of {names.map (·.1)}"

def group (value : Json) : Except String Group := do
  let method ← field value ["opening", "opening_method"]
  let route ← field value ["profile", "inner", "matrix", "security_route"]
  return {
    setup := !(← value.getObjVal? "setup_natural_len").isNull
    opening := ← (fun _ => Opening.packing) <$> method.getObjVal? "SubringCoefficientPacking" <|>
      named method [("EvaluationTrace", .trace)]
    norm := ← (fun _ => Norm.coefficient) <$> route.getObjVal? "Linf" <|>
      (fun _ => Norm.euclidean) <$> route.getObjVal? "L2" }

def level (value : Json) : Except String Level := do
  return {
    groups := (← (← (← field value ["params", "groups", "entries"]).getArr?).mapM group).toList
    compressed := ← named (← field value ["params", "payload_mode"])
      [("Compressed", true), ("Raw", false)]
    ringCheck := ← named (← field value ["params", "ring_relation_mode"])
      [("QuotientLift", RingCheck.quotientLift), ("ReducedEvaluation", .quotientFree)]
    chunks := ← (← field value ["params", "witness_chunk", "num_chunks"]).getNat?
    source := ← (← value.getObjVal? "input_witness_len").getNat?
    target := ← (← value.getObjVal? "output_witness_len").getNat? }

def row (value : Json) : Except String Row := do
  let folds ← (← field value ["schedule", "recursive_folds"]).getArr?
  return {
    levels := ← ((← field value ["schedule", "root"]) :: folds.toList).mapM level
    terminal := ← (← field value ["schedule", "terminal", "input_witness_len"]).getNat? }

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Rust
open NightstreamFPrime.Lifecycle.RandomOracle.Sponge

def rootVariables (value : Json) : Except String (List ℕ) := do
  let groups ← (← field value ["schedule", "root", "params", "groups", "entries"]).getArr?
  groups.toList.mapM fun g => do
    let group ← field g ["profile", "group"]
    unless (← (← group.getObjVal? "num_polynomials").getNat?) == 1 do
      throw "expected one polynomial per root group"
    (← group.getObjVal? "num_vars").getNat?

/-- The root contribution to Akita (188) for one claim per group with unfiltered
coefficient packing. The direct decoder in the pinned Akita revision uses a power-of-two shell subset. -/
def rootFoldError (value : Json) : Except String ℚ := do
  let groups ← (← field value ["schedule", "root", "params", "groups", "entries"]).getArr?
  let mut error : ℚ := 0
  for g in groups do
    let profile ← group g
    unless profile.norm == .coefficient && profile.opening == .packing do
      throw "the root uses another challenge decoder"
    let opening ← g.getObjVal? "opening"
    let d ← (← field opening ["opening_method", "SubringCoefficientPacking", "challenge_subring_dimension"]).getNat?
    let counts ← opening.getObjVal? "fold_challenge_config"
    let a ← (← counts.getObjVal? "count_pm1").getNat?
    let b ← (← counts.getObjVal? "count_pm2").getNat?
    let blocks ← (← field g ["profile", "blocks", "live_blocks"]).getNat?
    let shell := d.choose a * (d - a).choose b * 2 ^ (a + b)
    error := error + (blocks : ℚ) / 2 ^ shell.log2
  return error

def foldCoordinates (value : Json) : Except String (List ℕ) := do
  let scheduled ← value.getObjVal? "schedule"
  let root ← scheduled.getObjVal? "root"
  let folds ← (← scheduled.getObjVal? "recursive_folds").getArr?
  let counts ← (root :: folds.toList).mapM fun l => do
    let groups ← (← field l ["params", "groups", "entries"]).getArr?
    let counts ← groups.toList.mapM fun g => do
      let claims ← (← field g ["profile", "group", "num_polynomials"]).getNat?
      let blocks ← (← field g ["profile", "blocks", "live_blocks"]).getNat?
      return claims * blocks
    return counts.sum
  let terminal ← (← field scheduled ["terminal", "blocks", "live_blocks"]).getNat?
  return counts ++ [terminal]

def holds (path : System.FilePath) (keyVars : ℕ) (rows : List ((ℕ × ℕ) × Row)) : IO Unit := do
  let text ← IO.FS.readFile path
  let found ← IO.ofExcept do
    let catalog ← Json.parse text
    unless (← catalog.getObjVal? "family_name") == .str "fp64_quartic_dense_recursive" &&
        (← (← catalog.getObjVal? "protocol_epoch").getNat?) == 7 do
      throw "expected the shipped quartic catalog with 33-byte digests"
    (← (← catalog.getObjVal? "rows").getArr?).toList.mapM fun value => do
      if keyVars == 30 then
        unless (← rootFoldError value) == (1408 : ℚ) / 2 ^ 144 do
          throw "the key30 root contribution to Akita (188) changed"
        let coords ← foldCoordinates value
        let vars ← rootVariables value
        let expected := if vars == [30, 27, 26] then [218, 46] else [212, 45]
        unless coords == [1408] ++ expected ++ [20, 13, 8, 9, 5] do
          throw "the key30 fold or terminal coordinate counts changed"
      return (← rootVariables value, ← row value)
  let expected := rows.map fun ((w, v), r) => ([keyVars, w, v], r)
  unless found == expected do throw <| IO.userError s!"{path} does not hold the Lean rows"

def keyHolds (path : System.FilePath) (blocks : ℕ) (digest : List ℕ) : IO Unit := do
  let bytes ← IO.FS.readBinFile path
  let blockCount := Nat.ofDigits 256 ((bytes.extract 16 24).data.toList.map UInt8.toNat)
  unless bytes.extract 0 16 == "NS-COMPRESS-VK-1".toUTF8 && blockCount == blocks do
    throw <| IO.userError s!"{path} has the wrong header or block count"
  let words := byteWords (bytes.data.toList.map UInt8.toFin)
  unless (Poseidon2.hashFast words).map Fin.val == digest do
    throw <| IO.userError s!"{path} differs from the pinned key"

#eval holds "../../crates/ns-compress/artifacts/key20.aks" 20 [((16, 16), key20)]
#eval holds "../../crates/ns-compress/artifacts/key30.aks" 30 [((27, 26), key30W27), ((26, 26), key30W26)]

#eval keyHolds "../../crates/ns-compress/artifacts/key20.vk" (2 ^ 9)
  [5835984911159747495, 14857218011822552844, 18041642082044236768, 14764476230039934828]
#eval keyHolds "../../crates/ns-compress/artifacts/key30.vk" (2 ^ 19)
  [4607134848087388531, 16952610914760868218, 14157629604196480217, 6722602204676530508]

example (size : Nebula.WasmSize) (blocks depth : ℕ)
    (key : keyBlocksFor blocks = some (2 ^ 19)) (reached : depth < size.geometry.sMax * size.geometry.n) :
    ∃ layout, layoutNew (lightClaims blocks depth) (2 ^ 19) = .ok layout ∧
      layout.keyVars = 30 ∧ (layout.witnessVars, layout.inverseVars) ∈ [(26, 26), (27, 26)] := by
  obtain ⟨above, fits⟩ := keyBlocksFor_eq_light.mp key
  obtain ⟨layout, ok⟩ := layoutNew_light (by omega : 0 < blocks) fits
    (by have := size.steps_le_light; omega : depth ≤ Folding.Schedule.productionLightFoldCap)
  refine ⟨layout, ok, ?_⟩
  obtain ⟨s, member, count, -, r, inRow, -, rfl⟩ := layoutNew_ok ok
  have allowed : ∀ s ∈ schedules, s.blocks = 2 ^ 19 → ∀ r ∈ s.rows,
      s.keyVars = 30 ∧ r ∈ [(26, 26), (27, 26)] := by decide
  exact allowed s member count r inRow

-- Akita (188), (195). Root charge alone at the classical work budget.
example : (1408 : ℚ) * 2^128 / 2^144 = 11/512 ∧ (1 : ℚ)/2^128 < 11/512 := by norm_num

example : (Nat.choose 128 36 * 2 ^ 36).log2 = 142 ∧
    (Nat.choose 128 37 * 2 ^ 37).log2 = 144 ∧
    (Nat.choose 256 27 * 2 ^ 27).log2 = 147 ∧
    (Nat.choose 64 26 * Nat.choose 38 26 * 2 ^ 52).log2 = 142 := by rw [Nat.choose_eq_fast_choose]; decide

-- Akita (199), (200) and (219). One query costs one operation on the adversary clock.
def solverWork (queries localWork tree runOverhead onceOverhead : ℕ) : ℕ :=
  (queries + 2) * tree * (queries + localWork + runOverhead) + onceOverhead

theorem solverWork_le (q localWork tree budget runOverhead onceOverhead overhead : ℕ)
    (spent : q + localWork ≤ budget) (run : runOverhead ≤ overhead) (once : onceOverhead ≤ overhead) :
    solverWork q localWork tree runOverhead onceOverhead ≤ solverWork budget 0 tree overhead overhead := by
  unfold solverWork
  simp only [Nat.add_zero]
  exact Nat.add_le_add (Nat.mul_le_mul
    (Nat.mul_le_mul_right tree (by omega)) (Nat.add_le_add spent run)) once

example (q tree : ℕ) : tree + (q + 1) * (tree - 1) ≤ (q + 2) * tree := by
  calc
    _ ≤ tree + (q + 1) * tree := Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.sub_le ..)) _
    _ = _ := by ring

-- Akita Lemma 10.20(i). Conditional expected work and the advantage premise use the same clock.
example {n : ℕ} (cap : ℝ) (cost error : Fin n → ℝ) (bits : Fin n → ℕ)
    (timeBound : ∀ i, cost i ≤ cap) (advantage : ∀ i, error i ≤ cost i / 2 ^ bits i) :
    ∑ i, error i ≤ cap * ∑ i, 1 / 2 ^ bits i := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  simpa [div_eq_mul_inv] using (advantage i).trans (div_le_div_of_nonneg_right (timeBound i) (by positivity))

-- Akita (216), (219). Each matrix occurrence contributes even when two prices agree.
def scaledPriceSum (scale : ℕ) (prices : List ℕ) : ℕ :=
  (prices.map (fun bits => 2 ^ (scale - min bits scale))).sum

theorem scaledPriceSum_eq (scale : ℕ) (prices : List ℕ) :
    (scaledPriceSum scale prices : ℚ) / 2 ^ scale =
      (prices.map (fun bits => (1 : ℚ) / 2 ^ min bits scale)).sum := by
  induction prices with
  | nil => simp [scaledPriceSum]
  | cons bits tail ih =>
    have bound : min bits scale ≤ scale := Nat.min_le_right ..
    have factor : (2 : ℚ) ^ (scale - min bits scale) * 2 ^ min bits scale = 2 ^ scale := by
      rw [← pow_add, Nat.sub_add_cancel bound]
    simp only [scaledPriceSum, List.map_cons, List.sum_cons, Nat.cast_add, Nat.cast_pow, Nat.cast_ofNat] at ih ⊢
    rw [add_div, ih, add_left_inj]
    apply (div_eq_div_iff (by positivity) (by positivity)).mpr
    simpa using factor

theorem priceSum_le_scaled (scale : ℕ) (prices : List ℕ) :
    (prices.map (fun bits => (1 : ℚ) / 2 ^ bits)).sum ≤
      (scaledPriceSum scale prices : ℚ) / 2 ^ scale := by
  rw [scaledPriceSum_eq]
  induction prices with
  | nil => simp
  | cons bits tail ih =>
    simp only [List.map_cons, List.sum_cons]
    exact add_le_add (one_div_le_one_div_of_le (by positivity)
      (pow_le_pow_right₀ (by norm_num) (Nat.min_le_left bits scale))) ih

-- Akita Appendix C, degree-64 terminal in decisions/wasm-classical-security.md.
example {α : Type} [DecidableEq α] (shell bad : Finset α) (sub : bad ⊆ shell)
    (power : α → ℝ) (cutoff : ℝ) (above : 130 < cutoff)
    (tail : ∀ c ∈ bad, cutoff ≤ power c)
    (moment : ∑ c ∈ shell, (power c - 130) ^ 4 =
      (shell.card : ℝ) * (1371267715376 / 651)) :
    (bad.card : ℝ) * (cutoff - 130) ^ 4 ≤ shell.card * (1371267715376 / 651) := by
  calc
    _ = ∑ _c ∈ bad, (cutoff - 130) ^ 4 := by simp
    _ ≤ ∑ c ∈ bad, (power c - 130) ^ 4 := Finset.sum_le_sum fun c hc =>
      pow_le_pow_left₀ (sub_nonneg.mpr above.le) (sub_le_sub_right (tail c hc) _) 4
    _ ≤ ∑ c ∈ shell, (power c - 130) ^ 4 :=
      Finset.sum_le_sum_of_subset_of_nonneg sub fun _ _ _ => by positivity
    _ = _ := moment

example :
    let shell : ℚ := (Nat.choose 64 26 * Nat.choose 38 26 * 2 ^ 52 : ℕ)
    let threshold := (26 - 883 / 2 ^ 48 : ℚ) ^ 2
    882 ^ 2 ≤ 8 * (4 * 78) ^ 2 ∧ 8 * (4 * 78) ^ 2 < 883 ^ 2 ∧
      130 < threshold ∧
      2 ^ 140 < shell * (1 - 32 * (1371267715376 / 651) / (threshold - 130) ^ 4) ∧
      (1589 / 10000) * 2 ^ 143 < shell * (1 - 32 * (1371267715376 / 651) / (threshold - 130) ^ 4) := by
  rw [show Nat.choose 64 26 = 601557853127198688 by rw [Nat.choose_eq_fast_choose]; decide,
      show Nat.choose 38 26 = 2707475148 by rw [Nat.choose_eq_fast_choose]; decide]
  norm_num


-- Akita (212) and (213). Both query counts include verification on the adversary's output.
example {S : Pcs} {n : ℕ} (s : Compression.Akita.Schedule) (p : Prover S n) (advantage : Fin s.instances → ℝ)
    (queries : p.digestQueries = ![2, 0, 1]) (positions : p.digestPositions = ![3, 0, 5]) :
    s.knowledgeError p advantage =
      (p.queries + 1) * s.interactiveError + s.setupGap + ∑ i, advantage i + 12 / 2 ^ 264 := by
  norm_num [Schedule.knowledgeError, Fin.sum_univ_three, queries, positions, Nat.choose]
  rw [← add_div, show (7 : ℝ) + 5 = 12 by norm_num]

def twiceDigestNumerator (fs digests positions : ℕ) : ℕ :=
  digests * (digests - 1) + 2 * positions * fs * digests

example : let b := 2^128
    let d := 2 * b / 3
    (b - d) + d = b ∧ 2^256 < twiceDigestNumerator (b - d) d 2 ∧
      2^256 < twiceDigestNumerator (b - d) d 3 := by decide

example (q d b : ℝ) (hq : 0 ≤ q) (hd : 0 ≤ d) (spent : q + d ≤ b) :
    d ^ 2 / 2 + 2*q*d ≤ 2*b^2/3 ∧ d ^ 2 / 2 + 3*q*d ≤ 9*b^2/10 := by
  have hb : (q+d)^2 ≤ b^2 := pow_le_pow_left₀ (by linarith) spent 2
  constructor
  · nlinarith [sq_nonneg (2*q-d)]
  · nlinarith [sq_nonneg (3*q-2*d)]

example (q c t : ℝ) (hq : 0 ≤ q) (hc : 0 ≤ c) (ht : 0 ≤ t) :
    c^2/2 + 3*q*c + t^2/2 + 2*q*t ≤ (c+t)^2/2 + 3*q*(c+t) := by
  nlinarith [mul_nonneg hc ht, mul_nonneg hq ht]

example : 1000 * 9 * (2^128 + 2^64)^2 <
    (451 * 10 * 2 * (2^128 * 2^128) : ℕ) := by decide

example : let q := Compression.Verifier.fieldOrder
    (2^63 : ℕ) * 2^192 < q^4 ∧ q = 2^64 - 59 := by decide

example (fs digests : ℕ) (counted : fs + digests ≤ 2^128 + 2^64) :
    16 * twiceDigestNumerator fs digests 3 < 2 * (2^132 * 2^132) := by
  have hd : digests ≤ 2^128 + 2^64 := by omega
  have hq : fs ≤ 2^128 + 2^64 := by omega
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 16 (Nat.add_le_add
    (Nat.mul_le_mul hd ((Nat.sub_le digests 1).trans hd))
    (Nat.mul_le_mul (Nat.mul_le_mul_left (2*3) hq) hd))) (by decide)

end AkitaSchedules
