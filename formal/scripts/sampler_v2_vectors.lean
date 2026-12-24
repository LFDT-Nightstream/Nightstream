import ProtogaLattice.Proofs.FPrime.ChallengeBind
import ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# Bounded-nonce sampler vectors and Q15 witness checks
-/

namespace SamplerV2Vectors

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

abbrev Seed := List (Fin Q)

structure Draw where
  words : List (Fin Q)
  coeffs : Fin 64 → ℤ
  re : Fin 32 → ℤ
  im : Fin 32 → ℤ
  sq : Fin 32 → ℤ

def draw (seed : Seed) (nonce : ℕ) : Draw :=
  let xs := boundedNonceDraw (drawBytes seed) (Fin.ofNat Q nonce)
  let c : RqC Q 64 := challengeOfDraw xs
  let coeffs := fun j => centre (c.coeff j)
  ⟨List.ofFn xs, coeffs, eval32ReQ15 coeffs, eval32ImQ15 coeffs, eval32SqQ15 coeffs⟩

def failingRows (rs : List (Row Q)) (env : Env Q) : List ℕ :=
  rs.zipIdx.filterMap fun (r, i) =>
    if r.a.eval env * r.b.eval env + r.s.eval env ^ 7 = r.c.eval env then none else some i

def firstFailure (d : Draw) (T : ℕ) : Option (Fin 32) :=
  (List.finRange 32).find? fun k => d.sq k > (q15ThresholdSq T : ℤ)

def witness (d : Draw) (T : ℕ) : Env Q :=
  let initial : Env Q := fun j => if h : j < 64 then ofInt (d.coeffs ⟨j, h⟩) else 0
  fill ((spectralBatch 0 (q15ThresholdSq T)).ops 64) initial

def fields (seed : Seed) (T b n : ℕ) (d : Draw) : List (String × Json) :=
  [("seed_words", toJson (seed.map Fin.val)), ("seed_bytes_hex", toJson (Export.hex (drawBytes seed))),
   ("T", toJson T), ("b", toJson b), ("nonce", toJson n),
   ("squeezed_words", toJson (d.words.map Fin.val)), ("coeffs", toJson (List.ofFn d.coeffs))]

def accepted (seed : Seed) : IO Json := do
  let bs := drawBytes seed
  let nWord := ProtogaLattice.Exec.IVC.Key28.nonce bs
  unless ProtogaLattice.Exec.Circuit.Key28.pass bs nWord do
    throw (IO.userError "nonce range exhausted")
  let n := nWord.val
  let d := draw seed n
  unless (firstFailure d 27).isNone do
    throw (IO.userError "proved nonce failed Q15 check")
  let rs := spectral32Rows 0 64 25 (q15ThresholdSq 27)
  let env := witness d 27
  unless rs.length == 864 && (failingRows rs env).isEmpty do
    throw (IO.userError "invalid spectral witness")
  let sq := List.ofFn d.sq
  let digits := (List.range 32).map fun k =>
    (List.range 25).map fun i => (env (64 + k * 26 + 1 + i)).val
  return Json.mkObj (fields seed 27 8 n d ++ [
    ("eval32_re", toJson (List.ofFn d.re)), ("eval32_im", toJson (List.ofFn d.im)),
    ("eval32_sq", toJson sq), ("max_eval32_sq", toJson (sq.foldl max 0)),
    ("slack_digits_32", toJson digits), ("rows_hold", toJson true)])

def zeroSeed : Seed := List.replicate 5 0

def highNorm (T b n : ℕ) : IO Json := do
  let d := draw zeroSeed n
  let some k := firstFailure d T | throw (IO.userError "expected a failed root")
  return Json.mkObj (fields zeroSeed T b n d ++ [
    ("name", toJson s!"high_norm_nonce_t{T}"), ("root_index", toJson k.val),
    ("eval32_sq", toJson (d.sq k))])

def rejected : IO (List Json) := do
  let high27 ← highNorm 27 8 1
  let outside := draw zeroSeed 256
  let original := draw zeroSeed 0
  let changedSeed : Seed := [2 ^ 18, 0, 0, 0, 0]
  let changed := draw changedSeed 0
  let some k := firstFailure changed 27 | throw (IO.userError "stale nonce passed Q15")
  unless [outside, original].all (fun d => (firstFailure d 27).isNone) &&
      original.words != changed.words && List.ofFn original.coeffs != List.ofFn changed.coeffs do
    throw (IO.userError "negative cases do not isolate their checks")
  let env := witness original 27
  let rs := spectral32Rows 0 64 25 (q15ThresholdSq 27)
  let nonce : Lin Q := .var 0
  let rangeOps := (rangeCircuit nonce 8 (by decide)).main.ops 1
  let rangeEnv := fill rangeOps (fun i => if i = 0 then Fin.ofNat Q 256 else 0)
  let rangeFailed := failingRows (rows rangeOps) rangeEnv
  let spectralFailed := failingRows rs (witness outside 27)
  unless rangeFailed == [8] && spectralFailed.isEmpty do
    throw (IO.userError "only the nonce recomposition row should fail")
  let root := 7
  let digit := 3
  let col := 64 + 26 * root + 1 + digit
  let newDigit := ((env col).val + 1) % 3
  let forged := fun i => if i == col then Fin.ofNat Q newDigit else env i
  let failed := failingRows rs forged
  unless rs.length == 864 && (failingRows rs env).isEmpty && failed == [root * 27 + 1] do
    throw (IO.userError "slack mutation must fail exactly one row")
  let common := fields zeroSeed 27 8 0 original
  return [high27,
    Json.mkObj (fields zeroSeed 27 8 256 outside ++ [
      ("name", toJson "nonce_out_of_range"),
      ("nonce_bits", toJson ((List.range 8).map fun i => (rangeEnv (1 + i)).val)),
      ("failed_range_rows", toJson rangeFailed), ("failed_spectral_rows", toJson spectralFailed)]),
    Json.mkObj (common ++ [("name", toJson "transcript_seed_mismatch"),
      ("altered_seed_words", toJson (changedSeed.map Fin.val)),
      ("recomputed_squeezed_words", toJson (changed.words.map Fin.val)),
      ("recomputed_coeffs", toJson (List.ofFn changed.coeffs)),
      ("root_index", toJson k.val), ("eval32_sq", toJson (changed.sq k))]),
    Json.mkObj (common ++ [("name", toJson "forged_q15_slack_row"), ("root_index", toJson root),
      ("digit_index", toJson digit), ("original_digit", toJson (env col).val),
      ("forged_digit", toJson newDigit), ("row_index", toJson (root * 27 + 1))])]

def theorems : List String :=
  [``cosQ15_table_accurate, ``q15_no_wraparound_of_zmod, ``q15_threshold_certified,
   ``q15_threshold_complete, ``spectral32Rows_sound, ``spectral32Rows_complete,
   ``spectralBatch_fill, ``bounded_nonce_q15_rows, ``boundedNonceSeed_eval,
   ``fprime_challenge_bind_sound, ``fprime_challenge_bind_complete,
   ``v2SamplerT27B8_transition,
   ``ProtogaLattice.Exec.IVC.Key28.nonce_found_iff,
   ``ProtogaLattice.Exec.IVC.Key28.nonce_eq_zero_of_not_found,
   ``ProtogaLattice.Exec.IVC.Key28.nonce_minimal,
   ``uniform_t27_nonce8_honest_failure_lt, ``uniform_t26_nonce11_honest_failure_lt,
   ``bounded_nonce_grinding_bits].map Name.toString

def vectors : IO Json := do
  let edge : Seed := [Fin.ofNat Q (Q - 1), 0, Fin.ofNat Q (2 ^ 63), 1, 42]
  let seeds : List Seed := [zeroSeed, edge, [1, 2, 3, 4, 5], List.replicate 5 (Fin.ofNat Q (Q - 1))]
  let cases ← seeds.mapM accepted
  let thresholds := Json.mkObj ([26, 27].map fun t => (toString t, toJson (q15ThresholdSq t)))
  return Json.mkObj [
    ("schema", toJson "pgl-vectors/sampler_v2/sampler/v1"), ("theorems", toJson theorems),
    ("bounded_nonce_tag", toJson [boundedNonceTag.1.val, boundedNonceTag.2.val]),
    ("cos_q15", toJson (List.ofFn cosQ15)), ("thresholds", thresholds),
    ("slack_digits", toJson 25), ("rows", toJson (spectral32Rows 0 64 25 0).length),
    ("accept_cases", toJson cases), ("reject_cases", toJson (← rejected))]

end SamplerV2Vectors

def main (args : List String) : IO Unit := do
  let dir : System.FilePath := args.headD "../vectors/sampler_v2"
  let data ← SamplerV2Vectors.vectors
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "sampler.json") (data.pretty 100 ++ "\n")
