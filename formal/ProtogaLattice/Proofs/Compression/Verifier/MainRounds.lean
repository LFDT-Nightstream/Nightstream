import ProtogaLattice.Proofs.Compression.Lib.Cubic
import ProtogaLattice.Foundations.Polynomials.Computation.Tabulate
import ProtogaLattice.Implementation.Compression.Argument.Final
import ProtogaLattice.Proofs.Compression.Verifier.Complete
import ProtogaLattice.Proofs.Compression.Argument.HonestRounds
import ProtogaLattice.Proofs.Compression.Verifier.Scaled

/-!
# Computing the main sum-check messages

Inside one lookup slice the scaled column is evaluated separately. Removing that column
leaves a constant contribution on the checked zero suffix. The other pairs use the dense
rule. The message at each prefix of the supplied draws represents the polynomial used by
`Compression.Verifier.game`.
-/

namespace ProtogaLattice.Compression.Verifier.MainRounds

open ProtogaLattice.Compression.Lib LookupTail

variable {K : Type} [Field K]

/-- Direct evaluation of all pairs of a main round. -/
def dense (T : Fin 6 → ℕ → K) (n : ℕ) (point : List K) (x : K) : K :=
  ((List.range (2 ^ (n - point.length - 1))).map (pairEval T point x)).sum

theorem dense_eq (T : Fin 6 → ℕ → K) (n : ℕ) (point : List K) (x : K) :
    dense T n point x = (combRound n T mainComb point).eval x := by
  unfold dense combRound
  rw [cubeSum_eq_sum_range, Polynomial.eval_finsetSum]
  simp only [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
  exact Finset.sum_congr rfl fun i _ => (pair_eval T point x i).symm

def outside (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (point : List K) (x : K) : K :=
  let width := 2 ^ (s.vars - point.length - 1)
  let start := s.offset / 2 ^ s.vars * width
  let stop := start + width
  let term := pairEval T point x
  ((List.range start).map term).sum +
    ((List.range (2 ^ (n - point.length - 1) - stop)).map fun i => term (stop + i)).sum

theorem outside_eq (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (point : List K) (x : K) :
    outside T n s point x = (Scaled.outside T n s point).eval x := by
  unfold outside Scaled.outside
  dsimp only
  simp only [Polynomial.eval_add, Polynomial.eval_finsetSum, pair_eval, Finset.sum_Ico_eq_sum_range,
    ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]

/-- The scaled term accounts for the entire slice, including the deferred chunks.
Only the other five columns are needed for the remaining contribution. -/
def residual (t : Fin 6 → ℕ → K) (n : ℕ) (tail : Window) (pre point : List K)
    (b lam inv x : K) : K :=
  let u := Scaled.withoutScaled t
  if point.length < tail.bits then
    deferredEval u n tail.first tail.count pre point b (tail.bits - point.length - 1) 0 lam inv 0 x
  else dense u n point x

/-- Assemble the same outside and residual contributions with either form of scaled evaluation. -/
def assemble (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (tail : Window)
    (beta : List K) (lam inv : K) (point : List K) (x : K) (scaled : List K → K → List K → K) : K :=
  match beta.drop point.length with
  | [] => dense T n point x
  | b :: rest =>
    let pre := beta.take point.length
    let t := Scaled.sliceTables T s
    outside T n s point x +
      (residual t s.vars tail pre point b lam inv x + scaled pre b rest)

/-- Evaluate one main round with a selected suffix. Supply the local equality coordinates
`beta`, the lookup weights and the inverse at zero as in `sample_eq`. -/
def sample (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (tail : Window) (split : ℕ)
    (beta : List K) (xi lam inv : K) (point : List K) (x : K) : K :=
  assemble T n s tail beta lam inv point x fun pre b rest =>
    Scaled.splitSample (min split s.vars) pre point rest xi b x (Scaled.sliceTables T s 4)

variable {F : Type} [Field F] [DecidableEq F] [Algebra F K] {P : Params F K}
  {c : Fin P.claims} {w : Window} {W V : ℕ → F} {τ : Fin P.lookups → F} {codes : ℕ → ℕ}

theorem local_chunk (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    {u : ℕ} (hu : u < w.count) :
    Chunk (Scaled.withoutScaled (Scaled.sliceTables (mainTables P st W V τ ch) (P.shape c).witness))
      (w.first + u) (ch.beta.take w.bits) (w.weight c ch u) (ch.lam c) (zeroInverse P τ ch.psi) 0 := by
  have chunk := r.chunk st ch hu
  have len : (ch.beta.take w.bits).length = w.bits := by
    have span := le_trans r.width (r.layout.span_fit c r.lookup).2
    simp [Challenges.beta, span]
  have shift (j : ℕ) : (w.start (P.shape c).witness + u) * 2 ^ (ch.beta.take w.bits).length + j =
      (P.shape c).witness.offset + ((w.first + u) * 2 ^ (ch.beta.take w.bits).length + j) := by
    rw [len, r.aligned]
    rfl
  constructor <;> intro j hj <;> simp [Scaled.withoutScaled, Scaled.sliceTables, ← shift, -List.length_take]
  · exact chunk.witness j hj
  · exact chunk.equality j hj
  · exact chunk.inverse j hj
  · exact chunk.constant j hj

theorem residual_eq (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    (pre point rest : List K) (b x : K) (len : pre.length = point.length)
    (beta : ch.beta.take (P.shape c).witness.vars = pre ++ b :: rest) :
    let s := (P.shape c).witness
    let t := Scaled.sliceTables (mainTables P st W V τ ch) s
    residual t s.vars w pre point b (ch.lam c) (zeroInverse P τ ch.psi) x =
      (combRound s.vars (Scaled.withoutScaled t) mainComb point).eval x := by
  dsimp only [residual]
  split
  · rename_i inner
    let left := w.bits - point.length - 1
    have width := r.width
    have size := congrArg List.length beta
    simp only [Challenges.beta, List.length_take, List.length_ofFn,
      min_eq_left (r.layout.span_fit c r.lookup).2, List.length_append, List.length_cons] at size
    have short : ch.beta.take w.bits = pre ++ b :: rest.take left := by
      have h := congrArg (List.take w.bits) beta
      rw [List.take_take, min_eq_left width, List.take_append,
        List.take_of_length_le (show pre.length ≤ w.bits by omega),
        show w.bits - pre.length = left + 1 by unfold left; omega,
        List.take_succ_cons] at h
      exact h
    have length : (rest.take left).length = left := by
      rw [List.length_take, min_eq_left (by unfold left; omega)]
    have fits : (w.first + w.count) * 2 ^ (rest.take left).length ≤
        2 ^ ((P.shape c).witness.vars - point.length - 1) := by
      apply Nat.le_of_mul_le_mul_right _ (show 0 < 2 ^ (point.length + 1) by positivity)
      rw [length, mul_assoc, ← pow_add, ← pow_add,
        show left + (point.length + 1) = w.bits by unfold left; omega,
        show (P.shape c).witness.vars - point.length - 1 + (point.length + 1) =
          (P.shape c).witness.vars by omega]
      exact r.fits
    have chunks := fun u hu => local_chunk r st ch (u := u) hu
    rw [short] at chunks
    rw [← deferred_eq _ _ _ _ _ _ _ _ len.symm fits chunks, deferred_eval, length]
    simp [deferredEval, lookupTailEval, left]
  · exact dense_eq ..

theorem sample_eq (r : Ready P c w W V τ codes) (st : Statement P) (ch : Challenges P)
    (split : ℕ) (point : List K) (x : K) :
    let s := (P.shape c).witness
    let T := mainTables P st W V τ ch
    sample T P.witnessVars s w split (ch.beta.take s.vars) (ch.xi c) (ch.lam c)
      (zeroInverse P τ ch.psi) point x = (combRound P.witnessVars T mainComb point).eval x := by
  dsimp only [sample, assemble]
  split
  · exact dense_eq ..
  · rename_i b rest dropped
    let beta := ch.beta.take (P.shape c).witness.vars
    have eq : beta = beta.take point.length ++ b :: rest := by
      rw [← dropped]
      exact (List.take_append_drop ..).symm
    have len : (beta.take point.length).length = point.length := by
      have size := congrArg List.length dropped
      change (beta.drop point.length).length = _ at size
      rw [List.length_drop, List.length_cons] at size
      rw [List.length_take, min_eq_left (by omega)]
    rw [outside_eq, residual_eq r st ch _ _ _ _ _ len eq]
    exact (Scaled.split_lookup_round st W V τ ch c r.layout r.lookup r.disjoint _
      _ _ _ _ _ len (min_le_right ..) eq).symm

/-- Round i consumes only the challenges strictly preceding it. -/
def messages (evaluate : List K → K → K) {n : ℕ} (draws : Fin n → K) (i : Fin n) : Fin 4 → K :=
  cubic (evaluate ((List.ofFn draws).take i.val))

open ProtogaLattice.Exec

/-- Tabulate one projection for all rounds in its phase. On an empty phase skip it.
The fallback on indices outside the cache preserves the total function. -/
def withProjection {α : Type} (bits : ℕ) (f : ℕ → K) (k : (ℕ → K) → α) : α :=
  let size := if bits = 0 then 0 else 2 ^ bits
  withTab (fun i : Fin size => f i.val) fun values =>
    k fun i => if h : i < size then values ⟨i, h⟩ else f i

omit [Field K] in
theorem withProjection_eq {α : Type} (bits : ℕ) (f : ℕ → K) (k : (ℕ → K) → α) :
    withProjection bits f k = k f := by
  simp [withProjection, withTab]

def phaseSample (projected rebuilt : ℕ → K) (split : ℕ) (pre point rest : List K)
    (xi b x : K) : K :=
  let factor := xi * eqEval pre point
  if point.length < split then
    Scaled.sample factor b (rest.take (split - (point.length + 1))) (fold point projected) x
  else
    Scaled.sample factor b rest (fold (point.drop split) rebuilt) x

theorem phaseSample_eq (table : ℕ → K) (split : ℕ) (beta draws rest : List K)
    (i : ℕ) (xi b x : K) (dropped : beta.drop (draws.take i).length = b :: rest) :
    let point := draws.take i
    let pre := beta.take point.length
    phaseSample (Scaled.project split (beta.drop split) table)
      (Scaled.rebuild (draws.take split) table) split pre point rest xi b x =
      Scaled.splitSample split pre point rest xi b x table := by
  dsimp only [phaseSample, Scaled.splitSample]
  split
  · rename_i early
    have suffix : rest.drop (split - ((draws.take i).length + 1)) = beta.drop split := by
      have e := congrArg (List.drop (split - (draws.take i).length)) dropped
      rw [List.drop_drop, Nat.add_sub_of_le (by omega),
        show split - (draws.take i).length = split - ((draws.take i).length + 1) + 1 by omega,
        List.drop_succ_cons] at e
      exact e.symm
    rw [suffix]
  · rename_i late
    have bound := List.length_take_le i draws
    rw [List.take_take, min_eq_left (show split ≤ i by omega)]

/-- Compute the complete sequence as data. The high-coordinate projection depends only
on beta and the rebuild only on the first split challenges. Both are shared across rounds,
and each round computes four samples once for all four output coefficients. -/
def cached (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (tail : Window) (split : ℕ)
    (beta : List K) (xi lam inv : K) (draws : Fin n → K) : Vector (Vector K 4) n :=
  let cut := min split s.vars
  let table := Scaled.sliceTables T s 4
  let challenges := List.ofFn draws
  withProjection cut (Scaled.project cut (beta.drop cut) table) fun projected =>
  withProjection (s.vars - cut) (Scaled.rebuild (challenges.take cut) table) fun rebuilt =>
  Vector.ofFn fun i : Fin n =>
    let point := challenges.take i.val
    cubicData fun x =>
      assemble T n s tail beta lam inv point x fun pre b rest =>
        phaseSample projected rebuilt cut pre point rest xi b x

theorem cached_eq (T : Fin 6 → ℕ → K) (n : ℕ) (s : Slice) (tail : Window) (split : ℕ)
    (beta : List K) (xi lam inv : K) (draws : Fin n → K) :
    vecFn₂ (cached T n s tail split beta xi lam inv draws) =
      messages (sample T n s tail split beta xi lam inv) draws := by
  simp only [cached, withProjection_eq]
  funext i j
  have getFn (f : Fin n → Vector K 4) : (Vector.ofFn f).get i = f i := by
    simp [Vector.get]
    rfl
  rw [vecFn₂, getFn]
  unfold messages cubic sample
  congr 2
  funext x
  unfold assemble
  split
  · rfl
  · rename_i b rest dropped
    dsimp only
    rw [phaseSample_eq _ _ _ _ _ _ _ _ _ dropped]

/-- Select the zero suffix once and evaluate on the tables of the main sum-check.
The external draws represent the successive verifier challenges. -/
def proverData (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (c : Fin P.claims) (w : Window) (codes : ℕ → ℕ) (split : ℕ)
    (draws : Fin P.witnessVars → K) : Vector (Vector K 4) P.witnessVars :=
  let tail := w.select (P.shape c) W codes
  let s := (P.shape c).witness
  let T := mainTables P st W V τ ch
  cached T P.witnessVars s tail split (ch.beta.take s.vars) (ch.xi c)
    (ch.lam c) (zeroInverse P τ ch.psi) draws

/-- The function view of the materialized coefficients, used by `coeffPoly`.
When executing the entire sequence, pass `proverData` to `vecFn₂` once. -/
def prover (P : Params F K) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (c : Fin P.claims) (w : Window) (codes : ℕ → ℕ) (split : ℕ)
    (draws : Fin P.witnessVars → K) : Fin P.witnessVars → Fin 4 → K :=
  vecFn₂ (proverData P st W V τ ch c w codes split draws)

theorem prover_eq (r : Candidate P c w V τ codes) (st : Statement P) (W : ℕ → F)
    (ch : Challenges P) (split : ℕ) (draws : Fin P.witnessVars → K) (i : Fin P.witnessVars)
    (six : (6 : K) ≠ 0) :
    coeffPoly (prover P st W V τ ch c w codes split draws i) =
      combRound P.witnessVars (mainTables P st W V τ ch) mainComb ((List.ofFn draws).take i.val) := by
  let truth := combRound_truth P.witnessVars 3 (mainTables P st W V τ ch) mainComb mainComb_degree
  have short : ((List.ofFn draws).take i.val).length < P.witnessVars :=
    lt_of_le_of_lt (List.length_take_le ..) i.isLt
  unfold prover proverData
  rw [cached_eq]
  unfold messages
  rw [funext (sample_eq (r.select W) st ch split ((List.ofFn draws).take i.val))]
  exact cubic_eq _ (truth.degree _ short) six

open ProtogaLattice.Exec.IVC.Lane.CompressedArgument ProtogaLattice.Exec.Circuit
attribute [local instance] fact_nonSquare_v1

/-- Replay the computed messages against the claimed sum for this challenge sequence. -/
def replay (P : Params Base E) (st : Statement P) (W V : ℕ → Base) (τ : Fin P.lookups → Base)
    (ch : Challenges P) (c : Fin P.claims) (w : Window) (codes : ℕ → ℕ) (split : ℕ)
    (draws : Fin P.witnessVars → E) : Option E :=
  let data := proverData P st W V τ ch c w codes split draws
  checkRounds (vecFn₂ data) draws (claimedSum P st ch)

theorem prover_checked {P : Params Base E} {c : Fin P.claims} {w : Window}
    {V : ℕ → Base} {τ : Fin P.lookups → Base} {codes : ℕ → ℕ}
    (r : Candidate P c w V τ codes) (st : Statement P) (W : ℕ → Base)
    (ch : Challenges P) (split : ℕ) (draws : Fin P.witnessVars → E) :
    let truth := combTruth P.witnessVars (mainTables P st W V τ ch) mainComb
    checkRounds (prover P st W V τ ch c w codes split draws) draws (truth []) =
      some (truth (List.ofFn draws)) := by
  have six : (6 : E) ≠ 0 := by decide
  have honest := combRound_truth P.witnessVars 3 (mainTables P st W V τ ch) mainComb mainComb_degree
  exact checkRounds_honest _ draws honest [] (by simp) (fun i => prover_eq r st W ch split draws i six)

/-- Applied to the honest inputs of `Verifier.honest_sum`, the round verifier consumes the
public claimed sum and returns the final value used by `Verifier.main_check_honest`. -/
theorem prover_honest {P : Params Base E} {c : Fin P.claims} {w : Window}
    {W V : ℕ → Base} {τ : Fin P.lookups → Base} {codes : ℕ → ℕ}
    (r : Candidate P c w V τ codes) (st : Statement P) (ch : Challenges P)
    (split : ℕ) (draws : Fin P.witnessVars → E)
    (relation : Relation P st W) (counts : HonestCounts P W)
    (inverses : HonestInverses P W V τ) (distinct : TablesDistinct P)
    (τ_ok : ∀ d, (P.shape d).lookup = true → ∀ k, ∀ v < 2 * (P.shape d).bound + 1,
      τ k ≠ tableValue (P.shape d).bound v) :
    replay P st W V τ ch c w codes split draws =
      some (combTruth P.witnessVars (mainTables P st W V τ ch) mainComb (List.ofFn draws)) := by
  unfold replay
  rw [← honest_sum st W V τ ch r.layout relation counts inverses distinct τ_ok,
    ← main_truth_nil st W V τ ch]
  exact prover_checked r st W ch split draws

end ProtogaLattice.Compression.Verifier.MainRounds
