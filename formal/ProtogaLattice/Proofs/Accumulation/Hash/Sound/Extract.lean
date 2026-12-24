import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Invariant
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Fresh
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.FirstZeroCheck
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.SecondZeroCheck
import ProtogaLattice.Proofs.Accumulation.Hash.BaseWord
import ProtogaLattice.Proofs.Accumulation.Hash.Family
import ProtogaLattice.Proofs.Transcript.Code.Interleave

/-!
# What the extractor of the accumulation step returns

Paper: ePrint 2025/753, Construction 9.5 and the proofs of Lemmas 5.11, 6.6, 7.3 and 8.4, read
back from the new accumulator to the step's words. Within unique decoding.

* `correctRows_restrict_eq_some`, `stepExtract_eq_some`: when codewords agree with the step's
  rows on the extractor's set, and the set misses fewer positions than the distance, the
  extractor returns those codewords, decoded.
* `stepExtract_eq_nearest`: what the extractor returns is the candidate of each row, the
  message that the bad sets of `stepGame` name by choice (`nearest`).
* `claims_hold_of_goodAt`: outside the bad sets of `τ` and `ω`, messages that are `GoodAt` the
  first level at the claimed sum have codewords of which every claim holds (Lemma 6.6's
  zerocheck round).
* `exists_index_zero`, `exists_index_shift`: where the folded evaluation claim and a shift claim
  sit among the `2^ρ` evaluation claims.
* `extracts_of_good`: the argument from the end of a play. If the fresh and first zerocheck
  points, `ω`, the shift queries and `ξ` are outside their bad sets, the first sum-check carries
  its invariant back, and the second sum-check's first claim is true when its last is, then the
  outcome has `Extracts`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Words

variable {ι A : Type*} [Fintype ι] [DecidableEq ι] [DecidableEq A]

/-- The positions outside the set where two words have the same symbol number their distance. -/
theorem card_compl_agree (u v : ι → A) :
    #(univ.filter fun x => u x = v x)ᶜ = hammingDist u v := by
  rw [compl_filter]
  rfl

/-- Two words with the same symbols on `S` differ at most outside `S`. -/
theorem hammingDist_le_card_compl {u v : ι → A} {S : Finset ι} (h : ∀ x ∈ S, u x = v x) :
    hammingDist u v ≤ #Sᶜ :=
  card_le_card fun x hx => mem_compl.mpr fun hxS => (mem_filter.mp hx).2 (h x hxS)

omit [Fintype ι] [DecidableEq A] in
theorem eraseRow_restrict {N : ℕ} (S : Finset ι) (f : Fin N → ι → A) (i : Fin N) :
    eraseRow (Code.restrict S fun x => some fun i => f i x) i = Code.restrict S fun x => some (f i x) := by
  funext x
  by_cases hx : x ∈ S <;> simp [eraseRow, Code.restrict, hx]

/-- **Correction of rows on an agreement set.** If each row `f i` has the symbols of a codeword
`U i` on `S`, and fewer than `d` positions lie outside `S`, then `correctRows` returns the
codewords on the rows restricted to `S`. -/
theorem correctRows_restrict_eq_some {C : Set (ι → A)} {d N : ℕ}
    {ec : (ι → Option A) → Option (ι → A)} (hec : IsErasureCorrector C d ec) {S : Finset ι}
    (hS : #Sᶜ < d) {f U : Fin N → ι → A} (hU : ∀ i, U i ∈ C) (hon : ∀ i, ∀ x ∈ S, U i x = f i x) :
    correctRows ec (Code.restrict S fun x => some fun i => f i x) = some fun x i => U i x := by
  have hrow : ∀ i, ec (eraseRow (Code.restrict S fun x => some fun i => f i x) i) = some (U i) := by
    intro i
    rw [eraseRow_restrict]
    refine hec.restrict_eq_some (hU i) (disjoint_left.mpr fun x hx hdis => ?_) hS
    simp [disagree, hon i x hx] at hdis
  have hall : ∀ i, (ec (eraseRow (Code.restrict S fun x => some fun i => f i x) i)).isSome :=
    fun i => by simp [hrow i]
  unfold correctRows
  rw [dite_eq_left hall]
  refine congrArg some (funext fun x => funext fun i => ?_)
  have hget : (ec (eraseRow (Code.restrict S fun x => some fun i => f i x) i)).get (hall i) = U i :=
    Option.some.inj (by rw [Option.some_get]; exact hrow i)
  exact congrFun hget x

omit [DecidableEq A] in
/-- What `correctRows` returns on rows restricted to `S`: each row is a codeword with the row's
symbols on `S`. -/
theorem correctRows_restrict_of_eq_some {C : Set (ι → A)} {d N : ℕ}
    {ec : (ι → Option A) → Option (ι → A)} (hec : IsErasureCorrector C d ec) {S : Finset ι}
    {f : Fin N → ι → A} {U : ι → Fin N → A}
    (h : correctRows ec (Code.restrict S fun x => some fun i => f i x) = some U) (i : Fin N) :
    (fun x => U x i) ∈ C ∧ ∀ x ∈ S, U x i = f i x := by
  unfold correctRows at h
  split_ifs at h with hall
  have hrow : ec (Code.restrict S fun x => some (f i x)) = some fun x => U x i := by
    rw [← eraseRow_restrict, ← Option.some_get (hall i)]
    exact congrArg some (funext fun x => congrFun (congrFun (Option.some.inj h) x) i)
  obtain ⟨hC, -, hon⟩ := hec.of_restrict_eq_some hrow
  exact ⟨hC, fun x hx => hon x hx _ rfl⟩

end Words

section Index

variable {s t ρ : ℕ}

/-- The first of the `1 + s + t = 2^ρ` evaluation claims has an index on the cube. -/
theorem exists_index_zero (h : 1 + s + t = 2 ^ ρ) :
    ∃ i : Fin ρ → Bool, ∀ (A : Type) (a : Fin 1 → A) (b : Fin s → A) (c : Fin t → A),
      Fin.append (Fin.append a b) c (Fin.cast h.symm (binEquiv ρ i)) = a 0 := by
  refine ⟨(binEquiv ρ).symm (Fin.cast h (Fin.castAdd t (Fin.castAdd s 0))), fun A a b c => ?_⟩
  rw [Equiv.apply_symm_apply, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left, Fin.append_left]

/-- Shift claim `j` of the `1 + s + t = 2^ρ` evaluation claims has an index on the cube. -/
theorem exists_index_shift (h : 1 + s + t = 2 ^ ρ) (j : Fin t) :
    ∃ i : Fin ρ → Bool, ∀ (A : Type) (a : Fin 1 → A) (b : Fin s → A) (c : Fin t → A),
      Fin.append (Fin.append a b) c (Fin.cast h.symm (binEquiv ρ i)) = c j := by
  refine ⟨(binEquiv ρ).symm (Fin.cast h (Fin.natAdd (1 + s) j)), fun A a b c => ?_⟩
  rw [Equiv.apply_symm_apply, Fin.cast_cast, Fin.cast_eq_self, Fin.append_right]

end Index

variable {F K : Type} [Field F] [Field K] [Algebra F K] {m κ k ν lam l₁ l₂ s t ρ r d : ℕ}

/-- Word `i` of the step sits at the point of index `i` of the padded family. -/
theorem StepInput.words_symm (I : StepInput F K m κ ν l₁ l₂) (h : l₁ + l₂ ≤ 2 ^ lam)
    (i : Fin (l₁ + l₂)) :
    I.words (lam := lam) ((binEquiv lam).symm ⟨i.val, i.isLt.trans_le h⟩) = I.rows i :=
  padCube_symm 0 _ h i

section Decode

variable [DecidableEq F] {e : ℕ} (coords : K ≃ₗ[F] (Fin e → F))

/-- `basePart coords` is the identity on `F`. -/
theorem basePart_algebraMap (a : F) : basePart coords (algebraMap F K a) = a := by
  have hne : ∃ l, coords 1 l ≠ 0 := by
    by_contra h
    push Not at h
    exact one_ne_zero (coords.map_eq_zero_iff.mp (funext h))
  obtain ⟨l, hl⟩ : ∃ l, unitCoord coords = some l := by
    obtain ⟨l, hl⟩ := hne
    refine Option.isSome_iff_exists.mp (List.find?_isSome.mpr ⟨l, List.mem_finRange l, ?_⟩)
    simpa using hl
  have hl0 : coords 1 l ≠ 0 := by simpa using List.find?_some hl
  unfold basePart
  rw [hl, Option.elim_some, LinearMap.smul_apply, LinearMap.comp_apply, LinearMap.proj_apply,
    LinearEquiv.coe_coe, Algebra.algebraMap_eq_smul_one, map_smul, Pi.smul_apply, smul_eq_mul,
    smul_eq_mul, mul_left_comm, inv_mul_cancel₀ hl0, mul_one]

/-- `basePart` is the identity on a lifted message. -/
theorem basePart_liftMsg (w : Fin k → F) : (fun i => basePart coords (liftMsg w i)) = w :=
  funext fun i => basePart_algebraMap coords (w i)

omit [DecidableEq F] in
/-- `coordDec` is a left inverse of the extension code's encoder. -/
theorem coordDec_extendEnc {n : ℕ} (C₀ : Code.LinearCode F k n) (v : Fin k → K) :
    coordDec C₀ coords ((C₀.extend K).enc v) = v := by
  funext i
  unfold coordDec
  rw [LinearEquiv.symm_apply_eq]
  funext l
  have h : (fun j => coords ((C₀.extend K).enc v j) l) = C₀.enc fun i => coords (v i) l :=
    apply_extendEnc C₀.enc ((LinearMap.proj l).comp coords.toLinearMap) v
  rw [h, C₀.dec_enc]

end Decode

section Extract

variable [DecidableEq F] [DecidableEq K] {e : ℕ}

/-- **What the extractor returns on an agreement set.** If the codewords of the messages `vr`
have the symbols of the step's rows on the set where `u'` has the symbols of the fold, and that
set misses fewer positions than the distance, the extractor returns the base parts of the fresh
rows' messages, and the old rows' codewords with their messages. -/
theorem stepExtract_eq_some (C₀ : Code.LinearCode F k (2 ^ ν))
    (coords : K ≃ₗ[F] (Fin e → F))
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range (C₀.extend K).onCube.encode) d ec)
    (o : Outcome F K m κ ν lam l₁ l₂ t ρ) {u' : (Fin ν → Bool) → K}
    (hS : #(univ.filter fun x => u' x = mlFold o.ch.γ (o.input.words (lam := lam)) x)ᶜ < d)
    {vr : Fin (l₁ + l₂) → Fin k → K}
    (hon : ∀ i, ∀ x ∈ univ.filter fun x => u' x = mlFold o.ch.γ (o.input.words (lam := lam)) x,
      (C₀.extend K).onCube.encode (vr i) x = o.input.rows i x) :
    stepExtract C₀ coords ec o u' =
      some (fun j i => basePart coords (vr (Fin.castAdd l₂ j) i),
        fun j => ⟨(C₀.extend K).onCube.encode (vr (Fin.natAdd l₁ j)), vr (Fin.natAdd l₁ j)⟩) := by
  have hdec : ∀ w : Fin k → K, coordDec C₀ coords
      ((cubeWord ν).symm fun x => (C₀.extend K).onCube.encode w x) = w := fun w => by
    rw [show (fun x => (C₀.extend K).onCube.encode w x) = cubeWord ν ((C₀.extend K).enc w) from
      Code.LinearCode.onCube_encode _ w, Equiv.symm_apply_apply, coordDec_extendEnc]
  unfold stepExtract
  rw [correctRows_restrict_eq_some hec hS (U := fun i => (C₀.extend K).onCube.encode (vr i))
    (fun i => ⟨_, rfl⟩) hon, Option.map_some]
  simp only [hdec]

/-- **The extractor returns the candidates.** Within unique decoding, when the extractor's set
misses at most `radius` positions, what the erasure corrector returns is, row by row, the
candidate that the bad sets of `stepGame` name by choice: a fresh witness is the base part of
`nearest` of its lifted word, and an old accumulator's message is `nearest` of its word. -/
theorem stepExtract_eq_nearest (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (coords : K ≃ₗ[F] (Fin e → F))
    (hcode : P.code = (C₀.extend K).onCube)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range P.code.encode) d ec)
    (o : Outcome F K m κ ν lam l₁ l₂ t ρ) {u' : (Fin ν → Bool) → K}
    (hS : #(univ.filter fun x => u' x = mlFold o.ch.γ (o.input.words (lam := lam)) x)ᶜ ≤
      P.radius)
    {ws : Fin l₁ → Fin k → F} {oldWs : Fin l₂ → AccWitness K k ν}
    (h : stepExtract C₀ coords ec o u' = some (ws, oldWs)) :
    (∀ j, ws j = fun i =>
      basePart coords (nearest P.code P.radius (liftWord K (o.input.fresh j)) i)) ∧
    ∀ j, (oldWs j).msg = nearest P.code P.radius (o.input.oldWords j) ∧
      (oldWs j).word = P.code.encode (nearest P.code P.radius (o.input.oldWords j)) := by
  obtain ⟨U, hU, -⟩ := Option.map_eq_some_iff.mp h
  have hrow := correctRows_restrict_of_eq_some hec hU
  choose vr hvr using fun i => (hrow i).1
  have hon : ∀ i, ∀ x ∈ univ.filter fun x =>
      u' x = mlFold o.ch.γ (o.input.words (lam := lam)) x,
      P.code.encode (vr i) x = o.input.rows i x := fun i x hx => by
    rw [hvr i]
    exact (hrow i).2 x hx
  have hnear : ∀ i, nearest P.code P.radius (o.input.rows i) = vr i := fun i =>
    nearest_eq hd he ⟨_, hS, fun _ => hon i⟩
  rw [stepExtract_eq_some C₀ coords (hcode ▸ hec) o (lt_of_le_of_lt hS (by omega)) (vr := vr)
    (fun i x hx => by rw [← hcode]; exact hon i x hx)] at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
  have hfr : ∀ j, o.input.rows (Fin.castAdd l₂ j) = liftWord K (o.input.fresh j) := fun j => by
    unfold StepInput.rows
    rw [Fin.append_left]
  have hol : ∀ j, o.input.rows (Fin.natAdd l₁ j) = o.input.oldWords j := fun j => by
    unfold StepInput.rows
    rw [Fin.append_right]
  refine ⟨fun j => ?_, fun j => ⟨?_, ?_⟩⟩
  · rw [← hfr, hnear]
  · rw [← hol, hnear]
  · rw [← hol, hnear, hcode]

end Extract

section Claims

variable [Fintype K] [DecidableEq K]

/-- **The zerocheck of the first sum-check, read back** (ePrint 2025/753, Lemma 6.6). Within
unique decoding, when `τ` and `ω` are outside their bad sets, messages that are `GoodAt` the
first level at the claimed sum `σ⁽¹⁾` have codewords of which every claim holds: both of each
claim's equations. -/
theorem claims_hold_of_goodAt (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (fs : (Fin lam → Bool) → (Fin ν → Bool) → K)
    {τ : Fin lam → K} {ω : K}
    (hτ : claimGap P.system cs (codeWitnesses P.code (candidate P.code P.radius fs)) ≠ 0 →
      mlFold τ (claimGap P.system cs (codeWitnesses P.code (candidate P.code P.radius fs))) ≠ 0)
    (hω : ω ∉ pairBad
      (mlFold τ (claimGap P.system cs (codeWitnesses P.code (candidate P.code P.radius fs)))))
    {S₀ : Finset (Fin ν → Bool)} (hS : #S₀ᶜ ≤ P.radius) {v : (Fin lam → Bool) → Fin k → K}
    (hv : GoodAt P S₀ (Level.start cs fs τ ω) (firstTarget τ ω cs) v) (i : Fin lam → Bool) :
    mleVal (P.code.encode (v i)) (cs i).α = (cs i).μ ∧
      P.system.bundle (cs i).τ (cs i).x (v i) = (cs i).η := by
  have hcand : candidate P.code P.radius fs = v := candidate_eq hd he ⟨S₀, hS, hv.1⟩
  rw [hcand] at hτ hω
  have hsum : ∑ i, firstSummand P.system τ ω cs (codeWitnesses P.code v) (cube i) =
      firstTarget τ ω cs := by
    have h2 := hv.2
    unfold Level.sum Level.start at h2
    rw [one_mul] at h2
    exact h2.symm
  have hzero := (first_zerocheck_iff P.system cs (codeWitnesses P.code v) τ ω).mp hsum
  have hgap : claimGap P.system cs (codeWitnesses P.code v) = 0 := by
    by_contra hne
    exact pair_ne_zero hω (hτ hne) hzero
  exact (claimGap_eq_zero_iff P.system cs (codeWitnesses P.code v) i).mp (congrFun hgap i)

end Claims

section Leaf

variable [Fintype K] [DecidableEq K] [DecidableEq F] {e : ℕ}

/-- **The extraction argument from the end of a play** (ePrint 2025/753, the knowledge states of
Lemmas 5.11, 6.6, 7.3 and 8.4 walked back from the new accumulator). The code is the extension
of a base code `C₀`, read on the cube, of distance `d` with `2 · radius < d`. On a run that ends
in an outcome, suppose that

* each fresh zerocheck point is not a zero of its table that is not zero (`hfresh`), and the
  same for `τ` (`hτ`) and `ξ` (`hξ`); `ω` and the shift queries are outside their bad sets;
* the first sum-check carries its invariant back from its last claim `final` (`hfirst`), and the
  verifier's check of `final` passed (`hfinal`);
* the second sum-check's first claim is true of the candidate of the new word when the new
  claim's evaluation is (`hsecond`).

Then the outcome has `Extracts`. -/
theorem extracts_of_good (P : StepParams F K m κ k ν lam l₁ l₂ s t ρ)
    (C₀ : Code.LinearCode F k (2 ^ ν)) (coords : K ≃ₗ[F] (Fin e → F))
    (hcode : P.code = (C₀.extend K).onCube)
    (hd : HasDist (Set.range P.code.encode) d) (he : 2 * P.radius < d)
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hec : IsErasureCorrector (Set.range P.code.encode) d ec)
    (o : Outcome F K m κ ν lam l₁ l₂ t ρ) (ν₀ final : K)
    (hfresh : ∀ j,
      P.system.rowVal (liftWord K (o.input.xs j))
          (nearest P.code P.radius (liftWord K (o.input.fresh j))) ≠ 0 →
        mlFold (o.τs j) (P.system.rowVal (liftWord K (o.input.xs j))
          (nearest P.code P.radius (liftWord K (o.input.fresh j)))) ≠ 0)
    (hτ : claimGap P.system (o.claims P)
        (codeWitnesses P.code (candidate P.code P.radius (o.input.words (lam := lam)))) ≠ 0 →
      mlFold o.ch.τ (claimGap P.system (o.claims P)
        (codeWitnesses P.code (candidate P.code P.radius (o.input.words (lam := lam))))) ≠ 0)
    (hω : o.ch.ω ∉ pairBad (mlFold o.ch.τ (claimGap P.system (o.claims P)
        (codeWitnesses P.code (candidate P.code P.radius (o.input.words (lam := lam)))))))
    (hfirst : ∀ (S₀ : Finset (Fin ν → Bool)) (w₀ : Fin k → K), #S₀ᶜ ≤ P.radius →
      (∀ x ∈ S₀, P.code.encode w₀ x = mlFold o.ch.γ (o.input.words (lam := lam)) x) →
      final = (Level.start (o.claims P) o.input.words o.ch.τ o.ch.ω).last P.system P.code
        o.ch.γ w₀ →
      ∃ v, GoodAt P S₀ (Level.start (o.claims P) o.input.words o.ch.τ o.ch.ω)
        (firstTarget o.ch.τ o.ch.ω (o.claims P)) v ∧ mlFold o.ch.γ v = w₀)
    (hfinal : final = eqVal o.ch.τ o.ch.γ * (ν₀ + o.ch.ω * o.η))
    (hshift : o.ch.shift ∉ shiftBad P.radius t
      (P.code.encode (nearest P.code P.radius o.newWord))
      (mlFold o.ch.γ (o.input.words (lam := lam))))
    (hξ : (fun i => mleVal (P.code.encode (nearest P.code P.radius o.newWord))
          (stepPoints P.points (o.claims P) o.ch.γ o.ch.shift i) -
        evalValues P.points ν₀
          (fun j => mlFold o.ch.γ fun i => o.input.words i (o.ch.shift j)) i) ≠ 0 →
      mlFold o.ch.ξ (fun i => mleVal (P.code.encode (nearest P.code P.radius o.newWord))
          (stepPoints P.points (o.claims P) o.ch.γ o.ch.shift i) -
        evalValues P.points ν₀
          (fun j => mlFold o.ch.γ fun i => o.input.words i (o.ch.shift j)) i) ≠ 0)
    (hsecond : mleVal (P.code.encode (nearest P.code P.radius o.newWord)) o.ch.α = o.μ →
      ∑ a, secondSummand o.ch.ξ (stepPoints P.points (o.claims P) o.ch.γ o.ch.shift)
          (P.code.encode (nearest P.code P.radius o.newWord)) (cube a) =
        secondTarget o.ch.ξ (evalValues P.points ν₀
          fun j => mlFold o.ch.γ fun i => o.input.words i (o.ch.shift j))) :
    Extracts P C₀ coords ec o := by
  have hC₀ : HasDist (C₀.words : Set (Fin (2 ^ ν) → F)) d :=
    (Code.LinearCode.hasDist_extend C₀ d).mp
      ((Code.LinearCode.hasDist_onCube (C₀.extend K) d).mp (hcode ▸ hd))
  rintro u' ⟨w', rfl, hμ, hη⟩ hclose
  have hnear : nearest P.code P.radius o.newWord = w' :=
    nearest_eq hd he ⟨univ.filter fun x => P.code.encode w' x = o.newWord x,
      by rw [card_compl_agree, hammingDist_comm]; exact hclose,
      fun _ x hx => (mem_filter.mp hx).2⟩
  rw [hnear] at hshift hξ hsecond
  have hgap := (second_zerocheck_iff (P.code.encode w')
    (stepPoints P.points (o.claims P) o.ch.γ o.ch.shift) _ o.ch.ξ).mp (hsecond (hμ 0))
  have htable : ∀ i, mleVal (P.code.encode w')
      (stepPoints P.points (o.claims P) o.ch.γ o.ch.shift i) =
      evalValues P.points ν₀ (fun j => mlFold o.ch.γ fun i => o.input.words i (o.ch.shift j))
        i := by
    intro i
    by_contra hne
    exact hξ (fun hz => hne (sub_eq_zero.mp (congrFun hz i))) hgap
  have hν₀ : mleVal (P.code.encode w') (foldPoint o.ch.γ (o.claims P)) = ν₀ := by
    obtain ⟨i, hi⟩ := exists_index_zero P.points
    have h := htable i
    unfold stepPoints evalPoints evalValues at h
    rwa [hi, hi] at h
  have hagree : ∀ j, P.code.encode w' (o.ch.shift j) =
      mlFold o.ch.γ (o.input.words (lam := lam)) (o.ch.shift j) := by
    intro j
    obtain ⟨i, hi⟩ := exists_index_shift P.points j
    have h := htable i
    unfold stepPoints evalPoints evalValues at h
    rw [hi, hi, mleVal_cube] at h
    rw [h]
    exact mlFold_symbol _ _ _
  have hdist : hammingDist (P.code.encode w') (mlFold o.ch.γ (o.input.words (lam := lam))) ≤
      P.radius := by
    by_contra hfar
    unfold shiftBad at hshift
    rw [ite_eq_left (not_le.mp hfar)] at hshift
    exact hshift (mem_filter.mpr ⟨mem_univ _, hagree⟩)
  have hS : #(univ.filter fun x => P.code.encode w' x =
      mlFold o.ch.γ (o.input.words (lam := lam)) x)ᶜ ≤ P.radius := by
    rw [card_compl_agree]
    exact hdist
  have hlast : final = (Level.start (o.claims P) o.input.words o.ch.τ o.ch.ω).last P.system
      P.code o.ch.γ w' := by
    have hη' : P.system.bundle (mlFold o.ch.γ fun i => (o.claims P i).τ)
        (mlFold o.ch.γ fun i => (o.claims P i).x) w' = o.η := hη
    rw [hfinal, ← hν₀, ← hη']
    unfold Level.last Level.start gVal
    rw [one_mul]
    rfl
  obtain ⟨v, hv, -⟩ := hfirst _ w' hS (fun x hx => (mem_filter.mp hx).2) hlast
  have hclaims := claims_hold_of_goodAt P hd he (o.claims P) o.input.words hτ hω hS hv
  have hrows : ∀ (i : Fin (l₁ + l₂)), ∀ x ∈ univ.filter fun x => P.code.encode w' x =
      mlFold o.ch.γ (o.input.words (lam := lam)) x,
      P.code.encode (v ((binEquiv lam).symm ⟨i.val, i.isLt.trans_le P.fits⟩)) x =
        o.input.rows i x := by
    intro i x hx
    rw [← o.input.words_symm P.fits i]
    exact hv.1 _ x hx
  have hfreshw : ∀ j : Fin l₁, ∃ w : Fin k → F,
      v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩) =
        liftMsg w ∧ P.system.Sat (o.input.xs j) w ∧
      hammingDist (cubeWord ν (C₀.enc w)) (o.input.fresh j) ≤ P.radius := by
    intro j
    have hrow : ∀ x ∈ univ.filter fun x => P.code.encode w' x =
      mlFold o.ch.γ (o.input.words (lam := lam)) x,
        P.code.encode (v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩)) x =
          liftWord K (o.input.fresh j) x := by
      intro x hx
      rw [hrows (Fin.castAdd l₂ j) x hx]
      unfold StepInput.rows
      rw [Fin.append_left]
    have hle := (hammingDist_le_card_compl hrow).trans hS
    have hclaim := hclaims ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩)
    have hcs : o.claims P ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩) =
        ⟨0, o.μs j, o.τs j, liftWord K (o.input.xs j), 0⟩ := by
      unfold Outcome.claims StepInput.claims
      rw [padCube_symm _ _ P.fits (Fin.castAdd l₂ j), Fin.append_left]
    rw [hcs] at hclaim
    have hnearest : nearest P.code P.radius (liftWord K (o.input.fresh j)) =
        v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩) :=
      nearest_eq hd he ⟨_, hS, fun _ => hrow⟩
    have hrowVal : P.system.rowVal (liftWord K (o.input.xs j))
        (v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩)) = 0 := by
      by_contra hne
      refine hfresh j (hnearest ▸ hne) ?_
      rw [hnearest, ← bundle_eq_mlFold]
      exact hclaim.2
    obtain ⟨w, hw, hwdist⟩ := exists_freshWord_of_hammingDist_lt C₀ hC₀
      (u := P.code.encode (v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩)))
      (hcode ▸ ⟨_, rfl⟩) (f := o.input.fresh j) (lt_of_le_of_lt hle (by omega))
    have hmsg : v ((binEquiv lam).symm ⟨(Fin.castAdd l₂ j).val, (Fin.castAdd l₂ j).isLt.trans_le P.fits⟩) = liftMsg w := by
      apply P.code.injective
      rw [hw, hcode]
      rfl
    refine ⟨w, hmsg, ?_, hwdist ▸ hle⟩
    rw [hmsg] at hrowVal
    exact (P.system.sat_algebraMap_iff (K := K) (o.input.xs j) w).mp fun i => congrFun hrowVal i
  have hext := stepExtract_eq_some C₀ coords (hcode ▸ hec) o (u' := P.code.encode w')
    (lt_of_le_of_lt hS (by omega))
    (vr := fun i => v ((binEquiv lam).symm ⟨i.val, i.isLt.trans_le P.fits⟩))
    (fun i x hx => by rw [← hcode]; exact hrows i x hx)
  refine ⟨_, _, hext, fun j => ?_, fun j => ?_, fun j => ⟨?_, ?_, ?_⟩⟩
  · obtain ⟨w, hmsg, hsat, -⟩ := hfreshw j
    dsimp only
    rw [hmsg, basePart_liftMsg]
    exact hsat
  · obtain ⟨w, hmsg, -, hwdist⟩ := hfreshw j
    rw [hmsg, basePart_liftMsg]
    exact hwdist
  · have hclaim := hclaims ((binEquiv lam).symm ⟨(Fin.natAdd l₁ j).val, (Fin.natAdd l₁ j).isLt.trans_le P.fits⟩)
    have hcs : o.claims P ((binEquiv lam).symm ⟨(Fin.natAdd l₁ j).val, (Fin.natAdd l₁ j).isLt.trans_le P.fits⟩) = o.input.olds j := by
      unfold Outcome.claims StepInput.claims
      rw [padCube_symm _ _ P.fits (Fin.natAdd l₁ j), Fin.append_right]
    rw [hcs] at hclaim
    dsimp only
    rw [← hcode]
    exact ⟨_, rfl, fun _ => hclaim.1, hclaim.2⟩
  · dsimp only
    rw [← hcode]
  · dsimp only
    rw [← hcode]
    refine (hammingDist_le_card_compl fun x hx => ?_).trans hS
    rw [hrows (Fin.natAdd l₁ j) x hx]
    unfold StepInput.rows
    rw [Fin.append_right]

end Leaf

end ProtogaLattice.Protocols.HashAccumulation
