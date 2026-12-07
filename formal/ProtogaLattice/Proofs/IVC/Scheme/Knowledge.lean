import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Proofs.Transcript.Encoding.SpongeOutput
import ProtogaLattice.Spec.IVC.Scheme.Targets
import ProtogaLattice.Proofs.FPrime.V1

/-!
# DR-018's knowledge soundness over the step on the lane cube in one slot

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5, as DR-027's stacked IVC had them.
Lemma 17 (`Proofs.IVC.Scheme.Lemma17`) asks three things of a scheme besides (A1) and `Closed`, and
`LaneIVC`'s scheme has all three once `F'` is sound for its layout.

* `pubOf_pubZC`, `pubZC_zero`: a fresh witness's decoding with its public columns set to `x` holds
  `x` there and `1` in column `0`.
* `laneDecide_mono`: the final check only weakens as its bound grows.
* `circuitSound`: `F'`'s soundness for its layout gives `CircuitSound` at every bound
  (`V1LaneCircuitSound`). The layout reads the private columns alone, where the decoding with the
  public columns set and the plain decoding agree.
* `finalCheck_relaxes`: the final check after `k ≤ L` folds implies the running relation at any
  `γ k ≥ k T (b − 1)` (`V1LaneFinalCheckRelaxes`).
* `stateHash_binds`: two different inputs of the state hash with iterations below `q` and one hash
  give a collision of the sponge on their elements or of the accumulator digest
  (`V1LaneStateHashBinds`).
* `knowledgeSound`: Lemma 17's conclusion from `F'`'s soundness, bounds `γ k ≥ k T (b − 1)` up to
  the cap, (A1) and `Closed`, at any fresh and Module-SIS bounds, with the decider's error `δ = 0`.
* `v1LaneIVC`, `v1LaneLayout`, `v1LaneRelations`, `v1LaneGamma_ge`, `v1Lane_knowledgeSound`: at v1,
  `2^19` and `κ = 17`, DR-027's running bound `v1LaneGamma` and Module-SIS bound `chainMSIS`,
  `F'` with a block, its spans and its layout, the relations at those bounds with `βf = 1`, and
  Lemma 17's conclusion from (A1) and `Closed` alone, for every `ℓz` and every block that fits.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

section PubZC

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The decoding with its public columns set to `x` holds `x` on them. -/
theorem pubOf_pubZC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (h : cs.w + cs.w < 2 ^ ℓz) (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    cs.pubOf (pubZC L cs x w) = x := by
  funext i
  have hi : i.val + 1 < 2 ^ ℓz := by omega
  have hp : cs.isPub ⟨i.val + 1, hi⟩ = true := by
    simp only [FqCCS.isPub, decide_eq_true_eq]
    omega
  have hc : 0 < (⟨i.val + 1, hi⟩ : Fin (2 ^ ℓz)).val ∧
      (⟨i.val + 1, hi⟩ : Fin (2 ^ ℓz)).val ≤ cs.w + cs.w := ⟨by simp, by simp only; omega⟩
  simp only [FqCCS.pubOf, dite_eq_left hi, pubZC, hp, ↓reduceIte, FqCCS.pubAt, dite_eq_left hc]
  exact congrArg x (Fin.ext (by simp))

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The decoding with its public columns set holds `1` in column `0`. -/
theorem pubZC_zero (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) (j : Fin (2 ^ ℓz))
    (hj : j.val = 0) : pubZC L cs x w j = 1 := by
  have hp : cs.isPub j = false := by
    simp only [FqCCS.isPub, decide_eq_false_iff_not, not_and, not_le]
    omega
  have hc : (binEquiv ℓz).symm j = fun _ => false :=
    (binEquiv_eq_zero_iff ℓz _).mp (by rw [Equiv.apply_symm_apply]; exact hj)
  simp only [pubZC, hp, Bool.false_eq_true, ↓reduceIte, LaneLayoutC.decodeLaneC,
    LaneLayoutC.decodeAt, hc]

end PubZC

/-- The final check only weakens as its bound grows. -/
theorem laneDecide_mono [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) {b b' : ℕ} (hb : b ≤ b')
    {a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N} {w : Fin (2 ^ ℓ₁) → RqC q N}
    (h : laneDecide L idx bits cs A b a w = true) : laneDecide L idx bits cs A b' a w = true := by
  simp only [laneDecide, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h ⊢
  exact ⟨h.1, fun j hj => (h.2 j hj).trans hb⟩

namespace LaneIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-! ## The premises of Lemma 17 -/

/-- `F'`'s soundness for its layout gives Construction 2's `CircuitSound` for the relations at any
bounds (`V1LaneCircuitSound`). -/
theorem circuitSound (lay : X.Layout) (γ : ℕ → ℕ) (βf β : ℕ) (h : X.FPrimeSound lay) :
    X.scheme.CircuitSound (X.relations γ βf β lay) := by
  rintro u w ⟨-, -, hsat⟩
  obtain ⟨htr, hout, -, -⟩ := h _ (pubZC_zero X.lay X.dk.cs u.2 w) hsat
  have hread : lay.read (pubZC X.lay X.dk.cs u.2 w) = lay.read (X.lay.decodeLaneC w) :=
    lay.read_priv _ _ fun c hc => by simp only [pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  rw [hread] at htr hout
  refine ⟨htr, funext fun j => ?_⟩
  show u.2 (Fin.natAdd X.dk.cs.w j) = (lay.read (X.lay.decodeLaneC w)).2.x j
  rw [← hout]
  show u.2 (Fin.natAdd X.dk.cs.w j) = X.dk.cs.pubOf (pubZC X.lay X.dk.cs u.2 w) _
  rw [pubOf_pubZC X.lay X.dk.cs X.dk.two_w_lt]

/-- The final check after `k` folds implies the running relation at any bound `γ k ≥ k T (b − 1)`
for `k ≤ L` (`V1LaneFinalCheckRelaxes`). -/
theorem finalCheck_relaxes (γ : ℕ → ℕ) (hγ : ∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) {k : ℕ}
    {U : X.types.Running} {W : X.types.RunningWitness} (h : X.finalCheck k U W) :
    laneDecide X.lay X.idx X.bits X.dk.cs X.key (γ k) U W = true :=
  laneDecide_mono _ _ _ _ _ (hγ k h.1) h.2

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- Two different inputs of the state hash with iterations below `q` and one hash give a collision
of DR-008's sponge on their elements, or of the accumulator digest on two different accumulators
(`V1LaneStateHashBinds`). -/
theorem stateHash_binds (a b : HashInput X.types) (hab : a ≠ b) (ha : a.iteration < q)
    (hb : b.iteration < q) (h : X.stateHash a = X.stateHash b) :
    (X.stateElems a ≠ X.stateElems b ∧
      Duplex.hash X.sponge X.stateTag (X.stateElems a) X.dk.cs.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems b) X.dk.cs.w) ∨
      (a.running ≠ b.running ∧ X.xof.digest a.running = X.xof.digest b.running) := by
  have hH : Duplex.hash X.sponge X.stateTag (X.stateElems a) X.dk.cs.w =
      Duplex.hash X.sponge X.stateTag (X.stateElems b) X.dk.cs.w := by
    refine List.ext_getElem (by rw [length_hash, length_hash]) fun j hj hj' => ?_
    rw [length_hash] at hj
    have hjb := congrFun h ⟨j, hj⟩
    simp only [stateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj',
      List.getElem?_eq_getElem (show j < (Duplex.hash X.sponge X.stateTag (X.stateElems a)
        X.dk.cs.w).length by rw [length_hash]; exact hj), Option.getD_some] at hjb
    exact hjb
  by_cases he : X.stateElems a = X.stateElems b
  · right
    obtain ⟨hkey, hit, hz0, hcur, hel⟩ := X.stateElems_eq ha hb he
    have hdig : X.xof.digest a.running = X.xof.digest b.running := by
      have hround : ∀ U, Duplex.bytesOfElems (Duplex.elemsOfBytes (q := q) (X.xof.digest U)) =
          X.xof.digest U := fun _ => bytesOfElems_elemsOfBytes_bytesOfElems _
      rw [← hround a.running, ← hround b.running, hel]
    refine ⟨fun hr => hab ?_, hdig⟩
    obtain ⟨_, _, _, _, _⟩ := a
    obtain ⟨_, _, _, _, _⟩ := b
    simp_all
  · exact Or.inl ⟨he, hH⟩

/-! ## Lemma 17's conclusion -/

/-- IVC knowledge soundness over the step on the lane cube in Lemma 17's shape, from `F'`'s
soundness for its layout, bounds `γ k ≥ k T (b − 1)` for `k ≤ L`, (A1) and `Closed`. -/
theorem knowledgeSound (lay : X.Layout) (hF : X.FPrimeSound lay) (γ : ℕ → ℕ)
    (hγ : ∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) (βf β : ℕ)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted : Stage X.types X.types.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 X.scheme (X.relations γ βf β lay) Admitted Efficient ε)
    (hcl : Closed X.scheme (X.relations γ βf β lay) Admitted StageAdmitted Efficient)
    (A : Adversary X.types X.types.RunningWitness) (n : ℕ)
    (hs : StageAdmitted (A.stage X.scheme fun _ _ W => W)) (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations γ βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures X.scheme (X.relations γ βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  obtain ⟨ch, hch, hf⟩ := Scheme.knowledgeSound _ _ hA (X.circuitSound lay γ βf β hF) hcl A n
    (deciderSound_clear _ _ (fun _ _ _ h => X.finalCheck_relaxes γ hγ h) A) hs hn
  exact ⟨ch, hch, by simpa using hf⟩

end LaneIVC

/-! ## At v1 -/

section V1

open Circuit

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- v1's running bound after `k` folds: `foldOut + (64 − k) · 128`, `2 · foldOut = 16384` before
any fold (`V1LaneFoldChain`'s `γ`). The final check after `k ≤ 64` folds is at `k · 128`, at most
`64 · 128 = foldOut`, and each fold extracted backwards adds `T (b − 1) = 128`. -/
def v1LaneGamma (k : ℕ) : ℕ :=
  Params.v1.foldOut + (64 - k) * 128

/-- DR-018's IVC over the step on the lane cube in one slot at v1, `2^19` and `κ = 17`, with `F'`'s
decider key seeded by `seed`, the block `B` assembled after `F'` and its own columns on `spans`. -/
def v1LaneIVC (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk

/-- `F'`'s layout at v1, with the block `B` on `spans`. -/
def v1LaneLayout (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    (v1LaneIVC h8 seed B spans).Layout :=
  laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk

/-- The relations at v1's extraction bounds: accumulators after `k` folds at `v1LaneGamma k`,
fresh witnesses at `b − 1 = 1`, Module-SIS solutions at `chainMSIS = 16777216`, and `F'`'s fresh
witness read through its layout. -/
def v1LaneRelations (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    Relations (v1LaneIVC h8 seed B spans).types :=
  (v1LaneIVC h8 seed B spans).relations v1LaneGamma 1 Params.v1.chainMSIS
    (v1LaneLayout h8 seed B spans)

/-- At v1 the final check after `k ≤ 64` folds is at `k · 128`, at most `64 · 128 = foldOut`,
within `v1LaneGamma k`. -/
theorem v1LaneGamma_ge (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    ∀ k ≤ (v1LaneIVC h8 seed B spans).L,
      k * (v1LaneIVC h8 seed B spans).T * ((v1LaneIVC h8 seed B spans).b - 1) ≤ v1LaneGamma k :=
  fun k hk => by
  change k ≤ 64 at hk
  change k * 128 * (2 - 1) ≤ Params.v1.foldOut + (64 - k) * 128
  rw [Params.v1_bounds.2.2.2.1]
  omega

/-- IVC knowledge soundness at v1, `2^19` and `κ = 17` in Lemma 17's shape, for every `ℓz`, every
block that fits and its spans, from (A1) and `Closed` alone. -/
theorem v1Lane_knowledgeSound (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed B spans).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed B spans).types (v1LaneIVC h8 seed B spans).types.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed B spans).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
      Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
      StageAdmitted Efficient)
    (A : Adversary (v1LaneIVC h8 seed B spans).types (v1LaneIVC h8 seed B spans).types.RunningWitness)
    (n : ℕ) (hs : StageAdmitted (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W))
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
        (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
          (v1LaneIVC h8 seed B spans).finalCheck).card : ℝ) ≤ n * ε * Fintype.card ch.last.Tape :=
  (v1LaneIVC h8 seed B spans).knowledgeSound (v1LaneLayout h8 seed B spans)
    (laneFprime_v1_sound h8 seed B spans hB) v1LaneGamma (v1LaneGamma_ge h8 seed B spans) 1
    Params.v1.chainMSIS hA hcl A n hs hn

end V1

end ProtogaLattice.Exec.IVC
