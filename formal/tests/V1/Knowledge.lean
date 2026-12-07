import ProtogaLattice.Proofs.Folding.Boot.HomogExtract
import ProtogaLattice.Proofs.Transcript.Duplex.Capacity
import tests.Meta.AxiomAudit
import tests.Paper.Extraction
import tests.Meta.NonVacuity
import tests.V1.SlackFold
import tests.V1.LaneStep

/-!
# Knowledge soundness: special soundness on trees, and v1's knowledge errors

[AFK22] (Attema, Fehr, Klooß, "Fiat–Shamir transformation of multi-round interactive proofs",
TCC 2022; extended version in J. Cryptology 36(4), article 36, 2023) turns special soundness on
trees of transcripts (its Definitions 6 and 7) into knowledge soundness with the knowledge error
`Er(k; N)`, by an extractor that makes an expected number of at most `K = ∏_i k_i` prover calls
(ACK21 Lemma 5), and its Theorem 3 gives `(Q + 1) Er` after Fiat–Shamir against `Q`-query provers.
DR-012 counts v1's 120-bit target against `Er`. Lean proves the premise, special soundness on trees
with the arities counted, and the numbers; the theorem is cited, not stated. At v1 its extractor
makes between `2^{117}` and `2^{118}` prover calls, so it gives no concrete security (ERR-PGL-015);
the binding route (`tests/V1/Binding.lean`) gives the concrete claim. In a tree every node at depth `i` has
`k_i` children with pairwise distinct challenges, and different nodes may use different challenges.
The grid targets of `tests/Paper/Extraction.lean` and `tests/V1/SlackFold.lean` are the trees whose
nodes all use one set.

* `SeedTree`, `HFoldTreeSound`: D.4's `(α, δ)` step and DR-001's algebraic core on a tree. The
  arities are `n` for `δ` (row `i`'s weight has degree `i` in `δ`, so `n` rows suffice, not
  `2^t`), `t + 1` for `α`, and `d + 1` for `c`.
* `HFoldTreeExtraction`: DR-001's fold at `k = 1` is `(n, t + 1, d + 1)`-special sound, with
  `HFoldExtraction`'s outputs and bounds at `k = 1`: the relaxed witnesses, or a collision vector
  computed from the tree that solves MSIS. `HFoldExtractionFromTree` rederives the grid target
  from the tree theorem.
* `HBootExtraction`: PGL-Boot on DR-001's homogenized accumulator, with `BootExtraction`'s outputs
  and bounds. With `k' = 2` the grid `S^1` is AFK22's one-level tree, so PGL-Boot is
  `(d + 1)`-special sound.
* `NCTreeSound`: Π_NC, with its first message split into the rounds `γ, α_1, …, α_ℓ`, is
  `(k, 2, …, 2, 2b + 1, …, 2b + 1)`-special sound for one witness.
* `TreeAboveError`: if the accepted fraction of the challenge triples exceeds
  `Er(k; N) = 1 − ∏_i (1 − (k_i − 1)/N)`, a tree with arities `k` exists. This is the counting part
  of ACK21 Lemma 5 for a deterministic prover.
* `V1FiatShamirErrors`: AFK22’s query-dependent error for the v1 lane step and deferred boot.
* `OracleEscapeBound`, `OracleEscapeNonVacuous`: DR-013's first brick toward a Fiat–Shamir
  proof, the random oracle's escape bound, and a toy on which it is close to tight.
* `PermEscapeBound`, `PermEscapeNonVacuous`: the same bound for a uniform permutation queried both
  ways, the tool for the bad events of DR-013's permutation step, and a toy on `Fin 3`.
* `CapCollisionBound`, `CapCollisionNonVacuous`, `V1CapCollision`: Lemma 5.8's analog for sponge
  states `R × C`: a fresh answer with a known capacity has a share at most
  `(Q² + #roots · Q)/(|C| − 1)`; and a toy on `Fin 2 × Fin 2`.
* `HFoldTreeNonVacuous`, `HBootTreeNonVacuous`, `NCTreeNonVacuous`: the hypotheses of the tree
  targets hold on the toy instances of `tests/Meta/NonVacuity.lean`.

The conventions are those of `tests/Paper/Claims.lean`: Mathlib notions, apart from `NormModel`,
`ChallengeSet`, `RoK.knowledgeError` and `RoK.treeSize`.
-/

namespace ProtogaLattice.Tests.Knowledge

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Tests.Notation ProtogaLattice.Tests.SlackFold
open ProtogaLattice.Tests.Counterexamples (toyNorm toyC)
open scoped Matrix

universe u

/-! ## DR-001's fold on a tree -/

/-- D.4's `(α, δ)` step on a tree of challenges (DR-001 item 6). Over any commutative ring, let
`C` be a set whose distinct elements differ by non-zero-divisors, and let `n ≤ 2^t`. Take at
least `n` values `δ ∈ Sδ ⊆ C` and, under each `δ`, at least `t + 1` values `α ∈ Sα δ ⊆ C`. If
`∑_i pow_i(β + α δ⃗) v_i = 0` at every `δ ∈ Sδ` and `α ∈ Sα δ`, every `v_i` is zero.
`SeedCoefficients` asks for a grid with `2^t − 1 < |S|`. Here `n` values of `δ` suffice, because
row `i`'s weight `pow_i(β + α δ⃗)` has degree `i` in `δ`. -/
def SeedTree : Prop :=
  ∀ (R : Type u) [CommRing R] (C : Finset R) (n t : ℕ),
    (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) → n ≤ 2 ^ t →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    ∀ (Sδ : Finset R) (Sα : R → Finset R) (β : Fin t → R) (v : Fin n → R),
      Sδ ⊆ C → n ≤ Sδ.card → (∀ δ ∈ Sδ, Sα δ ⊆ C ∧ t + 1 ≤ (Sα δ).card) →
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ,
        ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) →
      ∀ i, v i = 0

theorem seedTree : SeedTree.{u} := fun _ _ _ _ _ hC hn _ _ β _ hSδ hδ hSα h =>
  eq_zero_of_pow_seed_tree hC hn hSδ hδ hSα β h

/-- DR-001 soundness on a tree, deterministic algebraic core (item 6 with D.4's `(α, δ)` step).
Over any commutative ring, let `C` be a set whose distinct elements differ by non-zero-divisors,
`1 ≤ d`, `n ≤ 2^t` and `deg f_i ≤ d`. Take a tree of challenges in `C`: a nonempty set `Sδ` of at
least `n` values of `δ`; under each `δ` a set `Sα δ` of at least `t + 1` values of `α`; and at
each node `(δ, α)` a set `Sc δ α` of at least `d + 1` values. Take an accumulator instance
`(t_0, x_0, u, β, e)`, fresh instances `(t_j, x_j)`, prover messages `F(δ)` and `G(δ, α)`, and
openings `w̄_0, …, w̄_k` with `A w̄_j = t_j`. Suppose `G(δ, α)` passes the three checks at every
node, and the output equation holds for `w̄_0 + ∑_j c_j w̄_j` at every leaf `(δ, α, c)` with
`c ∈ (Sc δ α)^k`. Then every fresh opening satisfies every row and the accumulator opening
satisfies its homogenized equation. With `Sα δ = S` and `Sc δ α = S` this is `HFoldSound`, whose
`2^t − 1 < |S|` is replaced by `n ≤ |Sδ|`. -/
def HFoldTreeSound : Prop :=
  ∀ (R : Type u) [CommRing R] (C : Finset R) (κ m mRP n t k d : ℕ)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ a ∈ C, ∀ a' ∈ C, a ≠ a' → a - a' ∈ nonZeroDivisors R) → 1 ≤ d → n ≤ 2 ^ t →
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (Sδ : Finset R) (Sα : R → Finset R) (Sc : R → R → Finset R),
      Sδ ⊆ C → n ≤ Sδ.card → Sδ.Nonempty → (∀ δ ∈ Sδ, Sα δ ⊆ C ∧ t + 1 ≤ (Sα δ).card) →
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ C ∧ d + 1 ≤ (Sc δ α).card) →
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (F : R → Fin t → R) (G : R → R → MvPolynomial (Fin k) R)
      (wbar : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ wbar j = cms j) →
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧
        ∀ j, (G δ α).coeff (Finsupp.single j d) = 0) →
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c : Fin k → R, (∀ j, c j ∈ Sc δ α) →
        let w : Fin m → R := wbar 0 + ∑ j, c j • wbar j.succ
        let x : Fin mRP → R := xs 0 + ∑ j, c j • xs j.succ
        ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
            eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
          e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval c (G δ α)) →
      (A *ᵥ wbar 0 = cms 0 ∧
        ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) (wbar 0))) (fh i) = e) ∧
      ∀ j : Fin k, A *ᵥ wbar j.succ = cms j.succ ∧
        ∀ i, eval (Sum.elim (xs j.succ) (wbar j.succ)) (f i) = 0

theorem hfoldTreeSound : HFoldTreeSound.{u} := by
  intro R _ C κ m mRP n t k d A f hC hd hn hdeg pw fh Sδ Sα Sc hSδ hδ hδ0 hSα hSc cms xs u β e F G
    wbar hopen hchk hout
  exact hfold_sound_tree (inp := ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun j => ⟨cms j.succ, xs j.succ⟩⟩)
    (P := ⟨F, G, fun _ _ _ => ⟨0, 1⟩⟩) hC hd hn hSδ hδ hδ0 hSα hSc hdeg hchk
    ⟨hopen 0, fun j => hopen j.succ⟩ hout

/-- DR-001's verifier at `k = 1` accepts the prover at the leaf `(δ, α, c)` with output bound `γ`:
`G(δ, α) ∈ R[c]` passes the three checks (`deg G ≤ d`, no constant term, no `c^d` term), and the
output witness `w(δ, α, c)` opens `t* = t_0 + c t_1`, has norm at most `γ`, and satisfies
`∑_i pow_i(β*) f_i^h(u + c, x_0 + c x_1, w) = e + ∑_{i=1}^t F_i(δ) α^i + G(δ, α)(c)` with
`β*_ℓ = β_ℓ + α δ^{2^ℓ}`. -/
def HFoldAccepts1 {R : Type u} [CommRing R] (N : NormModel R) {κ m mRP n t : ℕ} (d γ : ℕ)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (cms : Fin 2 → Fin κ → R) (xs : Fin 2 → Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
    (F : R → Fin t → R) (G : R → R → MvPolynomial (Fin 1) R) (w : R → R → R → Fin m → R)
    (δ α c : R) : Prop :=
  let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
  let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
    ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
  (G δ α).totalDegree ≤ d ∧ (G δ α).coeff 0 = 0 ∧ (G δ α).coeff (Finsupp.single 0 d) = 0 ∧
    A *ᵥ w δ α c = cms 0 + c • cms 1 ∧ (∀ i, N.norm (w δ α c i) ≤ γ) ∧
    ∑ i : Fin n, pw (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
        eval (Option.elim' (u + c) (Sum.elim (xs 0 + c • xs 1) (w δ α c))) (fh i) =
      e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval (fun _ => c) (G δ α)

/-- DR-001's fold at `k = 1` is `(n, t + 1, d + 1)`-special sound over the norm model `N` and the
challenge set `C` (AFK22 Definition 7), with the binding break as an alternative output.

Setting: a key `A`, constraints `f_i` of total degree at most `d`, and a tree of challenges in
`C`: at least `n` values `δ ∈ Sδ`; under each, at least `t + 1` values `α ∈ Sα δ`; and at each
node `(δ, α)` at least `d + 1` values `c ∈ Sc δ α`. The verifier accepts at every leaf
(`HFoldAccepts1`).

The extractor takes any node `(δ_0, α_0)` and two of its leaves `c ≠ c'`:
`z = c − c'`, `w̄_1 = z⁻¹ (w(δ_0, α_0, c) − w(δ_0, α_0, c'))` and `w̄_0 = w(δ_0, α_0, c) − c w̄_1`.
The collision at a leaf `(δ, α, c'')` is `v = z (w(δ, α, c'') − w̄_0 − c'' w̄_1)`.

Claim. `z` is a unit. At every leaf, `v` is `0` or a nonzero kernel vector of `A` of norm at most
`8Tγ`. If every `v` is `0`, the fresh input has the relaxed witness `(w̄_1, z)` in
`Ξ^fold_{2γ, 2T}`, satisfying every row, and the accumulator has `(w̄_0, z)` in the homogenized
relation with bound `4Tγ` and `ϱ = 2T`. These are `HFoldExtraction`'s values at `k = 1`:
`2(k + 1)(2T)^k γ = 8Tγ`, `(k + 1)(2T)^k γ = 4Tγ` and `(2T)^k = 2T`. -/
def HFoldTreeSS (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (n t d : ℕ) :
    Prop :=
  ∀ (κ m mRP γ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (Sδ : Finset R) (Sα : R → Finset R) (Sc : R → R → Finset R),
      Sδ ⊆ Ch.C → n ≤ Sδ.card → (∀ δ ∈ Sδ, Sα δ ⊆ Ch.C ∧ t + 1 ≤ (Sα δ).card) →
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ Ch.C ∧ d + 1 ≤ (Sc δ α).card) →
    ∀ (cms : Fin 2 → Fin κ → R) (xs : Fin 2 → Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (F : R → Fin t → R) (G : R → R → MvPolynomial (Fin 1) R) (w : R → R → R → Fin m → R),
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c ∈ Sc δ α, HFoldAccepts1 N d γ A f cms xs u β e F G w δ α c) →
      ∀ δ₀ ∈ Sδ, ∀ α₀ ∈ Sα δ₀, ∀ c ∈ Sc δ₀ α₀, ∀ c' ∈ Sc δ₀ α₀, c ≠ c' →
        let z : R := c - c'
        let wbar1 : Fin m → R := Ring.inverse z • (w δ₀ α₀ c - w δ₀ α₀ c')
        let wbar0 : Fin m → R := w δ₀ α₀ c - c • wbar1
        let v : R → R → R → Fin m → R := fun δ α c'' => z • (w δ α c'' - (wbar0 + c'' • wbar1))
        IsUnit z ∧
          (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' ∈ Sc δ α,
            v δ α c'' = 0 ∨ (v δ α c'' ≠ 0 ∧ A *ᵥ v δ α c'' = 0 ∧
              ∀ i, N.norm (v δ α c'' i) ≤ 8 * Ch.T * γ)) ∧
          ((∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' ∈ Sc δ α, v δ α c'' = 0) →
            (N.opNorm z ≤ 2 * Ch.T ∧ A *ᵥ wbar1 = cms 1 ∧
              (∀ i, N.norm ((z • wbar1) i) ≤ 2 * γ) ∧
              ∀ i, eval (Sum.elim (xs 1) wbar1) (f i) = 0) ∧
            A *ᵥ wbar0 = cms 0 ∧ (∀ i, N.norm ((z • wbar0) i) ≤ 4 * Ch.T * γ) ∧
            ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) wbar0)) (fh i) = e)

/-- DR-001's fold at `k = 1` is `(n, t + 1, d + 1)`-special sound (`HFoldTreeSS`) over every
commutative ring, norm model and strong sampling set, for `1 ≤ d` and `n ≤ 2^t`. -/
def HFoldTreeExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (n t d : ℕ),
    1 ≤ d → n ≤ 2 ^ t → HFoldTreeSS R N Ch n t d

theorem hfoldTreeSS {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) {n t d : ℕ}
    (hd : 1 ≤ d) (hn : n ≤ 2 ^ t) : HFoldTreeSS R N Ch n t d := by
  intro κ m mRP γ A f hdeg pw fh Sδ Sα Sc hSδ hδ hSα hSc cms xs u β e F G w hacc δ₀ hδ₀ α₀ hα₀ c
    hc c' hc' hne z wbar1 wbar0 v
  let inp : HFoldInput R κ mRP t 1 := ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun _ => ⟨cms 1, xs 1⟩⟩
  let P : HFoldProver R m t 1 := ⟨F, G, fun δ α c => ⟨w δ α (c 0), 1⟩⟩
  have hone : ∀ cc : Fin 1 → R, cc = fun _ => cc 0 := fun cc => funext fun j => by
    rw [Subsingleton.elim j 0]
  have hacc' : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ cc : Fin 1 → R, (∀ j, cc j ∈ Sc δ α) →
      HFoldAccepts N A f d γ inp P δ α cc := fun δ hδ' α hα cc hcc => by
    obtain ⟨hG1, hG2, hG3, hA, hnorm, he⟩ := hacc δ hδ' α hα (cc 0) (hcc 0)
    refine ⟨⟨hG1, hG2, fun j => by rw [Subsingleton.elim j 0]; exact hG3⟩, rfl,
      N.opNorm_one_le, ?_, by rw [one_smul]; exact N.vecNorm_le_iff.mpr hnorm, ?_⟩
    · show A *ᵥ w δ α (cc 0) = cms 0 + ∑ j : Fin 1, cc j • cms 1
      rw [Fin.sum_univ_one]
      exact hA
    · show ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
          eval (Option.elim' (u + ∑ j : Fin 1, cc j)
            (Sum.elim (xs 0 + ∑ j : Fin 1, cc j • xs 1) (w δ α (cc 0)))) (homogenize d (f i)) =
        e + ∑ i : Fin t, F δ i * α ^ ((i : ℕ) + 1) + eval cc (G δ α)
      rw [Fin.sum_univ_one, Fin.sum_univ_one, hone cc]
      exact he
  have hcS : ∀ j, (fun _ : Fin 1 => c) j ∈ Sc δ₀ α₀ := fun _ => hc
  have hcS' : ∀ j, (fun _ : Fin 1 => c') j ∈ Sc δ₀ α₀ := fun _ => hc'
  obtain ⟨-, hs, hcoll, hvalid⟩ := hfold_extract_tree Ch hd hn hSδ hδ hSα hSc hdeg hacc' hδ₀ hα₀
    hcS hcS' fun _ => hne
  have hupd : Function.update (fun _ : Fin 1 => c) 0 c' = fun _ => c' :=
    funext fun j => by rw [Subsingleton.elim j 0, Function.update_self]
  have h1 : hfoldExtract P δ₀ α₀ (fun _ => c) (fun _ => c') 1 = wbar1 := by
    show rewindOpening (fun cc => w δ₀ α₀ (cc 0)) (fun _ => c) (fun _ => c') 0 = wbar1
    rw [rewindOpening, hupd]
  have h0 : hfoldExtract P δ₀ α₀ (fun _ => c) (fun _ => c') 0 = wbar0 := by
    show w δ₀ α₀ c - ∑ j : Fin 1, c • rewindOpening (fun cc => w δ₀ α₀ (cc 0)) (fun _ => c)
      (fun _ => c') j = wbar0
    rw [Fin.sum_univ_one, rewindOpening, hupd]
  have hz : rewindSlack (fun _ : Fin 1 => c) (fun _ => c') = z := by
    rw [rewindSlack, Fin.prod_univ_one]
  have hv : ∀ δ α c'', hfoldCollision P δ₀ α₀ (fun _ => c) (fun _ => c') δ α (fun _ => c'') =
      v δ α c'' := fun δ α c'' => by
    show rewindSlack (fun _ : Fin 1 => c) (fun _ => c') • (w δ α c'' -
      (hfoldExtract P δ₀ α₀ (fun _ => c) (fun _ => c') 0 +
        ∑ j : Fin 1, c'' • hfoldExtract P δ₀ α₀ (fun _ => c) (fun _ => c') j.succ)) = _
    rw [Fin.sum_univ_one, Fin.succ_zero_eq_one, h0, h1, hz]
  have hB : 2 * (1 + 1) * (2 * Ch.T) ^ 1 * γ = 8 * Ch.T * γ := by ring
  have hB' : (1 + 1) * (2 * Ch.T) ^ 1 * γ = 4 * Ch.T * γ := by ring
  refine ⟨by rw [← hz]; exact hs, fun δ hδ' α hα c'' hc'' => ?_, fun hzero => ?_⟩
  · rcases hcoll δ hδ' α hα (fun _ => c'') (fun _ => hc'') with h | ⟨h1', h2', h3'⟩
    · exact Or.inl (by rw [← hv]; exact h)
    · rw [hv] at h1' h2' h3'
      rw [hB] at h3'
      exact Or.inr ⟨h1', h2', N.vecNorm_le_iff.mp h3'⟩
  · obtain ⟨hfr, hacc0⟩ := hvalid fun δ hδ' α hα cc hcc => by
      rw [hone cc, hv]
      exact hzero δ hδ' α hα (cc 0) (hcc 0)
    obtain ⟨hopj, hAj, hnj, hfj⟩ := hfr 0
    obtain ⟨-, hA0, hn0, he0⟩ := hacc0
    have e1 : hfoldExtract P δ₀ α₀ (fun _ => c) (fun _ => c') (0 : Fin 1).succ = wbar1 := h1
    rw [e1] at hAj hnj hfj
    rw [h0] at hA0 hn0 he0
    rw [hz, hB'] at hn0
    exact ⟨⟨hopj, hAj, N.vecNorm_le_iff.mp hnj, hfj⟩, hA0, N.vecNorm_le_iff.mp hn0, he0⟩

theorem hfoldTreeExtraction : HFoldTreeExtraction.{u} := fun R _ N Ch _ _ _ hd hn =>
  hfoldTreeSS (R := R) N Ch hd hn


/-- The grid is the tree whose nodes all use one set: `HFoldExtraction` of
`tests/Paper/Extraction.lean` follows from the tree theorem `hfold_extract_tree`, through
`hfold_extract_grid`, which sets `Sδ = S`, `Sα δ = S` and `Sc δ α = S`. -/
def HFoldExtractionFromTree : Prop :=
  Extraction.HFoldExtraction.{u}

theorem hfoldExtractionFromTree : HFoldExtractionFromTree.{u} := by
  intro R _ N Ch S κ m mRP n t k d γ A f hSC hd hcard hcardt hn hdeg pw fh cms xs u β e F G w hacc
    δ₀ hδ₀ α₀ hα₀ c c' hc hc' hne z wbar wbar0 s v
  let inp : HFoldInput R κ mRP t k := ⟨⟨⟨cms 0, xs 0, β, e⟩, u⟩, fun j => ⟨cms j.succ, xs j.succ⟩⟩
  let P : HFoldProver R m t k := ⟨F, G, fun δ α c => ⟨w δ α c, 1⟩⟩
  have hacc' : ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HFoldAccepts N A f d γ inp P δ α c := fun δ hδ α hα c hc => by
    obtain ⟨hG1, hG2, hG3, hA, hnorm, he⟩ := hacc δ hδ α hα c hc
    exact ⟨⟨hG1, hG2, hG3⟩, rfl, N.opNorm_one_le, hA,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hnorm, he⟩
  obtain ⟨hz, hs, hcoll, hvalid⟩ :=
    hfold_extract_grid Ch hSC hd hcard hcardt hn hdeg hacc' hδ₀ hα₀ hc hc' hne
  refine ⟨hz, hs, fun δ hδ α hα c'' hc'' => ?_, fun hzero => ?_⟩
  · rcases hcoll δ hδ α hα c'' hc'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨hfr, hop, hA0, hn0, he0⟩ := hvalid hzero
    refine ⟨fun j => ?_, hop, hA0, N.vecNorm_le_iff.mp hn0, he0⟩
    obtain ⟨hopj, hAj, hnj, hfj⟩ := hfr j
    exact ⟨hopj, hAj, N.vecNorm_le_iff.mp hnj, hfj⟩

/-! ## PGL-Boot on the homogenized accumulator -/

/-- PGL-Boot knowledge soundness without probability on DR-001's homogenized accumulator (item 8;
Theorem 3; D.5 "Soundness"), over the norm model `N` and the challenge set `C`, with `k' = k + 1`
digits. With `k = 1` the grid `S^1` is AFK22's one-level tree, so this is
`(d + 1)`-special soundness.

Setting: `S ⊆ C` with at least `d + 1` elements, a key `A`, constraints `f_i` (no degree bound),
a base `b`, an accumulator instance `(t, x, u, β, e)` and public digits `∑_j b^j x_j = x`. The
message `(t_j, e_j)_j, (K_rs)_{r ≤ s}` passes the three checks, and at every `y ∈ S^k`, with
`c_j = L_j(1, y)`, the output witness `w*(y)` opens `∑_j c_j t_j`, has norm at most `γ`, and
satisfies `∑_i pow_i(β) f_i^h(u, ∑_j c_j x_j, w*(y)) = Q K (1, y) + ∑_j c_j e_j` with the input's
`u`.

The extractor and its outputs are `BootExtraction`'s: rewind at `y, y' ∈ S^k` with `y_i ≠ y'_i`,
`z_i = y_i − y'_i`, `Δ_i = z_i⁻¹ (w*(y) − w*(y[i ↦ y'_i]))`, the digit openings
`w̄_{j+1} = ∑_{i ≥ j} Δ_i` and `w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`, the slack `s = ∏_i z_i`,
the input witness `w̄ = ∑_j b^j w̄_j`, and the collision `v = s (w*(y'') − ∑_j L_j(1, y'') w̄_j)` at
`y''`. Claim: `s` is a unit and `A w̄_j = t_j`. At every `y'' ∈ S^k`, `v` is `0` or a nonzero
kernel vector of `A` of norm at most `2k'(2T)^{k'−1} γ`. If every `v` is `0`, `(w̄, s)` is in the
homogenized relation with `‖s‖_op ≤ (2T)^k`,
`‖s w̄‖ ≤ (2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)`, and
`∑_i pow_i(β) f_i^h(u, x, w̄) = e`. -/
def HBootSS (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (k d : ℕ) : Prop :=
  ∀ (S : Finset R) (κ m mRP n t γ b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    S ⊆ Ch.C → d + 1 ≤ S.card →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    let L : ℕ → MvPolynomial (Fin (k + 1)) R :=
      fun j => if j = 0 then Yv R (k + 1) 0 else Yv R (k + 1) j - Yv R (k + 1) (j - 1)
    let D : Fin (k + 1) → R := fun j => ∑ i ∈ range (j + 1), (b : R) ^ i
    let Q : (Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) → (Fin (k + 1) → R) → R :=
      fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
    ∀ (cm : Fin κ → R) (x : Fin mRP → R) (u : R) (β : Fin t → R) (e : R)
      (xs : Fin (k + 1) → Fin mRP → R) (cms : Fin (k + 1) → Fin κ → R) (es : Fin (k + 1) → R)
      (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R)
      (w : (Fin k → R) → Fin m → R),
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = x →
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • cms j = cm →
      ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) * es j = e - Q K D →
      (∀ y : Fin k → R, (∀ j, y j ∈ S) →
        A *ᵥ w y = ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm (w y i) ≤ γ) ∧
          ∑ i : Fin n, pw β i * eval (Option.elim' u
              (Sum.elim (∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • xs j) (w y))) (fh i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) * es j) →
      ∀ y y' : Fin k → R, (∀ j, y j ∈ S) → (∀ j, y' j ∈ S) → (∀ j, y j ≠ y' j) →
        let z : Fin k → R := fun i => y i - y' i
        let Δ : Fin k → Fin m → R := fun i =>
          Ring.inverse (z i) • (w y - w (Function.update y i (y' i)))
        let wbar : Fin (k + 1) → Fin m → R :=
          Fin.cons (w y - ∑ j : Fin k, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s : R := ∏ i, z i
        let wext : Fin m → R := ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wbar j
        let v : (Fin k → R) → Fin m → R := fun y'' =>
          s • (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j)
        IsUnit s ∧ (∀ j, A *ᵥ wbar j = cms j) ∧
          (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
            v y'' = 0 ∨ (v y'' ≠ 0 ∧ A *ᵥ v y'' = 0 ∧
              ∀ i, N.norm (v y'' i) ≤ 2 * (k + 1) * (2 * Ch.T) ^ k * γ)) ∧
          ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → v y'' = 0) →
            N.opNorm s ≤ (2 * Ch.T) ^ k ∧ A *ᵥ wext = cm ∧
            (∀ i, N.norm ((s • wext) i) ≤ (2 * Ch.T) ^ k * γ +
              (k * Ch.T + ∑ l : Fin k, ∑ j ∈ range (l + 2), b ^ j) * (2 * Ch.T) ^ (k - 1) *
                (2 * γ)) ∧
            ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim x wext)) (fh i) = e)

/-- PGL-Boot on the homogenized accumulator is `HBootSS` over every commutative ring, norm model
and strong sampling set, for `d ≥ 2`; with `k' = 2` it is `(d + 1)`-special sound. -/
def HBootExtraction : Prop :=
  ∀ (R : Type u) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) (k d : ℕ), 2 ≤ d →
    HBootSS R N Ch k d

theorem hbootSS {R : Type u} [CommRing R] (N : NormModel R) (Ch : ChallengeSet N) {k d : ℕ}
    (hd : 2 ≤ d) : HBootSS R N Ch k d := by
  intro S κ m mRP n t γ b A f hSC hcard pw fh L D Q cm x u β e xs cms es K w hxs hK hcm hDc hacc
    y y' hy hy' hne z Δ wbar s wext v
  have hL : ∀ j : Fin (k + 1), L j = lagrange R (k + 1) j.castSucc := fun j => by
    rw [lagrange_eq, Fin.val_castSucc]
  have hQ : ∀ K y, Q K y = eval y (quotPart K) := fun K y => (eval_quotPart y K).symm
  have hcj : ∀ (y : Fin k → R) (j : Fin (k + 1)),
      eval (Fin.cons 1 y) (L j) = eval (fig2Point y) (lagrange R (k + 1) j.castSucc) :=
    fun y j => by rw [hL]; rfl
  have hcomb : ∀ (y : Fin k → R) (M : ℕ) (u : Fin (k + 1) → Fin M → R),
      ∑ j : Fin (k + 1), eval (Fin.cons 1 y) (L j) • u j = fig2Comb (fig2Point y) u :=
    fun y M u => by
      rw [fig2Comb_eq_sum]
      exact sum_congr rfl fun j _ => by rw [hcj]
  let inp : HAccInst R κ mRP t := ⟨⟨cm, x, β, e⟩, u⟩
  let msg : BootMsg R κ k := ⟨cms, es, K⟩
  have hacc' : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      bootChecks d (b : R) inp.toAccInst msg ∧
        HAccRel N A f d γ 1 (hbootVerifier inp xs msg y) ⟨w y, 1⟩ := fun y hy => by
    obtain ⟨hA, hn, he⟩ := hacc y hy
    refine ⟨⟨hK, hcm, by rw [← hQ]; exact hDc⟩, N.opNorm_one_le, ?_,
      by rw [one_smul]; exact N.vecNorm_le_iff.mpr hn, ?_⟩
    · show A *ᵥ w y = fig2Comb (fig2Point y) cms
      rw [← hcomb]
      exact hA
    · show ∑ i : Fin n, pow β i *
          eval (Option.elim' u (Sum.elim (fig2Comb (fig2Point y) xs) (w y))) (homogenize d (f i)) =
        eval (fig2Point y) (quotPart K) +
          ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * es j
      rw [← hcomb, ← hQ]
      simp only [hcj] at he ⊢
      exact he
  obtain ⟨hs, hopen, hcoll, hvalid⟩ := hboot_extract Ch hSC hd (by omega) hxs hacc' hy hy' hne
  have hwbar : wbar = bootExtract w y y' :=
    cons_sum_filter_eq_bootExtract w y y' _ fun j => hcj y j.succ
  have hv : ∀ y'', v y'' = bootCollision w y y' y'' := fun y'' => by
    show s • (w y'' - ∑ j : Fin (k + 1), eval (Fin.cons 1 y'') (L j) • wbar j) = _
    rw [hcomb, hwbar]
    rfl
  refine ⟨hs, fun j => by rw [hwbar]; exact hopen j, fun y'' hy'' => ?_, fun hzero => ?_⟩
  · rw [hv]
    rcases hcoll y'' hy'' with h | ⟨h1, h2, h3⟩
    · exact Or.inl h
    · exact Or.inr ⟨h1, h2, N.vecNorm_le_iff.mp h3⟩
  · obtain ⟨hop, hA, hn, he⟩ := hvalid fun y'' hy'' => (hv y'').symm.trans (hzero y'' hy'')
    have hwext : wext = ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j := by
      show ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • wbar j = _
      rw [hwbar]
    rw [hwext]
    exact ⟨hop, hA, N.vecNorm_le_iff.mp hn, he⟩

theorem hbootExtraction : HBootExtraction.{u} := fun R _ N Ch _ _ hd => hbootSS (R := R) N Ch hd

/-! ## Π_NC on a tree -/

/-- Π_NC on a tree of transcripts (Appendix C.2; DR-003), over fields `K ⊆ E` with `1 ≤ b`. The
first message is split into the rounds `γ`, `α_1`, …, `α_ℓ`, with empty prover messages between
them. The tree has at least `k` values `γ ∈ Sγ`; below each `γ` a tree `Tα γ` of `α`'s with at
least `2` children at every node; and below each `α` a sumcheck tree `Tr γ α` with at least
`2b + 1` children at every node. The paths are written with `Fin.take`: `α_j` is a child of the
node `α_0, …, α_{j−1}`. Take any prover, and suppose that at every leaf `(γ, α, r')` the sumcheck
round checks pass for the claim `0` with degree bound `2b`, step 4's check `v = eq(r', α) θ`
holds, and the claims are `y'_i = w̃_i(r')`. Then every coordinate of every `w_i` is one of
`−b+1, …, b−1`. So Π_NC is `(k, 2, …, 2, 2b + 1, …, 2b + 1)`-special sound for one witness `w`.
With constant sets this is `NCSound`. As there, the witness is the same at every leaf, which the
commitments' binding supplies in a composed protocol. -/
def NCTreeSS (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ k b : ℕ) : Prop :=
  ∀ (Sγ : Finset E) (Tα : E → (j : Fin ℓ) → (Fin j → E) → Finset E)
    (Tr : E → (Fin ℓ → E) → (j : Fin ℓ) → (Fin j → E) → Finset E),
    k ≤ Sγ.card → (∀ γ j pre, 2 ≤ (Tα γ j pre).card) →
    (∀ γ α j pre, 2 * b + 1 ≤ (Tr γ α j pre).card) →
    ∀ (w : Fin k → (Fin ℓ → Bool) → K)
      (g : (Fin ℓ → E) → E → (i : Fin ℓ) → (Fin i → E) → Polynomial E)
      (y : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin k → E),
      (∀ γ ∈ Sγ, ∀ α : Fin ℓ → E, (∀ j, α j ∈ Tα γ j (Fin.take j j.isLt.le α)) →
        ∀ r : Fin ℓ → E, (∀ j, r j ∈ Tr γ α j (Fin.take j j.isLt.le r)) →
        let gs : Fin ℓ → Polynomial E := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (ℓ + 1) → E := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last ℓ) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin k, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i =
          ∑ x : Fin ℓ → Bool, algebraMap K E (w i x) * ∏ j, (if x j then r j else 1 - r j)) →
      ∀ i x, ∃ a ∈ Ioo (-(b : ℤ)) b, w i x = a

/-- Π_NC is `NCTreeSS` over every pair of fields, for `1 ≤ b`. -/
def NCTreeSound : Prop :=
  ∀ (K E : Type u) [Field K] [Field E] [Algebra K E] (ℓ k b : ℕ), 1 ≤ b → NCTreeSS K E ℓ k b

theorem ncTreeSS {K E : Type u} [Field K] [Field E] [Algebra K E] {ℓ k b : ℕ} (hb : 1 ≤ b) :
    NCTreeSS K E ℓ k b := by
  intro Sγ Tα Tr hγ hα hr w g y h i x
  refine ((nc_sound_tree (com := fun _ => ()) (t := fun _ => ()) hb ⟨g, y⟩ hγ (Tα := Tα) hα
    (Tr := Tr) hr fun γ hγ' α hα' r hr' => ⟨(h γ hγ' α hα' r hr').1, fun i => ⟨rfl, ?_⟩⟩) i).2 x
  rw [eval_mle]
  exact (h γ hγ' α hα' r hr').2 i

theorem ncTreeSound : NCTreeSound.{u} := fun _ _ _ _ _ _ _ _ hb => ncTreeSS hb

/-! ## Trees exist above the knowledge error -/

/-- The counting part of ACK21 Lemma 5 for three rounds, with a deterministic prover. Let `C` be a
finite set of size `N ≥ 1`, `acc` say which challenge triples of `C³` a prover's transcripts
accept, and `k_1, k_2, k_3 ≤ N`. If the accepted fraction exceeds AFK22's
`Er(k; N) = 1 − ∏_i (1 − (k_i − 1)/N)`, there is a `(k_1, k_2, k_3)`-tree of accepting
transcripts: `k_1` first challenges, under each `k_2` second challenges, and under each of those
`k_3` third challenges, all in `C`. With `HFoldTreeSS` this proves soundness at error `Er`: a
deterministic prover accepted on more than an `Er((n, t + 1, d + 1); |C|)` fraction of DR-001's
challenge triples yields the relaxed witnesses or an MSIS solution. Finding the tree in expected
`k_1 k_2 k_3` prover calls is the assumed part of ACK21 Lemma 5. -/
def TreeAboveError : Prop :=
  ∀ (ι : Type u) (C : Finset ι) (acc : ι → ι → ι → Bool) (k₁ k₂ k₃ : ℕ),
    1 ≤ C.card → k₁ ≤ C.card → k₂ ≤ C.card → k₃ ≤ C.card →
    1 - (1 - ((k₁ : ℚ) - 1) / C.card) * (1 - ((k₂ : ℚ) - 1) / C.card) *
        (1 - ((k₃ : ℚ) - 1) / C.card) <
      ((C ×ˢ C ×ˢ C).filter fun x => acc x.1 x.2.1 x.2.2).card / (C.card : ℚ) ^ 3 →
    ∃ (S₁ : Finset ι) (S₂ : ι → Finset ι) (S₃ : ι → ι → Finset ι),
      S₁ ⊆ C ∧ k₁ ≤ S₁.card ∧ (∀ a ∈ S₁, S₂ a ⊆ C ∧ k₂ ≤ (S₂ a).card) ∧
      (∀ a ∈ S₁, ∀ b ∈ S₂ a, S₃ a b ⊆ C ∧ k₃ ≤ (S₃ a b).card) ∧
      ∀ a ∈ S₁, ∀ b ∈ S₂ a, ∀ c ∈ S₃ a b, acc a b c = true

theorem treeAboveError : TreeAboveError.{u} := by
  intro ι C acc k₁ k₂ k₃ hN h₁ h₂ h₃ hlt
  have hsplit := card_filter_add_card_filter_not (s := C ×ˢ C ×ˢ C)
    fun x => acc x.1 x.2.1 x.2.2 = true
  rw [card_product, card_product] at hsplit
  have hE : RoK.knowledgeError [(k₁, C.card), (k₂, C.card), (k₃, C.card)] =
      1 - (1 - ((k₁ : ℚ) - 1) / C.card) * (1 - ((k₂ : ℚ) - 1) / C.card) *
        (1 - ((k₃ : ℚ) - 1) / C.card) := by
    simp only [RoK.knowledgeError, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
    ring
  have hrej := (RoK.knowledgeError_lt_iff3 (N := C.card) (k₁ := k₁) (k₂ := k₂) (k₃ := k₃) hN (by omega)
    (by omega) (by omega)
    (hsplit.trans (by ring))).mp (by rw [hE]; exact_mod_cast hlt)
  exact RoK.exists_tree3 C (fun a b c => acc a b c = true) k₁ k₂ k₃ hrej

/-! ## v1's numbers -/

section V1Step

open Fintype ProtogaLattice.RoK ProtogaLattice.Params

/-- AFK22 Theorem 3's error multiplier at query count Q for the v1 boot and lane step. -/
def V1FiatShamirErrors : Prop :=
  ∀ Q : ℕ, (Q + 1 : ℚ) * RoK.knowledgeError Params.v1Boot.bootRounds < (Q + 1) * (1 / 2 ^ 143) ∧
    (Q + 1 : ℚ) * RoK.knowledgeError (Params.v1.laneRoundList 19) < (Q + 1) * (1 / 2 ^ 120)

theorem v1FiatShamirErrors : V1FiatShamirErrors := by
  intro Q
  have h := Tests.LaneStep.v1LaneKnowledgeErrors
  unfold Tests.LaneStep.V1LaneKnowledgeErrors at h
  have hlt : RoK.knowledgeError (Params.v1.laneRoundList 19) < 1 / 2 ^ 120 := by
    rw [h.2.1]
    exact h.2.2.2.2.1
  exact Params.v1_fs_knowledgeError Q hlt

end V1Step

/-! ## Fiat–Shamir: the random oracle's escape bound (DR-013 item 4) -/

open Classical in
/-- The random oracle's escape bound (DR-013 item 4, adapted from Ironwood). Let `A` be an adaptive
computation that queries an oracle `T → F` at most `Q` times, with `T` and `F` finite, and give each
query point `t` and table `O` a set `esc t O` of at most `b` answers that does not change when `O`
changes at `t`. Then the tables on whose run some query's answer lies in its set number at most
`Q b |F|^{|T|−1}`: over a uniform random oracle, the probability is at most `Q b/|F|`. -/
def OracleEscapeBound : Prop :=
  ∀ (T F α : Type u) [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]
    (esc : T → (T → F) → Finset F) (b Q : ℕ) (A : RoK.OracleComp T F α),
    (∀ t O v, esc t (Function.update O t v) = esc t O) → (∀ t O, (esc t O).card ≤ b) →
    A.QueryBound Q →
    #{O : T → F | A.Escapes esc O} * Fintype.card F ≤ Q * b * Fintype.card (T → F)

theorem oracleEscapeBound : OracleEscapeBound.{u} :=
  fun _ _ _ _ _ _ _ esc _ _ _ hblind hb hQ => RoK.card_escapes_le esc hblind hb hQ

/-- The two-query computation that asks both points of `Fin 2`, with answers in `Fin 4`. -/
def toyTwoQueries : RoK.OracleComp (Fin 2) (Fin 4) Unit :=
  .query 0 fun _ => .query 1 fun _ => .pure ()

/-- `OracleEscapeBound`'s hypotheses hold on a toy, where the bound is close to tight: the
computation asks both points of `Fin 2`, the escape set is the answer `0` at each, and `7` of the
`16` tables have an answer `0`, against the bound `Q b |F|^{|T|−1} = 2 · 1 · 4 = 8`. -/
def OracleEscapeNonVacuous : Prop :=
  toyTwoQueries.QueryBound 2 ∧
    (∀ (t : Fin 2) (O : Fin 2 → Fin 4) (v : Fin 4),
      (fun _ _ => ({0} : Finset (Fin 4))) t (Function.update O t v) =
        (fun _ _ => ({0} : Finset (Fin 4))) t O) ∧
    (∀ (t : Fin 2) (O : Fin 2 → Fin 4), ((fun _ _ => ({0} : Finset (Fin 4))) t O).card ≤ 1) ∧
    #{O : Fin 2 → Fin 4 | toyTwoQueries.Escapes (fun _ _ => {0}) O} = 7 ∧
    7 * Fintype.card (Fin 4) ≤ 2 * 1 * Fintype.card (Fin 2 → Fin 4)

theorem oracleEscapeNonVacuous : OracleEscapeNonVacuous :=
  ⟨.query fun _ => .query fun _ => .pure () 0, fun _ _ _ => rfl, fun _ _ => le_rfl, by decide,
    by decide⟩

/-- The escape bound for a uniform permutation (DR-013, the permutation step). Let `A` be an
adaptive computation that queries a permutation of a finite `S` forwards and backwards at most `Q`
times, and give each query a set of answers chosen from the pairs revealed before it, with at most
`g k` elements when those pairs have `k` inputs and the query is not answered by them. Then the
permutations on whose run some unanswered query's answer lies in its set number at most
`(∑_{j<Q} g j / (|S| − j)) |S|!`. -/
def PermEscapeBound : Prop :=
  ∀ (S α : Type u) [Fintype S] [DecidableEq S] (esc : List (S × S) → RoK.PermQuery S → Finset S)
    (g : ℕ → ℕ) (Q : ℕ) (A : RoK.OracleComp (RoK.PermQuery S) S α),
    (∀ h t, ¬ RoK.PermQuery.Known h t → (esc h t).card ≤ g (RoK.dom h).card) → A.QueryBound Q →
    (#{σ : Equiv.Perm S | RoK.PermEscapes esc A [] σ} : ℚ) ≤
      (∑ j ∈ Finset.range Q, (g j : ℚ) / (Fintype.card S - j : ℕ)) * (Fintype.card S).factorial

theorem permEscapeBound : PermEscapeBound.{u} := by
  intro S α _ _ esc g Q A hg hQ
  simpa [RoK.permEscapeSum] using RoK.card_permEscapes_le esc g hg hQ

/-- A forward query at `0`, then a backward query at `1`, to a permutation of `Fin 3`. -/
def toyPermQueries : RoK.OracleComp (RoK.PermQuery (Fin 3)) (Fin 3) Unit :=
  .query (.inl 0) fun _ => .query (.inr 1) fun _ => .pure ()

/-- The toy's escape sets: the answer `0` forwards, `2` backwards. -/
def toyPermEscape : List (Fin 3 × Fin 3) → RoK.PermQuery (Fin 3) → Finset (Fin 3)
  | _, .inl _ => {0}
  | _, .inr _ => {2}

/-- `PermEscapeBound`'s hypotheses hold on a toy: the forward answer is `0` on `2` of the `6`
permutations of `Fin 3`, and the backward answer, when `1` is not already known, is `2` on `2`, `1`
of them new, `3` in all, against the bound `(1/3 + 1/2) · 6 = 5`. -/
def PermEscapeNonVacuous : Prop :=
  toyPermQueries.QueryBound 2 ∧
    (∀ h t, ¬ RoK.PermQuery.Known h t → (toyPermEscape h t).card ≤ 1) ∧
    #{σ : Equiv.Perm (Fin 3) | RoK.PermEscapes toyPermEscape toyPermQueries [] σ} = 3 ∧
    (3 : ℚ) ≤ ((1 : ℚ) / (3 - 0 : ℕ) + (1 : ℚ) / (3 - 1 : ℕ)) * (Fintype.card (Fin 3)).factorial

theorem permEscapeNonVacuous : PermEscapeNonVacuous := by
  refine ⟨.query fun _ => .query fun _ => .pure () 0, fun h t _ => by cases t <;> rfl, by decide,
    ?_⟩
  simp only [Fintype.card_fin, Nat.factorial]
  norm_num

/-- Capacity collisions (DR-013, the permutation step; Chiesa and Orrù's Lemma 5.8, with fixed
root capacities in place of their `h` oracle). Let `A` query a uniform permutation of the sponge
states `R × C` forwards and backwards at most `Q` times, with `Q ≤ |R|` and `2 ≤ |C|`. Call a
capacity known when it is a root's, a capacity of an input or output already revealed, or the one
the query names. Then some fresh answer has a known capacity on at most a
`(Q² + #roots · Q)/(|C| − 1)` share of the permutations. -/
def CapCollisionBound : Prop :=
  ∀ (R C α : Type u) [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] (roots : Finset C)
    (Q : ℕ) (A : RoK.OracleComp (RoK.PermQuery (R × C)) (R × C) α),
    A.QueryBound Q → Q ≤ Fintype.card R → 2 ≤ Fintype.card C →
    (#{σ : Equiv.Perm (R × C) | RoK.PermEscapes (RoK.capEsc roots) A [] σ} : ℚ) /
        (Fintype.card (R × C)).factorial ≤
      ((Q ^ 2 + roots.card * Q : ℕ) : ℚ) / (Fintype.card C - 1 : ℕ)

theorem capCollisionBound : CapCollisionBound.{u} :=
  fun _ _ _ _ _ _ _ roots _ _ hA hQ hC => RoK.capCollision_le roots hA hQ hC

/-- v1's sponge states (DR-008): rate 12 and capacity 4 over `2^64 − 59`. -/
abbrev V1SpongeState : Type :=
  (Fin 12 → Fin Params.v1Modulus) × (Fin 4 → Fin Params.v1Modulus)

/-- Capacity collision bound for v1 as a function of query count and root count. -/
def V1CapCollision : Prop :=
  ∀ (α : Type u) (roots : Finset (Fin 4 → Fin Params.v1Modulus)) (Q : ℕ)
    (A : RoK.OracleComp (RoK.PermQuery V1SpongeState) V1SpongeState α),
    A.QueryBound Q → Q ≤ Params.v1Modulus ^ 12 →
    (#{σ : Equiv.Perm V1SpongeState | RoK.PermEscapes (RoK.capEsc roots) A [] σ} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤ ((Q ^ 2 + roots.card * Q : ℕ) : ℚ) / (Params.v1Modulus ^ 4 - 1 : ℕ)

theorem v1CapCollision : V1CapCollision.{u} := by
  intro α roots Q A hA hQ
  have hR : Fintype.card (Fin 12 → Fin Params.v1Modulus) =
      Params.v1Modulus ^ 12 := by simp
  have hC : Fintype.card (Fin 4 → Fin Params.v1Modulus) =
      Params.v1Modulus ^ 4 := by simp
  have bound := RoK.capCollision_le roots hA (hR.symm ▸ hQ)
    (show 2 ≤ Fintype.card (Fin 4 → Fin Params.v1Modulus) by rw [hC, Params.v1Modulus_eq]; norm_num)
  simpa only [hC] using bound

/-- A forward query at `(0, 0)`, then a backward query at `(1, 1)`, to a permutation of
`Fin 2 × Fin 2`. -/
def toyCapQueries : RoK.OracleComp (RoK.PermQuery (Fin 2 × Fin 2)) (Fin 2 × Fin 2) Unit :=
  .query (.inl (0, 0)) fun _ => .query (.inr (1, 1)) fun _ => .pure ()

/-- `CapCollisionBound`'s event on a toy with the root capacity `0`. The forward answer collides
when its capacity is `0`, on `12` of the `24` permutations. The backward query is answered by the
first pair when `σ (0, 0) = (1, 1)`, on `6`; otherwise both capacities are known and it collides,
so `18` collide in all. -/
def CapCollisionNonVacuous : Prop :=
  toyCapQueries.QueryBound 2 ∧
    #{σ : Equiv.Perm (Fin 2 × Fin 2) | RoK.PermEscapes (RoK.capEsc {0}) toyCapQueries [] σ} = 18

theorem capCollisionNonVacuous : CapCollisionNonVacuous :=
  ⟨.query fun _ => .query fun _ => .pure () 0, by decide⟩

/-! ## Non-vacuity of the tree targets

The toy instance of `tests/Meta/NonVacuity.lean`: `ZMod 11`, the centred absolute value as both norms
(`toyNorm`), the challenges `C = {−1, 0, 1}` with `T = 1` (`toyC`), the key `A = I`, no `x_RP`,
one row `f(w) = w² − w` (`n = 1`, `t = 0`, `pow` is `1`) and `d = 2`. -/

/-- `HFoldTreeSS`'s hypotheses on the toy fold of `HFoldExtractionNonVacuous`: the accumulator
`t_0 = 2` with `u = 1`, `β = ()` and `e = f^h(1, 2) = 2`, and the fresh commitment `t_1 = 1`.
The tree is the smallest of arities `(n, t + 1, d + 1) = (1, 1, 3)`: `Sδ = {0}`, `Sα 0 = {0}` and
`Sc 0 0 = C`. Some messages and output witnesses with bound `γ = 3` pass at every leaf, and at the
rewinding choice `c = 1`, `c' = 0` every collision vector is `0`, so the branch "if every `v` is
`0`" is reachable. -/
def HFoldTreeNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cms : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]
  let xs : Fin 2 → Fin 0 → ZMod 11 := fun _ => ![]
  let Sδ : Finset (ZMod 11) := {0}
  let Sα : ZMod 11 → Finset (ZMod 11) := fun _ => {0}
  let Sc : ZMod 11 → ZMod 11 → Finset (ZMod 11) := fun _ _ => S
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧ Ch.C = S ∧
    Ch.T = 1 ∧ 1 ≤ 2 ∧ 1 ≤ 2 ^ 0 ∧ (∀ i, (f i).totalDegree ≤ 2) ∧
    Sδ ⊆ Ch.C ∧ 1 ≤ Sδ.card ∧ (∀ δ ∈ Sδ, Sα δ ⊆ Ch.C ∧ 0 + 1 ≤ (Sα δ).card) ∧
    (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, Sc δ α ⊆ Ch.C ∧ 2 + 1 ≤ (Sc δ α).card) ∧
    ∃ (F : ZMod 11 → Fin 0 → ZMod 11) (G : ZMod 11 → ZMod 11 → MvPolynomial (Fin 1) (ZMod 11))
      (w : ZMod 11 → ZMod 11 → ZMod 11 → Fin 1 → ZMod 11),
      (∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c ∈ Sc δ α,
        HFoldAccepts1 N 2 3 A f cms xs 1 ![] 2 F G w δ α c) ∧
      ∃ δ₀ ∈ Sδ, ∃ α₀ ∈ Sα δ₀, ∃ c ∈ Sc δ₀ α₀, ∃ c' ∈ Sc δ₀ α₀, c ≠ c' ∧
        let z : ZMod 11 := c - c'
        let wbar1 : Fin 1 → ZMod 11 := Ring.inverse z • (w δ₀ α₀ c - w δ₀ α₀ c')
        let wbar0 : Fin 1 → ZMod 11 := w δ₀ α₀ c - c • wbar1
        ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c'' ∈ Sc δ α, z • (w δ α c'' - (wbar0 + c'' • wbar1)) = 0

theorem hfoldTreeNonVacuous : HFoldTreeNonVacuous := by
  have hh := NonVacuity.hfoldHonestRun.{0} (ZMod 11) toyNorm toyC {-1, 0, 1} 1 1 0 1 0 1 2 2 1 1
    (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) (subset_refl _)
    (fun _ => NonVacuity.toy_totalDegree) ![![2], ![1]] (fun _ => ![]) 1 ![] 2 ![![2], ![1]]
    (fun _ => Matrix.one_mulVec _) (by decide) NonVacuity.toy_hacc
    (fun j => by
      fin_cases j
      exact ⟨by decide, fun i => by rw [NonVacuity.toy_eval]; decide⟩)
  extract_lets Fp F G w at hh
  obtain ⟨-, hchk, hacc, -⟩ := hh
  have h0 : (0 : ZMod 11) ∈ ({0} : Finset (ZMod 11)) := mem_singleton_self 0
  have h1C : (1 : ZMod 11) ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by decide
  have h0C : (0 : ZMod 11) ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by decide
  have hsub : ∀ a ∈ ({0} : Finset (ZMod 11)), a ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by decide
  refine ⟨toyNorm, toyC, NonVacuity.toy_norm, rfl, rfl, by norm_num, le_rfl,
    fun _ => NonVacuity.toy_totalDegree, by simp [toyC], by simp,
    fun _ _ => ⟨by simp [toyC], by simp⟩,
    fun _ _ _ _ => ⟨subset_refl _, by simp [NonVacuity.toy_card]⟩, F, G,
    fun δ α c => w δ α fun _ => c, fun δ hδ α hα c hc => ?_, 0, h0, 0, h0, 1, h1C, 0, h0C,
    by decide, fun δ _ α _ c'' _ => ?_⟩
  · obtain ⟨hG1, hG2, hG3⟩ := hchk δ (hsub δ hδ) α (hsub α hα)
    obtain ⟨hA, hn, he⟩ := hacc δ (hsub δ hδ) α (hsub α hα) (fun _ => c) fun _ => hc
    refine ⟨hG1, hG2, hG3 0, ?_, ?_, ?_⟩
    · simpa only [Fin.sum_univ_one, Fin.succ_zero_eq_one] using hA
    · exact hn
    · simpa only [Fin.sum_univ_one] using he
  · funext i
    fin_cases i
    simp [w, Ring.inverse_one]

example (h : HFoldTreeNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, hd, hn, hdeg, hSδ, hδ, hSα, hSc, F, G, w, hacc, δ₀, hδ₀, α₀, hα₀, c, hc,
    c', hc', hne, -⟩ := h
  exact (fun _ => trivial) (hfoldTreeSS (R := ZMod 11) N Ch (n := 1) (t := 0) (d := 2) hd hn 1 1 0
    3 1 (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hdeg {0} (fun _ => {0})
    (fun _ _ => {-1, 0, 1}) hSδ hδ hSα hSc ![![2], ![1]] (fun _ => ![]) 1 ![] 2 F G w hacc δ₀ hδ₀
    α₀ hα₀ c hc c' hc' hne)

/-- `HBootSS`'s hypotheses at `k = 1` (`k' = 2`) on the toy boot of `HBootSoundNonVacuous`: base
`b = 2`, the accumulator `t = 3` with `x = ()`, `u = 1`, `β = ()` and `e = f^h(1, 3) = 6`, and the
digits `1, 1` of `3`. The tree is `S = C`, of arity `d + 1 = 3`. Some message and output witnesses
with bound `γ = (2Tk + 1)(b − 1) = 3` pass at every `y ∈ S`, and at the rewinding choice `y = 1`,
`y' = 0` every collision vector is `0`. -/
def HBootTreeNonVacuous : Prop :=
  let S : Finset (ZMod 11) := {-1, 0, 1}
  let d : ℕ := 2
  let γ : ℕ := 3
  let b : ℕ := 2
  let f : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
    fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)
  let A : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1
  let cm : Fin 1 → ZMod 11 := ![3]
  let x : Fin 0 → ZMod 11 := ![]
  let u : ZMod 11 := 1
  let β : Fin 0 → ZMod 11 := ![]
  let e : ZMod 11 := 6
  let pw : (Fin 0 → ZMod 11) → ℕ → ZMod 11 :=
    fun β i => ∏ l : Fin 0, if i.testBit l then β l else 1
  let fh : Fin 1 → MvPolynomial (Option (Fin 0 ⊕ Fin 1)) (ZMod 11) := fun i =>
    ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
  let L : ℕ → MvPolynomial (Fin 2) (ZMod 11) :=
    fun j => if j = 0 then Yv (ZMod 11) 2 0 else Yv (ZMod 11) 2 j - Yv (ZMod 11) 2 (j - 1)
  let D : Fin 2 → ZMod 11 := fun j => ∑ i ∈ range (j + 1), (b : ZMod 11) ^ i
  let Q : (Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11)) → (Fin 2 → ZMod 11) → ZMod 11 :=
    fun K y => ∑ r, ∑ s, if r ≤ s then eval y (K r s) * (y r * (y s - 1)) else 0
  ∃ (N : NormModel (ZMod 11)) (Ch : ChallengeSet N),
    (∀ a, N.norm a = a.valMinAbs.natAbs ∧ N.opNorm a = a.valMinAbs.natAbs) ∧ Ch.C = S ∧
    Ch.T = 1 ∧ 2 ≤ d ∧ S ⊆ Ch.C ∧ d + 1 ≤ S.card ∧
    ∃ (xs : Fin 2 → Fin 0 → ZMod 11) (cms : Fin 2 → Fin 1 → ZMod 11) (es : Fin 2 → ZMod 11)
      (K : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11))
      (w : (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) • xs j = x ∧
      (∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) ∧
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) • cms j = cm ∧
      ∑ j : Fin 2, (b : ZMod 11) ^ (j : ℕ) * es j = e - Q K D ∧
      (∀ y : Fin 1 → ZMod 11, (∀ j, y j ∈ S) →
        A *ᵥ w y = ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • cms j ∧
          (∀ i, N.norm (w y i) ≤ γ) ∧
          ∑ i : Fin 1, pw β i * eval (Option.elim' u
              (Sum.elim (∑ j : Fin 2, eval (Fin.cons 1 y) (L j) • xs j) (w y))) (fh i) =
            Q K (Fin.cons 1 y) + ∑ j : Fin 2, eval (Fin.cons 1 y) (L j) * es j) ∧
      ∃ y y' : Fin 1 → ZMod 11, (∀ j, y j ∈ S) ∧ (∀ j, y' j ∈ S) ∧ (∀ j, y j ≠ y' j) ∧
        let z : Fin 1 → ZMod 11 := fun i => y i - y' i
        let Δ : Fin 1 → Fin 1 → ZMod 11 := fun i =>
          Ring.inverse (z i) • (w y - w (Function.update y i (y' i)))
        let wbar : Fin 2 → Fin 1 → ZMod 11 :=
          Fin.cons (w y - ∑ j : Fin 1, eval (Fin.cons 1 y) (L ((j : ℕ) + 1)) •
              ∑ i ∈ univ.filter (j ≤ ·), Δ i)
            fun j => ∑ i ∈ univ.filter (j ≤ ·), Δ i
        let s : ZMod 11 := ∏ i, z i
        let v : (Fin 1 → ZMod 11) → Fin 1 → ZMod 11 := fun y'' =>
          s • (w y'' - ∑ j : Fin 2, eval (Fin.cons 1 y'') (L j) • wbar j)
        ∀ y'' : Fin 1 → ZMod 11, (∀ j, y'' j ∈ S) → v y'' = 0

theorem hbootTreeNonVacuous : HBootTreeNonVacuous := by
  obtain ⟨K, hK, hcm, hD, hout⟩ :=
    hbootComplete.{0} (ZMod 11) toyNorm toyC 1 1 0 1 0 1 2 2 1
      (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) le_rfl (fun _ => by simp) ![3] ![] 1 ![] 6
      ![3] (fun _ => ![]) ![![1], ![1]] (Matrix.one_mulVec _)
      (by
        simp only [Fin.sum_univ_one]
        rw [show (∑ l ∈ range (2 + 1), X none ^ (2 - l) *
            rename some (homogeneousComponent l (X (Sum.inr 0) ^ 2 - X (Sum.inr 0) :
              MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11)))) = homogenize 2 _ from rfl,
          eval_homogenize_one NonVacuity.toy_totalDegree, NonVacuity.toy_eval]
        decide)
      (Subsingleton.elim _ _) (by funext i; fin_cases i; simp; decide) (by decide)
  have hy : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hy' : ∀ j : Fin 1, (![0] : Fin 1 → ZMod 11) j ∈ ({-1, 0, 1} : Finset (ZMod 11)) := by
    decide
  have hne : ∀ j : Fin 1, (![1] : Fin 1 → ZMod 11) j ≠ ![0] j := by decide
  refine ⟨toyNorm, toyC, NonVacuity.toy_norm, rfl, rfl, le_rfl, subset_refl _,
    by simp [NonVacuity.toy_card], fun _ => ![], _, _, K, _, Subsingleton.elim _ _, hK, hcm, hD,
    fun y hy'' => hout y hy'', ![1], ![0], hy, hy', hne, ?_⟩
  · intro z Δ wbar s v y'' _
    have hw : wbar = ![![1], ![1]] := Extraction.bootExtractHonest (ZMod 11) 1 1 ![![1], ![1]]
      ![1] ![0] fun i => toyC.isUnit_sub _ (hy i) _ (hy' i) (hne i)
    show s • (_ - ∑ j : Fin 2, _ • wbar j) = 0
    rw [hw]
    exact smul_eq_zero_of_right s (sub_self _)

example (h : HBootTreeNonVacuous) : True := by
  obtain ⟨N, Ch, -, -, -, hd, hSC, hc, xs, cms, es, K, w, h1, h2, h3, h4, h5, y, y', hy, hy', hne,
    -⟩ := h
  exact (fun _ => trivial) (hbootSS (R := ZMod 11) (k := 1) N Ch hd {-1, 0, 1} 1 1 0 1 0 3 2 1
    (fun _ => X (Sum.inr 0) ^ 2 - X (Sum.inr 0)) hSC hc ![3] ![] 1 ![] 6 xs cms es K w h1 h2 h3 h4
    h5 y y' hy hy' hne)


/-- `NCTreeSS`'s hypotheses with `K = E = ZMod 11`, `ℓ = k = 1`, `b = 2` and the witness
`w(x) = 1` if `x_0 = 1`, `−1` otherwise (`NCSoundNonVacuous`), on the smallest tree of arities
`(k, 2, 2b + 1) = (1, 2, 5)`: `Sγ = {0}`, `Tα = {0, 1}` and `Tr = {−2, …, 2}`. -/
def NCTreeNonVacuous : Prop :=
  let b : ℕ := 2
  let w : Fin 1 → (Fin 1 → Bool) → ZMod 11 := fun _ x => if x 0 then 1 else -1
  let Sγ : Finset (ZMod 11) := {0}
  let Tα : ZMod 11 → (j : Fin 1) → (Fin j → ZMod 11) → Finset (ZMod 11) := fun _ _ _ => {0, 1}
  let Tr : ZMod 11 → (Fin 1 → ZMod 11) → (j : Fin 1) → (Fin j → ZMod 11) → Finset (ZMod 11) :=
    fun _ _ _ _ => {-2, -1, 0, 1, 2}
  1 ≤ b ∧ 1 ≤ Sγ.card ∧ (∀ γ j pre, 2 ≤ (Tα γ j pre).card) ∧
    (∀ γ α j pre, 2 * b + 1 ≤ (Tr γ α j pre).card) ∧
    ∃ (g : (Fin 1 → ZMod 11) → ZMod 11 → (i : Fin 1) → (Fin i → ZMod 11) → Polynomial (ZMod 11))
      (y : (Fin 1 → ZMod 11) → ZMod 11 → (Fin 1 → ZMod 11) → Fin 1 → ZMod 11),
      ∀ γ ∈ Sγ, ∀ α : Fin 1 → ZMod 11, (∀ j, α j ∈ Tα γ j (Fin.take j j.isLt.le α)) →
        ∀ r : Fin 1 → ZMod 11, (∀ j, r j ∈ Tr γ α j (Fin.take j j.isLt.le r)) →
        let gs : Fin 1 → Polynomial (ZMod 11) := fun i => g α γ i (Fin.take i i.isLt.le r)
        let c : Fin (1 + 1) → ZMod 11 := Fin.cons 0 fun i => (gs i).eval (r i)
        ((∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
          c (Fin.last 1) = (∏ j, (α j * r j + (1 - α j) * (1 - r j))) *
            ∑ i : Fin 1, γ ^ (i : ℕ) * ∏ a ∈ Ioo (-(b : ℤ)) b, (y α γ r i - a)) ∧
        ∀ i, y α γ r i = ∑ x : Fin 1 → Bool,
          algebraMap (ZMod 11) (ZMod 11) (w i x) * ∏ j, (if x j then r j else 1 - r j)

theorem ncTreeNonVacuous : NCTreeNonVacuous := by
  obtain ⟨g, y, h⟩ := NonVacuity.ncHonestRun.{0} (ZMod 11) (ZMod 11) 1 1 2
    (fun _ x => if x 0 then 1 else -1) fun _ x => by
      cases x 0
      · exact ⟨-1, by decide, by simp⟩
      · exact ⟨1, by decide, by simp⟩
  have h2 : 2 ≤ ({0, 1} : Finset (ZMod 11)).card := by decide
  have h5 : 2 * 2 + 1 ≤ ({-2, -1, 0, 1, 2} : Finset (ZMod 11)).card := by decide
  exact ⟨by decide, by simp, fun _ _ _ => h2, fun _ _ _ _ => h5, g, y,
    fun γ _ α _ r _ => h α γ r⟩

example (h : NCTreeNonVacuous) : True := by
  obtain ⟨hb, hk, hα, hr, g, y, h⟩ := h
  exact (fun _ => trivial) (ncTreeSS (K := ZMod 11) (E := ZMod 11) (ℓ := 1) (k := 1) hb {0}
    (fun _ _ _ => {0, 1}) (fun _ _ _ _ => {-2, -1, 0, 1, 2}) hk hα hr
    (fun _ x => if x 0 then 1 else -1) g y h)

/-! ## Axiom audit: targets and every exported library theorem -/

#audit_axioms ProtogaLattice.Tests.Knowledge.seedTree
#audit_axioms ProtogaLattice.Tests.Knowledge.hfoldTreeSound
#audit_axioms ProtogaLattice.Tests.Knowledge.hfoldTreeSS
#audit_axioms ProtogaLattice.Tests.Knowledge.hfoldTreeExtraction
#audit_axioms ProtogaLattice.Tests.Knowledge.hfoldExtractionFromTree
#audit_axioms ProtogaLattice.Tests.Knowledge.hbootSS
#audit_axioms ProtogaLattice.Tests.Knowledge.hbootExtraction
#audit_axioms ProtogaLattice.Tests.Knowledge.treeAboveError
#audit_axioms ProtogaLattice.Tests.Knowledge.v1FiatShamirErrors
#audit_axioms ProtogaLattice.Tests.Knowledge.oracleEscapeBound
#audit_axioms ProtogaLattice.Tests.Knowledge.oracleEscapeNonVacuous
#audit_axioms ProtogaLattice.Tests.Knowledge.permEscapeBound
#audit_axioms ProtogaLattice.Tests.Knowledge.permEscapeNonVacuous
#audit_axioms ProtogaLattice.Tests.Knowledge.capCollisionBound
#audit_axioms ProtogaLattice.Tests.Knowledge.v1CapCollision
#audit_axioms ProtogaLattice.Tests.Knowledge.capCollisionNonVacuous
-- Spec.Security.Oracle.Oracle
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.mono
#audit_axioms ProtogaLattice.RoK.OracleComp.dedup_avoidsCache
#audit_axioms ProtogaLattice.RoK.OracleComp.dedup_queryBound
#audit_axioms ProtogaLattice.RoK.OracleComp.escapes_dedup
#audit_axioms ProtogaLattice.RoK.OracleComp.bind_eq
#audit_axioms ProtogaLattice.RoK.OracleComp.pure_eq
#audit_axioms ProtogaLattice.RoK.OracleComp.run_pure'
#audit_axioms ProtogaLattice.RoK.OracleComp.run_bind
#audit_axioms ProtogaLattice.RoK.OracleComp.run_map
#audit_axioms ProtogaLattice.RoK.OracleComp.run_ask
#audit_axioms ProtogaLattice.RoK.OracleComp.run_foldlM
#audit_axioms ProtogaLattice.RoK.OracleComp.run_mapQuery
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.bind
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.of_forall
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.mono
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.bind
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.map
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.ask
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.map
#audit_axioms ProtogaLattice.RoK.OracleComp.runCount_le
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.ask
#audit_axioms ProtogaLattice.RoK.applyUpdates_cons
#audit_axioms ProtogaLattice.RoK.applyUpdates_apply_not_mem
#audit_axioms ProtogaLattice.RoK.applyUpdates_update_not_mem
#audit_axioms ProtogaLattice.RoK.card_filter_eq_blind
#audit_axioms ProtogaLattice.RoK.card_filter_point_mul
#audit_axioms ProtogaLattice.RoK.card_filter_mem_blind_le
#audit_axioms ProtogaLattice.RoK.card_escapes_le_of_avoids
#audit_axioms ProtogaLattice.RoK.card_escapes_le
#audit_axioms Equiv.Perm.card_eqOn_apply_eq
#audit_axioms Equiv.Perm.card_eqOn_symm_apply_eq
#audit_axioms Equiv.Perm.card_eqOn_apply_eq_of_mem
#audit_axioms Equiv.Perm.card_eqOn
#audit_axioms ProtogaLattice.RoK.agrees_cons
#audit_axioms ProtogaLattice.RoK.agrees_reveal_cons
#audit_axioms ProtogaLattice.RoK.answer_eq_of_known
#audit_axioms ProtogaLattice.RoK.agrees_iff_eqOn
#audit_axioms ProtogaLattice.RoK.dom_reveal_of_known
#audit_axioms ProtogaLattice.RoK.card_dom_reveal_of_fresh
#audit_axioms ProtogaLattice.RoK.card_agrees
#audit_axioms ProtogaLattice.RoK.card_dom_lt_of_fresh
#audit_axioms ProtogaLattice.RoK.permEscapeSum_nonneg
#audit_axioms ProtogaLattice.RoK.permEscapeSum_succ
#audit_axioms ProtogaLattice.RoK.permEscapeSum_le_succ
#audit_axioms ProtogaLattice.RoK.card_agrees_reveal_le
#audit_axioms ProtogaLattice.RoK.card_permEscapes_le_of_agrees
#audit_axioms ProtogaLattice.RoK.card_permEscapes_le
#audit_axioms ProtogaLattice.RoK.card_knownCaps_le
#audit_axioms ProtogaLattice.RoK.card_filter_snd_mem
#audit_axioms ProtogaLattice.RoK.card_capEsc_le
#audit_axioms ProtogaLattice.RoK.card_capCollision_le
#audit_axioms ProtogaLattice.RoK.sum_range_two_mul_add_one_add
#audit_axioms ProtogaLattice.RoK.capCollision_le
#audit_axioms ProtogaLattice.Tests.Knowledge.hfoldTreeNonVacuous
#audit_axioms ProtogaLattice.Tests.Knowledge.hbootTreeNonVacuous
#audit_axioms ProtogaLattice.Tests.Knowledge.ncTreeSS
#audit_axioms ProtogaLattice.Tests.Knowledge.ncTreeSound
#audit_axioms ProtogaLattice.Tests.Knowledge.ncTreeNonVacuous
-- Proofs.Security.Oracle.Tree
#audit_axioms ProtogaLattice.RoK.knowledgeError_nil
#audit_axioms ProtogaLattice.RoK.knowledgeError_cons
#audit_axioms ProtogaLattice.RoK.knowledgeError_le_one
#audit_axioms ProtogaLattice.RoK.knowledgeError_le_sum
#audit_axioms ProtogaLattice.RoK.le_card_filter_lt_of_sum_lt
#audit_axioms ProtogaLattice.RoK.exists_tree1
#audit_axioms ProtogaLattice.RoK.card_filter_product_three
#audit_axioms ProtogaLattice.RoK.exists_tree3
#audit_axioms ProtogaLattice.RoK.knowledgeError_lt_iff3
-- Foundations.Sumcheck.Tree
#audit_axioms ProtogaLattice.RoK.ChallengeTree.root_eq
#audit_axioms ProtogaLattice.RoK.ChallengeTree.take_succ_cons
#audit_axioms ProtogaLattice.RoK.ChallengeTree.isPath_cons
#audit_axioms ProtogaLattice.RoK.ChallengeTree.isPath_grid
#audit_axioms ProtogaLattice.RoK.ChallengeTree.exists_isPath
#audit_axioms ProtogaLattice.RoK.eq_zero_of_eval_tree
#audit_axioms ProtogaLattice.RoK.eq_zero_of_eval_grid_of_tree
#audit_axioms ProtogaLattice.RoK.sumcheck_sound_tree
-- Proofs.Folding.Range.Tree
#audit_axioms ProtogaLattice.Protocols.eq_zero_of_zeroCheck_tree
#audit_axioms ProtogaLattice.Protocols.nc_sound_tree
-- Proofs.Folding.SlackFold.Tree
#audit_axioms ProtogaLattice.Protocols.sum_testBit_two_pow_le
#audit_axioms ProtogaLattice.Protocols.natDegree_pow_seedFactor_le_self
#audit_axioms ProtogaLattice.Protocols.natDegree_seedPoly_le_of_vanish
#audit_axioms ProtogaLattice.Protocols.sampling_mono
#audit_axioms ProtogaLattice.Protocols.eq_zero_of_pow_seed_tree
#audit_axioms ProtogaLattice.Protocols.hfold_sound_tree
#audit_axioms ProtogaLattice.Protocols.hfold_extract_tree
#audit_axioms ProtogaLattice.Protocols.hfold_extract_grid
-- Proofs.Folding.Boot.HomogExtract
#audit_axioms ProtogaLattice.Protocols.hboot_extract
-- Spec.Parameters.Knowledge
#audit_axioms ProtogaLattice.Params.v1_rounds
#audit_axioms ProtogaLattice.Params.v1_boot_knowledgeError
#audit_axioms ProtogaLattice.Params.v1_fs_knowledgeError
#audit_axioms ProtogaLattice.Params.mergedRoundElems_eq_sum
#audit_axioms ProtogaLattice.Params.v1_digit_rounds
#audit_axioms ProtogaLattice.Params.v1_digit_knowledgeError
#audit_axioms ProtogaLattice.Params.v1_digit_treeSize

end ProtogaLattice.Tests.Knowledge
