import ProtogaLattice.Spec.Accumulation.Hash.Instance
import ProtogaLattice.Proofs.Transcript.Code.Extension

/-!
# The base field and the challenge field

Paper: ePrint 2025/753, Appendix D, with Construction 10.4, steps 2(c) and 3(f). Decision
record: `paper/decisions/DR-041-refresh-certificate.md`, section 2, "Two fields": witnesses and
their codewords are over `F_q`, and the challenges and each accumulator's codeword over an
extension.

Appendix D is a sketch: it adapts Constructions 5.10, 9.4 and 10.4 in prose and states no theorem
for the adapted scheme. `F` is its base field `B` and `K` its extension `F`. The code is a linear
code `C` over `F` of length `2^ν`, and the relation reads its extension code `C.extend K`
(`Proofs.Transcript.Code.Extension`).

Two commitments, and what each tree holds:

* `freshCommit T O h C ws`: the commitment `rt₀` to the fresh words. A leaf is one position's
  symbols of the `T.width` base codewords, elements of `F`.
* `accCommit T O h φ f`: the commitment `rt` to an accumulator's word `f` over `K`. A leaf is the
  `T.width` coordinates of one symbol of `f` under `φ`, an `F`-linear isomorphism of `K` with
  `F^(T.width)`, so the tree's width is the degree of `K` over `F`.
* `fieldsAccRelation T O h φ C S`: the accumulation relation of the two-field variant, with
  `accCommit` and the extension code of `C`.

Both trees hash elements of `F` alone. The two are different trees, of different widths.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {r c m κ k ν : ℕ}

/-- **The fresh commitment, over the base field. A choice.** The root of the tree whose leaf at a
position holds that position's symbols of the base codewords `C(w_i)` of the `T.width` fresh
witnesses, as elements of `F`. The relation then reads each word lifted to `K`
(`freshWord_extend`).

Appendix D.2 of ePrint 2025/753 says of the adapted Construction 5.10 that "the prover encodes
the witness `w ∈ B^k` using `C_B`" and that "the sent oracle `f : [n] → B` is over the alphabet
`B`", and Construction 10.4, step 2(c), commits the fresh words together,
`(rt₀, td₀) := MT.Commit((f_1, …, f_{ℓ₁}))`. Appendix D gives no construction or theorem for the
adapted scheme, so this reading is a choice. The other reading commits each fresh word lifted to
`K`, as `accCommit` commits an accumulator's word, and hashes the degree of `K` over `F` times as
many elements, all but one in each symbol zero. -/
def freshCommit (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ)
    (C : Code.LinearCode F k (2 ^ ν)) (ws : Fin T.width → Fin k → F) : T.Digest :=
  T.commit O h (C.encodeRows ws)

/-- The commitment to an accumulator's word over `K` (Construction 10.4, step 3(f),
`(rt, td) := MT.Commit(f)`): a leaf holds the coordinates under `φ` of one symbol. -/
def accCommit (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ)
    (φ : K ≃ₗ[F] T.Leaf) (f : (Fin ν → Bool) → K) : T.Digest :=
  treeCommit T O h φ f

/-- The accumulation relation of the two-field variant: equations over `F`, the code the
extension over `K` of a linear code `C` over `F`, and the commitment `accCommit`. -/
noncomputable def fieldsAccRelation (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ)
    (φ : K ≃ₗ[F] T.Leaf) (C : Code.LinearCode F k (2 ^ ν)) (S : EquationSystem F m κ k)
    (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν) : Prop :=
  treeAccRelation T O h φ (C.extend K) S a W

end ProtogaLattice.Protocols.HashAccumulation
