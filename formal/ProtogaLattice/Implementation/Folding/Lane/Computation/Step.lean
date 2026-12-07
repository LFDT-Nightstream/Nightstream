import ProtogaLattice.Implementation.Folding.Lane.Computation.Decide
import ProtogaLattice.Implementation.Folding.Stack.Computation.Step

/-!
# DR-030: the step on the lane cube, non-interactive: the transcript, the proof and the verifier

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 3, on DR-027's transcript
(`Implementation.Folding.Stack.Computation.Step`). The interactive step is the front end on the lane cube (`Implementation.Folding.Lane.Computation.Verifier`),
then DR-001's fold at `k = 1` and `d = 1` on the `2` stacked rows.

* `LaneHash` and `LaneStatement` are DR-027's `StackHash` and `StackStatement` for the accumulator
  on the lane cube (`LaneAccC`).
* The proof is DR-027's `StackProof` with every round of `max(2b, deg + 1)` elements of `E`, its
  coefficient rounds included, so its bytes, length and decoding are DR-027's at `kl = kh`.
* `laneChallenges` reads DR-027's challenges after the statement, and `laneChallengesS` hashes the
  transcript as it grows (`laneChallenges_eq_laneChallengesS`).
* `laneFsCheck` is the verifier with its reason to reject. It outputs `laneOut`: DR-001's folded
  instance, the carried point `ρ`, and the generators `λ⃗`, `μ_0 = laneWt0C` and `K = laneWtKC` of
  the input's linear equation at `(β_lo, ρ)`.
* `laneFsProof` is the prover from a prover by its true claims (`StackClaimsProverC`), read with
  the vectors `laneCfC` (`StackClaimsProverC.toLaneC`); `laneHonestClaimsC` is the honest one.
* `laneAccBytes` and `laneAccPattern` are the digest's input, `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`, of
  `(κ + 2 + t + 2) D + 2(ℓ₀ + ℓ₁) + 2(ℓ₂ + 1) + 2 s D` elements, and `laneHash` is DR-008's sponge
  with DR-027's step pattern at `kl = kh` and that digest.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-! ## The hashes and the statement -/

/-- The stacked step's hashes: the transcript oracle, a state `σ` from `start`, `feed` for each
operation and `read` for the answer, as in `FSHash`; and the digest of the input accumulator in
generator form, which the statement absorbs instead of the accumulator. -/
structure LaneHash (q r D κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) where
  σ : Type
  start : σ
  feed : σ → Op → σ
  read : σ → Nat → List UInt8
  digest : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D → List UInt8

/-- The transcript oracle as an `FSHash`, for its round and tracking lemmas. It digests no
accumulator. -/
def LaneHash.toFS {D : ℕ} (xof : LaneHash q r D κ ℓ₀ ℓ₁ s ℓ₂ t) : FSHash q r D 0 0 0 0 :=
  ⟨xof.σ, xof.start, xof.feed, xof.read, fun _ => []⟩

/-- What the stacked step absorbs before its first challenge, for a CCS of state width `w`. -/
structure LaneStatement (q r D κ ℓ₀ ℓ₁ s ℓ₂ t w : ℕ) where
  /-- The digest of the public parameters: 4 field elements as 8-byte little-endian words. -/
  pp : List UInt8
  /-- The number of folds the input accumulator has taken. -/
  index : Nat
  /-- The accumulator `(cm, r, r'_lo, λ⃗, μ, Ŷ, β, e, u)`. -/
  acc : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D
  /-- The fresh commitment. -/
  fresh : Fin κ → RqC q D
  /-- The public state `x = (s_in, s_out)`: `2w` elements, the input state first. -/
  state : Fin (w + w) → Fin q

/-- The statement's absorbs, DR-008's: `pgl/pp`, `pgl/index`, `acc/digest` and `fresh/cm`, then,
only when `w > 0`, the public state as `2w` canonical 8-byte words (`pgl/state`). -/
def laneStatementAbsorbs {D w : ℕ}
    (dig : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D → List UInt8)
    (st : LaneStatement q r D κ ℓ₀ ℓ₁ s ℓ₂ t w) : List (String × List UInt8) :=
  [("pgl/pp", st.pp), ("pgl/index", wordBytes 8 st.index), ("acc/digest", dig st.acc),
    ("fresh/cm", RqC.encodeVec st.fresh)] ++
  if w = 0 then []
  else [("pgl/state", encodeFn (fun a : Fin q => wordBytes 8 a.val) (w + w) st.state)]

/-- The transcript of the statement. -/
def laneStatementTranscript {D w : ℕ}
    (dig : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D → List UInt8)
    (st : LaneStatement q r D κ ℓ₀ ℓ₁ s ℓ₂ t w) : Transcript :=
  (laneStatementAbsorbs dig st).foldl (fun tr x => Transcript.absorb tr x.1 x.2) []

/-! ## The challenges -/

/-- The challenges of the stacked step with statement `st` and proof `π`, each read from the
transcript before it (DR-027, section 7). -/
def laneChallenges {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ :=
  let H := xof.toFS.oracle
  let (αb, tr₁) := (laneStatementTranscript xof.digest st).squeeze H "sum/alpha" kindE
    (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁))
  let (βb, tr₂) := tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀)
  let (γb, tr₃) := tr₂.squeeze H "sum/gamma" kindE 1 16
  let (rs, tr₄) := scRounds (r := r) H "sum/round" "sum/r" tr₃ π.roundBytes
  let (lamb, tr₅) := (tr₄.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda" kindE ℓ₂
    (16 * ℓ₂)
  let (σb, tr₆) := (tr₅.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
    (8 * 5)
  let (δb, tr₇) := tr₆.squeeze H "fold/delta" kindC 1 (8 * 5)
  let (αFb, tr₈) := (tr₇.absorb "fold/F" (RqC.encodeVec π.F)).squeeze H "fold/alpha" kindC 1
    (8 * 5)
  let (cb, _) := tr₈.squeeze H "fold/c" kindC 1 (8 * 5)
  { α := sampleEs q r (ℓ₀ + ℓ₁) αb, βlo := sampleEs q r ℓ₀ βb, γ := sampleE q r γb,
    ρ := fun i => rs.getD i.val 0, lam := sampleEs q r ℓ₂ lamb, σ := sampleChallenge q N σb,
    δ := sampleChallenge q N δb, αF := sampleChallenge q N αFb, c := sampleChallenge q N cb }

/-- `laneChallenges`, hashing the transcript as it grows. -/
def laneChallengesS {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ :=
  let X := xof.toFS
  let s₀ := (laneStatementAbsorbs xof.digest st).foldl (fun z x => X.sAbsorb z x.1 x.2) X.start
  let (αb, s₁) := X.sSqueeze s₀ "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁))
  let (βb, s₂) := X.sSqueeze s₁ "sum/beta" kindE ℓ₀ (16 * ℓ₀)
  let (γb, s₃) := X.sSqueeze s₂ "sum/gamma" kindE 1 16
  let (rs, s₄) := scRoundsS (r := r) X "sum/round" "sum/r" s₃ π.roundBytes
  let (lamb, s₅) := X.sSqueeze (X.sAbsorb s₄ "sum/values" π.valueBytes) "sum/lambda" kindE ℓ₂
    (16 * ℓ₂)
  let (σb, s₆) := X.sSqueeze (X.sAbsorb s₅ "sum/claims" π.claimBytes) "fold/sigma" kindC 1
    (8 * 5)
  let (δb, s₇) := X.sSqueeze s₆ "fold/delta" kindC 1 (8 * 5)
  let (αFb, s₈) := X.sSqueeze (X.sAbsorb s₇ "fold/F" (RqC.encodeVec π.F)) "fold/alpha" kindC 1
    (8 * 5)
  let (cb, _) := X.sSqueeze s₈ "fold/c" kindC 1 (8 * 5)
  { α := sampleEs q r (ℓ₀ + ℓ₁) αb, βlo := sampleEs q r ℓ₀ βb, γ := sampleE q r γb,
    ρ := fun i => rs.getD i.val 0, lam := sampleEs q r ℓ₂ lamb, σ := sampleChallenge q N σb,
    δ := sampleChallenge q N δb, αF := sampleChallenge q N αFb, c := sampleChallenge q N cb }

omit [NeZero q] in
theorem laneStatementTranscript_track {D w : ℕ} (xof : LaneHash q r D κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r D κ ℓ₀ ℓ₁ s ℓ₂ t w) :
    (laneStatementAbsorbs xof.digest st).foldl (fun z x => xof.toFS.sAbsorb z x.1 x.2)
        xof.toFS.start = xof.toFS.track (laneStatementTranscript xof.digest st) := by
  rw [laneStatementTranscript, show xof.toFS.start = xof.toFS.track [] from rfl,
    FSHash.foldl_sAbsorb_track]

theorem laneChallengesS_eq {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    laneChallengesS xof st π = laneChallenges xof st π := by
  set H := xof.toFS.oracle
  obtain ⟨αb, tr₁, h1⟩ : ∃ a tr, (laneStatementTranscript xof.digest st).squeeze H
      "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁)) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨βb, tr₂, h2⟩ : ∃ a tr, tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨γb, tr₃, h3⟩ : ∃ a tr, tr₂.squeeze H "sum/gamma" kindE 1 16 = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨rs, tr₄, h4⟩ : ∃ (rs : List (Fq2 q r)) (tr : Transcript),
      scRounds (q := q) (r := r) H "sum/round" "sum/r" tr₃ π.roundBytes = (rs, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨lamb, tr₅, h5⟩ : ∃ a tr, (tr₄.absorb "sum/values" π.valueBytes).squeeze H
      "sum/lambda" kindE ℓ₂ (16 * ℓ₂) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨σb, tr₆, h6⟩ : ∃ a tr, (tr₅.absorb "sum/claims" π.claimBytes).squeeze H
      "fold/sigma" kindC 1 (8 * 5) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨δb, tr₇, h7⟩ : ∃ a tr, tr₆.squeeze H "fold/delta" kindC 1 (8 * 5) = (a, tr) :=
    ⟨_, _, rfl⟩
  obtain ⟨αFb, tr₈, h8⟩ : ∃ a tr, (tr₇.absorb "fold/F" (RqC.encodeVec π.F)).squeeze H
      "fold/alpha" kindC 1 (8 * 5) = (a, tr) := ⟨_, _, rfl⟩
  obtain ⟨cb, tr₉, h9⟩ : ∃ a tr, tr₈.squeeze H "fold/c" kindC 1 (8 * 5) = (a, tr) :=
    ⟨_, _, rfl⟩
  have h4s := scRoundsS_track (r := r) xof.toFS "sum/round" "sum/r" tr₃ π.roundBytes
  rw [h4] at h4s
  simp only [laneChallengesS, laneChallenges, laneStatementTranscript_track,
    FSHash.sSqueeze_track, FSHash.sAbsorb_track, H, h1, h2, h3, h4s, h4, h5, h6, h7, h8, h9]

@[csimp] theorem laneChallenges_eq_laneChallengesS :
    @laneChallenges = @laneChallengesS := by
  funext q r N κ ℓ₀ ℓ₁ s ℓ₂ t _ kh J w xof st π
  exact (laneChallengesS_eq xof st π).symm

/-! ## The verifier -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- The verifier's output in generator form: DR-001's folded instance on the input
`(cm_0, Ŷ_0, σ⃗, 0, u_0)` and `(cm_1, Ŷ_1)` at `(δ, α_f, c)`, with `F` and no `g`; the carried point
`r'_hi`; and the generators of the output multipliers, `r'_lo`, `λ⃗` and the weights
`μ_0 = laneWt0C` and `K = laneWtKC` of the input's linear equation at `(β_lo, ρ)`, all computed from
the challenges. -/
def laneOut {kh J w : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (ch : StackChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) (π : StackProof q r N ℓ₀ ℓ₁ kh kh J t) :
    LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  let o := execVerifier 1 (pointFoldInput t st.acc.cm st.fresh st.acc.u π.Y0 π.Y1 ch.σ) ch.δ
    ch.αF π.F Fin.elim0 ch.c
  withTab₂ (laneWtKC idx (laneToLinC idx bits st.acc) ch.βlo ch.ρ) fun K =>
  ⟨o.cm, ch.ρ, ch.lam, laneWt0C idx (laneToLinC idx bits st.acc) ch.βlo ch.ρ, K, o.x, o.β, o.e,
    o.u⟩

/-- The non-interactive verifier with its reason to reject (DR-027, DR-014): reject a fold index
of `L` or more, a proof of another length than `stackProofLen` and any proof that does not decode,
derive the challenges, run the stacked front end's check with the statement's public state, and
output the folded instance in generator form with the fold index plus one. -/
def laneFsCheck (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8) :
    Except RejectReason (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :=
  if L ≤ st.index then .error .indexAtCap else
  if bs.length ≠ stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t then
    .error .length else
  match decodeStackProof (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
      bs with
  | none => .error .nonCanonical
  | some π =>
    let ch := laneChallenges xof st π
    if laneHolds idx bits b cs st.state st.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0
        π.Y1 π.Y0 then
      .ok (laneOut idx bits st ch π, st.index + 1)
    else .error .finalCheck

/-- The non-interactive verifier's output: `laneFsCheck`'s, when it accepts. -/
def laneFsVerify (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8) :
    Option (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :=
  (laneFsCheck xof cs b L idx bits st bs).toOption

/-! ## The prover -/

/-- The stacked prover that `P` is for the input accumulator `a`: the values of the readings
`readCfC` with the vectors `laneCfC` of the input's linear equation, and the claims
stacked with those vectors (`stackClaimC`). -/
def StackClaimsProverC.toLaneC (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    StackProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t :=
  let C := fun (βlo : Fin ℓ₀ → Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) =>
    laneCfC idx (laneToLinC idx bits a) βlo ρ
  { sc := P.sc
    v1 := fun α βlo γ ρ k => readCfC (C βlo ρ k) (claimOf (P.fresh α βlo γ ρ))
    v0 := fun α βlo γ ρ k => readCfC (C βlo ρ k) (claimOf (P.acc α βlo γ ρ))
    Y1 := fun α βlo γ ρ lam => stackClaimC bits (C βlo ρ) lam (claimOf (P.fresh α βlo γ ρ))
    Y0 := fun α βlo γ ρ lam => stackClaimC bits (C βlo ρ) lam (claimOf (P.acc α βlo γ ρ))
    F := P.F }

/-- The honest prover by its claims: DR-015's sum-check prover and true claims at `r'_hi` for the
input's linear equation `laneToLinC` (`laneScC`, `laneValC`), and `F = 0`. The openings are
tabulated once (`withTab`), so the claims read values, not closures that recompute them. -/
def laneHonestClaimsC (b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N) :
    StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t :=
  let Lin := laneToLinC idx bits a
  withTab w0 fun w0 => withTab w1 fun w1 =>
  ⟨laneScC b L idx cs x Lin w0 w1, fun _ _ _ ρ => laneValC L cs ρ 1 w1,
    fun _ _ _ ρ => laneValC L cs ρ Lin.u w0, fun _ _ _ _ => 0⟩

/-- The non-interactive prover's proof. The challenges, the claims, the weights, the values, the
multipliers and the stacked claims are each computed once (`withTab`, `withTab₂`), and the values
and the stacked claims are read from the claims' table. -/
def laneFsProof {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t) :
    StackProof q r N ℓ₀ ℓ₁ (mergedKh b deg) (mergedKh b deg) (s + 2) t :=
  let H := xof.toFS.oracle
  let (αb, tr₁) := (laneStatementTranscript xof.digest st).squeeze H "sum/alpha" kindE
    (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁))
  withTab (sampleEs q r (ℓ₀ + ℓ₁) αb) fun α =>
  let (βb, tr₂) := tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀)
  withTab (sampleEs q r ℓ₀ βb) fun βlo =>
  let (γb, tr₃) := tr₂.squeeze H "sum/gamma" kindE 1 16
  let γ := sampleE q r γb
  let SC := (P.sc α βlo γ).run
  let (rs, tr₄) := scRoundsProve H "sum/round" "sum/r" (laneDeg (ℓ₀ + ℓ₁) b deg) SC (ℓ₀ + ℓ₁)
    tr₃ []
  withTab (fun i : Fin (ℓ₀ + ℓ₁) => rs.getD i.val 0) fun ρ =>
  withTab (P.fresh α βlo γ ρ) fun fr =>
  withTab (P.acc α βlo γ ρ) fun ac =>
  withTab₂ (laneWtKC idx (laneToLinC idx bits st.acc) βlo ρ) fun K =>
  let C := laneCfOfC idx (fun j => ρ (Fin.castAdd ℓ₁ j))
    (laneWt0C idx (laneToLinC idx bits st.acc) βlo ρ) K
  withTab (fun k => readCfC (C k) (claimOf fr)) fun v1 =>
  withTab (fun k => readCfC (C k) (claimOf ac)) fun v0 =>
  let (lamb, tr₅) := (tr₄.absorb "sum/values" (encodeRound v1 ++ encodeRound v0)).squeeze H
    "sum/lambda" kindE ℓ₂ (16 * ℓ₂)
  let lam := sampleEs q r ℓ₂ lamb
  withTab₂ (stackCfC bits C lam) fun G =>
  withTab (∑ l, mulCoordC (G l) (claimOf fr l)) fun Y1 =>
  withTab (∑ l, mulCoordC (G l) (claimOf ac l)) fun Y0 =>
  let (σb, tr₆) := (tr₅.absorb "sum/claims" (RqC.encodeVec Y1 ++ RqC.encodeVec Y0)).squeeze H
    "fold/sigma" kindC 1 (8 * 5)
  let (δb, _) := tr₆.squeeze H "fold/delta" kindC 1 (8 * 5)
  withTab (P.F ((α, βlo, γ, ρ), lam) (sampleChallenge q N σb) (sampleChallenge q N δb)) fun F =>
  withTabBy (fun j => SC.msgs ρ (Fin.castAdd ℓ₁ j)) (compress (mergedKh b deg)) fun lo =>
  withTabBy (fun j => SC.msgs ρ (Fin.natAdd ℓ₀ j)) (compress (mergedKh b deg)) fun hi =>
  ⟨lo, hi, v1, v0, Y1, Y0, F⟩

/-- The non-interactive prover: the bytes of `laneFsProof`. -/
def laneFsProve {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (P : StackClaimsProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ((s + 1) * 2) t) : List UInt8 :=
  encodeStackProof (laneFsProof xof b deg idx bits st P)

/-! ## DR-008's hashes -/

/-- The stacked accumulator's bytes: `cm`, `r`, the generators `r'_lo`, `λ⃗` and `μ`, `Ŷ`, `β`, `e`,
`u`. -/
def laneAccBytes {D : ℕ} (acc : LaneAccC (RqC q D) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t D) : List UInt8 :=
  RqC.encodeVec acc.cm ++ encodeFn encodeFq2 (ℓ₀ + ℓ₁) acc.r ++ encodeFn encodeFq2 ℓ₂ acc.lam ++
    encodeFq2 acc.μ0 ++ encodeFn (encodeFn encodeFq2 D) s acc.K ++ RqC.encodeVec acc.Y ++
    RqC.encodeVec acc.β ++ RqC.encode acc.e ++ RqC.encode acc.u

/-- The stacked accumulator digest's I/O pattern:
`(κ + 2 + t + 2) D + 2ℓ₁ + 2(ℓ₀ + ℓ₂ + s + 1)` elements, then 4. -/
def laneAccPattern (D κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) : List Op :=
  [Duplex.absorbPattern "acc/instance"
      ((κ + 2 + t + 2) * D + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1) + 2 * (s * D)),
    Duplex.squeezePattern "acc/digest" kindF 4]

/-- DR-008's hashes for the stacked step with parameter words `params`: the duplex `S` with the
stacked step's tag as the oracle, and 4 elements of the duplex with the stacked digest's tag as the
accumulator digest. -/
def laneHash (S : Duplex.Sponge q) (params : List Nat) (D κ ℓ₀ ℓ₁ kh s ℓ₂ t w : ℕ) :
    LaneHash q r D κ ℓ₀ ℓ₁ s ℓ₂ t where
  σ := Duplex.State q × List (Fin q)
  start := (Duplex.init (Duplex.tag domainLabel params
    (stackStepPattern D κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w)), [])
  feed := Duplex.step S
  read st len := (Duplex.bytesOfElems st.2).take len
  digest acc := Duplex.bytesOfElems (Duplex.hash (q := q) S
    (Duplex.tag accDomainLabel params (laneAccPattern D κ ℓ₀ ℓ₁ s ℓ₂ t))
    (Duplex.elemsOfBytes (laneAccBytes acc)) 4)

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- `stackHash`'s oracle is DR-008's duplex oracle with the stacked step's tag. -/
theorem laneHash_oracle (S : Duplex.Sponge q) (params : List Nat)
    (D κ ℓ₀ ℓ₁ kh s ℓ₂ t w : ℕ) :
    (laneHash (q := q) (r := r) S params D κ ℓ₀ ℓ₁ kh s ℓ₂ t w).toFS.oracle =
      Duplex.oracle (q := q) S
        (Duplex.tag domainLabel params (stackStepPattern D κ ℓ₀ ℓ₁ kh kh (s + 2) ℓ₂ t w)) :=
  rfl

end ProtogaLattice.Exec
