import ProtogaLattice.Implementation.Folding.Lane.Computation.Run
import ProtogaLattice.Implementation.Folding.Boot.Computation.Repair
import ProtogaLattice.Spec.Folding.Lane.RefreshStep

/-!
# The refresh step on the lane cube, non-interactive: the transcript, the proof and the verifier

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, on DR-030's lane cube
and DR-008's transcript, as the light step's `Implementation.Folding.Lane.Computation.Step`. The
spec is `Spec.Folding.Lane.RefreshStep` (`LaneRefreshStepAccepts`) at a radix `d` with `K`
children; `Implementation.Folding.Lane.Computation.RefreshStepSpec` ties this module to it.

* The statement and the hashes are the light step's `LaneStatement` and `LaneHash`: `pp`, the fold
  index, the parent accumulator through its digest, the fresh commitment and the public state.
* `LaneRefreshProof` holds, in transcript order: the `K` children's commitments; the sum-check's
  rounds of `max(2b, deg + 1)` elements of `E`; the fresh input's `s + 2` values, then each
  child's; the fresh input's claim, then each child's, two ring elements each; and the fold's
  `F_1, …, F_t`. It has a fixed length (`laneRefreshProofLen`) and canonical words
  (`encodeLaneRefreshProof`, `decodeLaneRefreshProof`).
* `laneRefreshChallenges` reads, after the statement and the children's commitments
  (`refresh/children`): `α`, `β_lo`, `θ` (`sum/theta`), `γ`, each round's challenge, `λ⃗` after the
  values, `σ` and `δ` after the claims, `α_f` after `F`, and the vector `c ∈ C^{K+1}` (`fold/c`),
  each coordinate by DR-023's decoder on its own five words (`sampleChallenges`).
* `laneRefreshFsCheck` is the verifier with its reason to reject (`LaneRefreshReject`): the fold
  index, the length, the encoding, `∑_j d^j cm_j = cm`, then the front end's check
  `laneRefreshHolds`. It outputs `laneRefreshOut`: the fold of the fresh instance and the children
  at `(δ, α_f, c)` onto the zero accumulator, in generator form.
* `laneRefreshFsProof` is the prover from an executable front-end prover
  (`LaneRefreshProverC`); `laneRefreshHonestC` is the honest one, on the fresh witness and the
  children, with the sum-check prover of `Q_R` (`laneRefreshScC`) and `F = 0`.
* `laneRefreshHonestStep` splits the accumulator's witness into `K` balanced digits at the radix
  `d` (`RqC.vecSubDigits`), proves, and returns the next state with the witness `∑_i c_i w_i`.
* `laneRefreshHash` is DR-008's sponge under the domain `refreshDomainLabel` and the refresh
  step's own I/O pattern (`laneRefreshStepPattern`), with the light step's accumulator digest.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t K : ℕ} [NeZero q]

/-! ## The proof -/

/-- The refresh step's proof: the children's commitments, the sum-check's messages, the values of
the fresh input and of each child, their claims, and the fold's `F`. -/
structure LaneRefreshProof (q r D κ ℓ₀ ℓ₁ kh J t K : ℕ) where
  cms : Fin K → Fin κ → RqC q D
  lo : Fin ℓ₀ → Fin kh → Fq2 q r
  hi : Fin ℓ₁ → Fin kh → Fq2 q r
  vf : Fin J → Fq2 q r
  vc : Fin K → Fin J → Fq2 q r
  Yf : Fin 2 → RqC q D
  Yc : Fin K → Fin 2 → RqC q D
  F : Fin t → RqC q D

namespace LaneRefreshProof

variable {D kh J : ℕ}

/-- The round messages as lists, the coefficient rounds first. -/
def msgs (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r) :=
  Fin.append (fun j => List.ofFn (π.lo j)) fun j => List.ofFn (π.hi j)

/-- The children's commitments' bytes, child `0` first. -/
def childBytes (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) : List UInt8 :=
  encodeFn RqC.encodeVec K π.cms

/-- The round messages' bytes, as the transcript absorbs them. -/
def roundBytes (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) : List (List UInt8) :=
  List.ofFn (fun j => encodeRound (π.lo j)) ++ List.ofFn fun j => encodeRound (π.hi j)

/-- The values' bytes: the fresh input's, then each child's. -/
def valueBytes (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) : List UInt8 :=
  encodeRound π.vf ++ encodeFn encodeRound K π.vc

/-- The claims' bytes: the fresh input's, then each child's. -/
def claimBytes (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) : List UInt8 :=
  RqC.encodeVec π.Yf ++ encodeFn RqC.encodeVec K π.Yc

end LaneRefreshProof

/-- The proof's bytes: the children's commitments, the rounds, the values, the claims and `F`, in
transcript order. -/
def encodeLaneRefreshProof {D kh J : ℕ} (π : LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :
    List UInt8 :=
  encodeFn RqC.encodeVec K π.cms ++ (encodeFn encodeRound ℓ₀ π.lo ++ (encodeFn encodeRound ℓ₁ π.hi ++
    (encodeRound π.vf ++ (encodeFn encodeRound K π.vc ++ (RqC.encodeVec π.Yf ++
      (encodeFn RqC.encodeVec K π.Yc ++ RqC.encodeVec π.F))))))

/-- The proof's length in bytes: `16` per element of `E` and `8 D` per ring element. -/
def laneRefreshProofLen (D κ ℓ₀ ℓ₁ kh J t K : ℕ) : ℕ :=
  K * (κ * (8 * D)) + (ℓ₀ * (kh * 16) + (ℓ₁ * (kh * 16) + (J * 16 + (K * (J * 16) +
    (2 * (8 * D) + (K * (2 * (8 * D)) + t * (8 * D)))))))

/-- The proof with bytes `bs`, if `bs` has `laneRefreshProofLen` bytes and every word is
canonical. -/
def decodeLaneRefreshProof (D κ ℓ₀ ℓ₁ kh J t K : ℕ) (bs : List UInt8) :
    Option (LaneRefreshProof q r D κ ℓ₀ ℓ₁ kh J t K) :=
  if bs.length ≠ laneRefreshProofLen D κ ℓ₀ ℓ₁ kh J t K then none else
  (decodePair (K * (κ * (8 * D))) (decodeFn (κ * (8 * D)) (RqC.decodeVec κ) K)
    (decodePair (ℓ₀ * (kh * 16)) (decodeFn (kh * 16) (decodeFn 16 decodeFq2 kh) ℓ₀)
      (decodePair (ℓ₁ * (kh * 16)) (decodeFn (kh * 16) (decodeFn 16 decodeFq2 kh) ℓ₁)
        (decodePair (J * 16) (decodeFn 16 decodeFq2 J)
          (decodePair (K * (J * 16)) (decodeFn (J * 16) (decodeFn 16 decodeFq2 J) K)
            (decodePair (2 * (8 * D)) (RqC.decodeVec 2)
              (decodePair (K * (2 * (8 * D))) (decodeFn (2 * (8 * D)) (RqC.decodeVec 2) K)
                (RqC.decodeVec t))))))) bs).map
    fun p => ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1,
      p.2.2.2.2.2.2.2⟩

/-! ## The challenges -/

/-- The refresh step's challenges: the front end's `α`, `β_lo`, `θ`, `γ`, the sum-check's point
`ρ` and `λ⃗`, then the fold's `σ`, `δ`, `α_f` and the vector `c ∈ C^{K+1}`. -/
structure LaneRefreshChallenges (q r D ℓ₀ ℓ ℓ₂ K : ℕ) where
  α : Fin ℓ → Fq2 q r
  βlo : Fin ℓ₀ → Fq2 q r
  θ : Fq2 q r
  γ : Fq2 q r
  ρ : Fin ℓ → Fq2 q r
  lam : Fin ℓ₂ → Fq2 q r
  σ : RqC q D
  δ : RqC q D
  αF : RqC q D
  c : Fin (K + 1) → RqC q D

/-- `n` challenges of `C` from `40 n` bytes, each by DR-023's decoder `sampleChallenge` on its own
five 8-byte words. -/
def sampleChallenges (q N : ℕ) [NeZero q] (n : ℕ) (bs : List UInt8) : Fin n → RqC q N :=
  fun i => sampleChallenge q N ((bs.drop (8 * 5 * i.val)).take (8 * 5))

/-- The challenges of the refresh step with statement `st` and proof `π`, each read from the
transcript before it: the statement's absorbs, the children's commitments, `α`, `β_lo`, `θ`, `γ`,
the rounds, the values, `λ⃗`, the claims, `σ`, `δ`, `F`, `α_f` and `c`. -/
def laneRefreshChallenges {kh J w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh J t K) :
    LaneRefreshChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K :=
  let H := xof.toFS.oracle
  let (αb, tr₁) := ((laneStatementTranscript xof.digest st).absorb "refresh/children"
    π.childBytes).squeeze H "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁))
  let (βb, tr₂) := tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀)
  let (θb, tr₃) := tr₂.squeeze H "sum/theta" kindE 1 16
  let (γb, tr₄) := tr₃.squeeze H "sum/gamma" kindE 1 16
  let (rs, tr₅) := scRounds (r := r) H "sum/round" "sum/r" tr₄ π.roundBytes
  let (lamb, tr₆) := (tr₅.absorb "sum/values" π.valueBytes).squeeze H "sum/lambda" kindE ℓ₂
    (16 * ℓ₂)
  let (σb, tr₇) := (tr₆.absorb "sum/claims" π.claimBytes).squeeze H "fold/sigma" kindC 1
    (8 * 5)
  let (δb, tr₈) := tr₇.squeeze H "fold/delta" kindC 1 (8 * 5)
  let (αFb, tr₉) := (tr₈.absorb "fold/F" (RqC.encodeVec π.F)).squeeze H "fold/alpha" kindC 1
    (8 * 5)
  let (cb, _) := tr₉.squeeze H "fold/c" kindC (K + 1) (8 * 5 * (K + 1))
  { α := sampleEs q r (ℓ₀ + ℓ₁) αb, βlo := sampleEs q r ℓ₀ βb, θ := sampleE q r θb,
    γ := sampleE q r γb, ρ := fun i => rs.getD i.val 0, lam := sampleEs q r ℓ₂ lamb,
    σ := sampleChallenge q N σb, δ := sampleChallenge q N δb, αF := sampleChallenge q N αFb,
    c := sampleChallenges q N (K + 1) cb }

/-! ## The verifier -/

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- The final check on the values `v_f` of the fresh input's readings and `v_j` of child `j`'s:
`laneFinalVC` on `v_{f,0}, …, v_{f,s}` and the parent's last reading `∑_j d^j v_{j,s+1}`, plus
`θ eq(ρ, α) ∑_j θ^j NC(v_{j,0})`. -/
def laneRefreshFinalVC (d b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (θ γ : Fq2 q r)
    (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (vf : Fin (s + 2) → Fq2 q r)
    (vc : Fin K → Fin (s + 2) → Fq2 q r) : Fq2 q r :=
  laneFinalVC b cs x α γ ρ (fun l => vf l.castSucc)
      (∑ j : Fin K, (d : Fq2 q r) ^ (j : ℕ) * vc j (Fin.last _)) +
    θ * (eqVal α ρ * ncTheta b θ fun j => vc j (0 : Fin (s + 1)).castSucc)

/-- The front end's check on the messages `ms`, the values and the claims at the challenges
`(α, β_lo, θ, γ, ρ, λ⃗)`, for the input accumulator `a`: the claims run from `γ² v_acc`, the last
one is `laneRefreshFinalVC`, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for the fresh input and
every child. -/
def laneRefreshHolds (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (d b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (θ γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (lam : Fin ℓ₂ → Fq2 q r) (ms : Fin (ℓ₀ + ℓ₁) → List (Fq2 q r)) (vf : Fin (s + 2) → Fq2 q r)
    (vc : Fin K → Fin (s + 2) → Fq2 q r) (Yf : Fin 2 → RqC q N) (Yc : Fin K → Fin 2 → RqC q N) :
    Bool :=
  decide (roundClaim ms ρ (γ ^ 2 * vAccLC idx βlo (laneToLinC idx bits a).c0) (ℓ₀ + ℓ₁) le_rfl =
      laneRefreshFinalVC d b cs x α θ γ ρ vf vc) &&
    decide (ctRC Yf = ∑ k, eqVal lam (cube (bits k)) * vf k) &&
    (List.finRange K).all fun j => decide (ctRC (Yc j) = ∑ k, eqVal lam (cube (bits k)) * vc j k)

/-- The verifier's output in generator form: DR-001's folded instance at `(δ, α_f, c)` of the
fresh instance `(cm_f, (1, Ŷ_f))` and the children `(cm_j, (u_j, Ŷ_j))` onto the zero accumulator
`(0, 0, σ⃗, 0)`, with `F` and no `G`, read with the slack `∑_i c_i u_i`; the carried point `ρ`; and
the generators `λ⃗`, `μ_0 = laneWt0C` and `K = laneWtKC` of the input's linear equation at
`(β_lo, ρ)`. -/
def laneRefreshOut {kh J w : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (ch : LaneRefreshChallenges q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (π : LaneRefreshProof q r N κ ℓ₀ ℓ₁ kh J t K) :
    LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  withTab₂ (laneWtKC idx (laneToLinC idx bits st.acc) ch.βlo ch.ρ) fun Kw =>
  ⟨∑ i, ch.c i • (Fin.cons st.fresh π.cms : Fin (K + 1) → Fin κ → RqC q N) i, ch.ρ, ch.lam,
    laneWt0C idx (laneToLinC idx bits st.acc) ch.βlo ch.ρ, Kw,
    ∑ i, ch.c i • (Fin.cons π.Yf π.Yc : Fin (K + 1) → Fin 2 → RqC q N) i,
    fun l => ch.σ ^ 2 ^ (l : ℕ) + ch.αF * ch.δ ^ 2 ^ (l : ℕ),
    ∑ i : Fin t, π.F i * ch.αF ^ ((i : ℕ) + 1), ∑ i, ch.c i * refreshSlacks st.acc.u i⟩

/-- Why the verifier rejects a refresh step, in the order it checks: the fold index is `L` or
more, the proof does not have `laneRefreshProofLen` bytes, a word is not canonical, the children's
commitments do not recombine to the accumulator's, or the sum-check's final check or a claim's
constant term fails. -/
inductive LaneRefreshReject
  | indexAtCap
  | length
  | nonCanonical
  | recombination
  | finalCheck
  deriving DecidableEq, Repr

/-- The non-interactive verifier with its reason to reject: reject a fold index of `L` or more, a
proof of another length than `laneRefreshProofLen` and any proof that does not decode, check
`∑_j d^j cm_j = cm`, derive the challenges, run the front end's check with the statement's public
state, and output the folded instance in generator form with the fold index plus one. -/
def laneRefreshFsCheck (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) :
    Except LaneRefreshReject (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :=
  if L ≤ st.index then .error .indexAtCap else
  if bs.length ≠ laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K then
    .error .length else
  match decodeLaneRefreshProof (r := r) N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs with
  | none => .error .nonCanonical
  | some π =>
    if recomb d π.cms ≠ st.acc.cm then .error .recombination else
    let ch := laneRefreshChallenges xof st π
    if laneRefreshHolds idx bits d b cs st.state st.acc ch.α ch.βlo ch.θ ch.γ ch.ρ ch.lam π.msgs
        π.vf π.vc π.Yf π.Yc then
      .ok (laneRefreshOut idx bits st ch π, st.index + 1)
    else .error .finalCheck

/-- The non-interactive verifier's output: `laneRefreshFsCheck`'s, when it accepts. -/
def laneRefreshFsVerify (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) : Option (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ) :=
  (laneRefreshFsCheck xof cs d K b L idx bits st bs).toOption

/-! ## The prover -/

/-- An executable prover for the refresh's front end and fold: the sum-check's messages after
`(α, β_lo, θ, γ)`, the values of the fresh input's `J` readings and of each child's after the
sum-check's point, the claims after `λ⃗`, and the fold's `F_1, …, F_t` after the path, `σ` and
`δ`. -/
structure LaneRefreshProverC (q r N ℓ₀ ℓ ℓ₂ J t K : ℕ) where
  sc : (Fin ℓ → Fq2 q r) → (Fin ℓ₀ → Fq2 q r) → Fq2 q r → Fq2 q r → SumcheckBox (Fq2 q r) ℓ
  vf : RefreshFrontPath (Fq2 q r) ℓ₀ ℓ → Fin J → Fq2 q r
  vc : RefreshFrontPath (Fq2 q r) ℓ₀ ℓ → Fin K → Fin J → Fq2 q r
  Yf : RefreshPath (Fq2 q r) ℓ₀ ℓ ℓ₂ → Fin 2 → RqC q N
  Yc : RefreshPath (Fq2 q r) ℓ₀ ℓ ℓ₂ → Fin K → Fin 2 → RqC q N
  F : RefreshPath (Fq2 q r) ℓ₀ ℓ ℓ₂ → RqC q N → RqC q N → Fin t → RqC q N

/-- The sum-check prover of DR-020's `Q_R` for the linear equation `Lin`, the fresh witness `w_f`
and the children `w_j`: `laneVPoly` on the parent `∑_j d^j w_j` and `w_f`, plus
`θ eq(X, α) ∑_j θ^j NC(w̃_j(X))` on the children's coefficient tables. -/
def laneRefreshScC (d b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (Lin : AccLin (RqC q N) (Fq2 q r) (ℓ₀ + ℓ₁) ((s + 1) * 2)) (wf : Fin (2 ^ ℓ₁) → RqC q N)
    (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r)
    (βlo : Fin ℓ₀ → Fq2 q r) (θ γ : Fq2 q r) : SumcheckBox (Fq2 q r) (ℓ₀ + ℓ₁) :=
  withTab (recomb d ws) fun w0 =>
  withTab₂ (fun l => L.rowValC (privCCS cs) l Lin.u w0) fun rows =>
  withTab₂ (laneVK idx Lin βlo) fun Kt =>
  ⟨#[], VPoly.prover (.add
    (laneVPoly b cs (cfTab idx (binEquiv ℓ₁) wf) (fun l => mulVecTab cs l (pubZC L cs x wf))
      (fun a => kVecP idx (Lin.ω (finProdFinEquiv (0, a))) βlo)
      (eCoordC (eqVec fun k => Lin.r (Fin.natAdd ℓ₀ k))) (cfTab idx (binEquiv ℓ₁) w0)
      (eCoordC (eqVec Lin.r)) (laneVTab Kt rows) α γ)
    (.mul (.const θ) (ncVPoly b α θ fun j => cfTab idx (binEquiv ℓ₁) (ws j))))⟩

/-- The honest prover on the fresh witness `w_f` and the children `w_j` with the public values
`x`: the sum-check prover `laneRefreshScC` for the input's linear equation `laneToLinC`, the
readings of the true claims with the vectors `laneCfC`, child `j`'s at its slack, the true claims
stacked with those vectors, and `F = 0`. -/
def laneRefreshHonestC (d b : ℕ) (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (wf : Fin (2 ^ ℓ₁) → RqC q N) (ws : Fin K → Fin (2 ^ ℓ₁) → RqC q N) :
    LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K :=
  let Lin := laneToLinC idx bits a
  { sc := laneRefreshScC d b L idx cs x Lin wf ws
    vf := fun ρ k => readCfC (laneCfC idx Lin ρ.2.1 ρ.2.2.2.2 k)
      (claimOf (laneValC L cs ρ.2.2.2.2 1 wf))
    vc := fun ρ j k => readCfC (laneCfC idx Lin ρ.2.1 ρ.2.2.2.2 k)
      (claimOf (laneValC L cs ρ.2.2.2.2 (childSlack Lin.u j) (ws j)))
    Yf := fun π => stackClaimC bits (laneCfC idx Lin π.1.2.1 π.1.2.2.2.2) π.2
      (claimOf (laneValC L cs π.1.2.2.2.2 1 wf))
    Yc := fun π j => stackClaimC bits (laneCfC idx Lin π.1.2.1 π.1.2.2.2.2) π.2
      (claimOf (laneValC L cs π.1.2.2.2.2 (childSlack Lin.u j) (ws j)))
    F := fun _ _ _ _ => 0 }

/-- The non-interactive prover's proof for the children's commitments `cms` and the prover `P`.
The challenges, the values and the claims are each computed once (`withTab`, `withTab₂`). -/
def laneRefreshFsProof {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (cms : Fin K → Fin κ → RqC q N)
    (P : LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K) :
    LaneRefreshProof q r N κ ℓ₀ ℓ₁ (mergedKh b deg) (s + 2) t K :=
  let H := xof.toFS.oracle
  let (αb, tr₁) := ((laneStatementTranscript xof.digest st).absorb "refresh/children"
    (encodeFn RqC.encodeVec K cms)).squeeze H "sum/alpha" kindE (ℓ₀ + ℓ₁) (16 * (ℓ₀ + ℓ₁))
  withTab (sampleEs q r (ℓ₀ + ℓ₁) αb) fun α =>
  let (βb, tr₂) := tr₁.squeeze H "sum/beta" kindE ℓ₀ (16 * ℓ₀)
  withTab (sampleEs q r ℓ₀ βb) fun βlo =>
  let (θb, tr₃) := tr₂.squeeze H "sum/theta" kindE 1 16
  let θ := sampleE q r θb
  let (γb, tr₄) := tr₃.squeeze H "sum/gamma" kindE 1 16
  let γ := sampleE q r γb
  let SC := (P.sc α βlo θ γ).run
  let (rs, tr₅) := scRoundsProve H "sum/round" "sum/r" (laneDeg (ℓ₀ + ℓ₁) b deg) SC (ℓ₀ + ℓ₁)
    tr₄ []
  withTab (fun i : Fin (ℓ₀ + ℓ₁) => rs.getD i.val 0) fun ρ =>
  withTab (P.vf (α, βlo, θ, γ, ρ)) fun vf =>
  withTab₂ (P.vc (α, βlo, θ, γ, ρ)) fun vc =>
  let (lamb, tr₆) := (tr₅.absorb "sum/values" (encodeRound vf ++ encodeFn encodeRound K vc)).squeeze
    H "sum/lambda" kindE ℓ₂ (16 * ℓ₂)
  withTab (sampleEs q r ℓ₂ lamb) fun lam =>
  withTab (P.Yf ((α, βlo, θ, γ, ρ), lam)) fun Yf =>
  withTab₂ (P.Yc ((α, βlo, θ, γ, ρ), lam)) fun Yc =>
  let (σb, tr₇) := (tr₆.absorb "sum/claims"
    (RqC.encodeVec Yf ++ encodeFn RqC.encodeVec K Yc)).squeeze H "fold/sigma" kindC 1 (8 * 5)
  let (δb, _) := tr₇.squeeze H "fold/delta" kindC 1 (8 * 5)
  withTab (P.F ((α, βlo, θ, γ, ρ), lam) (sampleChallenge q N σb) (sampleChallenge q N δb))
    fun F =>
  withTabBy (fun j => SC.msgs ρ (Fin.castAdd ℓ₁ j)) (compress (mergedKh b deg)) fun lo =>
  withTabBy (fun j => SC.msgs ρ (Fin.natAdd ℓ₀ j)) (compress (mergedKh b deg)) fun hi =>
  ⟨cms, lo, hi, vf, vc, Yf, Yc, F⟩

/-- The non-interactive prover: the bytes of `laneRefreshFsProof`. -/
def laneRefreshFsProve {w : ℕ} (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b deg : ℕ)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (cms : Fin K → Fin κ → RqC q N)
    (P : LaneRefreshProverC q r N ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) t K) : List UInt8 :=
  encodeLaneRefreshProof (laneRefreshFsProof xof b deg st cms P)

/-! ## The honest step -/

/-- The folded witness `∑_i c_i w_i` of the fresh witness `w_f` and the children `w_j`. -/
def laneRefreshWit {m : ℕ} (c : Fin (K + 1) → RqC q N) (wf : Fin m → RqC q N)
    (ws : Fin K → Fin m → RqC q N) : Fin m → RqC q N :=
  ∑ i, c i • (Fin.cons wf ws : Fin (K + 1) → Fin m → RqC q N) i

/-- One honest refresh step on the public state `x` and the fresh witness `w_f`: the children are
the `K` balanced digits of the accumulator's witness at the radix `d` with digits of norm at most
`b − 1`; the statement, the proof's bytes and the next state, whose witness is `∑_i c_i w_i`. -/
def laneRefreshHonestStep (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b : ℕ) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (pp : List UInt8)
    (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)) (x : Fin (cs.w + cs.w) → Fin q)
    (wf : Fin (2 ^ ℓ₁) → RqC q N) :
    LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w × List UInt8 ×
      LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁) :=
  withTab wf fun wf =>
  withTab (A *ᵥ wf) fun fresh =>
  withTab₂ (RqC.vecSubDigits d (b - 1) K st.w) fun ws =>
  withTab₂ (fun j => A *ᵥ ws j) fun cms =>
  let stmt : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w := ⟨pp, st.index, st.acc, fresh, x⟩
  let π := laneRefreshFsProof xof b cs.degree stmt cms
    (laneRefreshHonestC d b lay idx bits cs x st.acc wf ws)
  let ch := laneRefreshChallenges xof stmt π
  let acc := laneRefreshOut idx bits stmt ch π
  withTab acc.cm fun cm => withTab acc.r fun rc => withTab acc.lam fun lam =>
  withTab₂ acc.K fun Kw => withTab acc.Y fun Y => withTab acc.β fun β =>
  withTab (laneRefreshWit ch.c wf ws) fun w =>
  (stmt, encodeLaneRefreshProof π, ⟨{ acc with cm, r := rc, lam, K := Kw, Y, β }, w, st.index + 1⟩)

/-! ## DR-008's hashes -/

/-- DR-008's domain of the refresh step, distinct from the light step's `domainLabel`. -/
def refreshDomainLabel : String := "ProtogaLattice/v1/refresh/poseidon2"

/-- The refresh step's I/O pattern: the statement's absorbs, with the public state's `2w` elements
only when `w > 0`, the `K κ` ring elements of the children's commitments, then `α`, `β_lo`, `θ`
and `γ`, the `ℓ₀ + ℓ₁` rounds of `kh` elements of `E`, each followed by its challenge, the
`(K + 1) J` values, `λ⃗` of `ℓ₂` elements of `E`, the `2 (K + 1)` ring elements of the claims, `σ`,
`δ`, `F`, `α_f` and the `K + 1` challenges `c`, with ring elements of `D` coefficients. -/
def laneRefreshStepPattern (D κ ℓ₀ ℓ₁ kh J ℓ₂ t w K : ℕ) : List Op :=
  [Duplex.absorbPattern "pgl/pp" 4, Duplex.absorbPattern "pgl/index" 1,
    Duplex.absorbPattern "acc/digest" 4, Duplex.absorbPattern "fresh/cm" (κ * D)] ++
  (if w = 0 then [] else [Duplex.absorbPattern "pgl/state" (w + w)]) ++
  [Duplex.absorbPattern "refresh/children" (K * (κ * D)),
    Duplex.squeezePattern "sum/alpha" kindE (ℓ₀ + ℓ₁), Duplex.squeezePattern "sum/beta" kindE ℓ₀,
    Duplex.squeezePattern "sum/theta" kindE 1, Duplex.squeezePattern "sum/gamma" kindE 1] ++
  (List.range (ℓ₀ + ℓ₁)).flatMap (fun _ =>
    [Duplex.absorbPattern "sum/round" (2 * kh), Duplex.squeezePattern "sum/r" kindE 1]) ++
  [Duplex.absorbPattern "sum/values" ((J + K * J) * 2),
    Duplex.squeezePattern "sum/lambda" kindE ℓ₂,
    Duplex.absorbPattern "sum/claims" ((2 + K * 2) * D), Duplex.squeezePattern "fold/sigma" kindC 1,
    Duplex.squeezePattern "fold/delta" kindC 1, Duplex.absorbPattern "fold/F" (t * D),
    Duplex.squeezePattern "fold/alpha" kindC 1, Duplex.squeezePattern "fold/c" kindC (K + 1)]

/-- DR-008's hashes for the refresh step with parameter words `params`: the duplex `S` with the
refresh step's tag as the oracle, and the light step's accumulator digest. -/
def laneRefreshHash (S : Duplex.Sponge q) (params : List Nat) (D κ ℓ₀ ℓ₁ kh s ℓ₂ t w K : ℕ) :
    LaneHash q r D κ ℓ₀ ℓ₁ s ℓ₂ t where
  σ := Duplex.State q × List (Fin q)
  start := (Duplex.init (Duplex.tag refreshDomainLabel params
    (laneRefreshStepPattern D κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K)), [])
  feed := Duplex.step S
  read st len := (Duplex.bytesOfElems st.2).take len
  digest := (laneHash (r := r) S params D κ ℓ₀ ℓ₁ kh s ℓ₂ t w).digest

end ProtogaLattice.Exec
