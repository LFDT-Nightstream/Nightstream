import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotKnowledge
import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChain
import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec

/-!
# Completeness of the two-slot IVC over the steps on the lane cube

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2 and 5, and
`paper/decisions/DR-018-recursive-verifier.md`, items 1 and 5. `Proofs.IVC.Scheme.TwoSlot` proves
completeness of any two-slot scheme from an honest prover whose folds and circuits are complete
(`Prover.Correct`). This module discharges the folds for `LaneTwoSlotIVC`'s prover, so only the
completeness of the two step circuits stays a hypothesis.

* `laneRefreshHonestStep_decides`: `laneRefreshHonestStep_complete` for any positive number of
  children.
* `digitRange_eq_sum`: `(3^K − 1) / 2 = ∑_{j < K} 3^j`, the reach of `K` balanced ternary digits.
* `oneSlot`: a kind's CCS and layout as `LaneIVC`'s, for its lemmas on a layout's encoding.
* `light_correct`: below the cap, `laneHonestStep` on a slot open at `limit K d` is accepted at
  fold index `d`, and its result opens at `limit K (d + 1)`.
* `refresh_correct`: at the cap, `laneRefreshHonestStep` on a slot open at `limit K cap` is
  accepted, and its result opens at `limit K 0`.
* `write_correct`: a complete step circuit's assignment of an input and output of the augmented
  transition gives a fresh instance and witness of its kind that carry the output.
* `correct`, `complete`: the prover is `Prover.Correct`, and the honest final proof of every valid
  run of at most `bound < q` steps is accepted, across any number of refreshes.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N]

/-- One honest refresh step with `K ≥ 1` children at a radix `0 < d ≤ 2 (b − 1) + 1`, from an
accumulator in DR-030's relation with a bound within the reach `(b − 1) ∑_{j < K} d^j` of the
children's balanced digits: the verifier accepts the proof with the next state's accumulator and
fold index, and the final check accepts the next state at `(K + 1) T (b − 1)`. -/
theorem laneRefreshHonestStep_decides (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) {b : ℕ}
    (hb : 1 ≤ b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ Math.negaChallenges q N 2, x ∈ Ch.C) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (pp : List UInt8) (L : ℕ) {d K γ : ℕ}
    (hK : 0 < K) (hd0 : 0 < d) (hd : d ≤ 2 * (b - 1) + 1)
    (hγ : γ ≤ (b - 1) * ∑ i ∈ range K, d ^ i)
    (st : LaneRunState q r N κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)) (x : Fin (cs.w + cs.w) → Fin q)
    (wf : Fin (2 ^ ℓ₁) → RqC q N)
    (hacc : laneDecide lay idx bits cs A γ st.acc st.w = true)
    (hw : ∀ j, RqC.infNorm (wf j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x wf) = true)
    (hL : st.index < L) :
    let step := laneRefreshHonestStep xof cs d K b lay idx bits A pp st x wf
    laneRefreshFsVerify xof cs d K b L idx bits step.1 step.2.1 =
        some (step.2.2.acc, step.2.2.index) ∧
      laneDecide lay idx bits cs A ((K + 1) * Ch.T * (b - 1)) step.2.2.acc step.2.2.w = true := by
  obtain ⟨K, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hK.ne'
  obtain ⟨hv, -, hdec, -⟩ := laneRefreshHonestStep_complete hq h5 hM hb Ch hC xof cs lay idx bits A
    pp L hd0 hd hγ st x wf ((laneDecide_iff lay idx bits cs A γ _ _).mp hacc) hw hsat hL
  exact ⟨hv, hdec⟩

end ProtogaLattice.Exec

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Params.TwoSlot (limit gamma digitRange expansion)
open scoped Matrix

/-- `K` balanced ternary digits reach `(3^K − 1) / 2 = ∑_{j < K} 3^j`. -/
theorem digitRange_eq_sum (K : ℕ) : digitRange K = ∑ j ∈ range K, 3 ^ j := by
  have h := two_mul_sum_three_pow K
  unfold digitRange
  omega

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A kind's decider key and layout as `LaneIVC`'s, for `LaneIVC`'s lemmas on what a lane layout
encodes. Its cap is the scheme's, and its `T` and layout words are not read. -/
def oneSlot (kind : CircuitKind) : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t :=
  ⟨X.sponge, X.params, X.dk kind, X.lay kind, (X.circuits.get kind).layWords, X.b, X.cap, 0,
    X.idx, X.bits, X.zw, X.app⟩

section Folds

variable (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
  (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
  (hT : Ch.T * (X.b - 1) ≤ expansion) (βf β : ℕ) (lay : ∀ kind, X.Layout kind)

include hq h5 hM hb hC hT in
/-- A light fold below the cap: from a slot open at the honest bound of depth `d < cap` and a
fresh instance of the slot's kind with a witness of norm at most `b − 1`, `NIFS.V`'s light fold
accepts the honest proof at fold index `d`, and the result opens at the honest bound of depth
`d + 1`. -/
theorem light_correct (kind : CircuitKind) (a : X.shape.Acc) (W : X.shape.AccWitness)
    (x : X.shape.Inst) (w : X.shape.FreshWitness) (d : ℕ) (hd : d < X.cap)
    (hacc : (X.opens (X.b - 1) β lay).acc kind (limit X.K d) a W)
    (hf : (X.opens (X.b - 1) β lay).fresh kind x w) :
    X.config.folds.light X.config.key kind d a x
        ((X.prover lay).light X.config.key kind d a W x w).1 =
      some ((X.prover lay).light X.config.key kind d a W x w).2.1 ∧
    (X.opens (X.b - 1) β lay).acc kind (limit X.K (d + 1))
      ((X.prover lay).light X.config.key kind d a W x w).2.1
      ((X.prover lay).light X.config.key kind d a W x w).2.2 := by
  obtain ⟨-, hcm, hw, hsat⟩ := hf
  obtain ⟨hv, hrel, -⟩ := laneHonestStep_complete hq h5 hM (by omega : 1 ≤ X.b) Ch hC (X.xof kind)
    (X.cs kind) (X.lay kind) X.idx X.bits X.key
    (Duplex.bytesOfElems (List.ofFn (X.ppElems.get kind))) X.cap ⟨a, W, d⟩ x.2 w.2
    ((laneDecide_iff _ _ _ _ _ _ _ _).mp hacc) hw hsat hd
  have hst : X.statement X.ppElems kind d a x =
      (laneHonestStep (X.xof kind) (X.cs kind) X.b (X.lay kind) X.idx X.bits X.key
        (Duplex.bytesOfElems (List.ofFn (X.ppElems.get kind))) ⟨a, W, d⟩ x.2 w.2).1 := by
    show (⟨_, d, a, x.1, x.2⟩ : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t (X.cs kind).w) =
      ⟨_, d, a, X.key *ᵥ w.2, x.2⟩
    rw [hcm]
  refine ⟨?_, (laneDecide_iff _ _ _ _ _ _ _ _).mpr (hrel.mono ?_)⟩
  · show (laneFsVerify (X.xof kind) (X.cs kind) X.b X.cap X.idx X.bits
      (X.statement X.ppElems kind d a x) _).map Prod.fst = _
    rw [hst]
    exact congrArg (Option.map Prod.fst) hv
  · simp only [limit, expansion] at hT ⊢
    omega

include hq h5 hM hb hC hT in
/-- A refresh fold at the cap: with a cap of at most `64` and an honest bound that fits `K`
digits, from a slot open at the honest bound of depth `cap` and a fresh instance of the slot's
kind with a witness of norm at most `b − 1`, `NIFS.V`'s refresh fold accepts the honest proof at
fold index `cap`, and the result opens at the honest bound of depth `0`. -/
theorem refresh_correct (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (kind : CircuitKind)
    (a : X.shape.Acc) (W : X.shape.AccWitness) (x : X.shape.Inst) (w : X.shape.FreshWitness)
    (hacc : (X.opens (X.b - 1) β lay).acc kind (limit X.K X.cap) a W)
    (hf : (X.opens (X.b - 1) β lay).fresh kind x w) :
    X.config.folds.refresh X.config.key kind X.cap a x
        ((X.prover lay).refresh X.config.key kind X.cap a W x w).1 =
      some ((X.prover lay).refresh X.config.key kind X.cap a W x w).2.1 ∧
    (X.opens (X.b - 1) β lay).acc kind (limit X.K 0)
      ((X.prover lay).refresh X.config.key kind X.cap a W x w).2.1
      ((X.prover lay).refresh X.config.key kind X.cap a W x w).2.2 := by
  obtain ⟨-, hcm, hw, hsat⟩ := hf
  have hK : 0 < X.K := by
    by_contra h0
    rw [show X.K = 0 by omega] at fits
    exact absurd fits (by decide)
  have hγ : limit X.K X.cap ≤ (X.b - 1) * ∑ i ∈ range X.K, 3 ^ i := by
    rw [← digitRange_eq_sum]
    refine le_trans (le_trans ?_ fits) (Nat.le_mul_of_pos_left _ (by omega))
    simp only [limit, expansion, Params.TwoSlot.cap] at hcap ⊢
    omega
  obtain ⟨hv, hdec⟩ := laneRefreshHonestStep_decides hq h5 hM (by omega : 1 ≤ X.b) Ch hC
    (X.rxof kind) (X.cs kind) (X.lay kind) X.idx X.bits X.key
    (Duplex.bytesOfElems (List.ofFn (X.ppElems.get kind))) (X.cap + 1) hK (by norm_num)
    (by omega : 3 ≤ 2 * (X.b - 1) + 1) hγ ⟨a, W, X.cap⟩ x.2 w.2 hacc hw hsat (Nat.lt_succ_self _)
  have hst : X.statement X.ppElems kind X.cap a x =
      (laneRefreshHonestStep (X.rxof kind) (X.cs kind) 3 X.K X.b (X.lay kind) X.idx X.bits
        X.key (Duplex.bytesOfElems (List.ofFn (X.ppElems.get kind))) ⟨a, W, X.cap⟩ x.2
        w.2).1 := by
    show (⟨_, X.cap, a, x.1, x.2⟩ : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t (X.cs kind).w) =
      ⟨_, X.cap, a, X.key *ᵥ w.2, x.2⟩
    rw [hcm]
  refine ⟨?_, laneDecide_mono _ _ _ _ _ ?_ hdec⟩
  · show (laneRefreshFsVerify (X.rxof kind) (X.cs kind) 3 X.K X.b (X.cap + 1) X.idx X.bits
      (X.statement X.ppElems kind X.cap a x) _).map Prod.fst = _
    rw [hst]
    exact congrArg (Option.map Prod.fst) hv
  · rw [Nat.mul_assoc]
    simp only [limit, Nat.mul_zero, Nat.add_zero]
    exact Nat.mul_le_mul_left _ hT

end Folds

/-- A complete step circuit's assignment of an input and output of the augmented transition that
it serves, at an iteration `i` with `i + 1 < q`: its lane encoding, committed with the assignment's
public state, is a fresh instance and witness of that kind at norm `b − 1`, and the
instance carries the output's `x`. -/
theorem write_correct (hb : 2 ≤ X.b) (β : ℕ) (lay : ∀ kind, X.Layout kind) (kind : CircuitKind)
    (hlay : X.StepComplete kind (lay kind)) (inp : Input X.types) (out : Output X.types)
    (htr : X.scheme.Transition inp out) (hsucc : inp.iteration + 1 < q)
    (serves : inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind) :
    (X.opens (X.b - 1) β lay).fresh kind ((X.prover lay).write kind inp out).1
        ((X.prover lay).write kind inp out).2 ∧
      X.config.out ⟨kind, ((X.prover lay).write kind inp out).1⟩ = out.x := by
  obtain ⟨h0, hsat, hout, -, henc⟩ := hlay inp out htr hsucc serves
  refine ⟨⟨rfl, rfl, fun j => ?_, ?_⟩, hout⟩
  · exact ((X.lay kind).infNorm_encodeLaneC_le _ henc.2 j).trans (by omega)
  · show (X.cs kind).satC (pubZC (X.lay kind) (X.cs kind)
      ((X.cs kind).pubOf ((lay kind).write inp out))
      ((X.lay kind).encodeLaneC ((lay kind).write inp out))) = true
    have hz : pubZC (X.lay kind) (X.cs kind) ((X.cs kind).pubOf ((lay kind).write inp out))
        ((X.lay kind).encodeLaneC ((lay kind).write inp out)) = (lay kind).write inp out :=
      (X.oneSlot kind).pubZC_encodeLaneC _ h0 henc
    rw [hz]
    exact hsat

/-- The honest prover's folds and circuits are complete below `bound < q` iterations at the honest
bounds `limit K`: from a field of at most `2^64` and at least `5` elements, a layout of `M ≥ N`
slots, `b ≥ 2`, a challenge set that holds every sampled challenge with `T (b − 1) ≤ 128`, a cap
of at most `64`, an honest bound that fits `K` digits, and both step circuits complete for their
layouts. -/
theorem correct (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hlay : ∀ kind, X.StepComplete kind (lay kind)) {bound : ℕ}
    (hbound : bound < q) :
    (X.prover lay).Correct X.config (limit X.K) (X.opens (X.b - 1) β lay) bound where
  init kind := laneDecide_mono _ _ _ _ _ (Nat.zero_le _)
    (laneDecide_init (X.lay kind) X.idx X.bits (X.cs kind) X.key)
  light kind a W x w d := X.light_correct hq h5 hM hb Ch hC hT β lay kind a W x w d
  refresh kind a W x w := X.refresh_correct hq h5 hM hb Ch hC hT β lay hcap fits kind a W x w
  write kind inp out htr hi serves :=
    X.write_correct hb β lay kind (hlay kind) inp out htr (by omega) serves

/-- Completeness of the two-slot IVC over the steps on the lane cube: the honest prover's final
proof, with both slot witnesses, is accepted for every valid run of at most `bound < q` steps,
through every refresh on the way. Only the completeness of the two step circuits is assumed of the
scheme's parts. -/
theorem complete (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lay : ∀ kind, X.Layout kind)
    (hlay : ∀ kind, X.StepComplete kind (lay kind)) {bound : ℕ} (hbound : bound < q) :
    X.scheme.Complete X.finalCheck ((X.prover lay).prove X.config) bound :=
  TwoSlot.complete X.config (X.prover lay)
    (X.correct hq h5 hM hb Ch hC hT hcap fits 0 lay hlay hbound)

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
