import ProtogaLattice.Proofs.IVC.Scheme.Knowledge
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Implementation.Folding.Stack.Computation.Step
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec
import ProtogaLattice.Proofs.CCS.Computation.Fresh
import ProtogaLattice.Proofs.Folding.Stack.Chain
import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec

/-!
# DR-018's completeness over the step on the lane cube in one slot

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, items 1 and 5, as DR-027's stacked IVC had them.

* `index_lt_of_laneFsCheck`: `laneFsCheck` accepts only below the cap.
* `scheme_verify`: `pp` comes back from its 4 elements, so the scheme's `NIFS.V` is `laneFsVerify`
  on `pp` itself.
* `verifyAccepts`: the executable final verifier is the scheme's `Accepts` (`V1LaneVerifyAccepts`).
* `pubZC_encodeLaneC`: an assignment with `1` in column `0` that the lane layout encodes is the
  decoding of its lane encoding with its public columns set to its own.
* `Honest`: the honest prover's state after step `i ≥ 1`. `U_i` has taken `i − 1` folds and is in
  the running relation at `(i − 1) T (b − 1)`; `u_i`'s witness has norm at most `b − 1`, and its
  decoding with its public columns set to `u_i`'s state satisfies `F'`; `u_i`'s commitment is the
  witness's; and its output state is `h_i`.
* `fold_honest`, `proveStep_zero_honest`, `proveStep_honest`, `proveSteps_honest`: the honest fold
  is accepted and keeps the running relation (`laneHonestStep_complete`), and each step with a
  valid witness takes the augmented transition, so `F'`'s completeness gives the next fresh
  witness and the state stays honest.
* `complete`: IVC completeness for valid runs of at most `L` steps (`V1LaneIVCComplete`);
  `nonVacuous`: one honest step with a valid witness is accepted and starts the reverse extraction
  (`V1LaneIVCNonVacuous`).
* `v1Lane_complete`: both at v1, `2^19` and `κ = 17`, with `F'` and its layout and v1's challenge
  set, for every `ℓz`, every seed and every block that fits and fits its spans.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- `laneFsCheck` accepts only below the cap. -/
theorem index_lt_of_laneFsCheck [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
    {xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t} {cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s} {b L : ℕ}
    {idx : (Fin ℓ₀ → Bool) ≃ Fin M} {bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)}
    {st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w} {bs : List UInt8}
    {out : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ}
    (h : laneFsCheck xof cs b L idx bits st bs = .ok out) : st.index < L := by
  by_contra hL
  simp [laneFsCheck, not_lt.mp hL] at h

namespace LaneIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-! ## The final verifier -/

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- `pp` is `bytesOfElems` of 4 sponge elements, so its bytes come back from `ppElems`. -/
theorem bytesOfElems_ppElems : Duplex.bytesOfElems (List.ofFn X.ppElems) = X.pp := by
  have hlen : (Duplex.elemsOfBytes (q := q) X.pp).length = 4 := by
    show (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems (Duplex.hash _ _ _ 4))).length = 4
    rw [Duplex.elemsOfBytes, List.length_map, List.length_range, Circuit.length_bytesOfElems,
      length_hash]
  have hfn : List.ofFn X.ppElems = Duplex.elemsOfBytes X.pp := by
    refine List.ext_getElem (by rw [List.length_ofFn, hlen]) fun j _ h₂ => ?_
    simp only [List.getElem_ofFn, ppElems, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h₂,
      Option.getD_some]
  rw [hfn]
  exact bytesOfElems_elemsOfBytes_bytesOfElems _

/-- The scheme's `NIFS.V` under `pp`'s elements is `laneFsVerify` on `pp`. -/
theorem scheme_verify (k : ℕ) (U : X.types.Running) (u : X.types.Fresh) (π : X.types.Proof) :
    X.scheme.verify X.ppElems k U u π =
      (laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits ⟨X.pp, k, U, u.1, u.2⟩
        (encodeStackProof π)).map Prod.fst := by
  show (laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
    ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), k, U, u.1, u.2⟩ (encodeStackProof π)).map
      Prod.fst = _
  rw [bytesOfElems_ppElems]

/-- The executable final verifier accepts exactly what the scheme's `Accepts` accepts with
`finalCheck` (`V1LaneVerifyAccepts`). -/
theorem verifyAccepts : X.VerifyAccepts := by
  intro n z0 zn p
  cases p with
  | none =>
    simp only [verify, IVC.Scheme.Accepts]
    split_ifs with h
    · simp [h]
    · simp only [false_iff]
      exact h
  | some p =>
    have hA : X.scheme.Accepts X.finalCheck ⟨n, z0, zn, some p⟩ ↔
        0 < n ∧ (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
          X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩ ∧
        ∃ U, (laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits
          ⟨X.pp, n - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof)).map
            Prod.fst = some U ∧ X.finalCheck n U p.decider := by
      rw [← scheme_verify]
      rfl
    rw [hA]
    by_cases hn : n = 0
    · simp [verify, hn]
    by_cases hh : (fun j => p.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
        X.stateHash ⟨X.ppElems, n, z0, zn, p.running⟩
    · simp only [verify, hn, hh, ne_eq, not_true_eq_false, ↓reduceIte]
      cases hc : laneFsCheck X.xof X.dk.cs X.b X.L X.idx X.bits
          ⟨X.pp, n - 1, p.running, p.fresh.1, p.fresh.2⟩ (encodeStackProof p.proof) with
      | error e =>
        simp [laneFsVerify, hc, Except.toOption]
      | ok v =>
        obtain ⟨U, k'⟩ := v
        have hL : n - 1 < X.L := index_lt_of_laneFsCheck hc
        simp only [laneFsVerify, hc, Except.toOption, Option.map_some, Option.some.injEq,
          exists_eq_left', finalCheck]
        split_ifs with hd
        · exact iff_of_true rfl ⟨Nat.pos_of_ne_zero hn, trivial, by omega, hd⟩
        · exact iff_of_false (by simp) fun h => hd h.2.2.2
    · have hv : X.verify n z0 zn (some p) = .error .outputHash := by
        simp only [verify, hn, ↓reduceIte, ne_eq, hh, not_false_eq_true]
      rw [hv]
      simp only [reduceCtorEq, false_iff, not_and]
      exact fun _ h => absurd h hh

/-! ## The honest prover's witness -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- An assignment with `1` in column `0` that the lane layout encodes is the decoding of its lane
encoding with its public columns set to its own. -/
theorem pubZC_encodeLaneC (z : Fin (2 ^ ℓz) → Fin q) (h0 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1)
    (hz : X.LaneEncodes z) :
    pubZC X.lay X.dk.cs (X.dk.cs.pubOf z) (X.lay.encodeLaneC z) = z := by
  funext c
  by_cases hp : X.dk.cs.isPub c = true
  · simp only [pubZC, hp, ↓reduceIte]
    exact X.dk.cs.pubAt_pubOf z hp
  · have hp' : X.dk.cs.isPub c = false := by simpa using hp
    simp only [pubZC, hp', Bool.false_eq_true, ↓reduceIte]
    obtain ⟨b, rfl⟩ := (binEquiv ℓz).surjective c
    by_cases hb : b = fun _ => false
    · subst hb
      have hz0 : ((binEquiv ℓz (fun _ => false)) : ℕ) = 0 :=
        (binEquiv_eq_zero_iff ℓz _).mpr rfl
      rw [h0 _ hz0]
      simp only [LaneLayoutC.decodeLaneC, LaneLayoutC.decodeAt, Equiv.symm_apply_apply,
        ↓reduceIte]
    · by_cases hw : 1 ≤ X.lay.span.width b
      · exact X.lay.decodeLaneC_encodeLaneC z b hb hw
      · rw [X.lay.decodeLaneC_of_width_zero _ b hb (by omega)]
        exact ((hz.1 b hb hp').resolve_left hw).symm

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The lane encoding of an assignment that the lane layout encodes has digits in
`{−1, 0, 1}`. -/
theorem infNorm_encodeLaneC (z : Fin (2 ^ ℓz) → Fin q) (hz : X.LaneEncodes z) (j : Fin (2 ^ ℓ₁)) :
    RqC.infNorm (X.lay.encodeLaneC z j) ≤ 1 :=
  X.lay.infNorm_encodeLaneC_le z hz.2 j

/-! ## The honest prover -/

variable {X}

/-- The honest prover's state after step `i ≥ 1`, from `z_0`: `U_i` after `i − 1` folds, in the
running relation at `(i − 1) T (b − 1)`; `u_i`'s witness, of norm at most `b − 1`, whose decoding
with its public columns set to `u_i`'s state satisfies `F'`; `u_i`'s commitment is the witness's;
and `u_i`'s output state is `h_i = H(pp, i, z_0, z_i, U_i)`. -/
structure Honest (Ch : ChallengeSet (negaNorm q N)) (z0 : Fin X.zw → Fin q) (i : ℕ)
    (ps : ProverState X) : Prop where
  index : ps.run.index = i - 1
  acc : laneDecide X.lay X.idx X.bits X.dk.cs X.key ((i - 1) * (Ch.T * (X.b - 1))) ps.run.acc
    ps.run.w = true
  norm : ∀ j, RqC.infNorm (ps.w j) ≤ X.b - 1
  sat : X.dk.cs.satC (pubZC X.lay X.dk.cs ps.fresh.2 ps.w) = true
  fresh : ps.fresh.1 = X.key *ᵥ ps.w
  out : (fun j => ps.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
    X.stateHash ⟨X.ppElems, i, z0, ps.zi, ps.run.acc⟩

variable (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
  (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
  (hLq : X.L < q) (lay : X.Layout) (hlay : X.FPrimeComplete lay) (z0 : Fin X.zw → Fin q)

include hq h5 hM hb hC in
/-- From an honest state after step `i ≤ L`, `NIFS.V` accepts the honest fold of `u_i` into `U_i`
at fold index `i − 1`, and the result has taken `i` folds and is in the running relation at
`i T (b − 1)`. -/
theorem fold_honest {i : ℕ} {ps : ProverState X} (h : Honest Ch z0 i ps) (hi : 1 ≤ i)
    (hL : i ≤ X.L) :
    X.scheme.verify X.ppElems (i - 1) ps.run.acc ps.fresh (X.fold ps).1 = some (X.fold ps).2.acc ∧
      laneDecide X.lay X.idx X.bits X.dk.cs X.key (i * (Ch.T * (X.b - 1))) (X.fold ps).2.acc
        (X.fold ps).2.w = true ∧
      (X.fold ps).2.index = i := by
  obtain ⟨hv, hrel, -⟩ := laneHonestStep_complete hq h5 hM (by omega : 1 ≤ X.b) Ch hC X.xof
    X.dk.cs X.lay X.idx X.bits X.key X.pp X.L ps.run ps.fresh.2 ps.w
    ((laneDecide_iff _ _ _ _ _ _ _ _).mp h.acc) h.norm h.sat (by rw [h.index]; omega)
  have hπ : encodeStackProof (X.fold ps).1 =
      (laneHonestStep X.xof X.dk.cs X.b X.lay X.idx X.bits X.key X.pp ps.run ps.fresh.2
        ps.w).2.1 := by
    rw [fold_eq _ hq]
    rfl
  refine ⟨?_, (laneDecide_iff _ _ _ _ _ _ _ _).mpr (hrel.mono ?_), ?_⟩
  · rw [scheme_verify, hπ, h.fresh, ← h.index]
    exact congrArg (Option.map Prod.fst) hv
  · obtain ⟨i, rfl⟩ : ∃ k, i = k + 1 := ⟨i - 1, by omega⟩
    simp only [Nat.add_sub_cancel]
    exact le_of_eq (Nat.succ_mul i _).symm
  · show ps.run.index + 1 = i
    have := h.index
    omega

include hb hlay in
/-- After `F'`'s completeness writes the assignment of an input and output of the transition, the
next fresh instance is honest for them. -/
theorem honest_write (inp : Input X.types) (out : Output X.types)
    (htr : X.scheme.Transition inp out) (hsucc : inp.iteration + 1 < q) :
    (∀ j, RqC.infNorm (X.lay.encodeLaneC (lay.write inp out) j) ≤ X.b - 1) ∧
      X.dk.cs.satC (pubZC X.lay X.dk.cs (X.dk.cs.pubOf (lay.write inp out))
        (X.lay.encodeLaneC (lay.write inp out))) = true ∧
      (fun j => X.dk.cs.pubOf (lay.write inp out) (Fin.natAdd X.dk.cs.w j)) = out.x := by
  obtain ⟨h0, hsat, -, hout, -, henc⟩ := hlay inp out htr hsucc
  refine ⟨fun j => (X.infNorm_encodeLaneC _ henc j).trans (by omega), ?_, hout⟩
  rw [X.pubZC_encodeLaneC _ h0 henc]
  exact hsat

set_option maxHeartbeats 2000000 in
include hq h5 hM hb hC hLq hlay in
/-- Step `i ≥ 1` below `L` with a witness valid at `z_i` keeps the honest state: it takes the
augmented transition at an iteration with `i + 1 < q`, so `F'`'s completeness writes an assignment
for `u_{i+1}` that satisfies `F'` and carries `h_{i+1}`. -/
theorem proveStep_honest {i : ℕ} {ps : ProverState X} (h : Honest Ch z0 i ps) (hi : 1 ≤ i)
    (hL : i < X.L) (ω : Fin X.ww → Fin q) (hω : X.valid ps.zi ω) :
    Honest Ch z0 (i + 1) (X.proveStep lay z0 i ps ω) := by
  obtain ⟨hv, hdec, hidx⟩ := fold_honest hq h5 hM hb Ch hC z0 h hi hL.le
  let inp : Input X.types := ⟨X.ppElems, i, z0, ps.zi, ps.run.acc, ps.fresh, ω, (X.fold ps).1⟩
  let out : Output X.types := ⟨X.F ps.zi ω, (X.fold ps).2.acc,
    X.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω, (X.fold ps).2.acc⟩⟩
  have hprior : X.scheme.out ps.fresh = X.scheme.hash inp.prior := by
    show (fun j => ps.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, i, z0, ps.zi, ps.run.acc⟩
    exact h.out
  have htr : X.scheme.Transition inp out := ⟨hω, rfl, rfl, Or.inr ⟨hi, hprior, hv⟩⟩
  have hw := honest_write hb lay hlay inp out htr (show i + 1 < q by omega)
  have hps : X.proveStep lay z0 i ps ω = ⟨X.F ps.zi ω, (X.fold ps).2,
      (X.key *ᵥ X.lay.encodeLaneC (lay.write inp out), X.dk.cs.pubOf (lay.write inp out)),
      X.lay.encodeLaneC (lay.write inp out)⟩ := by
    simp only [proveStep, show i ≠ 0 by omega, ↓reduceIte]
    rfl
  rw [hps]
  have hout : (fun j => X.dk.cs.pubOf (lay.write inp out) (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, i + 1, z0, X.F ps.zi ω, (X.fold ps).2.acc⟩ := hw.2.2
  refine ⟨?_, ?_, hw.1, hw.2.1, rfl, hout⟩
  · show (X.fold ps).2.index = i + 1 - 1
    rw [Nat.add_sub_cancel]
    exact hidx
  · show laneDecide X.lay X.idx X.bits X.dk.cs X.key ((i + 1 - 1) * (Ch.T * (X.b - 1)))
      (X.fold ps).2.acc (X.fold ps).2.w = true
    rw [Nat.add_sub_cancel]
    exact hdec

include hb hlay in
/-- Step `0` from the start with a witness valid at `z_0`: no fold, `U_1 = u_⊥`, and an honest
state after step `1`. -/
theorem proveStep_zero_honest (ω : Fin X.ww → Fin q) (hω : X.valid z0 ω) :
    Honest Ch z0 1 (X.proveStep lay z0 0 (X.startState z0) ω) := by
  let inp : Input X.types := ⟨X.ppElems, 0, z0, z0, laneInitAcc, (0, 0), ω, X.zeroProof⟩
  let out : Output X.types :=
    ⟨X.F z0 ω, laneInitAcc, X.stateHash ⟨X.ppElems, 1, z0, X.F z0 ω, laneInitAcc⟩⟩
  have htr : X.scheme.Transition inp out := ⟨hω, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩
  have hw := honest_write hb lay hlay inp out htr (Fact.out : q.Prime).one_lt
  have hps : X.proveStep lay z0 0 (X.startState z0) ω = ⟨X.F z0 ω, laneInitState,
      (X.key *ᵥ X.lay.encodeLaneC (lay.write inp out), X.dk.cs.pubOf (lay.write inp out)),
      X.lay.encodeLaneC (lay.write inp out)⟩ := by
    simp only [proveStep, ↓reduceIte]
    rfl
  rw [hps]
  have hout : (fun j => X.dk.cs.pubOf (lay.write inp out) (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, 1, z0, X.F z0 ω, laneInitAcc⟩ := hw.2.2
  refine ⟨rfl, ?_, hw.1, hw.2.1, rfl, hout⟩
  simp only [Nat.sub_self, Nat.zero_mul]
  exact laneDecide_init X.lay X.idx X.bits X.dk.cs X.key

include hq h5 hM hb hC hLq hlay in
/-- The honest steps from an honest state after step `i ≥ 1`, with witnesses valid along the run
from `z_i`, stay honest while `i + n ≤ L`, and take `z_i` through `F` on each witness. -/
theorem proveSteps_honest : ∀ (ωs : List (Fin X.ww → Fin q)) (i : ℕ) (ps : ProverState X),
    Honest Ch z0 i ps → 1 ≤ i → i + ωs.length ≤ X.L → X.scheme.ValidRun ps.zi ωs →
      Honest Ch z0 (i + ωs.length) (X.proveSteps lay z0 i ps ωs) ∧
        (X.proveSteps lay z0 i ps ωs).zi = ωs.foldl X.F ps.zi
  | [], i, ps, h, _, _, _ => ⟨h, rfl⟩
  | ω :: ωs, i, ps, h, hi, hL, ⟨hω, hωs⟩ => by
    have h' := proveStep_honest hq h5 hM hb Ch hC hLq lay hlay z0 h hi
      (by simp at hL; omega) ω hω
    obtain ⟨hH, hz⟩ := proveSteps_honest ωs (i + 1) _ h' (by omega)
      (by simp at hL; omega) hωs
    rw [show i + 1 + ωs.length = i + (ω :: ωs).length by simp; omega] at hH
    refine ⟨hH, ?_⟩
    rw [List.foldl_cons]
    exact hz

include hq h5 hM hb hC hLq hlay in
/-- IVC completeness over the step on the lane cube: the honest prover's final proof is accepted
for every valid run of at most `L` steps, when `T ≤ X.T` (`V1LaneIVCComplete`). -/
theorem complete (hT : Ch.T ≤ X.T) : X.Complete lay := by
  intro z0 ws hvalid hws
  cases ws with
  | nil => exact ⟨rfl, rfl⟩
  | cons ω ωs =>
    obtain ⟨hω, hωs⟩ := hvalid
    have h1 := proveStep_zero_honest hb Ch lay hlay z0 ω hω
    obtain ⟨hH, hz⟩ := proveSteps_honest hq h5 hM hb Ch hC hLq lay hlay z0 ωs 1 _ h1 le_rfl
      (by simp at hws; omega) hωs
    rw [show 1 + ωs.length = (ω :: ωs).length by simp; omega] at hH
    obtain ⟨hv, hdec, -⟩ := fold_honest hq h5 hM hb Ch hC z0 hH (by simp) hws
    set ps := X.proveSteps lay z0 1 (X.proveStep lay z0 0 (X.startState z0) ω) ωs
    have hprove : X.prove lay z0 (ω :: ωs) =
        some ⟨ps.run.acc, ps.fresh, (X.fold ps).1, (X.fold ps).2.w⟩ := rfl
    show X.scheme.Accepts X.finalCheck ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl X.F z0,
      X.prove lay z0 (ω :: ωs)⟩
    rw [hprove]
    refine ⟨by simp, ?_, _, hv, hws, laneDecide_mono _ _ _ _ _ ?_ hdec⟩
    · show (fun j => ps.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
        X.stateHash ⟨X.ppElems, (ω :: ωs).length, z0, (ω :: ωs).foldl X.F z0, ps.run.acc⟩
      refine hH.out.trans ?_
      rw [hz]
      rfl
    · rw [Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ hT)

include hq h5 hM hb hC hLq hlay in
/-- One honest step with a witness valid at `z_0` is accepted and starts the reverse extraction,
and the final check implies the running relation at `γ` (`V1LaneIVCNonVacuous`). -/
theorem nonVacuous (hT : Ch.T ≤ X.T) (hL : 1 ≤ X.L) (γ : ℕ → ℕ)
    (hγ : ∀ k ≤ X.L, k * X.T * (X.b - 1) ≤ γ k) : X.NonVacuous lay γ := by
  refine ⟨fun z0 ω hω => ?_, fun _ _ _ h => X.finalCheck_relaxes γ hγ h⟩
  have hacc : X.scheme.Accepts X.finalCheck ⟨1, z0, X.F z0 ω, X.prove lay z0 [ω]⟩ :=
    complete hq h5 hM hb Ch hC hLq lay hlay hT z0 [ω] ⟨hω, trivial⟩ hL
  exact ⟨hacc, Pending.start_fold hacc _ Nat.one_pos⟩

end LaneIVC

/-! ## At v1 -/

section V1

open Circuit

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

set_option maxRecDepth 100000 in
/-- IVC completeness and non-vacuity at v1, `2^19` and `κ = 17`, for every `ℓz`, every seed of
`F'`'s decider key and every block that fits and fits its spans: with `F'` and its layout and v1's
challenge set (`T = 128`), the
honest prover's final proof is accepted for every valid run of at most 64 steps, and one honest
step with a valid witness is accepted and starts the reverse extraction, with the final check inside
the running relation at `v1LaneGamma`. -/
theorem v1Lane_complete (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans) :
    (v1LaneIVC h8 seed B spans).Complete (v1LaneLayout h8 seed B spans) ∧
      (v1LaneIVC h8 seed B spans).NonVacuous (v1LaneLayout h8 seed B spans) v1LaneGamma := by
  have hq : Q ≤ 2 ^ 64 := by norm_num [Params.v1Modulus]
  have h5 : 5 ≤ Q := by norm_num [Params.v1Modulus]
  have hC : ∀ x ∈ negaChallenges Q 64 2, x ∈ Params.nega64ChallengeSet.C := fun x hx => by
    rw [Params.nega64ChallengeSet_C]
    exact hx
  have hLq : (v1LaneIVC h8 seed B spans).L < Q := by
    change 64 < Q
    norm_num [Params.v1Modulus]
  have hlay := (laneFprime_v1_encodes h8 seed B spans hB hS).2.2
  exact ⟨LaneIVC.complete hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hLq
      (v1LaneLayout h8 seed B spans) hlay Params.nega64ChallengeSet_T.le,
    LaneIVC.nonVacuous hq h5 le_rfl (le_refl 2) Params.nega64ChallengeSet hC hLq
      (v1LaneLayout h8 seed B spans) hlay Params.nega64ChallengeSet_T.le (by change 1 ≤ 64; decide)
      v1LaneGamma (v1LaneGamma_ge h8 seed B spans)⟩

end V1

end ProtogaLattice.Exec.IVC
