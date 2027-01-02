import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRVerifierCalls
import ProtogaLattice.Proofs.FPrime.TwoSlot.RefreshSize

/-!
# Variant R: the last fold's verifier as a counted computation

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

`Proofs.IVC.Scheme.TwoSlotRVerifierCalls` writes the digests of the deployed final verifier as
a computation on the fixed sponge's permutation and leaves the last fold's verifier a function
of the sponge. This module writes that verifier as a computation too, bounds its calls by the
call count of the step circuits' operation lists, and puts the whole final verifier in one
computation whose queries are the calls of both permutations.

* `OracleComp.embed`, `run_embed`, `QueryBound.embed`: a computation asked of an oracle with
  more queries and other answers.
* `Duplex.opsM`, `queryBound_opsM`, `run_opsM`: **sponge operations as a computation, at most
  `callsFrom` calls from the state's positions**, and on DR-008's sponge the operations on
  values `opsV` that `laneChallenges_eq_ops` and `laneRefreshChallenges_eq_ops` read.
* `laneStmtElems`, `laneStmtElems_eq`, `laneStmtElems_shape`: the statement's payloads as
  elements with the digest's elements a parameter, and their lengths, `stackStmtShape`.
* `laneFsVerifyM`, `run_laneFsVerifyM`, `queryBound_laneFsVerifyM`: **the light fold's verifier
  in at most `stackStepCalls` calls**, on every proof.
* `laneRefreshFsVerifyM`, `run_laneRefreshFsVerifyM`, `queryBound_laneRefreshFsVerifyM`: **the
  refresh fold's verifier in at most `refreshStepCalls` calls**, on every proof.
* `foldM`, `run_foldM`, `foldCalls`, `queryBound_foldM`: the two-slot fold verifier.
* `stateHashWithM`, `spongeM`, `run_spongeM`, `spongeCalls`, `queryBound_spongeM`: every read of
  the fixed sponge by the deployed final verifier, the fold verifier on the digest that the
  state hash computed.
* `Query`, `verifierWithM`, `verifierM`, `rAccepts_iff_verifierM`, `queryBound_verifierWithM`,
  `queryBound_verifierM`: **the whole deployed final verifier as one computation of at most
  `spongeCalls + finalCalls` permutation calls that agrees with `RAccepts` on every claim**,
  once it holds the key.

Why the count of a proof's operation list is that of the circuit's. The fold verifiers decode
the proof into its typed fields before any call, so every payload has the length of its type,
and a proof of another length or one that does not decode is rejected with no call.

Not counted here. The key `ppElems` is a constant of the parameter set: a Poseidon2 digest of
the seed, each kind's constraint system and its layout words (`ppDigest`).
`Proofs.IVC.Scheme.TwoSlotRKeyCalls` computes it in counted calls and puts it before
`verifierWithM`. The side state's update `VariantR.next` hashes a pending or an export digest.
`RAccepts` does not read it, since the lattice final check reads the lattice part of the fold
verifier's output alone.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F T' F' α : Type*}

/-- The computation with each query `t` asked as `f t` of an oracle with other answers, each
answer `u` read as `g u`. -/
def embed (f : T → T') (g : F' → F) : OracleComp T F α → OracleComp T' F' α
  | .pure a => .pure a
  | .query t k => .query (f t) fun u => (k (g u)).embed f g

@[simp] theorem run_embed (f : T → T') (g : F' → F) (A : OracleComp T F α) (O : T' → F') :
    (A.embed f g).run O = A.run fun t => g (O (f t)) := by
  induction A with
  | pure a => rfl
  | query t k ih => exact ih (g (O (f t)))

theorem QueryBound.embed (f : T → T') (g : F' → F) {A : OracleComp T F α} {Q : ℕ}
    (h : A.QueryBound Q) : (A.embed f g).QueryBound Q := by
  induction h with
  | pure a Q => exact .pure a Q
  | query _ ih => exact .query fun u => ih (g u)

end OracleComp

namespace Duplex

variable {F : Type} [Add F] [Zero F] {r c : ℕ}

/-- Operations from the state `st`: each squeeze's elements in order, and the state after. -/
def opsM : DState F r c → List (SpongeOp F) → BlockComp F r c (List (List F) × DState F r c)
  | st, [] => .pure ([], st)
  | st, .absorb xs :: os => (absorb st xs).bind fun st' => opsM st' os
  | st, .squeeze n :: os =>
    (squeeze st n).bind fun p => (fun R => (p.1 :: R.1, R.2)) <$> opsM p.2 os

/-- **Operations from `st` call the permutation at most `callsFrom` times from its positions**,
on every answer of the permutation. -/
theorem queryBound_opsM : ∀ (ops : List (SpongeOp F)) (st : DState F r c),
    (opsM st ops).QueryBound (callsFrom st.pos ops)
  | [], _ => .pure _ 0
  | .absorb xs :: os, st => by
    rw [opsM, callsFrom]
    refine (absorb_queryBound st xs).bind (absorb_ensures st xs) fun st' h => ?_
    rw [show (stepCalls st.pos (.absorb xs)).1 = st'.pos from h.symm]
    exact queryBound_opsM os st'
  | .squeeze n :: os, st => by
    rw [opsM, callsFrom]
    refine (squeeze_queryBound n st).bind (squeeze_ensures n st) fun p h => ?_
    rw [show (stepCalls st.pos (.squeeze n)).1 = p.2.pos from h.symm]
    exact (queryBound_opsM os p.2).map

end Duplex

end ProtogaLattice.RoK

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q : ℕ} [NeZero q]

/-- On DR-008's sponge the counted operations are the operations on values. -/
theorem run_opsM : ∀ (ops : List (RoK.SpongeOp (Fin q))) (st : Duplex.State q),
    (RoK.Duplex.opsM st ops).run Duplex.v1.permute = opsV st ops
  | [], _ => rfl
  | .absorb xs :: os, st => by
    rw [RoK.Duplex.opsM, RoK.OracleComp.run_bind, run_absorb, run_opsM os]
    rfl
  | .squeeze n :: os, st => by
    rw [RoK.Duplex.opsM, RoK.OracleComp.run_bind, run_squeeze, RoK.OracleComp.run_map,
      run_opsM os]
    rfl

theorem length_elemsOfBytes (bs : List UInt8) :
    (Duplex.elemsOfBytes (q := q) bs).length = (bs.length + 7) / 8 := by
  rw [Duplex.elemsOfBytes, List.length_map, List.length_range]

theorem length_elems_bytesOfElems (xs : List (Fin q)) :
    (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems xs)).length = xs.length := by
  rw [length_elemsOfBytes, length_bytesOfElems]
  omega

variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- The statement's payloads as elements, with `d` in the place of the accumulator digest's. -/
def laneStmtElems {w : ℕ} (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) (d : List (Fin q)) :
    List (List (Fin q)) :=
  [Duplex.elemsOfBytes st.pp, Duplex.elemsOfBytes (wordBytes 8 st.index), d,
      Duplex.elemsOfBytes (RqC.encodeVec st.fresh)] ++
    if w = 0 then []
    else [Duplex.elemsOfBytes (encodeFn (fun a : Fin q => wordBytes 8 a.val) (w + w) st.state)]

theorem laneStmtElems_eq {w : ℕ}
    (dig : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w) :
    ((laneStatementAbsorbs dig st).map fun x => Duplex.elemsOfBytes (q := q) x.2) =
      laneStmtElems st (Duplex.elemsOfBytes (dig st.acc)) := by
  unfold laneStatementAbsorbs laneStmtElems
  by_cases hw : w = 0 <;> simp [hw]

/-- **The statement's payloads have the lengths that the step circuits count**, for a `pp` of 4
elements and a digest of 4 elements. -/
theorem laneStmtElems_shape {w : ℕ} (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    {d : List (Fin q)} (hpp : (st.pp.length + 7) / 8 = 4) (hd : d.length = 4) :
    ((laneStmtElems st d).map fun l => List.replicate l.length ()) = stackStmtShape N κ w := by
  have hfresh : (Duplex.elemsOfBytes (q := q) (RqC.encodeVec st.fresh)).length = κ * N := by
    rw [encodeVec_eq, length_elems_bytesOfElems]
    simp [vecElems, rElems, List.length_flatMap, Function.comp_def]
  have hstate : (Duplex.elemsOfBytes (q := q)
      (encodeFn (fun a : Fin q => wordBytes 8 a.val) (w + w) st.state)).length = w + w := by
    rw [encodeFn_wordBytes, length_elems_bytesOfElems, List.length_ofFn]
  unfold laneStmtElems stackStmtShape
  by_cases hw : w = 0 <;>
    simp [hw, hd, hfresh, hstate, length_elemsOfBytes, hpp, length_wordBytes]

omit [NeZero q] in
theorem length_roundElems {k : ℕ} (c : Fin k → Fq2 q r) :
    ((List.ofFn c).flatMap eElems).length = k * 2 := by
  simp [eElems, List.length_flatMap, Function.comp_def]

omit [NeZero q] in
theorem length_vecElems {k : ℕ} (v : Fin k → RqC q N) : (vecElems v).length = k * N := by
  simp [vecElems, rElems, List.length_flatMap, Function.comp_def]

theorem length_elems_encodeRound {k : ℕ} (c : Fin k → Fq2 q r) :
    (Duplex.elemsOfBytes (q := q) (encodeRound c)).length = k * 2 := by
  rw [encodeRound_eq, length_elems_bytesOfElems, length_roundElems]

theorem length_elems_encodeVec {k : ℕ} (v : Fin k → RqC q N) :
    (Duplex.elemsOfBytes (q := q) (RqC.encodeVec v)).length = k * N := by
  rw [encodeVec_eq, length_elems_bytesOfElems, length_vecElems]

omit [NeZero q] in
theorem encodeFn_eq_bytes {α : Type} (g : α → List (Fin q)) (enc : α → List UInt8)
    (henc : ∀ a, enc a = Duplex.bytesOfElems (g a)) (k : ℕ) (f : Fin k → α) :
    encodeFn enc k f = Duplex.bytesOfElems ((List.ofFn f).flatMap g) := by
  rw [show enc = fun a => Duplex.bytesOfElems (g a) from funext henc, encodeFn_bytesOfElems]

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- **The light fold's verifier as a computation on the sponge's permutation**, with the
elements `d` in the place of the accumulator's digest: `laneFsCheck`'s checks in its order, the
transcript's operations from the light step's tag, and the challenges read from the requests'
elements. A fold index at the cap, a proof of another length and a proof that does not decode
are rejected with no call. -/
def laneFsVerifyM (params : List ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (d : List (Fin q)) (bs : List UInt8) :
    RoK.BlockComp (Fin q) Duplex.rate Duplex.capacity
      (Option (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ)) :=
  if L ≤ st.index then .pure none else
  if bs.length ≠ stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t then
    .pure none else
  match decodeStackProof (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
      bs with
  | none => .pure none
  | some π =>
    (fun outs =>
      let ch := stackChallengesOf (r := r) (N := N) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ outs.1
      if laneHolds idx bits b cs st.state st.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0
          π.Y1 π.Y0 then
        some (laneOut idx bits st ch π, st.index + 1)
      else none) <$>
      RoK.Duplex.opsM (Duplex.init (Duplex.tag domainLabel params
          (stackStepPattern N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) ℓ₂ t
            cs.w)))
        (stackOps (laneStmtElems st d) (π.roundBytes.map Duplex.elemsOfBytes)
          (Duplex.elemsOfBytes π.valueBytes) (Duplex.elemsOfBytes π.claimBytes)
          (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)

/-- **On DR-008's sponge the computation returns `laneFsVerify`'s output**, given the elements
of the accumulator's digest. -/
theorem run_laneFsVerifyM (hq : q ≤ 2 ^ 64) (params : List ℕ) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (bs : List UInt8) :
    (laneFsVerifyM params cs b L idx bits st (Duplex.elemsOfBytes
      ((laneHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂ t
        cs.w).digest st.acc)) bs).run Duplex.v1.permute =
      laneFsVerify (laneHash Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂ t cs.w) cs b L
        idx bits st bs := by
  unfold laneFsVerifyM laneFsVerify laneFsCheck
  by_cases hL : L ≤ st.index
  · rw [ite_eq_left hL, ite_eq_left hL]
    rfl
  rw [ite_eq_right hL, ite_eq_right hL]
  by_cases hlen : bs.length ≠
      stackProofLen N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
  · rw [ite_eq_left hlen, ite_eq_left hlen]
    rfl
  rw [ite_eq_right hlen, ite_eq_right hlen]
  cases decodeStackProof (r := r) N ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) t
      bs with
  | none => rfl
  | some π =>
    have hch := laneChallenges_eq_ops hq params hℓ hℓ₂
      (laneHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂ t
        cs.w).digest st π
    rw [laneStmtElems_eq] at hch
    simp only [RoK.OracleComp.run_map, run_opsM]
    rw [show laneChallenges (laneHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁
      (mergedKh b cs.degree) s ℓ₂ t cs.w) st π = _ from hch]
    split <;> rfl

/-- **The light fold's verifier calls the permutation at most `stackStepCalls` times**, on
every statement with a `pp` of 4 elements, every digest of 4 elements, every proof and every
answer of the permutation. -/
theorem queryBound_laneFsVerifyM (params : List ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) {d : List (Fin q)}
    (hpp : (st.pp.length + 7) / 8 = 4) (hd : d.length = 4) (bs : List UInt8) :
    (laneFsVerifyM params cs b L idx bits st d bs).QueryBound
      (stackStepCalls N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) ℓ₂ t
        cs.w) := by
  unfold laneFsVerifyM
  split
  · exact .pure _ _
  split
  · exact .pure _ _
  split
  · exact .pure _ _
  · rename_i π _
    refine RoK.OracleComp.QueryBound.map ?_
    have h := RoK.Duplex.queryBound_opsM (stackOps (laneStmtElems st d)
      (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.valueBytes)
      (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
      (ℓ₀ + ℓ₁) ℓ₂) (Duplex.init (Duplex.tag domainLabel params
        (stackStepPattern N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) ℓ₂ t
          cs.w)))
    have hshape : RoK.Duplex.callsFrom ((0 : Fin 13), Fin.last 12)
        (stackOps (laneStmtElems st d) (π.roundBytes.map Duplex.elemsOfBytes)
          (Duplex.elemsOfBytes π.valueBytes) (Duplex.elemsOfBytes π.claimBytes)
          (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) =
        stackStepCalls N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (mergedKh b cs.degree) (s + 2) ℓ₂ t
          cs.w := by
      rw [callsFrom_stackOps, stackStepCalls, laneStmtElems_shape st hpp hd]
      congr 3
      · simp [StackProof.roundBytes, msgsShape, List.map_ofFn, Function.comp_def,
          length_elems_encodeRound]
      · rw [StackProof.valueBytes, encodeRound_eq, encodeRound_eq, ← bytesOfElems_append,
          length_elems_bytesOfElems, List.length_append, length_roundElems, length_roundElems]
      · rw [StackProof.claimBytes, encodeVec_eq, encodeVec_eq, ← bytesOfElems_append,
          length_elems_bytesOfElems, List.length_append, length_vecElems, length_vecElems]
      · rw [length_elems_encodeVec]
    rw [← hshape]
    exact h

/-- **The refresh fold's verifier as a computation on the sponge's permutation**, with the
elements `d` in the place of the accumulator's digest: `laneRefreshFsCheck`'s checks in its
order, the transcript's operations from the refresh step's tag, and the challenges read from the
requests' elements. A fold index at the cap, a proof of another length, a proof that does not
decode and children that do not recombine are rejected with no call. -/
def laneRefreshFsVerifyM (params : List ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Fin q)) (bs : List UInt8) :
    RoK.BlockComp (Fin q) Duplex.rate Duplex.capacity
      (Option (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N × ℕ)) :=
  if L ≤ st.index then .pure none else
  if bs.length ≠ laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K then
    .pure none else
  match decodeLaneRefreshProof (r := r) N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs with
  | none => .pure none
  | some π =>
    if recomb d π.cms ≠ st.acc.cm then .pure none else
    (fun outs =>
      let ch := refreshChallengesOf (r := r) (N := N) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K outs.1
      if laneRefreshHolds idx bits d b cs st.state st.acc ch.α ch.βlo ch.θ ch.γ ch.ρ ch.lam
          π.msgs π.vf π.vc π.Yf π.Yc then
        some (laneRefreshOut idx bits st ch π, st.index + 1)
      else none) <$>
      RoK.Duplex.opsM (Duplex.init (Duplex.tag refreshDomainLabel params
          (laneRefreshStepPattern N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) ℓ₂ t cs.w K)))
        (refreshOps (laneStmtElems st dig) (π.roundBytes.map Duplex.elemsOfBytes)
          (Duplex.elemsOfBytes π.childBytes) (Duplex.elemsOfBytes π.valueBytes)
          (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
          (ℓ₀ + ℓ₁) ℓ₂ K)

/-- **On DR-008's sponge the computation returns `laneRefreshFsVerify`'s output**, given the
elements of the accumulator's digest. -/
theorem run_laneRefreshFsVerifyM (hq : q ≤ 2 ^ 64) (params : List ℕ) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ)
    (hK : K + 1 < 2 ^ 32) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    (bs : List UInt8) :
    (laneRefreshFsVerifyM params cs d K b L idx bits st (Duplex.elemsOfBytes
      ((laneRefreshHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂
        t cs.w K).digest st.acc)) bs).run Duplex.v1.permute =
      laneRefreshFsVerify (laneRefreshHash Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂
        t cs.w K) cs d K b L idx bits st bs := by
  unfold laneRefreshFsVerifyM laneRefreshFsVerify laneRefreshFsCheck
  by_cases hL : L ≤ st.index
  · rw [ite_eq_left hL, ite_eq_left hL]
    rfl
  rw [ite_eq_right hL, ite_eq_right hL]
  by_cases hlen : bs.length ≠
      laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K
  · rw [ite_eq_left hlen, ite_eq_left hlen]
    rfl
  rw [ite_eq_right hlen, ite_eq_right hlen]
  cases decodeLaneRefreshProof (r := r) N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K bs with
  | none => rfl
  | some π =>
    by_cases hre : recomb d π.cms ≠ st.acc.cm
    · simp only [ite_eq_left hre]
      rfl
    have hch := laneRefreshChallenges_eq_ops hq params hℓ hℓ₂ hK
      (laneRefreshHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) s ℓ₂
        t cs.w K).digest st π
    rw [laneStmtElems_eq] at hch
    simp only [ite_eq_right hre, RoK.OracleComp.run_map, run_opsM]
    rw [show laneRefreshChallenges (laneRefreshHash (q := q) (r := r) Duplex.v1 params N κ ℓ₀ ℓ₁
      (mergedKh b cs.degree) s ℓ₂ t cs.w K) st π = _ from hch]
    split <;> rfl

/-- **The refresh fold's verifier calls the permutation at most `refreshStepCalls` times**, on
every statement with a `pp` of 4 elements, every digest of 4 elements, every proof and every
answer of the permutation. -/
theorem queryBound_laneRefreshFsVerifyM (params : List ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (d K b L : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w)
    {dig : List (Fin q)} (hpp : (st.pp.length + 7) / 8 = 4) (hd : dig.length = 4)
    (bs : List UInt8) :
    (laneRefreshFsVerifyM params cs d K b L idx bits st dig bs).QueryBound
      (refreshStepCalls N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) ℓ₂ t cs.w K) := by
  unfold laneRefreshFsVerifyM
  split
  · exact .pure _ _
  split
  · exact .pure _ _
  split
  · exact .pure _ _
  rename_i π _
  split
  · exact .pure _ _
  refine RoK.OracleComp.QueryBound.map ?_
  have h := RoK.Duplex.queryBound_opsM (refreshOps (laneStmtElems st dig)
    (π.roundBytes.map Duplex.elemsOfBytes) (Duplex.elemsOfBytes π.childBytes)
    (Duplex.elemsOfBytes π.valueBytes) (Duplex.elemsOfBytes π.claimBytes)
    (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (Duplex.init (Duplex.tag refreshDomainLabel params
      (laneRefreshStepPattern N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) ℓ₂ t cs.w K)))
  have hshape : RoK.Duplex.callsFrom ((0 : Fin 13), Fin.last 12)
      (refreshOps (laneStmtElems st dig) (π.roundBytes.map Duplex.elemsOfBytes)
        (Duplex.elemsOfBytes π.childBytes) (Duplex.elemsOfBytes π.valueBytes)
        (Duplex.elemsOfBytes π.claimBytes) (Duplex.elemsOfBytes (RqC.encodeVec π.F)) ℓ₀
        (ℓ₀ + ℓ₁) ℓ₂ K) =
      refreshStepCalls N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) ℓ₂ t cs.w K := by
    rw [callsFrom_refreshOps, refreshStepCalls, laneStmtElems_shape st hpp hd]
    congr 3
    · simp [LaneRefreshProof.roundBytes, msgsShape, List.map_ofFn, Function.comp_def,
        length_elems_encodeRound]
    · rw [LaneRefreshProof.childBytes, encodeFn_eq_bytes vecElems _ encodeVec_eq,
        length_elems_bytesOfElems, length_flatMap_ofFn length_vecElems]
    · rw [LaneRefreshProof.valueBytes, encodeRound_eq,
        encodeFn_eq_bytes (fun c => (List.ofFn c).flatMap eElems) _ encodeRound_eq,
        ← bytesOfElems_append, length_elems_bytesOfElems, List.length_append, length_roundElems,
        length_flatMap_ofFn length_roundElems]
    · rw [LaneRefreshProof.claimBytes, encodeVec_eq, encodeFn_eq_bytes vecElems _ encodeVec_eq,
        ← bytesOfElems_append, length_elems_bytesOfElems, List.length_append, length_vecElems,
        length_flatMap_ofFn length_vecElems]
    · rw [length_elems_encodeVec]
  rw [← hshape]
  exact h

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec.Circuit

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N]

section Lattice

variable (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- **The two-slot fold verifier as a computation on the fixed sponge's permutation**, given
the elements `ds` of both lattice accumulators' digests: the schedule's checks, then the light
or the refresh fold's verifier on the selected slot with that slot's digest. -/
def foldM (key : X.shape.Key) (U : Running X.shape.Acc) (u : Fresh X.shape.Inst)
    (π : X.shape.LightProof ⊕ X.shape.RefreshProof) (ds : Slots (List (Fin q))) :
    SpongeComp q (Option (Running X.shape.Acc)) :=
  if u.kind = U.schedule.previous ∧ proofKind π = U.schedule.kind X.cap ∧
      U.schedule.activeDepth ≤ X.cap then
    (fun o => (o.map Prod.fst).map (U.next X.cap)) <$>
      match π with
      | .inl bs => laneFsVerifyM X.params (X.cs u.kind) X.b X.cap X.idx X.bits
          (X.statement key u.kind U.schedule.activeDepth U.active u.inst)
          (ds.get U.schedule.previous) bs
      | .inr bs => laneRefreshFsVerifyM X.params (X.cs u.kind) 3 X.K X.b (X.cap + 1) X.idx X.bits
          (X.statement key u.kind U.schedule.activeDepth U.active u.inst)
          (ds.get U.schedule.previous) bs
  else .pure none

/-- **On DR-008's sponge the computation returns the two-slot fold verifier's output**, given
the elements of both accumulators' digests. -/
theorem run_foldM (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (key : X.shape.Key) (U : Running X.shape.Acc)
    (u : Fresh X.shape.Inst) (π : X.shape.LightProof ⊕ X.shape.RefreshProof) :
    (X.foldM key U u π ⟨Duplex.elemsOfBytes (X.digest U.slots.light),
      Duplex.elemsOfBytes (X.digest U.slots.refresh)⟩).run X.sponge.permute =
      TwoSlot.verify X.cap X.folds key U u π := by
  have hd : (⟨Duplex.elemsOfBytes (X.digest U.slots.light),
      Duplex.elemsOfBytes (X.digest U.slots.refresh)⟩ : Slots (List (Fin q))).get
        U.schedule.previous = Duplex.elemsOfBytes (X.digest U.active) := by
    unfold Running.active
    cases U.schedule.previous <;> rfl
  unfold foldM TwoSlot.verify
  split
  · rw [OracleComp.run_map, hd]
    rcases π with bs | bs
    · have h := run_laneFsVerifyM (r := r) hq X.params hℓ hℓ₂ (X.cs u.kind) X.b X.cap X.idx
        X.bits (X.statement key u.kind U.schedule.activeDepth U.active u.inst) bs
      rw [← hX] at h
      exact congrArg (fun o => (o.map Prod.fst).map (U.next X.cap)) h
    · have h := run_laneRefreshFsVerifyM (r := r) hq X.params hℓ hℓ₂ (X.cs u.kind) 3 X.K X.b
        (X.cap + 1) hK X.idx X.bits
        (X.statement key u.kind U.schedule.activeDepth U.active u.inst) bs
      rw [← hX] at h
      exact congrArg (fun o => (o.map Prod.fst).map (U.next X.cap)) h
  · rfl

/-- **The fixed-sponge calls of the last fold's verifier**: the larger of the light step's and
the refresh step's transcript, over both kinds of fresh instance. A term of the instance's sizes
alone. -/
def foldCalls : ℕ :=
  max (max (stackStepCalls N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree)
        (mergedKh X.b (X.cs .light).degree) (s + 2) ℓ₂ t X.w)
      (stackStepCalls N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .refresh).degree)
        (mergedKh X.b (X.cs .refresh).degree) (s + 2) ℓ₂ t X.w))
    (max (refreshStepCalls N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .light).degree) (s + 2) ℓ₂ t X.w X.K)
      (refreshStepCalls N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs .refresh).degree) (s + 2) ℓ₂ t X.w X.K))

/-- **The last fold's verifier calls the fixed sponge's permutation at most `foldCalls`
times**, on every key, running instance, fresh instance and proof, every two digests of 4
elements and every answer of the permutation. -/
theorem queryBound_foldM (key : X.shape.Key) (U : Running X.shape.Acc) (u : Fresh X.shape.Inst)
    (π : X.shape.LightProof ⊕ X.shape.RefreshProof) {ds : Slots (List (Fin q))}
    (hl : ds.light.length = 4) (hr : ds.refresh.length = 4) :
    (X.foldM key U u π ds).QueryBound X.foldCalls := by
  have hd : (ds.get U.schedule.previous).length = 4 := by
    cases U.schedule.previous
    · exact hl
    · exact hr
  have hpp : ((X.statement key u.kind U.schedule.activeDepth U.active u.inst).pp.length + 7) / 8 =
      4 := by
    show ((Duplex.bytesOfElems (List.ofFn (key.get u.kind))).length + 7) / 8 = 4
    rw [length_bytesOfElems, List.length_ofFn]
  unfold foldM
  split
  · refine OracleComp.QueryBound.map ?_
    rcases π with bs | bs
    · refine (queryBound_laneFsVerifyM X.params (X.cs u.kind) X.b X.cap X.idx X.bits _ hpp hd
        bs).mono ?_
      unfold foldCalls
      cases u.kind
      · exact le_max_of_le_left (le_max_left _ _)
      · exact le_max_of_le_left (le_max_right _ _)
    · refine (queryBound_laneRefreshFsVerifyM X.params (X.cs u.kind) 3 X.K X.b (X.cap + 1) X.idx
        X.bits _ hpp hd bs).mono ?_
      unfold foldCalls
      cases u.kind
      · exact le_max_of_le_right (le_max_left _ _)
      · exact le_max_of_le_right (le_max_right _ _)
  · exact .pure _ _

end Lattice

namespace VariantR

variable {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The state hash of variant R with the elements of both lattice accumulators' digests**,
which the last fold's verifier absorbs one of. -/
def stateHashWithM (h : HashInput R.types) :
    SpongeComp q (Slots (List (Fin q)) × (Fin X.w → Fin q)) :=
  (X.digestElemsM h.running.1.slots.light).bind fun dl =>
    (X.digestElemsM h.running.1.slots.refresh).bind fun dr =>
      (fun (out : List (Fin q)) =>
        ((⟨dl, dr⟩ : Slots (List (Fin q))), fun (j : Fin X.w) => out.getD j.val 0)) <$>
        RoK.Duplex.hash (Duplex.rootOf R.stateTag) (R.stateElemsWith h dl dr) X.w

omit [Fact (NonSquare q r)] [NeZero N] in
theorem run_stateHashWithM (h : HashInput R.types) :
    (R.stateHashWithM h).run X.sponge.permute =
      (⟨Duplex.elemsOfBytes (X.digest h.running.1.slots.light),
        Duplex.elemsOfBytes (X.digest h.running.1.slots.refresh)⟩, R.stateHash h) := by
  rw [stateHashWithM, OracleComp.run_bind, OracleComp.run_bind, X.run_digestElemsM,
    X.run_digestElemsM, OracleComp.run_map, ← R.stateElems_eq]
  rfl

omit [Fact (NonSquare q r)] [NeZero N] in
theorem queryBound_stateHashWithM (h : HashInput R.types) :
    (R.stateHashWithM h).QueryBound R.stateCalls ∧
      (R.stateHashWithM h).Ensures fun a => a.1.light.length = 4 ∧ a.1.refresh.length = 4 := by
  refine ⟨(X.queryBound_digestElemsM _).1.bind (X.queryBound_digestElemsM _).2 fun dl hl =>
    (X.queryBound_digestElemsM _).1.bind (X.queryBound_digestElemsM _).2 fun dr hr => ?_,
    (X.queryBound_digestElemsM _).2.bind fun dl hl =>
      (X.queryBound_digestElemsM _).2.bind fun dr hr =>
        OracleComp.Ensures.map (OracleComp.Ensures.of_forall (fun _ => ⟨hl, hr⟩) _)⟩
  have h' := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf R.stateTag)
    (R.stateElemsWith h dl dr) X.w).map
    (f := fun (out : List (Fin q)) =>
      ((⟨dl, dr⟩ : Slots (List (Fin q))), fun (j : Fin X.w) => out.getD j.val 0))
  rwa [R.length_stateElemsWith h hl hr] at h'

/-- **Every read of the fixed sponge by the deployed final verifier, as one computation**: the
state hash with both lattice accumulators' digests, both pending chains, the digest of the hash
accumulator read for each kind, and the last fold's verifier on the digest that the state hash
computed, under the key `key`. It returns the digests and the fold verifier's output. -/
def spongeM (key : X.shape.Key) (claim : Claim R.types (Slots X.shape.AccWitness × R.Final))
    (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)) :
    SpongeComp q (R.Digests × Option (Running X.shape.Acc)) :=
  (R.stateHashWithM ⟨key, claim.steps, claim.z0, claim.zn, p.running⟩).bind fun a =>
    (R.pendChainM (p.decider.2.pending .light)).bind fun pl =>
      (R.pendChainM (p.decider.2.pending .refresh)).bind fun pr =>
        (R.readM p.decider.2 .light).bind fun al =>
          (R.readM p.decider.2 .refresh).bind fun ar =>
            (X.foldM key p.running.1 p.fresh p.proof.1 a.1).bind fun U =>
              .pure (⟨a.2, fun kind => match kind with | .light => pl | .refresh => pr,
                fun kind => match kind with | .light => al | .refresh => ar⟩, U)

/-- **On DR-008's sponge the computation returns the digests that `RAccepts` reads and the
two-slot fold verifier's output.** -/
theorem run_spongeM (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (key : X.shape.Key)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final))
    (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.spongeM key claim p).run X.sponge.permute =
      ((R.digestsM ⟨key, claim.steps, claim.z0, claim.zn, p.running⟩
          p.decider.2).run X.sponge.permute,
        TwoSlot.verify X.cap X.folds key p.running.1 p.fresh p.proof.1) := by
  simp only [spongeM, OracleComp.run_bind, OracleComp.run_pure', R.run_stateHashWithM,
    R.run_pendChainM, R.run_readM, R.run_digestsM, X.run_foldM hX hq hℓ hℓ₂ hK]
  congr 2 <;> funext kind <;> cases kind <;> rfl

/-- **The fixed-sponge calls of one deployed final verification**: the digests' and the last
fold's verifier's. -/
def spongeCalls : ℕ :=
  R.digestCalls + X.foldCalls

/-- **The deployed final verifier's reads of the fixed sponge take at most `spongeCalls` calls
of its permutation**, for a final proof whose pending lists are within the cap, on every claim
every key and every answer of the permutation. -/
theorem queryBound_spongeM (key : X.shape.Key)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final))
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hf : p.decider.2.Short R) :
    (R.spongeM key claim p).QueryBound R.spongeCalls := by
  have triv : ∀ {α : Type} (A : SpongeComp q α), A.Ensures fun _ => True := fun A =>
    OracleComp.Ensures.of_forall (fun _ => trivial) A
  have pend : ∀ kind, (R.pendChainM (p.decider.2.pending kind)).QueryBound
      ((X.cap + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := fun kind =>
    (R.queryBound_pendChainM _).mono (Nat.mul_le_mul_right _ (Nat.succ_le_succ (hf kind)))
  have h := (R.queryBound_stateHashWithM _).1.bind (R.queryBound_stateHashWithM
      ⟨key, claim.steps, claim.z0, claim.zn, p.running⟩).2 fun a ha =>
    (pend .light).bind (triv _) fun pl _ =>
      (pend .refresh).bind (triv _) fun pr _ =>
        (R.queryBound_readM p.decider.2 .light).bind (triv _) fun al _ =>
          (R.queryBound_readM p.decider.2 .refresh).bind (triv _) fun ar _ =>
            (X.queryBound_foldM key p.running.1 p.fresh p.proof.1 ha.1 ha.2).bind
              (triv _) fun U _ => .pure (((⟨a.2, fun kind => match kind with
                | .light => pl | .refresh => pr, fun kind => match kind with
                | .light => al | .refresh => ar⟩ : R.Digests), U)) 0
  refine h.mono (le_of_eq ?_)
  simp only [spongeCalls, digestCalls, Nat.add_zero, Nat.add_assoc]

/-- A query of the deployed final verifier: a state of the fixed sponge's permutation, or a
state of the certificates' permutation. -/
abbrev Query (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (rt : ℕ) : Type :=
  Block (Fin q) Duplex.rate Duplex.capacity ⊕ Block (ZMod q) rt cp

/-- **The whole final verifier of variant R under the key `key` as one counted computation.**
Its queries are calls of the fixed sponge's permutation (`Sum.inl`) and of the certificates'
permutation (`Sum.inr`), and its result is the proposition that the remaining checks hold, which
read neither.

* A claim with no proof makes no call: it is accepted when it is of no step.
* A claim with a proof whose pending lists exceed the cap is rejected with no call.
* Otherwise `spongeM` computes every digest and runs the last fold's verifier, `finalCheckM`
  runs the certificate checks, and the result asks: the claim has a step, the fresh instance
  carries the state hash, the fold verifier's output passes the lattice final check, the
  certificate checks pass, the final proof matches the digests, and the claim has fewer than `q`
  steps. -/
noncomputable def verifierWithM (key : X.shape.Key)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    OracleComp (R.Query rt) (R.Query rt) Prop :=
  match claim.proof with
  | none => .pure (claim.steps = 0 ∧ claim.zn = claim.z0 ∧ claim.steps < q)
  | some p =>
    if (p.decider.2.pending .light).length ≤ X.cap ∧
        (p.decider.2.pending .refresh).length ≤ X.cap then
      ((R.spongeM key claim p).embed Sum.inl (Sum.elim id fun _ => 0)).bind fun a =>
        ((R.finalCheckM (rt := rt) p.decider.2).embed Sum.inr (Sum.elim (fun _ => 0) id)).bind
          fun ok => .pure (0 < claim.steps ∧ R.scheme.out p.fresh = a.1.state ∧
            (∃ U, a.2 = some U ∧ X.finalCheck claim.steps U p.decider.1) ∧ ok = true ∧
            p.decider.2.Matches R p.running p.fresh a.1 ∧ claim.steps < q)
    else .pure False

/-- **The whole deployed final verifier of variant R as one counted computation**:
`verifierWithM` under the scheme's key, a constant of the parameter set. -/
noncomputable def verifierM (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    OracleComp (R.Query rt) (R.Query rt) Prop :=
  R.verifierWithM R.scheme.key claim

/-- **The deployed final verifier accepts a claim on `O` exactly when the counted verifier
returns a true proposition**, with DR-008's sponge answering its calls of the fixed sponge and
`O` its calls of the certificates' permutation. -/
theorem rAccepts_iff_verifierM (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.RAccepts O claim ↔ (R.verifierM claim).run (Sum.map X.sponge.permute O) := by
  rw [R.rAccepts_iff O claim]
  unfold verifierM verifierWithM
  cases claim.proof with
  | none => exact Iff.rfl
  | some p =>
    have hshort : p.decider.2.Short R ↔ (p.decider.2.pending .light).length ≤ X.cap ∧
        (p.decider.2.pending .refresh).length ≤ X.cap :=
      ⟨fun h => ⟨h .light, h .refresh⟩, fun h kind => by cases kind; exacts [h.1, h.2]⟩
    have hverify : (∃ U, R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh
        p.proof = some U ∧ X.finalCheck claim.steps U.1 p.decider.1) ↔
        ∃ U, TwoSlot.verify X.cap X.folds R.scheme.key p.running.1 p.fresh p.proof.1 = some U ∧
          X.finalCheck claim.steps U p.decider.1 := by
      constructor
      · rintro ⟨U, hU, hfin⟩
        exact ⟨U.1, ((R.verify_eq_some_iff ..).mp hU).1, hfin⟩
      · rintro ⟨U, hU, hfin⟩
        exact ⟨(U, R.next p.running.1 p.running.2 p.fresh p.proof.2),
          (R.verify_eq_some_iff ..).mpr ⟨hU, rfl⟩, hfin⟩
    dsimp only
    by_cases hs : (p.decider.2.pending .light).length ≤ X.cap ∧
        (p.decider.2.pending .refresh).length ≤ X.cap
    · rw [ite_eq_left hs]
      simp only [OracleComp.run_bind, OracleComp.run_embed, OracleComp.run_pure']
      rw [show (fun t => Sum.elim id (fun _ => 0) (Sum.map X.sponge.permute O (Sum.inl t))) =
          X.sponge.permute from rfl,
        show (fun t => Sum.elim (fun _ => 0) id (Sum.map X.sponge.permute O (Sum.inr t))) = O
          from rfl, R.run_spongeM hX hq hℓ hℓ₂ hK R.scheme.key, hverify, hshort]
      tauto
    · rw [ite_eq_right hs]
      exact iff_of_false (fun h => hs (hshort.mp h.2.2.2.2.2.1)) id

/-- **One final verification under any key makes at most `spongeCalls + finalCalls` permutation
calls**, of the fixed sponge and of the certificates' permutation together, on every claim, of
any number of steps, and on every answer of either permutation. -/
theorem queryBound_verifierWithM (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (key : X.shape.Key)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.verifierWithM (rt := rt) key claim).QueryBound (R.spongeCalls + R.finalCalls rt) := by
  unfold verifierWithM
  cases claim.proof with
  | none => exact .pure _ _
  | some p =>
    dsimp only
    by_cases hs : (p.decider.2.pending .light).length ≤ X.cap ∧
        (p.decider.2.pending .refresh).length ≤ X.cap
    · rw [ite_eq_left hs]
      have hf : p.decider.2.Short R := fun kind => by cases kind; exacts [hs.1, hs.2]
      exact ((R.queryBound_spongeM key claim hf).embed _ _).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun a _ =>
          (Nat.add_zero (R.finalCalls rt) ▸
            ((R.finalCheckM_queryBound hr hw hmid p.decider.2).embed _ _).bind
              (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun ok _ => .pure _ 0)
    · rw [ite_eq_right hs]
      exact .pure _ _

/-- **One deployed final verification makes at most `spongeCalls + finalCalls` permutation
calls** once it holds the key. -/
theorem queryBound_verifierM (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.verifierM (rt := rt) claim).QueryBound (R.spongeCalls + R.finalCalls rt) :=
  R.queryBound_verifierWithM hr hw hmid R.scheme.key claim

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
