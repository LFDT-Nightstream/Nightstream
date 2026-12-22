import ProtogaLattice.Proofs.IVC.Scheme.Key28Complete

/-! # The assembled circuit and the nonce-aware byte verifier -/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC Circuit
open scoped Matrix
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000
set_option maxHeartbeats 900000

namespace Key28

variable {ℓz : ℕ} (Y : Key28Shape ℓz)

def attach (a : Circuit.Key28.Advice) (i : Input Y.types) (o : Output Y.types) :
    Input (types Y) × Output (types Y) :=
  (⟨i.key, i.iteration, i.z0, i.zi, i.running, i.fresh, i.witness, i.proof, a⟩,
    ⟨o.zNext, o.runningNext, o.x⟩)

def read (env : Env Q) : Input (types Y) × Output (types Y) :=
  attach Y (Circuit.Key28.adviceAt Y env) (Circuit.Key28.read Y env).1 (Circuit.Key28.read Y env).2

theorem transition (hp : Circuit.Key28.ValidProfile Y) (a : Circuit.Key28.Advice)
    (i : Input Y.types) (o : Output Y.types) (h : (v2SamplerT27B8.scheme Y a).Transition i o)
    (ha : Circuit.Key28.ValidAdvice Y i a) (hq : i.iteration < Q) :
    (scheme Y).Transition (attach Y a i o).1 (attach Y a i o).2 := by
  obtain ⟨hv, hz, hx, hc⟩ := h
  refine ⟨hv, hz, hx, ?_⟩
  rcases hc with h0 | ⟨hi,ho,he⟩
  · exact Or.inl h0
  refine Or.inr ⟨hi, ho, ?_⟩
  unfold Circuit.Key28.ValidAdvice at ha
  rw [Circuit.Key28.inputStatement_pos Y i hi hq] at ha
  exact (v2Key28FsVerify_encode Y (Circuit.Key28.priorStatement Y i) hp i.proof a ha).trans he

theorem fresh_write (z : Fin (2 ^ ℓz) → Fin Q) (hs : Y.dk.cs.satC z = true)
    (w : Y.types.FreshWitness) (hd : ∀ j, RqC.infNorm (w j) ≤ 3)
    (he : Y.lay.decodeLaneCBase 7 w = z) :
    fresh Y (Y.key *ᵥ w, Y.dk.cs.pubOf z) w := by
  have eq : RadixSeven.pubZC Y.lay Y.dk.cs (Y.dk.cs.pubOf z) w = z := by
    funext c
    unfold RadixSeven.pubZC
    split
    · exact Y.dk.cs.pubAt_pubOf z ‹_›
    exact congrFun he c
  unfold fresh
  dsimp only
  refine ⟨Eq.refl _, hd, ?_⟩
  exact (congrArg Y.dk.cs.satC eq).trans hs

theorem fresh_read (u : Y.types.Fresh) (w : Y.types.FreshWitness) (hw : Y.dk.cs.w = 4)
    (hf : fresh Y u w) :
    ∃ z, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) ∧ Y.dk.cs.pubOf z = u.2 ∧
      Y.dk.cs.satC z = true ∧ circuitEnv z = circuitEnv (Y.lay.decodeLaneCBase 7 w) := by
  refine ⟨RadixSeven.pubZC Y.lay Y.dk.cs u.2 w, ?_, ?_, hf.2.2, ?_⟩
  · intro j hj
    have hc : (binEquiv ℓz).symm j = fun _ => false :=
      (binEquiv_eq_zero_iff ℓz _).mp (by rw [Equiv.apply_symm_apply]; exact hj)
    simp [RadixSeven.pubZC, FqCCS.isPub, hj, LaneLayoutC.decodeLaneCBase,
      LaneLayoutC.decodeAtBase, hc]
  · funext i
    have ht := Y.dk.two_w_lt
    have hi : i.val + 1 < 2 ^ ℓz := by omega
    have hp : Y.dk.cs.isPub ⟨i.val + 1, hi⟩ = true := by
      simp only [FqCCS.isPub, decide_eq_true_eq]
      omega
    have hc : 0 < (⟨i.val + 1, hi⟩ : Fin (2 ^ ℓz)).val ∧
        (⟨i.val + 1, hi⟩ : Fin (2 ^ ℓz)).val ≤ Y.dk.cs.w + Y.dk.cs.w :=
      ⟨by simp, by simp only; omega⟩
    simp only [FqCCS.pubOf, dite_eq_left hi, RadixSeven.pubZC, hp, ↓reduceIte, FqCCS.pubAt,
      dite_eq_left hc]
    exact congrArg u.2 (Fin.ext (by simp))
  · funext c
    simp only [circuitEnv, Poseidon2.zAt, RadixSeven.pubZC, FqCCS.isPub, hw]
    split
    · rw [ite_eq_right (by simp)]
    rfl

end Key28

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
local notation "Y" => v2Key28LaneBase h8 seed B spans

def v2Key28LaneIVC := Circuit.Key28.assembled h8 Y

local notation "X" => v2Key28LaneIVC h8 seed B spans

noncomputable def v2Key28LaneScheme := Key28.scheme X

theorem key28_link (a : Circuit.Key28.Advice) :
    (v2SamplerT27B8.scheme X a).verify = (v2SamplerT27B8.scheme Y a).verify := by
  funext k i U u π
  let rs := assemble (rows (Circuit.Key28.ops Y)) (laneZiColumn Y) (Circuit.Key28.lastCol Y) B
  have eq := laneHolds_linkedCCS (q := Q) (r := 2) (N := 64) (κ := 16) (t := 1)
    (ℓ₁ := 18) (ℓz := ℓz) (Y).idx (Y).bits 4 4 rs
  let x : Circuit.Key28.Statement Y := ⟨Duplex.bytesOfElems (List.ofFn k), i, U, u.1, u.2⟩
  let ch := v2SamplerT27B8.replay (r := 2) (ℓ₀ := 6) (ℓ₁ := 18) (ℓ₂ := 3) a
    (SamplerContract.requestsWith Y a x π)
  change (if i < 64 ∧ laneHolds (Y).idx (Y).bits 4 (linkedCCS (2^(6+18)) 4 rs (2^ℓz))
    u.2 U ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 = true then
    some (laneOut (Y).idx (Y).bits x ch π) else none) = _
  rw [eq]
  rfl

theorem key28_transition (a : Circuit.Key28.Advice) (i : Input (Y).types) (o : Output (Y).types) :
    (v2SamplerT27B8.scheme X a).Transition i o ↔ (v2SamplerT27B8.scheme Y a).Transition i o := by
  unfold Scheme.Transition
  rw [key28_link]
  dsimp only [SamplerContract.scheme, LaneIVC.scheme, LaneIVC.schemeWithEquality, LaneIVC.valid,
    LaneIVC.F, LaneIVC.stateHash, LaneIVC.stateElems, LaneIVC.stateTag, LaneIVC.xof, laneHash,
    v2Key28LaneIVC, Circuit.Key28.assembled, LaneIVC.withCCS, v2Key28LaneBase, linkedCCS, compile]
  exact Iff.rfl

theorem key28_profile : Circuit.Key28.ValidProfile X := ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem key28_encodes (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans) :
    Key28.Encodes X (Circuit.Key28.write Y) := by
  intro a i o tr hi ha
  have hq : i.iteration + 1 < Q := by have := v1_hk; omega
  have h := (key28_transition h8 seed B spans a i o).mp tr
  have hon := Circuit.Key28.honest_initial Y i o a (Nat.lt_of_succ_lt hq) ha
  obtain ⟨sat, out⟩ := v2Key28_fprime_encodes h8 seed B spans fits a i o h hq hon
  have enc := v2Key28_radix_encoding h8 seed B spans fits hs a i o h
  exact ⟨Key28.fresh_write X _ sat _ enc.1 enc.2, out⟩

end ProtogaLattice.Exec.IVC
