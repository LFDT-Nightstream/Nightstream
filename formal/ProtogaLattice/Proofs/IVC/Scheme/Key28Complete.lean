import ProtogaLattice.Proofs.IVC.Scheme.Key28Prover

/-! # Construction 2 completeness on the rank-16 lane cube -/

namespace ProtogaLattice.Exec.IVC.Key28

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC Circuit
open scoped Matrix
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

variable {n : ℕ} (X : Key28Shape n)
local notation "A" => Circuit.Key28.Advice

def types : Types := { X.types with Proof := X.types.Proof × Circuit.Key28.Advice }

noncomputable def scheme : Scheme (types X) where
  key := X.ppElems
  verify k i U u π := v2Key28FsVerify X
    ⟨Duplex.bytesOfElems (List.ofFn k), i, U, u.1, u.2⟩ (Circuit.Key28.encode X π.1 π.2)
  default := laneInitAcc
  step := X.F
  valid := X.valid
  hash h := X.stateHash ⟨h.key, h.iteration, h.z0, h.current, h.running⟩
  out := X.scheme.out
  decEq := Classical.decEq _

abbrev Writer := A → Input X.types → Output X.types → Fin (2 ^ n) → Fin Q

def Encodes (write : Writer X) : Prop :=
  ∀ a i o, (v2SamplerT27B8.scheme X a).Transition i o → i.iteration < 64 →
    Circuit.Key28.ValidAdvice X i a →
    let z := write a i o
    let w := X.lay.encodeLaneCBase 7 z
    fresh X (X.key *ᵥ w, X.dk.cs.pubOf z) w ∧ X.dk.cs.outOf z = o.x

structure Frame where
  prior : X.types.Running
  u : X.types.Fresh
  π : X.types.Proof
  a : A
  acc : X.types.Running
  W : X.types.RunningWitness

variable (z0 : X.types.State)

def input (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Input X.types :=
  ⟨X.ppElems, i, z0, z, f.prior, f.u, ω, f.π⟩

def output (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Output X.types :=
  ⟨X.F z ω, f.acc, X.stateHash ⟨X.ppElems, i + 1, z0, X.F z ω, f.acc⟩⟩

def start : Frame X :=
  let i : Input X.types := ⟨X.ppElems, 0, z0, z0, laneInitAcc, (0, 0), 0, X.zeroProof⟩
  let a := chooseAdvice 28 (SamplerContract.requests X (Circuit.Key28.inputStatement X i) X.zeroProof)
  ⟨laneInitAcc, (0, 0), X.zeroProof, a, laneInitAcc, 0⟩

def statement (i : ℕ) (U : X.types.Running) (u : X.types.Fresh) : Circuit.Key28.Statement X :=
  ⟨Duplex.bytesOfElems (List.ofFn X.ppElems), i, U, u.1, u.2⟩

def fold (i : ℕ) (U : X.types.Running) (W : X.types.RunningWitness)
    (u : X.types.Fresh) (w : X.types.FreshWitness) : Frame X :=
  let x := statement X i U u
  let π := proof X x W w
  let a := chooseAdvice 28 (SamplerContract.requests X x π)
  let ch := challenges X x π a
  ⟨U, u, π, a, laneOut X.idx X.bits x ch π, W + ch.c • w⟩

variable (write : Writer X)

def advance (i : ℕ) (z : X.types.State) (f : Frame X) (ω : X.types.Witness) : Frame X :=
  let assignment := write f.a (input X z0 i z f ω) (output X z0 i z f ω)
  let w := X.lay.encodeLaneCBase 7 assignment
  fold X i f.acc f.W (X.key *ᵥ w, X.dk.cs.pubOf assignment) w

def Ready (i : ℕ) (z : X.types.State) (f : Frame X) : Prop :=
  Running X (i * 384) f.acc f.W ∧
    (∀ ω, Circuit.Key28.ValidAdvice X (input X z0 i z f ω) f.a) ∧
    (i = 0 ∧ z = z0 ∧ f.acc = laneInitAcc ∨
      0 < i ∧ X.scheme.out f.u = X.stateHash ⟨X.ppElems, i, z0, z, f.prior⟩ ∧
      v2Key28FsVerify X (statement X (i - 1) f.prior f.u)
        (Circuit.Key28.encode X f.π f.a) = some f.acc)

theorem frame_advice (i : ℕ) (z : X.types.State) (U : X.types.Running)
    (u : X.types.Fresh) (π : X.types.Proof) (a : A)
    (acc : X.types.Running) (W : X.types.RunningWitness)
    (x : Circuit.Key28.Statement X)
    (he : ∀ ω, Circuit.Key28.inputStatement X (input X z0 i z ⟨U,u,π,a,acc,W⟩ ω) = x)
    (ha : v2SamplerT27B8.HonestRequests 28 (SamplerContract.requests X x π) a) :
    ∀ ω, Circuit.Key28.ValidAdvice X (input X z0 i z ⟨U,u,π,a,acc,W⟩ ω) a := by
  intro ω
  unfold Circuit.Key28.ValidAdvice
  rw [he]
  exact ha

theorem start_ready (hex : NonceExists) : Ready X z0 0 z0 (start X z0) := by
  let i : Input X.types := ⟨X.ppElems, 0, z0, z0, laneInitAcc, (0, 0), 0, X.zeroProof⟩
  let x := Circuit.Key28.inputStatement X i
  let a := chooseAdvice 28 (SamplerContract.requests X x X.zeroProof)
  have h := frame_advice X z0 0 z0 laneInitAcc (0, 0) X.zeroProof a laneInitAcc 0 x
    (fun _ => rfl) (advice_pass hex 28 (SamplerContract.requests X x X.zeroProof))
  unfold start Ready
  dsimp only
  exact ⟨RadixSeven.laneInitAcc_valid X.lay X.idx X.bits X.dk.cs X.key, h,
    Or.inl ⟨rfl, rfl, rfl⟩⟩

variable (hs : X.sponge = Duplex.v1) (hp : Circuit.Key28.ValidProfile X) (hex : NonceExists)
  (hw : Encodes X write)

include hs hp hex in
theorem fold_ready (i : ℕ) (hi : i < 64) (z : X.types.State) (U : X.types.Running)
    (W : X.types.RunningWitness) (u : X.types.Fresh) (w : X.types.FreshWitness)
    (hr : Running X (i * 384) U W) (hf : fresh X u w)
    (ho : X.scheme.out u = X.stateHash ⟨X.ppElems, i+1, z0, z, U⟩) :
    Ready X z0 (i+1) z (fold X i U W u w) := by
  let x := statement X i U u
  let π := proof X x W w
  let a := chooseAdvice 28 (SamplerContract.requests X x π)
  have ha := advice_pass hex 28 (SamplerContract.requests X x π)
  have hq : i + 1 < Q := by have := v1_hk; omega
  have hx : x.index < X.L := by rw [hp.2.2.2.1]; exact hi
  obtain ⟨hv, hdec⟩ := fold_complete X hs hp x hx W w (i * 384) hr hf a ha
  let ch := challenges X x π a
  have hadv := frame_advice X z0 (i+1) z U u π a (laneOut X.idx X.bits x ch π)
    (W + ch.c • w) x (fun ω => by
      rw [Circuit.Key28.inputStatement_pos X _ (Nat.succ_pos i) hq]
      rfl) ha
  unfold Ready fold
  dsimp only
  rw [Nat.succ_mul]
  exact ⟨hdec, hadv, Or.inr ⟨Nat.succ_pos _, ho, hv⟩⟩

include hp in
theorem ready_transition (i : ℕ) (z : X.types.State) (f : Frame X)
    (h : Ready X z0 i z f) (ω : X.types.Witness) (hv : X.valid z ω) :
    (v2SamplerT27B8.scheme X f.a).Transition (input X z0 i z f ω) (output X z0 i z f ω) := by
  refine ⟨hv, rfl, rfl, ?_⟩
  rcases h.2.2 with h0 | ⟨hi, ho, hcheck⟩
  · exact Or.inl h0
  · refine Or.inr ⟨hi, ho, ?_⟩
    obtain ⟨_, π, a, hd, hon, _⟩ := v2Key28FsVerify_bound X _ hcheck
    rw [Circuit.Key28.decode_encode] at hd
    cases Option.some.inj hd
    rw [v2Key28FsVerify_encode X _ hp _ _ hon] at hcheck
    exact hcheck

include hs hp hex hw in
theorem advance_ready (i : ℕ) (hi : i < 64) (z : X.types.State) (f : Frame X)
    (h : Ready X z0 i z f) (ω : X.types.Witness) (hv : X.valid z ω) :
    Ready X z0 (i+1) (X.F z ω) (advance X z0 write i z f ω) := by
  have he := hw f.a _ _ (ready_transition X z0 hp i z f h ω hv) hi (h.2.1 ω)
  exact fold_ready X z0 hs hp hex i hi _ _ _ _ _ h.1 he.1 he.2

def run : List X.types.Witness → ℕ → X.types.State → Frame X → Frame X
  | [], _, _, f => f
  | ω :: ws, i, z, f => run ws (i+1) (X.F z ω) (advance X z0 write i z f ω)

include hs hp hex hw in
theorem run_ready (ws : List X.types.Witness) (i : ℕ) (z : X.types.State) (f : Frame X)
    (h : Ready X z0 i z f) (hl : i + ws.length ≤ 64) (hv : (scheme X).ValidRun z ws) :
    Ready X z0 (i + ws.length) (ws.foldl X.F z) (run X z0 write ws i z f) := by
  induction ws generalizing i z f with
  | nil => exact h
  | cons ω ws ih =>
    rw [List.length_cons] at hl
    rw [run, List.foldl_cons, List.length_cons, show i + (ws.length + 1) = i+1 + ws.length by omega]
    exact ih _ _ _ (advance_ready X z0 write hs hp hex hw i (by omega) z f h ω hv.1)
      (by omega) hv.2

def finalCheck (i : ℕ) (U : X.types.Running) (W : X.types.RunningWitness) : Prop :=
  i ≤ 64 ∧ RadixSeven.laneDecide X.lay X.idx X.bits X.dk.cs X.key 24576 U W = true

def prove (z : X.types.State) (ws : List X.types.Witness) :
    Option (FinalProof (types X) X.types.RunningWitness) :=
  if ws.length = 0 then none else
    let f := run X z write ws 0 z (start X z)
    some ⟨f.prior, f.u, (f.π, f.a), f.W⟩

include hs hp hex hw in
theorem complete : (scheme X).Complete (finalCheck X) (prove X write) 64 := by
  intro z ws hv hl
  change List X.types.Witness at ws
  change X.types.State at z
  change (scheme X).Accepts (finalCheck X) ⟨ws.length, z, ws.foldl X.F z, prove X write z ws⟩
  have hr := run_ready X z write hs hp hex hw ws 0 z (start X z) (start_ready X z hex)
    (by rw [Nat.zero_add]; exact hl) hv
  rw [Nat.zero_add] at hr
  by_cases h0 : ws.length = 0
  · have hempty := List.length_eq_zero_iff.mp h0
    subst ws
    exact ⟨rfl, rfl⟩
  rcases hr with ⟨hdec, _, ⟨hz, _⟩ | ⟨hi, ho, hvf⟩⟩
  · contradiction
  unfold prove
  rw [ite_eq_right h0]
  refine ⟨hi, ho, _, hvf, hl, (RadixSeven.laneDecide_iff _ _ _ _ _ _ _ _).mpr ?_⟩
  have hl' : ws.length ≤ 64 := hl
  exact LaneAccRel.mono hdec (show ws.length * 384 ≤ 24576 by omega)

end ProtogaLattice.Exec.IVC.Key28
