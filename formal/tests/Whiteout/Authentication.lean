import tests.Whiteout.NativeExecution

/-! # Deriving the native response equations from the create verifier rows -/

namespace Whiteout.Auth

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

private abbrev Column := ℕ → E

private def forward (h : ℕ → Column) (x : Column) (i : ℕ) :=
  cubeSum 21 (fun j => x j * h j i)

private theorem dot_mle (h : ℕ → Column) (x y : Column) (pt : List E)
    (ht : ∀ j, j < 2^21 → y j = mle pt (h j)) :
    Completion.dot y x = mle pt (forward h x) := by
  unfold forward
  simp only [Completion.dot,cubeSum_eq_sum_range]
  rw [mle_finset_sum pt _ (fun j i => x j * h j i)]
  apply Finset.sum_congr rfl
  intro j hj
  rw [mle_mul_left,ht j (Finset.mem_range.mp hj),mul_comm]

private structure Matrices where
  z : ℕ → Column
  aux : ℕ → Column

private def Matrices.apply (m : Matrices) (w : Completion.Columns) (i : ℕ) :=
  forward m.z w.z i + forward m.aux w.aux i

private structure Batched {n : ℕ} (w : Completion.Columns) (b : E) (eta : Chunk n)
    (m : Matrices) (rhs : Column) : Prop where
  z : ∀ j, j < 2^21 → w.linearZ j = mle (List.ofFn eta) (m.z j)
  aux : ∀ j, j < 2^21 → w.linearAux j = mle (List.ofFn eta) (m.aux j)
  target : b = mle (List.ofFn eta) rhs
  safe : ¬Completion.CubeMiss (fun i => m.apply w i - rhs i) 0 eta

private theorem recover_rows {n : ℕ} {w : Completion.Columns} {b : E} {eta : Chunk n}
    {m : Matrices} {rhs : Column} (batched : Batched w b eta m rhs)
    (linear : Completion.affine w = b) : ∀ i, i < 2^n → m.apply w i = rhs i := by
  have same : mle (List.ofFn eta) (fun i => m.apply w i - rhs i) = 0 := by
    unfold Matrices.apply
    rw [mle_sub, mle_add,← batched.target,← dot_mle _ _ _ _ batched.z,
      ← dot_mle _ _ _ _ batched.aux]
    exact sub_eq_zero.mpr linear
  exact fun i hi => sub_eq_zero.mp (Completion.pointwise batched.safe same i hi)

private structure FusedOpen (p : Opening.Payload) (c : Completion.Challenges)
    (w : Completion.Columns) : Prop where
  z : mle (List.ofFn c.fused) w.z = p.completion.fused.terminal 0
  aux : mle (List.ofFn c.fused) w.aux = p.completion.fused.terminal 1
  projection : mle (List.ofFn c.fused) w.projection = c.projectionAt
  linearZ : mle (List.ofFn c.fused) w.linearZ = c.linearZ
  linearAux : mle (List.ofFn c.fused) w.linearAux = c.linearAux

section

open Completion

private theorem fused_only {p : Opening.Payload} {c : Challenges} {w : Completion.Columns} {π : Completion.Projection}
    (checked : Completion.check p c = true) (o : FusedOpen p c w)
    (outside : Completion.Good p c (w.tables c)) (tr : Transpose w π c) (batch : OutsideBatch p w π c) :
    Completion.affine w = c.bEta ∧ (∀ j, j < 2^21 → w.aux j = 0 ∨ w.aux j = -1) ∧
    (∀ j, 1410304 ≤ j → j < 2^21 → w.z j = 0) ∧ (∀ j, 1666944 ≤ j → j < 2^21 → w.aux j = 0) := by
  let v := {w with product := fun i _ => p.completion.product.terminal i}
  have opened : Completion.Opened p c v := ⟨fun i => mle_const _ _,o.z,o.aux,o.projection,o.linearZ,o.linearAux⟩
  have term := (of_decide_eq_true checked).2
  rw [← opened.aligned.fused_final] at term
  have fused := fusedScheme.transfer _ _ (combRound_truth 21 3 (w.tables c).fused
    (fusedPoly c) (fused_degree c)) term outside.fused
  let q := {p with completion := {p.completion with
    claim := cubeSum 5 (fun j => w.product 0 j * w.product 1 j)}}
  have claims : Completion.Claims q c (w.tables c) := by
    refine ⟨rfl,?_⟩
    rw [combTruth_nil] at fused
    simp only [fused_eval] at fused
    exact fused
  have h := Completion.unbatch tr (show OutsideBatch q w π c from
    ⟨batch.fused,batch.projection,batch.binary,batch.group,batch.z,batch.aux⟩) claims
  exact ⟨h.linear,h.binary,h.z,h.aux⟩

end

private abbrev B := ZMod Q
private abbrev Image := Vec 340
private abbrev Aux := Fin 1666944 → B
private abbrev Bits (n : ℕ) := Fin 64 → Fin n → B
private abbrev Words (n : ℕ) := Fin n → B

private def readAux (w : Completion.Columns) : Aux :=
  fun i => if w.aux i.val = 0 then 0 else -1

private def padAux (u : Aux) (i : ℕ) : B :=
  if h : i < 1666944 then u ⟨i,h⟩ else 0

private def asColumn (f : ℕ → B) : Column := fun i => algebraMap B E (f i)

private def encodeZ (z : Vec slices) : Column :=
  asColumn fun i => if i < 1410304 then digit z i else 0

private theorem columns_cast {w : Completion.Columns} {t : ℕ → ℤ}
    (integral : Completion.Integral w t)
    (binary : ∀ j, j < 2^21 → w.aux j = 0 ∨ w.aux j = -1)
    (zt : ∀ j, 1410304 ≤ j → j < 2^21 → w.z j = 0)
    (at' : ∀ j, 1666944 ≤ j → j < 2^21 → w.aux j = 0)
    (j : ℕ) (hj : j < 2^21) :
    w.z j = encodeZ (responseVector t) j ∧ w.aux j = asColumn (padAux (readAux w)) j := by
  constructor
  · dsimp only [encodeZ,asColumn]
    split
    · exact (response_column integral j ‹_›).symm
    · rw [map_zero,zt j (by omega) hj]
  · unfold asColumn padAux
    split
    · rcases binary j hj with h|h <;> simp [readAux,h]
    · rw [map_zero,at' j (by omega) hj]

private def evalRows (m : Matrices) (z : Vec slices) (u : Aux) (i : ℕ) :=
  forward m.z (encodeZ z) i + forward m.aux (asColumn (padAux u)) i

private theorem evalRows_eq {w : Completion.Columns} {t : ℕ → ℤ}
    (cast : ∀ j, j < 2^21 → w.z j = encodeZ (responseVector t) j ∧
      w.aux j = asColumn (padAux (readAux w)) j) (m : Matrices) (i : ℕ) :
    evalRows m (responseVector t) (readAux w) i = m.apply w i := by
  simp only [evalRows,Matrices.apply,forward,cubeSum_eq_sum_range]
  rw [← Finset.sum_add_distrib,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j hj
  obtain ⟨a,b⟩ := cast j (Finset.mem_range.mp hj)
  rw [← a,← b]

-- akita-zk-common/src/sigma/layout.rs, SigmaWitnessLayout::compute.
private def planes (u : Aux) (start n : ℕ) : Bits n :=
  fun b i => padAux u (start + b.val*n + i.val)

private def gadget {n : ℕ} (v : Bits n) : Words n :=
  fun i => ∑ b, (2:B)^b.val * v b i

private def firstBits (u : Aux) := planes u 0 22144

private def readExt {n : ℕ} (v : Words n) (i : ℕ) (h : i+2 ≤ n) : E :=
  (Fq2.coordEquiv (q := Q) (r := 2)).symm fun k => v ⟨i + k.val,by omega⟩

private def theta (u : Aux) (k : Fin 63) : E :=
  readExt (gadget (planes u 1417216 126)) (2*k.val) (by omega)

private def readRing (v : Words 22144) (start : ℕ) (h : start + 128 ≤ 22144) : ExtRing :=
  (Nega.cf E 64).symm fun i => readExt v (start + 2*i.val) (by omega)

private def readImage (v : Words 21760) : Image :=
  fun i => (Nega.cf B 64).symm fun k =>
    v ⟨Cut.position 4 (i.val/4) (i.val%4) k.val,by unfold Cut.position; omega⟩

private def first (u : Aux) : First Image :=
  let v := gadget (firstBits u)
  ⟨readImage (fun i => v ⟨i.val,by omega⟩),readRing v 21760 (by decide),
    readRing v 21888 (by decide),readRing v 22016 (by decide)⟩

private theorem image_injective (x y : Image)
    (eq : ∀ j, j < 21760 → algebraMap B E (digit x j) = algebraMap B E (digit y j)) :
    x = y := by
  funext i
  apply (Nega.cf B 64).injective
  funext k
  let j := Cut.position 4 (i.val/4) (i.val%4) k.val
  have hs : sliceIndex j = i.val := by unfold j sliceIndex Cut.position; omega
  have ht : coordinate j = k :=
    (Cut.layout (s := 4) (r := i.val%4) (Nat.mod_lt _ (by decide)) (i.val/4) k).2
  have atJ := (algebraMap B E).injective (eq j (by unfold j Cut.position; omega))
  rw [digit,digit,dite_eq_left (by rw [hs]; exact i.isLt),
    dite_eq_left (by rw [hs]; exact i.isLt),ht] at atJ
  simpa only [hs,Fin.eta] using atJ

private structure ChainKey (n : ℕ) where
  k1 : Bits n →ₗ[B] Words 64
  k2 : Bits 64 →ₗ[B] Words 32

private structure ChainBits (n : ℕ) where
  low : Bits n
  high : Bits 64

private def chainBits (u : Aux) (start n : ℕ) : ChainBits n :=
  ⟨planes u start n,planes u (start + 64*n) 64⟩

private def resBits (u : Aux) := chainBits u 1425280 1280
private def padBits (u : Aux) := chainBits u 1511296 1280
private def fmBits (u : Aux) := chainBits u 1597312 1024

private def target (u : Aux) : Image :=
  readImage fun i =>
    if i.val < 19200 then 0
    else if h : i.val < 20480 then gadget (resBits u).low ⟨i.val-19200,by omega⟩
    else gadget (padBits u).low ⟨i.val-20480,by omega⟩

private structure Setup where
  matrix : Vec slices →ₗ[ChallengeRing] Image
  blind : Vec slices →ₗ[ChallengeRing] ExtRing
  bounds : Sigma.Bounds ChallengeRing (Vec slices)
  res : ChainKey 1280
  pad : ChainKey 1280
  fm : ChainKey 1024
  commit : Bits 22144 →ₗ[B] Words 1024
  stages : Native.Prefix
  windows : Windows
  rho : Fin 11 → E
  residual : Words 32

private def context (s : Setup) (u : Aux) : Context Image :=
  ⟨⟨s.matrix,target u,s.blind,s.bounds⟩,s.stages,s.windows,s.rho,first u⟩

private def words (v : Fin 32 → CompressedPrefix.Field) : Words 32 :=
  fun i => ((v i).val : B)

private def Satisfies {n : ℕ} (k : ChainKey n) (b : ChainBits n) (cm : Words 32) :=
  k.k1 b.low = gadget b.high ∧ k.k2 b.high = cm

private structure Seals (s : Setup) (p : Opening.Payload) (u : Aux) : Prop where
  res : Satisfies s.res (resBits u) s.residual
  pad : Satisfies s.pad (padBits u) (words p.pads.2)
  fm : Satisfies s.fm (fmBits u) (words p.sigma.first)
  link : s.commit (firstBits u) = gadget (fmBits u).low

private def Clash {X Y : Type} (f : X → Y) (x y : X) := x ≠ y ∧ f x = f y

private def ChainClash {n : ℕ} (k : ChainKey n) (u v : ChainBits n) :=
  Clash k.k1 u.low v.low ∨ Clash k.k2 u.high v.high

private def Conflict (s : Setup) (u v : Aux) :=
  ChainClash s.res (resBits u) (resBits v) ∨ ChainClash s.pad (padBits u) (padBits v) ∨
  ChainClash s.fm (fmBits u) (fmBits v) ∨ Clash s.commit (firstBits u) (firstBits v)

private theorem chain_same {n : ℕ} {k : ChainKey n} {x y : ChainBits n} {cm : Words 32}
    (a : Satisfies k x cm) (b : Satisfies k y cm) (h : ¬ChainClash k x y) :
    x.low = y.low := by
  have hi : x.high = y.high := by
    by_contra ne
    exact h (.inr ⟨ne,a.2.trans b.2.symm⟩)
  by_contra ne
  exact h (.inl ⟨ne,by rw [a.1,b.1,hi]⟩)

private theorem context_same {s : Setup} {p q : Opening.Payload} {u v : Aux}
    (a : Seals s p u) (b : Seals s q v)
    (hp : p.pads = q.pads) (hf : p.sigma.first = q.sigma.first)
    (h : ¬Conflict s u v) : context s u = context s v := by
  have res := chain_same a.res b.res (fun c => h (.inl c))
  have pad := chain_same a.pad (hp.symm ▸ b.pad) (fun c => h (.inr (.inl c)))
  have fm := chain_same a.fm (hf.symm ▸ b.fm) (fun c => h (.inr (.inr (.inl c))))
  have bits : firstBits u = firstBits v := by
    by_contra ne
    exact h (.inr (.inr (.inr ⟨ne,by rw [a.link,b.link,fm]⟩)))
  simp only [context,target,first,res,pad,bits]
section Lift
open Polynomial Finset Whiteout.FiatShamir

private def representative := AdjoinRoot.modByMonicHom (Nega.monic E 64)

private def ev (a : E) (x : ExtRing) := (representative x).eval a

private theorem ev_add (a : E) (x y : ExtRing) : ev a (x+y) = ev a x + ev a y := by
  rw [ev,map_add,eval_add]
  rfl

private theorem ev_sub (a : E) (x y : ExtRing) : ev a (x-y) = ev a x - ev a y := by
  rw [ev,map_sub,eval_sub]
  rfl

private theorem ev_smul (a : E) (k : E) (x : ExtRing) : ev a (scalar k * x) = k * ev a x := by
  rw [ev,scalar,← Algebra.smul_def,map_smul,eval_smul,smul_eq_mul]
  rfl

private def thetaPoly (theta : Fin 63 → E) : E[X] :=
  ∑ i, C (theta i) * X ^ i.val

private def thetaEval (a : E) (theta : Fin 63 → E) := (thetaPoly theta).eval a

private def liftResidual (d : ExtRing) (theta : Fin 63 → E) (u w : ℕ → ExtRing) :=
  representative d + (X^64 + 1) * thetaPoly theta -
    cubeSum 5 (fun i => representative (u i) * representative (w i))

private def LiftMiss (d : ExtRing) (theta : Fin 63 → E) (u w : ℕ → ExtRing) (a : E) : Prop :=
  a ∈ zeros (liftResidual d theta u w)

private theorem lift_degree (d : ExtRing) (theta : Fin 63 → E) (u w : ℕ → ExtRing) :
    (liftResidual d theta u w).natDegree ≤ 126 := by
  have deg (x : ExtRing) : (representative x).natDegree ≤ 63 :=
    Nat.le_of_lt_succ (Nega.natDegree_modByMonicHom_lt x)
  have qt : (thetaPoly theta).natDegree ≤ 62 := by
    refine natDegree_sum_le_of_forall_le _ _ fun i _ => ?_
    exact (natDegree_C_mul_le _ _).trans ((natDegree_X_pow_le _).trans (Nat.le_of_lt_succ i.isLt))
  refine (natDegree_sub_le _ _).trans (max_le ?_ ?_)
  · refine (natDegree_add_le _ _).trans (max_le ((deg d).trans (by decide)) ?_)
    exact natDegree_mul_le.trans (Nat.add_le_add Nega.natDegree_eq.le qt)
  · exact natDegree_cubeSum_le _ _ _ fun i =>
      natDegree_mul_le.trans (Nat.add_le_add (deg (u i)) (deg (w i)))

open scoped Classical in
private theorem lift_miss_bound (d : ExtRing) (theta : Fin 63 → E) (u w : ℕ → ExtRing) :
    density (univ.filter (LiftMiss d theta u w)) ≤ 126 / Fintype.card E := by
  have eq : univ.filter (LiftMiss d theta u w) = zeros (liftResidual d theta u w) := by
    ext a
    rw [mem_filter, LiftMiss, iff_true_intro (mem_univ a),true_and]
  rw [eq]
  exact_mod_cast density_zeros_le (lift_degree d theta u w)

private theorem lift_exact {d : ExtRing} {theta : Fin 63 → E} {u w : ℕ → ExtRing} {a : E}
    (safe : ¬LiftMiss d theta u w a)
    (h : ev a d + (a^64+1)*thetaEval a theta = cubeSum 5 (fun i => ev a (u i)*ev a (w i))) :
    d = cubeSum 5 (fun i => u i*w i) := by
  unfold LiftMiss liftResidual at safe
  have identity : representative d + (X^64 + 1) * thetaPoly theta =
      cubeSum 5 (fun i => representative (u i) * representative (w i)) := by
    by_contra ne
    apply eval_ne_of_not_mem_zeros ne safe
    simp only [eval_add,eval_mul,eval_pow,eval_X,eval_one,eval_cubeSum]
    exact h
  have repr (x : ExtRing) : AdjoinRoot.mk (X^64 + 1 : E[X]) (representative x) = x :=
    AdjoinRoot.mk_leftInverse (Nega.monic E 64) x
  have reduced := congrArg (AdjoinRoot.mk (X^64 + 1 : E[X])) identity
  rw [map_add,map_mul,AdjoinRoot.mk_self,zero_mul,add_zero,repr,cubeSum_eq_sum_range,map_sum] at reduced
  simp only [map_mul,repr] at reduced
  rw [cubeSum_eq_sum_range]
  exact reduced

private theorem ev_coeffs (a : E) (x : ExtRing) :
    ev a x = ∑ i : Fin 64, Nega.cf E 64 x i * a^i.val := by
  rw [ev,representative,eval_eq_sum_range' (Nega.natDegree_modByMonicHom_lt x),
    ← Fin.sum_univ_eq_sum_range]
  simp only [Nega.cf_apply]

private theorem theta_coeffs (a : E) (theta : Fin 63 → E) :
    thetaEval a theta = ∑ i, theta i * a^i.val := by
  simp only [thetaEval,thetaPoly,eval_finsetSum,eval_mul,eval_pow,eval_X,eval_C]

private def inverseIndex (i : Fin 64) : Fin 64 :=
  ⟨if i.val = 0 then 0 else 64-i.val,by split <;> omega⟩

private theorem inverse_bijective : Function.Bijective inverseIndex := by
  have inv : Function.Involutive inverseIndex := by
    intro i
    apply Fin.ext
    simp only [inverseIndex]
    split_ifs <;> omega
  exact inv.bijective

private theorem twist_sign (x : ExtRing) (i j k : Fin 64) :
    Nega.cf E 64 (negaTwR (Nega.cf E 64 x)) (inverseIndex i) *
      (negaSign 64 (inverseIndex i) k j : E) =
    Nega.cf E 64 x i * (negaSign 64 i j k : E) := by
  rw [negaTwR,Nega.cf_mk_of_natDegree_lt (natDegree_negaTwist_lt (by decide) _),
    coeff_negaTwist,ite_eq_left (inverseIndex i).isLt,negaTwistCoeff]
  by_cases hi : i.val = 0
  · have zi : inverseIndex i = i := Fin.ext (by simp [inverseIndex,hi])
    rw [zi, show i = 0 from Fin.ext hi]
    simp [negaSign,eq_comm (a := j.val) (b := k.val),show j.val ≠ k.val+64 by omega,
      show k.val ≠ j.val+64 by omega]
  · have index : (inverseIndex i).val = 64-i.val := by simp [inverseIndex,hi]
    have signs : negaSign 64 (inverseIndex i) k j = -negaSign 64 i j k := by
      unfold negaSign
      rw [index]
      split_ifs <;> omega
    rw [signs,index,ite_eq_right (by omega),show 64-(64-i.val) = i.val by omega,dite_eq_left i.isLt]
    simp

-- akita-zk-common/src/sigma/ring.rs, r64_eval_adjoint_weights.
private def adj (a : E) (x : ExtRing) : Fin 64 → E :=
  Nega.cf E 64 (negaTwR (Nega.cf E 64 x) * (Nega.cf E 64).symm fun i => a^i.val)

private theorem ev_mul_adjoint (a : E) (x y : ExtRing) :
    ev a (x * y) = ∑ j, adj a x j * Nega.cf E 64 y j := by
  simp only [ev_coeffs,adj,Nega.cf_mul_eq_sum_negaSign,LinearEquiv.apply_symm_apply,sum_mul]
  conv_lhs => rw [sum_comm]
  conv_rhs => rw [sum_comm]
  refine Fintype.sum_bijective _ inverse_bijective _ _ fun i => ?_
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
  have h := twist_sign x i j k
  linear_combination - (a ^ k.val * Nega.cf E 64 y j) * h

-- akita-zk-common/src/completion/weights.rs, compute_affine_batch_weights, row 9.
private def liftRow (a : E) (c : ChallengeRing) (e : First (Vec 340))
    (blind lam : ExtRing) (theta : Fin 63 → E) :=
  (∑ i : Fin 64, Nega.cf E 64 e.e0 i * a^i.val) +
  (∑ i, adj a (baseMap c) i * Nega.cf E 64 e.e1 i) +
  (∑ i, adj a (baseMap (c^2)) i * Nega.cf E 64 e.e2 i) -
  (∑ i : Fin 64, Nega.cf E 64 blind i * a^i.val) -
  (∑ i, adj a (baseMap c) i * Nega.cf E 64 lam i) +
  (a^64+1) * ∑ i, theta i * a^i.val

private theorem liftRow_eq (a : E) (c : ChallengeRing) (e : First (Vec 340))
    (blind lam : ExtRing) (theta : Fin 63 → E) :
    liftRow a c e blind lam theta =
      ev a (evaluate e c - blind - baseMap c * lam) + (a^64+1)*thetaEval a theta := by
  rw [liftRow,← ev_coeffs,← ev_mul_adjoint,← ev_mul_adjoint,← ev_coeffs,
    ← ev_mul_adjoint,← theta_coeffs,evaluate,base_smul,base_smul,ev_sub,ev_sub,
    ev_add,ev_add]

end Lift

section
open Finset

private abbrev PairTerms := Term slices × Term slices

private structure Factors where
  pairs : List PairTerms
  linear : Term slices

private def appPair (q : Residual.ProductPair E) : PairTerms :=
  (constant q.masked - appPads q.pad, linearRow appPads q.y)

private def stageFactors (a : Stage) (i : Fin 3) (j : ℕ) : Factors :=
  if j = 0 then ⟨[(a.image i, a.image i)], -a.squareTerm i⟩
  else if j = 1 then
    ⟨[(a.squareTerm i, times (a.c 4) (a.squareTerm i) + times (a.c 3) (a.image i) + constant (a.c 2))],
      -(a.rangeClaim.term - times (a.c 1) (a.image i) - constant (a.c 0))⟩
  else
    ⟨[(a.w i, times a.binary (a.w i) + constant (a.binary + a.linear))], -a.evalClaim.term⟩

variable (rel : Residual.Relation E) (pre : Native.Prefix) (rho : Fin 11 → E)

private def factors (l : ℕ) : Factors :=
  if l = 0 then ⟨[], packed 99 24⟩
  else if l < 15 then
    if h : l-1 < rel.products.length then
      let r := rel.products[l-1]
      ⟨(r.first :: r.rest).map appPair, -linearRow appPads r.z⟩
    else ⟨[], 0⟩
  else if l < 24 then
    if h : (l-15)/3 < 3 then
      stageFactors (pre.level ⟨(l-15)/3,h⟩) ⟨(l-15)/3,h⟩ ((l-15)%3)
    else ⟨[], 0⟩
  else if l = 24 then ⟨[], linearRow appPads rel.affine⟩
  else if l = 25 then ⟨[], cutTerm pre.point - (pre.level 2).w 2⟩
  else ⟨[], 0⟩

private def pairValue (v : Input slices) (p : PairTerms) := p.1 v * p.2 v

private def Factors.eval (f : Factors) (v : Input slices) :=
  (f.pairs.map (pairValue v)).sum + unitTerm v * f.linear v

private theorem appSum (v : Input slices) (qs : List (Residual.ProductPair E)) :
    (qs.map (pairRow appPads)).sum v v = ((qs.map appPair).map (pairValue v)).sum := by
  induction qs with
  | nil => simp
  | cons q qs ih =>
    rw [List.map_cons,List.sum_cons,LinearMap.add_apply,LinearMap.add_apply,ih]
    rw [List.map_cons,List.map_cons,List.sum_cons]
    rfl

private theorem stage_eval (a : Stage) (i : Fin 3) (j : ℕ) (v : Input slices) :
    a.row i j v v = (stageFactors a i j).eval v := by
  unfold Stage.row stageFactors
  split_ifs <;> simp only [Factors.eval,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
    add_zero,LinearMap.sub_apply,LinearMap.neg_apply,pairValue,affine,product_apply,mul_neg,← sub_eq_add_neg]

private theorem factors_eval (l : ℕ) (hl : l < 26) (v : Input slices) :
    Native.rows rel pre l v v = (factors rel pre l).eval v := by
  unfold Native.rows factors
  split
  · simp [Factors.eval,affine,product_apply]
  split
  · unfold appAt
    split
    · simp only [Factors.eval,productRow,LinearMap.sub_apply,appSum,
        LinearMap.neg_apply,affine,product_apply,mul_neg,← sub_eq_add_neg]
    · simp [Factors.eval]
  split
  · unfold stageAt
    split
    · apply stage_eval
    · simp [Factors.eval]
  split
  · simp [Factors.eval,affine,product_apply]
  split
  · simp [Factors.eval,Native.Prefix.cut,affine,product_apply]
  omega

private def pairCount (layout : List Residual.ProductLayout) (l : ℕ) : ℕ :=
  if l = 0 then 0
  else if l < 15 then (layout[l-1]?.map (fun row => row.pairs.length)).getD 0
  else if l < 24 then 1 else 0

private theorem pair_count (l : ℕ) (h : Native.Aligned rel) :
    (factors rel pre l).pairs.length = pairCount Residual.productLayout l := by
  unfold factors pairCount
  split
  · rfl
  split
  · rw [← h,List.getElem?_map]
    split
    · rename_i hl
      rw [List.getElem?_eq_getElem hl]
      simp [Residual.ProductRow.layout]
    · rename_i hl
      rw [List.getElem?_eq_none (by omega)]
      rfl
  split
  · rw [dite_eq_left (by omega)]
    unfold stageFactors
    split_ifs <;> rfl
  split_ifs <;> rfl

private def weightedPairs (l : ℕ) : List PairTerms :=
  (factors rel pre l).pairs.map fun p => (times (weight (List.ofFn rho) l) p.1, p.2)

private def productPairs :=
  (List.range 26).flatMap (weightedPairs rel pre rho)

private theorem product_count (h : Native.Aligned rel) :
    (productPairs rel pre rho).length = 30 := by
  rw [productPairs,List.length_flatMap]
  simp only [weightedPairs,List.length_map,pair_count rel pre _ h]
  decide

private def paddedPair (ps : List PairTerms) (i : ℕ) : PairTerms := ps[i]?.getD (0,0)

private def leftTerm (i : ℕ) := (paddedPair (productPairs rel pre rho) i).1

private def rightTerm (i : ℕ) := (paddedPair (productPairs rel pre rho) i).2

private def affineTerm : Term slices :=
  (∑ l ∈ range 26, times (weight (List.ofFn rho) l) (factors rel pre l).linear) +
    scale (negaTwR (lowWeights (List.ofFn rho)))
      (∑ i ∈ range 24, times (weight (List.ofFn rho) (64*(i+1))) (packed 99 i))

private theorem padded_sum (v : Input slices) (ps : List PairTerms) (n : ℕ) (h : ps.length ≤ n) :
    (∑ i ∈ range n, pairValue v (paddedPair ps i)) = (ps.map (pairValue v)).sum := by
  induction ps generalizing n with
  | nil => simp [paddedPair,pairValue]
  | cons p ps ih =>
    cases n with
    | zero => simp at h
    | succ n =>
      rw [sum_range_succ',List.map_cons,List.sum_cons,add_comm]
      simp only [paddedPair,List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD_some]
      rw [← ih n (by simpa using h)]
      rfl

private theorem flat_sum (v : Input slices) (terms : ℕ → List PairTerms) (n : ℕ) :
    (((List.range n).flatMap terms).map (pairValue v)).sum =
      ∑ l ∈ range n, ((terms l).map (pairValue v)).sum := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
      List.append_nil,List.map_append,List.sum_append,ih,sum_range_succ]

private theorem weight_sum (v : Input slices) (k : E) (ps : List PairTerms) :
    ((ps.map fun p => (times k p.1, p.2)).map (pairValue v)).sum =
      scalar k * (ps.map (pairValue v)).sum := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    rw [List.map_cons,List.map_cons,List.sum_cons,ih,List.map_cons,List.sum_cons,mul_add]
    simp only [pairValue,times_apply,mul_assoc]

private theorem weighted_sum (v : Input slices) (l : ℕ) (hl : l < 26) :
    scalar (weight (List.ofFn rho) l) * Native.rows rel pre l v v =
      ((weightedPairs rel pre rho l).map (pairValue v)).sum +
      unitTerm v * times (weight (List.ofFn rho) l) (factors rel pre l).linear v := by
  rw [weightedPairs,weight_sum,times_apply,factors_eval rel pre l hl,Factors.eval,
    mul_add,mul_left_comm _ (unitTerm v)]

private theorem decompose (v : Input slices) (h : Native.Aligned rel) :
    compiled rel pre rho v v =
      (∑ i ∈ range 32, leftTerm rel pre rho i v * rightTerm rel pre rho i v) +
        baseMap v.1 * affineTerm rel pre rho v := by
  have pad : (productPairs rel pre rho).length ≤ 32 := by rw [product_count rel pre rho h]; decide
  have eqn := padded_sum v _ _ pad
  rw [productPairs,flat_sum] at eqn
  unfold compiled
  dsimp only
  rw [sum_congr rfl (fun l hl => weighted_sum rel pre rho v l (mem_range.mp hl)),sum_add_distrib,
    ← mul_sum,← eqn,add_assoc,← mul_add,affineTerm,LinearMap.add_apply,LinearMap.sum_apply]
  have apply_scale (k : ExtRing) (t : Term slices) : scale k t v = k * t v := rfl
  simp only [apply_scale,LinearMap.sum_apply,times_apply]
  rfl

private theorem block_origin (j : ℕ) : block j (n := slices) (1,0) = 0 := by
  simp [block]

private theorem packed_origin (i : ℕ) : packed 99 i (n := slices) (1,0) = 0 := by
  simp [packed,LinearMap.sum_apply,times_apply,block_origin]

private theorem slot_origin (i : ℕ) : slotTerm (n := slices) i (1,0) = 0 := by
  unfold slotTerm
  split
  · exact packed_origin _
  · simp [regular,LinearMap.sum_apply,times_apply,scale,block_origin]

private theorem cut_origin (point : List E) : cutTerm (n := slices) point (1,0) = 0 := by
  have h : cutBlocks (n := slices) (1,0) = 0 := funext block_origin
  simp only [cutTerm,LinearMap.coe_mk,AddHom.coe_mk,h,map_zero]

private theorem scalar_of_value {x : Term slices} {k : E}
    (h : x (1,0) = scalar k) : IsScalar 0 x := by
  rw [IsScalar,value,h,ct_scalar]

private theorem scalar_of_zero {x : Term slices} (h : x (1,0) = 0) : IsScalar 0 x := by
  exact scalar_of_value (k := 0) (h.trans (map_zero _).symm)

private theorem constant_scalar (k : E) : IsScalar 0 (constant (n := slices) k) :=
  scalar_of_value (constant_apply ..)

private theorem add_scalar {x y : Term slices} (hx : IsScalar 0 x) (hy : IsScalar 0 y) :
    IsScalar 0 (x+y) := by
  rw [IsScalar,LinearMap.add_apply,hx,hy,value_add]
  exact (map_add (algebraMap E ExtRing) _ _).symm

private theorem neg_scalar {x : Term slices} (hx : IsScalar 0 x) : IsScalar 0 (-x) := by
  apply scalar_of_value (k := -value 0 x)
  rw [LinearMap.neg_apply,hx,scalar,scalar,map_neg]

private theorem sub_scalar {x y : Term slices} (hx : IsScalar 0 x) (hy : IsScalar 0 y) :
    IsScalar 0 (x-y) := by
  rw [sub_eq_add_neg]
  exact add_scalar hx (neg_scalar hy)

private theorem times_scalar (k : E) {x : Term slices} (hx : IsScalar 0 x) :
    IsScalar 0 (times k x) := by
  rw [IsScalar,times_apply,hx,value_scale]
  exact (map_mul (algebraMap E ExtRing) _ _).symm

private theorem sum_scalar {I : Type} (l : List I) (f : I → Term slices)
    (h : ∀ i, IsScalar 0 (f i)) : IsScalar 0 (l.map f).sum := by
  induction l with
  | nil => exact scalar_of_zero rfl
  | cons i l ih =>
    rw [List.map_cons,List.sum_cons]
    exact add_scalar (h i) ih

private theorem app_scalar (x : Residual.Affine E) :
    IsScalar 0 (linearRow (appPads (n := slices)) x) :=
  add_scalar (constant_scalar _) (sum_scalar _ _ fun _ => times_scalar _ (scalar_of_zero (slot_origin _)))

private theorem claim_scalar (a : ClaimForm) : IsScalar 0 (a.term (n := slices)) :=
  add_scalar (constant_scalar _) (sum_scalar _ _ fun _ => times_scalar _ (scalar_of_zero (slot_origin _)))

private def Factors.origin (f : Factors) : Prop :=
  IsScalar 0 f.linear ∧ ∀ p ∈ f.pairs, IsScalar 0 p.1 ∧ IsScalar 0 p.2

private theorem only_linear {x : Term slices} (hx : IsScalar 0 x) : Factors.origin ⟨[],x⟩ :=
  ⟨hx,by simp⟩

private theorem one_pair {x y z : Term slices} (hx : IsScalar 0 x) (hy : IsScalar 0 y)
    (hz : IsScalar 0 z) : Factors.origin ⟨[(x,y)],-z⟩ := by
  refine ⟨neg_scalar hz,?_⟩
  simp [hx,hy]

private theorem stage_origin (a : Stage) (i : Fin 3) (j : ℕ) :
    (stageFactors a i j).origin := by
  have x : IsScalar 0 (a.image (n := slices) i) :=
    masked_scalar (scalar_of_zero (packed_origin _)) _
  have y : IsScalar 0 (a.squareTerm (n := slices) i) :=
    masked_scalar (scalar_of_zero (packed_origin _)) _
  have w : IsScalar 0 (a.w (n := slices) i) :=
    masked_scalar (scalar_of_zero (packed_origin _)) _
  unfold stageFactors
  split
  · exact one_pair x x y
  split
  · exact one_pair y
      (add_scalar (add_scalar (times_scalar _ y) (times_scalar _ x)) (constant_scalar _))
      (sub_scalar (sub_scalar (claim_scalar _) (times_scalar _ x)) (constant_scalar _))
  · exact one_pair w (add_scalar (times_scalar _ w) (constant_scalar _)) (claim_scalar _)

private theorem factors_origin (l : ℕ) : (factors rel pre l).origin := by
  unfold factors
  split
  · exact only_linear (scalar_of_zero (packed_origin _))
  split
  · split
    · refine ⟨neg_scalar (app_scalar _),?_⟩
      intro p hp
      obtain ⟨q,_,rfl⟩ := List.mem_map.mp hp
      exact ⟨masked_scalar (scalar_of_zero (slot_origin _)) _,app_scalar _⟩
    · exact only_linear (scalar_of_zero rfl)
  split
  · split
    · exact stage_origin ..
    · exact only_linear (scalar_of_zero rfl)
  split
  · exact only_linear (app_scalar _)
  split
  · exact only_linear (sub_scalar (scalar_of_zero (cut_origin _))
      (masked_scalar (scalar_of_zero (packed_origin _)) _))
  · exact only_linear (scalar_of_zero rfl)

private theorem pair_origin (i : ℕ) :
    IsScalar 0 (leftTerm rel pre rho i) ∧ IsScalar 0 (rightTerm rel pre rho i) := by
  unfold leftTerm rightTerm paddedPair
  by_cases h : i < (productPairs rel pre rho).length
  · rw [List.getElem?_eq_getElem h,Option.getD_some]
    have mem := List.getElem_mem h
    generalize (productPairs rel pre rho)[i] = p at mem ⊢
    obtain ⟨l,_,hl⟩ := List.mem_flatMap.mp mem
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hl
    obtain ⟨x,y⟩ := (factors_origin rel pre l).2 q hq
    exact ⟨times_scalar _ x,y⟩
  · rw [List.getElem?_eq_none (by omega),Option.getD_none]
    exact ⟨scalar_of_zero rfl,scalar_of_zero rfl⟩

private theorem left_scalar (i : ℕ) : IsScalar 0 (leftTerm rel pre rho i) :=
  (pair_origin rel pre rho i).1

private theorem right_scalar (i : ℕ) : IsScalar 0 (rightTerm rel pre rho i) :=
  (pair_origin rel pre rho i).2

private theorem affine_scalar : IsScalar 0 (affineTerm rel pre rho) := by
  unfold affineTerm
  apply add_scalar
  · rw [← List.toFinset_range,List.sum_toFinset _ List.nodup_range]
    exact sum_scalar _ _ fun l => times_scalar _ (factors_origin rel pre l).1
  · apply scalar_of_zero
    simp [scale,LinearMap.sum_apply,times_apply,packed_origin]
end

private structure Instance where
  setup : Setup
  rel : Residual.Relation E
  packet : Opening.Payload
  c : ChallengeRing
  a : E
  point : Chunk 5

section

variable (x : Instance)

private def left := leftTerm x.rel x.setup.stages x.setup.rho
private def right := rightTerm x.rel x.setup.stages x.setup.rho
private def lin := affineTerm x.rel x.setup.stages x.setup.rho
private def kappa := value 0 (lin x)

private def operand (c : ChallengeRing) (z : Vec slices) (f : ℕ → Term slices) :=
  fun i => f i (c,z)

private def products (z : Vec slices) : Fin 2 → Column :=
  ![fun i => ev x.a (operand x.c z (left x) i),fun i => ev x.a (operand x.c z (right x) i)]

private def constantPart (f : ℕ → Term slices) :=
  ev x.a (baseMap x.c) * mle (List.ofFn x.point) (fun i => value 0 (f i))

private def variablePart (z : Vec slices) (f : ℕ → Term slices) :=
  mle (List.ofFn x.point) (fun i => ev x.a (f i (0,z)))

private theorem homogeneous (t : Term slices) (z : Vec slices) (h : IsScalar 0 t) :
    t (x.c,z) = t (0,z) + scalar (value 0 t) * baseMap x.c := by
  have eq : (x.c,z) = ((0:ChallengeRing),z) + x.c • ((1:ChallengeRing),(0:Vec slices)) := by
    ext <;> simp
  rw [eq,map_add,map_smul,base_smul,h,mul_comm (baseMap x.c)]

private theorem terminal (z : Vec slices) (f : ℕ → Term slices) (t : E)
    (sc : ∀ i, IsScalar 0 (f i)) (h : variablePart x z f = t - constantPart x f) :
    mle (List.ofFn x.point) (fun i => ev x.a (operand x.c z f i)) = t := by
  have eq : (fun i => ev x.a (operand x.c z f i)) =
      fun i => ev x.a (f i (0,z)) + ev x.a (baseMap x.c) * value 0 (f i) := by
    funext i
    rw [operand,homogeneous x _ _ (sc i),ev_add,ev_smul,mul_comm]
  rw [eq,mle_add,mle_mul_left]
  exact (eq_sub_iff_add_eq.mp h)

private def gap (z : Vec slices) (u : Aux) :=
  evaluate (first u) x.c - x.setup.blind z - baseMap x.c * lin x (0,z) -
    scalar (kappa x) * baseMap (x.c^2)

private def Miss (z : Vec slices) (u : Aux) :=
  LiftMiss (gap x z u) (theta u) (operand x.c z (left x)) (operand x.c z (right x)) x.a

private def liftTarget :=
  x.packet.completion.claim + ev x.a (baseMap (x.c^2)) * kappa x

private theorem quadratic (z : Vec slices) (u : Aux) (layout : Native.Aligned x.rel)
    (safe : ¬Miss x z u)
    (lift : liftRow x.a x.c (first u) (x.setup.blind z) (lin x (0,z)) (theta u) = liftTarget x)
    (claim : x.packet.completion.claim =
      cubeSum 5 (fun i => products x z 0 i * products x z 1 i)) :
    compiled x.rel x.setup.stages x.setup.rho (x.c,z) (x.c,z) + x.setup.blind z =
      evaluate (first u) x.c := by
  have h : gap x z u =
      cubeSum 5 (fun i => operand x.c z (left x) i * operand x.c z (right x) i) := by
    apply lift_exact (theta := theta u) (a := x.a) safe
    change ev x.a (gap x z u) + _ = cubeSum 5 (fun i => products x z 0 i * products x z 1 i)
    rw [← claim,gap,ev_sub,ev_smul]
    rw [liftRow_eq,liftTarget] at lift
    linear_combination lift
  rw [cubeSum_eq_sum_range,show 2^5 = (32 : ℕ) by decide] at h
  rw [decompose _ _ _ _ layout]
  change (∑ i ∈ Finset.range 32, operand x.c z (left x) i * operand x.c z (right x) i) +
    baseMap x.c * lin x (x.c,z) + _ = _
  rw [← h,homogeneous x (lin x) z (affine_scalar ..),gap,kappa,map_pow]
  ring

end

private def uTarget (x : Instance) :=
  x.packet.completion.product.terminal 0 - constantPart x (left x)

private def wTarget (x : Instance) :=
  x.packet.completion.product.terminal 1 - constantPart x (right x)

-- akita-zk-common/src/completion/weights.rs, AffineRowLayout::compute.
private def rhs (x : Instance) (i : ℕ) : E :=
  if h : 22849 ≤ i ∧ i < 22881 then algebraMap B E (x.setup.residual ⟨i-22849,by omega⟩)
  else if h : 22945 ≤ i ∧ i < 22977 then
    algebraMap B E (words x.packet.pads.2 ⟨i-22945,by omega⟩)
  else if h : 23041 ≤ i ∧ i < 23073 then
    algebraMap B E (words x.packet.sigma.first ⟨i-23041,by omega⟩)
  else if i = 23073 then liftTarget x
  else if i = 23074 then uTarget x
  else if i = 23075 then wTarget x
  else 0

private structure ChainRows {n : ℕ} (k : ChainKey n) (v : ChainBits n)
    (start : ℕ) (row : Column) : Prop where
  low : ∀ i, row (start + i.val) = algebraMap B E (k.k1 v.low i - gadget v.high i)
  high : ∀ i, row (start + 64 + i.val) = algebraMap B E (k.k2 v.high i)

private structure RowLayout (x : Instance) (z : Vec slices) (u : Aux) (row : Column) : Prop where
  image : ∀ i, i < 21760 → row i = algebraMap B E
    (digit (x.setup.matrix z) i - digit ((first u).image + x.c • target u) i)
  constant : row 21760 = ct (first u).e2
  commit : ∀ i, row (21761 + i.val) =
    algebraMap B E (x.setup.commit (firstBits u) i - gadget (fmBits u).low i)
  res : ChainRows x.setup.res (resBits u) 22785 row
  pad : ChainRows x.setup.pad (padBits u) 22881 row
  fm : ChainRows x.setup.fm (fmBits u) 22977 row
  lift : row 23073 =
    liftRow x.a x.c (first u) (x.setup.blind z) (lin x (0,z)) (theta u)
  left : row 23074 = variablePart x z (Auth.left x)
  right : row 23075 = variablePart x z (Auth.right x)
  padding : ∀ i, 23076 ≤ i → i < 32768 → row i = 0

private def Implements (x : Instance) (m : Matrices) :=
  ∀ z u, RowLayout x z u (fun i => if i < 32768 then evalRows m z u i else 0)

private theorem readChain {n start : ℕ} {k : ChainKey n} {v : ChainBits n}
    {row : Column} (cm : Words 32) (h : ChainRows k v start row)
    (lo : ∀ i : Fin 64, row (start+i.val) = 0)
    (hi : ∀ i : Fin 32, row (start+64+i.val) = algebraMap B E (cm i)) :
    Satisfies k v cm := by
  constructor
  · funext i
    exact sub_eq_zero.mp ((algebraMap B E).injective
      ((h.low i).symm.trans ((lo i).trans (map_zero _).symm)))
  · funext i
    exact (algebraMap B E).injective ((h.high i).symm.trans (hi i))

section

variable {x : Instance} {z : Vec slices} {u : Aux}

private theorem authenticate (h : RowLayout x z u (rhs x)) :
    Seals x.setup x.packet u := by
  refine ⟨readChain _ h.res ?_ ?_,readChain _ h.pad ?_ ?_,readChain _ h.fm ?_ ?_,?_⟩
  · intro i
    unfold rhs
    split_ifs <;> first | omega | rfl
  · intro i
    rw [rhs,dite_eq_left (by omega)]
    apply congrArg (algebraMap B E)
    apply congrArg
    exact Fin.ext (by dsimp; omega)
  · intro i
    unfold rhs
    split_ifs <;> first | omega | rfl
  · intro i
    rw [rhs,dite_eq_right (by omega),dite_eq_left (by omega)]
    apply congrArg (algebraMap B E)
    apply congrArg
    exact Fin.ext (by dsimp; omega)
  · intro i
    unfold rhs
    split_ifs <;> first | omega | rfl
  · intro i
    rw [rhs,dite_eq_right (by omega),dite_eq_right (by omega),dite_eq_left (by omega)]
    apply congrArg (algebraMap B E)
    apply congrArg
    exact Fin.ext (by dsimp; omega)
  · funext i
    apply sub_eq_zero.mp
    apply (algebraMap B E).injective
    rw [← h.commit,map_zero]
    unfold rhs
    split_ifs <;> first | omega | rfl

private theorem terminals (h : RowLayout x z u (rhs x)) (i : Fin 2) :
    mle (List.ofFn x.point) (products x z i) = x.packet.completion.product.terminal i := by
  fin_cases i
  · exact terminal x z (left x) _ (left_scalar x.rel x.setup.stages x.setup.rho) h.left.symm
  · exact terminal x z (right x) _ (right_scalar x.rel x.setup.stages x.setup.rho) h.right.symm

private theorem equations (h : RowLayout x z u (rhs x)) (layout : Native.Aligned x.rel)
    (safe : ¬Miss x z u) (claim : x.packet.completion.claim =
      cubeSum 5 (fun i => products x z 0 i * products x z 1 i)) :
    (context x.setup u).linear.Response x.rel x.setup.stages x.setup.rho (first u) x.c z := by
  refine ⟨image_injective _ _ ?_,quadratic x z u layout safe h.lift.symm claim,h.constant.symm⟩
  intro i hi
  apply sub_eq_zero.mp
  rw [← map_sub]
  change algebraMap B E (digit (x.setup.matrix z) i - digit ((first u).image + x.c • target u) i) = 0
  rw [← h.image i hi]
  unfold rhs
  split_ifs <;> first | omega | rfl

end

private theorem checkedRows {x : Instance} {w : Completion.Columns} {digits : ℕ → ℤ}
    {m : Matrices} {eta : Chunk 15} {b : E} (model : Implements x m)
    (tests : Batched w b eta m (rhs x)) (integral : Completion.Integral w digits)
    (linear : Completion.affine w = b) (binary : ∀ j, j < 2^21 → w.aux j = 0 ∨ w.aux j = -1)
    (zt : ∀ j, 1410304 ≤ j → j < 2^21 → w.z j = 0)
    (at' : ∀ j, 1666944 ≤ j → j < 2^21 → w.aux j = 0) :
    RowLayout x (responseVector digits) (readAux w) (rhs x) := by
  have eq : (fun i => if i < 32768 then evalRows m (responseVector digits) (readAux w) i else 0) =
      rhs x := by
    funext i
    split
    · rw [evalRows_eq (columns_cast integral binary zt at')]
      exact recover_rows tests linear i ‹_›
    · unfold rhs
      split_ifs <;> first | omega | rfl
  rw [← eq]
  exact model _ _

private def residualBytes (ws : Windows) (raw : Bytes) : Option Bytes := do
  let last ← ws[91]?
  let next ← ws[92]?
  let start := windowEnd last + 257
  guard (ordered raw.length ws && decide (start + 256 ≤ next.1))
  return (raw.drop start).take 256

private def framed (s : Setup) (p : Opening.Payload) :=
  residualBytes s.windows p.maskedPrefix.2.val =
    some ((word.vector 32).encode (canonicalWords s.residual))

private theorem framed_unique {s t : Setup} {p : Opening.Payload}
    (hs : framed s p) (ht : framed t p) (same : s.windows = t.windows) :
    s.residual = t.residual := by
  unfold framed at hs ht
  rw [same] at hs
  have eq := Option.some.inj (hs.symm.trans ht)
  apply group_injective
  rw [encodeGroup,encodeGroup,eq]

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Adapter Whiteout.Forking
open scoped Classical

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {ω ν : Oracle} {k : Key} {n : ℕ} {p : Coins n} {i j : Fin n}
  {s : Setup} {a : Checked r shape native t ω k}

private structure Data where
  columns : Completion.Columns
  projection : Completion.Projection
  digits : ℕ → ℤ
  alpha : E
  eta : Chunk 15
  matrix : Matrices

private def inst (s : Setup) (a : Checked r shape native t ω k) (v : Data) : Instance :=
  ⟨s,a.claim.rows,a.claim.body.payload,embed a.vector,v.alpha,(Completion.capture a.record).product⟩

private def Data.full (v : Data) (x : Instance) : Completion.Columns :=
  {v.columns with product := products x (responseVector v.digits)}

private structure Checks (s : Setup) (a : Checked r shape native t ω k) (v : Data) : Prop where
  frame : framed s a.claim.body.payload
  opened : FusedOpen a.claim.body.payload (Completion.capture a.record) v.columns
  outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
    ((v.full (inst s a v)).tables (Completion.capture a.record))
  transpose : Completion.Transpose v.columns v.projection (Completion.capture a.record)
  batch : Completion.OutsideBatch a.claim.body.payload v.columns v.projection (Completion.capture a.record)
  integral : Completion.Integral v.columns v.digits
  implements : Implements (inst s a v) v.matrix
  batched : Batched v.columns (Completion.capture a.record).bEta v.eta v.matrix (rhs (inst s a v))
  safe : ¬Miss (inst s a v) (responseVector v.digits) (readAux v.columns)
  admissible : s.bounds.admissible (embed a.vector)
  size : s.bounds.size (responseVector v.digits) ≤ Real.sqrt (Completion.squaredLength v.digits : ℝ)
  radius : Real.sqrt 913991147879040 ≤ s.bounds.H

variable {v : Data}

private theorem Checks.rows (h : Checks s a v) :
    RowLayout (inst s a v) (responseVector v.digits) (readAux v.columns) (rhs (inst s a v)) := by
  have o : FusedOpen a.claim.body.payload (Completion.capture a.record) (v.full (inst s a v)) :=
    ⟨h.opened.z,h.opened.aux,h.opened.projection,h.opened.linearZ,h.opened.linearAux⟩
  have outside := h.batch
  obtain ⟨l,b,z,aux⟩ := fused_only a.verified.terminal o h.outside h.transpose
    ⟨outside.fused,outside.projection,outside.binary,outside.group,outside.z,outside.aux⟩
  exact checkedRows h.implements h.batched h.integral l b z aux

private theorem Checks.openings (h : Checks s a v) :
    Completion.Opened a.claim.body.payload (Completion.capture a.record) (v.full (inst s a v)) := by
  refine ⟨?_,h.opened.z,h.opened.aux,h.opened.projection,h.opened.linearZ,h.opened.linearAux⟩
  have known := terminals h.rows
  exact known

private theorem Checks.equations (h : Checks s a v)
    (sep : Completion.Separate a.claim.body.payload (v.full (inst s a v)) v.projection
      (Completion.capture a.record)) :
    (context s (readAux v.columns)).linear.Response a.claim.rows s.stages s.rho
      (first (readAux v.columns)) (embed a.vector) (responseVector v.digits) := by
  have ok := Auth.equations h.rows (aligned_packet a) h.safe sep.product
  exact ok

private def response (h : Checks s a v) : Response (context s (readAux v.columns)) a where
  columns := v.full (inst s a v)
  projection := v.projection
  opened := h.openings
  outside := h.outside
  transpose := h.transpose
  batch := ⟨h.batch.fused,h.batch.projection,h.batch.binary,h.batch.group,h.batch.z,h.batch.aux⟩
  digits := v.digits
  integral := ⟨h.integral.represents,h.integral.noWrap⟩
  admissible := h.admissible
  equations := h.equations
  size := h.size
  radius := h.radius

private theorem same {b : Checked r shape native t ν k} {u : Data}
    (h : Checks s a v) (g : Checks s b u)
    (binding : ¬Conflict s (readAux v.columns) (readAux u.columns)) :
    context s (readAux v.columns) = context s (readAux u.columns) := by
  have addr := Option.some.inj (a.site.trans b.site.symm)
  exact context_same (authenticate h.rows) (authenticate g.rows)
    (congrArg (fun x => x.2.1) addr) (a.prefix b).first binding

private def sharedResponse (ctx : Context Image) (h : Checks s a v)
    (eq : ctx = context s (readAux v.columns)) : Response ctx a :=
  { response h with
    admissible := by rw [eq]; exact h.admissible
    equations := by rw [eq]; exact (response h).equations
    size := by rw [eq]; exact h.size
    radius := by rw [eq]; exact h.radius }

private structure Branches (s : Setup) (f : Three r shape native t p k i j) where
  one : Data
  two : Data
  three : Data
  a : Checks s f.first one
  b : Checks s f.second two
  c : Checks s f.third three

variable {f : Three r shape native t p k i j}

private def Branches.ctx (e : Branches s f) := context s (readAux e.one.columns)

private def Branches.conflict (e : Branches s f) :=
  Conflict s (readAux e.one.columns) (readAux e.two.columns) ∨
  Conflict s (readAux e.one.columns) (readAux e.three.columns)

private def responses (e : Branches s f) (ok : ¬e.conflict) : Responses e.ctx f :=
  ⟨response e.a,sharedResponse e.ctx e.b (same e.a e.b fun h => ok (.inl h)),
    sharedResponse e.ctx e.c (same e.a e.c fun h => ok (.inr h))⟩

private structure Conditions (opens : Opens) (e : Branches s f) where
  binding : e.ctx.linear.Bound
  aggregation : ¬e.ctx.linear.Bad f.first.claim.rows e.ctx.stages e.ctx.rho
  restore : ∀ z, e.ctx.linear.Candidate z → Decoded f.first.claim.rows e.ctx.stages z →
    Restoration opens e.ctx f z

private theorem execution (opens : Opens) (e : Branches s f) (lanes : PrivateLanes r)
    (ok : ¬e.conflict) (h : Conditions opens e) :
    framed s f.first.claim.body.payload ∧
    ∃ z W, Result opens e.ctx f z W ∧
      (embed f.first.vector - embed f.second.vector) • z =
        responseVector e.one.digits - responseVector e.two.digits :=
  ⟨e.a.frame,Native.execution opens e.ctx f lanes
    ⟨responses e ok,h.binding,h.aggregation,h.restore⟩⟩

private structure Replay where
  setup : Key → Setup
  opening : Oracle → Packet.Claim → Chunk 241 → Data

private def Matches (source : Replay) (e : Branches (source.setup k) f) :=
  e.one = source.opening p.1 f.first.claim f.first.record ∧
  e.two = source.opening (rerun p.1 k (p.2 i)) f.second.claim f.second.record ∧
  e.three = source.opening (rerun p.1 k (p.2 j)) f.third.claim f.third.record

private def Ready (opens : Opens) (source : Replay) (f : Three r shape native t p k i j) :=
  ∃ e : Branches (source.setup k) f, Matches source e ∧ Nonempty (Conditions opens e)

private def Ambiguous (source : Replay) (f : Three r shape native t p k i j) :=
  ∃ e : Branches (source.setup k) f, Matches source e ∧ e.conflict

private def Failed (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover)
    (problem : ∀ (p : Coins n) (i j : Fin n), Three r shape native t p (selected r shape t p.1) i j → Prop)
    (p : Coins n) :=
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p (selected r shape t p.1) i j, problem p i j f

private def Verified (opens : Opens) (source : Replay) (r : Joint.Registered d)
    (shape : CreateProfile r.batches r.profile.wVars) (native : Oracle → Execution.Native)
    (t : Prover) (p : Coins n) :=
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p (selected r shape t p.1) i j,
    ∃ e : Branches (source.setup (selected r shape t p.1)) f, Matches source e ∧
    framed (source.setup (selected r shape t p.1)) f.first.claim.body.payload ∧
    ∃ z W, Result opens e.ctx f z W ∧
      (embed f.first.vector - embed f.second.vector) • z =
        responseVector e.one.digits - responseVector e.two.digits

private theorem packet_bound (opens : Opens) (source : Replay) (r : Joint.Registered d)
    (shape : CreateProfile r.batches r.profile.wVars) (native : Oracle → Execution.Native)
    (t : Prover) {q : ℕ} (limit : t.QueryBound q) (lanes : PrivateLanes r) :
    chance (fun p : Coins n => Execution.verify r shape (native p.1) (t.run p.1) = true ∧
      ¬Verified opens source r shape native t p) ≤
    chance (BadGate r shape native t) + budget (q+1) n +
    (chance (Failed r shape native t (n := n) (fun _ _ _ f => ¬Ready opens source f)) +
     chance (Failed r shape native t (n := n) (fun _ _ _ f => Ambiguous source f))) := by
  refine (Chain.chance_union _ _ (Failed r shape native t (n := n)
    (fun _ _ _ g => ¬Ready opens source g ∨ Ambiguous source g)) ?_).trans
    (add_le_add (packet_three r shape native t n limit) (Chain.chance_union _ _ _ ?_))
  · rintro p ⟨ok,miss⟩
    by_cases h : Found r shape native t p
    · obtain ⟨i,j,scan,⟨f⟩⟩ := h
      refine Or.inr (show Failed r shape native t
        (fun _ _ _ g => ¬Ready opens source g ∨ Ambiguous source g) p from ⟨i,j,scan,f,?_⟩)
      by_cases ready : Ready opens source f
      · obtain ⟨e,matchData,⟨conds⟩⟩ := ready
        right
        refine ⟨e,matchData,?_⟩
        by_contra safe
        exact miss ⟨i,j,scan,f,e,matchData,execution opens e lanes safe conds⟩
      · exact Or.inl ready
    · exact Or.inl ⟨ok,h⟩
  · rintro p ⟨i,j,scan,f,h|h⟩
    · exact Or.inl ⟨i,j,scan,f,h⟩
    · exact Or.inr ⟨i,j,scan,f,h⟩

end
end Whiteout.Auth
