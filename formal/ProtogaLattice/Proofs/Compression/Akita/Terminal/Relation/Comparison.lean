import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.Experiment
import ProtogaLattice.Proofs.Compression.Akita.Matrix.SupportMass

/-!
# Comparing terminal Akita source blocks on the coefficient route
Akita, Proposition 10.29 and equation (181) (ePrint 2026/1983).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalComparison

open AkitaTerminalCheck AkitaTerminalBinding AkitaTerminalFork AkitaTerminalChallengeBounds
open ProtogaLattice.Math

theorem unary_bound (n : Nat) (bits : List Bool) (q : Nat) (tail : List Bool)
    (ok : readUnary n bits = some (q,tail)) : q ≤ n := by
  induction n generalizing bits q tail with
  | zero =>
    cases bits with
    | nil => contradiction
    | cons b rest => cases b <;> simp_all [readUnary]
  | succ n ih =>
    cases bits with
    | nil => contradiction
    | cons b rest =>
      cases b with
      | false => cases ok; omega
      | true =>
        obtain ⟨⟨v,t⟩,h,eqn⟩ := Option.map_eq_some_iff.mp ok
        cases eqn
        exact Nat.succ_le_succ (ih _ _ _ h)

theorem low_bound (bits : List Bool) : bits.foldr (fun b n => b.toNat + 2*n) 0 < 2^bits.length := by
  induction bits with
  | nil => decide
  | cons b bs ih =>
    cases b <;> simp only [List.foldr_cons,List.length_cons,pow_succ,Bool.toNat_false,Bool.toNat_true] <;> omega

theorem rice_bound (bits : List Bool) (v : ℤ) (tail : List Bool)
    (ok : readRice bits = some (v,tail)) : v.natAbs ≤ 32768 := by
  obtain ⟨⟨q,r⟩,parsed,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,enough,eqn⟩ := Option.bind_eq_some_iff.mp next
  have hq := unary_bound _ _ _ _ parsed
  have len : (r.take riceLowBits).length = riceLowBits := by simpa [guard] using enough
  have small := low_bound (r.take riceLowBits)
  rw [len] at small
  change _ < 256 at small
  cases eqn
  simp only [show 2^riceLowBits = 256 by decide, show ∀ n, Int.ofNat n = (n : ℤ) from fun _ => rfl] at *
  split <;> omega

theorem words_bound (n : Nat) (bits : List Bool) (zs : List ℤ) (pad : List Bool)
    (ok : readZWords n bits = some (zs,pad)) : ∀ x ∈ zs, x.natAbs ≤ 32768 := by
  induction n generalizing bits zs pad with
  | zero => cases ok; simp
  | succ n ih =>
    obtain ⟨⟨x,rest⟩,first,next⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨xs,rem⟩,tail,h⟩ := Option.bind_eq_some_iff.mp next
    cases h
    exact List.forall_mem_cons.mpr ⟨rice_bound _ _ _ first,ih _ _ _ tail⟩

noncomputable abbrev model := rqcNorm Params.v1Modulus 64

theorem payload_width (raw : CompressedArgument.Bytes) (zs : List ℤ) (ok : payload raw = some zs) :
    model.vecNorm (ringZ zs) ≤ 32768 := by
  obtain ⟨_,pad,read,_,_,_⟩ := (payload_iff ..).mp ok
  have len := readZWords_length read
  have mags := words_bound _ _ _ _ read
  apply model.vecNorm_le_iff.mpr
  intro j
  rw [rqcNorm_norm,RqC.infNorm_eq]
  apply Finset.sup_le
  intro i _
  have inside : j.val*64+i.val < zs.length := by
    rw [len]; change _ < 16384; omega
  simp only [ringZ,RqC.zcoeff_ofFn,toZ_ofInt,Array.getD_eq_getD_getElem?,List.getElem?_toArray,
    List.getElem?_eq_getElem inside,Option.getD_some]
  exact (cabs_intCast_le _).trans (mags _ (List.getElem_mem inside))

def cross (a b : Ring) (x y : Z) : Z := fun j => b * x j - a * y j

attribute [local irreducible] AkitaTerminalPower.challengeInverse

theorem cross_kernel (A : Matrix) (a b : Ring) (x y u v : Z) (target : Rows)
    (ua : a * AkitaTerminalPower.challengeInverse a = 1)
    (ub : b * AkitaTerminalPower.challengeInverse b = 1)
    (first : ∀ i, matVec A (source a x y) i = target i)
    (second : ∀ i, matVec A (source b u v) i = target i)
    (different : source a x y ≠ source b u v) :
    cross a b (x-y) (u-v) ≠ 0 ∧ ∀ i, matVec A (cross a b (x-y) (u-v)) i = 0 := by
  have expand (j : Fin 256) : cross a b (x-y) (u-v) j =
      (a*b) * (source a x y j - source b u v j) := by
    simp only [cross,source,Pi.sub_apply]
    linear_combination -(b*(x j-y j))*ua + (a*(u j-v j))*ub
  constructor
  · intro eqn
    apply different
    funext j
    have h := (expand j).symm.trans (congrFun eqn j)
    change (a*b)*(source a x y j - source b u v j) = 0 at h
    have h1 : IsUnit a := isUnit_iff_exists_inv.mpr ⟨_,ua⟩
    have h2 : IsUnit b := isUnit_iff_exists_inv.mpr ⟨_,ub⟩
    have unit := h1.mul h2
    exact sub_eq_zero.mp (unit.mul_right_inj.mp (h.trans (mul_zero _).symm))
  · intro i
    simp only [matVec] at *
    simp_rw [expand,mul_left_comm (A i _),← Finset.mul_sum]
    simp only [mul_sub,Finset.sum_sub_distrib,first i,second i,sub_self,mul_zero]

theorem cross_width (a b : Ring) (x y u v : Z) {κ Zmax : ℕ}
    (ha : model.opNorm a ≤ 2*κ) (hb : model.opNorm b ≤ 2*κ)
    (hx : model.vecNorm x ≤ Zmax) (hy : model.vecNorm y ≤ Zmax)
    (hu : model.vecNorm u ≤ Zmax) (hv : model.vecNorm v ≤ Zmax) :
    model.vecNorm (cross a b (x-y) (u-v)) ≤ 8*κ*Zmax := by
  apply model.vecNorm_le_iff.mpr
  intro j
  have xw := ((model.vecNorm_le_iff.mp hx) j)
  have yw := ((model.vecNorm_le_iff.mp hy) j)
  have uw := ((model.vecNorm_le_iff.mp hu) j)
  have vw := ((model.vecNorm_le_iff.mp hv) j)
  have width (c : Ring) (hc : model.opNorm c ≤ 2*κ) (l r : Ring) (hl : model.norm l ≤ Zmax)
      (hr : model.norm r ≤ Zmax) : model.norm (c*(l-r)) ≤ (2*κ)*(Zmax+Zmax) :=
    (model.norm_mul_le ..).trans (Nat.mul_le_mul hc ((model.norm_sub_le ..).trans (Nat.add_le_add hl hr)))
  exact (model.norm_sub_le ..).trans ((Nat.add_le_add (width b hb _ _ xw yw) (width a ha _ _ uw vw)).trans (by grind))

open AkitaTerminalReplay CompressedArgument

structure Child where
  entry : Entrance
  runs : List Run
  offset : Nat
  prepared : Prepared
  reply : Response
  integers : List ℤ

def Child.Checked (u : Child) (budget : Nat) : Prop :=
  verify u.entry u.runs u.offset budget = some u.reply ∧ eor u.entry = some u.prepared ∧
    payload u.reply.zPayload = some u.integers

abbrev Child.pre (u : Child) := u.entry.predecessor
abbrev Child.z (u : Child) := ringZ u.integers
abbrev Child.t (u : Child) (A : Matrix) := tBytes u.pre A u.reply u.z
abbrev Child.e (u : Child) := bytes (eLast u.prepared u.reply u.z)

theorem Child.checked_facts (u : Child) (budget : Nat) (ok : u.Checked budget) :
    readResponse u.pre.row u.prepared = some u.reply ∧
      ∃ A, loadMatrix budget = some A ∧ equations u.pre u.prepared A u.reply u.integers := by
  obtain ⟨_,p,ready,read,_,_,_,_,_,A,zs,key,payloadRead,checked⟩ := (verify_iff ..).mp ok.1
  rw [ok.2.1,Option.some.injEq] at ready
  rw [ok.2.2,Option.some.injEq] at payloadRead
  exact ⟨ready ▸ read,A,key,ready ▸ payloadRead ▸ checked⟩

structure Siblings where
  left : Child
  right : Child

structure Siblings.Checked (f : Siblings) (budget : Nat) (k : Fin 5) : Prop where
  left : f.left.Checked budget
  right : f.right.Checked budget
  position : f.left.prepared.position = f.right.prepared.position
  tPrefix : f.left.pre.tPrefix = f.right.pre.tPrefix
  tDigest : f.left.pre.tDigest = f.right.pre.tDigest
  ePrefix : f.left.reply.ePrefix = f.right.reply.ePrefix
  eDigest : f.left.reply.eDigest = f.right.reply.eDigest
  outside : ∀ i, i ≠ k → f.left.reply.challenges i = f.right.reply.challenges i
  different : f.left.reply.challenges k ≠ f.right.reply.challenges k

def Siblings.delta (f : Siblings) (k : Fin 5) := f.left.reply.challenges k - f.right.reply.challenges k
def Siblings.block (f : Siblings) (k : Fin 5) := source (f.delta k) f.left.z f.right.z
def Siblings.digestCollision (f : Siblings) (A : Matrix) :=
  collision (f.left.t A) (f.right.t A) ∨ collision f.left.e f.right.e

def Siblings.cleared (f g : Siblings) (k : Fin 5) : Z :=
  cross (f.delta k) (g.delta k) (f.left.z-f.right.z) (g.left.z-g.right.z)

attribute [local irreducible] verify eor equations ringZ payload loadMatrix tBytes fullT source readResponse

theorem Siblings.checked_opening (f : Siblings) (budget : Nat) (k : Fin 5) (ok : f.Checked budget k) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ (∀ i, matVec A (f.block k) i = fullT f.left.pre A f.left.reply f.left.z i k) ∧
        eTarget f.left.prepared (f.block k) = fullE f.left.prepared f.left.reply f.left.z k) := by
  obtain ⟨A,x,y,key,px,py,h⟩ := verified_fork _ _ _ _ _ _ _ _ _ _ _ k ok.left.1 ok.right.1
    ok.left.2.1 ok.right.2.1 ok.position ok.tPrefix ok.tDigest ok.ePrefix ok.eDigest ok.outside ok.different
  rw [ok.left.2.2,Option.some.injEq] at px
  rw [ok.right.2.2,Option.some.injEq] at py
  subst x y
  refine ⟨A,key,?_⟩
  rcases h with t | e | block
  · exact Or.inl (Or.inl t)
  · exact Or.inl (Or.inr e)
  · exact Or.inr block

theorem Siblings.checked_block (f : Siblings) (budget : Nat) (k : Fin 5) (ok : f.Checked budget k) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ ∀ i, matVec A (f.block k) i = fullT f.left.pre A f.left.reply f.left.z i k) := by
  obtain ⟨A,key,result⟩ := f.checked_opening budget k ok
  exact ⟨A,key,result.imp_right And.left⟩

theorem Siblings.challenge_bounds (f : Siblings) (budget : Nat) (k : Fin 5) (ok : f.Checked budget k) :
    (f.delta k)*AkitaTerminalPower.challengeInverse (f.delta k) = 1 ∧ model.opNorm (f.delta k) ≤ 2*53 := by
  have l := (f.left.checked_facts budget ok.left).1
  have r := (f.right.checked_facts budget ok.right).1
  exact ⟨AkitaTerminalPower.challengeInverse_correct _ (difference_unit _ _ _ _ _ _ l r k ok.different),
    (model.opNorm_sub_le ..).trans (show _ ≤ 53+53 from Nat.add_le_add (AkitaSupportMass.response_op_bound _ _ _ l k)
      (AkitaSupportMass.response_op_bound _ _ _ r k))⟩

theorem verified_comparison (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix) (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ g.digestCollision A ∨ collision (f.left.t A) (g.left.t A) ∨
        f.block k = g.block k ∨
        f.cleared g k ≠ 0 ∧ (∀ i, matVec A (f.cleared g k) i = 0) ∧
          model.vecNorm (f.cleared g k) ≤ 13893632) := by
  obtain ⟨A,key,fa⟩ := f.checked_block budget k first
  obtain ⟨B,key',ga⟩ := g.checked_block budget k second
  cases Option.some.inj (key'.symm.trans key)
  refine ⟨A,key,?_⟩
  rcases fa with c | fa
  · exact Or.inl c
  right
  rcases ga with c | ga
  · exact Or.inl c
  right
  by_cases bytesEq : f.left.t A = g.left.t A
  · right
    by_cases same : f.block k = g.block k
    · exact Or.inl same
    right
    have slot (i : Fin 8) : fullT f.left.pre A f.left.reply f.left.z i =
        fullT g.left.pre A g.left.reply g.left.z i := by
      unfold Child.t tBytes at bytesEq
      unfold fullT
      rw [sameT,congrFun (row_bytes_injective bytesEq) i]
    have fb := f.challenge_bounds budget k first
    have gb := g.challenge_bounds budget k second
    obtain ⟨nz,rows⟩ := cross_kernel A (f.delta k) (g.delta k) _ _ _ _ _ fb.1 gb.1 fa
      (fun i => (ga i).trans (congrFun (slot i).symm k)) same
    exact ⟨nz,rows,cross_width _ _ _ _ _ _ fb.2 gb.2 (payload_width _ _ first.left.2.2)
      (payload_width _ _ first.right.2.2) (payload_width _ _ second.left.2.2) (payload_width _ _ second.right.2.2)⟩
  · left
    obtain ⟨_,M,mk,ok⟩ := f.left.checked_facts budget first.left
    obtain ⟨_,M',mk',ok'⟩ := g.left.checked_facts budget second.left
    cases Option.some.inj (mk.symm.trans key)
    cases Option.some.inj (mk'.symm.trans key)
    unfold equations at ok ok'
    unfold Child.t tBytes at bytesEq ⊢
    exact ⟨bytesEq,ok.2.2.2.2.1.trans (tagT.trans ok'.2.2.2.2.1.symm)⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalComparison
