import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.GroupDensity
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.WeightTable

/-! # Terminal witness table from checked opening trees

Akita §3.7 and Lemma 10.28. The first coordinate selects the real or imaginary
column. The remaining sixteen little-endian address bits select its entry. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSourceTable
open CompressedArgument AkitaTerminalColumns Compression.Lib AkitaTerminalCheck AkitaRecursiveExtension
attribute [local instance] Circuit.fact_nonSquare_v1

def bits (n i : Nat) : Fin n → Bool := fun j => i.testBit j.val

theorem bits_cons (n i : Nat) (b : Bool) : bits (n+1) (Nat.bit b i) = Fin.cons b (bits n i) := by
  funext j
  refine Fin.cases ?_ (fun k => ?_) j
  · simp [bits]
  · simp [bits,Nat.testBit_bit_succ]

theorem tail_cons {n : Nat} (tail : Fin (n+1) → E) (b : Bool) (t : Fin n → Bool) :
    tailWeight tail (Fin.cons b t) = (if b then tail 0 else 1-tail 0) * tailWeight (fun i => tail i.succ) t := by
  simp [tailWeight,List.ofFn_succ]

theorem mle_bits {n : Nat} (tail : Fin n → E) (f : (Fin n → Bool) → E) :
    mle (List.ofFn tail) (fun i => f (bits n i)) = ∑ t, tailWeight tail t * f t := by
  induction n with
  | zero =>
    simp [mle,fold,tailWeight]
    exact congrArg f (Subsingleton.elim _ _)
  | succ n ih =>
    rw [List.ofFn_succ,mle_cons]
    have h0 (i : Nat) : bits (n+1) (2*i) = Fin.cons false (bits n i) := by
      simpa [Nat.bit] using bits_cons n i false
    have h1 (i : Nat) : bits (n+1) (2*i+1) = Fin.cons true (bits n i) := by
      simpa [Nat.bit] using bits_cons n i true
    change mle _ (fun i => (1-tail 0)*f (bits (n+1) (2*i)) + tail 0*f (bits (n+1) (2*i+1))) = _
    simp only [h0,h1,mle_add,mle_mul_left]
    rw [ih _ (fun t => f (Fin.cons false t)),ih _ (fun t => f (Fin.cons true t))]
    rw [← (Fin.consEquiv (fun _ : Fin (n+1) => Bool)).sum_comp, Fintype.sum_prod_type]
    simp [tail_cons,Fin.consEquiv,Finset.mul_sum,mul_assoc,add_comm]

open AkitaTerminalWeightTable AkitaTerminalPacking

theorem lagrange_eqAt (p : List E) (k : Nat) : lagrange p k = eqAt p k := by
  induction p generalizing k with
  | nil => rfl
  | cons h p ih =>
    simp only [lagrange,List.zipIdx_cons,List.map_cons,List.prod_cons,List.zipIdx_succ,List.map_map,eqAt]
    rw [← ih (k/2)]
    simp [lagrange,Function.comp_def,Nat.testBit_succ]

theorem vertex_split (a b i : Nat) : vertex (a+b) i = vertex a i ++ vertex b (i / 2^a) := by
  induction a generalizing i with
  | zero => simp [vertex]
  | succ a ih =>
    simp only [Nat.succ_add,vertex,List.cons_append]
    rw [ih (i/2),Nat.div_div_eq_div_mul,pow_succ']

theorem cube_bits (n i : Nat) : List.ofFn (RoK.cube (R := E) (bits n i)) = vertex n i := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [List.ofFn_succ,vertex,← ih (i/2)]
    simp [RoK.cube,bits,Nat.testBit_succ]
    rfl

theorem eqAt_vertex (n i j : Nat) (small : j < 2^n) :
    eqAt (vertex n i) j = if j = i % 2^n then 1 else 0 := by
  have eqn := AkitaSetupQuery.mle_basis (vertex n i) j
  rw [vertex_length] at eqn
  have periodic (k : Nat) : vertex n k = vertex n (k%2^n) := by
    rw [← cube_bits,← cube_bits]
    congr 2
    funext b
    simp [bits,Nat.testBit_mod_two_pow]
  rw [← eqn,periodic i,mle_vertex _ _ _ (Nat.mod_lt _ (by positivity))]
  simp [AkitaSetupQuery.basis,Nat.mod_eq_of_lt small,eq_comm]

theorem slot_at (r : Ring) (i : Nat) :
    (∑ k : Fin 16, (psiSlot r k false * lagrange (vertex 5 i) (slot k false).val +
      psiSlot r k true * lagrange (vertex 5 i) (slot k true).val)) =
      psiSlot r ⟨i%16,Nat.mod_lt _ (by decide)⟩ (decide (16 ≤ i%32)) := by
  have sel (k : Fin 32) : lagrange (vertex 5 i) k.val = (if k.val = i%32 then 1 else 0) :=
    (lagrange_eqAt ..).trans (eqAt_vertex 5 i k.val k.isLt)
  simp only [sel,mul_ite,mul_one,mul_zero,Finset.sum_add_distrib]
  let j : Fin 16 := ⟨i%16,Nat.mod_lt _ (by decide)⟩
  by_cases h : 16 ≤ i%32
  · have l (k : Fin 16) : (slot k false).val ≠ i%32 := by simp [slot]; omega
    have r (k : Fin 16) : (slot k true).val = i%32 ↔ k=j := by simp [slot,j,Fin.ext_iff]; omega
    simp [h,l,r,j]
  · have l (k : Fin 16) : (slot k false).val = i%32 ↔ k=j := by simp [slot,j,Fin.ext_iff]; omega
    have r (k : Fin 16) : (slot k true).val ≠ i%32 := by simp [slot]; omega
    simp [h,l,r,j]

def packedAt (source : Fin 5 → Z) (i : Nat) : E :=
  if hb : i/8192%8 < 5 then psiSlot (source ⟨i/8192%8,hb⟩ ⟨i/32%256,Nat.mod_lt _ (by decide)⟩)
    ⟨i%16,Nat.mod_lt _ (by decide)⟩ (decide (16 ≤ i%32)) else 0

theorem take_vertex (a b i : Nat) : (vertex (a+b) i).take a = vertex a i := by
  rw [vertex_split]
  simpa only [vertex_length] using List.take_left (l₁ := vertex a i) (l₂ := vertex b (i/2^a))

theorem drop_vertex (a b i : Nat) : (vertex (a+b) i).drop a = vertex b (i/2^a) := by
  rw [vertex_split]
  simpa only [vertex_length] using List.drop_left (l₁ := vertex a i) (l₂ := vertex b (i/2^a))

theorem packed_at (source : Fin 5 → Z) (i : Nat) : packedValue source (bits 16 i) = packedAt source i := by
  rw [packedValue,cube_bits]
  have low : (vertex 16 i).take 5 = vertex 5 i := take_vertex 5 11 i
  have pos : ((vertex 16 i).drop 5).take 8 = vertex 8 (i/32) := by
    rw [drop_vertex 5 11 i,take_vertex 8 3 (i/2^5)]
    rfl
  have block : (vertex 16 i).drop 13 = vertex 3 (i/8192) := drop_vertex 13 3 i
  have posSel (j : Fin 256) : j.val = i/32%256 ↔ j = ⟨i/32%256,Nat.mod_lt _ (by decide)⟩ := by simp [Fin.ext_iff]
  have posWeight (k : Fin 256) : lagrange (vertex 8 (i/32)) k.val = (if k.val = i/32%256 then 1 else 0) :=
    (lagrange_eqAt ..).trans (eqAt_vertex 8 _ _ k.isLt)
  have blockWeight (k : Fin 5) : lagrange (vertex 3 (i/8192)) k.val = (if k.val=i/8192%8 then 1 else 0) :=
    (lagrange_eqAt ..).trans (eqAt_vertex 3 _ _ (by omega))
  simp only [blockEvaluation,evaluateBlock,low,pos,block,slot_at,posWeight,posSel,ite_mul,one_mul,zero_mul,Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  simp only [blockWeight,ite_mul,one_mul,zero_mul]
  unfold packedAt
  split
  · rename_i fit
    have sel (k : Fin 5) : k.val = i/8192%8 ↔ k=⟨_,fit⟩ := by simp [Fin.ext_iff]
    simp [sel]
  · rename_i outside
    have no (k : Fin 5) : k.val ≠ i/8192%8 := by omega
    simp [no]

def witnessTable (source : Fin 5 → Z) (i : Nat) : E :=
  let packed := packedAt source (i/2)
  Fq2.ofBase (if i.testBit 0 then packed.im else packed.re)

theorem witnessTable_eq (source : Fin 5 → Z) (i : Nat) :
    witnessTable source i = Fq2.ofBase (baseValue source (i.testBit 0) (bits 16 (i/2))) := by
  simp [witnessTable,baseValue,packed_at]

theorem opening (source : Fin 5 → Z) (tail : Fin 16 → E) (x : E) :
    mle (x :: List.ofFn tail) (witnessTable source) = interp x (column tail source false) (column tail source true) := by
  rw [mle_cons]
  change mle _ (fun i => (1-x)*witnessTable source (2*i) + x*witnessTable source (2*i+1)) = _
  simp only [witnessTable_eq]
  have lo (i : Nat) : (2*i).testBit 0 = false := by simp
  have hi (i : Nat) : (2*i+1).testBit 0 = true := by simp
  simp only [lo,hi,show ∀ i : Nat, 2*i/2=i by intro i; omega,
    show ∀ i : Nat, (2*i+1)/2=i by intro i; omega,mle_add,mle_mul_left,interp,column]
  rw [mle_bits tail (fun t => Fq2.ofBase (baseValue source false t)),
    mle_bits tail (fun t => Fq2.ofBase (baseValue source true t))]

open AkitaTerminalReplay AkitaTerminalSources AkitaTensorSources AkitaScalarTree RoK

structure OpeningForest (entry : Entrance) (budget : Nat) where
  tree : Bool → ChallengeTree E 16
  strategy : Bool → Strategy 16
  leaves : Forest tree → Family
  base : Forest tree
  tail : Fin 16 → E
  rowChallenge : Bool → E
  first : E
  low : E
  high : E
  point : entry.predecessor.openingPoint = first :: List.ofFn tail
  carried : (anchor (leaves base)).pre.tPrefix = entry.predecessor.tPrefix
  tag : (anchor (leaves base)).pre.tDigest = entry.predecessor.tDigest
  fork : Fork tree strategy leaves tail rowChallenge first low high entry.opening
  checked : ∀ l k, (leaves l k).Checked budget k
  shared : ∀ l, Shared (leaves l)
  fixedPrefix : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix
  digest : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest

def OpeningForest.source {e : Entrance} {budget : Nat} (f : OpeningForest e budget) :=
  fun k => (f.leaves f.base k).block k

def OpeningForest.BindingFailure {e : Entrance} {budget : Nat} (f : OpeningForest e budget) (A : Matrix) : Prop :=
  (∃ l, familyCollision (f.leaves l) A) ∨
  (∃ l k, AkitaTerminalFork.collision ((f.leaves l k).left.t A) ((f.leaves f.base k).left.t A)) ∨
  ∃ l k, kernelAt A ((f.leaves l k).cleared (f.leaves f.base k) k)

theorem OpeningForest.bound {e : Entrance} {budget : Nat} (f : OpeningForest e budget) (A : Matrix)
    (loaded : loadMatrix budget = some A) :
    f.BindingFailure A ∨ e.opening = mle e.predecessor.openingPoint (witnessTable f.source) := by
  obtain ⟨B,h,first | second | third | auth⟩ := AkitaTerminalColumns.verified _ _ _ f.base _ _ _ _ _ _ budget
    f.fork f.checked f.shared f.fixedPrefix f.digest
  all_goals cases Option.some.inj (loaded.symm.trans h)
  · exact Or.inl (Or.inl first)
  · exact Or.inl (Or.inr (Or.inl second))
  · exact Or.inl (Or.inr (Or.inr third))
  · right
    rw [f.point,opening]
    exact auth.2.2

def OpeningForest.CrossFailure {e d : Entrance} {budget : Nat} (f : OpeningForest e budget)
    (g : OpeningForest d budget) (A : Matrix) : Prop :=
  f.BindingFailure A ∨ g.BindingFailure A ∨
    (∃ k, AkitaTerminalFork.collision ((f.leaves f.base k).left.t A) ((g.leaves g.base k).left.t A)) ∨
    ∃ k, kernelAt A ((f.leaves f.base k).cleared (g.leaves g.base k) k)

theorem OpeningForest.common_source {e d : Entrance} {budget : Nat} (f : OpeningForest e budget)
    (g : OpeningForest d budget) (A : Matrix) (load : loadMatrix budget = some A)
    (same : e.predecessor.tPrefix = d.predecessor.tPrefix)
    (tag : e.predecessor.tDigest = d.predecessor.tDigest) :
    f.CrossFailure g A ∨ f.source = g.source := by
  classical
  by_cases h : f.CrossFailure g A
  · exact Or.inl h
  right
  funext k
  have fixed := (f.shared f.base).tPrefix k
  have digest := (f.shared f.base).tDigest k
  have target := (g.shared g.base).tPrefix k
  have tagTarget := (g.shared g.base).tDigest k
  obtain ⟨B,key,res⟩ := AkitaRegisteredRadius.verified _ _ budget k (f.checked f.base k) (g.checked g.base k)
    (fixed.trans (f.carried.trans (same.trans (g.carried.symm.trans target.symm))))
    (digest.trans (f.tag.trans (tag.trans (g.tag.symm.trans tagTarget.symm))))
  cases Option.some.inj (load.symm.trans key)
  rcases res with bad | bad | bad | eqn | ⟨nz,rows,short,limit⟩
  · exact (h (Or.inl (Or.inl ⟨f.base,k,Or.inl bad⟩))).elim
  · exact (h (Or.inr (Or.inl (Or.inl ⟨g.base,k,Or.inl bad⟩)))).elim
  · exact (h (Or.inr (Or.inr (Or.inl ⟨k,bad⟩)))).elim
  · exact eqn
  · exact (h (Or.inr (Or.inr (Or.inr ⟨k,nz,rows,short.trans limit⟩)))).elim

theorem OpeningForest.bound_to {e d : Entrance} {budget : Nat} (f : OpeningForest e budget)
    (g : OpeningForest d budget) (A : Matrix) (load : loadMatrix budget = some A)
    (same : e.predecessor.tPrefix = d.predecessor.tPrefix)
    (tag : e.predecessor.tDigest = d.predecessor.tDigest) :
    f.CrossFailure g A ∨ e.opening = mle e.predecessor.openingPoint (witnessTable g.source) := by
  rcases f.common_source g A load same tag with bad | equal
  · exact Or.inl bad
  exact (f.bound A load).imp (fun bad => Or.inl bad) (fun ok => equal ▸ ok)

open AkitaTerminalDensity AkitaTerminalGroupDensity Finset

structure Matches (f : Fixed) (entry : Entrance) : Prop where
  point : entry.predecessor.openingPoint = f.head :: List.ofFn f.tail
  value : f.value = entry.opening
  carried : f.tPrefix = entry.predecessor.tPrefix
  digest : f.tDigest = entry.predecessor.tDigest

theorem regular_forest_of_mass (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card) (live : C.Nonempty)
    (entry : Entrance) (same : Matches f entry)
    (mass : 33/(S.card : ℚ) + 1/(C.card : ℚ) <
      (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17 * (C.card : ℚ)^5)) :
    ∃ forest : OpeningForest entry budget, ∀ b i pre, (forest.tree b i pre).card = 3 := by
  obtain ⟨eta,T,leaves,base,A,load,ne,allowed,sets,receipts,cert⟩ := uniform_threshold S C f budget g fits live mass
  have fork := checked_fork f budget C eta T leaves ne (fun k i pre => (sets k i pre).2) receipts
  refine ⟨⟨T,fun k => f.strategy (eta k),leaves,base,f.tail,eta,f.head,f.a,f.b,same.point,
    (receipts base).prefixT.trans same.carried,(receipts base).tagT.trans same.digest,same.value ▸ fork,
    fun l => (receipts l).checked,fun l => (receipts l).shared,
    fun l => (receipts l).prefixT.trans (receipts base).prefixT.symm,
    fun l => (receipts l).tagT.trans (receipts base).tagT.symm⟩,?_⟩
  exact fun b i pre => (sets b i pre).2

theorem forest_of_mass (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card) (live : C.Nonempty)
    (entry : Entrance) (same : Matches f entry)
    (mass : 33/(S.card : ℚ) + 1/(C.card : ℚ) <
      (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17 * (C.card : ℚ)^5)) :
    Nonempty (OpeningForest entry budget) := by
  obtain ⟨forest,_⟩ := regular_forest_of_mass S C f budget g fits live entry same mass
  exact ⟨forest⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalSourceTable
