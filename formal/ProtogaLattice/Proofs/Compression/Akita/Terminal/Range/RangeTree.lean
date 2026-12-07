import ProtogaLattice.Proofs.Compression.Akita.Factorization.Combination
import ProtogaLattice.Implementation.Compression.Akita.Physical.RoundRoots
import ProtogaLattice.Proofs.Compression.Algebra.Batch

/-! # Range checks for the terminal radix-64 digits
Akita d50f700, `stages/{stage1,physical_l2_norm}.rs` and `layout/digit_range.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRangeTree
open Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaTerminalPhysicalRange
attribute [local instance] Circuit.fact_nonSquare_v1

def quartet (j : Nat) (image : E) : E :=
  ∏ k ∈ range 4, (image - ((4*j+k)*(4*j+k+1) : Nat))

def half (b : Nat) (image : E) : E := ∏ j ∈ range 4, quartet (4*b+j) image

theorem grouped (n : Nat) (v : E) :
    (∏ k ∈ range (4*n), (v - (k*(k+1) : Nat))) = ∏ j ∈ range n, quartet j v := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.mul_succ,prod_range_add,prod_range_succ (fun j => quartet j v) n,ih]
                 rfl

theorem root_value (x : E) : half 0 (AkitaDigitRange.image x) * half 1 (AkitaDigitRange.image x) = roots 32 x := by
  change _ = ∏ k ∈ range (4*8), _
  have h := grouped 8 (AkitaDigitRange.image x)
  simp only [Nat.cast_mul,Nat.cast_add,Nat.cast_one] at h
  rw [h,show 8=4+4 by decide,prod_range_add]
  simp [half]

theorem batch_value (gamma v : E) :
    AkitaFactored.horner (List.ofFn fun j : Fin 8 => quartet j.val v) gamma = leafValueAt 8 gamma v := by
  unfold leafValueAt
  rw [List.ofFn_eq_map]
  congr 1

open Polynomial in
noncomputable def batchRoots {n : Nat} (x y : Fin (n+1) → E) := zeros (coeffPoly x - coeffPoly y)

theorem batch_card {n : Nat} (x y : Fin (n+1) → E) : (batchRoots x y).card ≤ n :=
  zeros_card_le_of_natDegree_le ((Polynomial.natDegree_sub_le ..).trans (max_le (coeffPoly_natDegree x) (coeffPoly_natDegree y)))

theorem batch_hit {n : Nat} {x y : Fin (n+1) → E} (diff : x ≠ y) (g : E)
    (same : AkitaFactored.horner (List.ofFn x) g = AkitaFactored.horner (List.ofFn y) g) : g ∈ batchRoots x y := by
  have ne : coeffPoly x - coeffPoly y ≠ 0 := by
    intro zero
    apply diff
    funext i
    rw [← Compression.Algebra.coeffPoly_coeff_eq x i i.isLt,sub_eq_zero.mp zero,Compression.Algebra.coeffPoly_coeff_eq]
  rw [batchRoots,zeros,ite_eq_right ne]
  simp only [mem_filter,mem_univ,true_and,Polynomial.eval_sub,sub_eq_zero]
  simpa only [AkitaFactored.horner_eq] using same

theorem mle_batch {m : Nat} (p : List E) (tabs : Fin m → Nat → E) (g : E) :
    AkitaFactored.horner (List.ofFn fun j => mle p (tabs j)) g =
      mle p (fun i => AkitaFactored.horner (List.ofFn (fun j => tabs j i)) g) := by
  simp only [AkitaFactored.horner_eq,coeffPoly_eval]
  rw [mle_finset_sum]
  apply sum_congr rfl
  intro j _
  simpa only [mul_comm] using (mle_mul_left p (g^j.val) (tabs j)).symm

def qTables (digits : Nat → E) (j : Fin 8) (i : Nat) := quartet j.val (AkitaDigitRange.image (digits i))
def hTables (digits : Nat → E) (j : Fin 2) (i : Nat) := half j.val (AkitaDigitRange.image (digits i))

noncomputable def quarticComb (gamma : E) : MvPolynomial (Fin 8) E :=
  let x := MvPolynomial.X (R := E)
  x 0 * x 1 * x 2 * x 3 + MvPolynomial.C gamma * (x 4 * x 5 * x 6 * x 7)

theorem quarter_degree (gamma : E) : (quarticComb gamma).totalDegree ≤ 4 := by
  open MvPolynomial in
    have four (a b c d : Fin 8) : (X (R:=E) a * X b * X c * X d).totalDegree ≤ 4 := by
      exact (totalDegree_mul ..).trans (by grw [totalDegree_mul,totalDegree_mul]; simp)
    exact (totalDegree_add ..).trans (max_le (four ..) ((totalDegree_mul ..).trans (by simpa using four 4 5 6 7)))

theorem quarter_eval (gamma : E) (v : Fin 8 → E) : MvPolynomial.eval v (quarticComb gamma) =
    v 0 * v 1 * v 2 * v 3 + gamma * (v 4 * v 5 * v 6 * v 7) := by simp [quarticComb]

theorem halves (digits : Nat → E) (gamma : E) (i : Nat) :
    MvPolynomial.eval (fun j => qTables digits j i) (quarticComb gamma) = hTables digits 0 i + gamma * hTables digits 1 i := by
  rw [quarter_eval]
  simp [qTables,hTables,half,prod_range_succ]

theorem quarter_initial (digits : Nat → E) (gamma : E) (p : List E) :
    AkitaFactored.truth (AkitaFactoredCombination.terminal (qTables digits) (quarticComb gamma)) p [] =
      mle p (hTables digits 0) + gamma * mle p (hTables digits 1) := by
  rw [AkitaFactoredCombination.truth]
  simp only [Compression.Lib.fold,halves,mle_add,mle_mul_left]

theorem product_initial (digits : Nat → E) (p : List E) :
    AkitaFactored.truth (AkitaFactoredCombination.terminal (hTables digits) productComb) p [] =
      mle p (fun i => roots 32 (digits i)) := by
  rw [AkitaFactoredCombination.truth]
  simp [Compression.Lib.fold,productComb,hTables,root_value]

theorem leaf_initial (digits : Nat → E) (p : List E) (g : E) :
    AkitaFactored.horner (List.ofFn fun j => mle p (qTables digits j)) g =
      mle p (fun i => leafValueAt 8 g (AkitaDigitRange.image (digits i))) := by
  rw [mle_batch]
  congr 1

open AkitaRecursiveStageOne AkitaSumcheckWire AkitaOrdinaryChild CompressedPrefix

theorem step_points (f : Format) (taus : List E) (rs : List (Round f)) (len : rs.length = taus.length) :
    (taus.zipWith (fun t (r : Round f) => (t,r.body,r.challenge)) rs).map Prod.fst = taus ∧
    (taus.zipWith (fun t (r : Round f) => (t,r.body,r.challenge)) rs).map (fun s => s.2.2) = rs.map (·.challenge) := by
  induction taus generalizing rs with
  | nil => cases rs <;> simp_all
  | cons t taus ih =>
    cases rs with
    | nil => simp at len
    | cons r rs =>
      obtain ⟨left,right⟩ := ih rs (by simpa using len)
      simp [left,right]

theorem layer_path {m : Nat} (tabs : Fin m → Nat → E) (comb : MvPolynomial (Fin m) E)
    (f : Format) (degree : comb.totalDegree ≤ f.width) (eq : List E) (trace : Trace f) (claim : E)
    (len : trace.rounds.length = eq.length) (wrong : claim ≠ AkitaFactored.truth (AkitaFactoredCombination.terminal tabs comb) eq []) :
    AkitaFactored.Repair (AkitaFactoredCombination.terminal tabs comb) (AkitaFactoredCombination.round tabs comb eq)
      (steps eq trace) [] claim ∨
    AkitaFactored.finish (steps eq trace) claim ≠ AkitaFactoredCombination.terminal tabs comb (trace.rounds.map (·.challenge)) := by
  obtain ⟨order,challenges⟩ := step_points f eq trace.rounds len
  change (steps eq trace).map Prod.fst = eq at order
  change (steps eq trace).map (fun s => s.2.2) = _ at challenges
  have model := AkitaFactoredCombination.models tabs comb degree eq eq [] rfl
  have path := AkitaFactored.trajectory (AkitaFactoredCombination.terminal tabs comb) (AkitaFactoredCombination.round tabs comb eq) (steps eq trace) [] claim (by rwa [order]) (by rwa [order])
  simpa only [List.nil_append,challenges] using path

theorem quartic_checked (p : Product) (leaf : Leaf) (accepted : readQuartic p = some leaf) :
    ∃ (tr : Trace quartic) (children : Fin 8 → E) (raw : List UInt8) (batch : Draw),
      let eq := p.trace.rounds.map (·.challenge)
      let claim := (LeafStart.batched p).claim
      readRounds quartic eq.length true (absorbElement p.state 0 claim) p.remaining = some tr ∧
      tr.remaining = (element.vector 8).encode children ++ raw ∧
      AkitaFactored.finish (steps eq tr) claim = MvPolynomial.eval children (quarticComb p.gamma) ∧
      draw 3 ((List.ofFn children).foldl Cursor.element ⟨tr.state,0⟩) raw = some batch ∧
      leaf = ⟨tr.rounds.map (·.challenge),AkitaFactored.horner (List.ofFn children) batch.challenge,
        batch.challenge,batch.state,batch.remaining⟩ := by
  obtain ⟨tr,rounds,rest⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨⟨children,raw⟩,wire,rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨_,checked,rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨batch,drawn,done⟩ := Option.bind_eq_some_iff.mp rest
  cases done
  refine ⟨tr,children,raw,batch,rounds,(readFixed_iff ..).mp wire,?_,drawn,rfl⟩
  rw [quarter_eval]
  by_contra bad
  simp [guard,bad] at checked

noncomputable def tableAt {n : Nat} (tabs : Fin n → Nat → E) (point : List E) (j : Fin n) := mle point (tabs j)

def LayerHit {m : Nat} (tabs : Fin m → Nat → E) (comb : MvPolynomial (Fin m) E) (eq : List E)
    {f : Format} (tr : Trace f) (claim : E) :=
  AkitaFactored.Repair (AkitaFactoredCombination.terminal tabs comb) (AkitaFactoredCombination.round tabs comb eq)
    (steps eq tr) [] claim

def TreeHit (digits : Nat → E) (eq : List E) (p : Product) (leaf : Leaf) : Prop :=
  let point := p.trace.rounds.map (·.challenge)
  let claim := (LeafStart.batched p).claim
  LayerHit (hTables digits) productComb eq p.trace 0 ∨
    p.gamma ∈ batchRoots p.children (tableAt (hTables digits) point) ∨
    ∃ (tr : Trace quartic) (children : Fin 8 → E) (raw : List UInt8) (batch : Draw),
      readRounds quartic point.length true (absorbElement p.state 0 claim) p.remaining = some tr ∧
      tr.remaining = (element.vector 8).encode children ++ raw ∧
      draw 3 ((List.ofFn children).foldl Cursor.element ⟨tr.state,0⟩) raw = some batch ∧
      leaf = ⟨tr.rounds.map (·.challenge),AkitaFactored.horner (List.ofFn children) batch.challenge,
        batch.challenge,batch.state,batch.remaining⟩ ∧
      (LayerHit (qTables digits) (quarticComb p.gamma) point tr claim ∨
        batch.challenge ∈ batchRoots children (tableAt (qTables digits) leaf.point))

theorem pair_batch (x : Fin 2 → E) (g : E) : AkitaFactored.horner (List.ofFn x) g = x 0 + g*x 1 := by
  simp [AkitaFactored.horner,List.ofFn_succ]
  ring

theorem classify (digits : Nat → E) (eq : List E) (state : Array UInt64) (raw : List UInt8) (p : Product)
    (leaf : Leaf) (parsed : readProduct eq state raw = some p) (next : readQuartic p = some leaf)
    (nonzero : mle eq (fun i => roots 32 (digits i)) ≠ 0) :
    TreeHit digits eq p leaf ∨ leaf.input ≠ mle leaf.point (fun i => leafValueAt 8 leaf.gamma (AkitaDigitRange.image (digits i))) := by
  classical
  obtain ⟨pRound,_,pEnd,_⟩ := (readProduct_iff ..).mp parsed
  let pp := p.trace.rounds.map (·.challenge)
  let actual := tableAt (hTables digits) pp
  have len := ((readRounds_iff ..).mp pRound).1
  rcases layer_path (hTables digits) productComb productFormat productComb_degree eq p.trace 0 len
    (by rwa [product_initial,ne_comm]) with repair | mismatch
  · exact Or.inl (Or.inl repair)
  have diff : p.children ≠ actual := by
    intro same
    apply mismatch
    rw [pEnd,same]
    simp [AkitaFactoredCombination.terminal,productComb,actual,tableAt,pp]
  let claim := (LeafStart.batched p).claim
  by_cases masks : p.gamma ∈ batchRoots p.children actual
  · exact Or.inl (Or.inr (Or.inl masks))
  have wrong : claim ≠ AkitaFactored.truth (AkitaFactoredCombination.terminal (qTables digits) (quarticComb p.gamma)) pp [] := by
    intro same
    apply masks
    apply batch_hit diff
    simpa only [pair_batch,actual,tableAt,quarter_initial,LeafStart.claim,claim] using same
  obtain ⟨tr,children,tail,batch,rounds,bytes,checked,drawn,leafEq⟩ := quartic_checked p leaf next
  let qp := tr.rounds.map (·.challenge)
  let trueQ := tableAt (qTables digits) qp
  have width := ((readRounds_iff ..).mp rounds).1
  rcases layer_path (qTables digits) (quarticComb p.gamma) quartic (quarter_degree _) pp tr claim width wrong with qr | miss
  · exact Or.inl (Or.inr (Or.inr ⟨tr,children,tail,batch,rounds,bytes,drawn,leafEq,Or.inl qr⟩))
  have distinct : children ≠ trueQ := by
    intro same
    apply miss
    exact checked.trans (congrArg (fun v => MvPolynomial.eval v (quarticComb p.gamma)) same)
  by_cases masked : batch.challenge ∈ batchRoots children trueQ
  · exact Or.inl (Or.inr (Or.inr ⟨tr,children,tail,batch,rounds,bytes,drawn,leafEq,Or.inr (by simpa only [leafEq] using masked)⟩))
  · right
    intro bound
    apply masked
    apply batch_hit distinct
    rw [leafEq] at bound
    exact bound.trans (leaf_initial digits qp batch.challenge).symm

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRangeTree
