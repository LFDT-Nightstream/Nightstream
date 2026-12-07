import ProtogaLattice.Implementation.Compression.Akita.Terminal.Relation.Matrix
import ProtogaLattice.Proofs.Compression.Akita.Setup.QueryTable

/-! # Boolean table for the terminal relation matrix and trace weight

Akita d50f700, `setup_contribution/structured_reduced.rs` and `stages/stage2.rs`.
The low six bits select ring coefficients and the high eleven bits select lanes. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWeightTable
open CompressedArgument Compression.Lib AkitaTerminalRawMatrix AkitaTerminalCubicOutput
attribute [local instance] Circuit.fact_nonSquare_v1

def Represented (bits : Nat) (f : List E → E) : Prop :=
  ∃ t : Nat → E, ∀ p, p.length = bits → mle p t = f p

namespace Represented
variable {n : Nat} {f g : List E → E}

theorem constant (a : E) : Represented n (fun _ => a) :=
  ⟨fun _ => a, fun p _ => mle_const p a⟩

theorem basis (i : Nat) : Represented n (fun p => eqAt p i) :=
  ⟨AkitaSetupQuery.basis n i, fun p hp => hp ▸ AkitaSetupQuery.mle_basis p i⟩

theorem add (a : Represented n f) (b : Represented n g) : Represented n (fun p => f p + g p) := by
  obtain ⟨t,ht⟩ := a
  obtain ⟨u,hu⟩ := b
  exact ⟨fun i => t i + u i, fun p h => by rw [mle_add,ht p h,hu p h]⟩

theorem scale (a : E) (h : Represented n f) : Represented n (fun p => a*f p) := by
  obtain ⟨t,ht⟩ := h
  exact ⟨fun i => a*t i, fun p l => by rw [mle_mul_left,ht p l]⟩

theorem rightScale (h : Represented n f) (a : E) : Represented n (fun p => f p*a) := by
  simpa only [mul_comm a] using scale a h

theorem sum {ι : Type} (s : Finset ι) (v : ι → List E → E) (h : ∀ i ∈ s, Represented n (v i)) :
    Represented n (fun p => ∑ i ∈ s, v i p) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (constant (n := n) 0)
  | insert a s ha ih =>
    simpa [ha] using add (h a (by simp)) (ih fun i hi => h i (by simp [hi]))

theorem listSum {ι : Type} (s : List ι) (v : ι → List E → E) (h : ∀ i, Represented n (v i)) :
    Represented n (fun p => (s.map fun i => v i p).sum) := by
  induction s with
  | nil => simpa using (constant (n := n) 0)
  | cons a s ih => simpa using add (h a) ih

theorem join {m : Nat} (lo : Represented n f) (hi : Represented m g) :
    Represented (n+m) (fun p => f (p.take n)*g (p.drop n)) := by
  obtain ⟨t,ht⟩ := lo
  obtain ⟨u,hu⟩ := hi
  refine ⟨AkitaSetupQuery.joinTable n t u, fun p h => ?_⟩
  have l : (p.take n).length = n := by simp [h]
  have r : (p.drop n).length = m := by simp [h]
  have eq := AkitaSetupQuery.mle_joinTable (p.take n) (p.drop n) t u
  rwa [List.take_append_drop,l,ht _ l,hu _ r] at eq
end Represented

theorem trace_table (p : AkitaTerminalRawRelation.Prepared) (tau : List E) :
    Represented 17 (traceWeightAt 8 p tau) := by
  let packed := AkitaTerminalCheck.packPsi fun i => eqAt (p.reduction.point.take 5) i.val
  let inner := fun (lo : List E) => ∑ i : Fin 64, eqAt lo i.val * innerCoefficient packed i
  let positions := fun (hi : List E) => ((List.range 7).map fun b =>
    eqAt (p.reduction.point.drop 14) b * ((List.range 11).map fun d =>
      (64:E)^d * eqAt hi (512+11*b+d)).sum).sum
  change Represented 17 (fun x => eqAt tau 14 * p.reduction.weight * inner (x.take 6) * positions (x.drop 6))
  simp only [mul_assoc]
  apply Represented.scale
  apply Represented.scale
  apply Represented.join (n := 6) (m := 11) (f := inner) (g := positions)
  · apply Represented.sum
    intro i _
    exact (Represented.basis i.val).rightScale _
  · apply Represented.listSum
    intro b
    apply Represented.scale
    apply Represented.listSum
    intro d
    exact Represented.scale _ (Represented.basis _)

def residue (alpha : E) (shift : Fin 64) (lo : List E) : E :=
  ∑ k : Fin 64, if k.val+shift.val < 64 then eqAt lo k.val * alpha^((k.val+shift.val)%64)
    else -(eqAt lo k.val * alpha^((k.val+shift.val)%64))

def lane (j : Nat) (hi : List E) : E :=
  if j < 2*256+77+616 then eqAt hi j else 0

def highWeights (tau hi : List E) : Weights := ⟨fun _ => 0, fun i => eqAt tau i.val,fun j => lane j hi⟩

theorem native_residue (alpha : E) (tau p : List E) (j : Fin 64) :
    (weights alpha tau p).residue j = residue alpha j (p.take 6) := by
  simp [weights,weightsAt,residue]

theorem native_lane (alpha : E) (tau p : List E) (j : Nat) :
    (weights alpha tau p).lanes j = lane j (p.drop 6) := by
  by_cases h : j < 2*256+77+616 <;> simp [weights,weightsAt,lane,getElem?_def,h]

theorem residue_table (alpha : E) (j : Fin 64) : Represented 6 (residue alpha j) := by
  apply Represented.sum
  intro k _
  by_cases h : k.val+j.val < 64
  · simpa only [h,ite_true] using (Represented.basis k.val (n := 6)).rightScale (alpha^((k.val+j.val)%64))
  · simpa only [h,ite_false,neg_one_mul] using
      Represented.scale (-1) ((Represented.basis k.val (n := 6)).rightScale (alpha^((k.val+j.val)%64)))

theorem lane_table (j : Nat) : Represented 11 (lane j) := by
  unfold lane
  split <;> first | exact Represented.basis _ | exact Represented.constant _

theorem folded_table (tau : List E) (j : Nat) :
    Represented 11 (fun hi => (highWeights tau hi).folded j) := by
  simpa only [Weights.folded,highWeights,neg_one_mul] using Represented.scale (-1) ((lane_table (2*j)).add ((lane_table (2*j+1)).scale 64))

theorem row_table (tau : List E) {n : Nat} (r : Fin 8) (c : Fin n) :
    Represented 11 (fun hi => (highWeights tau hi).rowScalar r c) := by
  unfold Weights.rowScalar
  apply Represented.add
  · apply Represented.add
    · exact (folded_table tau c.val).scale _
    · split <;> first | exact (lane_table _).scale _ | exact Represented.constant _
  · split <;> first | exact (lane_table _).scale _ | exact Represented.constant _

theorem row_high (alpha : E) (tau p : List E) {n : Nat} (r : Fin 8) (c : Fin n) :
    (weights alpha tau p).rowScalar r c = (highWeights tau (p.drop 6)).rowScalar r c := by
  simp only [Weights.rowScalar,Weights.folded,native_lane]
  simp [highWeights,weights,weightsAt]

theorem setup_table (alpha : E) (tau : List E) (A : AkitaTerminalCheck.Matrix) :
    Represented 17 (fun p => (weights alpha tau p).setup A) := by
  unfold Weights.setup Weights.setupAt
  apply Represented.sum
  intro r _
  apply Represented.sum
  intro c _
  simp only [row_high,native_residue]
  let inner := fun (lo : List E) => ∑ j : Fin 64, AkitaTerminalRawRelation.base ((A r c).coeff j) * residue alpha j lo
  have low : Represented 6 inner := Represented.sum _ _ fun j _ => (residue_table alpha j).scale _
  change Represented 17 (fun p => (highWeights tau (p.drop 6)).rowScalar r c * inner (p.take 6))
  simpa only [mul_comm (inner _)] using low.join (row_table tau r c)

theorem digits_table (tau : List E) (start : Nat) :
    Represented 11 (fun hi => (highWeights tau hi).digits start) :=
  Represented.sum _ _ fun d _ => (lane_table _).scale ((64:E)^d.val)

theorem native_digits (alpha : E) (tau p : List E) (start : Nat) :
    (weights alpha tau p).digits start = (highWeights tau (p.drop 6)).digits start := by
  simp only [Weights.digits,native_lane,highWeights]

theorem native_folded (alpha : E) (tau p : List E) (j : Nat) :
    (weights alpha tau p).folded j = (highWeights tau (p.drop 6)).folded j := by
  simp only [Weights.folded,native_lane,highWeights]

theorem native_rows (alpha : E) (tau p : List E) (i : Fin 16) :
    (weights alpha tau p).rows i = eqAt tau i.val := by simp [weights,weightsAt]

theorem structured_table (alpha : E) (tau rho : List E) (supports : List AkitaRecursiveGroups.Support) :
    Represented 17 (fun p => (weights alpha tau p).structured rho supports) := by
  unfold Weights.structured Weights.structuredAt
  simp only [native_residue,native_rows,native_digits,native_folded]
  apply Represented.add
  · apply Represented.listSum
    intro cb
    let low := fun (lo : List E) => ∑ k : Fin 64,
      AkitaTerminalRawRelation.base ((AkitaTerminalCheck.denseChallenge cb.1).coeff k) * residue alpha k lo
    let high := fun (hi : List E) => eqAt tau 0 * (highWeights tau hi).digits (512+11*cb.2) +
      ∑ i : Fin 8, eqAt tau (1+i.val) * (highWeights tau hi).digits (512+77+11*(8*cb.2+i.val))
    apply Represented.join (n := 6) (m := 11) (f := low) (g := high)
    · exact Represented.sum _ _ fun k _ => (residue_table alpha k).scale _
    · exact ((digits_table tau _).scale _).add (Represented.sum _ _ fun i _ => (digits_table tau _).scale _)
  · apply Represented.scale
    apply Represented.sum
    intro i _
    let v := eqAt ((rho.drop 6).take 8) i.val
    let low := fun lo => residue alpha 0 lo * AkitaTerminalRawRelation.base v.re +
      (residue alpha 16 lo-residue alpha 48 lo)*AkitaTerminalRawRelation.base v.im
    apply Represented.join (n := 6) (m := 11) (f := low) (g := fun hi => (highWeights tau hi).folded i.val)
    · have diff : Represented 6 (fun lo => residue alpha 16 lo-residue alpha 48 lo) := by
        simpa only [neg_one_mul,sub_eq_add_neg] using (residue_table alpha 16).add ((residue_table alpha 48).scale (-1))
      exact ((residue_table alpha 0).rightScale _).add (diff.rightScale _)
    · exact folded_table tau i.val

theorem exists_table (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext)
    (p : AkitaTerminalRawRelation.Prepared) (tau : List E) :
    ∃ table : Nat → E, ∀ point value, evaluate A ctx point = some value →
      mle point table = value + traceWeightAt 8 p tau point := by
  cases h : ctx.draws with
  | nil => exact ⟨fun _ => 0, fun _ _ ok => by simp [evaluate,h] at ok⟩
  | cons g gs =>
    cases gs with
    | cons g' gs => exact ⟨fun _ => 0, fun _ _ ok => by simp [evaluate,h] at ok⟩
    | nil =>
      obtain ⟨table,rep⟩ := ((structured_table ctx.alpha ctx.tau1 ctx.openingPoint g.supports.toList).add
        (setup_table ctx.alpha ctx.tau1 A)).add (trace_table p tau)
      refine ⟨table, fun point value ok => ?_⟩
      unfold evaluate at ok
      rw [h] at ok
      simp only [guard, Option.bind_eq_bind, Option.bind, pure] at ok
      split at ok <;> simp_all

def vertex : Nat → Nat → List E
  | 0, _ => []
  | n+1, i => (if i % 2 = 1 then 1 else 0) :: vertex n (i/2)

theorem vertex_length (n i : Nat) : (vertex n i).length = n := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih => simp [vertex,ih]

theorem mle_vertex (n i : Nat) (t : Nat → E) (fits : i < 2^n) : mle (vertex n i) t = t i := by
  induction n generalizing i t with
  | zero =>
    have eqn : i = 0 := by simpa using fits
    subst i
    rfl
  | succ n ih =>
    rw [pow_succ] at fits
    have half : i/2 < 2^n := by omega
    rw [vertex,mle_cons,ih _ _ half]
    unfold bindLow
    split
    · rename_i odd
      simp [show 2*(i/2)+1=i by omega]
    · rename_i even
      simp [show 2*(i/2)=i by omega]

theorem same_width (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext) (p r : List E) (v : E)
    (ok : evaluate A ctx p = some v) (len : r.length = 17) :
    p.length = 17 ∧ ∃ w, evaluate A ctx r = some w := by
  cases h : ctx.draws with
  | nil => simp [evaluate,h] at ok
  | cons g gs =>
    cases gs with
    | cons g' gs => simp [evaluate,h] at ok
    | nil =>
      unfold evaluate at ok ⊢
      rw [h] at ok ⊢
      simp only [guard,Option.bind_eq_bind,Option.bind,pure] at ok ⊢
      split at ok <;> simp_all

def baseTable (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext)
    (p : AkitaTerminalRawRelation.Prepared) (tau : List E) (i : Nat) : E :=
  let point := vertex 17 i
  (evaluate A ctx point).getD 0 + traceWeightAt 8 p tau point

theorem endpoint (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext)
    (p : AkitaTerminalRawRelation.Prepared) (tau point : List E) (value : E)
    (accepted : evaluate A ctx point = some value) :
    mle point (baseTable A ctx p tau) = value + traceWeightAt 8 p tau point := by
  obtain ⟨t,rep⟩ := exists_table A ctx p tau
  rw [← rep point value accepted]
  apply mle_congr
  intro i hi
  obtain ⟨len,w,ok⟩ := same_width A ctx point (vertex 17 i) value accepted (vertex_length ..)
  rw [len] at hi
  have valueAt := rep (vertex 17 i) w ok
  rw [mle_vertex _ _ t hi] at valueAt
  simp [baseTable,ok,valueAt]

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalWeightTable
