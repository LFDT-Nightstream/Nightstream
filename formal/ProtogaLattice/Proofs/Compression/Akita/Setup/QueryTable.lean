import ProtogaLattice.Implementation.Compression.Akita.Setup.Query
import ProtogaLattice.Implementation.Compression.Verifier.Pass

/-!
# Boolean setup table for the ordinary Stage 3 query

Akita d50f700, `setup_index_weight.rs::evaluate`. A prepared affine tensor adds
weighted pairs of setup and relation addresses. The relation point is already fixed
when Stage 3 evaluates the multilinear extension in the setup address.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupQuery

open CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

def basis (bits index address : ℕ) : E := if address = index % 2^bits then 1 else 0

theorem mle_basis (point : List E) (index : ℕ) :
    mle point (basis point.length index) = eqAt point index := by
  rw [mle_eq_cubeSum,cubeSum_eq_sum_range]
  simp only [basis,mul_ite,mul_one,mul_zero,Finset.sum_ite_eq',Finset.mem_range,
    Nat.mod_lt _ (by positivity : 0 < 2^point.length),ite_true]
  simpa [eqAt] using Compression.Verifier.eqAt_split point.length point index

theorem sum_axis (point : List E) (entries : List E) (f : ℕ → ℕ → E) (k : ℕ) (acc : ℕ → E) :
    mle point (fun address => (entries.foldl (fun (j,total) v => (j+1,total+v*f j address)) (k,acc address)).2) =
      (entries.foldl (fun (j,total) v => (j+1,total+v*mle point (f j))) (k,mle point acc)).2 := by
  induction entries generalizing k acc with
  | nil => rfl
  | cons v vs ih =>
    simp only [List.foldl_cons]
    rw [ih (k+1) (fun address => acc address + v*f k address),mle_add,mle_mul_left]

theorem mle_contractAxes (left : List E) (right : ℕ → E) (axes : List Axis) (i j : ℕ) :
    mle left (fun address => contractAxes (fun k => basis left.length k address) right axes i j) =
      contractAxes (eqAt left) right axes i j := by
  induction axes generalizing i j with
  | nil =>
    simp only [contractAxes]
    rw [show (fun x => basis left.length i x * right j) =
        (fun x => right j * basis left.length i x) by funext x; ring,
      mle_mul_left,mle_basis,mul_comm]
  | cons axis rest ih =>
    simp only [contractAxes]
    rw [sum_axis left axis.scalars
      (fun k x => contractAxes (fun h => basis left.length h x) right rest
        (i+k*axis.leftStride) (j+k*axis.rightStride)) 0 (fun _ => 0)]
    simp only [ih,mle_const]

def joinTable (bits : ℕ) (low high : ℕ → E) (i : ℕ) : E :=
  low (i % 2^bits) * high (i / 2^bits)

theorem mle_joinTable (low high : List E) (f g : ℕ → E) :
    mle (low ++ high) (joinTable low.length f g) = mle low f * mle high g := by
  rw [mle_append_split,← mle_mul_left]
  apply mle_congr
  intro j _
  rw [mul_comm (mle low f),← mle_mul_left]
  apply mle_congr
  intro i small
  unfold joinTable
  rw [Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt small,Nat.add_mul_div_left _ _ (by positivity),
    Nat.div_eq_of_lt small,zero_add,mul_comm]

theorem mle_list_sum {α : Type} (point : List E) (entries : List α) (f : α → ℕ → E) :
    mle point (fun i => (entries.map (fun a => f a i)).sum) =
      (entries.map (fun a => mle point (f a))).sum := by
  induction entries with
  | nil => simp [mle_const]
  | cons a rest ih => simp only [List.map_cons,List.sum_cons,mle_add,ih]

def Tensor.table (t : Tensor) (bits : ℕ) (right : List E) (address : ℕ) : E :=
  t.contract (fun k => basis bits k address) (eqAt right)

theorem Tensor.mle_table (t : Tensor) (left right : List E) :
    mle left (t.table left.length right) = t.contract (eqAt left) (eqAt right) := by
  change mle left (fun x => t.scalar * _) = _
  rw [mle_mul_left,mle_contractAxes]
  rfl

def Role.table (role : Role) (bits baseBits : ℕ) (alpha : E) (relation : List E) : ℕ → E :=
  let a := alpha ^ (2^baseBits : ℕ)
  joinTable role.laneBits (fun j => a^j) fun i =>
    ((role.project a).map fun t => t.table (bits-role.laneBits) relation i).sum

theorem Role.mle_table (role : Role) (baseBits : ℕ) (alpha : E) (setup relation : List E)
    (fits : role.laneBits ≤ setup.length) :
    mle setup (role.table setup.length baseBits alpha relation) = role.evaluate baseBits alpha setup relation := by
  let low := setup.take role.laneBits
  let high := setup.drop role.laneBits
  have parts : low ++ high = setup := List.take_append_drop ..
  have lowLen : low.length = role.laneBits := by simp [low,fits]
  unfold Role.table Role.evaluate
  change mle setup (joinTable _ _ _) = _
  conv_lhs => rw [← parts,← lowLen, mle_joinTable]
  rw [mle_list_sum,← powerEval_eq_mle]
  congr 1
  apply congrArg List.sum
  apply List.map_congr_left
  intro t _
  have lookup (x : List E) : (AkitaRelationMatrix.selector x).get = eqAt x :=
    funext (AkitaRelationMatrix.selector_eq x)
  simpa only [List.length_append,Nat.add_sub_cancel_left,lookup] using t.mle_table high relation

/-- The prepared singleton query as a Boolean setup table. Its arguments are fixed
before the setup sumcheck's first message and challenge. -/
def flatTable (g : Geometry) (roles : List Role) (alpha : E) (stageTwo : List E) : ℕ → E :=
  let bridge := (stageTwo.drop g.relationBits).take (g.setupBits - g.relationBits)
  let factor := powerEval (alpha^(2^g.relationBits : ℕ)) bridge
  let setupTable := fun i => factor *
    (roles.map (fun role => role.table g.setupIndexBits g.setupBits alpha (stageTwo.drop g.setupBits) i)).sum
  joinTable g.setupBits (fun i => alpha^i)
    (joinTable g.setupIndexBits setupTable (fun j => if j = 0 then 1 else 0))

theorem weight_eq_mle (g : Geometry) (roles : List Role) (alpha : E) (two three : List E) (w : E)
    (computed : weight g roles alpha two three = some w) : w = mle three (flatTable g roles alpha two) := by
  unfold weight at computed
  obtain ⟨_,shape,computed⟩ := Option.bind_eq_some_iff.mp computed
  obtain ⟨_,_,computed⟩ := Option.bind_eq_some_iff.mp computed
  have dims : g.setupBits + g.setupIndexBits ≤ three.length ∧
      ∀ role ∈ roles, role.laneBits ≤ g.setupIndexBits := by
    simp [guard] at shape
    exact ⟨shape.2.2.1, fun r hr => (shape.2.2.2.2 r hr).1⟩
  let coef := three.take g.setupBits
  let setup := (three.drop g.setupBits).take g.setupIndexBits
  let high := three.drop (g.setupBits+g.setupIndexBits)
  have ncoef : coef.length = g.setupBits := by simp [coef,show g.setupBits ≤ three.length by omega]
  have nsetup : setup.length = g.setupIndexBits := by
    simp [setup,show g.setupIndexBits ≤ three.length - g.setupBits by omega]
  have parts : coef ++ (setup ++ high) = three := by
    unfold coef setup high
    rw [← List.drop_drop, List.take_append_drop, List.take_append_drop]
  have zeroAt : mle high (fun j => if j = 0 then (1 : E) else 0) = eqAt high 0 := by
    have h : basis high.length 0 = fun j => if j = 0 then (1 : E) else 0 := by
      funext j
      by_cases h : j = 0 <;> simp [basis,h]
    rw [← h,mle_basis]
  have tables :
      mle setup (fun i => (roles.map (fun r => r.table g.setupIndexBits g.setupBits alpha (two.drop g.setupBits) i)).sum) =
      (roles.map fun r => r.evaluate g.setupBits alpha setup (two.drop g.setupBits)).sum := by
    rw [mle_list_sum,← nsetup]
    apply congrArg List.sum
    exact List.map_congr_left fun r hr => r.mle_table _ _ _ _ (nsetup ▸ dims.2 r hr)
  rw [← Option.some.inj computed]
  unfold flatTable
  conv_rhs => arg 1; rw [← parts]
  rw [← ncoef, mle_joinTable,← nsetup,mle_joinTable, zeroAt,mle_mul_left]
  rw [ncoef,nsetup,tables,← powerEval_eq_mle]
  dsimp only [coef,setup,high]
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupQuery
