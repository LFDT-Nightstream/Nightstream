import ProtogaLattice.Implementation.CCS.Computation.Poseidon2
import ProtogaLattice.Proofs.IVC.Verifier.Key.Poseidon.Permutation
import Mathlib.Data.Matrix.Mul

/-! # Bijectivity of the v1 Poseidon2 block permutation

DR-008 and DR-026 pin the width, S-box and round schedule in `Poseidon2.v1`. DR-025 pins the
internal diagonal. The inverse matrices below are checked against the images of the basis
under `externalG` and `internalG`, which agree with the executable field layers.
-/

namespace ProtogaLattice.Exec.Poseidon2.Pinned
open Matrix Fin.CommRing
open scoped Matrix
local notation "Q" => Params.v1Modulus
abbrev K := Fin Q
abbrev V := Fin 16 → K
abbrev Mat := Matrix (Fin 16) (Fin 16) K
def basis : List V := List.ofFn fun i => Pi.single i 1
def coeff (ext : Bool) : List V :=
  if ext then externalG (q := Q) (· • ·) basis else internalG (q := Q) (· • ·) v1Diagonal basis
def row (ext : Bool) (i : Fin 16) : V := (coeff ext).getD i.val 0
def matrix (ext : Bool) : Mat := Matrix.of (row ext)
def layer16 (ext : Bool) (xs : List K) := if ext then external xs else internal v1Diagonal xs

theorem rows (ext : Bool) (v : V) :
    List.ofFn (matrix ext *ᵥ v) = layer16 ext (List.ofFn v) := by
  let eval := fun c : V => c ⬝ᵥ v
  have zero : eval 0 = 0 := zero_dotProduct _
  have plus (a b : V) : eval (a+b) = eval a + eval b := add_dotProduct ..
  have times (k : K) (c : V) : eval (k • c) = k * eval c := smul_dotProduct k c v
  have base : basis.map eval = List.ofFn v := by
    simp only [basis,List.map_ofFn,Function.comp_def,eval,single_dotProduct,one_mul]
  have length : (coeff ext).length = 16 := by cases ext <;> simp [coeff,length_externalG,length_internalG,basis]
  have shape : List.ofFn (row ext) = coeff ext := by
    apply List.ext_getElem (List.length_ofFn.trans length.symm)
    intro i _ hi
    simp only [row,List.getElem_ofFn,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]
  change List.ofFn (eval ∘ row ext) = _
  rw [← List.map_ofFn (g := eval) (f := row ext),shape]
  cases ext
  · rw [coeff,ite_eq_right (by decide),internalG_map zero plus times,base,internalG_mul]; rfl
  · rw [coeff,ite_eq_left (by decide),externalG_map zero plus times,base,externalG_mul]; rfl

def fromField (z : ZMod Q) : K := ⟨z.val,z.val_lt⟩

def inverseM4 : List K := [-4,3,-11,17]

/-- The inverse of the four-block mixing matrix times the Plonky3 M4 inverse. -/
def extInv (i j : Fin 16) : K :=
  (if i.val/4 = j.val/4 then 4 else -1) * (inverseM4.getD ((4+j.val%4-i.val%4)%4) 0) *
    (fromField (175 : ZMod Q)⁻¹)

def diagInv (i : Fin 16) : K := fromField ((v1Diagonal.getD i.val 0 : ZMod Q)⁻¹)

/-- The rank-one inverse for the pinned diagonal uses `(1 + ∑ i, dᵢ⁻¹)⁻¹ = 5/9`. -/
def intInv (i j : Fin 16) : K :=
  (if i = j then diagInv i else 0) - diagInv i * diagInv j * (fromField (5 * (9 : ZMod Q)⁻¹))

def inverse (ext : Bool) : Mat := if ext then extInv else intInv

theorem left (ext : Bool) : inverse ext * matrix ext = 1 := by
  apply Matrix.ext
  intro i j
  apply Fin.ext
  cases ext <;> revert i j <;> decide +kernel

open IVC.LaneCost.KeyPoseidon (state_words extern_length round_length permute_block)
open IVC.LaneCost.KeyPoseidonRound (state)

theorem undo_matrix {ι R : Type} [Fintype ι] [DecidableEq ι] [CommRing R]
    (a b : Matrix ι ι R) (leftInv : a*b = 1) (v : ι → R) : a *ᵥ (b *ᵥ v) = v := by
  rw [Matrix.mulVec_mulVec,leftInv,Matrix.one_mulVec]

theorem layer_injective (ext : Bool) {s t : List K} (hs : s.length=16) (ht : t.length=16)
    (eq : layer16 ext s = layer16 ext t) : s = t := by
  have same : matrix ext *ᵥ state s = matrix ext *ᵥ state t := by
    apply List.ofFn_injective
    rw [rows,rows,state_words _ hs,state_words _ ht,eq]
  have undo (v : V) : inverse ext *ᵥ (matrix ext *ᵥ v) = v :=
    undo_matrix (ι := Fin 16) (R := K) (inverse ext) (matrix ext) (left ext) v
  have v : state s = state t := (undo _).symm.trans ((congrArg (fun v : V => inverse ext *ᵥ v) same).trans (undo _))
  exact (state_words _ hs).symm.trans ((congrArg List.ofFn v).trans (state_words _ ht))

theorem box_injective (c : K) : Function.Injective (fun x : K => pow (x+c) 7) := by
  intro x y eq
  change pow (x+c) 7 = pow (y+c) 7 at eq
  rw [pow_eq,pow_eq] at eq
  apply add_right_cancel (b := c)
  exact ProtogaLattice.Params.v1_pow_seven_bijective.1 eq

def indexed (op : ℕ → K → K) (xs : List K) :=
  (List.range xs.length).map fun i => op i (xs.getD i 0)

theorem indexed_injective (op : ℕ → K → K) (inj : ∀ i, Function.Injective (op i)) {s t : List K}
    (len : s.length=t.length) (eq : indexed op s = indexed op t) : s=t := by
  apply List.ext_getElem len
  intro i hi hj
  apply inj i
  have h := congrArg (fun l : List K => l.getD i 0) eq
  have eval (l : List K) (ok : i < l.length) :
      (indexed op l).getD i 0 = op i l[i] := by
    unfold indexed
    rw [List.getD_eq_getElem _ _ (by simpa only [List.length_map,List.length_range] using ok),List.getElem_map,List.getElem_range,List.getD_eq_getElem _ _ ok]
  change (indexed op s).getD i 0 = (indexed op t).getD i 0 at h
  rw [eval s hi,eval t hj] at h
  exact h

theorem round_injective (r : ℕ) {s t : List K} (hs : s.length=16) (ht : t.length=16)
    (eq : round v1 r s = round v1 r t) : s=t := by
  let c := fun i => Fin.ofNat Q ((v1.roundConstants.getD r []).getD i 0)
  unfold round at eq
  split at eq
  · let op := fun i (x : K) => pow (x+c i) 7
    apply indexed_injective op (fun i => box_injective (c i)) (hs.trans ht.symm)
    exact layer_injective true (by simp [indexed,hs,op]) (by simp [indexed,ht,op]) eq
  · let op := fun i (x : K) => if i=0 then pow (x+c 0) 7 else x
    have src (xs : List K) :
        indexed op xs = (List.range xs.length).map (fun i =>
          if i=0 then pow (xs.getD 0 0+c 0) 7 else xs.getD i 0) := by
      apply List.map_congr_left
      intro i _
      by_cases hi : i=0 <;> simp [op,hi]
    apply indexed_injective op (fun i => by by_cases h : i=0 <;> simp only [op,h,ite_true,ite_false]
                                            · exact box_injective _
                                            · exact Function.injective_id) (hs.trans ht.symm)
    apply layer_injective false (by simp [indexed,hs]) (by simp [indexed,ht])
    rw [src,src]
    exact eq

theorem rounds_injective (rounds : List ℕ) {s t : List K} (hs : s.length=16) (ht : t.length=16)
    (eq : rounds.foldl (fun v i => round v1 i v) s = rounds.foldl (fun v i => round v1 i v) t) : s=t := by
  induction rounds generalizing s t with
  | nil => exact eq
  | cons r rest ih => exact round_injective r hs ht (ih (round_length _ _ hs) (round_length _ _ ht) eq)

theorem block_roundtrip (s : Duplex.Block Q) : Duplex.toBlock (Duplex.ofBlock s) = s := by
  apply Prod.ext
  · funext i; fin_cases i <;> rfl
  · funext i; fin_cases i <;> rfl

theorem bijective : Function.Bijective (Duplex.v1 (q := Q)).permute := by
  apply Finite.injective_iff_bijective.mp
  intro s t h
  have eq := congrArg Duplex.ofBlock h
  rw [permute_block,permute_block] at eq
  have hs : (Duplex.ofBlock s).length = 16 := List.length_ofFn
  have ht : (Duplex.ofBlock t).length = 16 := List.length_ofFn
  have same := rounds_injective (List.range (v1.fullRounds+v1.partialRounds)) (extern_length _ hs) (extern_length _ ht) eq
  have orig := layer_injective true (s := Duplex.ofBlock s) (t := Duplex.ofBlock t) List.length_ofFn List.length_ofFn same
  exact (block_roundtrip s).symm.trans ((congrArg Duplex.toBlock orig).trans (block_roundtrip t))

noncomputable def permutation : Equiv.Perm (Duplex.Block Q) := Equiv.ofBijective Duplex.v1.permute bijective

@[simp] theorem permute_apply (s : Duplex.Block Q) : permutation s = Duplex.v1.permute s := rfl

end ProtogaLattice.Exec.Poseidon2.Pinned
