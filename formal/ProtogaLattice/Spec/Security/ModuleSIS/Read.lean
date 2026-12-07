import ProtogaLattice.Spec.Security.ModuleSIS.Wire

/-! # Reading a Paper 2 integer witness from a solver's output tape -/

namespace ProtogaLattice.Params.ModuleSISWire

private abbrev Parser (α : Type) := List Bool → Option (α × List Bool)

private def readDigits : Parser (List Bool)
  | false :: xs => some ([],xs)
  | true :: false :: xs => (readDigits xs).map fun (bs,rest) => (false :: bs,rest)
  | true :: true :: false :: false :: xs => (readDigits xs).map fun (bs,rest) => (true :: bs,rest)
  | _ => none

private theorem digits_records (bs xs : List Bool) :
    readDigits (records bs bit ++ xs) = some (bs,xs) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    cases b <;> exact (congrArg (Option.map _) ih).trans rfl

private def readNat : Parser ℕ := fun xs =>
  (readDigits xs).map fun (bs,rest) => (bs.foldr Nat.bit 0,rest)

private theorem nat_tail (n : ℕ) (xs : List Bool) : readNat (natural n ++ xs) = some (n,xs) := by
  have eqn (k : ℕ) : k.bits.foldr Nat.bit 0 = k := by
    induction k using Nat.binaryRec' with
    | zero => rfl
    | bit b k h ih => rw [Nat.bits_append_bit k b h,List.foldr_cons,ih]
  simp only [readNat,natural,digits_records,Option.map_some,eqn]

private def readInt : Parser ℤ
  | true :: false :: xs => (readNat xs).map fun (m,rest) => ((m:ℤ),rest)
  | true :: true :: false :: false :: xs => (readNat xs).map fun (m,rest) => (-(m:ℤ),rest)
  | _ => none

private theorem int_tail (z : ℤ) (xs : List Bool) : readInt (integer z ++ xs) = some (z,xs) := by
  by_cases h : z < 0 <;> simp [integer,bit,h,readInt,nat_tail,abs_of_neg,abs_of_nonneg,show ¬z < 0 → 0 ≤ z by omega]

private def fields {α : Type} (item : Parser α) : ℕ → ℕ → Array α → Parser (Array α)
  | 0,_,acc,false::xs => some (acc,xs)
  | n+1,j,acc,true::true::xs => do
    let (idx,ys) ← readNat xs
    if idx ≠ j then none else
      let (x,zs) ← item ys
      fields item n (j+1) (acc.push x) zs
  | _,_,_,_ => none

private def table {α : Type} (item : Parser α) (n : ℕ) (xs : List Bool) : Option ((Fin n → α) × List Bool) := do
  let (arr,rest) ← fields item n 0 #[] xs
  if h : arr.size = n then return ((fun i => arr[i.val]'(h ▸ i.isLt)),rest) else none

private theorem table_tail {α : Type} (item : Parser α) (code : α → List Bool)
    (reads : ∀ a ys, item (code a ++ ys) = some (a,ys)) (n : ℕ) (f : Fin n → α) (xs : List Bool) :
    table item n (indexed (fun i => code (f i)) ++ xs) = some (f,xs) := by
  have scan (k j : ℕ) (g : Fin k → α) (acc : Array α) :
      fields item k j acc (records (List.finRange k) (fun i => true :: (natural (j+i.val) ++ code (g i))) ++ xs) =
        some (acc ++ (List.ofFn g).toArray,xs) := by
    induction k generalizing j acc with
    | zero => simp [fields,records,List.finRange_zero]
    | succ k ih =>
      have inds : List.finRange (k+1) = 0 :: (List.finRange k).map Fin.succ := by
        change List.ofFn id = _
        rw [List.ofFn_succ]; change _ = 0 :: (List.ofFn id).map Fin.succ
        rw [List.map_ofFn]; rfl
      have head : records (List.finRange (k+1)) (fun i => true :: (natural (j+i.val) ++ code (g i))) =
          true :: true :: (natural j ++ code (g 0) ++ records (List.finRange k)
            (fun i => true :: (natural ((j+1)+i.val) ++ code (g i.succ)))) := by
        simp only [records,inds,List.flatMap_cons,List.flatMap_map,List.cons_append,List.append_assoc,
          Fin.val_zero,Nat.add_zero,Fin.val_succ]
        simp only [show ∀ i : Fin k, j+(i.val+1) = j+1+i.val by intro i; omega]
      rw [head]
      simp only [List.cons_append,List.append_assoc,fields,nat_tail,Option.bind_eq_bind,Option.bind_some,
        ne_eq,not_true_eq_false,ite_false,reads,ih,List.ofFn_succ]
      congr 2
      apply Array.toList_inj.mp
      simp [List.append_assoc]
  have result := scan n 0 f #[]
  simp only [Nat.zero_add,Array.empty_append] at result
  change fields item n 0 #[] (indexed (fun i => code (f i)) ++ xs) = _ at result
  simp [table,result]

def residue {q : ℕ} (a : ZMod q) := true :: (natural q ++ integer a.val)

def matrix (a : ModuleSISGame.Input) :=
  indexed fun c => indexed fun r => indexed fun j => residue (a c r j)

private def readResidue (modulus : ℕ) : Parser (ZMod modulus)
  | true :: xs => do
    let (q,ys) ← readNat xs
    if q ≠ modulus then none else
      let (z,rest) ← readInt ys
      if 0 ≤ z ∧ z < (modulus : ℤ) then return ((z.toNat : ZMod modulus),rest) else none
  | _ => none

private theorem residue_tail {q : ℕ} [NeZero q] (a : ZMod q) (xs : List Bool) :
    readResidue q (residue a ++ xs) = some (a,xs) := by
  have lt : (a.val : ℤ) < q := by exact_mod_cast a.val_lt
  have hz : 0 ≤ (a.val : ℤ) := Int.natCast_nonneg _
  simp only [residue,List.cons_append,List.append_assoc,readResidue,nat_tail,int_tail,
    Option.bind_eq_bind,Option.bind_some,ne_eq,not_true_eq_false,ite_false,hz,lt,and_self,
    ite_true,Int.toNat_natCast,ZMod.natCast_zmod_val]
  rfl

def readMatrix := table (table (table (readResidue v1Modulus) 64) 17) (2^19)

theorem matrix_tail (a : ModuleSISGame.Input) (xs : List Bool) :
    readMatrix (matrix a ++ xs) = some (a,xs) :=
  table_tail _ _ (table_tail _ _ (table_tail _ _ residue_tail 64) 17) _ a xs

theorem matrix_length (a : ModuleSISGame.Input) :
    (matrix a).length ≤ 2^19 * (4*19 + (17*(4*5 + (64*(4*6 + 519 + 3)+1) + 3)+1) + 3)+1 := by
  apply indexed_length _ 19 _ (by decide)
  intro c
  apply indexed_length _ 5 (64*(4*6 + 519 + 3)+1) (by decide)
  intro r
  apply indexed_length _ 6 519 (by decide)
  intro j
  have qlen := natural_length v1Modulus
  have vlen := integer_length ((a c r j).val : ℤ)
  have qsize : v1Modulus.size ≤ 64 := Nat.size_le.mpr (by decide)
  have vsize : (a c r j).val.size ≤ 64 := Nat.size_le.mpr ((a c r j).val_lt.trans (by decide))
  simp only [residue,List.length_cons,List.length_append,Int.natAbs_natCast] at *
  omega

private def readRow (d : ℕ) := table readInt d

private theorem row_tail {d : ℕ} (f : Fin d → ℤ) (xs : List Bool) :
    readRow d (indexed (fun j => integer (f j)) ++ xs) = some (f,xs) := by
  exact table_tail readInt integer int_tail d f xs

private theorem witness_tail {m d : ℕ} (z : Fin m → Fin d → ℤ) (xs : List Bool) :
    table (readRow d) m (witness z ++ xs) = some (z,xs) :=
  table_tail _ _ row_tail m z xs

theorem witness_prefix {m d : ℕ} {z y : Fin m → Fin d → ℤ} {xs ys : List Bool}
    (eqn : witness z ++ xs = witness y ++ ys) : z = y ∧ xs = ys := by
  have same := congrArg (table (readRow d) m) eqn
  rwa [witness_tail,witness_tail,Option.some.injEq,Prod.mk.injEq] at same

def readWitness (m d : ℕ) (xs : List Bool) : Option (Fin m → Fin d → ℤ) := do
  let (z,rest) ← table (readRow d) m xs
  if rest.isEmpty && witness z == xs then return z else none

theorem read_witness {m d : ℕ} (xs : List Bool) (z : Fin m → Fin d → ℤ) :
    readWitness m d xs = some z ↔ xs = witness z := by
  constructor
  · intro h
    simp only [readWitness,Option.bind_eq_bind,Option.bind_eq_some_iff] at h
    obtain ⟨⟨v,rest⟩,_,h⟩ := h
    split at h
    · rename_i ok
      cases Option.some.inj h
      exact (beq_iff_eq.mp (Bool.and_eq_true_iff.mp ok).2).symm
    · contradiction
  · rintro rfl
    have parse := witness_tail z []
    rw [List.append_nil] at parse
    simp only [readWitness,parse,Option.bind_eq_bind,Option.bind_some,List.isEmpty_nil,beq_self_eq_true,
      Bool.and_self,ite_true,pure]

noncomputable def answerOracle {T : Type} (coins : PMF T) (encoded : ModuleSISGame.Input → T → List Bool) :
    ModuleSISGame.Oracle :=
  fun key => coins.map (fun r => readWitness (2^19) 64 (encoded key r))

end ProtogaLattice.Params.ModuleSISWire
