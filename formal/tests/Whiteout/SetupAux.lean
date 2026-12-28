import tests.Whiteout.BindingPrefix

/-! # The sliced first-message commitment and the six compression maps -/

namespace Whiteout.SetupAux

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
open Whiteout.FiatShamir hiding address
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [`forward] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Scan `Whiteout.Scan
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [`B] :: s.openDecls }

open Finset
open ProtogaLattice.Compression.Algebra (mulX sum_range_mul)

private def flat {n : ℕ} (v : Bits n) (j : ℕ) : B :=
  if h : j < 64*n then
    have hn : 0 < n := Nat.pos_of_ne_zero fun hz => by simp [hz] at h
    v ⟨j/n,(Nat.div_lt_iff_lt_mul hn).mpr h⟩ ⟨j%n,Nat.mod_lt _ hn⟩
  else 0

private theorem flat_planes (u : InputAux) (base n j : ℕ) (hj : j < 64*n) :
    flat (planes u base n) j = padAux u (base+j) := by
  simp only [flat,dite_eq_left hj,planes,Nat.add_assoc,Nat.mul_comm (j/n) n,Nat.div_add_mod]

private theorem flat_add {n : ℕ} (v w : Bits n) (j : ℕ) :
    flat (v + w) j = flat v j + flat w j := by
  unfold flat
  split <;> simp

private theorem flat_smul {n : ℕ} (c : B) (v : Bits n) (j : ℕ) :
    flat (c • v) j = c * flat v j := by
  unfold flat
  split <;> simp

-- akita-zk-common/src/pad_commit/compression.rs, apply_binary_public.
private def prefixRow (stream : Stream) (D cols : ℕ) (x : ℕ → B) (i : ℕ) : B :=
  ∑ c ∈ range cols, ProtogaLattice.Compression.Algebra.mul D
    (fun k => stream ((i/D*cols+c)*D+k)) (fun k => x (c*D+k)) (i%D)

private theorem prefixRow_eq (stream : Stream) (d cols : ℕ) (x : ℕ → B) (i : ℕ) :
    algebraMap B E (prefixRow stream (2^d) cols x i) =
      ∑ j ∈ range (cols*2^d), asColumn x j * entry d cols 0 stream i j := by
  rw [← forward_eq]
  simp only [prefixRow,forward]
  delta coefficients
  simp only [ProtogaLattice.Compression.Algebra.mul,mulX,
    asColumn,map_sum,map_mul,apply_ite,map_neg,zero_add]

-- akita-zk-common/src/sigma/first_message.rs, FirstMessageCommitSetup::adjoint_factors.
private def sliceRow {n : ℕ} (stream : Stream) (D S rows cols : ℕ) (v : Bits n) (i : ℕ) :=
  prefixRow stream D cols
    (fun j => flat v (D*(S*(j/D) + i/(rows*D)) + j%D)) (i%(rows*D))

private def sliced {n m : ℕ} (stream : Stream) (D S rows cols : ℕ) :
    Bits n →ₗ[B] Words m where
  toFun v i := sliceRow stream D S rows cols v i.val
  map_add' v w := by
    funext i
    simp only [Pi.add_apply,sliceRow,prefixRow,ProtogaLattice.Compression.Algebra.mul,flat_add,
      add_mul,sum_add_distrib]
  map_smul' c v := by
    funext i
    simp only [RingHom.id_apply,Pi.smul_apply,smul_eq_mul,sliceRow,prefixRow,
      ProtogaLattice.Compression.Algebra.mul,flat_smul,mul_assoc,mul_sum]

-- akita-zk-common/src/profile.rs, Q64Ext2Profile.
private def auxCommit (stream : Stream) : Bits 22144 →ₗ[B] Words 1024 :=
  sliced stream 64 8 2 2768

private def compressor (stream : Stream) (n : ℕ) : ChainKey n :=
  ChainKey.mk (sliced stream 64 1 1 n) (sliced stream 32 1 1 128)

private def resKey (stream : Stream) := compressor stream 1280
private def padKey (stream : Stream) := compressor stream 1280
private def fmKey (stream : Stream) := compressor stream 1024

private def place {m : ℕ} (start : ℕ) (v : Words m) (t : ℕ) :=
  if h : start ≤ t ∧ t < start+m then algebraMap B E (v ⟨t-start,by omega⟩) else 0

private theorem place_eq (start m : ℕ) (f : ℕ → B) (t : ℕ) :
    place start (fun i : Fin m => f i.val) t =
      ∑ i ∈ range m, algebraMap B E (f i) * delta (start+i,1) t := by
  unfold place
  split
  · rw [sum_eq_single_of_mem (t-start) (mem_range.mpr (by omega))]
    · simp only [delta,ite_eq_left (show t = start+(t-start) by omega),mul_one]
    · intro i _ ne
      simp only [delta,ite_eq_right (show ¬t = start+i by omega),mul_zero]
  · symm
    refine sum_eq_zero fun i hi => ?_
    have := mem_range.mp hi
    simp only [delta,ite_eq_right (show ¬t = start+i by omega),mul_zero]

private def block (d sl rows cols base start : ℕ) :=
  Rect.mk d sl rows cols 0 base (fun s i => (start+s*(rows*2^d)+i,1))

private theorem sliceRow_eq (stream : Stream) (u : InputAux)
    (d sl rows cols base start n s i : ℕ) (size : 2^d*(2^sl*cols) = 64*n)
    (hs : s < 2^sl) (hi : i < rows*2^d) :
    algebraMap B E (sliceRow stream (2^d) (2^sl) rows cols
      (planes u (2^d*(2^sl*base)) n) (rows*2^d*s+i)) =
      ∑ j ∈ range (cols*2^d), asColumn (padAux u)
        (address (block d sl rows cols base start) s j) * entry d cols 0 stream i j := by
  have pos : 0 < rows*2^d := by omega
  rw [sliceRow,Nat.mul_add_mod,Nat.mod_eq_of_lt hi,Nat.mul_add_div pos,
    Nat.div_eq_of_lt hi,Nat.add_zero,prefixRow_eq]
  refine sum_congr rfl fun j hj => ?_
  have bound : address (block d sl rows cols 0 start) s j < 64*n := by
    have a := (Nat.div_lt_iff_lt_mul (by positivity)).mpr (mem_range.mp hj)
    have b := Nat.mul_le_mul_left (2^sl)
      (show j/2^d + 1 ≤ cols from a)
    rw [Nat.mul_add,Nat.mul_one] at b
    have c := Nat.mul_le_mul_left (2^d)
      (show 2^sl * (j/2^d) + s + 1 ≤ 2^sl*cols by omega)
    rw [Nat.mul_add _ _ 1,Nat.mul_one,size] at c
    simp only [address,block,zero_add]
    exact lt_of_lt_of_le (Nat.add_lt_add_left (Nat.mod_lt _ (by positivity)) _) c
  simp only [address,block,zero_add] at bound
  rw [asColumn,flat_planes u _ _ _ bound]
  simp only [asColumn,address,block,Nat.mul_add,Nat.add_assoc]

private theorem block_eq (stream : Stream) (u : InputAux) (d sl rows cols base start n m : ℕ)
    (size : 2^d*(2^sl*cols) = 64*n) (shape : rows*2^d*2^sl = m) (t : ℕ) :
    applyRect stream (block d sl rows cols base start) (asColumn (padAux u)) t =
      place (m := m) start
        (sliced stream (2^d) (2^sl) rows cols (planes u (2^d*(2^sl*base)) n)) t := by
  subst m
  refine Eq.trans ?_ (place_eq start (rows*2^d*2^sl)
    (sliceRow stream (2^d) (2^sl) rows cols (planes u (2^d*(2^sl*base)) n)) t).symm
  rw [sum_range_mul]
  refine sum_congr rfl fun s hs => sum_congr rfl fun i hi => ?_
  rw [sliceRow_eq stream u d sl rows cols base start n s i size (mem_range.mp hs)
    (mem_range.mp hi),sum_mul,Nat.mul_comm (rows*2^d) s,← Nat.add_assoc]
  rfl

private theorem straight_eq (stream : Stream) (u : InputAux) (d cols base start n : ℕ)
    (size : 2^d*cols = 64*n) (t : ℕ) :
    applyRect stream (straight d 1 cols base start) (asColumn (padAux u)) t =
      place (m := 2^d) start (sliced stream (2^d) 1 1 cols (planes u (2^d*base) n)) t := by
  have h := block_eq stream u d 0 1 cols base start n (2^d) (by simpa) (by simp) t
  simp only [pow_zero,one_mul] at h
  rw [← h]
  simp only [applyRect,straight,block,pow_zero,sum_range_one,zero_mul,add_zero,address]

private def placeChain {n : ℕ} (start : ℕ) (k : ChainKey n) (b : ChainBits n) (t : ℕ) :=
  if start ≤ t ∧ t < start+96 then chainMatrix k b (t-start) else 0

private theorem placeChain_eq {n : ℕ} (start : ℕ) (k : ChainKey n) (b : ChainBits n) (t : ℕ) :
    placeChain start k b t = place start (ChainKey.k1 k (ChainBits.low b)) t +
      place (start+64) (ChainKey.k2 k (ChainBits.high b)) t := by
  unfold placeChain place chainMatrix
  split_ifs <;> try omega
  all_goals simp only [zero_add,add_zero,Nat.sub_sub]

private theorem keysAux_eq (s : Setup) (u : InputAux) (t : ℕ) :
    keysAux s u t = place 21761 (Setup.commit s (firstBits u)) t +
      (placeChain 22785 (Setup.res s) (resBits u) t +
      (placeChain 22881 (Setup.pad s) (padBits u) t +
       placeChain 22977 (Setup.fm s) (fmBits u) t)) := by
  unfold keysAux place placeChain
  split_ifs <;> try omega
  all_goals simp only [zero_add,add_zero]

private theorem seven (f : Fin 7 → E) :
    ∑ i, f i = f 0 + (f 1 + (f 2 + (f 3 + (f 4 + (f 5 + f 6))))) := by
  simp [Fin.sum_univ_succ]

-- akita-zk-common/src/completion/matrix.rs, TailSetupQueries::new.
private theorem realizes_aux (stream : Stream) (s : Setup)
    (commit : Setup.commit s = auxCommit stream) (res : Setup.res s = resKey stream)
    (pad : Setup.pad s = padKey stream) (fm : Setup.fm s = fmKey stream) (u : InputAux) :
    keysAux s u = emitRows stream auxRect (asColumn (padAux u)) := by
  funext t
  rw [keysAux_eq,commit,res,pad,fm,emitRows,seven]
  simp only [placeChain_eq,add_assoc]
  symm
  refine congrArg₂ (· + ·) (block_eq stream u 6 3 2 2768 0 21761 22144 1024 rfl rfl t) ?_
  refine congrArg₂ (· + ·) (straight_eq stream u 6 1280 22270 22785 1280 rfl t) ?_
  refine congrArg₂ (· + ·) (straight_eq stream u 5 128 47100 22849 64 rfl t) ?_
  refine congrArg₂ (· + ·) (straight_eq stream u 6 1280 23614 22881 1280 rfl t) ?_
  refine congrArg₂ (· + ·) (straight_eq stream u 5 128 49788 22945 64 rfl t) ?_
  exact congrArg₂ (· + ·) (straight_eq stream u 6 1024 24958 22977 1024 rfl t)
    (straight_eq stream u 5 128 51964 23041 64 rfl t)

end
end Whiteout.SetupAux
