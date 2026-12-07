import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Walk

/-! # Ordered words and physical calls in the three initial squeezes -/

/-! # Word order and permutation calls for the three consecutive initial squeezes -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialWalk
open CheckpointFinalBlock CheckpointPermutation RoK RoK.PermutationWalk
local notation "Q" => Params.v1Modulus

structure Read where
  out : List F
  state : Duplex.State Q
  log : List (Block × Block)

def read (p : Block → Block) (st : Duplex.State Q) (n : ℕ) : Read :=
  let C := RoK.Duplex.squeeze st n
  ⟨(C.run p).1,(C.run p).2,C.trace p⟩

def joinRead (a b : Read) : Read := ⟨a.out++b.out,b.state,a.log++b.log⟩

theorem read_add (p : Block → Block) (s : Duplex.State Q) (k n : ℕ) :
    read p s (k+n) = joinRead (read p s k) (read p (read p s k).state n) := by
  induction k generalizing s with
  | zero => rw [Nat.zero_add]; rfl
  | succ k ih =>
    let first := RoK.Duplex.squeezeOne s
    let next := (first.run p).2
    have step (m : ℕ) : read p s (m+1) =
        ⟨(first.run p).1 :: (read p next m).out,(read p next m).state,first.trace p ++ (read p next m).log⟩ := by
      simp only [read,RoK.Duplex.squeeze,OracleComp.bind_eq,OracleComp.run_bind,OracleComp.run_map,
        OracleComp.trace_bind,OracleComp.trace_map,first,next]
    rw [Nat.succ_add,step,step,ih]
    simp [joinRead,List.append_assoc]

theorem full_chunk (x : Block) (i : Fin 13) (n : ℕ) (size : n+1 ≤ 12) :
    RoK.Duplex.squeeze (fullState x i) (n+1) = RoK.OracleComp.query x (fun b : Block =>
      pure (List.ofFn (fun j : Fin (n+1) => b.1 ⟨j.val,by change _ < 12; have := j.isLt; omega⟩),atPos b ⟨n+1,by omega⟩)) := by
  rw [RoK.Duplex.squeeze]
  apply congrArg (RoK.OracleComp.query x)
  funext b
  change ((fun ps => (b.1 0 :: ps.1,ps.2)) <$> RoK.Duplex.squeeze (atPos b 1) n) = _
  rw [slice b 1 n (by omega),mapPure,List.ofFn_succ]
  simp only [Fin.val_zero,Fin.val_succ,Fin.zero_eta]
  congr 2 <;> simp [Nat.add_comm]

theorem new_chunk (p : Block → Block) (x : Block) (i : Fin 13) (n : ℕ) (size : n+1 ≤ 12) :
    read p (fullState x i) (n+1) =
      ⟨List.ofFn (fun j : Fin (n+1) => (p x).1 ⟨j.val,by change _ < 12; have := j.isLt; omega⟩),atPos (p x) ⟨n+1,by omega⟩,[(x,p x)]⟩ := by
  rw [read,full_chunk x i n size]
  rfl

theorem old_chunk (p : Block → Block) (x : Block) (i : Fin 13) (n : ℕ) (size : i.val+n ≤ 12) :
    read p (atPos x i) n =
      ⟨List.ofFn (fun j : Fin n => x.1 ⟨i.val+j.val,by change _ < 12; have := j.isLt; omega⟩),atPos x ⟨i.val+n,by omega⟩,[]⟩ := by
  rw [read,slice x i n size]
  rfl

def words (rs : Rates) := (List.ofFn (fun i => List.ofFn (rs i))).flatten

theorem readings (p : Block → Block) (x : Block) (i : Fin 13) :
    let alpha := read p (fullState x i) 50
    let beta := read p alpha.state 12
    let gamma := read p beta.state 2
    let data := words (rates p x)
    (alpha.out,beta.out,gamma.out) = (data.take 50,(data.drop 50).take 12,(data.drop 62).take 2) ∧
      alpha.log++beta.log++gamma.log = (x::walk p x 5).zip (walk p x 6) := by
  dsimp only
  have twelve (b : Block) (i : Fin 13) := new_chunk p b i 11 (by decide)
  have two (b : Block) (i : Fin 13) := new_chunk p b i 1 (by decide)
  have alpha (b : Block) (i : Fin 13) :=
    read_add p (fullState b i) 12 38
  have chunk (b : Block) (n : ℕ) :
      read p (atPos b 12) (12+n) =
      joinRead (read p (fullState b 0) 12) (read p (read p (fullState b 0) 12).state n) :=
    read_add p _ 12 n
  rw [alpha x i,twelve]
  simp only [joinRead,show (⟨11+1,by decide⟩ : Fin 13) = 12 from rfl]
  rw [show 38=12+26 by decide,chunk,twelve]
  simp only [joinRead,show (⟨11+1,by decide⟩ : Fin 13) = 12 from rfl]
  rw [show 26=12+14 by decide,chunk,twelve]
  simp only [joinRead,show (⟨11+1,by decide⟩ : Fin 13) = 12 from rfl]
  rw [show 14=12+2 by decide,chunk,twelve]
  simp only [joinRead,show (⟨11+1,by decide⟩ : Fin 13) = 12 from rfl]
  change _ ∧ _
  have two' (b : Block) : read p (atPos b 12) 2 = _ := two b 0
  rw [two']
  simp only [show (⟨1+1,by decide⟩ : Fin 13) = 2 from rfl]
  have beta (b : Block) : read p (atPos b 2) 12 = _ := read_add p (atPos b 2) 10 2
  rw [beta,old_chunk _ _ _ 10 (by decide)]
  simp only [joinRead]
  simp only [show (⟨(2 : Fin 13).val+10,by decide⟩ : Fin 13) = 12 from rfl]
  rw [two',old_chunk _ _ _ 2 (by decide)]
  constructor <;> rfl

end ProtogaLattice.Exec.IVC.CheckpointInitialWalk
