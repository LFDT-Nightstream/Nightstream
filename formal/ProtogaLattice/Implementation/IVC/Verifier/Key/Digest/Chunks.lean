import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Rate

/-!
# Chunking the DR-011 digest preimage into Poseidon2's 12-element rate
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestChunks

open KeyDigestRate CompilerModel

abbrev St := Duplex.State Params.v1Modulus

def fresh (b : Block) : St := ⟨b,0,12⟩

def atPos (b : Block) (r : Rate) (n : Fin 13) : St :=
  ⟨(fun i => if i.val<n.val then b.1 i + r i else b.1 i,b.2),n,12⟩

theorem add_one (b : Block) (r : Rate) (j : Fin 12) :
    Circuit.absorbV (atPos b r j.castSucc) (r j) = atPos b r j.succ := by
  have ne : j.castSucc ≠ Fin.last 12 := fun eq => by have := congrArg Fin.val eq; simp only [Fin.val_castSucc,Fin.val_last] at this; omega
  simp only [Circuit.absorbV,atPos,ite_eq_right ne,RoK.Duplex.addAt,Fin.val_castSucc,
    dite_eq_left j.isLt,lt_irrefl,ite_false,Fin.val_succ,RoK.DState.mk.injEq,Prod.mk.injEq,and_true]
  refine ⟨?_,rfl⟩
  funext i
  by_cases eq : i=j
  · subst i; simp
  · rw [Function.update_of_ne eq]
    congr 1
    exact propext (by have h : i.val≠j.val := fun e => eq (Fin.ext e); omega)

def takeRate (r : Rate) (n : ℕ) (hn : n≤12) := List.ofFn fun i : Fin n => r ⟨i.val,by omega⟩

theorem absorb_prefix (b : Block) (r : Rate) (n : ℕ) (hn : n≤12) :
    (takeRate r n hn).foldl Circuit.absorbV (fresh b) = atPos b r ⟨n,by omega⟩ := by
  induction n with
  | zero => simp [takeRate,fresh,atPos]
  | succ n ih =>
    have split : takeRate r (n+1) hn = takeRate r n (by omega) ++ [r ⟨n,by omega⟩] := by
      unfold takeRate; rw [List.ofFn_succ',List.concat_eq_append]; rfl
    rw [split,List.foldl_append,List.foldl_cons,List.foldl_nil,ih (by omega)]
    exact add_one b r ⟨n,by omega⟩

def padded (xs : List F) : Rate := fun j => xs.getD j.val 0

theorem take_padded (xs : List F) (len : xs.length≤12) : takeRate (padded xs) xs.length len = xs := by
  apply List.ext_getElem
  · exact List.length_ofFn
  · intro i _ hi; simp only [takeRate,List.getElem_ofFn,padded,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]

theorem absorb_short (b : Block) (xs : List F) (len : xs.length ≤ 12) :
    xs.foldl Circuit.absorbV (fresh b) = ⟨sumBlock (padded xs,b),⟨xs.length,by change xs.length<13; omega⟩,12⟩ := by
  have run := absorb_prefix b (padded xs) xs.length len
  rw [take_padded] at run
  apply run.trans
  unfold atPos sumBlock
  congr 2
  funext i
  by_cases h : i.val < xs.length
  · simp [h]
  · simp [padded,List.getD_eq_getElem?_getD,h]

def absorbBlock (b : Block) (r : Rate) := Duplex.v1.permute (sumBlock (r,b))

def blocks (xs : List F) : List Rate :=
  if xs.length ≤ 12 then [padded xs] else padded (xs.take 12) :: blocks (xs.drop 12)
termination_by xs.length
decreasing_by simp; omega

def finish (b : Block) (xs : List F) := Duplex.v1.permute (xs.foldl Circuit.absorbV (fresh b)).block

theorem full_restart (b : Block) (y : F) (ys : List F) :
    (y::ys).foldl Circuit.absorbV (⟨b,12,12⟩ : St) =
      (y::ys).foldl Circuit.absorbV (fresh (Duplex.v1.permute b)) := rfl

theorem finish_blocks (b : Block) (xs : List F) : finish b xs = (blocks xs).foldl absorbBlock b := by
  rw [blocks]
  split
  next h => rw [finish,absorb_short b xs h]; rfl
  next h =>
    let pre := xs.take 12
    let tail := xs.drop 12
    have len : pre.length = 12 := by simp [pre]; omega
    have rest : tail ≠ [] := by intro e; have := congrArg List.length e; simp [tail] at this; omega
    have part : pre ++ tail = xs := List.take_append_drop ..
    have step := absorb_short b pre len.le
    have e : finish b xs = finish (absorbBlock b (padded pre)) tail := by
      unfold finish
      conv_lhs => rw [← part,List.foldl_append,step]
      obtain ⟨y,ys,eqn⟩ := List.exists_cons_of_ne_nil rest
      rw [eqn]; apply congrArg (fun s : St => Duplex.v1.permute s.block)
      have sat : (⟨pre.length,by omega⟩ : Fin 13) = 12 := Fin.ext len
      rw [sat]; exact full_restart _ _ _
    rw [List.foldl_cons,e,finish_blocks]
termination_by xs.length
decreasing_by simp; omega

def initial (s : KeyInput) : Block := (0,Duplex.rootOf (KeyDigestInput.tag s))

theorem pp (s : KeyInput) : s.lane.pp = Duplex.bytesOfElems (List.ofFn fun i : Fin 4 =>
    ((blocks ((KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus))).foldl absorbBlock (initial s)).1
      ⟨i.val,by change i.val<12; omega⟩) := by
  rw [← finish_blocks,KeyDigestOutput.digest]
  rfl

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestChunks
