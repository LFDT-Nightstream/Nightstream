import ProtogaLattice.Implementation.IVC.Verifier.Key.FieldProgram
import Mathlib.Data.List.GetD

/-!
# Arithmetic circuits for the Poseidon2 layer used by the DR-011 public-parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyPoseidonRound

open CompilerModel KeyFieldProgram
open Expr

def pow (x : Expr) : ℕ → Expr
  | 0 => const 1
  | n+1 =>
    let y := pow (mul x x) ((n+1)/2)
    if (n+1)%2=0 then y else mul y x
termination_by n => n
decreasing_by omega

theorem eval_pow (r : Lanes) (x : Expr) (n : ℕ) :
    value r (pow x n) = Poseidon2.pow (value r x) n := by
  induction n using Nat.strong_induction_on generalizing x with
  | ind n ih =>
    cases n with
    | zero => rw [pow,Poseidon2.pow]; rfl
    | succ n =>
      rw [pow,Poseidon2.pow]
      have h := ih ((n+1)/2) (by omega) (mul x x)
      split <;> simp only [value,h]

def scale (k : ℕ) (e : Expr) : Expr := mul (.const (Fin.ofNat Params.v1Modulus k)) e

def m4 : List Expr → List Expr
  | [a,b,c,d] => [
      add (add (add (scale 2 a) (scale 3 b)) c) d,
      add (add (add a (scale 2 b)) (scale 3 c)) d,
      add (add (add a b) (scale 2 c)) (scale 3 d),
      add (add (add (scale 3 a) b) c) (scale 2 d)]
  | xs => xs

theorem eval_m4 (r : Lanes) (xs : List Expr) :
    (m4 xs).map (value r) = Poseidon2.m4 (xs.map (value r)) := by
  rcases xs with _ | ⟨a,_ | ⟨b,_ | ⟨c,_ | ⟨d,_ | ⟨e,es⟩⟩⟩⟩⟩ <;> rfl

def sum (xs : List Expr) := xs.foldl add (const 0)

theorem eval_sum (r : Lanes) (xs : List Expr) : value r (sum xs) = Poseidon2.sum (xs.map (value r)) :=
  (List.foldl_map_hom (a := const 0) (l := xs) (g := value r) (f' := (· + ·)) (fun _ _ => rfl)).symm

theorem eval_get (r : Lanes) (xs : List Expr) (i : ℕ) :
    value r (xs.getD i (const 0)) = (xs.map (value r)).getD i 0 :=
  (List.getD_map (n := i) (l := xs) (d := const 0) (value r)).symm

def blocks (xs : List Expr) :=
  (List.range (xs.length/4)).map fun b => m4 ((xs.drop (4*b)).take 4)

def sums (xs : List (List Expr)) := (List.range 4).map fun i => sum (xs.map (fun b => b.getD i (const 0)))

def external (xs : List Expr) := (blocks xs).flatMap fun b =>
  (List.range 4).map fun i => add (b.getD i (const 0)) ((sums (blocks xs)).getD i (const 0))

theorem eval_external (r : Lanes) (xs : List Expr) :
    (external xs).map (value r) = Poseidon2.external (xs.map (value r)) := by
  let bs := blocks xs
  let vs := bs.map (List.map (value r))
  have hb : vs = (List.range ((xs.map (value r)).length/4)).map
      (fun b => Poseidon2.m4 (((xs.map (value r)).drop (4*b)).take 4)) := by
    simp only [vs,bs,blocks,List.map_map,Function.comp_def,eval_m4,List.map_take,List.map_drop,List.length_map]
  have hs : (sums bs).map (value r) = (List.range 4).map fun i => Poseidon2.sum (vs.map (fun b => b.getD i 0)) := by
    simp only [vs,sums,List.map_map,Function.comp_def,eval_sum,eval_get]
  rw [Poseidon2.external,← hb,← hs]
  change ((bs.flatMap fun b => (List.range 4).map fun i =>
    add (b.getD i (const 0)) ((sums bs).getD i (const 0)))).map (value r) = _
  simp only [vs,List.map_flatMap,List.flatMap_map,List.map_map,Function.comp_def,value,eval_get]

def internal (diag : List ℕ) (xs : List Expr) := (List.range xs.length).map fun i =>
  add (sum xs) (scale (diag.getD i 0) (xs.getD i (const 0)))

theorem eval_internal (r : Lanes) (diag : List ℕ) (xs : List Expr) :
    (internal diag xs).map (value r) = Poseidon2.internal diag (xs.map (value r)) := by
  simp only [internal,Poseidon2.internal,List.map_map,Function.comp_def,value,scale,eval_sum,eval_get,List.length_map]

def round (p : Poseidon2.Params) (n : ℕ) (xs : List Expr) : List Expr :=
  let c := p.roundConstants.getD n []
  if n < p.fullRounds/2 ∨ p.fullRounds/2+p.partialRounds ≤ n then
    external ((List.range xs.length).map fun i => pow (add (xs.getD i (const 0)) (const (Fin.ofNat _ (c.getD i 0)))) p.alpha)
  else internal p.diagonal ((List.range xs.length).map fun i =>
    if i=0 then pow (add (xs.getD 0 (const 0)) (const (Fin.ofNat _ (c.getD 0 0)))) p.alpha else xs.getD i (const 0))

theorem eval_round (r : Lanes) (p : Poseidon2.Params) (n : ℕ) (xs : List Expr) :
    (round p n xs).map (value r) = Poseidon2.round p n (xs.map (value r)) := by
  simp only [round,Poseidon2.round]
  split
  · simp only [eval_external,List.map_map,Function.comp_def,eval_pow,value,eval_get,List.length_map]
  · rw [eval_internal]
    congr 1
    simp only [List.map_map,Function.comp_def,List.length_map]
    apply List.map_congr_left
    intro i _
    split <;> simp only [eval_pow,value,eval_get]

def vars := List.ofFn (fun i : Fin 16 => var i)

def register (xs : List Expr) (i : Fin 16) := xs.getD i.val (const 0)

def state (xs : List F) (i : Fin 16) := xs.getD i.val 0

theorem eval_vars (r : Lanes) : vars.map (value r) = List.ofFn r := by
  rw [vars,List.map_ofFn]; rfl

theorem full_round (n : ℕ) :
    let f := register (round Poseidon2.v1 n vars)
    Protocols.IVC.BytePipeline.Feasible (Protocols.IVC.controlSize (program f).machine) 1
      (fun p : Lanes × List UInt8 => encode p.1 ++ p.2)
      (fun p => encode (state (Poseidon2.round Poseidon2.v1 n (List.ofFn p.1))) ++ p.2) := by
  let f := register (round Poseidon2.v1 n vars)
  have eqn (r : Lanes) : (fun i => value r (f i)) = state (Poseidon2.round Poseidon2.v1 n (List.ofFn r)) := by
    funext i; rw [show value r (f i) = _ from eval_get _ _ _,eval_round,eval_vars]; rfl
  simpa only [eqn] using run f

end ProtogaLattice.Exec.IVC.LaneCost.KeyPoseidonRound
