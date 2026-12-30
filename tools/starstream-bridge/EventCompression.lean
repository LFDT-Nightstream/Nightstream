import Batteries.Tactic.OpenPrivate
import ProtogaLattice.Implementation.Circuits.Gadgets.Poseidon2
import EventParams

open ProtogaLattice ProtogaLattice.Exec Circuit Poseidon2

namespace JointBridge.EventPermutation

open private eventParams from EventParams

private abbrev Form := Lin Params.v1Modulus
private abbrev Gate := Row Params.v1Modulus
private abbrev Values := Env Params.v1Modulus

private def eval (z : Values) (xs : List Form) := xs.map (·.eval z)

private def power (x : Form) (n : Nat) : List Gate :=
  let v := fun i => Lin.var (q := Params.v1Modulus) (n + i)
  [Row.product x x (v 0), Row.product (v 0) (v 0) (v 1),
    Row.product (v 1) (v 0) (v 2), Row.product (v 2) x (v 3)]

private theorem power_sound {z : Values} {x : Form} {n : Nat} (sat : RowsHold z (power x n)) :
    z (n + 3) = x.eval z ^ 7 := by
  simp only [power, rowsHold_cons, Row.product_holds, Lin.eval_var] at sat
  rw [← sat.2.2.2.1, ← sat.2.2.1, ← sat.2.1, ← sat.1]
  simp only [pow_succ, pow_zero, one_mul, mul_assoc]

private def powers (xs : List Form) (n : Nat) : List Gate :=
  xs.zipIdx.flatMap fun (x, i) => power x (n + 4 * i)

private def outputs (xs : List Form) (n : Nat) : List Form :=
  xs.zipIdx.map fun (_, i) => Lin.var (n + 4 * i + 3)

private theorem powers_sound {z : Values} {xs : List Form} {n : Nat}
    (sat : RowsHold z (powers xs n)) :
    eval z (outputs xs n) = (eval z xs).map (fun y => Poseidon2.pow y eventParams.alpha) := by
  have aligned : eval z (outputs xs n) = xs.zipIdx.map (fun p => p.1.eval z ^ 7) := by
    simp only [eval, outputs, List.map_map]
    apply List.map_congr_left
    intro p hp
    rw [Function.comp_apply, Lin.eval_var]
    exact power_sound (fun r hr => sat r (List.mem_flatMap.mpr ⟨p, hp, hr⟩))
  rw [aligned, ← Function.comp_def (fun x : Form => x.eval z ^ 7) Prod.fst,
    ← List.map_map, List.zipIdx_map_fst]
  simp only [eval, List.map_map, Function.comp_def, Poseidon2.pow_eq]
  rfl

private structure Stage where
  next : Nat
  forms : List Form
  rows : List Gate

private def save (first : Bool) (xs : List Form) (n : Nat) : Stage :=
  let store := fun (x : Form) (i : Nat) =>
    let delta := Lin.var (n + i) - x
    if first then Row.equal (Lin.var (n + i)) x else Row.product (Lin.ofConst 1) delta 0
  ⟨n + xs.length, xs.zipIdx.map (fun p => Lin.var (n + p.2)),
    xs.zipIdx.map (fun p => store p.1 p.2)⟩

private theorem save_sound {z : Values} {xs : List Form} {n : Nat} {first : Bool}
    (sat : RowsHold z (save first xs n).rows) :
    eval z (save first xs n).forms = eval z xs := by
  have eq : eval z (save first xs n).forms = xs.zipIdx.map (fun p => p.1.eval z) := by
    simp only [save, eval, List.map_map]
    apply List.map_congr_left
    intro p hp
    have row := sat _ (List.mem_map_of_mem hp)
    cases first <;>
      simp only [Bool.false_eq_true, ↓reduceIte, Row.equal_holds, Row.product_holds,
        Lin.eval_ofConst, Lin.eval_sub, Lin.eval_zero, one_mul, sub_eq_zero] at row
    all_goals exact row
  rw [eq, ← Function.comp_def (fun x : Form => x.eval z) Prod.fst,
    ← List.map_map, List.zipIdx_map_fst]
  rfl

private def inputs (r : Nat) (xs : List Form) :=
  sboxIn (fun f c => f + Lin.ofConst c) eventParams r xs

private def mix (r : Nat) (xs : List Form) (n : Nat) :=
  layer Lin.smul eventParams r xs (outputs (inputs r xs) n)

private theorem mix_sound {z : Values} {r n : Nat} {xs : List Form}
    (sat : RowsHold z (powers (inputs r xs) n)) :
    eval z (mix r xs n) = Poseidon2.round eventParams r (eval z xs) := by
  rw [← traceRound_fst (P := eventParams) r (eval z xs, [])]
  unfold eval mix
  rw [layer_map (e := fun f : Form => f.eval z) (sm' := (· * ·))
    (Lin.eval_zero z) (Lin.eval_add z) (Lin.eval_smul z)]
  have eq := powers_sound sat
  unfold eval inputs at eq
  unfold inputs
  rw [Circuit.sboxIn_eval] at eq
  rw [eq]
  rfl

private def stage (r : Nat) (xs : List Form) (n : Nat) : Stage :=
  let g := inputs r xs
  let next := n + 4 * g.length
  let ys := mix r xs n
  let s := if isFull eventParams r ∨ r % 2 = 1 then save false ys next else ⟨next, ys, []⟩
  { s with rows := powers g n ++ s.rows }

private theorem stage_sound {z : Values} {r n : Nat} {xs : List Form}
    (sat : RowsHold z (stage r xs n).rows) :
    eval z (stage r xs n).forms = Poseidon2.round eventParams r (eval z xs) := by
  simp only [stage, rowsHold_append] at sat ⊢
  rw [← mix_sound sat.1]
  split
  · rename_i stored
    rw [ite_eq_left stored] at sat
    exact save_sound sat.2
  · rfl

private def rounds : List Nat → List Form → Nat → Stage
  | [], xs, n => ⟨n, xs, []⟩
  | r :: rs, xs, n =>
    let s := stage r xs n
    let rest := rounds rs s.forms s.next
    { rest with rows := s.rows ++ rest.rows }

private theorem rounds_sound {z : Values} {rs : List Nat} {xs : List Form} {n : Nat}
    (sat : RowsHold z (rounds rs xs n).rows) :
    eval z (rounds rs xs n).forms = rs.foldl (fun s r => Poseidon2.round eventParams r s) (eval z xs) := by
  induction rs generalizing xs n with
  | nil => rfl
  | cons r rs ih =>
    simp only [rounds, rowsHold_append, List.foldl_cons] at sat ⊢
    rw [ih sat.2, stage_sound sat.1]

private def permutation (rs : List Nat) (xs : List Form) (n : Nat) : Stage :=
  let init := save true (externalG Lin.smul xs) n
  let rest := rounds rs init.forms init.next
  { rest with rows := init.rows ++ rest.rows }

private theorem permutation_sound {rs : List Nat} {z : Values} {xs : List Form} {n : Nat}
    (sat : RowsHold z (permutation rs xs n).rows) :
    eval z (permutation rs xs n).forms =
      rs.foldl (fun state r => Poseidon2.round eventParams r state) (external (eval z xs)) := by
  simp only [permutation, rowsHold_append] at sat ⊢
  rw [rounds_sound sat.2, save_sound sat.1]
  unfold eval
  rw [externalG_map (e := fun f : Form => f.eval z) (sm' := (· * ·))
    (Lin.eval_zero z) (Lin.eval_add z) (Lin.eval_smul z), externalG_mul]

#print axioms permutation_sound

end JointBridge.EventPermutation

namespace JointBridge

private abbrev Digest := Fin 4 → Fin Params.v1Modulus
private abbrev Block := Fin 8 → Fin Params.v1Modulus
open private eventParams from EventParams

private def eventCompress (prev : Digest) (message : Block) : Digest :=
  let out := Poseidon2.permute eventParams (List.ofFn prev ++ List.ofFn message)
  fun i => out.getD i.val 0 + prev i

private abbrev Line := Lin Params.v1Modulus
private abbrev Equation := Row Params.v1Modulus
private abbrev Values := Env Params.v1Modulus
private def schedule := List.range (eventParams.fullRounds + eventParams.partialRounds)

private def withFeedForward (rs : List Nat) (xs : List Line) (n : Nat)
    (target : Fin 4 → Nat) : List Equation :=
  let p := EventPermutation.permutation rs xs n
  p.rows ++ List.ofFn fun i =>
    Row.equal (Lin.var (target i)) (p.forms.getD i.val 0 + xs.getD i.val 0)

private def compressionRows := withFeedForward schedule

private theorem feedForward {rs : List Nat} {xs : List Line} {n : Nat}
    {target : Fin 4 → Nat} {z : Values}
    (sat : RowsHold z (withFeedForward rs xs n target)) (i : Fin 4) :
    z (target i) =
      (rs.foldl (fun state r => Poseidon2.round eventParams r state)
        (Poseidon2.external (EventPermutation.eval z xs))).getD i.val 0 + (EventPermutation.eval z xs).getD i.val 0 := by
  unfold withFeedForward at sat
  obtain ⟨run, last⟩ := (rowsHold_append ..).mp sat
  have h := last _ (List.mem_ofFn.mpr ⟨i, rfl⟩)
  rw [Row.equal_holds, Lin.eval_var, Lin.eval_add] at h
  rw [← EventPermutation.permutation_sound run]
  unfold EventPermutation.eval
  rw [Poseidon2.getD_map_zero (e := fun x : Line => x.eval z) (Lin.eval_zero z),
    Poseidon2.getD_map_zero (e := fun x : Line => x.eval z) (Lin.eval_zero z)]
  exact h

private theorem compression_sound {xs : List Line} {n : Nat} {target : Fin 4 → Nat}
    {z : Values} {prev : Digest} {message : Block}
    (input : EventPermutation.eval z xs = List.ofFn prev ++ List.ofFn message)
    (sat : RowsHold z (compressionRows xs n target)) (i : Fin 4) :
    z (target i) = eventCompress prev message i := by
  have h := feedForward (rs := schedule) (xs := xs) (n := n) (target := target) sat i
  rw [input, List.getD_eq_getElem _ _ (by simp; omega : i.val < (List.ofFn prev ++ List.ofFn message).length),
    List.getElem_append_left (by simp), List.getElem_ofFn] at h
  exact h

#print axioms compression_sound

end JointBridge
