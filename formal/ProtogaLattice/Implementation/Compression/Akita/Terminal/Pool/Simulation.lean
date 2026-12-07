import ProtogaLattice.Implementation.Compression.Akita.Terminal.Transcript.WorldMap

/-!
# Simulating both directions of a retargeted terminal permutation
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolSimulation

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaTerminalPoolPatch AkitaTerminalWorldMap RoK RoK.PermutationWalk Equiv

variable {S α : Type*}

def collect (next : List S → OracleComp (PermQuery S) S α) (past : List S) (x : S) : ℕ → OracleComp (PermQuery S) S α
  | 0 => next past.reverse
  | n+1 => .query (.inl x) fun y => collect next (y::past) y n

theorem collect_count (next : List S → OracleComp (PermQuery S) S α) (past : List S) (x : S) (n : ℕ) (p : Perm S) :
    (collect next past x n).runCount (PermQuery.answer p) =
      ((next (past.reverse ++ walk p x n)).runCount (PermQuery.answer p)).map id (·+n) := by
  induction n generalizing past x with
  | zero => simp [collect,walk]; rfl
  | succ n ih =>
    simp only [collect,OracleComp.runCount,PermQuery.answer,ih,walk,List.reverse_cons,List.append_assoc,List.cons_append,
      List.nil_append,Prod.map_map,Function.comp_def,Nat.add_assoc]
    rfl

def pack (states : Vector State 38) : Tape := Vector.ofFn fun i =>
  (states.get ⟨i.val/136,by have := i.isLt; omega⟩).1 ⟨i.val%136,Nat.mod_lt _ (by decide)⟩

def changeRates (a b : Tuple) (states : Vector State 38) : Option (Perm State) := do
  let v := pack states
  if read : Target a (message v) then
    let shifted := bytesBetween a b ⟨message v,read⟩
    return patch (fun i => (states.get i).2) (work v) (unused v) (message v) shifted.val
  else none

def edit {h : History} {x : State} {a : Tuple} (b : Tuple) (q : Fiber h x a) : Perm State :=
  let v := tape q.val x
  let shifted := bytesBetween a b ⟨message v,q.property.2.2.2⟩
  patch (profile q.val x) (work v) (unused v) (message v) shifted.val

theorem as_conjugate (h : History) (x : State) (a b : Tuple) (q : Fiber h x a) :
    (retarget h x a b q).val = (edit b q).permCongr q.val := rfl

theorem from_walk (h : History) (x : State) (a b : Tuple) (q : Fiber h x a) :
    changeRates a b (outputs q.val x) = some (edit b q) := by
  have eqn : pack (outputs q.val x) = tape q.val x := rfl
  simp only [changeRates,eqn,dite_eq_left q.property.2.2.2,pure]
  rfl

def relayOption (rest : OracleComp (PermQuery State) State α) : Option (Perm State) → OracleComp (PermQuery State) State (Option α)
  | some e => (RateSwap.relay e rest).bind (fun a => .pure (some a))
  | none => .pure none

def continueWith (change : Vector State 38 → Option (Perm State)) (rest : OracleComp (PermQuery State) State α) (states : List State) :
    OracleComp (PermQuery State) State (Option α) :=
  if len : states.length=38 then
    relayOption rest (change ⟨states.toArray,by simpa using len⟩)
  else .pure none

def simulate (x : State) (a b : Tuple) (rest : OracleComp (PermQuery State) State α) :=
  collect (continueWith (changeRates a b) rest) [] x 38

theorem map_count {T V : Type*} (rest : OracleComp T V α) (oracle : T → V) :
    (rest.bind fun a => .pure (some a)).runCount oracle = (rest.runCount oracle).map some id := by
  induction rest with
  | pure => rfl
  | query t k ih =>
    change (((k (oracle t)).bind fun a => .pure (some a)).runCount oracle).map id (·+1) = _
    rw [ih]
    rfl

theorem collect_relay (p e : Perm State) (x : State) (change : Vector State 38 → Option (Perm State))
    (mapped : change (outputs p x) = some e) (rest : OracleComp (PermQuery State) State α) :
    (collect (continueWith change rest) [] x 38).runCount (PermQuery.answer p) =
      (rest.runCount (PermQuery.answer (e.permCongr p))).map some (·+38) := by
  rw [collect_count]
  simp only [List.reverse_nil,List.nil_append]
  have next : continueWith change rest (walk p x 38) = (RateSwap.relay e rest).bind (fun a => .pure (some a)) := by
    rw [continueWith,dite_eq_left (walk_length p x 38)]
    exact congrArg (relayOption rest) mapped
  rw [next,map_count,RateSwap.relay_cost]
  rfl

set_option maxRecDepth 8192 in
theorem query_cost (h : History) (x : State) (a b : Tuple) (q : Fiber h x a)
    (rest : OracleComp (PermQuery State) State α) :
    (simulate x a b rest).runCount (PermQuery.answer q.val) =
      (rest.runCount (PermQuery.answer (retarget h x a b q).val)).map some (·+38) :=
  collect_relay q.val (edit b q) x _ (from_walk h x a b q) rest

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolSimulation
