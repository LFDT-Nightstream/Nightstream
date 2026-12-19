import Paths
import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer Verifier
namespace W24.NativeQueries

theorem checks_and_order {p : Path} (reached : p ∈ paths) (accepted : p.ok = true) :
    p.asks = [.e, .t] ∧ p.guards =
      [(.hasE,true),(.hasT,true),(.digestE,true),(.digestT,true)] := by
  simp [paths] at reached
  rcases reached with rfl | rfl | rfl | rfl | rfl <;> simp_all

private theorem tail_quiet {Fs Ans : Type} {D : Nat} (fs : Fs → Ans) (hash : Sponge.Str D → Bytes 32) (next : Replayer → Digest.Run Fs Ans (Sponge.Str D) (Bytes 32)
    (Except Stop Unit)) (hr : ∀ s, (next s).trace fs hash = [])
    (r : Except Stop Unit × Replayer) : (afterStep next r).trace fs hash = [] := by
  rcases r with ⟨h,s⟩
  cases h with
  | error => rfl
  | ok => exact hr _

theorem go_terminal_queries {L B C S D : Nat} (pub : Public) (proof : ByteArray)
    (messages : Array Message) (s : Replayer) (fs t : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) (known : List (Sponge.Base L B C))
    (level i : Nat) {e : Array Fq} {rows : List (Array Fq)}
    (haveBlocks : blocksIn pub s level = some (e,rows))
    (eFit : (eBytes pub.layout.terminal.shape e).size ≤ D)
    (tFit : (tBytes pub.layout.terminal.shape rows).size ≤ D) :
    (go pub proof messages [(.terminal level,i)] s t known).trace fs hash =
      [Sum.inr (strOf _ eFit), Sum.inr (strOf _ tFit)] := by
  rw [go]
  simp only [Op.terminalLevel, haveBlocks]
  simp only [askDigest, dite_eq_left eFit, dite_eq_left tFit, Digest.Run.trace]
  congr 2
  unfold stepWith
  apply tail_quiet
  intro a
  rw [go]
  rfl
private theorem canon_eq (S : Shape) {a b : Array Fq}
    (agree : Poly.toRq S.innerDegree a = Poly.toRq S.innerDegree b) :
    Poly.canon S.innerDegree a = Poly.canon S.innerDegree b := by
  rw [← Poly.canon_toRq a, ← Poly.canon_toRq b, agree]

theorem solution_query (S : Shape) {c inv part target x y : Array Fq}
    (inverse : Poly.toRq S.innerDegree inv * Poly.toRq S.innerDegree c = 1)
    (solved : Poly.toRq S.innerDegree part + Poly.toRq S.innerDegree c * Poly.toRq S.innerDegree x =
      Poly.toRq S.innerDegree target)
    (recovered : recover S c inv part target = some y) :
    eBytes S x = eBytes S y := by
  apply congrArg digestInput
  apply canon_eq
  rw [recover_eq S recovered]
  exact (solution_iff S inverse (Poly.toRq S.innerDegree x)).mp solved

private theorem appended_rows (S : Shape) {xs ys : List (Array Fq)}
    (rows : xs.Forall₂ (fun x y => Poly.toRq S.innerDegree x = Poly.toRq S.innerDegree y) ys)
    (init : Array Fq) :
    xs.foldl (fun acc a => acc ++ Poly.canon S.innerDegree a) init =
      ys.foldl (fun acc a => acc ++ Poly.canon S.innerDegree a) init := by
  induction rows generalizing init with
  | nil => rfl
  | cons eq _ ih => simp only [List.foldl_cons, canon_eq S eq]; exact ih _

theorem row_solution_queries (S : Shape) {c inv : Array Fq}
    (inverse : Poly.toRq S.innerDegree inv * Poly.toRq S.innerDegree c = 1)
    (part target native : Nat → Array Fq)
    (solved : ∀ i < S.innerRank,
      Poly.toRq S.innerDegree (part i) + Poly.toRq S.innerDegree c * Poly.toRq S.innerDegree (native i) =
        Poly.toRq S.innerDegree (target i))
    {rows : List (Array Fq)}
    (recovered : (List.range S.innerRank).mapM (fun i => recover S c inv (part i) (target i)) = some rows) :
    tBytes S ((List.range S.innerRank).map native) = tBytes S rows := by
  let value := fun i => Poly.mul S.innerDegree inv (Poly.sub S.innerDegree (target i) (part i))
  have found := mapM_some (fun i => recover S c inv (part i) (target i)) value (List.range S.innerRank)
    (fun i _ => recover_some S inverse)
  rw [found] at recovered
  obtain rfl := Option.some.inj recovered
  apply congrArg digestInput
  apply appended_rows
  apply List.forall₂_map_left_iff.mpr
  apply List.forall₂_map_right_iff.mpr
  apply List.forall₂_same.mpr
  intro i inside
  exact (solution_iff S inverse (Poly.toRq S.innerDegree (native i))).mp (solved i (List.mem_range.mp inside))

theorem native_terminal_queries {L B C S D : Nat} (pub : Public) (proof : ByteArray)
    (messages : Array Message) (s : Replayer) (fs t : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) (known : List (Sponge.Base L B C))
    (level i : Nat) {p : Path} (reached : p ∈ paths) (accepted : p.ok = true)
    {e nativeE : Array Fq} {rows nativeRows : List (Array Fq)}
    (haveBlocks : blocksIn pub s level = some (e,rows))
    (sameE : Poly.toRq pub.layout.terminal.shape.innerDegree nativeE =
      Poly.toRq pub.layout.terminal.shape.innerDegree e)
    (sameRows : nativeRows.Forall₂ (fun x y => Poly.toRq pub.layout.terminal.shape.innerDegree x =
      Poly.toRq pub.layout.terminal.shape.innerDegree y) rows)
    (eFit : (eBytes pub.layout.terminal.shape nativeE).size ≤ D)
    (tFit : (tBytes pub.layout.terminal.shape nativeRows).size ≤ D) :
    p.asks.map (fun
      | .e => Sum.inr (strOf _ eFit)
      | .t => Sum.inr (strOf _ tFit)) =
        (go pub proof messages [(.terminal level,i)] s t known).trace fs hash := by
  have eqE : eBytes pub.layout.terminal.shape nativeE = eBytes pub.layout.terminal.shape e :=
    congrArg digestInput (canon_eq _ sameE)
  have eqT : tBytes pub.layout.terminal.shape nativeRows = tBytes pub.layout.terminal.shape rows :=
    congrArg digestInput (appended_rows _ sameRows #[])
  have eFits : (eBytes pub.layout.terminal.shape e).size ≤ D := eqE ▸ eFit
  have tFits : (tBytes pub.layout.terminal.shape rows).size ≤ D := eqT ▸ tFit
  rw [(checks_and_order reached accepted).1,
    go_terminal_queries pub proof messages s fs t hash known level i haveBlocks eFits tFits]
  simp only [List.map_cons, List.map_nil]
  congr 2 <;> (first | exact congrArg _ (by congr 1) | congr 1)

#audit_axioms W24.NativeQueries.row_solution_queries
#audit_axioms W24.NativeQueries.solution_query
#audit_axioms W24.NativeQueries.native_terminal_queries
#audit_axioms W24.NativeQueries.checks_and_order
#audit_axioms W24.NativeQueries.go_terminal_queries
end W24.NativeQueries
