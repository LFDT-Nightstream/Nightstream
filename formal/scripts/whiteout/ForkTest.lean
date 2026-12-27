import tests.Whiteout.ForkProcedure
import tests.Whiteout.ForkRegistered

open Whiteout Whiteout.Forking Whiteout.OracleLabel ProtogaLattice.RoK

private def trials (code : ℕ) (i : Fin 4) : Option ℕ :=
  let digit := code / 4^i.val % 4
  if digit = 3 then none else some digit

private def scanTest : IO Unit := do
  for a in List.range 3 do
    for code in List.range 256 do
      let xs := trials code
      let labels := (a :: (List.finRange 4).filterMap xs).eraseDups
      match scan (some a) xs with
      | none =>
        unless labels.length < 3 do throw <| IO.userError s!"missed pair for {a} {code}"
      | some (i,j) =>
        unless i < j && (a :: [i,j].filterMap xs).eraseDups.length == 3 do
          throw <| IO.userError s!"invalid pair for {a} {code}"
  unless (scan (some 0) (fun _ : Fin 0 => some 1)).isNone do
    throw <| IO.userError "empty schedule returned indices"
  unless (scan (some 0) ![some 1]).isNone do
    throw <| IO.userError "one rerun returned two indices"

-- akita-zk-common/src/sigma/challenge_lift.rs, work_gate_and_label_use_disjoint_bits.
private def challenge (low : UInt8) : Opening.Octets 24 :=
  List.Vector.ofFn fun i => if i.val = 0 then low else if i.val = 8 then 0xe4
    else if i.val = 23 then 0x3c else i.val.toUInt8

private def codecTest : IO Unit := do
  let x := fromBytes (ofOctets (challenge 0xfe))
  let y := fromBytes (ofOctets (challenge 0xff))
  unless !x.1 && y.1 && List.ofFn x.2.2 == List.ofFn y.2.2 do
    throw <| IO.userError "work bit changed label"
  let digits := List.ofFn (residue x.2.2)
  unless digits.take 4 == [0,1,2,3] && digits.drop 60 == [0,3,3,0] do
    throw <| IO.userError "residue order"

  -- akita-zk-common/src/sigma/challenge_lift.rs, lift_nibbles_and_coefficient_boundary.
  let l : Label := fun i => if i.val = 0 then 0xcd else 0
  let bytes : Opening.Octets 32 := List.Vector.ofFn fun i =>
    if i.val = 0 then 0xf0 else if i.val = 1 then 0x78 else 0x88
  unless List.ofFn (lifted l bytes) == [-31,31,0,-1] ++ List.replicate 60 0 do
    throw <| IO.userError "lift digit order"
  unless lifted (fun i => if i.val = 0 then 0xcc else 0) bytes 0 == -32 do
    throw <| IO.userError "signed coefficient boundary"

private def repeated : OracleComp Bool Bool (Bool × Bool × Bool) :=
  .query false fun a => .query a fun b => .query false fun c => .pure (a,b,c)

example : repeated.run (fun x => !x) = (true,false,true) := by rfl
example : repeated.run (Function.update (fun x => !x) false false) = (false,false,false) := by decide
example : repeated.run (Function.update (fun x => !x) true true) = (true,true,true) := by decide

example : (replayTwo repeated Prod.fst false true).run (fun x => !x) =
    ((true,false,true),false,(true,false,true),(true,true,true)) := by
  rw [run_replayTwo]
  decide

example : (replayTwo repeated (fun _ => false) false true).run (fun x => !x) =
    ((true,false,true),true,(false,false,false),(true,false,true)) := by
  rw [run_replayTwo]
  decide

def main : IO Unit := do
  scanTest
  codecTest
  IO.println "Passed 768 schedules, zero and one rerun, repeated adaptive lookup and Akita codec controls"
