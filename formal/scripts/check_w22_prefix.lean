import W22DirectReplay

open ProtogaLattice ProtogaLattice.Exec IVC.Lane CompressedTranscript
open ProtogaLattice.Akita.Automatic.Authorized.DirectReplay
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2

private def freshAgrees (f : File) (x : Draws) (g : Fin 2) (b : DirectFile.Batch) : Bool := Id.run do
  let (coeff, last) := batch f x g
  let mut claim : E := 0
  for i in List.finRange (width g) do
    let row := DirectFile.restore (tail f g i) (x.alpha g i) claim
    unless List.ofFn (coeff i) == row do return false
    claim := DirectFile.evaluate row (x.fresh g i)
  return claim == last && last == b.value

private def scalarAgrees (f : File) (x : Draws) (h : f.main.1.val = 22)
    (r : DirectFile.Replay) : Bool := Id.run do
  let (coeff, last) := scalarBatch f x h
  let mut claim := DirectFile.evaluate
    (List.ofFn fun c => DirectFile.evaluate (List.ofFn (f.named c)) x.omega) x.mu
  for i in List.finRange 22 do
    let m := f.main.2 (Fin.cast h.symm i)
    let row := [m 0, claim - (m 0 + m 0) - m 1, m 1]
    unless List.ofFn (coeff i) == row do return false
    claim := DirectFile.evaluate row (x.main i)
  return claim == last && last == r.mainValue

private def agrees (f : File) (r : DirectFile.Replay) : Bool := Id.run do
  let [u,v] := r.fresh | return false
  unless u.alpha.length == 21 && u.rho.length == 21 &&
    v.alpha.length == 20 && v.rho.length == 20 && r.rho.length == 22 do return false
  let x := ofAnswers fun j k =>
    match j.val with
    | 0 => u.alpha.getD k 0
    | 1 => u.gamma
    | 2 => u.beta
    | 24 => v.alpha.getD k 0
    | 25 => v.gamma
    | 26 => v.beta
    | 47 => r.omega
    | 48 => r.mu
    | n => if n < 24 then u.rho.getD (n - 3) 0
      else if n < 47 then v.rho.getD (n - 27) 0 else r.rho.getD (n - 49) 0
  if h : f.main.1.val = 22 then
    return freshAgrees f x 0 u && freshAgrees f x 1 v && scalarAgrees f x h r
  else return false

def main : IO Unit := do
  let fixture ← IO.FS.readBinFile "../vectors/starstream/create.bin"
  let golden ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile "../vectors/starstream/golden.json"))
  let keyBytes ← IO.ofExcept (golden.getObjValAs? (List Nat) "key")
  let runs ← IO.ofExcept (golden.getObjValAs? (Array (List Nat)) "runs")
  let session ← IO.ofExcept (golden.getObjValAs? (List Nat) "session")
  unless (keyBytes ++ session).all (· < 256) && runs.size == 3 &&
      runs.all (fun run => run.all (· < Params.v1Modulus)) do
    throw <| IO.userError "invalid golden bytes or run words"
  let some key := Key.read (keyBytes.map UInt8.ofNat) | throw <| IO.userError "invalid golden key"
  let kind17 := fixture.extract 5388 (5388 + 75437)
  let some f := DirectFile.read (k := 3) DirectFile.live DirectFile.valid22 (fun _ => ⟨1,0,0⟩)
      kind17.data.toList | throw <| IO.userError "invalid kind-17 fixture"
  let some r := DirectFile.replayWords key (fun i => runs[i.val]!.map (Fin.ofNat Params.v1Modulus)) f
    | throw <| IO.userError "replay failed"
  unless r.session == session.map UInt8.ofNat && agrees f r do throw <| IO.userError "W22 prefix mismatch"
  IO.println "W22 matched 41 fresh rows, 22 scalar rows, three final claims and the golden session"
