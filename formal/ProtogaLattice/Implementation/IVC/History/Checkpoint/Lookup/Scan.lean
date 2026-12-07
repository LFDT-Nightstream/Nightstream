import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Match

/-! # Scanning prepared checkpoint addresses on one finite byte machine -/

namespace ProtogaLattice.Exec.IVC.CheckpointScan

open Turing Protocols.IVC BytePipeline ByteSubroutine BlockMap
open HistoryRouteMatch (record flag)

inductive Stack | io | query | saved deriving DecidableEq
instance : Fintype Stack := ⟨{.io,.query,.saved},by intro k; cases k <;> decide⟩
inductive Label | load | header | compare (good : Bool) | restore | skip | skipBytes | clear deriving DecidableEq, Fintype

abbrev State := UInt8 × Option UInt8
def jump (l : Label) : Code Stack Label State := .load (fun s => (s.1,none)) (.goto fun _ => l)
def take (k : Stack) := fun (next : Code Stack Label State) => TM2.Stmt.pop k (fun s b => (s.1,b)) next
def byte (s : State) := s.2.getD 0
def one (s : State) := s.2 == some 1
def program : Program Stack Label State where
  io := .io
  main := .load
  init := (255,none)
  code
    | .load => take .io <| .branch one (take .io <| .push .query byte (jump .load)) (jump .header)
    | .header => take .io <| .branch one (jump (.compare true)) (jump .clear)
    | .compare good => take .io <| .branch one
      (take .io <| .pop .query (fun s b => (flag (good && s.2 == b),b)) <| .branch (·.2.isSome)
        (.push .saved byte <| .load (fun s => (s.1,none)) (.goto fun s => .compare (s.1 == 1)))
        (jump (.compare false)))
      (.peek .query (fun s b => (s.1,b)) <| .branch (fun s => good && s.2.isNone)
        (take .io <| .load (fun s => (byte s,none)) (.goto fun _ => .skip))
        (take .io <| .load (fun _ => (255,none)) (.goto fun _ => .restore)))
    | .restore => take .saved <| .branch (·.2.isSome) (.push .query byte (jump .restore)) (jump .header)
    | .skip => take .io <| .branch one (jump .skipBytes) (jump .clear)
    | .skipBytes => take .io <| .branch one (take .io (jump .skipBytes)) (take .io (jump .skip))
    | .clear => take .saved <| .branch (·.2.isSome) (jump .clear)
      (take .query <| .branch (·.2.isSome) (jump .clear)
        (.push .io Prod.fst <| .push .io (fun s => flag (s.1 != 255)) <| .load (fun _ => (255,none)) .halt))

def table : List (List UInt8 × UInt8) → List UInt8
  | [] => [0]
  | (addr,i)::xs => 1 :: (record addr ++ i :: table xs)

def cfg (l : Label) (v : UInt8) (io q s : List UInt8) : program.tm.Cfg :=
  ⟨some l,(v,none),fun | .io => io | .query => q | .saved => s⟩

def scanTime : List (List UInt8 × UInt8) → ℕ
  | [] => 1
  | (xs,_)::rest => xs.length*2+3+scanTime rest

def result (q : List UInt8) : List (List UInt8 × UInt8) → UInt8
  | [] => 255
  | (xs,i)::rows => if q = xs then i else result q rows

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost
open HistoryRouteMatch (key)

def entries : ℕ → List Transcript → List (List UInt8 × UInt8)
  | _,[] => []
  | j,tr :: rest => (key tr,UInt8.ofNat j) :: entries (j+1) rest

variable (addrs : List Transcript)

abbrev Request := Transcript × HistoryRawPayload.Input

def scheduled := entries 0 addrs

def payload (p : Request) := (HistoryRawPath.rows p.2.1 p.2.2).flatten

noncomputable def input (p : Request) := record (key p.1).reverse ++ table (scheduled addrs) ++ payload p

def output (p : Request) := if p.1 ∈ addrs then (HistoryRawPath.rows p.2.1 p.2.2).getD (addrs.idxOf p.1) [] else []

noncomputable def middle (p : Request) :=
  let i := result (key p.1) (scheduled addrs)
  flag (i != 255) :: i :: payload p

scoped notation "scanControl" => controlSize program.tm + controlSize HistoryRouteMatch.dispatch.tm + 6

noncomputable def control := scanControl

def decodeRow (row : List UInt8) : Option (List UInt8) := if row.isEmpty then none else some row

end ProtogaLattice.Exec.IVC.CheckpointScan
