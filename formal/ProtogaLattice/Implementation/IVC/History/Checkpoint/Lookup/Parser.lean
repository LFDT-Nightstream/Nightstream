import ProtogaLattice.Implementation.Machines.Bytecode.ByteTransducer
import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.Observed

/-! # Serving a checkpoint lookup directly from encoded transcript operations -/

namespace ProtogaLattice.Exec.IVC.CheckpointParser

open Protocols.IVC.ByteTransducer
open HistoryRouteMatch (record key)
inductive Mode | query | row (index : UInt8) (start : Bool) deriving DecidableEq, Fintype
inductive Phase
  | op (m : Mode)
  | field (m : Mode) (closing payload literal : Bool)
  deriving DecidableEq, Fintype

def after (m : Mode) (closing : Bool) : Mode × List UInt8 :=
  match m with
  | .query => (.query,[])
  | .row i _ => if closing then (.row (i+1) true,[0,i]) else (.row i false,[])

def before : Mode → List UInt8
  | .row _ true => [1]
  | _ => []

def act : Action Phase
  | .op m,b =>
    if b = 0 then
      match m with
      | .query => (some (.op (.row 0 true)),[0])
      | .row _ _ => (none,[0])
    else (some (.field m (b == 2) false false), before m ++ [1,b])
  | .field m close p true,b => (some (.field m close p false),[1,b])
  | .field m close p false,b =>
    if b = 1 then (some (.field m close p true),[1,b])
    else if p then (some (.op (after m close).1),[1,b] ++ (after m close).2)
    else (some (.field m close true false),[1,b])

open Protocols.IVC

def source (observed q : Transcript) := key q ++ 0 :: (key observed ++ [0])
def encoded (observed q : Transcript) := record (key q) ++ CheckpointScan.table (CheckpointObserved.records observed)

def input (observed : Transcript) (p : CheckpointScan.Request) := source observed p.1 ++ CheckpointScan.payload p
def parseTime (observed q : Transcript) := 2*(source observed q).length+(encoded observed q).length+1
def packed (observed : Transcript) (p : CheckpointScan.Request) :=
  encoded observed p.1 ++ CheckpointScan.payload p

noncomputable def parseControl := controlSize (program act (.op .query)).tm

def finishTime (segments : CheckpointExpand.Rows) (p : CheckpointScan.Request) :=
  CheckpointExpand.cost (key p.1) segments +
    (2*(key p.1).length+(CheckpointScan.table (CheckpointExpand.expand [] segments)).length+7)+2

end ProtogaLattice.Exec.IVC.CheckpointParser
