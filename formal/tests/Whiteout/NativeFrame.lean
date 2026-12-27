import tests.Whiteout.NativePath

/-! # The 454 masked field elements in their recorded prefix windows -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev Windows := List (ℕ × ℕ)

def widths (k : ℕ) : List ℕ :=
  List.replicate k 4 ++ [1] ++ List.replicate k 3 ++ [1]

def groupWidths := widths 23 ++ widths 21 ++ widths 20

def windowEnd (w : ℕ × ℕ) := w.1 + 16*w.2

def ordered (size : ℕ) (ws : Windows) :=
  ws.map Prod.snd == groupWidths &&
  ws.all (fun w => decide (windowEnd w ≤ size)) &&
  (ws.zip (ws.drop 1)).all (fun p => decide (windowEnd p.1 ≤ p.2.1))

def readMessage (raw : Bytes) (w : ℕ × ℕ) : Option (List E) :=
  ((element.vector w.2).decode ((raw.drop w.1).take (16*w.2))).map List.ofFn

def readMessages (ws : Windows) (raw : Bytes) : Option (List (List E)) :=
  if ordered raw.length ws then ws.mapM (readMessage raw) else none

theorem message_canonical {raw : Bytes} {w : ℕ × ℕ} {msg : List E}
    (ok : readMessage raw w = some msg) :
    ∃ v : Fin w.2 → E, msg = List.ofFn v ∧
      (element.vector w.2).encode v = (raw.drop w.1).take (16*w.2) := by
  obtain ⟨v,h,eq⟩ := Option.map_eq_some_iff.mp ok
  exact ⟨v,eq.symm,((element.vector w.2).canonical _ _).mp h⟩

def Layer.messages (l : Layer) (a : Stage) : List (List E) :=
  l.rangeHints.map (fun m => List.ofFn m.wire) ++ [[a.rangeMasked]] ++
  l.fold.hints.map (fun m => List.ofFn m.wire) ++ [[a.evalMasked]]

variable {n : ℕ} {pre : Prefix} {s : Vec n} {c : Packet.Claim}

def Path.messages (p : Path pre s c) :=
  p.root.messages (pre.level 0) ++ p.one.messages (pre.level 1) ++ p.two.messages (pre.level 2)

def Path.Framed (p : Path pre s c) (ws : Windows) :=
  readMessages ws c.body.payload.maskedPrefix.2.val = some p.messages

theorem Path.unique_messages {u : Vec n} {b : Prefix} {ws : Windows}
    {p : Path pre s c} {q : Path b u c} (h : p.Framed ws) (g : q.Framed ws) :
    p.messages = q.messages :=
  Option.some.inj (h.symm.trans g)

def Layer.RangeVerified (l : Layer) (a : Stage) (i : Fin 3) (v : Vec n) :=
  runRange v l.rangeHints 0 = a.leaf (value v (a.image i))

theorem Path.range_verified (p : Path pre s c) (ok : Decoded c.rows pre s) :
    p.root.RangeVerified (pre.level 0) 0 s ∧ p.one.RangeVerified (pre.level 1) 1 s ∧
    p.two.RangeVerified (pre.level 2) 2 s :=
  ⟨range_check p.first.firstLowering (ok.stages 0),
    range_check p.second.firstLowering (ok.stages 1),
    range_check p.third.firstLowering (ok.stages 2)⟩

end
end Whiteout.Native
