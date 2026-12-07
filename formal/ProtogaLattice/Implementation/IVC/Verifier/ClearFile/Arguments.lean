import ProtogaLattice.Implementation.Circuits.Assembly.Assembly
import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Submission
import ProtogaLattice.Proofs.History.Extraction.Stage.CanonicalStageWire

/-! # Encoding caller-supplied clear verifier arguments in the history experiment -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Arguments

open Circuit Kind14History
open CanonicalStageWire (transport nat octets)
local notation "Q" => Params.v1Modulus
local infixr:60 " ×ₑ " => StageProduct.product

def bytes : Encoding (List UInt8) := octets id some (by simp [eq_comm])

def field : Encoding (Fin Q) :=
  let c := ClearProofCodec.coefficient (q := Q) (by decide)
  octets c.encode c.decode c.canonical

def matrix : Encoding (List (ℕ × ℕ × Fin Q)) := CanonicalStageWire.list (nat ×ₑ nat ×ₑ field)

def cells : Encoding (CellBlock Q) :=
  transport (nat ×ₑ nat ×ₑ matrix ×ₑ matrix ×ₑ matrix ×ₑ matrix)
    (fun c => (c.k,c.used,c.mats 0,c.mats 1,c.mats 2,c.mats 3))
    (fun ⟨k,n,a,b,c,d⟩ => ⟨k,n,![a,b,c,d]⟩)
    (fun ⟨k,n,m⟩ => congrArg (CellBlock.mk k n) (funext fun i => by fin_cases i <;> rfl))

def span : Encoding Span :=
  transport nat (fun s => s.word) (fun n => if n = 0 then .lane else .field)
    (fun s => by cases s <;> rfl)

structure Arguments where
  block : CellBlock Q
  spans : List Span
  steps : UInt32
  start : List (Fin Q)
  finish : List (Fin Q)
  file : Option (List UInt8)

def count : Encoding UInt32 := transport nat UInt32.toNat UInt32.ofNat (by simp)

def encoding : Encoding Arguments :=
  transport (cells ×ₑ CanonicalStageWire.list span ×ₑ count ×ₑ
    CanonicalStageWire.list field ×ₑ CanonicalStageWire.list field ×ₑ CanonicalStageWire.optional bytes)
    (fun x => (x.block,x.spans,x.steps,x.start,x.finish,x.file))
    (fun ⟨b,spans,n,start,finish,file⟩ => ⟨b,spans,n,start,finish,file⟩) (fun _ => rfl)

private instance (a b : ℕ × ℕ × Fin Q) : Decidable (CellBlock.Before a b) := by
  unfold CellBlock.Before
  infer_instance

private instance (b : CellBlock Q) : Decidable (b.WellFormed 4) := by
  unfold CellBlock.WellFormed
  infer_instance

/-- The pinned v1 package starts at exponent 17. `Attached::new` in `crates/protogalattice/src/circuit/fprime/assembly.rs`
raises it to fit the application columns, up to `MAX_LOG_SIZE` in `src/circuit/ccs/mod.rs`. -/
def Arguments.exponent (v : Arguments) := max 17 (Nat.clog 2 (v1LaneFirstColumn + v.block.k))

def Arguments.check (v : Arguments) : Option Submission :=
  if v.exponent ≤ 30 ∧ v.block.WellFormed 4 then
    if room : 4+4 < 2^v.exponent then
      if fit : v1LaneFirstRow + v.block.used ≤ 2^(6+19) ∧ v1LaneFirstColumn + v.block.k ≤ 2^v.exponent ∧
          v.spans.length = v.block.k ∧ spanElements 64 41 v1LaneFirstColumn v.spans ≤ 2^19 then
        some ⟨⟨v.exponent,room,Block.ofCells v.block,v.spans,(v1LaneFits_iff_first room _ _).mpr
          (by simpa only [Block.ofCells,List.length_map,List.length_range] using fit)⟩,
          v.steps,v.start,v.finish,v.file⟩
      else none
    else none
  else none

theorem check_iff (v : Arguments) (s : Submission) :
    v.check = some s ↔ v.exponent ≤ 30 ∧ v.block.WellFormed 4 ∧
      s.app.logCols = v.exponent ∧ s.app.block = Block.ofCells v.block ∧ s.app.spans = v.spans ∧
      s.steps = v.steps ∧ s.start = v.start ∧ s.finish = v.finish ∧ s.file = v.file := by
  constructor
  · unfold Arguments.check
    split <;> rename_i cap
    · split
      · split
        · rintro h
          cases Option.some.inj h
          exact ⟨cap.1,cap.2,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩
        · simp
      · simp
    · simp
  · obtain ⟨⟨e,room,b,spans,fit⟩,n,z0,zn,f⟩ := s
    rintro ⟨cap,wf,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩
    have bounds := (v1LaneFits_iff_first room _ _).mp fit
    simp only [Block.ofCells,List.length_map,List.length_range] at bounds
    simp only [Arguments.check,cap,wf,and_self,ite_true,dite_eq_left room,dite_eq_left bounds]

def decode (bs : List Bool) : Option Submission := (encoding.decode bs).bind Arguments.check

theorem decode_iff (bs : List Bool) (s : Submission) :
    decode bs = some s ↔ ∃ v, encoding.encode v = bs ∧ v.check = some s := by
  simp only [decode,Option.bind_eq_some_iff,encoding.canonical]

def caller (fallback : Application) : Caller := fun _ bs =>
  (decode bs).getD ⟨fallback,0,[],[],none⟩

theorem invalid (fallback : Application) (bs : List Bool) (bad : decode bs = none) (z : Seed) :
    let s := caller fallback (List.ofFn z) bs
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = none := by
  simp only [caller,bad,Option.getD_none]
  rfl

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Arguments
