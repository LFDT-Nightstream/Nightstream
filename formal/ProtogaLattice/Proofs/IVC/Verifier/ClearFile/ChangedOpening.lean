import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.PositiveFile

/-! # A second one-step encoding with a different final opening -/

namespace ProtogaLattice.Exec.IVC.Kind14Verifier

open Circuit AdaptiveFoldGame LaneCost Kind14Arguments
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 4096

def changeOpening (key : KeyInput) (p : Kind14File.Proof key.lane) : Kind14File.Proof key.lane :=
  { p with decider := fun i => if i.val = 0 then p.decider i + 1 else p.decider i }

def changeFile (key : KeyInput) (file : Option (List UInt8)) : Option (List UInt8) := do
  let bytes ← file
  let p ← Kind14File.read key.lane (by decide) (liveWidth key) bytes
  return Kind14File.encode key.lane (by decide) (liveWidth key) (changeOpening key p)

theorem changeFile_spec (key : KeyInput) (live : 0 < (liveWidth key).val)
    (file : List UInt8) (p : Kind14File.Proof key.lane)
    (read : Kind14File.read key.lane (by decide) (liveWidth key) file = some p) :
    ∃ other, changeFile key (some file) = some other ∧ other ≠ file ∧ other.length = file.length ∧
      Kind14File.read key.lane (by decide) (liveWidth key) other = some (changeOpening key p) := by
  obtain ⟨encoded,supported⟩ := (Kind14File.canonical ..).mp read
  have changed : Kind14File.Supported key.lane (liveWidth key) (changeOpening key p) := by
    intro i h
    simp only [changeOpening,ite_eq_right (show i.val ≠ 0 by omega),supported i h]
  let other := Kind14File.encode key.lane (by decide) (liveWidth key) (changeOpening key p)
  have decoded : Kind14File.read key.lane (by decide) (liveWidth key) other =
      some (changeOpening key p) := (Kind14File.canonical ..).mpr ⟨rfl,changed⟩
  refine ⟨other,by simp only [changeFile,Option.bind_eq_bind,Option.bind_some,read]; rfl,?_,?_,decoded⟩
  · intro same
    rw [same,read] at decoded
    have h := congrArg (fun a : Kind14File.Proof key.lane => a.decider 0) (Option.some.inj decoded)
    change p.decider 0 = p.decider 0 + 1 at h
    have one : (0 : RqC Params.v1Modulus 64) = 1 := add_left_cancel ((add_zero _).trans h)
    have c := congrArg (fun a : RqC Params.v1Modulus 64 => RqC.zcoeff a 0) one
    simp [RqC.zcoeff_zero,RqC.zcoeff_one] at c
  · rw [← encoded]
    simp only [other,Kind14File.encode,List.length_append,LaneAccCodec.Fixed.size]

variable (seed : Fin 32 → UInt8)

def changedArguments : Arguments :=
  { emptyArguments seed (fun _ => 0) with
    file := changeFile ((positiveSubmission seed).key seed) (positiveSubmission seed).file }

def changedBytes : List Bool := encoding.encode (changedArguments seed)

theorem changed_decode :
    decode (changedBytes seed) =
      some { positiveSubmission seed with file := (changedArguments seed).file } := by
  refine (decode_iff ..).mpr ⟨changedArguments seed, rfl, (check_iff ..).mpr ?_⟩
  refine ⟨?_, ?_, ?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  · change max 17 (Nat.clog 2 97635) ≤ 30
    decide
  · intro l
    simp [changedArguments, emptyArguments, emptyCells]
  · change 17 = max 17 (Nat.clog 2 97635)
    decide

theorem changed_files :
    ∃ file other, (positiveSubmission seed).file = some file ∧ (changedArguments seed).file = some other ∧
      other ≠ file ∧ other.length = file.length := by
  let s := positiveSubmission seed
  obtain ⟨file,present⟩ := Option.isSome_iff_exists.mp (show s.file.isSome = true from rfl)
  obtain ⟨_,_,p,_,_,wire,_⟩ := (acceptsV1 ..).mp (positive_accepted seed).2.2.1
  change Represents (s.key seed).lane _ _ s.file p at wire
  rw [present] at wire
  cases p with
  | none => exact False.elim wire
  | some p =>
    have live : 0 < (liveWidth (s.key seed)).val := by
      change 0 < (41*(97635-1) + 0 + 64 - 1)/64
      decide
    obtain ⟨other,eq,diff,size,_⟩ := changeFile_spec _ live file p ((Kind14File.canonical ..).mpr wire)
    refine ⟨file,other,present,?_,diff,size⟩
    change changeFile (s.key seed) s.file = some other
    rw [present,eq]

theorem changed_ne : changedBytes seed ≠ positiveBytes seed := by
  obtain ⟨file,other,first,second,diff,_⟩ := changed_files seed
  intro same
  have a := (encoding.canonical _ (changedArguments seed)).mpr same
  have b := (encoding.canonical (positiveBytes seed) (emptyArguments seed (fun _ => 0))).mpr rfl
  have eq := congrArg Arguments.file (Option.some.inj (a.symm.trans b))
  change (changedArguments seed).file = (positiveSubmission seed).file at eq
  rw [first,second] at eq
  exact diff (Option.some.inj eq)

theorem changed_size : (changedBytes seed).length = 8205993688 := by
  obtain ⟨file,other,first,second,_,size⟩ := changed_files seed
  rw [← positive_size seed]
  unfold changedBytes positiveBytes
  rw [Kind14OutputBudget.submission_size _ other second rfl rfl,
    Kind14OutputBudget.submission_size _ file first rfl rfl,size]
  rfl

end ProtogaLattice.Exec.IVC.Kind14Verifier
