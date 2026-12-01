import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.TrigError

/-! The error bound of the table of the code for the degree 320 at the scale `2^48` is 1. The
kernel checks the entries in blocks of 256. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Trig320

open Trig640

abbrev maxStep := maxEntry 320 48

theorem block0 : (List.range' 0 256).foldl maxStep 0 = 1 := by
  decide +kernel

theorem block256 : (List.range' 256 256).foldl maxStep 1 = 1 := by
  decide +kernel

theorem block512 : (List.range' 512 128).foldl maxStep 1 = 1 := by
  decide +kernel

theorem error_code : (TrigTable.code 320 48).error = 1 := by
  have split : List.range 640 = List.range' 0 256 ++
      List.range' 256 256 ++
      List.range' 512 128 := by
    decide +kernel
  have bound : (List.range 640).foldl maxStep 0 = 1 := by
    rw [split]
    simp only [List.foldl_append]
    rw [block0, block256, block512]
  rw [error_eq, eps_fold]
  exact congrArg Int.toNat bound

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Trig320
