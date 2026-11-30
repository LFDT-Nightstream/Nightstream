import NightstreamFPrime.Spec.Compression.Akita.TrigBuild

/-! The error bound of the table of the code for the degree 640 at the scale `2^48` is 1. The
kernel checks the entries in blocks of 256. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Trig640

def maxEntry (d q : ℕ) (e : ℤ) (t : ℕ) : ℤ :=
  max (max e (TrigBuild.entry d q t).1.2) (TrigBuild.entry d q t).2.2

abbrev maxStep := maxEntry 640 48

theorem error_eq (d q : ℕ) :
    (TrigTable.code d q).error = (TrigBuild.epsRoot d q).toNat := rfl

theorem eps_fold (d q : ℕ) :
    TrigBuild.epsRoot d q = (List.range (2*d)).foldl (maxEntry d q) 0 := rfl

theorem block0 : (List.range' 0 256).foldl maxStep 0 = 1 := by
  decide +kernel

theorem block256 : (List.range' 256 256).foldl maxStep 1 = 1 := by
  decide +kernel

theorem block512 : (List.range' 512 256).foldl maxStep 1 = 1 := by
  decide +kernel

theorem block768 : (List.range' 768 256).foldl maxStep 1 = 1 := by
  decide +kernel

theorem block1024 : (List.range' 1024 256).foldl maxStep 1 = 1 := by
  decide +kernel

theorem error_code : (TrigTable.code 640 48).error = 1 := by
  have split : List.range 1280 = List.range' 0 256 ++
      List.range' 256 256 ++
      List.range' 512 256 ++
      List.range' 768 256 ++
      List.range' 1024 256 := by
    decide +kernel
  have bound : (List.range 1280).foldl maxStep 0 = 1 := by
    rw [split]
    simp only [List.foldl_append]
    rw [block0, block256, block512, block768, block1024]
  rw [error_eq, eps_fold]
  exact congrArg Int.toNat bound

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Trig640
