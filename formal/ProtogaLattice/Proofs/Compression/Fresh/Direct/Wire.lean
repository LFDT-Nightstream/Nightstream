import ProtogaLattice.Proofs.Compression.Fresh.Direct.Rows

/-! # One-step direct headers from registered whole-run claims

DR-034 kinds 16 and 17 carry the input state of each run. The verifier constructs the other half of
the public state from the registered key and endpoints (`RunPart::state`). The ledger supplies
the resolved circuit, initial state and three decoded claims to the memory checks.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

open ProtogaLattice.Exec.Memory HeterogeneousCreate
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => fieldModulus

structure WholeRunClaims where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  initial : Fin 3 → List (Fin Q)
  claim : Fin 3 → PieceWire.Claim Q
  oneStep : ∀ c, (claim c).steps.toNat = 1
  checked : ∀ c, PieceWire.ClaimChecks Run.wireDigest ((run c).wireStart seed (initial c)) (claim c)

namespace WholeRunClaims

variable (claims : WholeRunClaims)

noncomputable def frame : Frame where
  seed := claims.seed
  cols := claims.cols
  run := claims.run
  checked c := (claims.run c).ofWire claims.seed (claims.initial c) (claims.claim c)
    (claims.checked c) (claims.oneStep c)

abbrev Input := (c : Fin 3) → Fin (lanes claims.frame c).dk.cs.w → Fin Q

noncomputable def header (input : claims.Input) (c : Fin 3) :
    DirectProfile.DirectHeader (lanes claims.frame c) where
  z0 := (claims.claim c).z0
  zn := (claims.claim c).zn
  state := Fin.addCases (input c) ((lanes claims.frame c).scheme.hash
    ⟨(lanes claims.frame c).scheme.key, 1, (claims.claim c).z0, (claims.claim c).zn,
      (lanes claims.frame c).scheme.default⟩)
  binds := by funext j; exact Fin.addCases_right j

theorem endpoints (input : claims.Input) (c : Fin 3) :
    (claims.header input c).z0 = (claims.frame.checked c).start ∧
    (claims.header input c).zn = (claims.frame.checked c).final := ⟨rfl, rfl⟩

theorem inputWords (input : claims.Input) (c : Fin 3) (i : Fin (lanes claims.frame c).dk.cs.w) :
    (claims.header input c).state (Fin.castAdd _ i) = input c i := by simp [header]

noncomputable def register (input : claims.Input) (profile : DirectProfile (lanes claims.frame))
    (layout : Small512Layout claims.frame profile) (support : Supports claims.frame profile small512)
    (uncovered : ∀ c, ∃ col, profile.isLane c col = true)
    (arity : ∀ c t, t ∈ (lanes claims.frame c).dk.cs.terms → t.2.length ≤ 7) : Registered where
  frame := claims.frame
  profile := profile
  header := claims.header input
  layout := layout
  support := support
  hasUncovered := uncovered
  arity := arity
  aligned := claims.endpoints input

end WholeRunClaims
end ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
