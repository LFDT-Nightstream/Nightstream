import ProtogaLattice.Proofs.Compression.Fresh.Direct.Rows

/-! DR-034 and DR-035 share the 75-round application. The lane version
determines the registered row frame and the digest in each direct header. -/

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Early
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

attribute [local instance] Circuit.fact_nonSquare_v1

structure ApplicationRows where
  frame : RowFrame
  profile : DirectProfile (lanes frame)
  link : HeaderLink frame
  header : ∀ c, DirectProfile.DirectHeader (lanes frame c) (link c)
  width : profile.wVars = 24
  arity : ∀ c t, t ∈ (lanes frame c).dk.cs.terms → t.2.length ≤ 7

namespace ApplicationRows
variable (r : ApplicationRows)

noncomputable abbrev batches := batch r.frame r.profile r.header small512

theorem degrees (g : Fin 2) : (r.batches g).Degree :=
  degree r.frame r.profile r.header small512 g (by change 5 ≤ 8; decide)
    (fun j t ht => Nat.lt_succ_of_le (r.arity _ t ht))

end ApplicationRows

noncomputable def full (r : Registered) : ApplicationRows where
  frame := r.frame
  profile := r.profile
  link c z0 zn := (lanes r.frame c).scheme.hash
    ⟨(lanes r.frame c).scheme.key, 1, z0, zn, (lanes r.frame c).scheme.default⟩
  header := r.header
  width := r.layout.1
  arity := r.arity

end ProtogaLattice.Akita.Fresh24.Early
