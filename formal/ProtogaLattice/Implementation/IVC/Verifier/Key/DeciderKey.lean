import ProtogaLattice.Foundations.Ring.Rq.Setup

/-!
# DR-014's decider key

Decision records: `paper/decisions/DR-014-public-state-linked-runs.md`, decision 2, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved it here from `Exec.Run.Verify`
so that the stacked IVC (`Spec.IVC.Scheme.StackV1`) builds on it without the merged step's hashes.

* `DeciderKey`: the commitment key's seed and the whole CCS, whose state width has `2w < M`, so
  every state coordinate has a column (decision 2). `DeciderKey.pp` and `.key` derive `pgl/pp`
  (DR-011), with the layout's words, and the commitment key from it.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

/-- DR-014's decider key: the commitment key's seed and the whole CCS, whose state width `w` has
`2w < M`, so every state coordinate has a column. -/
structure DeciderKey (q n M s : ℕ) where
  seed : List UInt8
  cs : FqCCS q n M s
  two_w_lt : cs.w + cs.w < M

variable {q : ℕ}

variable [NeZero q]

/-! ## The key's derived parts -/

namespace DeciderKey

variable {ℓn ℓz s : ℕ} (dk : DeciderKey q (2 ^ ℓn) (2 ^ ℓz) s)

/-- DR-011's `pgl/pp` of the key's seed and CCS, with the layout's words `layout`. -/
def pp (S : Duplex.Sponge q) (params : List ℕ) (κ : ℕ) (layout : List ℕ) : List UInt8 :=
  ppDigest q S params dk.seed κ (2 ^ ℓz) dk.cs layout

/-- DR-011's commitment key from the key's seed. -/
def key (M κ : ℕ) : Matrix (Fin κ) (Fin (2 ^ ℓz)) (RqC q M) :=
  deriveKey q M κ (2 ^ ℓz) dk.seed

end DeciderKey

end ProtogaLattice.Exec
