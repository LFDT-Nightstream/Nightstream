import ProtogaLattice.Spec.Nebula.Memory.Rows
import ProtogaLattice.Spec.Nebula.Memory.Reference

/-!
# The verifier setup of a memory check

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at `4630ccf`,
`formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Lifecycle.lean` (Apache-2.0; see `NOTICE`).
Only the names and the imports differ. SuperNeo's `Setup` is `VerifierSetup`.

Owns what the memory check's verifier reads besides the run: a geometry's setup (the abstract hash,
the challenge function and the package constant `plan_digest`), a program's context, `D_init` and
the chain headers of SuperNeo's SPEC.md section 7.4.
-/

namespace ProtogaLattice.Protocols.Memory

/-- The verifier setup of a geometry: the geometry, the abstract hash, the challenge function and
the package constant `plan_digest`. `eta k inp` is challenge `k` with transcript input `inp`: the
Fiat–Shamir context reads only `inp`, and the whole-run check draws challenge `0`. The carry
transitions read only a setup, so they read no image. -/
structure VerifierSetup (E Digest : Type) where
  geometry : Geometry
  hash : HashInput Digest → Digest
  eta : ℕ → EtaInput Digest → E
  planDigest : Digest

/-- The verifier context of a program: its plan, and the setup fields of its
geometry. `D_init` is derived from the plan images (`Context.initRoot`), never
supplied. -/
structure Context (E Digest : Type) where
  plan : Plan
  hash : HashInput Digest → Digest
  eta : ℕ → EtaInput Digest → E
  planDigest : Digest

/-- The setup of a context's geometry. -/
abbrev Context.setup {E Digest : Type} (ctx : Context E Digest) : VerifierSetup E Digest :=
  ⟨ctx.plan.toGeometry, ctx.hash, ctx.eta, ctx.planDigest⟩

variable {E Digest : Type} [CommRing E]

/-- `D_init`: the IS root over the initial snapshot (SuperNeo's SPEC.md section 7.4). -/
def Context.initRoot (ctx : Context E Digest) : Digest :=
  memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (initialMemory ctx.plan)

/-- `header_l` of SuperNeo's SPEC.md section 7.4. -/
def VerifierSetup.header (s : VerifierSetup E Digest) (lane : Lane) : Digest :=
  s.hash (.header lane s.planDigest)

end ProtogaLattice.Protocols.Memory
