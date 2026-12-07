
import ProtogaLattice.Proofs.Compression.Lib.Cube
import ProtogaLattice.Proofs.Compression.Lib.Roots
import ProtogaLattice.Proofs.Compression.Lib.Density
import ProtogaLattice.Proofs.Compression.Lib.SumCheck
import ProtogaLattice.Proofs.Compression.Lib.Combination
import ProtogaLattice.Proofs.Compression.Lib.LogUp
import ProtogaLattice.Spec.Compression.Game.Game
import ProtogaLattice.Spec.Compression.Game.Law
import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Proofs.Compression.Game.SumCheck
import ProtogaLattice.Proofs.Compression.Algebra.Ring
import ProtogaLattice.Proofs.Compression.Algebra.Point
import ProtogaLattice.Implementation.Compression.Algebra.Key
import ProtogaLattice.Proofs.Compression.Algebra.Batch
import ProtogaLattice.Implementation.Compression.Verifier.Slice
import ProtogaLattice.Spec.Compression.Verifier.Model
import ProtogaLattice.Implementation.Compression.Verifier.Matrices
import ProtogaLattice.Proofs.Compression.Verifier.Sum
import ProtogaLattice.Implementation.Compression.Verifier.Weights
import ProtogaLattice.Proofs.Compression.Verifier.Bad
import ProtogaLattice.Spec.Compression.Verifier.Game
import ProtogaLattice.Implementation.Compression.Verifier.Pass
import ProtogaLattice.Proofs.Compression.Verifier.Sound
import ProtogaLattice.Proofs.Compression.Verifier.Bound
import ProtogaLattice.Proofs.Compression.Verifier.Run
import ProtogaLattice.Proofs.Compression.Verifier.Complete
import ProtogaLattice.Proofs.Compression.Lib.FactoredRound

/-!
# Compression layer

The general layers of the argument that compresses the final proof with Akita (DR-028), ported
from SuperNeo's `Spec/Compression` at commit `b4e170d` (Apache-2.0; see `NOTICE`). They import
Mathlib only. The verifier model treats Akita's openings as ideal, so Akita's knowledge error is a
separate term. The claims of the accumulators on the lane cube are in `Implementation.Folding.Lane.Computation.Compress`; DR-030's
unit H6e deleted those of the stacked accumulators on the position cube.

Libraries (`Lib/`):
* `Cube`: sums over the Boolean cube, multilinear extensions and `eq`.
* `Roots`: the roots of a nonzero polynomial, of a line, and of `ω^(2^k) = −1`.
* `Density`: the density of a set of challenges, and the sections lemma for sets of tuples.
* `SumCheck`: one sum-check round's polynomial, its check and the true round polynomials.
* `Combination`: the round polynomials of a polynomial combination of multilinear tables.
* `LogUp`: Haböck's logUp lookup, its bad challenges and their density (`lookup_sound`,
  `density_lookupBad_le`).

Games (`Game/`):
* `Game`: public-coin games against an adaptive prover, and the bound on reaching a bad end.
* `Law`: the law of a game's outcome under a strategy.
* `Restoration`: the state-restoration experiment, `q` times the largest density
  (`restore_sound`).
* `SumCheck`: the sum-check as a game, its paths that avoid the bad sets and its densities.

Algebra (`Algebra/`):
* `Ring`: ring equations of `R[X]/(X^D + 1)` read at a point, and the lane weights.
* `Point`: the row point and the prefix weight of the key polynomial.
* `Key`: the committed Ajtai key and the key sum-check's identity (`key_sum`, `weightAt_spec`,
  `folded_at`).
* `Batch`: the batch of the claims' ring equations and public input, and its density.

The verifier (`Verifier/`):
* `Slice`: slices of a committed table and their multilinear extensions.
* `Model`: the argument as data: parameters, statements, challenges and `Relation`.
* `Matrices`: the CCS matrices of a relation and the matrix weights they give.
* `Sum`: the sum of the first sum-check against the claimed sum, as a batch of errors.
* `Weights`: the public tables' values at the first sum-check's point.
* `Bad`: the bad sets of the verifier's draws and their densities.
* `Game`: the verifier as a public-coin game, with ideal Akita openings.
* `Pass`: the verifier's one pass over the rows of each relation, and `MatrixSpec` for it.
* `Sound`: on each path that avoids the bad sets, an accepted proof gives `Relation`.
* `Bound`: the soundness bound `q · error` in the state-restoration experiment (`soundness`).
* `Run`: the bound of one interactive run (`run_soundness`).
* `Complete`: completeness at the level of the claims.
-/
