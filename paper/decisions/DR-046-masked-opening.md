# DR-046 · Recovering two responses for Change

Proposed typed verifier for four lanes of three spends. This proposal needs
new registration and encoding. It has no wire tag or Rust implementation.

## Verifier and disclosure

[Seal.verifier](../../formal/akita296/K30RomSealPacket.lean) filters the
serialized Change submission using four headers and one additional Akita
certificate. Each header carries a digest, the latest fresh public input,
the first sum-check message and a ring element of 64 boundary trits.
The verifier checks the trit norm and compares the header challenge to
the terminal first round value. A different reached fresh image with the
same challenge counts as a binding failure. The digest alone authenticates
nothing. The recursive circuit stays unchanged. No earlier proof, online
signer or ideal polynomial oracle enters this check. Boundary trits are
public and the proposal makes no zero-knowledge claim.

The second fresh assignment contains an initial commitment that must
be zero. [Origin.recovers](../../formal/akita296/K30RomOriginMask.lean)
zeros columns 21 through 718 of the Ajtai key and subtracts the two
boundary contributions from the target. Restoring the nine leading and
55 trailing trits around the zero span gives an opening for the original
key. The proof works for any solution to the shifted instance with the
checked boundary norm. The converse uses Origin.supports and Origin.original.

## Two zero cases

[Seal.answer and Seal.reduce](../../formal/akita296/K30RomSealLocal.lean)
use the restored fresh vector v at the later fold. Alongside the actual
response (c,z), use (0,z−cv) if c is nonzero and (1,z+v) otherwise.
At the earlier fold the initial commitment vanishes, so (0,0) suffices
as the second response exactly when the actual challenge is nonzero.

If the earlier challenge vanishes, the terminal commitment U must be a
scalar multiple of the latest fresh image V. [Seal.nonzero](../../formal/akita296/K30RomSealBase.lean)
excludes this by checking that some UᵢVⱼ differs from UⱼVᵢ. This uses
no division in the ring. The strict profile can reject genuine proportional
pairs. [Seal.honest and Seal.batch](../../formal/akita296/K30RomSealHonest.lean)
cover the honest header under the valid input and span hypotheses and the
interactive batch relation. They give no bound on honest rejection by the
minor check. The second profile omits that check and charges the earlier
zero event separately.

## Joint experiment

[Seal.joint_split and Seal.p01a](../../formal/akita296/K30RomSealSecurity.lean)
count unclean trials and matched trials missing a valid response pair at
any reached accepted request. This is joint mass over the original experiment,
without conditioning on acceptance. [Seal.probability_eq](../../formal/akita296/K30RomSealAcceptance.lean)
relates that experiment to the projection used by Change.

For the registered setup and finite nonempty tape type, allow at most
2²⁰ requests each for Change challenges, digests and auxiliary Akita
challenges. [Seal.Caps](../../formal/akita296/K30RomSealJoint.lean) assumes
one auxiliary MSIS report cap of 2⁻²³ and a cap of 2⁻²³ per lane for
conflicting images at the same fixed challenge. The latter requires a
separate assumption about the actual challenge computation. The strict
bound is 2⁻²⁰⁰ + 2⁻³¹ + 5/2²³ < 2⁻²⁰. Without the minor, assume each
lane's earlier zero event has mass at most 2⁻²³. Seal.p01a_without_minor
then gives a bound below 2⁻¹⁹.

[Seal.knowledge](../../formal/akita296/K30RomSealRisk.lean) still requires
the P0.1b exceptional-root cap per position, 2⁻²⁰ with the minor or
2⁻²¹ without it. [Seal.ten](../../formal/akita296/K30RomSealChange.lean)
uses the resulting single-fold knowledge bound, terminal Akita matrix
risk at most 2⁻¹² and binding, state and endpoint risks each at most
2⁻¹³ per plan. It gives joint failure at most 2⁻²⁰⁰ + 657/2²⁰ < 2⁻¹⁰.
This conditional result applies only to the modified experiment.

[Regression checks](../../formal/tests/Compression/MaskedOpening.lean)
cover both zero cases, proportional images and the two bounds.
