# DR-046 · Recovering two responses for Change

Lean registers two typed profiles for four lanes of three spends.
The caller pins the profile before reading the submission. Neither a new
wire tag nor a Rust implementation is part of this registration.

## Registered profile

[Seal.registered](../../formal/akita296/K30RomSealProfile.lean) dispatches
on the trusted profile and the supplied envelope. The kind15 branch
runs the original serialized verifier, independently of the auxiliary
oracle. The maskedChangeV1 branch requires the certificate envelope.
Seal.separated rejects both mismatches. Seal.certificate_required
implies that both the serialized proof and the certificate verify.

For valid first and second inputs in every lane with fitting spans,
[Seal.solves_batch](../../formal/akita296/K30RomSealComplete.lean)
constructs solutions for the shifted targets. Given a successful parse
and matching terminal running states, Seal.registered_honest proves
acceptance with honest headers exactly when the original verifier
and the certificate check both pass. This includes proportional images
and zero commitments. The honest batch theorem covers the interactive
relation. It does not prove a success rate for generation of the entire
Fiat–Shamir certificate.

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
minor check. The registered maskedChangeV1 profile omits the minor and charges the
earlier zero event separately. The strict variant remains an experiment.

## Joint experiment

[Seal.profile_security](../../formal/akita296/K30RomSealReports.lean)
splits registered acceptance into matched trials with two valid responses
at every reached accepted position and joint failure. With the budgets
below, the registered profile has joint failure below 2⁻¹⁹. The reduction
reports only the earlier transcript prefix for a zero final challenge
or two headers for different fresh images giving the same first round
challenge. The report checks recompute the challenges without a witness.
These are assumptions about the particular reports produced by this
reduction. The ROM query limit alone gives no such bounds for fixed
Poseidon2.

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
cover both zero cases, proportional images, the two bounds, profile
separation, invalid certificates, honest upgrade and the four-lane batch.
