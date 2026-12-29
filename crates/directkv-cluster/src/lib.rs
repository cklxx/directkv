pub mod gossip;
pub mod membership;
// Sealed Cairn artifact verified by SHA-256 against spec/cairn/swim_crdt.proof.json.
#[rustfmt::skip]
pub mod swim_crdt_verified;

pub use gossip::{GossipAgent, GossipConfig};
pub use membership::{MembershipTable, MAX_MEMBERS};
