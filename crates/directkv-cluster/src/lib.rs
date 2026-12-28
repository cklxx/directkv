pub mod gossip;
pub mod membership;

pub use gossip::{GossipAgent, GossipConfig};
pub use membership::{MembershipTable, MAX_MEMBERS};
