pub mod engine;
pub mod index_log;
pub mod nvme_tier;
pub mod striped;

pub use engine::{GetResult, StorageConfig, StorageEngine, StorageMetrics};
pub use index_log::{
    encode_record, log_path_for, parse_record, snapshot_path_for, IndexLog, IndexRecord,
    SnapshotEntry, INDEX_RECORD_LEN,
};
pub use nvme_tier::{NvmeBackend, NvmeBatchItem, NvmeConfig, NvmeStats, NvmeTier, PAYLOAD_OFFSET};
pub use striped::NvmeStripedTier;

/// HLC timestamps are 64-bit nanosecond wall-clock values. `0` is reserved as
/// the "no tombstone / no GC floor" sentinel and `u64::MAX` is reserved as a
/// poison sentinel; neither may be accepted as a mutation timestamp.
#[inline]
pub(crate) fn valid_mutation_hlc(hlc: u64) -> bool {
    hlc != 0 && hlc != u64::MAX
}
