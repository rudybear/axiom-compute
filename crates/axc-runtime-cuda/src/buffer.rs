//! Device allocations. A `DeviceBuffer` has no host read or write methods of its own: every
//! transfer goes through a `CommandStream`, so it is ordered after the launches already enqueued.

use crate::context::{release_bytes, Inner};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

/// One device allocation, freed when the last reference goes.
pub(crate) struct Allocation {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) ptr: u64,
    pub(crate) len: u64,
    /// Id of the stream that has pending work on this allocation, or 0.
    pub(crate) pending_stream: AtomicU64,
}

impl Allocation {
    pub(crate) fn new(ctx: Arc<Inner>, ptr: u64, len: u64) -> Arc<Allocation> {
        Arc::new(Allocation { ctx, ptr, len, pending_stream: AtomicU64::new(0) })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Errors cannot be reported from a destructor; the bytes are accounted either way.
        if self.ctx.make_current().is_ok() {
            // SAFETY: `ptr` came from cuMemAlloc and is freed exactly once.
            let rc = unsafe { (self.ctx.driver.mem_free)(self.ptr) };
            let _ = self.ctx.check("cuMemFree", rc); // records poisoning; a destructor cannot report
        }
        release_bytes(self.len);
    }
}

/// A region of device memory. Cloning shares the allocation.
#[derive(Clone)]
pub struct DeviceBuffer {
    pub(crate) alloc: Arc<Allocation>,
}

impl DeviceBuffer {
    pub(crate) fn from_allocation(alloc: Arc<Allocation>) -> DeviceBuffer {
        DeviceBuffer { alloc }
    }

    /// Size in bytes.
    pub fn len(&self) -> u64 {
        self.alloc.len
    }

    /// Always false: zero-byte allocations are rejected.
    pub fn is_empty(&self) -> bool {
        self.alloc.len == 0
    }
}

/// A byte range of a buffer bound to one kernel binding.
#[derive(Clone, Copy)]
pub struct BufferRange<'a> {
    pub buffer: &'a DeviceBuffer,
    pub offset: u64,
    pub len: u64,
}

impl<'a> BufferRange<'a> {
    /// The whole buffer.
    pub fn whole(buffer: &'a DeviceBuffer) -> Self {
        BufferRange { buffer, offset: 0, len: buffer.len() }
    }
}
