// SPDX-License-Identifier: Apache-2.0
// Isolate the layout dependency on the pinned SPDK blobstore implementation.
// Called on its metadata thread while the blob is open. No resize, unmap,
// snapshot or deletion is allowed for the lifetime of the published map.
#include "blobstore.h"

uint64_t ckv_blob_first_lba(struct spdk_blob *blob) {
  if (spdk_blob_is_thin_provisioned(blob) ||
      spdk_blob_get_num_clusters(blob) != 1 ||
      spdk_blob_get_num_allocated_clusters(blob) != 1) {
    return 0;
  }
  return bs_blob_io_unit_to_lba(blob, 0);
}
