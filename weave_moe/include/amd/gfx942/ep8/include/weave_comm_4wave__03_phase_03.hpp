  if (cta < roles.compute_ctas) return;
#if (WEAVE_DISPATCH_WARPS) == 4
  // 4 communication waves per CU: waves 0..3 keep the route-plan role and do
  // not join the payload stream.  Claiming is a per-dst atomic cursor, so any
  // non-empty worker subset drains the queue.
  if (wave < 4u) return;
  const unsigned comm_worker = (cta - roles.compute_ctas) * 4u + (wave - 4u);
  const unsigned kCommWorkers = roles.comm_ctas * 4u;
#else
  const unsigned comm_worker = (cta - roles.compute_ctas) * 8u + wave;
  const unsigned kCommWorkers = roles.comm_ctas * 8u;
#endif
  const unsigned meta_worker = (cta - roles.compute_ctas) * 4u + (wave - 4u);
  const unsigned kMetaWorkers = roles.comm_ctas * 4u;
