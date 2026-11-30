// Reference for the pp-dev fail-fast guard. The implementation lives in
// ggml_backend_sched_alloc_graph() in ggml/src/ggml-backend.cpp.
//
// Two earlier ideas in this sketch do NOT work and must not be used:
//
// 1) clear n_splits and return success.
//    llama_context::graph_compute calls ggml_backend_sched_graph_compute_async
//    once and does not retry, so the ubatch is skipped (KV never written) and
//    the reported prefill t/s is fake.
//
// 2) re-run ggml_backend_sched_split_graph on the same graph.
//    The first split rewires original node src pointers to copies owned by
//    sched->ctx (ggml-backend.cpp:1902), and the Vulkan graph optimize reorders
//    graph->nodes in place. The second split frees sched->ctx, leaving dangling
//    src pointers (seen as GET_ROWS with an F32 indices tensor).
//
// The shipped guard only counts and disables, it never re-splits:
//
//   if (sched->pp_dev_disabled) {
//       sched->offload_backend_id = -1; // set_offload_backend re-arms it per ubatch
//   }
//
//   ggml_backend_sched_split_graph(sched, graph);
//
//   if (sched->offload_backend_id >= 0) {
//       int n_offload_splits = 0;
//       for (int i = 0; i < sched->n_splits; i++) {
//           if (sched->splits[i].backend_id == sched->offload_backend_id) {
//               n_offload_splits++;
//           }
//       }
//       if (n_offload_splits > GGML_PP_DEV_MAX_SPLITS) { // default 100
//           sched->pp_dev_disabled = true;
//       }
//   }
//
// The current graph still computes correctly; pp-dev is off from the next
// ubatch on. See pp_dev_split_overhead.md for the measurements.
