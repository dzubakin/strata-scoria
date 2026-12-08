// include/strata/kernels/route_prior.hpp - STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output): cache-conditioned
// routing in verify windows.  See src/kernels/cuda/route_prior.cu.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

/// Top-10 per token over `logits` (n_tok x 512) where a resident expert (`res_layer[e] >= 0`, the layer's residency
/// table) gets `lambda` added to its logit for the SELECTION; the weights are the router's own probabilities
/// (softmax over the 512 unbiased logits) renormalised over the 10 picked, as the native router does.
void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, void* stream);

/// STRATA_EXPERT_MASK=<file> (opt-in, changes the output): the experts each layer may route to.  Every other expert
/// gets the router logit -1e30 before the softmax and the top-k.  The full model then routes as the pruned model does.
/// File: one line per layer, `<layer>: <id> <id> ...` (the model's own expert ids, commas or spaces; `#` starts a
/// comment).  A layer without a line keeps every expert.  Unset: no kernel runs.
bool expert_mask_on();
/// Whether a mask whose highest id is `max_id` fits a model of `n_expert` experts a layer.  A 512-expert model's
/// mask on a model pruned below 512 names an id past its experts, so that start stops instead of routing wrong.
inline bool expert_mask_ids_fit(int64_t max_id, int64_t n_expert) { return n_expert <= 512 && max_id < n_expert; }
/// The mask of `layer` on `n_tok` rows of `n_expert` router logits, in place (device memory, on `stream`).
void expert_mask_apply(float* logits, int64_t n_tok, int64_t layer, int64_t n_expert, void* stream);
/// Whether `layer` may route to `expert`, on the host.  True when the mask is off or has no line for the layer.
/// The expert arena keeps only these experts (ArenaExpertSource::set_keep).
bool expert_mask_allows(int64_t layer, int64_t expert);
/// Reads a mask file of the STRATA_EXPERT_MASK format into `keep` (`layer * 512 + expert`, 1 = listed).  A layer
/// without a line keeps every expert.  A bad file stops the process, as STRATA_EXPERT_MASK does.
void expert_mask_read(const char* path, int64_t n_layers, std::vector<uint8_t>& keep);

/// The live mask of the float extras.  After this call expert_mask_apply masks by a device table, so a
/// captured graph replays the current mask, and it adds each row's unmasked top-10 weights to a demand table.
/// `keep` (`layer * 512 + expert`, nonzero = routable) replaces the STRATA_EXPERT_MASK rows.  Call it once, on the
/// device of the router points (one GPU).
bool expert_mask_live_init(int64_t n_layers, const std::vector<uint8_t>& keep, std::string& err);
bool expert_mask_live_on();
/// Sets or clears one routable bit in the host table.  expert_mask_live_upload sends it to the device.
void expert_mask_live_set(int64_t layer, int64_t expert, bool on);
/// The demand since the last call, then zeroes it: `demand` (n_layers x 512) gets the summed top-10 weights, `rows`
/// the router rows of layer 0.  Synchronises `stream`.
bool expert_mask_live_demand(float* demand, int64_t& rows, void* stream, std::string& err);
/// When the host table changed: one copy of it to the device on `stream`, before the next window's launch.
bool expert_mask_live_upload(void* stream, std::string& err);

}  // namespace strata::kernels
