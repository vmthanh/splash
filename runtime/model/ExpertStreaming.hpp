#pragma once

// How a target's routed experts stream (model/ExpertStore.hpp): the sizes
// that trade the memory of the store's staging and of the prefill groups'
// buffers, which a planned start gives to its slots instead, against rounds
// and reads.

#include <cstdint>

namespace splash::model {

// A prefill group (QwenTarget::addPrefill): a command of up to this many
// chunks of kPrefillRows rows, run layer by layer, so that a target whose
// experts stream reads each layer's once for all of them, and one whose K/V
// spills reads each attention layer's spilled history once
// (model::SpilledKvReads). A group holds the tensors its chunks carry from
// layer to layer once per chunk (prefillGroupTensor), and requests that
// arrive while it runs wait for the whole command: four chunks read a layer
// once per 8192 rows and keep both bounded.
inline constexpr uint32_t kPrefillGroupChunks = 4;

struct ExpertStreaming final {
  // The rows a load stages its experts for in one round, predicting the next
  // block's and keeping the GPU awake as a decode step's load does: four
  // lanes of a draft's block. On a 48 GB M5 Pro, staging for 64 rows took 192
  // places of an expert from Qwen3.8-Flash-Next's expert cache, and 2.4-3.8%
  // more time a token at one and two lanes and 5-6% more at three and four
  // lanes' steps of 32 rows; a step of more rows loads in two rounds, 29%
  // more GPU a step at 48 rows and 19% more at 64.
  uint32_t cycleRows = 32;
  // The most of the next block's predicted experts a decode step reads ahead:
  // further guesses compete with the reads a step waits for.
  uint32_t decodeAhead = 1;
  // The chunks of a prefill group of a target whose experts stream and whose
  // K/V does not spill (RuntimeGeometry::prefillChunks).
  uint32_t prefillChunks = kPrefillGroupChunks;

  // Those of a start of `lanes` lanes. One lane on Apple7/8, whose SSDs and
  // memory leave a decode step waiting for experts most of its time, stages
  // its verify block's rows (ExecutionLimits::targetVerifyRows), groups no
  // chunks and reads further ahead. On a 16 GB M1 Pro with 14 GPU cores,
  // Qwen3.6-35B-A3B UD-Q2_K_XL under --max-memory 9G decoded short prompts at
  // 49-53 tok/s so, against 37 with the defaults: 43 with the smaller buffers
  // alone, whose bytes hold 4752 slots instead of 4340, 44-47 with eight
  // experts ahead alone, and 47-49 with both but four ahead. The SSD reads of
  // the eighth cost about 7% more bytes than four's. A prompt of 6200 tokens,
  // whose four chunks then each load every layer's experts, took 14.3-14.8 s
  // to its first token instead of 12.6-13.2.
  [[nodiscard]] static constexpr ExpertStreaming of(bool apple7Or8, uint32_t lanes) noexcept {
    if (!apple7Or8 || lanes != 1) return {};
    return {.cycleRows = 16, .decodeAhead = 8, .prefillChunks = 1};
  }
  [[nodiscard]] constexpr bool operator==(const ExpertStreaming &) const noexcept = default;
};

} // namespace splash::model
